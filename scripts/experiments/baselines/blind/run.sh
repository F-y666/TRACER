#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"

LOG_DIR="${EVAL_OUTPUT_ROOT:-evaluation/results/tracer/blind-detection/baselines}/logs"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}" .sh)"
LOG_FILE="$LOG_DIR/${SCRIPT_NAME}_${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Log file: $LOG_FILE"

eval_cuda_devices_raw="${CALIBRATED_BLIND_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"
calibration_cuda_device="${CALIBRATION_CUDA_VISIBLE_DEVICES:-${eval_cuda_devices_raw%%,*}}"
calibration_sample_count="${CALIBRATION_SAMPLE_COUNT:-10000}"
calibration_output_root="${CALIBRATION_OUTPUT_ROOT:-evaluation/results/blind_threshold_calibration}"
eval_output_root="${EVAL_OUTPUT_ROOT:-evaluation/results/calibrated_blind_baselines}"
max_new_tokens="${MAX_NEW_TOKENS:-300}"
net_secret_seed="${NET_SECRET_SEED:-1203}"
c4_max_samples="${C4_MAX_SAMPLES:-500}"
cnn_dailymail_max_samples="${CNN_DAILYMAIL_MAX_SAMPLES:-200}"
state_dir="${CALIBRATED_BLIND_STATE_DIR:-$eval_output_root/_state}"
force_recalibrate="${FORCE_RECALIBRATE:-false}"
force_rerun="${FORCE_RERUN:-false}"
reuse_thresholds_json="${THRESHOLDS_JSON:-}"
reuse_calibration_run_dir="${CALIBRATION_RESUME_RUN_DIR:-}"
calibration_state_file="$state_dir/calibration_thresholds_path.txt"
calibration_run_state_file="$state_dir/calibration_run_dir.txt"
run_manifest="$state_dir/run_manifest.tsv"

algorithms=("MPAC" "SegmentWM" "BalanceMark" "WaterMod")
bit_lengths=("16" "32")
target_fprs=("0.01" "0.001")
case "${CALIBRATION_DATASET:?Select c4 or cnn_dailymail}" in
  c4)
    datasets=(c4)
    calibration_split=(--c4_sample_count "$calibration_sample_count" --cnn_sample_count 0)
    if [[ -n "${CALIBRATION_NEGATIVES:-}" ]]; then
      calibration_split+=(--c4_neg_path "$CALIBRATION_NEGATIVES")
    fi
    if [[ -n "${BASELINE_MODEL_PATH:-}" ]]; then
      calibration_split+=(--c4_model_path "$BASELINE_MODEL_PATH")
    fi
    ;;
  cnn_dailymail)
    datasets=(cnn_dailymail)
    calibration_split=(--c4_sample_count 0 --cnn_sample_count "$calibration_sample_count")
    if [[ -n "${CALIBRATION_NEGATIVES:-}" ]]; then
      calibration_split+=(--cnn_neg_path "$CALIBRATION_NEGATIVES")
    fi
    if [[ -n "${BASELINE_MODEL_PATH:-}" ]]; then
      calibration_split+=(--cnn_model_path "$BASELINE_MODEL_PATH")
    fi
    ;;
  *) exit 2 ;;
esac

mkdir -p "$state_dir"

echo "[State Dir] $state_dir"
echo "[Force Recalibrate] $force_recalibrate"
echo "[Force Rerun] $force_rerun"
echo "[Calibration CUDA_VISIBLE_DEVICES] $calibration_cuda_device"
IFS=',' read -r -a eval_cuda_devices <<< "$eval_cuda_devices_raw"
if [[ "${#eval_cuda_devices[@]}" -lt 1 ]]; then
  echo "No evaluation CUDA devices configured." >&2
  exit 1
fi
echo "[Evaluation CUDA_VISIBLE_DEVICES] ${eval_cuda_devices[*]}"

thresholds_json=""
if [[ -n "$reuse_thresholds_json" ]]; then
  thresholds_json="$reuse_thresholds_json"
  echo "[Stage] Reusing thresholds from THRESHOLDS_JSON=$thresholds_json"
elif [[ "$force_recalibrate" != "true" && -f "$calibration_state_file" ]]; then
  thresholds_json="$(cat "$calibration_state_file")"
  echo "[Stage] Reusing thresholds from state: $thresholds_json"
fi

if [[ -z "$thresholds_json" || ! -f "$thresholds_json" ]]; then
  echo "[Stage] Calibrating thresholds"
  echo "[Calibration Samples] $calibration_sample_count"

  calibration_tmp="$state_dir/calibration_${TIMESTAMP}.log"
  calibration_run_dir=""
  calibration_run_arg=()
  if [[ -n "$reuse_calibration_run_dir" ]]; then
    calibration_run_dir="$reuse_calibration_run_dir"
    if [[ -d "$calibration_run_dir" ]]; then
      calibration_run_arg=(--resume_run_dir "$calibration_run_dir")
      printf '%s\n' "$calibration_run_dir" > "$calibration_run_state_file"
      echo "[Stage] Resuming calibration run from CALIBRATION_RESUME_RUN_DIR: $calibration_run_dir"
    else
      echo "CALIBRATION_RESUME_RUN_DIR does not exist: $calibration_run_dir" >&2
      exit 1
    fi
  elif [[ "$force_recalibrate" != "true" && -f "$calibration_run_state_file" ]]; then
    calibration_run_dir="$(cat "$calibration_run_state_file")"
    if [[ -d "$calibration_run_dir" ]]; then
      calibration_run_arg=(--resume_run_dir "$calibration_run_dir")
      echo "[Stage] Resuming calibration run: $calibration_run_dir"
    fi
  fi
  if [[ "${#calibration_run_arg[@]}" -eq 0 ]]; then
    calibration_run_dir="$calibration_output_root/${TIMESTAMP}_calibrated_blind"
    calibration_run_arg=(--run_dir "$calibration_run_dir")
    printf '%s\n' "$calibration_run_dir" > "$calibration_run_state_file"
    echo "[Stage] Starting calibration run: $calibration_run_dir"
  fi
  CUDA_VISIBLE_DEVICES="$calibration_cuda_device" "$PYTHON_BIN" evaluation/experiments/baselines/calibrate_blind_thresholds.py \
    "${calibration_split[@]}" \
    --bit_lengths "$(IFS=,; echo "${bit_lengths[*]}")" \
    --target_fprs "$(IFS=,; echo "${target_fprs[*]}")" \
    --net_secret_seed "$net_secret_seed" \
    --max_new_tokens "$max_new_tokens" \
    --device cuda \
    --output_root "$calibration_output_root" \
    "${calibration_run_arg[@]}" | tee "$calibration_tmp"

  thresholds_json="$(awk '/^\[Thresholds JSON\]/{print $3}' "$calibration_tmp" | tail -n 1)"
  if [[ -z "$thresholds_json" || ! -f "$thresholds_json" ]]; then
    echo "Failed to locate thresholds.json from calibration output." >&2
    exit 1
  fi
  printf '%s\n' "$thresholds_json" > "$calibration_state_file"
else
  if [[ "$force_recalibrate" == "true" ]]; then
    echo "FORCE_RECALIBRATE=true but thresholds_json could not be recalibrated." >&2
    exit 1
  fi
fi
echo "[Thresholds JSON] $thresholds_json"

extract_threshold() {
  local algorithm="$1"
  local bit_length="$2"
  local target_fpr="$3"
  "$PYTHON_BIN" -c 'import json, sys
path, algorithm, bit_length, target_fpr = sys.argv[1:5]
data = json.load(open(path, "r", encoding="utf-8"))
print(data["thresholds"][algorithm][str(int(bit_length))][str(float(target_fpr))]["threshold"])
' "$thresholds_json" "$algorithm" "$bit_length" "$target_fpr"
}

echo "[Stage] Running calibrated blind detectability experiments"
if [[ ! -f "$run_manifest" ]]; then
  printf 'timestamp\tdataset\talgorithm\tbit_length\ttarget_fpr\tblind_threshold\tcuda_visible_devices\tstatus\n' > "$run_manifest"
fi

safe_name() {
  printf '%s' "$1" | tr -c 'A-Za-z0-9_.=-' '_'
}

run_eval_task() {
  local dataset="$1"
  local algorithm="$2"
  local bit_length="$3"
  local target_fpr="$4"
  local blind_threshold="$5"
  local max_samples="$6"
  local input_overrides=(--dataset "$dataset")
  if [[ -n "${BASELINE_MODEL_PATH:-}" ]]; then
    input_overrides+=(--model_path "$BASELINE_MODEL_PATH")
  fi
  if [[ -n "${BASELINE_DATA_PATH:-}" ]]; then
    input_overrides+=(--data_path "$BASELINE_DATA_PATH")
  fi
  local cuda_device="$7"
  local run_output_root="$8"
  local done_marker="$9"
  local started_marker="${10}"
  local failed_marker="${11}"
  local task_log="${12}"

  {
    echo "[Run] dataset=$dataset algorithm=$algorithm bit_length=$bit_length target_fpr=$target_fpr blind_threshold=$blind_threshold max_samples=$max_samples cuda=$cuda_device"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\tstarted\n' "$(date -Iseconds)" "$dataset" "$algorithm" "$bit_length" "$target_fpr" "$blind_threshold" "$cuda_device" >> "$run_manifest"
    printf 'started_at=%s\nthresholds_json=%s\ncuda_visible_devices=%s\n' "$(date -Iseconds)" "$thresholds_json" "$cuda_device" > "$started_marker"
    rm -f "$failed_marker"

    if CUDA_VISIBLE_DEVICES="$cuda_device" "$PYTHON_BIN" evaluation/experiments/examples/assess_detectability.py \
      --algorithm "$algorithm" \
      "${input_overrides[@]}" \
      --max_samples "$max_samples" \
      --max_new_tokens "$max_new_tokens" \
      --detection_mode blind \
      --blind_threshold "$blind_threshold" \
      --net_secret_bit_length "$bit_length" \
      --net_secret_seed "$net_secret_seed" \
      --output_root "$run_output_root" \
      --cuda_visible_devices "$cuda_device" \
      --device cuda; then
      printf 'completed_at=%s\nthresholds_json=%s\ncuda_visible_devices=%s\n' "$(date -Iseconds)" "$thresholds_json" "$cuda_device" > "$done_marker"
      rm -f "$started_marker" "$failed_marker"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\tdone\n' "$(date -Iseconds)" "$dataset" "$algorithm" "$bit_length" "$target_fpr" "$blind_threshold" "$cuda_device" >> "$run_manifest"
      echo "[Done Task] dataset=$dataset algorithm=$algorithm bit_length=$bit_length target_fpr=$target_fpr cuda=$cuda_device"
    else
      status=$?
      printf 'failed_at=%s\nexit_code=%s\nthresholds_json=%s\ncuda_visible_devices=%s\n' "$(date -Iseconds)" "$status" "$thresholds_json" "$cuda_device" > "$failed_marker"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\tfailed\n' "$(date -Iseconds)" "$dataset" "$algorithm" "$bit_length" "$target_fpr" "$blind_threshold" "$cuda_device" >> "$run_manifest"
      echo "[Failed Task] dataset=$dataset algorithm=$algorithm bit_length=$bit_length target_fpr=$target_fpr cuda=$cuda_device exit=$status" >&2
      return "$status"
    fi
  } > "$task_log" 2>&1
}

pids=()
pid_labels=()
failures=0
device_index=0

wait_for_one_slot() {
  local pid="${pids[0]}"
  local label="${pid_labels[0]}"
  if wait "$pid"; then
    echo "[Completed] $label"
  else
    status=$?
    echo "[Failed] $label exit=$status" >&2
    failures=$((failures + 1))
  fi
  pids=("${pids[@]:1}")
  pid_labels=("${pid_labels[@]:1}")
}

for dataset in "${datasets[@]}"; do
  if [[ "$dataset" == "c4" ]]; then
    max_samples="$c4_max_samples"
  else
    max_samples="$cnn_dailymail_max_samples"
  fi

  for algorithm in "${algorithms[@]}"; do
    for bit_length in "${bit_lengths[@]}"; do
      for target_fpr in "${target_fprs[@]}"; do
        blind_threshold="$(extract_threshold "$algorithm" "$bit_length" "$target_fpr")"
        run_output_root="$eval_output_root/fpr_${target_fpr}"
        marker_name="$(safe_name "${dataset}_${algorithm}_${bit_length}bit_fpr_${target_fpr}")"
        done_marker="$state_dir/${marker_name}.done"
        started_marker="$state_dir/${marker_name}.started"
        failed_marker="$state_dir/${marker_name}.failed"

        if [[ "$force_rerun" != "true" && -f "$done_marker" ]]; then
          echo "[Skip] dataset=$dataset algorithm=$algorithm bit_length=$bit_length target_fpr=$target_fpr already completed ($done_marker)"
          continue
        fi

        cuda_device="${eval_cuda_devices[$((device_index % ${#eval_cuda_devices[@]}))]}"
        device_index=$((device_index + 1))
        task_log="$state_dir/${marker_name}.log"
        label="dataset=$dataset algorithm=$algorithm bit_length=$bit_length target_fpr=$target_fpr cuda=$cuda_device"
        echo "[Queue] $label"
        run_eval_task \
          "$dataset" "$algorithm" "$bit_length" "$target_fpr" "$blind_threshold" "$max_samples" "$cuda_device" \
          "$run_output_root" "$done_marker" "$started_marker" "$failed_marker" "$task_log" &
        pids+=("$!")
        pid_labels+=("$label")
        if [[ "${#pids[@]}" -ge "${#eval_cuda_devices[@]}" ]]; then
          wait_for_one_slot
        fi
      done
    done
  done
done

while [[ "${#pids[@]}" -gt 0 ]]; do
  wait_for_one_slot
done

if [[ "$failures" -gt 0 ]]; then
  echo "[Failed] $failures task(s) failed. Check $state_dir/*.failed and $state_dir/*.log" >&2
  exit 1
fi

echo "[Done]"
echo "Calibration thresholds: $thresholds_json"
echo "Evaluation output root: $eval_output_root"
