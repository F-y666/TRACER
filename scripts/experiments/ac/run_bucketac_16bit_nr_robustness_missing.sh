#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs/bucketac_16bit_nr_robustness}"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}" .sh)"
LOG_FILE="$LOG_DIR/${SCRIPT_NAME}_${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Log file: $LOG_FILE"

datasets_raw="${DATASETS:-c4 cnn_dailymail}"
attacks_raw="${ATTACKS:-word_delete_pure word_add_pure synonym_replace_pure copy_paste_pure}"
attack_ratios_raw="${ATTACK_RATIOS:-0.05 0.10 0.15}"
nr_pairs_raw="${NR_PAIRS:-8:4 12:2 12:4}"

read -r -a datasets <<< "$datasets_raw"
read -r -a attacks <<< "$attacks_raw"
read -r -a attack_ratios <<< "$attack_ratios_raw"
read -r -a nr_pairs <<< "$nr_pairs_raw"

default_max_new_tokens_map="8:4=600 12:2=512 12:4=900"
max_new_tokens_map="${MAX_NEW_TOKENS_MAP:-$default_max_new_tokens_map}"
max_physical_blocks=0
for nr_pair_for_budget in "${nr_pairs[@]}"; do
  n_for_budget="${nr_pair_for_budget%%:*}"
  r_for_budget="${nr_pair_for_budget##*:}"
  if [[ "$n_for_budget" =~ ^[0-9]+$ && "$r_for_budget" =~ ^[0-9]+$ ]]; then
    physical_blocks=$((n_for_budget * r_for_budget))
    if [[ "$physical_blocks" -gt "$max_physical_blocks" ]]; then
      max_physical_blocks="$physical_blocks"
    fi
  fi
done
c4_max_samples="${C4_MAX_SAMPLES:-${MAX_SAMPLES:-500}}"
cnn_dailymail_max_samples="${CNN_DAILYMAIL_MAX_SAMPLES:-${MAX_SAMPLES:-200}}"
attack_seed="${ATTACK_SEED:-42}"
net_secret_bit_length="${NET_SECRET_BIT_LENGTH:-16}"
net_secret_seed="${NET_SECRET_SEED:-1203}"
force_rerun="${FORCE_RERUN:-false}"

ac_variant="${AC_VARIANT:-profiled_robust}"
ac_profile="${AC_PROFILE:-v5_syncblock}"
if [[ -n "${OUTPUT_ROOT:-}" ]]; then
  output_root="$OUTPUT_ROOT"
elif [[ "$ac_profile" == *"v6_syncblock"* ]]; then
  output_root="evaluation/results/bucketac_16bit_nr_robustness_v6"
else
  output_root="evaluation/results/bucketac_16bit_nr_robustness"
fi
state_dir="${STATE_DIR:-$output_root/_state}"
ac_m="${AC_M:-4}"
ac_precision_b="${AC_PRECISION_B:-8}"
ac_kmax="${AC_KMAX:-256}"
ac_v5_outer_code_k="${AC_V5_OUTER_CODE_K:-2}"
ac_block_symbol_bits="${AC_BLOCK_SYMBOL_BITS:-8}"
ac_anchor_length="${AC_ANCHOR_LENGTH:-6}"
ac_anchor_candidate_topk="${AC_ANCHOR_CANDIDATE_TOPK:-4}"
ac_block_local_crc_bits="${AC_BLOCK_LOCAL_CRC_BITS:-8}"
ac_layout_estimated_block_tokens="${AC_V5_LAYOUT_ESTIMATED_BLOCK_TOKENS:-18}"
ac_layout_jitter_tokens="${AC_V5_LAYOUT_JITTER_TOKENS:-2}"
ac_layout_search_radius="${AC_V5_LAYOUT_SEARCH_RADIUS:-24}"
ac_layout_fallback_radius="${AC_V5_LAYOUT_FALLBACK_RADIUS:-96}"
ac_v6_drift_history_size="${AC_V6_DRIFT_HISTORY_SIZE:-5}"
ac_v6_recovery_threshold="${AC_V6_RECOVERY_THRESHOLD:-3}"
ac_v6_fallback_candidate_topk="${AC_V6_FALLBACK_CANDIDATE_TOPK:-16}"
ac_v6_drift_min_verified_count="${AC_V6_DRIFT_MIN_VERIFIED_COUNT:-3}"
cuda_devices_raw="${BUCKETAC_ROBUST_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-3}}"
max_parallel="${MAX_PARALLEL:-}"
heartbeat_seconds="${HEARTBEAT_SECONDS:-3600}"
wait_poll_seconds="${WAIT_POLL_SECONDS:-30}"
launch_stagger_seconds="${LAUNCH_STAGGER_SECONDS:-0}"

mkdir -p "$state_dir" "$output_root/task_logs"
run_manifest="$state_dir/run_manifest.tsv"
if [[ ! -f "$run_manifest" ]]; then
  printf 'timestamp\tdataset\tn\tR\tattack\tratio\tmax_new_tokens\tcuda_visible_devices\tstatus\n' > "$run_manifest"
fi

IFS=',' read -r -a cuda_devices <<< "$cuda_devices_raw"
if [[ "${#cuda_devices[@]}" -lt 1 ]]; then
  echo "No CUDA devices configured." >&2
  exit 1
fi
if [[ -z "$max_parallel" ]]; then
  max_parallel="${#cuda_devices[@]}"
fi

echo "Run plan:"
echo "- datasets: ${datasets[*]}"
echo "- attacks: ${attacks[*]}"
echo "- attack ratios: ${attack_ratios[*]}"
echo "- (n,R) pairs: ${nr_pairs[*]}"
echo "- payload bits: $net_secret_bit_length"
echo "- AC profile: $ac_profile"
echo "- AC precision_B: $ac_precision_b"
echo "- anchor candidate topk: $ac_anchor_candidate_topk"
echo "- max physical blocks: $max_physical_blocks"
echo "- max_new_tokens map: $max_new_tokens_map"
echo "- layout estimated block tokens: $ac_layout_estimated_block_tokens"
if [[ "$ac_profile" == *"v6_syncblock"* ]]; then
  echo "- v6 drift history size: $ac_v6_drift_history_size"
  echo "- v6 recovery threshold: $ac_v6_recovery_threshold"
  echo "- v6 fallback candidate topk: $ac_v6_fallback_candidate_topk"
  echo "- v6 drift min verified count: $ac_v6_drift_min_verified_count"
fi
echo "- output root: $output_root"
echo "- CUDA devices: ${cuda_devices[*]}, max_parallel=$max_parallel"
echo "- heartbeat seconds: $heartbeat_seconds"
echo "- wait poll seconds: $wait_poll_seconds"
echo "- launch stagger seconds: $launch_stagger_seconds"

safe_name() {
  printf '%s' "$1" | tr -c 'A-Za-z0-9_.=-' '_'
}

max_samples_for_dataset() {
  local dataset="$1"
  if [[ "$dataset" == "c4" ]]; then
    printf '%s\n' "$c4_max_samples"
  elif [[ "$dataset" == "cnn_dailymail" ]]; then
    printf '%s\n' "$cnn_dailymail_max_samples"
  else
    printf '%s\n' "${MAX_SAMPLES:-200}"
  fi
}

max_new_tokens_for_pair() {
  local n_value="$1"
  local r_value="$2"
  local pair_key="${n_value}:${r_value}"
  local item

  if [[ -n "$max_new_tokens_map" ]]; then
    for item in $max_new_tokens_map; do
      if [[ "$item" == "${pair_key}="* ]]; then
        printf '%s\n' "${item#*=}"
        return 0
      fi
    done
  fi

  echo "No max_new_tokens configured for NR_PAIRS item '${pair_key}'. Set MAX_NEW_TOKENS_MAP to include '${pair_key}=VALUE'." >&2
  return 1
}

run_task() {
  local dataset="$1"
  local n_value="$2"
  local r_value="$3"
  local attack="$4"
  local ratio="$5"
  local max_samples="$6"
  local max_new_tokens_task="$7"
  local cuda_device="$8"
  local done_marker="$9"
  local started_marker="${10}"
  local failed_marker="${11}"
  local task_log="${12}"

  {
    echo "[Run] profile=$ac_profile dataset=$dataset n=$n_value R=$r_value attack=$attack ratio=$ratio max_samples=$max_samples max_new_tokens=$max_new_tokens_task cuda=$cuda_device"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tstarted\n' "$(date -Iseconds)" "$dataset" "$n_value" "$r_value" "$attack" "$ratio" "$max_new_tokens_task" "$cuda_device" >> "$run_manifest"
    printf 'started_at=%s\ndataset=%s\nn=%s\nR=%s\nattack=%s\nratio=%s\nmax_new_tokens=%s\ncuda_visible_devices=%s\n' \
      "$(date -Iseconds)" "$dataset" "$n_value" "$r_value" "$attack" "$ratio" "$max_new_tokens_task" "$cuda_device" > "$started_marker"
    rm -f "$failed_marker"
    ac_precision_args=()
    if [[ -n "$ac_precision_b" ]]; then
      ac_precision_args=(--ac_precision_B "$ac_precision_b")
    fi

    if CUDA_VISIBLE_DEVICES="$cuda_device" python evaluation/examples/assess_robustness.py \
      --algorithm ACArithmetic \
      --dataset "$dataset" \
      --attack "$attack" \
      --attack_ratio "$ratio" \
      --attack_seed "$attack_seed" \
      --max_samples "$max_samples" \
      --max_new_tokens "$max_new_tokens_task" \
      --device cuda \
      --ac_variant "$ac_variant" \
      --ac_profile "$ac_profile" \
      --ac_M "$ac_m" \
      "${ac_precision_args[@]}" \
      --ac_kmax "$ac_kmax" \
      --ac_robust_ablation full \
      --ac_v5_auto_length_params false \
      --ac_block_symbol_bits "$ac_block_symbol_bits" \
      --ac_v5_outer_code_k "$ac_v5_outer_code_k" \
      --ac_v5_outer_code_n "$n_value" \
      --ac_block_replicas "$r_value" \
      --ac_anchor_length "$ac_anchor_length" \
      --ac_anchor_candidate_topk "$ac_anchor_candidate_topk" \
      --ac_block_local_crc_bits "$ac_block_local_crc_bits" \
      --ac_v5_layout_estimated_block_tokens "$ac_layout_estimated_block_tokens" \
      --ac_v5_layout_jitter_tokens "$ac_layout_jitter_tokens" \
	      --ac_v5_layout_search_radius "$ac_layout_search_radius" \
	      --ac_v5_layout_fallback_radius "$ac_layout_fallback_radius" \
	      --ac_v6_drift_history_size "$ac_v6_drift_history_size" \
	      --ac_v6_recovery_threshold "$ac_v6_recovery_threshold" \
	      --ac_v6_fallback_candidate_topk "$ac_v6_fallback_candidate_topk" \
	      --ac_v6_drift_min_verified_count "$ac_v6_drift_min_verified_count" \
	      --ac_print_step_stats false \
      --net_secret_bit_length "$net_secret_bit_length" \
      --net_secret_seed "$net_secret_seed" \
      --output_root "$output_root" \
      --cuda_visible_devices "$cuda_device"; then
      printf 'completed_at=%s\ndataset=%s\nn=%s\nR=%s\nattack=%s\nratio=%s\nmax_new_tokens=%s\ncuda_visible_devices=%s\n' \
        "$(date -Iseconds)" "$dataset" "$n_value" "$r_value" "$attack" "$ratio" "$max_new_tokens_task" "$cuda_device" > "$done_marker"
      rm -f "$started_marker" "$failed_marker"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdone\n' "$(date -Iseconds)" "$dataset" "$n_value" "$r_value" "$attack" "$ratio" "$max_new_tokens_task" "$cuda_device" >> "$run_manifest"
      echo "[Done] profile=$ac_profile dataset=$dataset n=$n_value R=$r_value attack=$attack ratio=$ratio cuda=$cuda_device"
    else
      status=$?
      printf 'failed_at=%s\nexit_code=%s\ndataset=%s\nn=%s\nR=%s\nattack=%s\nratio=%s\nmax_new_tokens=%s\ncuda_visible_devices=%s\n' \
        "$(date -Iseconds)" "$status" "$dataset" "$n_value" "$r_value" "$attack" "$ratio" "$max_new_tokens_task" "$cuda_device" > "$failed_marker"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tfailed\n' "$(date -Iseconds)" "$dataset" "$n_value" "$r_value" "$attack" "$ratio" "$max_new_tokens_task" "$cuda_device" >> "$run_manifest"
      echo "[Failed] profile=$ac_profile dataset=$dataset n=$n_value R=$r_value attack=$attack ratio=$ratio cuda=$cuda_device exit=$status" >&2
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
  local waited=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep "$wait_poll_seconds"
    waited=$((waited + wait_poll_seconds))
    if [[ "$heartbeat_seconds" =~ ^[0-9]+$ && "$heartbeat_seconds" -gt 0 && $((waited % heartbeat_seconds)) -lt wait_poll_seconds ]] && kill -0 "$pid" 2>/dev/null; then
      echo "[Still Running] ${waited}s $label"
    fi
  done
  if wait "$pid"; then
    echo "[Completed] $label"
  else
    status=$?
    echo "[Failed Task] $label exit=$status" >&2
    failures=$((failures + 1))
  fi
  pids=("${pids[@]:1}")
  pid_labels=("${pid_labels[@]:1}")
}

for dataset in "${datasets[@]}"; do
  max_samples="$(max_samples_for_dataset "$dataset")"
  for nr_pair in "${nr_pairs[@]}"; do
    n_value="${nr_pair%%:*}"
    r_value="${nr_pair##*:}"
    if [[ -z "$n_value" || -z "$r_value" || "$n_value" == "$nr_pair" ]]; then
      echo "Invalid NR_PAIRS item '$nr_pair'; expected n:R, e.g. 8:4." >&2
      exit 1
    fi

	    for attack in "${attacks[@]}"; do
	      for ratio in "${attack_ratios[@]}"; do
	        max_new_tokens_task="$(max_new_tokens_for_pair "$n_value" "$r_value")"
	        marker_profile_suffix=""
	        if [[ "$ac_profile" == *"v6_syncblock"* ]]; then
	          marker_profile_suffix="_${ac_profile}_dh${ac_v6_drift_history_size}_rt${ac_v6_recovery_threshold}_ft${ac_v6_fallback_candidate_topk}_dm${ac_v6_drift_min_verified_count}"
	        fi
	        marker_name="$(safe_name "${dataset}_ACArithmetic_16bit${marker_profile_suffix}_n${n_value}_R${r_value}_${attack}_${ratio}_max${max_new_tokens_task}_blk${ac_layout_estimated_block_tokens}_p${ac_precision_b}_topk${ac_anchor_candidate_topk}_sr${ac_layout_search_radius}_fb${ac_layout_fallback_radius}")"
        done_marker="$state_dir/${marker_name}.done"
        started_marker="$state_dir/${marker_name}.started"
        failed_marker="$state_dir/${marker_name}.failed"
        task_log="$output_root/task_logs/${marker_name}.log"

        if [[ "$force_rerun" != "true" && -f "$done_marker" ]]; then
	          echo "[Skip] profile=$ac_profile dataset=$dataset n=$n_value R=$r_value attack=$attack ratio=$ratio already completed"
          continue
        fi

        cuda_device="${cuda_devices[$((device_index % ${#cuda_devices[@]}))]}"
        device_index=$((device_index + 1))
	        label="profile=$ac_profile dataset=$dataset n=$n_value R=$r_value attack=$attack ratio=$ratio max_new_tokens=$max_new_tokens_task cuda=$cuda_device"
	        echo "[Launch] $label"
	        echo "[Task Log] $task_log"
	        run_task "$dataset" "$n_value" "$r_value" "$attack" "$ratio" "$max_samples" "$max_new_tokens_task" "$cuda_device" \
	          "$done_marker" "$started_marker" "$failed_marker" "$task_log" &
	        pids+=("$!")
	        pid_labels+=("$label")
	        if [[ "$launch_stagger_seconds" =~ ^[0-9]+$ && "$launch_stagger_seconds" -gt 0 ]]; then
	          sleep "$launch_stagger_seconds"
	        fi

	        if [[ "${#pids[@]}" -ge "$max_parallel" ]]; then
          wait_for_one_slot
        fi
      done
    done
  done
done

while [[ "${#pids[@]}" -gt 0 ]]; do
  wait_for_one_slot
done

if ((failures > 0)); then
  echo "[DONE_WITH_FAILURES] $failures run(s) failed. See task logs under $output_root/task_logs and markers under $state_dir."
  exit 1
fi

echo "[DONE] All BucketAC 16-bit robustness n/R runs completed successfully."
