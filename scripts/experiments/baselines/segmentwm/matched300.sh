#!/usr/bin/env bash
set -euo pipefail

# Generation happens once per setting;
# robustness and quality reuse the exact clean records selected by clean_run.json.
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: [GPU_IDS="0,1"] [STAGE=all] bash scripts/experiments/baselines/segmentwm/matched300.sh

Fixed grid: C4 first 500 / CNN-DailyMail first 200 examples, 300-token upper
budget, 16/32/64/128 net payload bits, payload and generation seed 1203.
RS selection: paper policy, Rc=0.6, Rr=0.15, minimum feasible n, m in 2..8.
Environment:
  PYTHON_BIN       Python executable (default: python)
  GPU_IDS          Visible GPU IDs separated by commas or spaces (default: 0)
  STAGE            all | clean | robust | quality | summary (default: all)
  OUTPUT_ROOT      Result root (default: evaluation/results/segment)
  DRY_RUN          1 prints the planned work without creating files or loading models
  QUALITY_GPU_IDS  GPUs for one quality process; defaults to all GPU_IDS
  ATTACKS          Space/comma-separated replay attacks; default: word_delete_pure
                   word_add_pure synonym_replace_pure (optional: copy_paste_pure)

all runs clean + robust only. Quality is a separate, serial stage because its
14B PPL model can use several GPUs. Run STAGE=quality after clean completes.
Use STAGE=summary to refresh summary.csv without loading models.
Keep the complete result tree: each clean job's clean_run.json fixes its source.
Python output is unbuffered; clean and quality progress is written to stage logs.
HELP
  exit 0
fi
if (( $# )); then
  echo "Unexpected arguments; use --help. Configure this entry through environment variables." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
# Stage stdout is redirected to files. Flush it immediately so task/config
# messages are visible while generation and decoding are still in progress.
export PYTHONUNBUFFERED=1
GPU_IDS="${GPU_IDS:-0}"
STAGE="${STAGE:-all}"
OUTPUT_ROOT="${OUTPUT_ROOT:-evaluation/results/segment}"
DRY_RUN="${DRY_RUN:-0}"
ATTACKS="${ATTACKS:-word_delete_pure word_add_pure synonym_replace_pure}"
# Fix the main-result policy, even if the caller's environment used legacy.
export MARKLLM_SEGMENTWM_RS_POLICY=paper
case "${STAGE}" in all|clean|robust|quality|summary) ;; *) echo "Invalid STAGE=${STAGE}" >&2; exit 2 ;; esac
case "${DRY_RUN}" in 0|1) ;; *) echo "DRY_RUN must be 0 or 1" >&2; exit 2 ;; esac
read -r -a GPU_POOL <<< "${GPU_IDS//,/ }"
read -r -a ATTACK_LIST <<< "${ATTACKS//,/ }"
if (( ${#GPU_POOL[@]} == 0 || ${#ATTACK_LIST[@]} == 0 )); then
  echo "GPU_IDS and ATTACKS must not be empty." >&2
  exit 2
fi
QUALITY_GPU_IDS="${QUALITY_GPU_IDS:-${GPU_IDS}}"
read -r -a QUALITY_GPU_POOL <<< "${QUALITY_GPU_IDS//,/ }"
if (( ${#QUALITY_GPU_POOL[@]} == 0 )); then echo "QUALITY_GPU_IDS must not be empty." >&2; exit 2; fi
validate_gpu_ids() {
  local label="$1" id seen=" "
  shift
  for id in "$@"; do
    if [[ ! "${id}" =~ ^(0|[1-9][0-9]*)$ ]]; then
      echo "${label} must contain nonnegative GPU indices: ${id}" >&2
      exit 2
    fi
    if [[ "${seen}" == *" ${id} "* ]]; then
      echo "${label} contains a duplicate GPU index: ${id}" >&2
      exit 2
    fi
    seen+="${id} "
  done
}
validate_gpu_ids GPU_IDS "${GPU_POOL[@]}"
validate_gpu_ids QUALITY_GPU_IDS "${QUALITY_GPU_POOL[@]}"
QUALITY_VISIBLE="$(IFS=,; echo "${QUALITY_GPU_POOL[*]}")"
JOBS=(none:0)
for attack in "${ATTACK_LIST[@]}"; do
  case "${attack}" in word_delete_pure|word_add_pure|synonym_replace_pure|copy_paste_pure) ;;
    *) echo "Unsupported ATTACKS entry: ${attack}" >&2; exit 2 ;;
  esac
  for ratio in 0.05 0.10 0.15; do JOBS+=("${attack}:${ratio}"); done
done

print_command() { printf '[dry-run] '; printf '%q ' "$@"; printf '\n'; }

clean_job() { printf '%s/clean_detectability/jobs/%s_%sbit_clean' "${OUTPUT_ROOT}" "$1" "$2"; }
paper_rs() {
  case "$1" in
    16) echo 'n=6,k=4,m=4' ;; 32) echo 'n=6,k=4,m=8' ;;
    64) echo 'n=12,k=8,m=8' ;; 128) echo 'n=24,k=16,m=8' ;;
  esac
}

run_clean() {
  local dataset="$1" bits="$2" samples="$3" gpu="$4" job_root manifest log_path
  job_root="$(clean_job "${dataset}" "${bits}")"
  manifest="${job_root}/clean_run.json"
  log_path="${OUTPUT_ROOT}/clean_detectability/logs/${dataset}_${bits}bit_clean.log"
  if [[ "${DRY_RUN}" == 1 ]]; then
    echo "[dry-run] clean ${dataset} ${bits}bit: paper RS ($(paper_rs "${bits}")); minimum n under Rc=0.6,Rr=0.15,m<=8"
    echo "[dry-run] reuse valid ${manifest}, otherwise generate once (both seeds=1203; max_new_tokens=300)"
    print_command env "CUDA_VISIBLE_DEVICES=${gpu}" "${PYTHON_BIN}" evaluation/experiments/baselines/segmentwm/matched300_records.py generate "${dataset}" "${bits}" "${samples}" "${job_root}" "${manifest}"
    return
  fi
  mkdir -p "${job_root}" "$(dirname "${log_path}")"
  echo "[clean] ${dataset} ${bits}bit gpu=${gpu}; log=${log_path}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" evaluation/experiments/baselines/segmentwm/matched300_records.py generate "${dataset}" "${bits}" "${samples}" "${job_root}" "${manifest}" >>"${log_path}" 2>&1
}

source_path() {
  local manifest="$(clean_job "$1" "$2")/clean_run.json"
  if [[ "${DRY_RUN}" == 1 ]]; then
    printf '%s/detectability/<selected-run>/sample_records.csv' "$(clean_job "$1" "$2")"
    return
  fi
  "${PYTHON_BIN}" evaluation/experiments/baselines/segmentwm/matched300_records.py source_path "${manifest}" "$1" "$2" "$3"
}

run_robust() {
  local dataset="$1" bits="$2" samples="$3" gpu="$4" source log_path
  if [[ "${DRY_RUN}" == 1 ]]; then echo "[dry-run] replay ${dataset} ${bits}bit: require paper RS ($(paper_rs "${bits}")) in clean manifest and config"; fi
  source="$(source_path "${dataset}" "${bits}" "${samples}")"
  log_path="${OUTPUT_ROOT}/robustness_from_clean/logs/${dataset}_${bits}bit.log"
  local command=(env "CUDA_VISIBLE_DEVICES=${gpu}" "${PYTHON_BIN}"
    evaluation/experiments/examples/assess_robustness_from_clean_records.py
    --algorithm SegmentWM --dataset "${dataset}" --result-label "SegmentWM_${bits}bit"
    --source-records "${source}" --expected-samples "${samples}" --jobs "${JOBS[@]}"
    --attack-seed 42 --attack-scope completion --detection-context strip_prompt
    --no-blind --device cuda --output-root "${OUTPUT_ROOT}/robustness_from_clean")
  if [[ "${DRY_RUN}" == 1 ]]; then print_command "${command[@]}"; return; fi
  mkdir -p "$(dirname "${log_path}")"
  echo "[robust] ${dataset} ${bits}bit gpu=${gpu}; log=${log_path}"
  "${command[@]}" >>"${log_path}" 2>&1
}

run_quality() {
  local dataset="$1" bits="$2" samples="$3" source log_path
  if [[ "${DRY_RUN}" == 1 ]]; then echo "[dry-run] quality ${dataset} ${bits}bit: require paper RS ($(paper_rs "${bits}")) in clean manifest and config"; fi
  source="$(source_path "${dataset}" "${bits}" "${samples}")"
  log_path="${OUTPUT_ROOT}/text_quality/logs/${dataset}_${bits}bit_clean.log"
  local command=(env "CUDA_VISIBLE_DEVICES=${QUALITY_VISIBLE}" "${PYTHON_BIN}"
    evaluation/experiments/tools/standalone_ppl.py --input "$(dirname "${source}")"
    --metrics auto --max_records "${samples}" --raw_text --strip_prompt auto
    --ppl_model_path models/Qwen2.5-14B --bertscore_model_path models/bert-base-uncased
    --device cuda
    --output_root "${OUTPUT_ROOT}/text_quality/jobs/${dataset}_${bits}bit_clean")
  if [[ "${DRY_RUN}" == 1 ]]; then print_command "${command[@]}"; return; fi
  mkdir -p "$(dirname "${log_path}")"
  echo "[quality, serial] ${dataset} ${bits}bit GPUs=${QUALITY_VISIBLE}; log=${log_path}"
  "${command[@]}" >>"${log_path}" 2>&1
}

summarize() {
  if [[ "${DRY_RUN}" == 1 ]]; then echo "[dry-run] collect selected clean, replay and latest quality summaries -> ${OUTPUT_ROOT}/summary.csv"; return; fi
  "${PYTHON_BIN}" evaluation/experiments/baselines/segmentwm/matched300_records.py summarize "${OUTPUT_ROOT}"
}

CASES=()
for dataset in c4 cnn_dailymail; do
  for bits in 16 32 64 128; do CASES+=("${dataset}:${bits}"); done
done
run_worker() {
  local worker="$1" workers="$2" gpu="$3" index dataset bits samples
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
  for ((index=worker; index<${#CASES[@]}; index+=workers)); do
    IFS=: read -r dataset bits <<< "${CASES[index]}"
    samples=500; if [[ "${dataset}" == cnn_dailymail ]]; then samples=200; fi
    if [[ "${STAGE}" == all || "${STAGE}" == clean ]]; then run_clean "${dataset}" "${bits}" "${samples}" "${gpu}"; fi
    if [[ "${STAGE}" == all || "${STAGE}" == robust ]]; then run_robust "${dataset}" "${bits}" "${samples}" "${gpu}"; fi
  done
}

if [[ "${STAGE}" == quality ]]; then
  for cell in "${CASES[@]}"; do
    IFS=: read -r dataset bits <<< "${cell}"
    samples=500; if [[ "${dataset}" == cnn_dailymail ]]; then samples=200; fi
    run_quality "${dataset}" "${bits}" "${samples}"
  done
elif [[ "${STAGE}" != summary ]]; then
  echo "[SegmentWM] stage=${STAGE}; root=${OUTPUT_ROOT}; GPUs=${GPU_IDS}"
  echo "[SegmentWM] all runs clean + robust. Run STAGE=quality separately for serial 14B quality evaluation."
  workers=${#GPU_POOL[@]}; if (( workers > ${#CASES[@]} )); then workers=${#CASES[@]}; fi
  if [[ "${DRY_RUN}" == 1 ]]; then
    for ((worker=0; worker<workers; worker++)); do run_worker "${worker}" "${workers}" "${GPU_POOL[worker]}"; done
  else
    pids=()
    for ((worker=0; worker<workers; worker++)); do
      run_worker "${worker}" "${workers}" "${GPU_POOL[worker]}" &
      pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do if ! wait "${pid}"; then failed=1; fi; done
    if (( failed )); then echo "A worker failed; inspect stage logs before resuming." >&2; exit 1; fi
  fi
fi
summarize
