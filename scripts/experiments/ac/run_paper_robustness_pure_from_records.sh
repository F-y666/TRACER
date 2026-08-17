#!/usr/bin/env bash
set -Eeuo pipefail

# Re-run the complete 16-bit paper robustness matrix without generation.
# All logs, sample records, metrics, manifests, and paper-ready CSVs are kept
# under one evaluation/results/AC directory.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

SOURCE_ROOT="${SOURCE_ROOT:-evaluation/results/AC}"
RUN_ROOT="${RUN_ROOT:-evaluation/results/AC/paper_robustness_pure_reuse_$(date +%Y%m%d-%H%M%S)}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
ATTACK_SEED="${ATTACK_SEED:-42}"
GPU_IDS_TEXT="${GPU_IDS_TEXT:-4 5 6 7}"
read -r -a GPU_IDS <<< "${GPU_IDS_TEXT}"
# Blind (payload-agnostic) detection rates used for the paper wrong-acceptance
# tables. Values must be present in JOBS (0.05, 0.10, 0.15). Override, e.g.
# BLIND_RATES_TEXT="0.15", to compute only one rate. The same rates are passed
# to summarize_paper_robustness.py so each rate gets its own table.
BLIND_RATES_TEXT="${BLIND_RATES_TEXT:-0.10}"
read -r -a BLIND_RATES <<< "${BLIND_RATES_TEXT}"
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/manifests"
RUN_ROOT="$(cd "${RUN_ROOT}" && pwd)"
exec > >(tee -a "${RUN_ROOT}/logs/launcher.log") 2>&1

JOBS=(
  "word_delete_pure:0.05" "word_delete_pure:0.10" "word_delete_pure:0.15"
  "word_add_pure:0.05" "word_add_pure:0.10" "word_add_pure:0.15"
  "synonym_replace_pure:0.05" "synonym_replace_pure:0.10" "synonym_replace_pure:0.15"
  "copy_paste_pure:0.05" "copy_paste_pure:0.10" "copy_paste_pure:0.15"
)

# One complete pre-attack corpus per algorithm/configuration/dataset.
# The runner reads watermarked_text, never watermarked_text_edited.
WORKERS=(
  "BucketAC_n8_R2|ACArithmetic|c4|robustness/20260501-130528_ACArithmetic_c4|8|2|24|96|blind"
  "BucketAC_n8_R2|ACArithmetic|cnn_dailymail|robustness/20260505-114734_ACArithmetic_cnn_dailymail|8|2|24|96|blind"
  "SegmentWM|SegmentWM|c4|robustness/20260519-115300_SegmentWM_c4|0|0|0|0|blind"
  "SegmentWM|SegmentWM|cnn_dailymail|robustness/20260513-025703_SegmentWM_cnn_dailymail|0|0|0|0|blind"
  "MPAC|MPAC|c4|robustness/20260522-171422_MPAC_c4|0|0|0|0|blind"
  "MPAC|MPAC|cnn_dailymail|robustness/20260524-101741_MPAC_cnn_dailymail|0|0|0|0|blind"
  "BalanceMark|BalanceMark|c4|robustness/20260522-133100_BalanceMark_c4|0|0|0|0|blind"
  "BalanceMark|BalanceMark|cnn_dailymail|robustness/20260513-021933_BalanceMark_cnn_dailymail|0|0|0|0|blind"
  "WaterMod|WaterMod|c4|robustness/20260525-064531_WaterMod_c4|0|0|0|0|blind"
  "WaterMod|WaterMod|cnn_dailymail|robustness/20260526-114101_WaterMod_cnn_dailymail|0|0|0|0|blind"
  "BucketAC_n12_R2|ACArithmetic|c4|bucketac_16bit_nr12_r2_v5_full_attacks/robustness/20260618-125358_ACArithmetic_c4|12|2|30|64|verification"
  "BucketAC_n12_R2|ACArithmetic|cnn_dailymail|bucketac_16bit_nr12_r2_v5_full_attacks/robustness/20260618-204430_ACArithmetic_cnn_dailymail|12|2|30|64|verification"
  "BucketAC_n8_R4|ACArithmetic|c4|bucketac_16bit_nr8_r4_v5_full_attacks/robustness/20260622-143929_ACArithmetic_c4|8|4|22|96|verification"
  "BucketAC_n8_R4|ACArithmetic|cnn_dailymail|bucketac_16bit_nr8_r4_v5_full_attacks/robustness/20260622-234401_ACArithmetic_cnn_dailymail|8|4|22|96|verification"
  "BucketAC_n12_R4|ACArithmetic|c4|bucketac_16bit_nr12_r4_v5_full_attacks/robustness/20260622-190654_ACArithmetic_c4|12|4|30|96|verification"
  "BucketAC_n12_R4|ACArithmetic|cnn_dailymail|bucketac_16bit_nr12_r4_v5_full_attacks/robustness/20260623-081326_ACArithmetic_cnn_dailymail|12|4|30|96|verification"
)

on_error() {
  local code=$?
  echo "[ERROR] line ${BASH_LINENO[0]}: command failed (exit=${code})" >&2
  exit "${code}"
}
trap on_error ERR

printf "algorithm,dataset,source_records\n" > "${RUN_ROOT}/manifests/source_records.csv"
for worker in "${WORKERS[@]}"; do
  IFS="|" read -r label algorithm dataset source_dir ac_n ac_r search_radius fallback_radius blind_mode <<< "${worker}"
  source_csv="${SOURCE_ROOT}/${source_dir}/sample_records.csv"
  source_config="${SOURCE_ROOT}/${source_dir}/config.json"
  if [[ ! -s "${source_csv}" || ! -s "${source_config}" ]]; then
    echo "[Missing source] ${source_csv} or ${source_config}" >&2
    exit 2
  fi
  printf "%s,%s,%s\n" "${label}" "${dataset}" "${source_csv}" \
    >> "${RUN_ROOT}/manifests/source_records.csv"
done

run_worker() {
  local spec="$1"
  local gpu="$2"
  IFS="|" read -r label algorithm dataset source_dir ac_n ac_r search_radius fallback_radius blind_mode <<< "${spec}"
  local source_csv="${SOURCE_ROOT}/${source_dir}/sample_records.csv"
  local log="${RUN_ROOT}/logs/${label}_${dataset}.log"
  local sample_args=()
  if [[ -n "${MAX_SAMPLES}" ]]; then
    sample_args=(--max-samples "${MAX_SAMPLES}")
  fi
  local blind_args=(--no-blind)
  if [[ "${blind_mode}" == "blind" ]]; then
    blind_args=(--blind-rates "${BLIND_RATES[@]}")
  fi
  echo "[Launch] GPU ${gpu}: ${label}/${dataset}"
  CUDA_VISIBLE_DEVICES="${gpu}" python -u \
    evaluation/examples/assess_robustness_from_clean_records.py \
    --algorithm "${algorithm}" \
    --result-label "${label}" \
    --dataset "${dataset}" \
    --source-records "${source_csv}" \
    --jobs "${JOBS[@]}" \
    --output-root "${RUN_ROOT}" \
    --device cuda \
    --attack-seed "${ATTACK_SEED}" \
    --ac-n "${ac_n}" \
    --ac-r "${ac_r}" \
    --search-radius "${search_radius}" \
    --fallback-radius "${fallback_radius}" \
    "${blind_args[@]}" \
    "${sample_args[@]}" > "${log}" 2>&1
}

if ((BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1))); then
  echo "This dynamic GPU scheduler requires Bash 5.1 or newer (wait -n -p)." >&2
  exit 2
fi

echo "[Output] ${RUN_ROOT}"
echo "[Queue] ${#WORKERS[@]} workers on GPUs ${GPU_IDS[*]}."
declare -A PID_TO_GPU=()
declare -A PID_TO_LABEL=()
next_worker=0
worker_failures=0

launch_next_on_gpu() {
  local gpu="$1"
  local spec="${WORKERS[$next_worker]}"
  local label algorithm dataset rest
  IFS="|" read -r label algorithm dataset rest <<< "${spec}"
  run_worker "${spec}" "${gpu}" &
  local pid=$!
  PID_TO_GPU["${pid}"]="${gpu}"
  PID_TO_LABEL["${pid}"]="${label}/${dataset}"
  next_worker=$((next_worker + 1))
}

for gpu in "${GPU_IDS[@]}"; do
  if ((next_worker >= ${#WORKERS[@]})); then
    break
  fi
  launch_next_on_gpu "${gpu}"
done

while ((${#PID_TO_GPU[@]} > 0)); do
  finished_pid=""
  if wait -n -p finished_pid; then
    status=0
  else
    status=$?
  fi
  if [[ -z "${finished_pid}" || -z "${PID_TO_GPU[$finished_pid]+x}" ]]; then
    echo "[Scheduler error] Could not identify the completed worker." >&2
    exit 2
  fi
  gpu="${PID_TO_GPU[$finished_pid]}"
  label="${PID_TO_LABEL[$finished_pid]}"
  unset "PID_TO_GPU[$finished_pid]" "PID_TO_LABEL[$finished_pid]"
  if ((status == 0)); then
    echo "[Worker done] GPU ${gpu}: ${label}"
  else
    echo "[Worker failed] GPU ${gpu}: ${label}, exit=${status}" >&2
    worker_failures=$((worker_failures + 1))
  fi
  if ((next_worker < ${#WORKERS[@]})); then
    launch_next_on_gpu "${gpu}"
  fi
done

if ((worker_failures > 0)); then
  echo "${worker_failures} worker(s) failed; rerun to resume after fixing logs." >&2
  exit 1
fi

python evaluation/examples/summarize_paper_robustness.py \
  --run-root "${RUN_ROOT}" \
  --wrong-rates "${BLIND_RATES[@]}" > "${RUN_ROOT}/logs/summarize.log" 2>&1

echo "[Done] All outputs: ${RUN_ROOT}"
echo "[Paper CSVs] ${RUN_ROOT}/paper_tables"
