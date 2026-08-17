#!/usr/bin/env bash
set -Eeuo pipefail

# Phase 1: tune one shared 32-bit Full search radius on fixed 100+100 samples
# under 15% pure/local deletion.
# Phase 2: freeze that radius and reuse saved clean text for every robustness
# value required by Fig. 4, Table 6, and Table 7.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

SOURCE_ROOT="${SOURCE_ROOT:-evaluation/results/AC}"
RUN_ROOT="${RUN_ROOT:-evaluation/results/AC/paper_32bit_pure_reuse_grid_formal}"
BIT16_ROOT="${BIT16_ROOT:-evaluation/results/AC/paper_robustness_pure_reuse_formal}"
GPU_LIST="${GPU_LIST:-4 5}"
GRID_SAMPLES="${GRID_SAMPLES:-100}"
GRID_RADII="${GRID_RADII:-4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44 46 48}"
FALLBACK_RADIUS="${FALLBACK_RADIUS:-96}"
ATTACK_SEED="${ATTACK_SEED:-42}"
read -r -a GPU_IDS <<< "${GPU_LIST}"
read -r -a SEARCH_RADII <<< "${GRID_RADII}"

if ((${#GPU_IDS[@]} < 2)); then
  echo "This combined run requires two GPU ids; received: ${GPU_LIST}" >&2
  exit 2
fi
if ((${#SEARCH_RADII[@]} == 0)); then
  echo "GRID_RADII must contain at least one radius." >&2
  exit 2
fi
if ((BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1))); then
  echo "This dynamic GPU scheduler requires Bash 5.1 or newer (wait -n -p)." >&2
  exit 2
fi

mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/manifests"
RUN_ROOT="$(cd "${RUN_ROOT}" && pwd)"
LOG_ROOT="${RUN_ROOT}/logs"
MANIFEST="${RUN_ROOT}/manifests/source_records.csv"
GRID_ROOT="${RUN_ROOT}/window_grid_full32_local_delete15"
FROZEN_WINDOW="${RUN_ROOT}/manifests/frozen_search_radius.txt"
exec > >(tee -a "${LOG_ROOT}/launcher.log") 2>&1

python evaluation/tools/prepare_ac32_pure_reuse_manifest.py \
  --source-root "${SOURCE_ROOT}" \
  --output "${MANIFEST}"

FULL_JOBS=(
  "word_delete_pure:0.05" "word_delete_pure:0.10" "word_delete_pure:0.15"
  "word_add_pure:0.05" "word_add_pure:0.10" "word_add_pure:0.15"
  "synonym_replace_pure:0.05" "synonym_replace_pure:0.10" "synonym_replace_pure:0.15"
  "copy_paste_pure:0.05" "copy_paste_pure:0.10" "copy_paste_pure:0.15"
)
TEN_PERCENT_JOBS=(
  "word_delete_pure:0.10"
  "word_add_pure:0.10"
  "synonym_replace_pure:0.10"
  "copy_paste_pure:0.10"
)

WORKERS=()
GRID_WORKERS=()
while IFS=, read -r label dataset source_records source_attack robust_ablation \
  bucket_count anchor_length ac_n ac_r num_samples; do
  if [[ "${label}" == "label" ]]; then
    continue
  fi
  WORKERS+=("${label}|${dataset}|${source_records}|${ac_n}|${ac_r}")
  if [[ "${label}" == "Full32" ]]; then
    GRID_WORKERS+=("${label}|${dataset}|${source_records}|${ac_n}|${ac_r}")
  fi
done < "${MANIFEST}"

if ((${#WORKERS[@]} != 22 || ${#GRID_WORKERS[@]} != 2)); then
  echo "Expected 22 formal workers and 2 Full32 grid workers; found " \
    "${#WORKERS[@]} and ${#GRID_WORKERS[@]}." >&2
  exit 2
fi

on_error() {
  local code=$?
  echo "[ERROR] line ${BASH_LINENO[0]}: command failed (exit=${code})" >&2
  exit "${code}"
}
trap on_error ERR

run_grid_worker() {
  local spec="$1"
  local gpu="$2"
  local label dataset source_records ac_n ac_r
  IFS="|" read -r label dataset source_records ac_n ac_r <<< "${spec}"
  local output_dir="${GRID_ROOT}/workers/${label}/${dataset}"
  local log="${LOG_ROOT}/window_grid_${label}_${dataset}.log"
  echo "[Grid launch] GPU ${gpu}: ${label}/${dataset}, radii=${SEARCH_RADII[*]}"
  CUDA_VISIBLE_DEVICES="${gpu}" python -u \
    evaluation/examples/rescore_extended_ac_window_grid.py \
    --result-label "${label}" \
    --source-records "${source_records}" \
    --dataset "${dataset}" \
    --ac-n "${ac_n}" \
    --ac-r "${ac_r}" \
    --search-radii "${SEARCH_RADII[@]}" \
    --fallback-radius "${FALLBACK_RADIUS}" \
    --attacks word_delete_pure \
    --attack-ratio 0.15 \
    --attack-seed "${ATTACK_SEED}" \
    --max-samples "${GRID_SAMPLES}" \
    --output-dir "${output_dir}" \
    --device cuda > "${log}" 2>&1
}

echo "[Phase 1/2] Full32 window grid on fixed C4/CNN subsets."
mkdir -p "${GRID_ROOT}/workers"
grid_pids=()
for index in 0 1; do
  run_grid_worker "${GRID_WORKERS[$index]}" "${GPU_IDS[$index]}" &
  grid_pids+=("$!")
done
grid_failures=0
for pid in "${grid_pids[@]}"; do
  if ! wait "${pid}"; then
    grid_failures=$((grid_failures + 1))
  fi
done
if ((grid_failures > 0)); then
  echo "${grid_failures} grid worker(s) failed; checkpoints are resumable." >&2
  exit 1
fi

python evaluation/tools/summarize_extended_ac_window_grid.py \
  --root "${GRID_ROOT}" \
  --expected-setting-count 2 \
  --plateau-tolerance 0.005 \
  --prefer-smallest-radius > "${LOG_ROOT}/window_grid_summarize.log" 2>&1

if [[ ! -s "${GRID_ROOT}/selected_radius.txt" ]]; then
  echo "Window grid did not produce selected_radius.txt." >&2
  exit 2
fi
SELECTED_RADIUS="$(tr -d '[:space:]' < "${GRID_ROOT}/selected_radius.txt")"
if [[ ! "${SELECTED_RADIUS}" =~ ^[0-9]+$ ]] \
  || ((SELECTED_RADIUS < 0 || SELECTED_RADIUS > FALLBACK_RADIUS)); then
  echo "Invalid selected radius: ${SELECTED_RADIUS}" >&2
  exit 2
fi
if [[ -s "${FROZEN_WINDOW}" ]]; then
  PREVIOUS_RADIUS="$(tr -d '[:space:]' < "${FROZEN_WINDOW}")"
  if [[ "${PREVIOUS_RADIUS}" != "${SELECTED_RADIUS}" ]]; then
    echo "Frozen radius=${PREVIOUS_RADIUS}, but current grid selects " \
      "${SELECTED_RADIUS}. Refusing to mix windows in one formal root." >&2
    exit 2
  fi
else
  printf "%s\n" "${SELECTED_RADIUS}" > "${FROZEN_WINDOW}"
fi
echo "[Window frozen] search=${SELECTED_RADIUS}, fallback=${FALLBACK_RADIUS}"

run_worker() {
  local spec="$1"
  local gpu="$2"
  local label dataset source_records ac_n ac_r
  IFS="|" read -r label dataset source_records ac_n ac_r <<< "${spec}"
  local log="${LOG_ROOT}/${label}_${dataset}.log"
  local jobs=("${TEN_PERCENT_JOBS[@]}")
  if [[ "${label}" == "Full32" ]]; then
    jobs=("${FULL_JOBS[@]}")
  fi
  local nr_args=()
  if ((ac_n > 0 && ac_r > 0)); then
    nr_args=(--ac-n "${ac_n}" --ac-r "${ac_r}")
  fi

  echo "[Launch] GPU ${gpu}: ${label}/${dataset}, window=${SELECTED_RADIUS}/${FALLBACK_RADIUS}"
  CUDA_VISIBLE_DEVICES="${gpu}" python -u \
    evaluation/examples/assess_robustness_from_clean_records.py \
    --algorithm ACArithmetic \
    --result-label "${label}" \
    --dataset "${dataset}" \
    --source-records "${source_records}" \
    --jobs "${jobs[@]}" \
    --output-root "${RUN_ROOT}" \
    --device cuda \
    --attack-seed "${ATTACK_SEED}" \
    --search-radius "${SELECTED_RADIUS}" \
    --fallback-radius "${FALLBACK_RADIUS}" \
    --no-blind \
    "${nr_args[@]}" > "${log}" 2>&1
}

echo "[Phase 2/2] Formal Fig. 4 / Table 6 / Table 7 matrix."
echo "[Output] ${RUN_ROOT}"
echo "[Queue] ${#WORKERS[@]} workers on GPUs ${GPU_IDS[*]}."
declare -A PID_TO_GPU=()
declare -A PID_TO_LABEL=()
next_worker=0
worker_failures=0

launch_next_on_gpu() {
  local gpu="$1"
  local spec="${WORKERS[$next_worker]}"
  local label dataset rest
  IFS="|" read -r label dataset rest <<< "${spec}"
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
  echo "${worker_failures} worker(s) failed; completed jobs remain resumable." >&2
  exit 1
fi

python evaluation/tools/summarize_ac32_paper_robustness.py \
  --run-root "${RUN_ROOT}" \
  --bit16-root "${BIT16_ROOT}" > "${LOG_ROOT}/summarize.log" 2>&1

echo "[Done] All outputs: ${RUN_ROOT}"
echo "[Window] search=${SELECTED_RADIUS}, fallback=${FALLBACK_RADIUS}"
echo "[Paper CSVs] ${RUN_ROOT}/paper_tables"
