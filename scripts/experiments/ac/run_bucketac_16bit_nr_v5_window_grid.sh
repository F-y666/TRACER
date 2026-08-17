#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

BASE_SCRIPT="${BASE_SCRIPT:-$SCRIPT_DIR/run_bucketac_16bit_nr_robustness_missing.sh}"
if [[ ! -x "$BASE_SCRIPT" && ! -f "$BASE_SCRIPT" ]]; then
  echo "Base script not found: $BASE_SCRIPT" >&2
  exit 1
fi

LOG_DIR="$SCRIPT_DIR/logs/bucketac_16bit_nr_v5_window_grid"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/window_grid_${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

datasets_raw="${GRID_DATASETS:-c4 cnn_dailymail}"
attacks_raw="${GRID_ATTACKS:-word_delete_pure}"
attack_ratios_raw="${GRID_ATTACK_RATIOS:-0.15}"
nr_pairs_raw="${GRID_NR_PAIRS:-8:4 12:2 12:4}"
search_radii_raw="${GRID_SEARCH_RADII:-12 16 20 24 28 32 36 40 44}"
fallback_radii_raw="${GRID_FALLBACK_RADII:-48 64 80 96}"
output_base="${GRID_OUTPUT_BASE:-evaluation/results/bucketac_16bit_nr_v5_window_grid}"
grid_max_samples="${GRID_MAX_SAMPLES:-100}"

read -r -a datasets <<< "$datasets_raw"
read -r -a attacks <<< "$attacks_raw"
read -r -a attack_ratios <<< "$attack_ratios_raw"
read -r -a nr_pairs <<< "$nr_pairs_raw"
read -r -a search_radii <<< "$search_radii_raw"
read -r -a fallback_radii <<< "$fallback_radii_raw"

cuda_devices="${BUCKETAC_ROBUST_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-2,3}}"
max_parallel="${MAX_PARALLEL:-2}"
launch_stagger_seconds="${LAUNCH_STAGGER_SECONDS:-10}"
heartbeat_seconds="${HEARTBEAT_SECONDS:-3600}"
force_rerun="${FORCE_RERUN:-false}"

mkdir -p "$output_base"
manifest="$output_base/grid_manifest.tsv"
if [[ ! -f "$manifest" ]]; then
  printf 'timestamp\tnr_pair\tsearch_radius\tfallback_radius\toutput_root\tstatus\n' > "$manifest"
fi

total_runs=$((${#nr_pairs[@]} * ${#search_radii[@]} * ${#fallback_radii[@]}))

echo "Log file: $LOG_FILE"
echo "Grid plan:"
echo "- datasets: ${datasets[*]}"
echo "- attacks: ${attacks[*]}"
echo "- attack ratios: ${attack_ratios[*]}"
echo "- (n,R) pairs: ${nr_pairs[*]}"
echo "- search_radius grid: ${search_radii[*]}"
echo "- fallback_radius grid: ${fallback_radii[*]}"
echo "- samples per dataset: $grid_max_samples"
echo "- output base: $output_base"
echo "- CUDA devices: $cuda_devices, max_parallel=$max_parallel"
echo "- launch stagger seconds: $launch_stagger_seconds"
echo "- parameter combinations: $total_runs"

combo_index=0
failures=0

for nr_pair in "${nr_pairs[@]}"; do
  n_value="${nr_pair%%:*}"
  r_value="${nr_pair##*:}"
  if [[ -z "$n_value" || -z "$r_value" || "$n_value" == "$nr_pair" ]]; then
    echo "Invalid GRID_NR_PAIRS item '$nr_pair'; expected n:R, e.g. 8:4." >&2
    exit 1
  fi

  for search_radius in "${search_radii[@]}"; do
    for fallback_radius in "${fallback_radii[@]}"; do
      combo_index=$((combo_index + 1))
      combo_output_root="$output_base/n${n_value}_R${r_value}/sr${search_radius}_fb${fallback_radius}"
      combo_state_dir="$combo_output_root/_state"
      mkdir -p "$combo_output_root"

      echo
      echo "[Grid ${combo_index}/${total_runs}] n=$n_value R=$r_value search=$search_radius fallback=$fallback_radius"
      echo "[Output] $combo_output_root"
      printf '%s\t%s\t%s\t%s\t%s\tstarted\n' \
        "$(date -Iseconds)" "$nr_pair" "$search_radius" "$fallback_radius" "$combo_output_root" >> "$manifest"

      if DATASETS="$datasets_raw" \
        ATTACKS="$attacks_raw" \
        ATTACK_RATIOS="$attack_ratios_raw" \
        NR_PAIRS="$nr_pair" \
        MAX_SAMPLES="$grid_max_samples" \
        C4_MAX_SAMPLES="${C4_MAX_SAMPLES:-$grid_max_samples}" \
        CNN_DAILYMAIL_MAX_SAMPLES="${CNN_DAILYMAIL_MAX_SAMPLES:-$grid_max_samples}" \
        AC_PROFILE="v5_syncblock" \
        AC_V5_LAYOUT_SEARCH_RADIUS="$search_radius" \
        AC_V5_LAYOUT_FALLBACK_RADIUS="$fallback_radius" \
        OUTPUT_ROOT="$combo_output_root" \
        STATE_DIR="$combo_state_dir" \
        BUCKETAC_ROBUST_CUDA_VISIBLE_DEVICES="$cuda_devices" \
        MAX_PARALLEL="$max_parallel" \
        LAUNCH_STAGGER_SECONDS="$launch_stagger_seconds" \
        HEARTBEAT_SECONDS="$heartbeat_seconds" \
        FORCE_RERUN="$force_rerun" \
        bash "$BASE_SCRIPT"; then
        printf '%s\t%s\t%s\t%s\t%s\tdone\n' \
          "$(date -Iseconds)" "$nr_pair" "$search_radius" "$fallback_radius" "$combo_output_root" >> "$manifest"
        echo "[Grid Done] n=$n_value R=$r_value search=$search_radius fallback=$fallback_radius"
      else
        status=$?
        failures=$((failures + 1))
        printf '%s\t%s\t%s\t%s\t%s\tfailed:%s\n' \
          "$(date -Iseconds)" "$nr_pair" "$search_radius" "$fallback_radius" "$combo_output_root" "$status" >> "$manifest"
        echo "[Grid Failed] n=$n_value R=$r_value search=$search_radius fallback=$fallback_radius exit=$status" >&2
      fi
    done
  done
done

summary_detail="$output_base/window_grid_summary_by_dataset.csv"
summary_aggregate="$output_base/window_grid_summary.csv"
echo
echo "[Summary] Collecting match rates from $output_base"
python evaluation/tools/summarize_bucketac_window_grid.py \
  --root "$output_base" \
  --detail-output "$summary_detail" \
  --aggregate-output "$summary_aggregate"
echo "[Summary] Detail: $summary_detail"
echo "[Summary] Aggregate: $summary_aggregate"

if ((failures > 0)); then
  echo "[GRID_DONE_WITH_FAILURES] $failures parameter combination(s) failed. See $manifest and logs under $LOG_DIR."
  exit 1
fi

echo "[GRID_DONE] All v5 window grid combinations completed successfully."
