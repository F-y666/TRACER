#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

BASE_SCRIPT="${BASE_SCRIPT:-$SCRIPT_DIR/run_bucketac_16bit_nr_robustness_missing.sh}"
if [[ ! -f "$BASE_SCRIPT" ]]; then
  echo "Base script not found: $BASE_SCRIPT" >&2
  exit 1
fi

output_root="${OUTPUT_ROOT:-evaluation/results/bucketac_16bit_nr12_r2_v5_full_attacks}"
state_dir="${STATE_DIR:-$output_root/_state}"
summary_output="${SUMMARY_OUTPUT:-$output_root/robustness_summary.csv}"

echo "BucketAC v5 full attack run: n=12, R=2"
echo "- search radius: ${AC_V5_LAYOUT_SEARCH_RADIUS:-16}"
echo "- fallback radius: ${AC_V5_LAYOUT_FALLBACK_RADIUS:-64}"
echo "- output root: $output_root"

DATASETS="${DATASETS:-c4 cnn_dailymail}" \
ATTACKS="${ATTACKS:-word_delete_pure word_add_pure synonym_replace_pure copy_paste_pure}" \
ATTACK_RATIOS="${ATTACK_RATIOS:-0.05 0.10 0.15}" \
NR_PAIRS="12:2" \
AC_PROFILE="v5_syncblock" \
AC_PRECISION_B="${AC_PRECISION_B:-8}" \
AC_ANCHOR_CANDIDATE_TOPK="${AC_ANCHOR_CANDIDATE_TOPK:-4}" \
AC_V5_LAYOUT_SEARCH_RADIUS="${AC_V5_LAYOUT_SEARCH_RADIUS:-16}" \
AC_V5_LAYOUT_FALLBACK_RADIUS="${AC_V5_LAYOUT_FALLBACK_RADIUS:-64}" \
AC_V5_LAYOUT_ESTIMATED_BLOCK_TOKENS="${AC_V5_LAYOUT_ESTIMATED_BLOCK_TOKENS:-18}" \
MAX_NEW_TOKENS_MAP="${MAX_NEW_TOKENS_MAP:-8:4=600 12:2=512 12:4=900}" \
OUTPUT_ROOT="$output_root" \
STATE_DIR="$state_dir" \
BUCKETAC_ROBUST_CUDA_VISIBLE_DEVICES="${BUCKETAC_ROBUST_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-2,3}}" \
MAX_PARALLEL="${MAX_PARALLEL:-2}" \
LAUNCH_STAGGER_SECONDS="${LAUNCH_STAGGER_SECONDS:-10}" \
HEARTBEAT_SECONDS="${HEARTBEAT_SECONDS:-3600}" \
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-30}" \
FORCE_RERUN="${FORCE_RERUN:-false}" \
bash "$BASE_SCRIPT"

python evaluation/tools/summarize_bucketac_robustness_runs.py \
  --root "$output_root" \
  --output "$summary_output"

echo "[DONE] Summary: $summary_output"
