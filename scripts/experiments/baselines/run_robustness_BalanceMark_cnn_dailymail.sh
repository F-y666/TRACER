#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs/robustness"
mkdir -p "$LOG_DIR"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}" .sh)"
LOG_FILE="$LOG_DIR/${SCRIPT_NAME}_${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Log file: $LOG_FILE"

attacks=("word_delete_pure" "word_add_pure" "synonym_replace_pure" "copy_paste_pure")
ratios=("0.05" "0.1" "0.15")

for attack in "${attacks[@]}"; do
  for ratio in "${ratios[@]}"; do
    echo "Running algorithm=BalanceMark dataset=cnn_dailymail attack=$attack ratio=$ratio"

    python evaluation/examples/assess_robustness.py \
      --algorithm BalanceMark \
      --attack "$attack" \
      --attack_ratio "$ratio" \
      --dataset cnn_dailymail \
      --max_samples 200 \
      --max_new_tokens 300 \
      --net_secret_bit_length 16 \
      --net_secret_seed 1203 \
      --cuda_visible_devices 0,1,2,3,4,5,6,7
  done
done
