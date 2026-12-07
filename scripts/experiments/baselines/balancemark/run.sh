#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "$BASH_SOURCE")" && pwd)"
cd "$script_dir/../../../.."
exec "${PYTHON_BIN:-python}" -m evaluation.baselines.experiments balancemark "$@"
