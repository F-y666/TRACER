# Reproducibility Artifact

This repository contains the implementation and experiment drivers needed to
evaluate the paper's multi-bit LLM watermarking method and its four baselines:
BalanceMark, MPAC, SegmentWM, and WaterMod.

The repository intentionally excludes model checkpoints, evaluation datasets,
prior experiment outputs, caches, logs, and virtual environments.  Those
resources must be obtained separately as described below.

## Contents

- `watermark/ac_arithmetic/`: the ACArithmetic implementation. The public
  entry point is `ac_arithmetic_final.py`; historical entry points and
  development copies are not included.
- `watermark/{balance_mark,mpac,segmentwm,watermod}/`: implementations of the
  four baselines used in the paper.
- `config/`: configurations for the proposed method and baselines.
- `evaluation/`: generation, robustness, detectability, calibration, and
  result-summary utilities used by the supplied experiment drivers.
- `scripts/experiments/ac/`: ACArithmetic robustness, window-grid, rescoring,
  and paper-table drivers.
- `scripts/experiments/baselines/`: robustness drivers for each baseline on
  C4 and CNN/DailyMail.

Some supporting files under `watermark/ac_arithmetic/` provide shared coding
and decoding primitives imported by the public entry point. They are not
alternate ACArithmetic implementations.

## Environment

The experiments require Python 3.10+ and a CUDA-capable PyTorch installation
for the paper-scale runs.  Create an environment, install a PyTorch build
appropriate for the local CUDA version, and then install the remaining
packages:

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

The exact PyTorch index URL must match the local CUDA environment.  CPU runs
are useful for inspection and small tests, but paper-scale reproduction needs
one or more GPUs.

## External resources

No model weights or datasets are distributed with this artifact.  Before a
generation-based run, obtain the model checkpoint and the C4 and
CNN/DailyMail evaluation files permitted by their respective licenses.  Place
them outside the repository (recommended), then pass their locations through
the `--model_path` and `--data_path` options accepted by the Python runners.

For example, a small ACArithmetic run can be launched with explicit paths:

```bash
python evaluation/examples/assess_robustness.py \
  --algorithm ACArithmetic \
  --dataset c4 \
  --model_path /path/to/model \
  --data_path /path/to/c4.json \
  --max_samples 10 \
  --max_new_tokens 300 \
  --attack word_delete_pure \
  --attack_ratio 0.10 \
  --device cuda
```

The test data formats are implemented in `evaluation/dataset.py`.  The
default paths in that file are placeholders and are not included in this
repository.

## Running the experiment drivers

Run all commands from the repository root.

The primary ACArithmetic robustness driver is:

```bash
bash scripts/experiments/ac/run_bucketac_16bit_nr_robustness_missing.sh
```

It accepts environment variables such as `DATASETS`, `NR_PAIRS`, `MAX_SAMPLES`,
`BUCKETAC_ROBUST_CUDA_VISIBLE_DEVICES`, and `OUTPUT_ROOT`.  For a small smoke
run, for example:

```bash
DATASETS=c4 NR_PAIRS=8:4 MAX_SAMPLES=10 \
BUCKETAC_ROBUST_CUDA_VISIBLE_DEVICES=0 \
bash scripts/experiments/ac/run_bucketac_16bit_nr_robustness_missing.sh
```

The parameter-search and full-attack drivers are in the same directory.
The four baseline drivers are named
`run_robustness_<baseline>_<dataset>.sh`.  Their default GPU IDs are those
used in the original experiment environment; override `CUDA_VISIBLE_DEVICES`
or edit the command-line option before running on another machine.

`run_paper_robustness_pure_from_records.sh` and
`run_ac32_paper_robustness_pure_reuse.sh` are re-scoring workflows.  They
require prior, locally generated `sample_records.csv` files and therefore do
not ship runnable input records in this artifact.

## Outputs

All generated files are written below `evaluation/results/` by default.  This
directory is ignored by Git so that generated text, intermediate records,
logs, and paper results are never accidentally added to a release.

## Licenses

The included toolkit code retains its original Apache-2.0 license in
`LICENSE`.  The generalized Reed--Solomon dependency retains its own license
at `generalizedReedSolomon/LICENSE`.
