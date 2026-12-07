# TRACER: Multi-Bit Watermarking for LLMs via Bucket-Level Arithmetic Coding

## Project structure

| Path | Contents |
|---|---|
| `watermark/tracer/` and `config/tracer.json` | Generation, extraction, and default settings |
| `watermark/` and `config/` | Implementations and settings for MPAC, SegmentWM, BalanceMark, and WaterMod |
| `evaluation/experiments/` | Experiment protocols, evaluators, and aggregation |
| `scripts/experiments/tracer/` and `scripts/experiments/baselines/` | Shell launchers for TRACER and the four baselines |

## Environment

Use Python 3.11. Install a PyTorch build for your CUDA environment before installing the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

Run the examples from the repository root. Set `PYTHON_BIN` if your environment uses a different Python executable.

## Datasets and models

The repository ships with directory placeholders. Place your own copies at these paths, or pass `--data` and `--model` to the generation launcher.

| Dataset | Paper samples | JSON Lines file | Generation checkpoint |
|---|---:|---|---|
| C4 | 500 | `dataset/c4/processed_c4.json` | `models/Llama-3.1-8B` |
| CNN/DailyMail | 200 | `dataset/cnn_dailymail/test-00000-of-00001.jsonl` | `models/Qwen2.5-7B-Instruct` |

C4 rows use `prompt` and `reference_text`. CNN/DailyMail rows use `article` and `highlights`. Preserve the evaluation subset order. Place WordNet under `dataset/nltk_data/corpora/wordnet/` for synonym and concentrated insertion edits.

## Run experiments

Use `bash scripts/experiments/tracer/run.sh plan` to list the main, appendix, and rebuttal experiments. Each subcommand has `--help`. The baseline launchers are under `scripts/experiments/baselines/<method>/run.sh`. New TRACER runs are written under `evaluation/results/tracer/`.

### 6.2 Clean Recovery and Extraction Efficiency

TRACER selects the highest-logit candidate in the target bucket.

```bash
launcher=scripts/experiments/tracer/run.sh
bash "$launcher" clean --dataset c4 --bits 16 --gpus 0
```

### 6.3 Payload-Agnostic Detection Performance

Score generated pairs with the structural detector. Use `blind-detection --help` for baseline calibration and evaluation on a separate held-out negative split.

```bash
bash "$launcher" blind-detection --dataset c4 --bits 16 --gpus 0
```

### 6.4 Robustness under Editing Attacks

Generate the `n=8`, `R=2` layout. Use the reported `[Result Dir]` to locate the records and keep the adjacent `config.json` for replay.

```bash
bash "$launcher" clean --dataset c4 --bits 16 --n 8 --replicas 2 --gpus 0
bash "$launcher" local-edits --records /path/to/run/sample_records.jsonl
```

Use `--dataset cnn_dailymail` for CNN/DailyMail, or `robust-layouts` to generate all four robust configurations. For the rebuttal's synchronization experiments, pass both datasets' `n=8`, `R=2` records to `sync-edits`. The `security-audit` stage reuses those edits and draws its natural negatives from the two files printed in its help.
