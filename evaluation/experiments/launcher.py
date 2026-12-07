"""Shared runners for the paper's experiment launchers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from evaluation.dataset import DATASET_SPECS


REPO = Path(__file__).resolve().parents[2]
DATASETS = {"c4": 500, "cnn_dailymail": 200}
BITS = (16, 32, 64, 128)
ATTACKS = ("word_delete_pure", "word_add_pure", "synonym_replace_pure", "copy_paste_pure")
RATES = (.05, .10, .15)


def positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def run(command: list[str], *, dry_run: bool, gpus: str | None = None, record_root: Path | None = None):
    env = dict(os.environ)
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    prefix = f"CUDA_VISIBLE_DEVICES={shlex.quote(gpus)} " if gpus is not None else ""
    print(prefix + shlex.join(command), flush=True)
    if dry_run:
        return record_root / "detectability/<run-id>/sample_records.jsonl" if record_root else None
    if record_root is None:
        subprocess.run(command, cwd=REPO, env=env, check=True)
        return None
    result = None
    with subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("[Result Dir] "):
                result = Path(line.removeprefix("[Result Dir] ").strip()) / "sample_records.jsonl"
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, command)
    if result is None or not result.is_file():
        raise FileNotFoundError(f"Generation records missing below {record_root}")
    return result


def evaluator(name: str) -> list[str]:
    return [sys.executable, "-u", f"evaluation/experiments/examples/{name}.py"]


def selected_datasets(args):
    return (args.dataset,) if args.dataset else DATASETS


def generation_args(args, dataset, bits, budget, root, algorithm="tracer"):
    spec = DATASET_SPECS[dataset]
    return [
        "--algorithm", algorithm, "--dataset", dataset, "--device", "cuda",
        "--model_path", args.model or spec["model_path"],
        "--data_path", args.data or spec["data_path"],
        "--max_samples", str(args.samples or DATASETS[dataset]), "--max_new_tokens", str(budget),
        "--net_secret_bit_length", str(bits), "--net_secret_seed", "1203",
        "--output_root", str(root),
    ]


def source_records(path):
    if path.is_dir():
        records = path / "sample_records.jsonl"
        if not records.is_file():
            records = path / "sample_records.csv"
    else:
        records = path
    if not records.is_file():
        raise FileNotFoundError(records)
    config = json.loads(records.with_name("config.json").read_text(encoding="utf-8"))
    return records, config


def quality(args):
    for source in args.records:
        records, config = source_records(source)
        if config["dataset"] == "c4":
            metrics = args.metrics or "ppl,log_diversity"
            model = ["--ppl_model_path", args.ppl_model]
        else:
            metrics = args.metrics or "rougeL,bertscore"
            model = ["--bertscore_model_path", args.bertscore_model]
        command = evaluator("assess_quality_from_records") + [
            "--input", str(records), "--metrics", metrics, "--strip_prompt", "auto",
            "--device", args.device, "--output_root", str(args.output_root), *model,
        ]
        if args.max_samples is not None:
            command.extend(["--max_records", str(args.max_samples)])
        run(command, dry_run=args.dry_run, gpus=args.gpus)
