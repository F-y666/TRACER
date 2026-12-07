"""Detection-only blind rescoring for existing robustness runs.

This script reuses attacked texts from ``sample_records.csv``.  It does not
regenerate watermarked text or rerun attacks.  One model is loaded once, then
all requested algorithms/runs for that model are rescored in blind mode.
Results are checkpointed per sample and can be resumed safely.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.transformers_config import TransformersConfig  # noqa: E402
from watermark.auto_watermark import AutoWatermark  # noqa: E402


THRESHOLDS = {
    "MPAC": {"fpr_1e-2": 6.592029584230902, "fpr_1e-3": 11.40646864203468},
    "SegmentWM": {"fpr_1e-2": 7.125920422339123, "fpr_1e-3": 10.998410565396938},
    "BalanceMark": {"fpr_1e-2": 0.32444284226152514, "fpr_1e-3": 0.45883146774112354},
    "WaterMod": {"fpr_1e-2": 26.298581418308192, "fpr_1e-3": 35.17606256279276},
}


def load_model(model_path: str, device: str):
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
        ).to(device)
    model.eval()
    return model


def build_transformers_config(
    *,
    model,
    tokenizer,
    device: str,
    max_new_tokens: int,
    prompted_generation: bool,
) -> TransformersConfig:
    kwargs: dict[str, Any] = {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": True,
    }
    if tokenizer.pad_token_id is not None:
        kwargs["pad_token_id"] = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        kwargs["eos_token_id"] = tokenizer.eos_token_id
    if not prompted_generation:
        kwargs["min_length"] = min(100, int(max_new_tokens))
        kwargs["no_repeat_ngram_size"] = 4
    return TransformersConfig(**kwargs)


def build_algorithm_load_kwargs(
    *,
    algorithm_name: str,
    task_name: str,
    net_secret_bit_length: int,
    net_secret_seed: str,
) -> dict[str, Any]:
    del task_name
    return {
        "net_secret_bit_length": int(net_secret_bit_length),
        "net_secret_seed": str(net_secret_seed),
    }


def sync_backend(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def coerce_bitstring(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        bits = value.strip()
        if bits.startswith("0b"):
            bits = bits[2:]
        return bits if bits and all(char in {"0", "1"} for char in bits) else ""
    if isinstance(value, Sequence):
        try:
            return "".join("1" if int(item) else "0" for item in value)
        except Exception:
            return ""
    return ""


def extract_extracted_bits(
    detect_result: dict[str, Any],
    *,
    payload_bit_length: int | None = None,
) -> tuple[str, str]:
    for key in (
        "attempted_bits",
        "decoded_payload_bits",
        "extracted_bits",
        "payload_bits",
        "verified_extracted_bits",
        "extracted_message",
        "recovered_message_bits",
    ):
        bits = coerce_bitstring(detect_result.get(key))
        if bits:
            raw_bits = bits
            if payload_bit_length is not None and len(bits) > int(payload_bit_length):
                bits = bits[: int(payload_bit_length)]
            return bits, raw_bits
    return "", ""


def _read_max_new_tokens(config_path: Path, default: int = 300) -> int:
    text = config_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r'"max_new_tokens"\s*:\s*(\d+)', text)
    return int(match.group(1)) if match else int(default)


def _load_jobs(path: Path, dataset: str) -> list[dict[str, Any]]:
    jobs = json.loads(path.read_text(encoding="utf-8"))
    selected = [dict(job) for job in jobs if str(job["dataset"]) == dataset]
    if not selected:
        raise ValueError(f"No jobs found for dataset={dataset!r}")
    return selected


def _read_completed(path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            completed[int(row["sample_id"])] = row
    return completed


def _score_value(result: dict[str, Any]) -> float:
    for key in ("blind_score", "blind_z_score", "score", "z_score"):
        value = result.get(key)
        if value is not None:
            return float(value)
    raise KeyError("Detector result has no blind score field")


def _summarize(
    *,
    rows: list[dict[str, Any]],
    algorithm: str,
    dataset: str,
    run_name: str,
    attack: str,
) -> list[dict[str, Any]]:
    valid = [row for row in rows if not row.get("error")]
    output: list[dict[str, Any]] = []
    for threshold_name, threshold in THRESHOLDS[algorithm].items():
        n = len(valid)
        n_match = sum(bool(row["blind_payload_match"]) for row in valid)
        n_fail = n - n_match
        n_accepted_wrong = sum(
            bool(row[f"accepted_{threshold_name}"])
            and bool(row["blind_extracted_bits"])
            and not bool(row["blind_payload_match"])
            for row in valid
        )
        output.append(
            {
                "dataset": dataset,
                "algorithm": algorithm,
                "run_name": run_name,
                "attack": attack,
                "threshold_name": threshold_name,
                "threshold": threshold,
                "n_total": n,
                "n_errors": len(rows) - n,
                "n_match": n_match,
                "n_fail": n_fail,
                "n_accepted_wrong": n_accepted_wrong,
                "p_aw_given_fail": (
                    float(n_accepted_wrong / n_fail) if n_fail > 0 else 0.0
                ),
            }
        )
    return output


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["c4", "cnn_dailymail"])
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--jobs_file", required=True)
    parser.add_argument("--input_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--algorithms", nargs="*", default=list(THRESHOLDS))
    parser.add_argument(
        "--max_samples_per_run",
        type=int,
        default=None,
        help="Optional smoke-test limit applied independently to every run.",
    )
    args = parser.parse_args()

    jobs = _load_jobs(Path(args.jobs_file), args.dataset)
    requested = set(args.algorithms)
    jobs = [job for job in jobs if str(job["algorithm"]) in requested]
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_model(args.model_path, device=args.device)
    print(
        json.dumps(
            {
                "event": "model_loaded",
                "dataset": args.dataset,
                "model_path": args.model_path,
                "cuda_allocated_gb": (
                    torch.cuda.memory_allocated() / (1024**3)
                    if torch.cuda.is_available()
                    else 0.0
                ),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    all_summaries: list[dict[str, Any]] = []
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for job in jobs:
        run_dir = input_root / str(job["run_name"])
        max_new_tokens = _read_max_new_tokens(run_dir / "config.json")
        grouped.setdefault((str(job["algorithm"]), max_new_tokens), []).append(job)

    for (algorithm, max_new_tokens), algorithm_jobs in grouped.items():
        prompted_generation = args.dataset == "c4"
        transformers_config = build_transformers_config(
            model=model,
            tokenizer=tokenizer,
            device=args.device,
            max_new_tokens=max_new_tokens,
            prompted_generation=prompted_generation,
        )
        watermark = AutoWatermark.load(
            algorithm,
            algorithm_config=str(PROJECT_ROOT / "config" / f"{algorithm}.json"),
            transformers_config=transformers_config,
            **build_algorithm_load_kwargs(
                algorithm_name=algorithm,
                task_name="robustness",
                net_secret_bit_length=16,
                net_secret_seed="1203",
            ),
        )
        threshold_1e2 = THRESHOLDS[algorithm]["fpr_1e-2"]
        print(
            json.dumps(
                {
                    "event": "algorithm_loaded",
                    "algorithm": algorithm,
                    "max_new_tokens": max_new_tokens,
                    "runs": len(algorithm_jobs),
                    "cuda_allocated_gb": (
                        torch.cuda.memory_allocated() / (1024**3)
                        if torch.cuda.is_available()
                        else 0.0
                    ),
                }
            ),
            flush=True,
        )

        for job in algorithm_jobs:
            run_name = str(job["run_name"])
            attack = str(job["attack"])
            source_csv = input_root / run_name / "sample_records.csv"
            output_jsonl = output_root / f"{run_name}_blind.jsonl"
            completed = _read_completed(output_jsonl)
            with source_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                source_rows = list(csv.DictReader(handle))
            if args.max_samples_per_run is not None:
                source_rows = source_rows[: max(0, int(args.max_samples_per_run))]

            with output_jsonl.open("a", encoding="utf-8") as checkpoint:
                for position, source in enumerate(source_rows, start=1):
                    sample_id = int(source["sample_id"])
                    if sample_id in completed:
                        continue
                    embedded_bits = coerce_bitstring(source.get("embedded_bits"))
                    started = time.perf_counter()
                    try:
                        result = watermark.detect_watermark(
                            str(source.get("watermarked_text_edited", "")),
                            return_dict=True,
                            prompt=str(source.get("prompt", "")),
                            detection_mode="blind",
                            blind_threshold=threshold_1e2,
                        )
                        sync_backend(args.device)
                        result = to_builtin(result)
                        extracted_bits, raw_extracted_bits = extract_extracted_bits(
                            result,
                            payload_bit_length=(
                                len(embedded_bits) if embedded_bits else None
                            ),
                        )
                        score = _score_value(result)
                        row = {
                            "sample_id": sample_id,
                            "dataset": args.dataset,
                            "algorithm": algorithm,
                            "run_name": run_name,
                            "attack": attack,
                            "embedded_bits": embedded_bits,
                            "blind_extracted_bits": extracted_bits,
                            "blind_extracted_bits_raw": raw_extracted_bits,
                            "blind_payload_match": bool(
                                embedded_bits and extracted_bits == embedded_bits
                            ),
                            "blind_score": score,
                            "accepted_fpr_1e-2": bool(
                                score >= THRESHOLDS[algorithm]["fpr_1e-2"]
                            ),
                            "accepted_fpr_1e-3": bool(
                                score >= THRESHOLDS[algorithm]["fpr_1e-3"]
                            ),
                            "detection_time_sec": time.perf_counter() - started,
                            "error": "",
                        }
                    except Exception as exc:
                        row = {
                            "sample_id": sample_id,
                            "dataset": args.dataset,
                            "algorithm": algorithm,
                            "run_name": run_name,
                            "attack": attack,
                            "embedded_bits": embedded_bits,
                            "blind_extracted_bits": "",
                            "blind_extracted_bits_raw": "",
                            "blind_payload_match": False,
                            "blind_score": 0.0,
                            "accepted_fpr_1e-2": False,
                            "accepted_fpr_1e-3": False,
                            "detection_time_sec": time.perf_counter() - started,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    checkpoint.write(json.dumps(row, ensure_ascii=False) + "\n")
                    checkpoint.flush()
                    completed[sample_id] = row
                    if position % 10 == 0 or position == len(source_rows):
                        print(
                            json.dumps(
                                {
                                    "event": "progress",
                                    "algorithm": algorithm,
                                    "run_name": run_name,
                                    "completed": len(completed),
                                    "total": len(source_rows),
                                }
                            ),
                            flush=True,
                        )

            ordered = [completed[int(row["sample_id"])] for row in source_rows]
            all_summaries.extend(
                _summarize(
                    rows=ordered,
                    algorithm=algorithm,
                    dataset=args.dataset,
                    run_name=run_name,
                    attack=attack,
                )
            )
            _write_summary(output_root / "summary.csv", all_summaries)

        del watermark
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_summary(output_root / "summary.csv", all_summaries)
    print(json.dumps({"event": "complete", "summary": str(output_root / "summary.csv")}), flush=True)


if __name__ == "__main__":
    main()
