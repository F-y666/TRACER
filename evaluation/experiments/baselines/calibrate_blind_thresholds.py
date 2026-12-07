#!/usr/bin/env python
"""Calibrate pooled blind-detection thresholds from negative JSONL samples."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CURRENT_DIR)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.dataset import resolve_dataset_defaults


CALIBRATION_ALGORITHMS = ("MPAC", "SegmentWM", "BalanceMark", "WaterMod")
DEFAULT_TARGET_FPRS = (0.01, 0.001)
DEFAULT_OUTPUT_ROOT = "evaluation/results/blind_threshold_calibration"


def _parse_csv_list(raw: str | None, *, cast=str) -> list[Any]:
    if raw is None:
        return []
    return [cast(item.strip()) for item in str(raw).split(",") if item.strip()]


def _open_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                try:
                    yield json.loads(line, strict=False)
                except json.JSONDecodeError as exc:
                    preview = line[:240].replace("\n", "\\n").replace("\r", "\\r")
                    raise json.JSONDecodeError(
                        f"{exc.msg} in {path} at line {line_number}. Preview: {preview}",
                        exc.doc,
                        exc.pos,
                    ) from exc


def reservoir_sample_jsonl(path: str | Path, sample_count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    for index, row in enumerate(_open_jsonl(path)):
        if len(reservoir) < sample_count:
            reservoir.append(row)
            continue
        replace_index = rng.randint(0, index)
        if replace_index < sample_count:
            reservoir[replace_index] = row
    if len(reservoir) < sample_count:
        raise RuntimeError(f"Requested {sample_count} rows from {path}, but only found {len(reservoir)}.")
    rng.shuffle(reservoir)
    return reservoir


def _create_run_dir(output_root: str, run_dir: str | None = None, resume: bool = False) -> Path:
    if run_dir is not None and str(run_dir).strip():
        path = Path(run_dir)
        if path.exists():
            if not resume:
                raise FileExistsError(f"Run dir already exists: {path}. Use --resume_run_dir to resume it.")
        else:
            path.mkdir(parents=True, exist_ok=False)
        return path
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(output_root) / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_builtin(v) for v in value]
    if isinstance(value, tuple):
        return [_to_builtin(v) for v in value]
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def extract_blind_score(detect_result: dict[str, Any]) -> float:
    for key in (
        "blind_score",
        "blind_z_score",
        "decision_z_score",
        "decoded_z_score",
        "z_score",
        "score",
    ):
        if key not in detect_result:
            continue
        value = _safe_float(detect_result.get(key))
        if math.isfinite(value):
            return value
    return float("nan")


def _count_at_or_above(scores: list[float], threshold: float) -> int:
    return sum(1 for score in scores if math.isfinite(score) and score >= threshold)


def calibrate_threshold(scores: list[float], target_fpr: float) -> dict[str, Any]:
    finite_scores = sorted([float(score) for score in scores if math.isfinite(float(score))], reverse=True)
    n = len(finite_scores)
    if n == 0:
        raise ValueError("No finite scores available for threshold calibration.")
    if not (0.0 <= float(target_fpr) <= 1.0):
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr}.")

    allowed_fp = int(math.floor(float(target_fpr) * n))
    if allowed_fp <= 0:
        cutoff = finite_scores[0]
    elif allowed_fp >= n:
        cutoff = finite_scores[-1]
    else:
        cutoff = finite_scores[allowed_fp - 1]

    threshold = float(math.nextafter(float(cutoff), math.inf))
    fp_count = _count_at_or_above(finite_scores, threshold)
    empirical_fpr = float(fp_count / n)
    quantile_index = max(0, min(n - 1, int(math.ceil((1.0 - float(target_fpr)) * n)) - 1))
    quantile_threshold = float(sorted(finite_scores)[quantile_index])
    return {
        "target_fpr": float(target_fpr),
        "threshold": threshold,
        "cutoff_score": float(cutoff),
        "quantile_threshold": quantile_threshold,
        "empirical_fpr": empirical_fpr,
        "fp_count": int(fp_count),
        "allowed_fp": int(allowed_fp),
        "negative_count": int(n),
    }


def _make_detection_row(
    *,
    algorithm: str,
    dataset_name: str,
    source_row: dict[str, Any],
    sample_index: int,
    detect_result: dict[str, Any],
    score: float,
    elapsed: float,
) -> dict[str, Any]:
    return {
        "algorithm": algorithm,
        "dataset": dataset_name,
        "sample_index": int(sample_index),
        "source_id": source_row.get("id", ""),
        "source_dataset": source_row.get("source_dataset", ""),
        "source_split": source_row.get("source_split", ""),
        "token_count": source_row.get("token_count", None),
        "score": score,
        "blind_score": detect_result.get("blind_score", None),
        "blind_z_score": detect_result.get("blind_z_score", None),
        "z_score": detect_result.get("z_score", None),
        "threshold": detect_result.get("threshold", None),
        "is_watermarked_at_default_threshold": bool(detect_result.get("is_watermarked", False)),
        "blind_is_watermarked_at_default_threshold": bool(detect_result.get("blind_is_watermarked", False)),
        "detection_time_sec": float(elapsed),
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_to_builtin(row), ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_existing_score_records(
    path: Path,
    *,
    algorithms: list[str],
    bit_lengths: list[int],
) -> tuple[dict[tuple[str, int], list[float]], dict[tuple[str, str, int], set[int]], dict[str, Any]]:
    scores_by_key: dict[tuple[str, int], list[float]] = {
        (algorithm, int(bit_length)): [] for algorithm in algorithms for bit_length in bit_lengths
    }
    completed: dict[tuple[str, str, int], set[int]] = {}
    summary = {"loaded_rows": 0, "bad_lines": 0, "duplicate_rows": 0}
    if not path.exists():
        return scores_by_key, completed, summary

    valid_algorithms = set(algorithms)
    valid_bit_lengths = {int(x) for x in bit_lengths}
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                try:
                    row = json.loads(line, strict=False)
                except json.JSONDecodeError:
                    summary["bad_lines"] += 1
                    continue

            algorithm = str(row.get("algorithm", ""))
            dataset = str(row.get("dataset", ""))
            try:
                bit_length = int(row.get("bit_length"))
                sample_index = int(row.get("sample_index"))
            except Exception:
                summary["bad_lines"] += 1
                continue
            if algorithm not in valid_algorithms or bit_length not in valid_bit_lengths:
                continue
            key = (dataset, algorithm, bit_length)
            seen = completed.setdefault(key, set())
            if sample_index in seen:
                summary["duplicate_rows"] += 1
                continue
            seen.add(sample_index)
            score = _safe_float(row.get("score"))
            if math.isfinite(score):
                scores_by_key.setdefault((algorithm, bit_length), []).append(score)
            summary["loaded_rows"] += 1
    return scores_by_key, completed, summary


def score_dataset_context(
    *,
    dataset_name: str,
    samples: list[dict[str, Any]],
    algorithms: list[str],
    bit_lengths: list[int],
    model_path: str | None,
    device: str,
    max_new_tokens: int,
    delta: float | None,
    net_secret_seed: str | None,
    scores_by_key: dict[tuple[str, int], list[float]],
    completed_indices: dict[tuple[str, str, int], set[int]],
    score_records_path: Path,
) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    from evaluation.tools.multibit_eval_core import (
        build_algorithm_load_kwargs,
        build_transformers_config,
        load_model,
        sync_backend,
    )
    from watermark.auto_watermark import AutoWatermark

    try:
        from tqdm import tqdm
    except ModuleNotFoundError:
        tqdm = lambda iterable, **_: iterable

    resolved_dataset_name, dataset_spec, resolved_model_path, _ = resolve_dataset_defaults(
        dataset=dataset_name,
        model_path=model_path,
        data_path=None,
    )
    tokenizer = AutoTokenizer.from_pretrained(resolved_model_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_model(resolved_model_path, device=device)
    transformers_config = build_transformers_config(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=int(max_new_tokens),
        prompted_generation=bool(dataset_spec["prompted_generation"]),
    )

    summary = {
        "dataset": resolved_dataset_name,
        "model_path": resolved_model_path,
        "sample_count": int(len(samples)),
        "algorithms": list(algorithms),
        "bit_lengths": [int(x) for x in bit_lengths],
        "resumed": bool(completed_indices),
    }
    try:
        for algorithm in algorithms:
            for bit_length in bit_lengths:
                completed_key = (resolved_dataset_name, algorithm, int(bit_length))
                already_done = completed_indices.setdefault(completed_key, set())
                missing = [
                    (sample_index, samples[sample_index])
                    for sample_index in range(len(samples))
                    if sample_index not in already_done
                ]
                if not missing:
                    print(f"[Resume] {resolved_dataset_name}/{algorithm}/{int(bit_length)}bit already complete.")
                    continue
                watermark = AutoWatermark.load(
                    algorithm,
                    algorithm_config=f"config/{algorithm}.json",
                    transformers_config=transformers_config,
                    **build_algorithm_load_kwargs(
                        algorithm_name=algorithm,
                        task_name="detectability",
                        delta=delta,
                        net_secret_bit_length=int(bit_length),
                        net_secret_seed=net_secret_seed,
                    ),
                )
                iterator = tqdm(
                    missing,
                    desc=f"{resolved_dataset_name}/{algorithm}/{int(bit_length)}bit",
                    unit="sample",
                )
                for sample_index, source_row in iterator:
                    text = str(source_row.get("text", ""))
                    t0 = time.perf_counter()
                    detect_result = watermark.detect_watermark(
                        text,
                        return_dict=True,
                        detection_mode="blind",
                    )
                    sync_backend(device)
                    elapsed = time.perf_counter() - t0
                    detect_result = _to_builtin(detect_result)
                    score = extract_blind_score(detect_result)
                    scores_by_key.setdefault((algorithm, int(bit_length)), []).append(score)
                    already_done.add(int(sample_index))
                    row = _make_detection_row(
                        algorithm=algorithm,
                        dataset_name=resolved_dataset_name,
                        source_row=source_row,
                        sample_index=sample_index,
                        detect_result=detect_result,
                        score=score,
                        elapsed=elapsed,
                    )
                    row["bit_length"] = int(bit_length)
                    _append_jsonl(score_records_path, row)
                del watermark
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate one pooled blind threshold per algorithm and bit length from mixed C4/CNN negative samples. "
            "C4 samples are scored with the C4 model context and CNN samples with the CNN model context, "
            "then scores are pooled before threshold selection."
        )
    )
    parser.add_argument("--c4_neg_path", type=str, default="dataset/calibration_negatives/c4_neg_100000_500tok.jsonl")
    parser.add_argument(
        "--cnn_neg_path",
        type=str,
        default="dataset/calibration_negatives/cnn_dailymail_neg_100000_350tok.jsonl",
    )
    parser.add_argument("--algorithms", type=str, default=",".join(CALIBRATION_ALGORITHMS))
    parser.add_argument("--bit_lengths", type=str, default="16,32")
    parser.add_argument("--target_fprs", type=str, default=",".join(str(x) for x in DEFAULT_TARGET_FPRS))
    parser.add_argument("--sample_count", type=int, default=10000, help="Total mixed negative count.")
    parser.add_argument("--c4_sample_count", type=int, default=None)
    parser.add_argument("--cnn_sample_count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--net_secret_seed", type=str, default="1203")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--c4_model_path", type=str, default=None)
    parser.add_argument("--cnn_model_path", type=str, default=None)
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--output_root", type=str, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--thresholds_json", type=str, help="Score a held-out split at fixed thresholds.")
    parser.add_argument("--run_dir", type=str, default=None, help="Explicit run directory for a new calibration run.")
    parser.add_argument("--resume_run_dir", type=str, default=None, help="Resume an interrupted calibration run directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    algorithms = _parse_csv_list(args.algorithms, cast=str)
    unsupported = [name for name in algorithms if name not in CALIBRATION_ALGORITHMS]
    if unsupported:
        raise ValueError(f"Unsupported calibration algorithms: {unsupported}")
    target_fprs = _parse_csv_list(args.target_fprs, cast=float)
    if not target_fprs:
        raise ValueError("--target_fprs must include at least one value.")
    bit_lengths = _parse_csv_list(args.bit_lengths, cast=int)
    if not bit_lengths:
        raise ValueError("--bit_lengths must include at least one value.")
    if any(int(bit_length) <= 0 for bit_length in bit_lengths):
        raise ValueError("--bit_lengths must contain positive integers.")

    if args.c4_sample_count is None and args.cnn_sample_count is None:
        c4_count = int(args.sample_count // 2)
        cnn_count = int(args.sample_count - c4_count)
    else:
        c4_count = int(args.c4_sample_count or 0)
        cnn_count = int(args.cnn_sample_count or 0)
    if c4_count < 0 or cnn_count < 0 or c4_count + cnn_count <= 0:
        raise ValueError("Calibration sample counts must be positive.")

    reference = None
    if args.thresholds_json:
        data = json.loads(Path(args.thresholds_json).read_text(encoding="utf-8"))
        if c4_count and cnn_count:
            raise ValueError("Held-out scoring requires one dataset per run.")
        dataset = "c4" if c4_count else "cnn_dailymail"
        if data["sample_counts"][dataset] != data["sample_counts"]["pooled"]:
            raise ValueError(f"Expected thresholds calibrated separately for {dataset}.")
        saved_config = Path(args.thresholds_json).with_name("config.json")
        if saved_config.is_file():
            neg_key = "c4_neg_path" if c4_count else "cnn_neg_path"
            config = json.loads(saved_config.read_text(encoding="utf-8"))
            if Path(config[neg_key]).resolve() == Path(getattr(args, neg_key)).resolve():
                raise ValueError("Supply a separate held-out negative corpus.")
        reference = data["thresholds"]

    from evaluation.tools.multibit_eval_core import resolve_device

    device = resolve_device(args.device)
    if args.run_dir and args.resume_run_dir:
        raise ValueError("Specify at most one of --run_dir and --resume_run_dir.")
    run_dir = _create_run_dir(
        args.output_root,
        run_dir=args.resume_run_dir or args.run_dir,
        resume=bool(args.resume_run_dir),
    )
    score_records_path = run_dir / "negative_score_records.jsonl"
    table_name = "thresholds" if reference is None else "held_out_fpr"
    thresholds_json_path = run_dir / f"{table_name}.json"
    thresholds_csv_path = run_dir / f"{table_name}.csv"
    config_path = run_dir / "config.json"

    print(f"[Run Dir] {run_dir}")
    print(f"[Device] {device}")
    print(f"[Algorithms] {', '.join(algorithms)}")
    print(f"[Bit Lengths] {', '.join(str(x) for x in bit_lengths)}")
    print(f"[Target FPRs] {', '.join(str(x) for x in target_fprs)}")
    print(f"[Samples] c4={c4_count} cnn_dailymail={cnn_count} pooled={c4_count + cnn_count}")

    c4_samples = reservoir_sample_jsonl(args.c4_neg_path, c4_count, seed=int(args.seed)) if c4_count > 0 else []
    cnn_samples = (
        reservoir_sample_jsonl(args.cnn_neg_path, cnn_count, seed=int(args.seed) + 1)
        if cnn_count > 0
        else []
    )

    scores_by_key, completed_indices, resume_summary = load_existing_score_records(
        score_records_path,
        algorithms=algorithms,
        bit_lengths=bit_lengths,
    )
    if resume_summary["loaded_rows"] or resume_summary["bad_lines"] or resume_summary["duplicate_rows"]:
        print(
            "[Resume] "
            f"loaded_rows={resume_summary['loaded_rows']} "
            f"bad_lines={resume_summary['bad_lines']} "
            f"duplicate_rows={resume_summary['duplicate_rows']}"
        )
    context_summaries = []
    if c4_samples:
        context_summaries.append(
            score_dataset_context(
                dataset_name="c4",
                samples=c4_samples,
                algorithms=algorithms,
                bit_lengths=bit_lengths,
                model_path=args.c4_model_path,
                device=device,
                max_new_tokens=int(args.max_new_tokens),
                delta=args.delta,
                net_secret_seed=args.net_secret_seed,
                scores_by_key=scores_by_key,
                completed_indices=completed_indices,
                score_records_path=score_records_path,
            )
        )
    if cnn_samples:
        context_summaries.append(
            score_dataset_context(
                dataset_name="cnn_dailymail",
                samples=cnn_samples,
                algorithms=algorithms,
                bit_lengths=bit_lengths,
                model_path=args.cnn_model_path,
                device=device,
                max_new_tokens=int(args.max_new_tokens),
                delta=args.delta,
                net_secret_seed=args.net_secret_seed,
                scores_by_key=scores_by_key,
                completed_indices=completed_indices,
                score_records_path=score_records_path,
            )
        )

    threshold_rows: list[dict[str, Any]] = []
    threshold_table: dict[str, Any] = {}
    for algorithm in algorithms:
        threshold_table[algorithm] = {}
        for bit_length in bit_lengths:
            scores = scores_by_key.get((algorithm, int(bit_length)), [])
            bit_key = str(int(bit_length))
            threshold_table[algorithm][bit_key] = {}
            finite_count = sum(1 for score in scores if math.isfinite(float(score)))
            for target_fpr in target_fprs:
                if reference is None:
                    calibration = calibrate_threshold(scores, target_fpr)
                else:
                    if finite_count != c4_count + cnn_count:
                        raise ValueError(f"Incomplete held-out scores for {algorithm} at {bit_length} bits.")
                    threshold = float(reference[algorithm][bit_key][str(target_fpr)]["threshold"])
                    fp_count = _count_at_or_above(scores, threshold)
                    calibration = dict(target_fpr=target_fpr, threshold=threshold, fp_count=fp_count,
                                       negative_count=finite_count, empirical_fpr=fp_count / finite_count)
                row = {
                    "algorithm": algorithm,
                    "bit_length": int(bit_length),
                    **calibration,
                    "finite_score_count": int(finite_count),
                    "pooled_sample_count": int(len(scores)),
                }
                threshold_rows.append(row)
                threshold_table[algorithm][bit_key][str(target_fpr)] = calibration

    output = {
        "run_dir": str(run_dir),
        "detection_mode": "blind",
        "calibration_type": (
            "held_out_evaluation_at_fixed_thresholds" if reference is not None
            else "pooled_c4_cnn_negatives_by_algorithm_and_bit_length" if c4_count and cnn_count
            else "single_dataset_negatives_by_algorithm_and_bit_length"
        ),
        "decision_rule": "score >= threshold",
        "threshold_note": (
            f"Operating points loaded from {args.thresholds_json}" if reference is not None
            else "threshold is nextafter(cutoff_score, +inf), so empirical calibration FPR is conservative under >=."
        ),
        "algorithms": algorithms,
        "bit_lengths": [int(x) for x in bit_lengths],
        "target_fprs": target_fprs,
        "sample_counts": {
            "c4": int(c4_count),
            "cnn_dailymail": int(cnn_count),
            "pooled": int(c4_count + cnn_count),
        },
        "resume_summary": resume_summary,
        "contexts": context_summaries,
        "thresholds": threshold_table,
    }
    thresholds_json_path.write_text(json.dumps(_to_builtin(output), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(thresholds_csv_path, threshold_rows)
    config_path.write_text(json.dumps(_to_builtin(vars(args)), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[Score Records] {score_records_path}")
    print(f"[Thresholds JSON] {thresholds_json_path}")
    print(f"[Thresholds CSV] {thresholds_csv_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
