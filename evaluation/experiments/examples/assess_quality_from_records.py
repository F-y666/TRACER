from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from datetime import datetime
from statistics import mean, pstdev
from typing import Any

from tqdm import tqdm

# Ensure project root is importable when running:
#   python evaluation/experiments/examples/assess_quality_from_records.py
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(CURRENT_DIR)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.dataset import DATASET_SPECS, build_dataset, infer_dataset_name


DIRECT_METRICS = {"ppl", "log_diversity"}
REFERENCED_METRICS = {"bleu", "rouge1", "rouge2", "rougeL", "bertscore"}
SUPPORTED_METRICS = DIRECT_METRICS | REFERENCED_METRICS
DEFAULT_PPL_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "Qwen2.5-14B")




def _raise_csv_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def _reference_list(reference) -> list[str]:
    if isinstance(reference, str):
        return [reference]
    if isinstance(reference, (list, tuple)):
        return [str(item) for item in reference if str(item).strip()]
    return [str(reference)]


class _LocalLogDiversityAnalyzer:
    def _eval_text(self, text: str, ngram: int) -> tuple[int, int]:
        tokens = text.split()
        if len(tokens) < ngram:
            return 0, 0
        ngram_set = set()
        total_ngrams = 0
        for idx in range(len(tokens) - ngram + 1):
            ngram_set.add(" ".join(tokens[idx: idx + ngram]))
            total_ngrams += 1
        return len(ngram_set), total_ngrams

    def analyze(self, text: str) -> float:
        ngram_list = [2, 3, 4]
        diversity_scores = []
        for ngram in ngram_list:
            unique, total = self._eval_text(text.strip(), ngram)
            diversity_scores.append(1 - (unique / total) if total else 0.0)

        overall_diversity = (
            (1 - diversity_scores[0] / 100)
            * (1 - diversity_scores[1] / 100)
            * (1 - diversity_scores[2] / 100)
        )
        return float(-math.log(max(1 - overall_diversity, math.exp(-20))))


def _rouge_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def _ngram_counts(tokens: list[str], ngram: int) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = {}
    if len(tokens) < ngram:
        return counts
    for idx in range(len(tokens) - ngram + 1):
        key = tuple(tokens[idx: idx + ngram])
        counts[key] = counts.get(key, 0) + 1
    return counts


def _f1(overlap: int, predicted_total: int, reference_total: int) -> float:
    if overlap <= 0 or predicted_total <= 0 or reference_total <= 0:
        return 0.0
    precision = overlap / predicted_total
    recall = overlap / reference_total
    return float(2 * precision * recall / (precision + recall))


def _lcs_length(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    prev = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for j, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(prev[j - 1] + 1)
            else:
                current.append(max(prev[j], current[-1]))
        prev = current
    return prev[-1]


class _LocalRougeNCalculator:
    def __init__(self, ngram: int) -> None:
        self.ngram = int(ngram)

    def analyze(self, text: str, reference: str) -> float:
        pred_tokens = _rouge_tokens(text)
        pred_counts = _ngram_counts(pred_tokens, self.ngram)
        pred_total = sum(pred_counts.values())
        best = 0.0
        for ref in _reference_list(reference):
            ref_counts = _ngram_counts(_rouge_tokens(ref), self.ngram)
            overlap = sum(min(count, ref_counts.get(key, 0)) for key, count in pred_counts.items())
            best = max(best, _f1(overlap, pred_total, sum(ref_counts.values())))
        return best


class _LocalRougeLCalculator:
    def analyze(self, text: str, reference: str) -> float:
        pred_tokens = _rouge_tokens(text)
        best = 0.0
        for ref in _reference_list(reference):
            ref_tokens = _rouge_tokens(ref)
            best = max(best, _f1(_lcs_length(pred_tokens, ref_tokens), len(pred_tokens), len(ref_tokens)))
        return best


def _read_json(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_csv(path: str) -> list[dict[str, str]]:
    _raise_csv_field_limit()
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL record at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL record at {path}:{line_number} must be an object")
            if row.get("sample_id") is not None:
                sample_id = str(row["sample_id"])
                if sample_id in sample_ids:
                    raise ValueError(f"Duplicate sample_id in {path}:{line_number}")
                sample_ids.add(sample_id)
            rows.append(row)
    return rows


def _validate_jsonl_against_csv(path: str, rows: list[dict[str, Any]]) -> None:
    """Reject partial or mismatched checkpoints when a completed CSV exists.

    The generation CSV writer uses backslash escapes.  Decode that writer's
    dialect solely for this comparison; the JSONL remains the scoring source.
    """
    csv_path = os.path.join(os.path.dirname(path), "sample_records.csv")
    if os.path.basename(path) != "sample_records.jsonl" or not os.path.exists(csv_path):
        return
    _raise_csv_field_limit()
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as handle:
        csv_rows = list(csv.DictReader(handle, escapechar="\\"))
    if len(rows) != len(csv_rows):
        raise ValueError(f"JSONL/CSV record count mismatch: {path} vs {csv_path}")
    keys = ("sample_id", "dataset", "algorithm", "prompt", "embedded_bits",
            "watermarked_text", "watermarked_text_edited",
            "unwatermarked_text", "unwatermarked_text_edited")
    for position, (row, csv_row) in enumerate(zip(rows, csv_rows)):
        for key in keys:
            if key not in row or key not in csv_row:
                continue
            json_value = "" if row[key] is None else str(row[key])
            if json_value != csv_row[key]:
                raise ValueError(
                    f"JSONL/CSV record mismatch at position {position}, field {key}: "
                    f"{path} vs {csv_path}"
                )


def _write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            dialect="excel",
            quoting=csv.QUOTE_MINIMAL,
            quotechar='"',
            doublequote=True,
            escapechar="\\",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _resolve_records_path(input_path: str) -> str:
    if os.path.isdir(input_path):
        records_path = os.path.join(input_path, "sample_records.csv")
    else:
        records_path = input_path
    # A detectability run's JSONL contains the original generated text, while
    # interpreting its backslash-escaped CSV with the default dialect does not.
    if os.path.basename(records_path) == "sample_records.csv":
        jsonl_path = os.path.join(os.path.dirname(records_path), "sample_records.jsonl")
        if os.path.isfile(jsonl_path):
            records_path = jsonl_path
    if not os.path.exists(records_path):
        raise FileNotFoundError(f"Sample records not found: {records_path}")
    return records_path


def _normalize_metric_name(metric: str) -> str:
    normalized = metric.strip()
    lower = normalized.lower().replace("-", "_")
    aliases = {
        "logdiversity": "log_diversity",
        "log_div": "log_diversity",
        "rougel": "rougeL",
        "rouge_l": "rougeL",
        "bert_score": "bertscore",
        "bert": "bertscore",
    }
    return aliases.get(lower, lower)


def _resolve_metrics(raw_metrics: str, dataset_name: str) -> list[str]:
    if raw_metrics.strip().lower() == "auto":
        if dataset_name == "c4":
            return ["log_diversity", "ppl"]
        if dataset_name == "cnn_dailymail":
            return ["rougeL", "bertscore"]
        raise ValueError(
            f"Auto quality metrics are only defined for c4 and cnn_dailymail, got: {dataset_name}"
        )

    metrics = [_normalize_metric_name(item) for item in raw_metrics.split(",") if item.strip()]
    if not metrics:
        raise ValueError("At least one metric must be provided.")
    unsupported = [metric for metric in metrics if metric not in SUPPORTED_METRICS]
    if unsupported:
        raise ValueError(
            f"Unsupported metric(s): {', '.join(unsupported)}. "
            f"Supported metrics: {', '.join(sorted(SUPPORTED_METRICS))}, auto."
        )
    return metrics


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _strip_prompt_if_present(text: str, prompt: str) -> str:
    if not prompt:
        return text

    if text.startswith(prompt):
        return text[len(prompt):].lstrip()

    text_words = text.split()
    prompt_words = prompt.split()
    if prompt_words and len(text_words) >= len(prompt_words):
        if text_words[: len(prompt_words)] == prompt_words:
            return " ".join(text_words[len(prompt_words):]).lstrip()

    return text


def _select_text(row: dict[str, str], edited: bool, watermarked: bool) -> str:
    prefix = "watermarked" if watermarked else "unwatermarked"
    preferred = f"{prefix}_text_edited" if edited else f"{prefix}_text"
    fallback = f"{prefix}_text" if edited else f"{prefix}_text_edited"
    return str(row.get(preferred) or row.get(fallback) or "")


def _resolve_dataset_name(rows: list[dict[str, str]], config: dict[str, Any]) -> str:
    configured = str(config.get("dataset", "")).strip()
    if configured:
        return configured
    for row in rows:
        dataset_name = str(row.get("dataset", "")).strip()
        if dataset_name:
            return dataset_name
    data_path = str(config.get("data_path", "")).strip()
    return infer_dataset_name(data_path) if data_path else "c4"


def _resolve_data_path(dataset_name: str, config: dict[str, Any], data_path: str | None) -> str | None:
    if data_path:
        return data_path
    configured = str(config.get("data_path", "")).strip()
    if configured:
        return configured
    if dataset_name in DATASET_SPECS:
        return str(DATASET_SPECS[dataset_name]["data_path"])
    return None


def _resolve_ppl_model_path(config: dict[str, Any], ppl_model_path: str | None) -> str | None:
    if ppl_model_path:
        return ppl_model_path
    return DEFAULT_PPL_MODEL_PATH


def _resolve_bertscore_model_path(bertscore_model_path: str | None) -> str | None:
    if bertscore_model_path:
        return bertscore_model_path

    default_candidates = [
        os.path.join(PROJECT_ROOT, "models", "bert-base-uncased"),
    ]
    for candidate in default_candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def _load_references(
    *,
    rows: list[dict[str, str]],
    dataset_name: str,
    config: dict[str, Any],
    data_path: str | None,
) -> dict[int, str]:
    references: dict[int, str] = {}
    if any(str(row.get("reference_text") or "").strip() for row in rows):
        for row in rows:
            references[_safe_int(row.get("sample_id"), len(references))] = str(row.get("reference_text") or "")
        return references

    resolved_data_path = _resolve_data_path(dataset_name, config, data_path)
    if not resolved_data_path:
        return references

    max_sample_id = max((_safe_int(row.get("sample_id"), idx) for idx, row in enumerate(rows)), default=-1)
    max_samples = max(max_sample_id + 1, _safe_int(config.get("max_samples"), len(rows)), len(rows))
    dataset = build_dataset(
        dataset_name=dataset_name,
        data_source=resolved_data_path,
        max_samples=max_samples,
    )
    for idx in range(dataset.prompt_nums):
        references[idx] = dataset.get_reference_text(idx)
    return references


def _resolve_device(run_device: str) -> str:
    if run_device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("--device must be one of: auto, cpu, cuda, mps")
    try:
        import torch
    except ImportError:
        if run_device == "auto":
            return "cpu"
        raise RuntimeError(
            f"{run_device} requested but PyTorch is not installed in this Python environment."
        )

    mps_available = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    if run_device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"
    if run_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    if run_device == "mps" and not mps_available:
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
    return run_device


def _build_analyzers(
    *,
    metrics: list[str],
    ppl_model_path: str | None,
    bertscore_model_path: str | None,
    device: str,
) -> dict[str, Any]:
    analyzers: dict[str, Any] = {}
    for metric in metrics:
        if metric == "log_diversity":
            try:
                from evaluation.tools.text_quality_analyzer import LogDiversityAnalyzer

                analyzers[metric] = LogDiversityAnalyzer()
            except Exception:
                analyzers[metric] = _LocalLogDiversityAnalyzer()
        elif metric == "ppl":
            if not ppl_model_path:
                raise ValueError("--ppl_model_path is required when metric includes ppl.")
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from evaluation.tools.text_quality_analyzer import PPLCalculator

            if device == "cuda":
                model = AutoModelForCausalLM.from_pretrained(
                    ppl_model_path,
                    torch_dtype=torch.float16,
                    device_map="auto",
                )
            elif device == "mps":
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        ppl_model_path,
                        torch_dtype=torch.float16,
                    ).to(device)
                except Exception:
                    model = AutoModelForCausalLM.from_pretrained(
                        ppl_model_path,
                        torch_dtype=torch.float32,
                    ).to(device)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    ppl_model_path,
                    torch_dtype=torch.float32,
                ).to(device)
            model.eval()
            analyzers[metric] = PPLCalculator(
                model=model,
                tokenizer=AutoTokenizer.from_pretrained(ppl_model_path),
                device=device,
            )
        elif metric == "bleu":
            from evaluation.tools.text_quality_analyzer import BLEUCalculator

            analyzers[metric] = BLEUCalculator()
        elif metric == "rouge1":
            try:
                from evaluation.tools.text_quality_analyzer import ROUGE1Calculator

                analyzers[metric] = ROUGE1Calculator()
            except Exception:
                analyzers[metric] = _LocalRougeNCalculator(1)
        elif metric == "rouge2":
            try:
                from evaluation.tools.text_quality_analyzer import ROUGE2Calculator

                analyzers[metric] = ROUGE2Calculator()
            except Exception:
                analyzers[metric] = _LocalRougeNCalculator(2)
        elif metric == "rougeL":
            try:
                from evaluation.tools.text_quality_analyzer import ROUGELCalculator

                analyzers[metric] = ROUGELCalculator()
            except Exception:
                analyzers[metric] = _LocalRougeLCalculator()
        elif metric == "bertscore":
            if not bertscore_model_path:
                raise ValueError(
                    "BERTScore requires a local encoder model. "
                    "Recommended: download `bert-base-uncased` into `models/bert-base-uncased`, "
                    "or pass --bertscore_model_path /path/to/bert-base-uncased."
                )
            from evaluation.tools.text_quality_analyzer import BERTScoreCalculator

            analyzers[metric] = BERTScoreCalculator(model_path=bertscore_model_path)
        else:
            raise ValueError(f"Unsupported metric: {metric}")
    return analyzers


def _mean(values: list[float]) -> float:
    valid = [float(value) for value in values if not math.isnan(float(value))]
    return float(mean(valid)) if valid else float("nan")


def _pstdev(values: list[float]) -> float:
    valid = [float(value) for value in values if not math.isnan(float(value))]
    return float(pstdev(valid)) if len(valid) > 1 else 0.0


def _valid_values(values: list[float]) -> list[float]:
    return [float(value) for value in values if not math.isnan(float(value))]


def _min(values: list[float]) -> float:
    valid = _valid_values(values)
    return float(min(valid)) if valid else float("nan")


def _median(values: list[float]) -> float:
    valid = sorted(_valid_values(values))
    if not valid:
        return float("nan")
    mid = len(valid) // 2
    if len(valid) % 2:
        return float(valid[mid])
    return float((valid[mid - 1] + valid[mid]) / 2)


def _max(values: list[float]) -> float:
    valid = _valid_values(values)
    return float(max(valid)) if valid else float("nan")


def _create_output_dir(output_root: str, algorithm: str, dataset_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = os.path.join(output_root, "quality_from_records", f"{timestamp}_{algorithm}_{dataset_name}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def _print_summary(summary: dict[str, Any], metrics: list[str]) -> None:
    print("[Summary]")
    for metric in metrics:
        wm_mean = summary.get(f"watermarked_{metric}_mean")
        uwm_mean = summary.get(f"unwatermarked_{metric}_mean")
        delta_mean = summary.get(f"delta_{metric}_mean")
        wm_std = summary.get(f"watermarked_{metric}_std")
        uwm_std = summary.get(f"unwatermarked_{metric}_std")
        delta_std = summary.get(f"delta_{metric}_std")
        wm_min = summary.get(f"watermarked_{metric}_min")
        wm_median = summary.get(f"watermarked_{metric}_median")
        wm_max = summary.get(f"watermarked_{metric}_max")
        uwm_min = summary.get(f"unwatermarked_{metric}_min")
        uwm_median = summary.get(f"unwatermarked_{metric}_median")
        uwm_max = summary.get(f"unwatermarked_{metric}_max")
        delta_min = summary.get(f"delta_{metric}_min")
        delta_median = summary.get(f"delta_{metric}_median")
        delta_max = summary.get(f"delta_{metric}_max")
        print(
            f"  {metric}: "
            f"watermarked={float(wm_mean):.6f}±{float(wm_std):.6f}, "
            f"unwatermarked={float(uwm_mean):.6f}±{float(uwm_std):.6f}, "
            f"delta={float(delta_mean):.6f}±{float(delta_std):.6f}"
        )
        print(
            f"    watermarked min/median/max="
            f"{float(wm_min):.6f}/{float(wm_median):.6f}/{float(wm_max):.6f}"
        )
        print(
            f"    unwatermarked min/median/max="
            f"{float(uwm_min):.6f}/{float(uwm_median):.6f}/{float(uwm_max):.6f}"
        )
        print(
            f"    delta min/median/max="
            f"{float(delta_min):.6f}/{float(delta_median):.6f}/{float(delta_max):.6f}"
        )


def assess_quality_from_records(
    *,
    input_path: str,
    metrics: str = "auto",
    data_path: str | None = None,
    output_root: str = "evaluation/results",
    use_edited_text: bool = True,
    strip_prompt: str = "auto",
    max_records: int | None = None,
    ppl_model_path: str | None = None,
    bertscore_model_path: str | None = None,
    run_device: str = "cuda",
    show_progress: bool = True,
) -> dict[str, Any]:
    records_path = _resolve_records_path(input_path)
    run_dir = os.path.dirname(records_path)
    source_config_path = os.path.join(run_dir, "config.json")
    source_config = _read_json(source_config_path)
    if records_path.lower().endswith(".jsonl"):
        rows = _read_jsonl(records_path)
        _validate_jsonl_against_csv(records_path, rows)
    else:
        rows = _read_csv(records_path)
        if source_config.get("algorithm") == "PacketMark":
            print("[Warning] No original JSONL found; legacy CSV escaping may change text.", file=sys.stderr)
    if max_records is not None:
        rows = rows[: max(0, int(max_records))]
    if not rows:
        raise ValueError(f"No records found in: {records_path}")

    dataset_name = _resolve_dataset_name(rows, source_config)
    if dataset_name not in {"c4", "cnn_dailymail"}:
        raise ValueError(
            f"This reuse script currently focuses on c4 and cnn_dailymail, got: {dataset_name}"
        )

    algorithm = str(source_config.get("algorithm") or rows[0].get("algorithm") or "unknown")
    resolved_metrics = _resolve_metrics(metrics, dataset_name)
    effective_ppl_model_path = _resolve_ppl_model_path(source_config, ppl_model_path)
    effective_bertscore_model_path = _resolve_bertscore_model_path(bertscore_model_path)
    needs_reference = any(metric in REFERENCED_METRICS for metric in resolved_metrics)
    references = (
        _load_references(rows=rows, dataset_name=dataset_name, config=source_config, data_path=data_path)
        if needs_reference
        else {}
    )
    if needs_reference and not references:
        raise ValueError(
            "Referenced metrics require reference_text. Provide --data_path or use records with reference_text."
        )

    device = _resolve_device(run_device)
    analyzers = _build_analyzers(
        metrics=resolved_metrics,
        ppl_model_path=effective_ppl_model_path,
        bertscore_model_path=effective_bertscore_model_path,
        device=device,
    )

    output_rows: list[dict[str, Any]] = []
    iterator = tqdm(rows, desc="Quality", leave=True) if show_progress else rows
    for fallback_idx, row in enumerate(iterator):
        sample_id = _safe_int(row.get("sample_id"), fallback_idx)
        prompt = str(row.get("prompt", ""))
        reference_text = references.get(sample_id, str(row.get("reference_text", "")))

        wm_text = _select_text(row, edited=use_edited_text, watermarked=True)
        uwm_text = _select_text(row, edited=use_edited_text, watermarked=False)
        if strip_prompt == "always" or (strip_prompt == "auto" and prompt):
            wm_text = _strip_prompt_if_present(wm_text, prompt)
            uwm_text = _strip_prompt_if_present(uwm_text, prompt)

        out_row: dict[str, Any] = {
            "sample_id": sample_id,
            "dataset": dataset_name,
            "algorithm": algorithm,
            "prompt": prompt,
            "reference_text": reference_text,
            "watermarked_text": wm_text,
            "unwatermarked_text": uwm_text,
        }

        for metric in resolved_metrics:
            analyzer = analyzers[metric]
            if metric in DIRECT_METRICS:
                wm_score = float(analyzer.analyze(wm_text))
                uwm_score = float(analyzer.analyze(uwm_text))
            else:
                wm_score = float(analyzer.analyze(wm_text, reference_text))
                uwm_score = float(analyzer.analyze(uwm_text, reference_text))
            out_row[f"watermarked_{metric}"] = wm_score
            out_row[f"unwatermarked_{metric}"] = uwm_score
            out_row[f"delta_{metric}"] = wm_score - uwm_score

        output_rows.append(out_row)

    summary: dict[str, Any] = {
        "task": "quality_from_records",
        "source_records_path": records_path,
        "source_config_path": source_config_path if os.path.exists(source_config_path) else "",
        "samples": len(output_rows),
        "dataset": dataset_name,
        "algorithm": algorithm,
        "metrics": ",".join(resolved_metrics),
        "use_edited_text": int(use_edited_text),
        "strip_prompt": strip_prompt,
    }
    for metric in resolved_metrics:
        wm_values = [float(row[f"watermarked_{metric}"]) for row in output_rows]
        uwm_values = [float(row[f"unwatermarked_{metric}"]) for row in output_rows]
        delta_values = [float(row[f"delta_{metric}"]) for row in output_rows]
        summary[f"watermarked_{metric}_mean"] = _mean(wm_values)
        summary[f"unwatermarked_{metric}_mean"] = _mean(uwm_values)
        summary[f"delta_{metric}_mean"] = _mean(delta_values)
        summary[f"watermarked_{metric}_std"] = _pstdev(wm_values)
        summary[f"unwatermarked_{metric}_std"] = _pstdev(uwm_values)
        summary[f"delta_{metric}_std"] = _pstdev(delta_values)
        summary[f"watermarked_{metric}_min"] = _min(wm_values)
        summary[f"unwatermarked_{metric}_min"] = _min(uwm_values)
        summary[f"delta_{metric}_min"] = _min(delta_values)
        summary[f"watermarked_{metric}_median"] = _median(wm_values)
        summary[f"unwatermarked_{metric}_median"] = _median(uwm_values)
        summary[f"delta_{metric}_median"] = _median(delta_values)
        summary[f"abs_delta_{metric}_median"] = _median([abs(value) for value in delta_values])
        summary[f"watermarked_{metric}_max"] = _max(wm_values)
        summary[f"unwatermarked_{metric}_max"] = _max(uwm_values)
        summary[f"delta_{metric}_max"] = _max(delta_values)

    output_dir = _create_output_dir(output_root, algorithm, dataset_name)
    sample_scores_path = os.path.join(output_dir, "sample_quality_scores.csv")
    summary_path = os.path.join(output_dir, "summary_metrics.csv")
    config_path = os.path.join(output_dir, "config.json")
    _write_csv(sample_scores_path, output_rows)
    _write_csv(summary_path, [summary])
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "task": "quality_from_records",
                "source_records_path": records_path,
                "source_config": source_config,
                "dataset": dataset_name,
                "algorithm": algorithm,
                "metrics": resolved_metrics,
                "data_path": _resolve_data_path(dataset_name, source_config, data_path),
                "use_edited_text": use_edited_text,
                "strip_prompt": strip_prompt,
                "max_records": max_records,
                "ppl_model_path": effective_ppl_model_path,
                "bertscore_model_path": effective_bertscore_model_path,
                "run_device": run_device,
                "resolved_device": device,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[Quality] samples={len(output_rows)} dataset={dataset_name} algorithm={algorithm}")
    print(f"[Metrics] {', '.join(resolved_metrics)}")
    if "ppl" in resolved_metrics:
        print(f"[PPL Model] {effective_ppl_model_path}")
    if "bertscore" in resolved_metrics:
        print(f"[BERTScore Model] {effective_bertscore_model_path}")
    _print_summary(summary, resolved_metrics)
    print(f"[Output] {output_dir}")
    return {
        "summary": summary,
        "output_dir": output_dir,
        "sample_scores_path": sample_scores_path,
        "summary_path": summary_path,
        "config_path": config_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a detectability run directory, sample_records.jsonl or sample_records.csv. "
             "The sibling JSONL is preferred when present.",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        default="auto",
        help=(
            "Comma-separated metrics or auto. "
            "auto uses log_diversity,ppl for c4 and rougeL,bertscore for cnn_dailymail."
        ),
    )
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_root", type=str, default="evaluation/results")
    parser.add_argument("--raw_text", action="store_true", help="Use raw text columns instead of *_text_edited.")
    parser.add_argument(
        "--strip_prompt",
        type=str,
        choices=["auto", "always", "never"],
        default="auto",
        help="Strip prompt only when present by default.",
    )
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument(
        "--ppl_model_path",
        type=str,
        default=None,
        help="PPL scorer model path. Defaults to models/Qwen2.5-14B.",
    )
    parser.add_argument("--bertscore_model_path", type=str, default=None)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--no_progress", action="store_true")
    args = parser.parse_args()

    assess_quality_from_records(
        input_path=args.input,
        metrics=args.metrics,
        data_path=args.data_path,
        output_root=args.output_root,
        use_edited_text=not args.raw_text,
        strip_prompt=args.strip_prompt,
        max_records=args.max_records,
        ppl_model_path=args.ppl_model_path,
        bertscore_model_path=args.bertscore_model_path,
        run_device=args.device,
        show_progress=not args.no_progress,
    )
