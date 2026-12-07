"""Re-run pure/local robustness attacks from saved pre-attack generations.

Each worker loads one watermark/model pair, reads the original
``watermarked_text`` from saved generation records, applies all requested
attacks, and decodes the edited text. Generation is never repeated. When both
generation formats are available, the JSONL retains the original text exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from transformers import AutoTokenizer

from evaluation.tools import multibit_eval_core as eval_core
from watermark.auto_watermark import AutoWatermark


BLIND_THRESHOLDS_1E2 = {
    "MPAC": 6.592029584230902,
    "SegmentWM": 7.125920422339123,
    "BalanceMark": 0.32444284226152514,
    "WaterMod": 26.298581418308192,
}




def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_source_records(path: Path, *, prefer_jsonl: bool = True) -> Path:
    """Prefer original generation JSONL when a same-run CSV was supplied."""
    if prefer_jsonl and path.suffix.lower() == ".csv" and path.with_suffix(".jsonl").is_file():
        return path.with_suffix(".jsonl")
    return path


def _read_source_rows(path: Path, max_samples: int | None) -> list[dict[str, str]]:
    """Read compact source fields without changing the original text."""
    csv.field_size_limit(2**31 - 1)
    keep = ("sample_id", "prompt", "watermarked_text", "embedded_bits")
    rows: list[dict[str, str]] = []
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    source = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL record at {path}:{line_number}") from exc
                if not isinstance(source, dict):
                    raise ValueError(f"Expected an object at {path}:{line_number}")
                missing = set(keep).difference(source)
                if missing:
                    raise ValueError(f"Source records are missing fields: {sorted(missing)}")
                rows.append({key: "" if source[key] is None else str(source[key]) for key in keep})
                if max_samples is not None and len(rows) >= max(0, max_samples):
                    break
        if not rows:
            raise ValueError(f"No source rows found: {path}")
        ids = [row["sample_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate sample IDs in source records: {path}")
        return rows
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(keep).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Source records are missing columns: {sorted(missing)}")
        for source in reader:
            rows.append({key: source.get(key, "") for key in keep})
            if max_samples is not None and len(rows) >= max(0, max_samples):
                break
    if not rows:
        raise ValueError(f"No source rows found: {path}")
    return rows


def _read_edited_rows(path: Path) -> dict[int, dict[str, str]]:
    """Read one completed attacked corpus for decode-only rescoring."""
    csv.field_size_limit(2**31 - 1)
    keep = (
        "sample_id",
        "attack",
        "attack_ratio",
        "attack_scope",
        "watermarked_text_edited",
        "error",
    )
    rows: dict[int, dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        # These files are written by eval_core._write_csv using this dialect.
        # Unlike clean generation, completed edited runs retain only their CSV.
        reader = csv.DictReader(handle, escapechar="\\")
        missing = {"sample_id", "watermarked_text_edited"}.difference(
            reader.fieldnames or []
        )
        if missing:
            raise ValueError(
                f"Edited records are missing columns: {sorted(missing)}"
            )
        for source in reader:
            sample_id = int(source["sample_id"])
            if sample_id in rows:
                raise ValueError(
                    f"Duplicate sample_id={sample_id} in {path}"
                )
            rows[sample_id] = {key: source.get(key, "") for key in keep}
    if not rows:
        raise ValueError(f"No edited rows found: {path}")
    return rows


def _parse_job(token: str) -> tuple[str, float]:
    try:
        attack, ratio_text = token.rsplit(":", 1)
        ratio = float(ratio_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected ATTACK:RATIO, got {token!r}") from exc
    if not attack or not 0.0 <= ratio <= 1.0:
        raise argparse.ArgumentTypeError(f"Invalid attack job: {token!r}")
    return attack, ratio


def _ratio_label(ratio: float) -> str:
    return f"{ratio:.2f}".replace(".", "p")


def _load_checkpoint(path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
                if not row.get("error"):
                    completed[int(row["sample_id"])] = row
            except Exception:
                continue
    return completed


def _completed_output_is_valid(
    job_dir: Path,
    expected_samples: int,
    attack_scope: str,
    detection_context: str,
) -> bool:
    required = (
        job_dir / ".done",
        job_dir / "config.json",
        job_dir / "sample_records.csv",
        job_dir / "summary_metrics.csv",
    )
    if any(not path.is_file() or path.stat().st_size == 0 for path in required):
        return False
    try:
        done = _read_json(job_dir / ".done")
        config = _read_json(job_dir / "config.json")
        with (job_dir / "summary_metrics.csv").open(
            encoding="utf-8-sig", newline=""
        ) as handle:
            summary = next(csv.DictReader(handle))
        with (job_dir / "sample_records.csv").open(
            encoding="utf-8-sig", newline=""
        ) as handle:
            csv.field_size_limit(2**31 - 1)
            records = list(csv.DictReader(handle))
    except (OSError, ValueError, TypeError, StopIteration, json.JSONDecodeError):
        return False
    return bool(
        int(done.get("samples", -1)) == expected_samples
        and int(config.get("num_samples", -1)) == expected_samples
        and str(config.get("attack_scope", "full_text")) == attack_scope
        and str(config.get("detection_context", "legacy")) == detection_context
        and int(summary.get("num_samples", -1)) == expected_samples
        and int(summary.get("error_count", -1)) == 0
        and len(records) == expected_samples
        and all(not row.get("error") for row in records)
    )


def _blind_score(result: dict[str, Any]) -> float | None:
    for key in ("blind_score", "blind_z_score", "score", "z_score"):
        value = result.get(key)
        if value is not None:
            return float(value)
    return None


def _detect(
    *,
    watermark: Any,
    algorithm: str,
    text: str,
    bits: str,
    device: str,
    mode: str,
    threshold: float | None = None,
    prompt: str | None = None,
) -> tuple[dict[str, Any], str, float]:
    runtime = eval_core._prepare_sample_secret_runtime(
        algorithm_name=algorithm,
        watermark=watermark,
        secret_bits=bits,
    )
    kwargs: dict[str, Any] = {"return_dict": True, "detection_mode": mode}
    if prompt and algorithm == "SegmentWM":
        # SegmentWM does not implement detector-side prompt stripping. Remove
        # only the known prefix, preserving continuation whitespace exactly.
        if not text.startswith(prompt):
            raise ValueError("SegmentWM strip_prompt requires the saved prompt prefix.")
        text = text[len(prompt):]
    elif prompt:
        kwargs["prompt"] = prompt
    if mode == "verification":
        kwargs.update(runtime.detect_kwargs)
    elif threshold is not None:
        kwargs["blind_threshold"] = float(threshold)
    started = time.perf_counter()
    result = eval_core.to_builtin(watermark.detect_watermark(text, **kwargs))
    eval_core.sync_backend(device)
    return result, eval_core.extract_extracted_bits(result), time.perf_counter() - started


def _compact_debug(prefix: str, result: dict[str, Any]) -> dict[str, Any]:
    return eval_core._extract_detect_debug_fields(prefix, result, include_detailed=False)


def _build_row(
    *,
    source: dict[str, str],
    source_records: Path,
    dataset: str,
    algorithm: str,
    result_label: str,
    attack: str,
    ratio: float,
    edited_text: str,
    watermark: Any,
    device: str,
    run_blind: bool,
    blind_threshold: float | None,
    attack_scope: str,
    detection_context: str,
    original_completion: str,
    edited_completion: str,
) -> dict[str, Any]:
    sample_id = int(source["sample_id"])
    bits = eval_core.coerce_bitstring(source["embedded_bits"])
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "dataset": dataset,
        "algorithm": result_label,
        "implementation_algorithm": algorithm,
        "attack": attack,
        "attack_ratio": ratio,
        "attack_scope": attack_scope,
        "detection_context": detection_context,
        "source_records": str(source_records),
        "watermarked_text_edited": edited_text,
        "prompt_preserved": int(
            not source.get("prompt")
            or edited_text.startswith(source.get("prompt", ""))
        ),
        "prompt_word_count": len(re.findall(r"\S+", source.get("prompt", ""))),
        "original_completion_word_count": len(
            re.findall(r"\S+", original_completion)
        ),
        "edited_completion_word_count": len(
            re.findall(r"\S+", edited_completion)
        ),
        "embedded_bits": bits,
        "verification_extracted_bits": "",
        "verification_payload_match": 0,
        "verification_payload_bit_accuracy": 0.0,
        "verification_is_watermarked": 0,
        "verification_decode_time_sec": 0.0,
        "blind_evaluated": int(run_blind),
        "blind_extracted_bits": "",
        "blind_extracted_bits_raw": "",
        "blind_payload_match": 0,
        "blind_score": "",
        "blind_threshold": "" if blind_threshold is None else blind_threshold,
        "blind_is_watermarked": 0,
        "blind_accepted_wrong": 0,
        "blind_decode_time_sec": 0.0,
        "error": "",
    }
    try:
        verification, extracted, elapsed = _detect(
            watermark=watermark,
            algorithm=algorithm,
            text=edited_text,
            bits=bits,
            device=device,
            mode="verification",
            prompt=(
                source.get("prompt")
                if detection_context == "strip_prompt"
                else None
            ),
        )
        match = eval_core.compute_message_match(
            detect_result=verification,
            expected_bits=bits,
            extracted_bits=extracted,
        )
        row.update(
            {
                "verification_extracted_bits": extracted,
                "verification_payload_match": int(match),
                "verification_payload_bit_accuracy": float(
                    eval_core.compute_bit_accuracy(
                        detect_result=verification,
                        expected_bits=bits,
                        extracted_bits=extracted,
                    )
                ),
                "verification_is_watermarked": int(
                    bool(verification.get("is_watermarked", False))
                ),
                "verification_decode_time_sec": elapsed,
            }
        )
        row.update(_compact_debug("verification", verification))

        if run_blind:
            blind, blind_extracted, blind_elapsed = _detect(
                watermark=watermark,
                algorithm=algorithm,
                text=edited_text,
                bits=bits,
                device=device,
                mode="blind",
                threshold=blind_threshold,
                prompt=(
                    source.get("prompt")
                    if detection_context == "strip_prompt"
                    else None
                ),
            )
            blind_extracted_raw = blind_extracted
            if bits and len(blind_extracted) > len(bits):
                blind_extracted = blind_extracted[: len(bits)]
            blind_match = bool(bits and blind_extracted == bits)
            score = _blind_score(blind)
            if algorithm in {"tracer", "ANS"}:
                accepted = bool(
                    blind.get("blind_is_watermarked", blind.get("is_watermarked", False))
                )
            else:
                if score is None or blind_threshold is None:
                    raise ValueError(f"{algorithm} blind detector did not return a score")
                accepted = score >= blind_threshold
            row.update(
                {
                    "blind_extracted_bits": blind_extracted,
                    "blind_extracted_bits_raw": blind_extracted_raw,
                    "blind_payload_match": int(blind_match),
                    "blind_score": "" if score is None else score,
                    "blind_is_watermarked": int(accepted),
                    "blind_accepted_wrong": int(accepted and not blind_match),
                    "blind_decode_time_sec": blind_elapsed,
                }
            )
            row.update(_compact_debug("blind", blind))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row.get(key, 0) or 0) for row in rows) / len(rows)


def _write_outputs(
    *,
    job_dir: Path,
    rows: list[dict[str, Any]],
    source_records: Path,
    source_config: dict[str, Any],
    algorithm: str,
    result_label: str,
    attack: str,
    ratio: float,
    attack_seed: int,
    blind_threshold: float | None,
    detector_effective_config: dict[str, Any],
    search_radius: int,
    fallback_radius: int,
    attack_scope: str,
    detection_context: str,
    edited_records_source: Path | None,
) -> None:
    eval_core._write_csv(str(job_dir / "sample_records.csv"), rows)
    blind_evaluated = bool(rows[0]["blind_evaluated"])
    failures = (
        sum(not bool(row["blind_payload_match"]) for row in rows)
        if blind_evaluated
        else 0
    )
    accepted_wrong = sum(bool(row["blind_accepted_wrong"]) for row in rows)
    verification_matches = sum(bool(row["verification_payload_match"]) for row in rows)
    blind_matches = sum(bool(row["blind_payload_match"]) for row in rows)
    summary = {
        "task": "robustness_from_clean_records",
        "algorithm": result_label,
        "implementation_algorithm": algorithm,
        "net_secret_bit_length": source_config.get("net_secret_bit_length", ""),
        "dataset": source_config["dataset"],
        "attack": attack,
        "attack_ratio": ratio,
        "attack_scope": attack_scope,
        "detection_context": detection_context,
        "num_samples": len(rows),
        "source_records": str(source_records),
        "attack_seed": attack_seed,
        "search_radius": search_radius if algorithm == "tracer" else "",
        "fallback_radius": fallback_radius if algorithm == "tracer" else "",
        "verification_match_count": verification_matches,
        "verification_exact_recovery": _mean(rows, "verification_payload_match"),
        "verification_bit_accuracy": _mean(rows, "verification_payload_bit_accuracy"),
        "verification_accept_rate": _mean(rows, "verification_is_watermarked"),
        "verification_decode_time_sec": _mean(rows, "verification_decode_time_sec"),
        "blind_evaluated": int(blind_evaluated),
        "blind_threshold_fpr_1e_2": "" if blind_threshold is None else blind_threshold,
        "blind_match_count": blind_matches,
        "blind_failure_count": failures,
        "blind_accepted_wrong_count": accepted_wrong,
        "blind_exact_recovery": _mean(rows, "blind_payload_match"),
        "blind_accept_rate": _mean(rows, "blind_is_watermarked"),
        "blind_accepted_wrong_rate": _mean(rows, "blind_accepted_wrong"),
        "blind_accepted_wrong_given_failure": (
            accepted_wrong / failures if failures else 0.0
        ),
        "blind_decode_time_sec": _mean(rows, "blind_decode_time_sec"),
        "error_count": sum(bool(row.get("error")) for row in rows),
    }
    eval_core._write_csv(str(job_dir / "summary_metrics.csv"), [summary])
    config = {
        "task": "robustness_from_clean_records",
        "algorithm": result_label,
        "implementation_algorithm": algorithm,
        "net_secret_bit_length": source_config.get("net_secret_bit_length"),
        "net_secret_seed": source_config.get("net_secret_seed"),
        "dataset": source_config["dataset"],
        "model_path": source_config["model_path"],
        "max_new_tokens": source_config["max_new_tokens"],
        "num_samples": len(rows),
        "attack": attack,
        "attack_ratio": ratio,
        "attack_seed": attack_seed,
        "attack_scope": attack_scope,
        "detection_context": detection_context,
        "attack_implementation": "pure/local; preserves untouched source formatting",
        "source_records": str(source_records),
        "source_uses_column": "watermarked_text",
        "edited_records_source": (
            str(edited_records_source) if edited_records_source else None
        ),
        "search_radius": search_radius if algorithm == "tracer" else None,
        "fallback_radius": (
            fallback_radius if algorithm == "tracer" else None
        ),
        "blind_threshold_fpr_1e_2": blind_threshold,
        "sample_record_mode": "compact",
        "detector_effective_config": detector_effective_config,
    }
    (job_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_watermark(
    *,
    algorithm: str,
    source_config: dict[str, Any],
    device: str,
    search_radius: int,
    fallback_radius: int,
    ac_n: int | None,
    ac_r: int | None,
    load_generation_model: bool = False,
) -> tuple[Any, Any]:
    model_path = str(source_config["model_path"])
    dataset = str(source_config["dataset"])
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    # AC syncblock replay, like ANS/PacketMark/XMark extraction, only needs
    # the tokenizer. Generation callers must explicitly request the model.
    model = (
        object()
        if not load_generation_model and algorithm in {"tracer", "ANS", "PacketMark", "XMark"}
        else eval_core.load_model(model_path, device=device)
    )
    transformers_config = eval_core.build_transformers_config(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=int(source_config["max_new_tokens"]),
        prompted_generation=bool(eval_core.DATASET_SPECS[dataset]["prompted_generation"]),
    )
    overrides = None
    ac_variant = None
    ac_profile = None
    ac_k0 = None
    ac_kmax = None
    net_secret_bit_length = int(source_config.get("net_secret_bit_length") or 16)
    net_secret_seed = str(source_config.get("net_secret_seed") or "1203")
    if algorithm == "tracer":
        source_effective = source_config.get("algorithm_effective_config") or {}
        net_secret_bit_length = int(
            source_config.get("net_secret_bit_length")
            or source_effective.get("payload_bits_length")
            or 16
        )
        ac_variant = str(source_effective.get("ac_variant") or "profiled_robust")
        ac_profile = str(source_effective.get("ac_profile") or "v5_syncblock")
        ac_k0 = int(source_effective.get("K0", 50))
        ac_kmax = int(source_effective.get("Kmax", 256))
        overrides = {
            "M": int(source_effective.get("M", 4)),
            "precision_B": int(source_effective.get("precision_B", 8)),
            "ac_robust_ablation": str(
                source_effective.get("ac_robust_ablation") or "full"
            ),
            "print_step_stats": False,
            "ac_diagnostics_enable": False,
        }
        for key in (
            "bucket_sampling_strategy", "bucket_top_p",
            "bucket_top_p_min_bucket_candidates", "bucket_top_p_max_k",
            "ac_prob_mode", "ac_fixed_lambda",
        ):
            if source_effective.get(key) is not None:
                overrides[key] = source_effective[key]
        if ac_variant != "raw_bits":
            source_n = int(source_effective.get("ecc_codeword_symbols") or 0)
            source_r = int(source_effective.get("block_replicas") or 0)
            effective_n = int(ac_n) if ac_n is not None else source_n
            effective_r = int(ac_r) if ac_r is not None else source_r
            if effective_n <= 0 or effective_r <= 0:
                raise ValueError(
                    "Saved AC syncblock records must declare positive "
                    "ecc_codeword_symbols and block_replicas."
                )
            overrides.update(
                {
                    "v5_auto_length_params": False,
                    "block_symbol_bits": int(
                        source_effective.get("block_symbol_bits", 8)
                    ),
                    "v5_outer_code_k": int(
                        source_effective.get("ecc_payload_symbols", 2)
                    ),
                    "v5_outer_code_n": effective_n,
                    "block_replicas": effective_r,
                    "anchor_length": int(
                        source_effective.get("block_anchor_length", 6)
                    ),
                    "anchor_min_match_ratio": float(
                        source_effective.get("anchor_min_match_ratio", 0.75)
                    ),
                    "anchor_candidate_topk": int(
                        source_effective.get("anchor_candidate_topk", 4)
                    ),
                    "block_local_crc_bits": int(
                        source_effective.get("block_local_crc_bits", 8)
                    ),
                    "block_local_check_type": str(
                        source_effective.get("block_local_check_type", "hmac")
                    ),
                    "block_decode_mode": str(
                        source_effective.get(
                            "block_decode_mode", "exact_or_erasure"
                        )
                    ),
                    "interleave_enable": bool(
                        source_effective.get("interleave_enable", False)
                    ),
                    "use_cached_ids_for_clean_detect": bool(
                        source_effective.get(
                            "use_cached_ids_for_clean_detect", False
                        )
                    ),
                    "v5_layout_estimated_block_tokens": 18,
                    "v5_layout_jitter_tokens": 2,
                    "v5_layout_search_radius": search_radius,
                    "v5_layout_fallback_radius": fallback_radius,
                }
            )
    algorithm_config = (
        os.getenv("MARKLLM_ANS_CONFIG", "config/ANS.json")
        if algorithm == "ANS"
        else (
            os.getenv("MARKLLM_PACKETMARK_CONFIG", "config/PacketMark.json")
            if algorithm == "PacketMark"
            else f"config/{algorithm}.json"
        )
    )
    load_kwargs = eval_core.build_algorithm_load_kwargs(
        algorithm_name=algorithm,
        task_name="robustness",
        ac_k0=ac_k0,
        ac_kmax=ac_kmax,
        ac_variant=ac_variant,
        ac_profile=ac_profile,
        ac_config_overrides=overrides,
        net_secret_bit_length=net_secret_bit_length,
        net_secret_seed=net_secret_seed,
    )
    if algorithm == "SegmentWM":
        # Saved generation parameters take precedence over the launcher's
        # current defaults when replaying an existing keyed carrier.
        source_effective = source_config.get("algorithm_effective_config") or {}
        for key in (
            "rs_parameter_policy", "rs_min_code_rate",
            "rs_min_recovery_rate", "rs_max_symbol_bits", "delta",
        ):
            if key in source_effective:
                load_kwargs[key] = source_effective[key]
    watermark = AutoWatermark.load(
        algorithm,
        algorithm_config=algorithm_config,
        transformers_config=transformers_config,
        **load_kwargs,
    )
    return tokenizer, watermark


def _validate_ac_detector_compatibility(
    source_config: dict[str, Any],
    detector_config: dict[str, Any],
) -> None:
    """Fail before decoding if generation-critical AC settings changed."""
    source = source_config.get("algorithm_effective_config") or {}
    critical = (
        "ac_variant",
        "ac_profile",
        "ac_robust_ablation",
        "payload_bits_length",
        "M",
        "precision_B",
        "K0",
        "Kmax",
        "bucket_sampling_strategy",
        "bucket_top_p",
        "bucket_top_p_min_bucket_candidates",
        "bucket_top_p_max_k",
        "ac_prob_mode",
        "ac_fixed_lambda",
        "ecc_payload_symbols",
        "ecc_codeword_symbols",
        "block_anchor_length",
        "block_symbol_bits",
        "block_local_crc_bits",
        "block_local_check_type",
        "block_replicas",
        "anchor_min_match_ratio",
        "anchor_candidate_topk",
        "block_decode_mode",
        "interleave_enable",
        "use_cached_ids_for_clean_detect",
    )
    mismatches = []
    for key in critical:
        if key in source and source[key] != detector_config.get(key):
            mismatches.append(
                f"{key}: source={source[key]!r}, detector={detector_config.get(key)!r}"
            )
    if mismatches:
        raise ValueError(
            "AC detector is incompatible with the saved generation: "
            + "; ".join(mismatches)
        )


def _validate_segmentwm_detector_compatibility(
    source_config: dict[str, Any],
    detector_config: dict[str, Any],
) -> None:
    """Prevent rescoring a keyed carrier with different RS or RNG settings."""
    source = source_config.get("algorithm_effective_config") or {}
    critical = (
        "rs_parameter_policy", "rs_min_code_rate", "rs_min_recovery_rate",
        "rs_max_symbol_bits",
        "mode", "gamma", "delta", "seed", "salt_key", "prefix_length",
        "f_scheme", "scoring_method", "segment_bit", "segments_num",
        "gf_segments_num", "payload_bitwidth", "net_secret_padding_bits",
        "decode_backend", "z_threshold", "p_threshold",
    )
    mismatches = [
        f"{key}: source={source[key]!r}, detector={detector_config.get(key)!r}"
        for key in critical
        if key in source and source[key] != detector_config.get(key)
    ]
    if mismatches:
        raise ValueError(
            "SegmentWM detector is incompatible with the saved generation: "
            + "; ".join(mismatches)
        )


def _validate_packetmark_detector_compatibility(
    source_config: dict[str, Any],
    detector_config: dict[str, Any],
) -> None:
    """Reject replay when the saved PacketMark carrier cannot be verified."""
    source = source_config.get("algorithm_effective_config")
    if not isinstance(source, dict):
        raise ValueError("PacketMark saved generation lacks algorithm_effective_config")
    # Extraction-only search settings may intentionally differ in an ablation.
    # These fields instead define the generated carrier and authenticated record.
    critical = (
        "protocol_version", "key", "block_id", "target_completion_tokens",
        "robust_framing_enabled", "robust_framing_version", "robust_frame_nonce",
        "robust_frame_tag_bits", "highrate_carrier_symbol_count",
        "highrate_record_mode", "highrate_direct_record_budget",
        "highrate_direct_record_nonce", "check_bits",
        "highrate_outer_codeword_symbols",
    )
    missing = [f"{side}.{key}" for side, config in
               (("source", source), ("detector", detector_config))
               for key in critical if key not in config or config[key] is None]
    if missing:
        raise ValueError("PacketMark replay cannot verify missing fields: " + ", ".join(missing))
    width = source_config.get("net_secret_bit_length")
    if width is None or detector_config.get("payload_length") is None:
        raise ValueError("PacketMark replay requires source and detector payload widths")
    if int(width) != int(detector_config["payload_length"]):
        raise ValueError("PacketMark detector payload width differs from saved generation")
    mismatches = []
    for key in critical:
        saved, current = source[key], detector_config[key]
        if key == "highrate_outer_codeword_symbols":
            if not isinstance(saved, dict) or not isinstance(current, dict):
                raise ValueError("PacketMark replay requires explicit codeword-length mappings")
            saved = {str(k): v for k, v in saved.items()}
            current = {str(k): v for k, v in current.items()}
            if str(width) not in saved or str(width) not in current:
                raise ValueError("PacketMark codeword-length mapping lacks the saved payload width")
            # Only the length for the payload being replayed defines this carrier.
            saved, current = saved[str(width)], current[str(width)]
        if saved != current:
            # Do not expose the key or other potentially sensitive values in logs.
            mismatches.append(key)
    if mismatches:
        raise ValueError("PacketMark detector is incompatible with the saved generation: "
                         + ", ".join(mismatches))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm", choices=eval_core.TARGET_ALGORITHMS, required=True,
    )
    parser.add_argument("--dataset", choices=["c4", "cnn_dailymail"], required=True)
    parser.add_argument("--result-label", default=None)
    parser.add_argument("--source-records", type=Path, required=True,
                        help="Generation records (.jsonl or .csv); a same-run JSONL is preferred.")
    parser.add_argument("--exact-source-records", action="store_true",
                        help="Replay the selected file for protocols with pinned source records.")
    parser.add_argument("--jobs", nargs="+", type=_parse_job, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--expected-samples",
        type=int,
        default=None,
        help="Require this exact number of saved clean records before attacking.",
    )
    parser.add_argument("--attack-seed", type=int, default=42)
    parser.add_argument(
        "--attack-scope",
        choices=["full_text", "completion"],
        default="full_text",
        help=(
            "Apply edits to the complete saved text (legacy behavior) or only "
            "to the generated continuation while preserving the prompt."
        ),
    )
    parser.add_argument(
        "--detection-context",
        choices=["full_context", "strip_prompt"],
        default="full_context",
        help=(
            "Keep the complete prompt plus continuation as detector input, "
            "or explicitly request detector-side prompt stripping."
        ),
    )
    parser.add_argument(
        "--preedited-root",
        type=Path,
        default=None,
        help=(
            "Decode-only mode. Read ATTACK/rate_X/sample_records.csv below "
            "this label/dataset root instead of applying attacks again."
        ),
    )
    parser.add_argument("--blind-rates", nargs="*", type=float, default=[0.1])
    parser.add_argument("--no-blind", action="store_true")
    parser.add_argument("--ac-n", type=int, default=None)
    parser.add_argument("--ac-r", type=int, default=None)
    parser.add_argument("--search-radius", type=int, default=24)
    parser.add_argument("--fallback-radius", type=int, default=96)
    args = parser.parse_args()

    args.source_records = _resolve_source_records(args.source_records, prefer_jsonl=not args.exact_source_records)
    print(f"[Source records] {args.source_records}", flush=True)
    source_config = _read_json(args.source_records.parent / "config.json")
    source_rows = _read_source_rows(args.source_records, args.max_samples)
    dataset = str(source_config["dataset"])
    result_label = args.result_label or args.algorithm
    source_algorithm = source_config.get("algorithm", "")
    if source_algorithm != args.algorithm:
        raise ValueError(
            f"Source algorithm is {source_algorithm!r}, expected {args.algorithm!r}"
        )
    if dataset != args.dataset:
        raise ValueError(f"Source dataset is {dataset!r}, expected {args.dataset!r}")
    if args.algorithm == "tracer":
        effective = source_config.get("algorithm_effective_config") or {}
        source_n = effective.get("ecc_codeword_symbols")
        source_r = effective.get("block_replicas")
        if (
            args.ac_n is not None
            and source_n is not None
            and int(source_n) != args.ac_n
        ):
            raise ValueError(f"Source AC n={source_n}, expected n={args.ac_n}")
        if (
            args.ac_r is not None
            and source_r is not None
            and int(source_r) != args.ac_r
        ):
            raise ValueError(f"Source AC R={source_r}, expected R={args.ac_r}")
    expected_samples = (
        int(args.expected_samples)
        if args.expected_samples is not None
        else (500 if dataset == "c4" else 200)
    )
    if expected_samples <= 0:
        raise ValueError("--expected-samples must be positive when provided")
    if (args.expected_samples is not None or args.max_samples is None) and len(source_rows) != expected_samples:
        raise ValueError(
            f"Expected the complete {dataset} corpus ({expected_samples} rows), "
            f"but found {len(source_rows)} rows in {args.source_records}"
        )
    tokenizer, watermark = _load_watermark(
        algorithm=args.algorithm,
        source_config=source_config,
        device=args.device,
        search_radius=args.search_radius,
        fallback_radius=args.fallback_radius,
        ac_n=args.ac_n,
        ac_r=args.ac_r,
    )
    detector_effective_config = eval_core._extract_algorithm_effective_config(
        watermark, args.algorithm
    )
    if args.algorithm == "tracer":
        _validate_ac_detector_compatibility(
            source_config, detector_effective_config
        )
    elif args.algorithm == "SegmentWM":
        _validate_segmentwm_detector_compatibility(
            source_config, detector_effective_config
        )
    elif args.algorithm == "PacketMark":
        _validate_packetmark_detector_compatibility(
            source_config, detector_effective_config
        )
    threshold = BLIND_THRESHOLDS_1E2.get(args.algorithm)

    for attack, ratio in args.jobs:
        label = "no_attack" if attack == "none" else attack
        job_dir = args.output_root / result_label / dataset / label / f"rate_{_ratio_label(ratio)}"
        if _completed_output_is_valid(
            job_dir,
            len(source_rows),
            args.attack_scope,
            args.detection_context,
        ):
            print(f"[Skip] {args.algorithm} {dataset} {attack} {ratio:.2f}", flush=True)
            continue
        if (job_dir / ".done").exists():
            print(
                f"[Rebuild invalid output] {args.algorithm} {dataset} "
                f"{attack} {ratio:.2f}",
                flush=True,
            )
        job_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = job_dir / "sample_records.jsonl"
        completed = _load_checkpoint(checkpoint_path)
        edited_records_path = None
        edited_rows = None
        editors = None
        if args.preedited_root is not None:
            edited_records_path = (
                args.preedited_root
                / label
                / f"rate_{_ratio_label(ratio)}"
                / "sample_records.csv"
            )
            if not edited_records_path.is_file():
                raise FileNotFoundError(
                    f"Missing pre-edited records: {edited_records_path}"
                )
            edited_rows = _read_edited_rows(edited_records_path)
            expected_ids = {
                int(source["sample_id"]) for source in source_rows
            }
            if set(edited_rows) != expected_ids:
                raise ValueError(
                    f"Pre-edited sample IDs do not match {args.source_records}: "
                    f"expected={len(expected_ids)}, found={len(edited_rows)}"
                )
            for edited_source in edited_rows.values():
                if edited_source.get("error"):
                    raise ValueError(
                        f"Pre-edited records contain errors: {edited_records_path}"
                    )
                saved_attack = edited_source.get("attack")
                if saved_attack and saved_attack != attack:
                    raise ValueError(
                        f"Pre-edited attack={saved_attack!r}, expected "
                        f"{attack!r}: {edited_records_path}"
                    )
                saved_ratio = edited_source.get("attack_ratio")
                if saved_ratio and abs(float(saved_ratio) - ratio) > 1e-9:
                    raise ValueError(
                        f"Pre-edited attack_ratio={saved_ratio!r}, expected "
                        f"{ratio}: {edited_records_path}"
                    )
                saved_scope = edited_source.get("attack_scope")
                if saved_scope and saved_scope != args.attack_scope:
                    raise ValueError(
                        f"Pre-edited attack_scope={saved_scope!r}, expected "
                        f"{args.attack_scope!r}: {edited_records_path}"
                    )
        else:
            specs = eval_core.map_attack_name_to_editor_specs(attack, ratio)
            editors = eval_core.build_text_editors(
                dataset_name=dataset,
                tokenizer=tokenizer,
                prompt_truncate_mode=(
                    "none" if args.attack_scope == "completion" else "auto"
                ),
                editor_specs=specs,
                attack_seed=args.attack_seed,
            )
        run_blind = not args.no_blind and attack != "none" and any(
            abs(ratio - selected) < 1e-9 for selected in args.blind_rates
        )
        with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
            for position, source in enumerate(source_rows, start=1):
                sample_id = int(source["sample_id"])
                source_text = source["watermarked_text"]
                prompt = source.get("prompt", "")
                if edited_rows is not None:
                    edited = edited_rows[sample_id]["watermarked_text_edited"]
                    if prompt and not edited.startswith(prompt):
                        raise ValueError(
                            f"sample_id={sample_id}: pre-edited text does not "
                            "preserve its prompt"
                        )
                    original_completion = (
                        source_text[len(prompt) :]
                        if prompt and source_text.startswith(prompt)
                        else source_text
                    )
                    edited_completion = (
                        edited[len(prompt) :] if prompt else edited
                    )
                elif args.attack_scope == "completion":
                    if prompt and not source_text.startswith(prompt):
                        raise ValueError(
                            f"sample_id={sample_id}: saved text does not start "
                            "with its prompt; refusing to attack the full text"
                        )
                    original_completion = (
                        source_text[len(prompt) :] if prompt else source_text
                    )
                    edited_completion = eval_core.apply_text_editors(
                        original_completion, prompt, editors
                    )
                    edited = prompt + edited_completion
                else:
                    original_completion = (
                        source_text[len(prompt) :]
                        if prompt and source_text.startswith(prompt)
                        else source_text
                    )
                    edited = eval_core.apply_text_editors(
                        source_text, prompt, editors
                    )
                    edited_completion = (
                        edited[len(prompt) :]
                        if prompt and edited.startswith(prompt)
                        else edited
                    )
                if sample_id in completed:
                    continue
                row = _build_row(
                    source=source,
                    source_records=args.source_records,
                    dataset=dataset,
                    algorithm=args.algorithm,
                    result_label=result_label,
                    attack=attack,
                    ratio=ratio,
                    edited_text=edited,
                    watermark=watermark,
                    device=args.device,
                    run_blind=run_blind,
                    blind_threshold=threshold,
                    attack_scope=args.attack_scope,
                    detection_context=args.detection_context,
                    original_completion=original_completion,
                    edited_completion=edited_completion,
                )
                checkpoint.write(json.dumps(row, ensure_ascii=False) + "\n")
                checkpoint.flush()
                if not row["error"]:
                    completed[sample_id] = row
                if position % 25 == 0 or position == len(source_rows):
                    print(
                        f"[{args.algorithm}/{dataset}] {attack} {ratio:.2f} "
                        f"{position}/{len(source_rows)}",
                        flush=True,
                    )
        missing = [
            int(source["sample_id"])
            for source in source_rows
            if int(source["sample_id"]) not in completed
        ]
        if missing:
            raise RuntimeError(
                f"{len(missing)} samples failed; see {checkpoint_path}"
            )
        ordered = [completed[int(source["sample_id"])] for source in source_rows]
        _write_outputs(
            job_dir=job_dir,
            rows=ordered,
            source_records=args.source_records,
            source_config=source_config,
            algorithm=args.algorithm,
            result_label=result_label,
            attack=attack,
            ratio=ratio,
            attack_seed=args.attack_seed,
            blind_threshold=threshold if run_blind else None,
            detector_effective_config=detector_effective_config,
            search_radius=args.search_radius,
            fallback_radius=args.fallback_radius,
            attack_scope=args.attack_scope,
            detection_context=args.detection_context,
            edited_records_source=edited_records_path,
        )
        checkpoint_path.unlink(missing_ok=True)
        (job_dir / ".done").write_text(
            json.dumps(
                {
                    "algorithm": args.algorithm,
                    "dataset": dataset,
                    "attack": attack,
                    "attack_ratio": ratio,
                    "attack_scope": args.attack_scope,
                    "detection_context": args.detection_context,
                    "samples": len(ordered),
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[Done] {job_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
