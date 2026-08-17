"""Grid-search AC extraction windows from fixed clean saved generations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.examples import assess_robustness_from_clean_records as reuse
from evaluation.tools import multibit_eval_core as eval_core


def _read_completed(path: Path) -> dict[int, dict[str, Any]]:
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _set_window(watermark: Any, radius: int, fallback: int) -> None:
    watermark.config.v5_layout_search_radius = int(radius)
    watermark.config.v5_layout_fallback_radius = int(fallback)
    watermark.config.config_dict["v5_layout_search_radius"] = int(radius)
    watermark.config.config_dict["v5_layout_fallback_radius"] = int(fallback)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-label", required=True)
    parser.add_argument("--source-records", type=Path, required=True)
    parser.add_argument("--dataset", choices=["c4", "cnn_dailymail"], required=True)
    parser.add_argument("--ac-n", type=int, required=True)
    parser.add_argument("--ac-r", type=int, required=True)
    parser.add_argument("--search-radii", nargs="+", type=int, required=True)
    parser.add_argument("--fallback-radius", type=int, required=True)
    parser.add_argument(
        "--attacks",
        nargs="+",
        default=["word_delete_pure", "word_add_pure"],
    )
    parser.add_argument("--attack-ratio", type=float, default=0.15)
    parser.add_argument("--attack-seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()

    source_config = reuse._read_json(args.source_records.parent / "config.json")
    source_rows = reuse._read_source_rows(args.source_records, args.max_samples)
    if str(source_config.get("algorithm")) != "ACArithmetic":
        raise ValueError("Window search source must be an ACArithmetic run.")
    if str(source_config.get("dataset")) != args.dataset:
        raise ValueError(
            f"Source dataset={source_config.get('dataset')!r}, "
            f"expected {args.dataset!r}"
        )
    tokenizer, watermark = reuse._load_watermark(
        algorithm="ACArithmetic",
        source_config=source_config,
        device=args.device,
        search_radius=args.search_radii[0],
        fallback_radius=args.fallback_radius,
        ac_n=args.ac_n,
        ac_r=args.ac_r,
    )
    effective = eval_core._extract_algorithm_effective_config(
        watermark, "ACArithmetic"
    )
    reuse._validate_ac_detector_compatibility(source_config, effective)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "task": "extended_ac_window_grid",
                "result_label": args.result_label,
                "dataset": args.dataset,
                "ac_n": args.ac_n,
                "ac_r": args.ac_r,
                "search_radii": args.search_radii,
                "fallback_radius": args.fallback_radius,
                "attacks": args.attacks,
                "attack_ratio": args.attack_ratio,
                "attack_seed": args.attack_seed,
                "samples": len(source_rows),
                "source_records": str(args.source_records),
                "source_uses_column": "watermarked_text",
                "detector_effective_config": effective,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    for attack in args.attacks:
        editor_specs = eval_core.map_attack_name_to_editor_specs(
            attack, args.attack_ratio
        )
        editors = eval_core.build_text_editors(
            dataset_name=args.dataset,
            tokenizer=tokenizer,
            prompt_truncate_mode="auto",
            editor_specs=editor_specs,
            attack_seed=args.attack_seed,
        )
        attacked_rows = []
        for source in source_rows:
            attacked_rows.append(
                {
                    **source,
                    "watermarked_text_edited": eval_core.apply_text_editors(
                        source["watermarked_text"],
                        source.get("prompt", ""),
                        editors,
                    ),
                }
            )

        attack_dir = args.output_dir / attack
        attack_dir.mkdir(parents=True, exist_ok=True)
        summaries: list[dict[str, Any]] = []
        for radius in args.search_radii:
            if radius < 0 or radius > args.fallback_radius:
                raise ValueError(
                    f"search radius {radius} must be in [0, "
                    f"{args.fallback_radius}]"
                )
            _set_window(watermark, radius, args.fallback_radius)
            checkpoint_path = attack_dir / f"radius_{radius}.jsonl"
            completed = _read_completed(checkpoint_path)
            with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
                for position, source in enumerate(attacked_rows, start=1):
                    sample_id = int(source["sample_id"])
                    if sample_id in completed:
                        continue
                    bits = eval_core.coerce_bitstring(source["embedded_bits"])
                    started = time.perf_counter()
                    try:
                        runtime = eval_core._prepare_sample_secret_runtime(
                            algorithm_name="ACArithmetic",
                            watermark=watermark,
                            secret_bits=bits,
                        )
                        result = eval_core.to_builtin(
                            watermark.detect_watermark(
                                source["watermarked_text_edited"],
                                return_dict=True,
                                detection_mode="verification",
                                **runtime.detect_kwargs,
                            )
                        )
                        eval_core.sync_backend(args.device)
                        extracted = eval_core.extract_extracted_bits(result)
                        row = {
                            "sample_id": sample_id,
                            "embedded_bits": bits,
                            "extracted_bits": extracted,
                            "payload_match": int(bool(bits and extracted == bits)),
                            "bit_accuracy": float(
                                eval_core.compute_bit_accuracy(
                                    detect_result=result,
                                    expected_bits=bits,
                                    extracted_bits=extracted,
                                )
                            ),
                            "extract_status": result.get("extract_status", ""),
                            "failure_reason": result.get("failure_reason", ""),
                            "exact_symbol_count": int(
                                result.get("exact_symbol_count", 0) or 0
                            ),
                            "erasure_symbol_count": int(
                                result.get("erasure_symbol_count", 0) or 0
                            ),
                            "decode_time_sec": time.perf_counter() - started,
                            "error": "",
                        }
                    except Exception as exc:
                        row = {
                            "sample_id": sample_id,
                            "embedded_bits": bits,
                            "extracted_bits": "",
                            "payload_match": 0,
                            "bit_accuracy": 0.0,
                            "extract_status": "",
                            "failure_reason": "",
                            "exact_symbol_count": 0,
                            "erasure_symbol_count": 0,
                            "decode_time_sec": time.perf_counter() - started,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    checkpoint.write(json.dumps(row, ensure_ascii=False) + "\n")
                    checkpoint.flush()
                    if not row["error"]:
                        completed[sample_id] = row
                    if position % 25 == 0 or position == len(attacked_rows):
                        print(
                            f"[{args.result_label}/{args.dataset}/{attack}] "
                            f"radius={radius} {position}/{len(attacked_rows)}",
                            flush=True,
                        )
            missing = [
                int(row["sample_id"])
                for row in attacked_rows
                if int(row["sample_id"]) not in completed
            ]
            if missing:
                raise RuntimeError(
                    f"{len(missing)} failed samples at radius={radius}; "
                    f"see {checkpoint_path}"
                )
            ordered = [
                completed[int(source["sample_id"])] for source in attacked_rows
            ]
            count = len(ordered)
            matches = sum(int(row["payload_match"]) for row in ordered)
            summaries.append(
                {
                    "result_label": args.result_label,
                    "dataset": args.dataset,
                    "attack": attack,
                    "attack_ratio": args.attack_ratio,
                    "ac_n": args.ac_n,
                    "ac_r": args.ac_r,
                    "search_radius": radius,
                    "fallback_radius": args.fallback_radius,
                    "samples": count,
                    "payload_matches": matches,
                    "wm_payload_match_rate": matches / count,
                    "wm_payload_bit_accuracy": sum(
                        float(row["bit_accuracy"]) for row in ordered
                    )
                    / count,
                    "decode_time_sec_avg": sum(
                        float(row["decode_time_sec"]) for row in ordered
                    )
                    / count,
                    "error_count": sum(bool(row["error"]) for row in ordered),
                    "source_records": str(args.source_records),
                }
            )
            _write_csv(attack_dir / "summary.csv", summaries)

    (args.output_dir / ".done").write_text(
        json.dumps(
            {
                "result_label": args.result_label,
                "dataset": args.dataset,
                "samples": len(source_rows),
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
