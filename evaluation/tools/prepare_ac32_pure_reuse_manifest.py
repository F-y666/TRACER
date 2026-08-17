"""Select one complete saved 32-bit BucketAC corpus per paper configuration."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Requirement:
    label: str
    source_group: str
    robust_ablation: str
    bucket_count: int | None = None
    anchor_length: int | None = None
    kmax: int | None = None


REQUIREMENTS = (
    Requirement("Full32", "ablation_robust", "full", 4, 6, 256),
    Requirement("Table6_GlobalAC", "ablation_robust", "global_ac", 4),
    Requirement("Table6_NoSearch", "ablation_robust", "no_search", 4, 6, 256),
    Requirement("Table6_NoCheck", "ablation_robust", "no_check", 4, 6, 256),
    Requirement("Table6_NoReplica", "ablation_robust", "no_replica", 4, 6, 256),
    Requirement("Table6_NoOuter", "ablation_robust", "no_outer", 4, 6, 256),
    Requirement("Table7_M2", "sensitivity", "full", 2, 6, 256),
    Requirement("Table7_M8", "sensitivity", "full", 8, 6, 256),
    Requirement("Table7_M16", "sensitivity", "full", 16, 6, 2048),
    Requirement("Table7_Anchor4", "sensitivity", "full", 4, 4, 256),
    Requirement("Table7_Anchor8", "sensitivity", "full", 4, 8, 256),
)
DATASETS = ("c4", "cnn_dailymail")
EXPECTED_SAMPLES = {"c4": 500, "cnn_dailymail": 200}
ATTACK_RANK = {
    "word_delete": 0,
    "word_delete_pure": 0,
    "word_add": 1,
    "word_add_pure": 1,
    "synonym_replace": 2,
    "synonym_replace_pure": 2,
    "copy_paste": 3,
    "copy_paste_pure": 3,
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _matches(config: dict[str, Any], requirement: Requirement, dataset: str) -> bool:
    effective = config.get("algorithm_effective_config") or {}
    bit_length = int(
        config.get("net_secret_bit_length")
        or effective.get("payload_bits_length")
        or 0
    )
    if (
        config.get("algorithm") != "ACArithmetic"
        or config.get("task") != "robustness"
        or config.get("dataset") != dataset
        or bit_length != 32
        or str(effective.get("ac_robust_ablation") or "full")
        != requirement.robust_ablation
    ):
        return False
    if requirement.bucket_count is not None and int(effective.get("M") or 0) != requirement.bucket_count:
        return False
    if requirement.anchor_length is not None and int(effective.get("block_anchor_length") or 0) != requirement.anchor_length:
        return False
    if requirement.kmax is not None and int(effective.get("Kmax") or 0) != requirement.kmax:
        return False
    return True


def _validate_records(path: Path, expected_samples: int) -> tuple[bool, str]:
    if not path.is_file() or path.stat().st_size == 0:
        return False, "missing or empty sample_records.csv"
    csv.field_size_limit(2**31 - 1)
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "prompt", "watermarked_text", "embedded_bits"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            return False, f"missing columns: {sorted(missing)}"
        for row in reader:
            count += 1
            if not row.get("watermarked_text"):
                return False, f"row {count} has empty watermarked_text"
            bits = "".join(char for char in str(row.get("embedded_bits", "")) if char in "01")
            if len(bits) != 32:
                return False, f"row {count} has {len(bits)} embedded bits"
    if count != expected_samples:
        return False, f"found {count} rows, expected {expected_samples}"
    return True, "ok"


def _candidate_sort_key(item: tuple[Path, dict[str, Any]]) -> tuple[int, str]:
    path, config = item
    attack = str(config.get("attack") or "")
    return ATTACK_RANK.get(attack, 99), path.parent.name


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=Path("evaluation/results/AC"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    configs_by_group: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for group in {requirement.source_group for requirement in REQUIREMENTS}:
        group_root = args.source_root / group
        entries: list[tuple[Path, dict[str, Any]]] = []
        if group_root.is_dir():
            for path in group_root.rglob("config.json"):
                try:
                    entries.append((path, _read_json(path)))
                except Exception:
                    continue
        configs_by_group[group] = entries

    selected: list[dict[str, Any]] = []
    failures: list[str] = []
    audit: list[dict[str, Any]] = []
    for requirement in REQUIREMENTS:
        for dataset in DATASETS:
            candidates = [
                item
                for item in configs_by_group[requirement.source_group]
                if _matches(item[1], requirement, dataset)
            ]
            candidates.sort(key=_candidate_sort_key)
            chosen: tuple[Path, dict[str, Any]] | None = None
            rejected: list[dict[str, str]] = []
            for config_path, config in candidates:
                records_path = config_path.parent / "sample_records.csv"
                valid, reason = _validate_records(
                    records_path, EXPECTED_SAMPLES[dataset]
                )
                if valid:
                    chosen = config_path, config
                    break
                rejected.append({"path": str(records_path), "reason": reason})
            if chosen is None:
                failures.append(
                    f"{requirement.label}/{dataset}: no complete source "
                    f"under {args.source_root / requirement.source_group}"
                )
                audit.append(
                    {
                        "label": requirement.label,
                        "dataset": dataset,
                        "status": "missing",
                        "candidate_count": len(candidates),
                        "rejected": rejected,
                    }
                )
                continue

            config_path, config = chosen
            effective = config.get("algorithm_effective_config") or {}
            row = {
                "label": requirement.label,
                "dataset": dataset,
                "source_records": str(config_path.parent / "sample_records.csv"),
                "source_attack": str(config.get("attack") or ""),
                "robust_ablation": str(
                    effective.get("ac_robust_ablation") or "full"
                ),
                "bucket_count": int(effective.get("M") or 0),
                "anchor_length": int(effective.get("block_anchor_length") or 0),
                "ac_n": int(effective.get("ecc_codeword_symbols") or 0),
                "ac_r": int(effective.get("block_replicas") or 0),
                "num_samples": EXPECTED_SAMPLES[dataset],
            }
            selected.append(row)
            audit.append(
                {
                    "label": requirement.label,
                    "dataset": dataset,
                    "status": "selected",
                    **row,
                    "candidate_count": len(candidates),
                    "rejected": rejected,
                }
            )

    audit_path = args.output.with_suffix(".audit.json")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures:
        for failure in failures:
            print(f"[Missing] {failure}")
        print(f"[Audit] {audit_path}")
        return 2

    fields = list(selected[0])
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    print(f"[Manifest] {args.output} ({len(selected)} workers)")
    print(f"[Audit] {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
