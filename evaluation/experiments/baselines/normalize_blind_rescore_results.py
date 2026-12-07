"""Normalize blind-rescore payloads to the declared net payload width.

Some detectors expose auxiliary decoded blocks after the net payload.  The
presence score may legitimately use those blocks, but exact payload recovery
and accepted-wrong classification must compare the declared payload only.
This postprocessor preserves the detector output in ``blind_extracted_bits_raw``
and stores the width-normalized payload in ``blind_extracted_bits``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any


THRESHOLDS = {
    "MPAC": {"fpr_1e-2": 6.592029584230902, "fpr_1e-3": 11.40646864203468},
    "SegmentWM": {"fpr_1e-2": 7.125920422339123, "fpr_1e-3": 10.998410565396938},
    "BalanceMark": {"fpr_1e-2": 0.32444284226152514, "fpr_1e-3": 0.45883146774112354},
    "WaterMod": {"fpr_1e-2": 26.298581418308192, "fpr_1e-3": 35.17606256279276},
}


def normalize_row(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    embedded_bits = str(row.get("embedded_bits", ""))
    previous_bits = str(row.get("blind_extracted_bits", ""))
    raw_bits = str(row.get("blind_extracted_bits_raw", previous_bits))
    normalized_bits = (
        raw_bits[: len(embedded_bits)]
        if embedded_bits and len(raw_bits) > len(embedded_bits)
        else raw_bits
    )
    changed = (
        row.get("blind_extracted_bits_raw") != raw_bits
        or previous_bits != normalized_bits
        or bool(row.get("blind_payload_match"))
        != bool(embedded_bits and normalized_bits == embedded_bits)
    )
    row["blind_extracted_bits_raw"] = raw_bits
    row["blind_extracted_bits"] = normalized_bits
    row["blind_payload_match"] = bool(
        embedded_bits and normalized_bits == embedded_bits
    )
    return row, changed


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def summarize_run(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid = [row for row in rows if not row.get("error")]
    first = rows[0]
    algorithm = str(first["algorithm"])
    n_match = sum(bool(row["blind_payload_match"]) for row in valid)
    n_fail = len(valid) - n_match
    output = []
    for threshold_name, threshold in THRESHOLDS[algorithm].items():
        accepted_key = f"accepted_{threshold_name}"
        n_accepted_wrong = sum(
            bool(row[accepted_key])
            and bool(row["blind_extracted_bits"])
            and not bool(row["blind_payload_match"])
            for row in valid
        )
        output.append(
            {
                "dataset": first["dataset"],
                "algorithm": algorithm,
                "run_name": first["run_name"],
                "attack": first["attack"],
                "threshold_name": threshold_name,
                "threshold": threshold,
                "n_total": len(valid),
                "n_errors": len(rows) - len(valid),
                "n_match": n_match,
                "n_fail": n_fail,
                "n_accepted_wrong": n_accepted_wrong,
                "p_aw_given_fail": (
                    n_accepted_wrong / n_fail if n_fail > 0 else 0.0
                ),
            }
        )
    return output


def atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    total_rows = 0
    changed_rows = 0
    for dataset_dir in sorted(
        path for path in root.iterdir() if path.is_dir() and path.name in {"c4", "cnn_dailymail"}
    ):
        summaries: list[dict[str, Any]] = []
        for jsonl_path in sorted(dataset_dir.glob("*_blind.jsonl")):
            rows = [
                json.loads(line)
                for line in jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            normalized_rows = []
            file_changed = False
            for row in rows:
                normalized, changed = normalize_row(row)
                normalized_rows.append(normalized)
                file_changed = file_changed or changed
                total_rows += 1
                changed_rows += int(changed)
            if file_changed:
                atomic_write_jsonl(jsonl_path, normalized_rows)
            summaries.extend(summarize_run(normalized_rows))
        atomic_write_csv(dataset_dir / "summary.csv", summaries)

    print(
        json.dumps(
            {
                "root": str(root),
                "total_rows": total_rows,
                "changed_rows": changed_rows,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
