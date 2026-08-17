from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def _float_value(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return 0.0 if value == "" else float(value)


def _int_value(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    return 0 if value == "" else int(float(value))


def collect_rows(root: Path) -> list[dict[str, Any]]:
    latest_by_key: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
    for summary_path in root.glob("robustness/*/summary_metrics.csv"):
        with summary_path.open(newline="") as f:
            reader = csv.DictReader(f)
            for metric_row in reader:
                row = {
                    "dataset": metric_row.get("dataset", ""),
                    "attack": metric_row.get("attack", ""),
                    "attack_ratio": metric_row.get("attack_ratio", ""),
                    "samples": _int_value(metric_row, "samples"),
                    "wm_payload_match_rate": _float_value(metric_row, "wm_payload_match_rate"),
                    "wm_end_to_end_success_rate": _float_value(metric_row, "wm_end_to_end_success_rate"),
                    "wm_payload_bit_accuracy": _float_value(metric_row, "wm_payload_bit_accuracy"),
                    "TPR": _float_value(metric_row, "TPR"),
                    "TNR": _float_value(metric_row, "TNR"),
                    "FPR": _float_value(metric_row, "FPR"),
                    "FNR": _float_value(metric_row, "FNR"),
                    "max_samples": metric_row.get("max_samples", ""),
                    "max_new_tokens": metric_row.get("max_new_tokens", ""),
                    "net_secret_bit_length": metric_row.get("net_secret_bit_length", ""),
                    "run_dir": str(summary_path.parent),
                }
                key = (row["dataset"], row["attack"], row["attack_ratio"])
                mtime = float(summary_path.stat().st_mtime)
                if key not in latest_by_key or mtime >= latest_by_key[key][0]:
                    latest_by_key[key] = (mtime, row)

    rows = [item[1] for item in latest_by_key.values()]
    rows.sort(
        key=lambda row: (
            str(row["dataset"]),
            str(row["attack"]),
            float(row["attack_ratio"] or 0.0),
        )
    )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "dataset",
        "attack",
        "attack_ratio",
        "samples",
        "wm_payload_match_rate",
        "wm_end_to_end_success_rate",
        "wm_payload_bit_accuracy",
        "TPR",
        "TNR",
        "FPR",
        "FNR",
        "max_samples",
        "max_new_tokens",
        "net_secret_bit_length",
        "run_dir",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    output = args.output or args.root / "robustness_summary.csv"
    rows = collect_rows(args.root)
    write_csv(output, rows)
    print(f"Wrote robustness summary: {output} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
