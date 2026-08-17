"""Create paper-ready robustness tables from reuse-run summaries."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


MAIN_METHODS = [
    "MPAC",
    "SegmentWM",
    "BalanceMark",
    "WaterMod",
    "BucketAC_n8_R2",
    "BucketAC_n12_R2",
    "BucketAC_n8_R4",
    "BucketAC_n12_R4",
]
WRONG_METHODS = ["MPAC", "SegmentWM", "BalanceMark", "WaterMod", "BucketAC_n8_R2"]
DATASETS = ["c4", "cnn_dailymail"]
ATTACKS = ["word_delete_pure", "word_add_pure", "synonym_replace_pure", "copy_paste_pure"]
RATES = [0.05, 0.10, 0.15]


def _read_one(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.DictReader(handle))


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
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


def _summary_path(root: Path, algorithm: str, dataset: str, attack: str, rate: float) -> Path:
    label = "no_attack" if attack == "none" else attack
    return (
        root
        / algorithm
        / dataset
        / label
        / f"rate_{rate:.2f}".replace(".", "p")
        / "summary_metrics.csv"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--wrong-rates",
        nargs="*",
        type=float,
        default=[0.10],
        help=(
            "Attack ratios (e.g., 0.10 0.15) at which to emit the "
            "accepted-wrong paper tables."
        ),
    )
    parser.add_argument(
        "--wrong-only",
        action="store_true",
        help=(
            "Skip the all-rates main tables; emit only the accepted-wrong "
            "tables (for partial run roots that contain a single rate)."
        ),
    )
    args = parser.parse_args()
    summary_dir = args.run_root / "paper_tables"

    if not args.wrong_only:
        all_rows: list[dict[str, Any]] = []
        for algorithm in MAIN_METHODS:
            for dataset in DATASETS:
                jobs = [(attack, rate) for attack in ATTACKS for rate in RATES]
                for attack, rate in jobs:
                    path = _summary_path(args.run_root, algorithm, dataset, attack, rate)
                    if not path.exists():
                        raise FileNotFoundError(f"Missing completed result: {path}")
                    all_rows.append(_read_one(path))
        _write(summary_dir / "all_metrics_long.csv", all_rows)

        main_rows: list[dict[str, Any]] = []
        for dataset in DATASETS:
            for attack, rate in [(a, r) for a in ATTACKS for r in RATES]:
                row: dict[str, Any] = {
                    "dataset": dataset,
                    "attack": attack,
                    "rate": rate,
                }
                for algorithm in MAIN_METHODS:
                    summary = _read_one(_summary_path(args.run_root, algorithm, dataset, attack, rate))
                    row[algorithm] = summary["verification_exact_recovery"]
                main_rows.append(row)
        _write(summary_dir / "paper_main_exact_recovery.csv", main_rows)

    for rate in args.wrong_rates:
        wrong_long: list[dict[str, Any]] = []
        wrong_wide: list[dict[str, Any]] = []
        for dataset in DATASETS:
            for algorithm in WRONG_METHODS:
                wide: dict[str, Any] = {"dataset": dataset, "algorithm": algorithm}
                correct_values: list[float] = []
                wrong_values: list[float] = []
                for attack in ATTACKS:
                    summary = _read_one(
                        _summary_path(args.run_root, algorithm, dataset, attack, rate)
                    )
                    correct = float(summary["blind_exact_recovery"])
                    conditional = float(summary["blind_accepted_wrong_given_failure"])
                    unconditional = float(summary["blind_accepted_wrong_rate"])
                    label = attack.removesuffix("_pure")
                    wide[f"{label}_correct"] = correct
                    wide[f"{label}_p_aw_given_fail"] = conditional
                    wide[f"{label}_accepted_wrong"] = unconditional
                    correct_values.append(correct)
                    wrong_values.append(unconditional)
                    wrong_long.append(
                        {
                            "dataset": dataset,
                            "algorithm": algorithm,
                            "attack": attack,
                            "rate": rate,
                            "blind_exact_recovery": correct,
                            "p_aw_given_failure": conditional,
                            "accepted_wrong_unconditional": unconditional,
                        }
                    )
                wide["average_correct"] = sum(correct_values) / len(correct_values)
                wide["average_accepted_wrong"] = sum(wrong_values) / len(wrong_values)
                wrong_wide.append(wide)
        suffix = f"{int(round(rate * 100))}pct"
        _write(summary_dir / f"paper_accepted_wrong_{suffix}_long.csv", wrong_long)
        _write(summary_dir / f"paper_accepted_wrong_{suffix}.csv", wrong_wide)
    print(f"[Paper tables] {summary_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
