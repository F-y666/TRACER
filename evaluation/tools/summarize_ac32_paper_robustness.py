"""Build Fig. 4, Table 6, and Table 7 robustness CSVs from pure attacks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


DATASETS = ("c4", "cnn_dailymail")
ATTACKS = (
    "word_delete_pure",
    "word_add_pure",
    "synonym_replace_pure",
    "copy_paste_pure",
)
ATTACK_SHORT = {
    "word_delete_pure": "Delete",
    "word_add_pure": "Add",
    "synonym_replace_pure": "Syn",
    "copy_paste_pure": "Copy",
}
RATES = (0.05, 0.10, 0.15)
TABLE6_VARIANTS = (
    ("Table6_GlobalAC", "G-AC"),
    ("Table6_NoSearch", "N-Srch"),
    ("Table6_NoCheck", "N-Chk"),
    ("Table6_NoReplica", "N-Rep"),
    ("Table6_NoOuter", "N-Out"),
    ("Full32", "Full"),
)
TABLE7_SETTINGS = (
    ("M", 2, "Table7_M2"),
    ("M", 4, "Full32"),
    ("M", 8, "Table7_M8"),
    ("M", 16, "Table7_M16"),
    ("anchor", 4, "Table7_Anchor4"),
    ("anchor", 6, "Full32"),
    ("anchor", 8, "Table7_Anchor8"),
)


def _rate_label(rate: float) -> str:
    return f"{rate:.2f}".replace(".", "p")


def _summary_path(
    root: Path, label: str, dataset: str, attack: str, rate: float
) -> Path:
    return root / label / dataset / attack / f"rate_{_rate_label(rate)}" / "summary_metrics.csv"


def _read(path: Path) -> dict[str, str]:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing completed result: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.DictReader(handle))


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--bit16-root", type=Path, default=None)
    args = parser.parse_args()
    output = args.run_root / "paper_tables"

    fig4: list[dict[str, Any]] = []
    if args.bit16_root is not None:
        for dataset in DATASETS:
            for attack in ATTACKS:
                for rate in RATES:
                    row = _read(
                        _summary_path(
                            args.bit16_root,
                            "BucketAC_n8_R2",
                            dataset,
                            attack,
                            rate,
                        )
                    )
                    fig4.append(
                        {
                            "dataset": dataset,
                            "payload_bits": 16,
                            "attack": ATTACK_SHORT[attack],
                            "rate": rate,
                            "exact_recovery": float(
                                row["verification_exact_recovery"]
                            ),
                            "bit_accuracy": float(
                                row["verification_bit_accuracy"]
                            ),
                            "num_samples": int(row["num_samples"]),
                        }
                    )
    for dataset in DATASETS:
        for attack in ATTACKS:
            for rate in RATES:
                row = _read(_summary_path(args.run_root, "Full32", dataset, attack, rate))
                fig4.append(
                    {
                        "dataset": dataset,
                        "payload_bits": 32,
                        "attack": ATTACK_SHORT[attack],
                        "rate": rate,
                        "exact_recovery": float(row["verification_exact_recovery"]),
                        "bit_accuracy": float(row["verification_bit_accuracy"]),
                        "num_samples": int(row["num_samples"]),
                    }
                )
    fig4_name = (
        "fig4_16_32_attack_curves.csv"
        if args.bit16_root is not None
        else "fig4_32bit_attack_curves.csv"
    )
    _write(output / fig4_name, fig4)

    table6: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for label, variant in TABLE6_VARIANTS:
            output_row: dict[str, Any] = {"dataset": dataset, "variant": variant}
            for attack in ATTACKS:
                row = _read(_summary_path(args.run_root, label, dataset, attack, 0.10))
                short = ATTACK_SHORT[attack].lower()
                exact = float(row["verification_exact_recovery"])
                bit_accuracy = float(row["verification_bit_accuracy"])
                output_row[f"{short}_exact"] = exact
                output_row[f"{short}_bit_accuracy"] = bit_accuracy
                output_row[f"{short}_paper_cell"] = f"{exact:.2f}/{bit_accuracy:.2f}"
            table6.append(output_row)
    _write(output / "table6_robust_ablation.csv", table6)

    table7: list[dict[str, Any]] = []
    for parameter, value, label in TABLE7_SETTINGS:
        output_row = {"parameter": parameter, "value": value}
        for dataset in DATASETS:
            values = []
            for attack in ATTACKS:
                row = _read(_summary_path(args.run_root, label, dataset, attack, 0.10))
                exact = float(row["verification_exact_recovery"])
                values.append(exact)
                output_row[
                    f"{dataset}_{ATTACK_SHORT[attack].lower()}_exact"
                ] = exact
            output_row[f"{dataset}_mean_exact"] = sum(values) / len(values)
        table7.append(output_row)
    _write(output / "table7_sensitivity_robustness.csv", table7)

    print(f"[Fig. 4] {output / fig4_name}")
    print(f"[Table 6] {output / 'table6_robust_ablation.csv'}")
    print(f"[Table 7] {output / 'table7_sensitivity_robustness.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
