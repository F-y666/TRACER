from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


COMBO_RE = re.compile(r"^n(?P<n>\d+)_R(?P<r>\d+)$")
WINDOW_RE = re.compile(r"^sr(?P<search>\d+)_fb(?P<fallback>\d+)$")


def _float_value(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value == "":
        return 0.0
    return float(value)


def _int_value(row: dict[str, str], key: str) -> int:
    value = row.get(key, "")
    if value == "":
        return 0
    return int(float(value))


def _combo_from_summary_path(path: Path, root: Path) -> dict[str, int] | None:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return None
    parts = relative.parts
    if len(parts) < 5:
        return None
    combo_match = COMBO_RE.match(parts[0])
    window_match = WINDOW_RE.match(parts[1])
    if combo_match is None or window_match is None:
        return None
    return {
        "n": int(combo_match.group("n")),
        "R": int(combo_match.group("r")),
        "search_radius": int(window_match.group("search")),
        "fallback_radius": int(window_match.group("fallback")),
    }


def collect_detail_rows(root: Path) -> list[dict[str, Any]]:
    latest_by_key: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
    for summary_path in root.glob("n*_R*/sr*_fb*/robustness/*/summary_metrics.csv"):
        combo = _combo_from_summary_path(summary_path, root)
        if combo is None:
            continue
        with summary_path.open(newline="") as f:
            reader = csv.DictReader(f)
            for metric_row in reader:
                detail = {
                    **combo,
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
                    "run_dir": str(summary_path.parent),
                }
                key = (
                    detail["n"],
                    detail["R"],
                    detail["search_radius"],
                    detail["fallback_radius"],
                    detail["dataset"],
                    detail["attack"],
                    detail["attack_ratio"],
                )
                mtime = float(summary_path.stat().st_mtime)
                if key not in latest_by_key or mtime >= latest_by_key[key][0]:
                    latest_by_key[key] = (mtime, detail)

    rows = [item[1] for item in latest_by_key.values()]
    rows.sort(
        key=lambda row: (
            int(row["n"]),
            int(row["R"]),
            int(row["search_radius"]),
            int(row["fallback_radius"]),
            str(row["dataset"]),
            str(row["attack"]),
            float(row["attack_ratio"] or 0.0),
        )
    )
    return rows


def collect_aggregate_rows(detail_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in detail_rows:
        key = (
            row["n"],
            row["R"],
            row["search_radius"],
            row["fallback_radius"],
            row["attack"],
            row["attack_ratio"],
        )
        grouped[key].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        total_samples = sum(int(row["samples"]) for row in rows)

        def weighted(metric: str) -> float:
            if total_samples <= 0:
                return 0.0
            return sum(float(row[metric]) * int(row["samples"]) for row in rows) / float(total_samples)

        n, r, search_radius, fallback_radius, attack, attack_ratio = key
        aggregate_rows.append(
            {
                "n": n,
                "R": r,
                "search_radius": search_radius,
                "fallback_radius": fallback_radius,
                "attack": attack,
                "attack_ratio": attack_ratio,
                "dataset_count": len({str(row["dataset"]) for row in rows}),
                "datasets": " ".join(sorted({str(row["dataset"]) for row in rows})),
                "samples": total_samples,
                "wm_payload_match_rate": weighted("wm_payload_match_rate"),
                "wm_end_to_end_success_rate": weighted("wm_end_to_end_success_rate"),
                "wm_payload_bit_accuracy": weighted("wm_payload_bit_accuracy"),
                "TPR": weighted("TPR"),
                "TNR": weighted("TNR"),
                "FPR": weighted("FPR"),
                "FNR": weighted("FNR"),
            }
        )

    aggregate_rows.sort(
        key=lambda row: (
            int(row["n"]),
            int(row["R"]),
            -float(row["wm_payload_match_rate"]),
            int(row["search_radius"]),
            int(row["fallback_radius"]),
        )
    )
    return aggregate_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--detail-output", type=Path, default=None)
    parser.add_argument("--aggregate-output", type=Path, default=None)
    args = parser.parse_args()

    root = args.root
    detail_output = args.detail_output or root / "window_grid_summary_by_dataset.csv"
    aggregate_output = args.aggregate_output or root / "window_grid_summary.csv"

    detail_rows = collect_detail_rows(root)
    aggregate_rows = collect_aggregate_rows(detail_rows)

    detail_fields = [
        "n",
        "R",
        "search_radius",
        "fallback_radius",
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
        "run_dir",
    ]
    aggregate_fields = [
        "n",
        "R",
        "search_radius",
        "fallback_radius",
        "attack",
        "attack_ratio",
        "dataset_count",
        "datasets",
        "samples",
        "wm_payload_match_rate",
        "wm_end_to_end_success_rate",
        "wm_payload_bit_accuracy",
        "TPR",
        "TNR",
        "FPR",
        "FNR",
    ]
    write_csv(detail_output, detail_rows, detail_fields)
    write_csv(aggregate_output, aggregate_rows, aggregate_fields)
    print(f"Wrote detail summary: {detail_output} ({len(detail_rows)} rows)")
    print(f"Wrote aggregate summary: {aggregate_output} ({len(aggregate_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
