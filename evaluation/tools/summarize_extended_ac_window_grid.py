"""Aggregate extended-(n,R) AC window grids across datasets and attacks."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected-setting-count", type=int, default=4)
    parser.add_argument("--plateau-tolerance", type=float, default=0.005)
    parser.add_argument("--prefer-smallest-radius", action="store_true")
    args = parser.parse_args()
    if args.expected_setting_count <= 0:
        raise ValueError("--expected-setting-count must be positive.")
    if args.plateau_tolerance < 0.0:
        raise ValueError("--plateau-tolerance must be nonnegative.")

    detail: list[dict[str, Any]] = []
    for path in args.root.glob("workers/*/*/*/summary.csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            detail.extend(csv.DictReader(handle))
    detail.sort(
        key=lambda row: (
            row["result_label"],
            int(row["search_radius"]),
            row["dataset"],
            row["attack"],
        )
    )
    _write(args.root / "window_grid_detail.csv", detail)

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in detail:
        grouped[(row["result_label"], int(row["search_radius"]))].append(row)

    aggregate: list[dict[str, Any]] = []
    for (label, radius), rows in grouped.items():
        rates = [float(row["wm_payload_match_rate"]) for row in rows]
        macro = sum(rates) / len(rates)
        macro_se = math.sqrt(
            sum(
                rate * (1.0 - rate) / int(row["samples"])
                for rate, row in zip(rates, rows)
            )
        ) / len(rows)
        aggregate.append(
            {
                "result_label": label,
                "ac_n": rows[0]["ac_n"],
                "ac_r": rows[0]["ac_r"],
                "search_radius": radius,
                "fallback_radius": rows[0]["fallback_radius"],
                "setting_count": len(rows),
                "complete": len(rows) == args.expected_setting_count,
                "samples_total": sum(int(row["samples"]) for row in rows),
                "macro_match_rate": macro,
                "worst_setting_match_rate": min(rates),
                "macro_match_se": macro_se,
                "macro_ci95_low": max(0.0, macro - 1.96 * macro_se),
                "macro_ci95_high": min(1.0, macro + 1.96 * macro_se),
                "decode_time_sec_avg": sum(
                    float(row["decode_time_sec_avg"]) for row in rows
                )
                / len(rows),
                "error_count": sum(int(row["error_count"]) for row in rows),
            }
        )
    aggregate.sort(
        key=lambda row: (
            row["result_label"],
            -float(row["macro_match_rate"]),
            -float(row["worst_setting_match_rate"]),
            float(row["decode_time_sec_avg"]),
            int(row["search_radius"]),
        )
    )

    selections: list[dict[str, Any]] = []
    for label in sorted({row["result_label"] for row in aggregate}):
        rows = [
            row
            for row in aggregate
            if row["result_label"] == label and bool(row["complete"])
        ]
        if not rows:
            continue
        best_macro = max(float(row["macro_match_rate"]) for row in rows)
        plateau = [
            row
            for row in rows
            if float(row["macro_match_rate"])
            >= best_macro - args.plateau_tolerance
        ]
        if args.prefer_smallest_radius:
            selection_key = lambda row: (
                -float(row["worst_setting_match_rate"]),
                int(row["search_radius"]),
                float(row["decode_time_sec_avg"]),
            )
        else:
            selection_key = lambda row: (
                -float(row["worst_setting_match_rate"]),
                float(row["decode_time_sec_avg"]),
                int(row["search_radius"]),
            )
        recommended = sorted(
            plateau,
            key=selection_key,
        )[0]
        selections.append(
            {
                "result_label": label,
                "ac_n": recommended["ac_n"],
                "ac_r": recommended["ac_r"],
                "recommended_radius": recommended["search_radius"],
                "macro_match_rate": recommended["macro_match_rate"],
                "worst_setting_match_rate": recommended[
                    "worst_setting_match_rate"
                ],
                "best_observed_macro": best_macro,
                "plateau_tolerance": args.plateau_tolerance,
                "plateau_candidate_count": len(plateau),
                "decode_time_sec_avg": recommended["decode_time_sec_avg"],
            }
        )
    _write(args.root / "window_grid_aggregate.csv", aggregate)
    _write(args.root / "window_grid_selection.csv", selections)
    if len(selections) == 1:
        (args.root / "selected_radius.txt").write_text(
            str(selections[0]["recommended_radius"]) + "\n",
            encoding="utf-8",
        )
    for row in selections:
        print(
            f"[Select] {row['result_label']} "
            f"radius={row['recommended_radius']} "
            f"macro={float(row['macro_match_rate']):.4f} "
            f"worst={float(row['worst_setting_match_rate']):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
