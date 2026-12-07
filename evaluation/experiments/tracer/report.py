"""Rebuild the reported statistics from saved TRACER rebuttal inputs."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
from statistics import mean

DATASETS = ("c4", "cnn_dailymail")
ATTACKS = ("word_delete_pure", "word_add_pure", "synonym_replace_pure", "copy_paste_pure")
RATES = ("0p05", "0p10", "0p15")
FIGURE_DATA = Path(__file__).with_name("data") / "figure3_recalibrated_plot_data.csv"


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _block_correlations(rows):
    flags = [row["block_failure_flags"] for row in rows]
    count = len(flags)
    if any(len(row) != len(flags[0]) for row in flags):
        raise ValueError("Mismatched block counts within a structured-attack group")
    correlations = []
    for left, right in combinations(zip(*flags), 2):
        a, b = sum(left), sum(right)
        denom = sqrt(a * (count - a) * b * (count - b))
        if denom:
            both = sum(x and y for x, y in zip(left, right))
            correlations.append((count * both - a * b) / denom)
    return correlations


def summarize_security(audit_root):
    paths = sorted((audit_root / "checkpoints").glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No checkpoint rows under {audit_root / 'checkpoints'}")

    negatives = defaultdict(list)
    structured = defaultdict(list)
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["error"]:
                    raise ValueError(f"Failed sample {row['id']} in {path}: {row['error']}")
                group = (row["dataset"], row.get("attack"), row.get("rate"))
                key = (row["kind"], group, row["id"])
                if key in seen:
                    raise ValueError(f"Duplicate sample {key!r} in {path}")
                seen.add(key)
                if row["kind"] == "negative":
                    negatives[row["dataset"]].append(row)
                else:
                    structured[group].append(row)

    result = {}
    for dataset in DATASETS:
        rows = negatives[dataset]
        accepted = sum(row["accepted"] for row in rows)
        count = len(rows)
        result[dataset] = {
            "negative_n": count,
            "false_acceptances": accepted,
            "fpr": _ratio(accepted, count),
            "local_check_attempts": sum(row["check_attempts"] for row in rows),
            "local_check_passes": sum(row["check_passes"] for row in rows),
        }
        if rows:
            result[dataset]["mean_tokens"] = mean(row["tokens"] for row in rows)

    diagnostics = []
    for (dataset, attack, rate), rows in sorted(structured.items()):
        correlations = _block_correlations(rows)
        absolute = [abs(value) for value in correlations]
        attempts = sum(row["erroneous_check_attempts"] for row in rows)
        passes = sum(row["erroneous_check_passes"] for row in rows)
        diagnostics.append({
            "dataset": dataset,
            "attack": attack,
            "rate": rate,
            "n": len(rows),
            "wrong": sum(row["wrong"] for row in rows),
            "erroneous_local_check_attempts": attempts,
            "erroneous_local_check_passes": passes,
            "erroneous_local_check_pass_rate": _ratio(passes, attempts),
            "nonconstant_block_pairs": len(correlations),
            "mean_phi": mean(correlations) if correlations else None,
            "mean_absolute_phi": mean(absolute) if absolute else None,
            "max_absolute_phi": max(absolute, default=None),
        })
    result["structured"] = diagnostics
    return result


def summarize_tuning_split(records_root, exclude_first):
    results = []
    for dataset in DATASETS:
        for attack in ATTACKS:
            for rate in RATES:
                path = records_root / dataset / attack / f"rate_{rate}" / "sample_records.csv"
                successes = {}
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        sample_id = int(row["sample_id"])
                        if sample_id >= exclude_first:
                            if sample_id in successes:
                                raise ValueError(f"Duplicate held-out sample {sample_id} in {path}")
                            successes[sample_id] = int(row["verification_payload_match"])
                if not successes:
                    raise ValueError(f"No held-out samples in {path}")
                results.append({
                    "dataset": dataset,
                    "attack": attack,
                    "rate": float(rate.replace("p", ".")),
                    "n": len(successes),
                    "correct": sum(successes.values()),
                    "exact": mean(successes.values()),
                })
    return {
        "excluded_first": exclude_first,
        "mean_exact_at_10_percent": {
            dataset: mean(row["exact"] for row in results if row["dataset"] == dataset and row["rate"] == 0.10)
            for dataset in DATASETS
        },
        "conditions": results,
    }


def summarize_redundancy(plot_data):
    predicted = {}
    observed = defaultdict(list)
    with plot_data.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["attack"], int(row["n"]), int(row["R"]))
            probability = float(row["exact_recovery"])
            if row["series"] == "empirical":
                observed[key].append(probability)
            elif row["series"] == "theory":
                predicted[key] = probability
    points = []
    for (attack, n, replicas), observations in sorted(observed.items()):
        if (n, replicas) == (8, 2):
            continue
        if len(observations) != 2:
            raise ValueError(f"Expected both dataset observations for {(attack, n, replicas)}")
        observed_mean = mean(observations)
        estimate = predicted[attack, n, replicas]
        points.append({
            "attack": attack,
            "n": n,
            "R": replicas,
            "predicted": estimate,
            "observed_dataset_mean": observed_mean,
            "absolute_error_pp": 100 * abs(estimate - observed_mean),
        })
    errors = [point["absolute_error_pp"] for point in points]
    return {
        "calibration": {"n": 8, "R": 2, "edit_rate": 0.15},
        "mean_absolute_error_pp": mean(errors),
        "max_absolute_error_pp": max(errors),
        "points": points,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="analysis", required=True)
    security = commands.add_parser("security")
    security.add_argument("--audit-root", required=True, type=Path)
    tuning = commands.add_parser("tuning-split")
    tuning.add_argument("--records-root", required=True, type=Path, help="Directory for the n=8, R=2 result label")
    tuning.add_argument("--exclude-first", type=int, default=100)
    redundancy = commands.add_parser("redundancy")
    redundancy.add_argument("--plot-data", type=Path, default=FIGURE_DATA)
    args = parser.parse_args()
    if args.analysis == "security":
        result = summarize_security(args.audit_root)
    elif args.analysis == "tuning-split":
        if args.exclude_first < 0:
            parser.error("--exclude-first must be nonnegative")
        result = summarize_tuning_split(args.records_root, args.exclude_first)
    else:
        result = summarize_redundancy(args.plot_data)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
