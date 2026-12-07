"""Measure the finite-precision coding statistics in the C4 appendix table."""

from __future__ import annotations

import argparse
import csv
from itertools import groupby
import os
from pathlib import Path
from statistics import fmean
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from evaluation.launcher import BITS, evaluator, generation_args, positive, run, source_records
from evaluation.tracer.long_payload import read_records


PRECISIONS = (26, 15, 10, 8, 6)


def per_sample_stats(steps, bits):
    position = 0
    consumed = []
    for index, row in enumerate(steps):
        next_position = int(row["bitpos_after"])
        if int(row["step"]) != index or int(row["bitpos_before"]) != position or next_position < position:
            raise ValueError("Precision traces must contain one continuous coding pass per sample")
        consumed.append(next_position - position)
        position = next_position
    if position < bits:
        raise ValueError(f"Incomplete precision trace ({position}/{bits} bits)")
    zero_runs = (sum(1 for _ in group) for is_zero, group in groupby(consumed, lambda n: n == 0) if is_zero)
    return dict(
        coding_steps=len(consumed),
        zero_rate=consumed.count(0) / len(consumed),
        max_zero_run=max(zero_runs, default=0),
        max_burst=max(consumed),
    )


def summarize_run(path):
    records, cfg = source_records(path)
    effective = cfg["algorithm_effective_config"]
    if (
        cfg["algorithm"] != "tracer"
        or cfg["dataset"] != "c4"
        or effective["ac_variant"] != "raw_bits"
    ):
        raise ValueError(f"Expected a TRACER raw-bits C4 run: {path}")
    bits = int(cfg["net_secret_bit_length"])
    ids = []
    for row in read_records(records):
        if row.get("error"):
            raise ValueError(f"Failed generation in {records}, sample {row['sample_id']}")
        ids.append(int(row["sample_id"]))
    traces = {}
    for trace_path in sorted((records.parent / "ac_diagnostics").glob("ac_diagnostics_*.jsonl")):
        rows = list(read_records(trace_path))
        if not rows:
            raise ValueError(f"Empty trace: {trace_path}")
        sample_id = int(rows[0]["sample_id"])
        if sample_id in traces or any(
            int(row["sample_id"]) != sample_id or int(row["payload_len"]) != bits for row in rows
        ):
            raise ValueError(f"Unexpected coding trace: {trace_path}")
        traces[sample_id] = per_sample_stats(rows, bits)
    if not ids or len(ids) != cfg["max_samples"] or len(traces) != len(ids) or set(traces) != set(ids):
        raise ValueError(f"Missing or duplicate sample traces in {records.parent}")
    first = next(iter(traces.values()))
    return dict(bits=bits, precision=int(effective["precision_B"]), samples=len(ids),
                **{name: fmean(row[name] for row in traces.values()) for name in first})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=BITS, nargs="+", default=BITS)
    parser.add_argument("--precisions", type=int, choices=PRECISIONS, nargs="+", default=PRECISIONS)
    parser.add_argument("--samples", type=positive, default=100)
    parser.add_argument("--budget", type=positive, default=300)
    parser.add_argument("--model")
    parser.add_argument("--data")
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--output-root", type=Path, default=Path("evaluation/results/tracer/precision"))
    parser.add_argument("--summarize-runs", type=Path, nargs="+", help="Aggregate saved generation directories")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.summarize_runs:
        rows = [summarize_run(path) for path in args.summarize_runs]
    else:
        rows = []
        for bits in args.bits:
            for precision in args.precisions:
                root = args.output_root / f"{bits}bit_p{precision}"
                command = evaluator("assess_detectability") + generation_args(args, "c4", bits, args.budget, root)
                command.extend([
                    "--ac_variant", "raw_bits", "--ac_profile", "raw_bits",
                    "--ac_precision_B", str(precision), "--ac_diagnostics_enable", "true",
                    "--ac_print_step_stats", "false",
                ])
                records = run(command, dry_run=args.dry_run, gpus=args.gpus, record_root=root)
                if not args.dry_run:
                    rows.append(summarize_run(records))
    if args.dry_run:
        for row in rows:
            print(row)
        return

    output = args.output_root / "precision_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
