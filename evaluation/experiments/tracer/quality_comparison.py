"""Score matched TRACER and SegmentWM C4 records for the quality/recovery comparison."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from evaluation.tracer.long_payload import ATTACKS, RATES, atomic_json, read_records, record_path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_source(records, edits, method, budget, rates):
    records = record_path(Path(records)).resolve()
    edits = Path(edits).resolve()
    config_path = records.with_name("config.json")
    cfg = read_json(config_path)
    effective = cfg["algorithm_effective_config"]
    if cfg["dataset"] != "c4" or cfg["net_secret_bit_length"] != 128 or cfg["max_new_tokens"] != budget:
        raise ValueError(f"Expected C4, 128 bits and {budget} tokens: {records}")
    if cfg["algorithm"] != method:
        raise ValueError(f"Expected {method} records: {records}")
    if method == "tracer":
        n = 18 if budget == 300 else 52
        expected = dict(ecc_codeword_symbols=n, block_replicas=1, block_symbol_bits=8)
    else:
        expected = dict(delta=10, rs_parameter_policy="paper", segments_num=16, gf_segments_num=24, segment_bit=8)
    if any(effective.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected {method} settings: {records}")

    rows = list(read_records(records))
    start = cfg.get("sample_start", 0)
    if not rows or {int(row["sample_id"]) for row in rows} != set(range(start, start + len(rows))):
        raise ValueError(f"Missing or duplicated sample IDs: {records}")
    for row in rows:
        prompt = row["prompt"]
        text = row["watermarked_text"]
        if row.get("error") or not text.startswith(prompt) or not text[len(prompt):].strip():
            raise ValueError(f"Invalid continuation for sample {row['sample_id']}: {records}")
        if len(row["embedded_bits"]) != 128:
            raise ValueError(f"Invalid payload for sample {row['sample_id']}: {records}")

    cells = {}
    fingerprint = {str(records): digest(records), str(config_path): digest(config_path)}
    for attack, rate in [("none", 0.0)] + [(a, rate) for a in ATTACKS for rate in rates]:
        name = "no_attack" if attack == "none" else attack
        if method == "SegmentWM":
            name = name.removesuffix("_pure")
        folder = edits / name / ("rate_" + f"{rate:.2f}".replace(".", "p"))
        summary = folder / "summary_metrics.csv"
        if not (folder / ".done").is_file():
            raise ValueError(f"Incomplete comparison cell: {folder}")
        with summary.open(newline="", encoding="utf-8-sig") as handle:
            metrics = next(csv.DictReader(handle))
        if int(metrics["num_samples"]) != len(rows) or int(metrics["error_count"]):
            raise ValueError(f"Comparison cell has failed or missing rows: {folder}")
        if metrics["attack_scope"] != "completion" or metrics["detection_context"] != "strip_prompt":
            raise ValueError(f"Unexpected editing or detection context: {folder}")
        cells[attack, rate] = float(metrics["verification_exact_recovery"])
        fingerprint[str(summary)] = digest(summary)
    return rows, cells, fingerprint


def load_pairs(args):
    samples = {}
    recovery = {}
    fingerprints = {}
    expected_ids = set(range(args.sample_start, args.sample_start + args.samples))
    for method, sources in (("tracer", args.tracer_source), ("SegmentWM", args.segmentwm_source)):
        sample_rows, counts = {}, {}
        for records, edits in sources:
            rows, cells, fingerprint = load_source(records, edits, method, args.budget, args.rates)
            for row in rows:
                sample_id = int(row["sample_id"])
                if sample_id in sample_rows:
                    raise ValueError(f"Overlapping shards for {method}, sample {sample_id}")
                sample_rows[sample_id] = row
            for cell, score in cells.items():
                counts[cell] = counts.get(cell, 0.0) + score * len(rows)
            fingerprints.update(fingerprint)

        if set(sample_rows) != expected_ids:
            raise ValueError(f"{method} must have {args.samples} samples starting at ID {args.sample_start}")
        samples[method] = sample_rows
        rows = sample_rows.values()
        metrics = dict(clean_continuation_recovery=counts["none", 0.0] / args.samples)
        if all(row.get("wm_payload_match") not in (None, "") for row in rows):
            metrics["clean_generation_recovery"] = mean(int(row["wm_payload_match"]) for row in rows)
        else:
            metrics["clean_generation_recovery"] = None
        metrics.update({
            f"recovery_{int(rate * 100)}pct": mean(counts[attack, rate] for attack in ATTACKS) / args.samples
            for rate in args.rates
        })
        metrics["recovery_all_edits"] = mean(
            counts[attack, rate] for attack in ATTACKS for rate in args.rates
        ) / args.samples
        recovery[method] = metrics
    for sample_id, row in samples["tracer"].items():
        other = samples["SegmentWM"][sample_id]
        if (row["prompt"], row["embedded_bits"]) != (other["prompt"], other["embedded_bits"]):
            raise ValueError(f"Methods used different prompts or assigned payloads for sample {sample_id}")
    return samples, recovery, fingerprints


def quality(args, samples, recovery, plan):
    from evaluation.tools.standalone_ppl import StandalonePPL, shared

    diversity = shared._build_analyzers(
        metrics=["log_diversity"], ppl_model_path=None, bertscore_model_path=None, device="cuda"
    )["log_diversity"]
    scorer = None
    summaries = []
    for method, rows in samples.items():
        dest = args.root / method
        dest.mkdir(exist_ok=True)
        checkpoint = dest / "checkpoint.json"
        scores = read_json(checkpoint) if checkpoint.exists() else {}
        if not set(scores) <= {str(sample_id) for sample_id in rows}:
            raise ValueError(f"Unknown sample in {checkpoint}")
        for sample_id, row in sorted(rows.items()):
            key = str(sample_id)
            values = scores.get(key)
            if values is None:
                if scorer is None:
                    scorer = StandalonePPL(str(args.ppl_model), "cuda")
                    print(f"[PPL model map] {scorer.model.hf_device_map}", flush=True)
                text = row["watermarked_text"][len(row["prompt"]):]
                values = dict(watermarked_ppl=float(scorer.analyze(text)),
                              watermarked_log_diversity=float(diversity.analyze(text)))
            if (not all(math.isfinite(values[metric]) for metric in plan["metrics"])
                    or values["watermarked_ppl"] <= 0):
                raise ValueError(f"Invalid quality score for {method}, sample {sample_id}")
            if scores.get(key) is None:
                scores[key] = values
                atomic_json(checkpoint, scores)
                if len(scores) % 10 == 0:
                    print(f"[{method}] {len(scores)}/{args.samples}", flush=True)
        per_sample = [dict(sample_id=sample_id, **scores[str(sample_id)]) for sample_id in sorted(rows)]
        write_csv(dest / "sample_quality_scores.csv", per_sample)
        summary = dict(
            method=method, bits=128, token_budget=args.budget, samples=len(rows), sample_start=args.sample_start,
            **recovery[method],
            ppl_mean=mean(row["watermarked_ppl"] for row in per_sample),
            ppl_median=median(row["watermarked_ppl"] for row in per_sample),
            log_diversity_mean=mean(row["watermarked_log_diversity"] for row in per_sample),
        )
        for key in ("wm_generation_time_sec", "wm_generated_tokens", "wm_completed_blocks"):
            values = [float(row[key]) for row in rows.values() if row.get(key) not in (None, "")]
            summary[key + "_mean"] = mean(values) if values else None
        summaries.append(summary)
    write_csv(args.root / "comparison_summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=[300, 1024], required=True)
    for option in ("--tracer-source", "--segmentwm-source"):
        parser.add_argument(option, nargs=2, action="append", required=True, metavar=("RECORDS", "EDITS"),
                            help="Saved records and their replay directory. Repeat for additional shards.")
    parser.add_argument("--rates", type=float, nargs="+", choices=RATES,
                        help="Default: 10%% at 300 tokens, 5/10/15%% at 1024 tokens")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    parser.add_argument("--ppl-model", type=Path, default=Path("models/Qwen2.5-14B"))
    parser.add_argument("--dry-run", action="store_true", help="Validate records and summarize recovery without scoring")
    args = parser.parse_args()
    if args.sample_start < 0 or args.samples < 1:
        parser.error("Require --sample-start >= 0 and --samples > 0")
    args.rates = sorted(set(args.rates or ([.10] if args.budget == 300 else RATES)))
    args.root = args.root or Path(f"evaluation/results/tracer/quality-comparison/t{args.budget}")
    samples, recovery, inputs = load_pairs(args)
    if args.dry_run:
        print(json.dumps(recovery, indent=2))
        count = (1 + len(ATTACKS) * len(args.rates)) * (len(args.tracer_source) + len(args.segmentwm_source))
        print(f"Validated {args.samples} matched C4 prompts and {count} replay cells")
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tracked = [
            Path(__file__), REPO / "evaluation/experiments/tools/standalone_ppl.py",
            REPO / "evaluation/experiments/tools/text_quality_analyzer.py",
        ]
        plan = dict(budget=args.budget, samples=args.samples, sample_start=args.sample_start, rates=args.rates,
                    ppl_model=str(args.ppl_model.resolve()), model_config_sha256=digest(args.ppl_model / "config.json"),
                    metrics=["watermarked_ppl", "watermarked_log_diversity"], inputs=inputs,
                    code_sha256={str(path.relative_to(REPO)): digest(path) for path in tracked})
        manifest = args.root / "plan.json"
        if manifest.exists() and read_json(manifest) != plan:
            raise ValueError("The comparison inputs changed. Use a new --root.")
        atomic_json(manifest, plan)
        quality(args, samples, recovery, plan)


if __name__ == "__main__":
    main()
