"""Run the TRACER camera-ready experiments in dependency order."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from evaluation.launcher import (
    ATTACKS, BITS, DATASETS, RATES, evaluator, generation_args, positive, quality,
    run, selected_datasets, source_records,
)


REPO = Path(__file__).resolve().parents[3]
RESULTS = Path("evaluation/results/tracer")
BASELINES = ("MPAC", "SegmentWM", "BalanceMark", "WaterMod")
LOCAL_LAYOUTS = {
    # (coded symbols, replicas, token budget): (primary radius, fallback radius)
    (8, 2, 300): (24, 96),
    (12, 2, 512): (30, 64),
    (8, 4, 600): (22, 96),
    (12, 4, 900): (30, 96),
}
CORE_MODES = ("count_only", "uniform", "fixed", "adaptive")
ROBUST_MODES = ("global_ac", "no_search", "no_check", "no_replica", "no_outer", "full")
PLAN = (
    ("clean", "Generate paired clean records and measure recovery and extraction time"),
    ("blind-detection", "Measure structural detection and run calibrated baselines"),
    ("robust-layouts", "Generate the four 16-bit layouts used by both edit protocols"),
    ("local-edits", "Replay local edits from robust-layouts, including the tuning holdout"),
    ("long-payload", "Generate and replay the five 64- and 128-bit redundancy settings"),
    ("sync-edits", "Reuse the n=8, R=2 records from robust-layouts for three structured edits"),
    ("security-audit", "Audit natural negatives and misattribution from sync-edits"),
    ("ablation", "Run the 32-bit core or robustness ablation"),
    ("sensitivity", "Sweep bucket count and anchor length at 32 bits"),
    ("precision", "Measure bit-consumption stability across AC precisions on C4"),
    ("quality", "Score paired continuations from clean, ablation or sensitivity"),
    ("quality-comparison", "Compare matched C4 continuations and edit recovery at 300 and 1024 tokens"),
    ("report", "Aggregate local-edits and security-audit, and validate the recovery model"),
    ("image-demo", "Run the appendix cross-modal demonstration"),
)
DELEGATED = {
    "long-payload": "evaluation/experiments/tracer/long_payload.py",
    "sync-edits": "evaluation/experiments/tracer/synchronization_edits.py",
    "quality-comparison": "evaluation/experiments/tracer/quality_comparison.py",
    "security-audit": "evaluation/experiments/tracer/security_audit.py",
    "report": "evaluation/experiments/tracer/report.py",
    "precision": "evaluation/experiments/tracer/precision.py",
    "segmentwm-comparison": "evaluation/experiments/baselines/segmentwm/compare_strength.py",
    "baseline-edit-detection": "evaluation/experiments/baselines/rescore_blind_robustness.py",
    "baseline-edit-summary": "evaluation/experiments/baselines/normalize_blind_rescore_results.py",
    "robustness-summary": "evaluation/experiments/examples/summarize_paper_robustness.py",
    "image-demo": "evaluation/experiments/tracer/image_demo.py",
    "image-visualization": "evaluation/experiments/tracer/image_visualization.py",
    "window-tuning": "evaluation/experiments/tracer/window_tuning.py",
    "window-report": "evaluation/experiments/tracer/window_report.py",
}


def generate_layout(args, dataset, bits, n, replicas, budget):
    k = bits // 8
    if n < k:
        raise ValueError(f"n={n} is below the {k} source symbols for {bits} bits")
    if args.top_k > args.max_top_k:
        raise ValueError("--top-k must be no larger than --max-top-k")
    layout = f"{bits}bit_n{n}_r{replicas}_t{budget}"
    command = evaluator("assess_detectability") + generation_args(
        args, dataset, bits, budget, args.output_root / layout / dataset
    ) + [
        "--ac_print_step_stats", "false",
        "--sample_start", str(args.sample_start),
        "--ac_variant", "profiled_robust", "--ac_profile", "v5_syncblock",
        "--ac_v5_auto_length_params", "false", "--ac_block_symbol_bits", "8",
        "--ac_v5_outer_code_k", str(k), "--ac_v5_outer_code_n", str(n),
        "--ac_block_replicas", str(replicas), "--ac_anchor_length", "6",
        "--ac_anchor_min_match_ratio", "0.85", "--ac_anchor_candidate_topk", "4",
        "--ac_block_local_crc_bits", "8", "--ac_block_local_check_type", "crc8",
        "--ac_bucket_sampling_strategy", "top_k", "--ac_k0", str(args.top_k),
        "--ac_kmax", str(args.max_top_k), "--detection_mode", args.mode,
    ]
    run(command, dry_run=args.dry_run, gpus=args.gpus)


def clean(args):
    for dataset in selected_datasets(args):
        for bits in args.bits:
            for method in args.methods:
                if method == "tracer":
                    generate_layout(args, dataset, bits, args.n or bits // 8 + 2, args.replicas, args.budget)
                else:
                    root = args.output_root / method / f"{bits}bit_t{args.budget}" / dataset
                    command = evaluator("assess_detectability") + generation_args(
                        args, dataset, bits, args.budget, root, algorithm=method
                    ) + ["--sample_start", str(args.sample_start), "--detection_mode", args.mode]
                    run(command, dry_run=args.dry_run, gpus=args.gpus)


def robust_layouts(args):
    for dataset in selected_datasets(args):
        for n, replicas, budget in LOCAL_LAYOUTS:
            generate_layout(args, dataset, 16, n, replicas, budget)


def blind_detection(args):
    if args.baseline_thresholds:
        if not args.dataset:
            raise ValueError("--baseline-thresholds requires an explicit --dataset")
        is_c4 = args.dataset == "c4"
        path = args.negatives_c4 if is_c4 else args.negatives_cnn
        if path is None:
            raise ValueError(f"Supply the frozen held-out negatives for {args.dataset}")
        count = str(args.samples or 10000)
        command = [sys.executable, "-u", "evaluation/experiments/baselines/calibrate_blind_thresholds.py"] + [
            "--thresholds_json", str(args.baseline_thresholds),
            "--c4_sample_count", count if is_c4 else "0",
            "--cnn_sample_count", "0" if is_c4 else count,
            "--c4_neg_path" if is_c4 else "--cnn_neg_path", str(path),
            "--device", "cuda",
            "--output_root", str(args.output_root / "baseline-held-out" / args.dataset),
        ]
        if args.model:
            command.extend(["--c4_model_path" if is_c4 else "--cnn_model_path", args.model])
        run(command, dry_run=args.dry_run, gpus=args.gpus)
        return
    if args.negative_records:
        records = [(source_records(path), path) for path in args.negative_records]
        for (_, cfg), path in records:
            effective = cfg["algorithm_effective_config"]
            bits = int(cfg["net_secret_bit_length"])
            if bits not in (16, 32) or effective["block_replicas"] != 1 or effective["ecc_codeword_symbols"] != bits // 8 + 2:
                raise ValueError(f"Expected a 16- or 32-bit clean R=1 layout: {path}")
            negative_path = args.negatives_c4 if cfg["dataset"] == "c4" else args.negatives_cnn
            if negative_path is None:
                raise ValueError(f"Supply the frozen held-out negatives for {cfg['dataset']}")
            run(
                [sys.executable, "-m", "evaluation.tracer.security_audit", "--negative-only",
                 "--source-records", str(path), "--negative-input", str(negative_path),
                 "--root", str(args.output_root / "held-out" / cfg["dataset"] / f"{bits}bit")],
                dry_run=args.dry_run,
            )
        return
    if args.calibrated_baselines:
        if os.environ.get("THRESHOLDS_JSON") and not args.dataset:
            raise ValueError("Choose the dataset that matches THRESHOLDS_JSON")
        for dataset in selected_datasets(args):
            env = {
                "PYTHON_BIN": sys.executable,
                "CALIBRATION_DATASET": dataset,
                "CALIBRATION_OUTPUT_ROOT": args.output_root / "calibration" / dataset,
                "EVAL_OUTPUT_ROOT": args.output_root / "baselines" / dataset,
                "CALIBRATED_BLIND_STATE_DIR": args.output_root / "baselines" / dataset / "_state",
                "C4_MAX_SAMPLES": args.samples or DATASETS["c4"],
                "CNN_DAILYMAIL_MAX_SAMPLES": args.samples or DATASETS["cnn_dailymail"],
            }
            if args.calibration_negatives:
                env["CALIBRATION_NEGATIVES"] = args.calibration_negatives
            if args.model:
                env["BASELINE_MODEL_PATH"] = args.model
            if args.data:
                env["BASELINE_DATA_PATH"] = args.data
            run(["env", *[f"{key}={value}" for key, value in env.items()],
                 "bash", "scripts/experiments/baselines/blind/run.sh"], dry_run=args.dry_run, gpus=args.gpus)
        return
    clean(args)


def local_edits(args):
    if any(rate <= 0 or rate >= 1 for rate in args.rates):
        raise ValueError("--rates must be between 0 and 1")
    jobs = ["none:0"] + [f"{attack}:{rate:g}" for attack in args.attacks for rate in args.rates]
    for source in args.records:
        records, config = source_records(source)
        effective = config["algorithm_effective_config"]
        method = config["algorithm"]
        if method not in ("tracer", *BASELINES):
            raise ValueError(f"Unexpected experiment algorithm {method}: {source}")
        bits = config["net_secret_bit_length"]
        if method != "tracer":
            label = args.result_label or f"{method}_{bits}bit"
            replay(args, records, config["dataset"], label, jobs, (24, 96), algorithm=method)
            continue
        n, replicas, budget = layout = (effective["ecc_codeword_symbols"], effective["block_replicas"],
                                       config["max_new_tokens"])
        search, fallback = LOCAL_LAYOUTS.get(layout, (24, 96))
        if int(bits) == 32:
            search, fallback = 26, 96
        replay(args, records, config["dataset"], args.result_label or f"tracer_{bits}bit_n{n}_r{replicas}_t{budget}",
               jobs, (search, fallback))


def replay(args, records, dataset, label, jobs, radii, *, algorithm="tracer"):
    search, fallback = radii
    command = evaluator("assess_robustness_from_clean_records") + [
        "--algorithm", algorithm, "--dataset", dataset, "--result-label", label,
        "--device", args.device, "--source-records", str(records), "--attack-seed", str(args.seed),
        "--attack-scope", "completion", "--detection-context", "strip_prompt",
        "--search-radius", str(search if args.search_radius is None else args.search_radius),
        "--fallback-radius", str(fallback if args.fallback_radius is None else args.fallback_radius),
        "--output-root", str(args.output_root), "--jobs", *jobs,
        "--blind-rates", *[str(rate) for rate in args.blind_rates],
    ]
    if args.max_samples is not None:
        command.extend(["--max-samples", str(args.max_samples)])
    if args.preedited_root is not None:
        command.extend(["--preedited-root", str(args.preedited_root)])
    run(command, dry_run=args.dry_run, gpus=args.gpus)


def ablation(args):
    modes = CORE_MODES if args.kind == "core" else ROBUST_MODES
    if args.variants and not set(args.variants) <= set(modes):
        raise ValueError(f"Valid variants for {args.kind}: {', '.join(modes)}")
    if args.kind == "robust" and args.records:
        for source in args.records:
            records, cfg = source_records(source)
            variant = cfg["algorithm_effective_config"]["ac_robust_ablation"]
            validate_variant(cfg, variant, args.variants or modes)
            replay_32(args, records, cfg["dataset"], variant, full=(variant == "full"))
        return
    if args.records:
        raise ValueError("Use quality --records to score saved core ablation generations")

    for dataset in selected_datasets(args):
        for variant in args.variants or modes:
            out = args.output_root / "generated" / args.kind / dataset / variant
            base = generation_args(args, dataset, 32, args.budget, out) + ["--ac_print_step_stats", "false"]
            if args.kind == "core":
                command = evaluator("assess_detectability") + base + [
                    "--ac_variant", "raw_bits", "--ac_prob_mode", variant,
                    "--ac_fixed_lambda", "0.5",
                ]
                run(command, dry_run=args.dry_run, gpus=args.gpus)
            else:
                variant_args = ["--ac_robust_ablation", variant]
                if variant == "global_ac":
                    variant_args.extend(["--ac_variant", "raw_bits", "--ac_profile", "raw_bits"])
                else:
                    variant_args.extend(["--ac_variant", "profiled_robust", "--ac_profile", "v5_syncblock"])
                records = run(evaluator("assess_detectability") + base + variant_args,
                              dry_run=args.dry_run, gpus=args.gpus, record_root=out)
                replay_32(args, records, dataset, variant, full=(variant == "full"))


def validate_variant(config, variant, variants):
    if (config["algorithm"] != "tracer"
            or int(config["net_secret_bit_length"]) != 32 or variant not in variants):
        raise ValueError(f"Unexpected TRACER 32-bit variant: {variant}")


def replay_32(args, records, dataset, label, *, full=False):
    rates = args.rates or (RATES if full else (.10,))
    jobs = [f"{attack}:{rate:g}" for attack in args.attacks for rate in rates]
    replay(args, records, dataset, label, jobs, (26, 96))


def sensitivity(args):
    sweeps = list(dict.fromkeys(
        [(m, 6) for m in args.buckets] + [(4, length) for length in args.anchors]
    ))
    if not sweeps:
        raise ValueError("Specify at least one bucket count or anchor length")
    if args.records:
        for source in args.records:
            records, cfg = source_records(source)
            effective = cfg["algorithm_effective_config"]
            sweep = (effective["M"], effective["block_anchor_length"])
            validate_variant(cfg, sweep, sweeps)
            if effective["ac_robust_ablation"] != "full":
                raise ValueError(f"Expected the full syncblock variant for sensitivity: {records}")
            replay_32(args, records, cfg["dataset"], f"m{sweep[0]}_anchor{sweep[1]}")
        return
    for dataset in selected_datasets(args):
        for buckets, anchor in sweeps:
            label = f"m{buckets}_anchor{anchor}"
            root = args.output_root / "generated" / dataset / label
            settings = [
                "--ac_M", str(buckets), "--ac_anchor_length", str(anchor), "--ac_robust_ablation", "full",
                "--ac_print_step_stats", "false",
            ]
            if buckets == 16:
                settings.extend(["--ac_kmax", str(args.m16_kmax)])
            command = evaluator("assess_detectability") + generation_args(args, dataset, 32, args.budget, root) + settings
            records = run(command, dry_run=args.dry_run, gpus=args.gpus, record_root=root)
            replay_32(args, records, dataset, label)


def options(parser, stage, *, gpus="0"):
    parser.add_argument("--output-root", type=Path, default=RESULTS / stage)
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", gpus),
                        help="Visible CUDA device IDs separated by commas")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without starting their workers")


def generation_options(parser, stage):
    options(parser, stage)
    parser.add_argument("--dataset", choices=DATASETS, help="Default: run both datasets")
    parser.add_argument("--samples", type=positive, help="Default: 500 C4 or 200 CNN/DailyMail")
    parser.add_argument("--model")
    parser.add_argument("--data")


def layout_options(parser, stage):
    generation_options(parser, stage)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--top-k", type=positive, default=50)
    parser.add_argument("--max-top-k", type=positive, default=256)


def replay_options(parser, *, blind_rates):
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=ATTACKS)
    parser.add_argument("--rates", type=float, nargs="+", choices=RATES)
    parser.add_argument("--blind-rates", type=float, nargs="*", default=blind_rates)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-radius", type=int)
    parser.add_argument("--fallback-radius", type=int)
    parser.add_argument("--max-samples", type=positive)
    parser.add_argument("--preedited-root", type=Path)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Show the ordered experiments")
    stages = parser.add_subparsers(dest="stage")
    help_text = dict(PLAN)
    for stage, handler, bits, mode in (
        ("clean", clean, BITS, "verification"),
        ("blind-detection", blind_detection, (16, 32), "blind"),
    ):
        entry = stages.add_parser(stage, help=help_text[stage])
        layout_options(entry, stage)
        entry.add_argument("--bits", nargs="+", type=int, choices=BITS, default=bits)
        entry.add_argument("--n", type=positive)
        entry.add_argument("--replicas", type=positive, default=1)
        entry.add_argument("--budget", type=positive, default=300)
        entry.set_defaults(handler=handler, mode=mode, methods=("tracer",))
        if stage == "clean":
            entry.add_argument("--methods", nargs="+", choices=("tracer", *BASELINES),
                               help="Add the paper baselines to the generation grid")
        if stage == "blind-detection":
            protocols = entry.add_mutually_exclusive_group()
            protocols.add_argument("--calibrated-baselines", action="store_true")
            protocols.add_argument("--baseline-thresholds", type=Path,
                                   help="Score held-out negatives at fixed baseline thresholds")
            protocols.add_argument("--negative-records", nargs="+", type=Path, metavar="CLEAN_RECORD")
            entry.add_argument("--negatives-c4", type=Path)
            entry.add_argument("--negatives-cnn", type=Path)
            entry.add_argument("--calibration-negatives", type=Path, help="Explicit calibration split for --dataset")

    entry = stages.add_parser("robust-layouts", help=help_text["robust-layouts"])
    layout_options(entry, "robust-layouts")
    entry.set_defaults(handler=robust_layouts, mode="verification")

    entry = stages.add_parser("local-edits", help=help_text["local-edits"])
    options(entry, "local-edits")
    entry.add_argument("--records", nargs="+", type=Path, required=True)
    replay_options(entry, blind_rates=[.10, .15])
    entry.add_argument("--result-label")
    entry.set_defaults(handler=local_edits, rates=RATES)

    entry = stages.add_parser("quality", help=help_text["quality"])
    options(entry, "quality", gpus="0,1")
    entry.add_argument("--records", nargs="+", type=Path, required=True)
    entry.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    entry.add_argument("--metrics")
    entry.add_argument("--ppl-model", default="models/LLaMA-13B")
    entry.add_argument("--bertscore-model", default="models/bert-base-uncased")
    entry.add_argument("--max-samples", type=positive)
    entry.set_defaults(handler=quality)

    entry = stages.add_parser("ablation", help=help_text["ablation"])
    generation_options(entry, "ablation")
    replay_options(entry, blind_rates=[])
    entry.add_argument("--budget", type=positive, default=300)
    entry.add_argument("--records", nargs="+", type=Path, help="Reuse original robustness ablation generations")
    entry.add_argument("kind", choices=["core", "robust"])
    entry.add_argument("--variants", nargs="+")
    entry.set_defaults(handler=ablation)

    entry = stages.add_parser("sensitivity", help=help_text["sensitivity"])
    generation_options(entry, "sensitivity")
    replay_options(entry, blind_rates=[])
    entry.add_argument("--budget", type=positive, default=300)
    entry.add_argument("--records", nargs="+", type=Path, help="Reuse original sensitivity generations")
    entry.add_argument("--buckets", type=int, choices=[2, 4, 8, 16], nargs="*", default=[2, 4, 8, 16])
    entry.add_argument("--anchors", type=positive, nargs="*", default=[4, 8])
    entry.add_argument("--m16-kmax", type=positive, default=2048)
    entry.set_defaults(handler=sensitivity)

    for stage in DELEGATED:
        stages.add_parser(stage, help=help_text.get(stage, "Supporting experiment command"))
    return parser


def main():
    argv = sys.argv[1:]
    if not argv or argv in (["--list"], ["plan"]):
        for index, (stage, meaning) in enumerate(PLAN, start=1):
            print(f"{index:2}. {stage:<20} {meaning}")
        return
    if argv[0] in DELEGATED:
        os.execv(sys.executable, [sys.executable, "-u", str(REPO / DELEGATED[argv[0]]), *argv[1:]])
    parser = make_parser()
    args = parser.parse_args(argv)
    if getattr(args, "sample_start", 0) < 0:
        parser.error("--sample-start must be non-negative")
    if getattr(args, "dataset", None) is None and (getattr(args, "model", None) or getattr(args, "data", None)):
        parser.error("--model and --data require an explicit --dataset")
    if getattr(args, "calibration_negatives", None) and not (args.calibrated_baselines and args.dataset):
        parser.error("--calibration-negatives requires --calibrated-baselines and --dataset")
    if args.stage in {"ablation", "sensitivity"} and args.max_samples is None:
        args.max_samples = args.samples
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    main()
