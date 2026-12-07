"""Launch an individual baseline's paper experiments and saved-record replays."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from evaluation.launcher import (
    ATTACKS, BITS, DATASETS, RATES, REPO, evaluator, generation_args, positive,
    quality, run, selected_datasets, source_records,
)


METHODS = {
    "mpac": "MPAC",
    "segmentwm": "SegmentWM",
    "balancemark": "BalanceMark",
    "watermod": "WaterMod",
}
PYTHON_DIR = Path("evaluation/experiments/baselines")
SHELL_DIR = Path("scripts/experiments/baselines")
COMMON_STAGES = {
    "clean": "Generate and score clean records for recovery and extraction time",
    "blind-detection": "Generate and detect with an optional calibrated threshold",
    "robustness": "Run the original generation-and-attack experiment grid",
    "local-edits": "Replay continuation edits on saved clean records",
    "quality": "Score pairs from the saved records",
}
SPECIAL_STAGES = {
    "segmentwm": {
        "matched300": (SHELL_DIR / "segmentwm/matched300.sh", "Run the fixed paper-RS grid"),
        "compare-strength": (PYTHON_DIR / "segmentwm/compare_strength.py", "Run the C4 strength comparison"),
    },
}


def generate(args, method):
    if args.stage == "robustness":
        filename = "assess_robustness"
        jobs = args.jobs or [(attack, rate) for attack in args.attacks for rate in args.rates]
    else:
        filename = "assess_detectability"
        jobs = [(None, None)]
    for dataset in selected_datasets(args):
        for bits in args.bits:
            root = args.output_root / dataset / f"{bits}bit"
            common = generation_args(args, dataset, bits, args.budget, root, algorithm=method)
            for attack, rate in jobs:
                command = evaluator(filename) + common
                if args.stage == "robustness":
                    command += ["--attack", attack, "--attack_ratio", str(rate), "--attack_seed", str(args.seed)]
                if args.stage == "blind-detection":
                    command += ["--detection_mode", "blind"]
                    if args.threshold is not None:
                        command += ["--blind_threshold", str(args.threshold)]
                run(command, dry_run=args.dry_run, gpus=args.gpus)


def local_edits(args, method):
    jobs = args.jobs or [("none", 0)] + [(attack, rate) for attack in args.attacks for rate in args.rates]
    for path in args.records:
        records, cfg = source_records(path)
        if cfg["algorithm"] != method:
            raise ValueError(f"Expected {method} records: {records}")
        label = args.result_label or f"{method}_{cfg['net_secret_bit_length']}bit"
        command = evaluator("assess_robustness_from_clean_records") + [
            "--algorithm", method, "--dataset", cfg["dataset"],
            "--source-records", str(records), "--exact-source-records", "--result-label", label,
            "--attack-seed", str(args.seed), "--attack-scope", "completion",
            "--detection-context", "strip_prompt", "--no-blind", "--device", args.device,
            "--output-root", str(args.output_root), "--jobs",
            *[f"{attack}:{rate:g}" for attack, rate in jobs],
        ]
        if args.max_samples is not None:
            command += ["--max-samples", str(args.max_samples)]
        run(command, dry_run=args.dry_run, gpus=args.gpus)


def attack_job(value):
    attack, separator, rate = value.partition(":")
    if separator and attack == "none" and rate == "0":
        return attack, 0.0
    if separator and attack in ATTACKS:
        try:
            ratio = float(rate)
        except ValueError:
            pass
        else:
            if 0 < ratio < 1:
                return attack, ratio
    raise argparse.ArgumentTypeError(f"Expected an attack and rate as ATTACK:RATE, got {value!r}")


def output_options(parser, method, stage, gpus="0"):
    parser.add_argument("--output-root", type=Path, default=Path("evaluation/results") / method / stage)
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", gpus))
    parser.add_argument("--dry-run", action="store_true")


def edit_options(parser):
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=ATTACKS)
    parser.add_argument("--rates", nargs="+", type=float, choices=RATES, default=RATES)
    parser.add_argument("--jobs", nargs="+", type=attack_job, help="Select individual ATTACK:RATE pairs")
    parser.add_argument("--seed", type=int, default=42)


def make_parser(method, delegated):
    parser = argparse.ArgumentParser(description=f"Run {method} experiments. Use plan for the ordered stages.")
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("clean", "blind-detection", "robustness"):
        entry = stages.add_parser(stage, help=COMMON_STAGES[stage])
        output_options(entry, method, stage)
        entry.add_argument("--dataset", choices=DATASETS)
        entry.add_argument("--bits", type=int, choices=BITS, nargs="+",
                           default={"clean": BITS, "blind-detection": (16, 32), "robustness": (16,)}[stage])
        entry.add_argument("--samples", type=positive)
        entry.add_argument("--budget", type=positive, default=300)
        entry.add_argument("--model")
        entry.add_argument("--data")
        if stage == "robustness":
            edit_options(entry)
        if stage == "blind-detection":
            entry.add_argument("--threshold", type=float)
    entry = stages.add_parser("local-edits", help=COMMON_STAGES["local-edits"])
    output_options(entry, method, "local-edits")
    edit_options(entry)
    entry.add_argument("--records", nargs="+", type=Path, required=True)
    entry.add_argument("--result-label")
    entry.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    entry.add_argument("--max-samples", type=positive)

    entry = stages.add_parser("quality", help=COMMON_STAGES["quality"])
    output_options(entry, method, "quality", gpus="0,1")
    entry.add_argument("--records", type=Path, nargs="+", required=True)
    entry.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    entry.add_argument("--metrics")
    entry.add_argument("--ppl-model", default="models/LLaMA-13B")
    entry.add_argument("--bertscore-model", default="models/bert-base-uncased")
    entry.add_argument("--max-samples", type=positive)

    for stage, (_, description) in delegated.items():
        stages.add_parser(stage, help=description)
    return parser


def invoke(path, options):
    os.chdir(REPO)
    if path.suffix == ".sh":
        command = ["bash", str(path), *[arg for arg in options if arg != "--dry-run"]]
        env = dict(os.environ)
        env.setdefault("PYTHON_BIN", sys.executable)
        if "--dry-run" in options:
            env["DRY_RUN"] = "1"
        os.execvpe(command[0], command, env)
    else:
        os.execv(sys.executable, [sys.executable, "-u", str(path), *options])


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in METHODS:
        raise SystemExit("Use scripts/experiments/baselines/<method>/run.sh.")
    slug, *argv = sys.argv[1:]
    method = METHODS[slug]
    delegated = dict(SPECIAL_STAGES.get(slug, {}))
    if not argv or argv in (["plan"], ["--list"]):
        stages = dict(COMMON_STAGES)
        stages.update((stage, description) for stage, (_, description) in delegated.items())
        for index, (stage, description) in enumerate(stages.items(), 1):
            print(f"{index:2}. {stage:<21} {description}")
        return

    parser = make_parser(method, delegated)
    try:
        if argv[0] in delegated:
            invoke(delegated[argv[0]][0], argv[1:])
        else:
            args = parser.parse_args(argv)
            if args.stage in {"clean", "blind-detection", "robustness"}:
                if args.dataset is None and (args.model or args.data):
                    parser.error("--model and --data require --dataset")
                generate(args, method)
            elif args.stage == "local-edits":
                local_edits(args, method)
            else:
                quality(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    main()
