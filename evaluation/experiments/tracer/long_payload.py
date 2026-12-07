"""Generate long-payload records and replay continuation edits on them.

By default, inputs come directly from the evaluation datasets. Five GPU lanes
each generate C4, then CNN for one configuration. Every attack reuses that text.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
DATASETS = ("c4", "cnn_dailymail")
NEW_CASES = ((64, 12, 300), (64, 16, 300), (128, 20, 300), (128, 20, 512), (128, 24, 512))
ATTACKS = ("word_delete_pure", "word_add_pure", "synonym_replace_pure", "copy_paste_pure")
RATES = (0.05, 0.10, 0.15)
JOBS = ["none:0"] + [f"{a}:{r:.2f}" for a in ATTACKS for r in RATES]
STOP = threading.Event()
ACTIVE = set()
ACTIVE_LOCK = threading.Lock()




def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def record_path(folder):
    folder = Path(folder)
    if folder.is_file():
        if folder.suffix == ".csv" and folder.with_suffix(".jsonl").is_file():
            return folder.with_suffix(".jsonl")
        return folder
    for name in ("sample_records.jsonl", "sample_records.csv"):
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f"No saved generation records: {folder}")


def read_records(path):
    csv.field_size_limit(2**31 - 1)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        if Path(path).suffix == ".jsonl":
            yield from (json.loads(line) for line in handle if line.strip())
        else:
            # MarkLLM's CSV writer doubles backslashes. Restore its own dialect.
            yield from csv.DictReader(handle, escapechar="\\")


def prepare_fresh_inputs(root, args):
    """Save a fixed set of paired prompts and payloads for each generation run."""
    from evaluation.dataset import build_dataset, resolve_dataset_defaults
    from utils.net_secret import deterministic_bitstring
    frozen = {}
    for dataset in getattr(args, 'datasets', DATASETS):
        model = args.model_c4 if dataset == 'c4' else args.model_cnn
        data = args.data_c4 if dataset == 'c4' else args.data_cnn
        _, _, model_path, data_path = resolve_dataset_defaults(dataset, model, data)
        if not Path(model_path).is_dir():
            raise FileNotFoundError(f"Missing generation model/tokenizer directory: {model_path}")
        count = args.c4_samples if dataset == 'c4' else args.cnn_samples
        if args.limit:
            count = min(count, args.limit)
        start = getattr(args, 'sample_start', 0)
        ds = build_dataset(dataset, data_path, start + count)
        if ds.prompt_nums != start + count:
            raise ValueError(f"{dataset}: need {start + count} prompts for the requested window, got {ds.prompt_nums}")
        for bits in (64, 128):
            rows = [dict(sample_id=i, prompt=str(ds.get_prompt(i)),
                         embedded_bits=deterministic_bitstring(bits, f"{args.payload_seed}|sample:{i}"))
                    for i in range(start, start + count)]
            encoded = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True)+'\n' for r in rows)
            digest = hashlib.sha256(encoded.encode()).hexdigest()
            cfg = dict(task='generation_inputs', generation_input_only=True,
                       algorithm='tracer', dataset=dataset, model_path=model_path,
                       data_path=data_path, max_samples=count, max_new_tokens=0,
                       sample_start=start,
                       net_secret_bit_length=bits, net_secret_seed=args.payload_seed,
                       rebuttal_source_sha256=digest,
                       algorithm_effective_config=dict(
                           ac_variant='profiled_robust', ac_profile='short16_v5_syncblock',
                           ac_robust_ablation='full', M=4, K0=50, Kmax=256,
                           ecc_payload_symbols=bits//8, ecc_codeword_symbols=bits//8,
                           block_symbol_bits=8, block_replicas=1, block_anchor_length=6,
                           block_local_crc_bits=8, block_local_check_type='crc8',
                           anchor_min_match_ratio=0.75, anchor_candidate_topk=4,
                           block_decode_mode='exact_or_erasure', interleave_enable=False,
                           use_cached_ids_for_clean_detect=False))
            folder = root / 'generation_inputs' / str(bits) / dataset
            target = folder / 'sample_records.jsonl'
            if target.exists():
                if (json.loads((folder/'config.json').read_text()) != cfg or
                        hashlib.sha256(target.read_bytes()).hexdigest() != digest):
                    raise ValueError(f"Dataset inputs changed: {folder}; use a new RUN_ROOT")
            else:
                folder.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix('.tmp')
                tmp.write_text(encoded)
                tmp.replace(target)
                atomic_json(folder/'config.json', cfg)
            frozen[(bits, dataset)] = (target, count)
    return frozen


def replay_command(source, label, dataset, count, root, args):
    return [sys.executable, "-u", str(REPO / "evaluation/experiments/examples/assess_robustness_from_clean_records.py"),
            "--algorithm", "tracer", "--dataset", dataset, "--result-label", label,
            "--source-records", str(source), "--expected-samples", str(count),
            "--jobs", *JOBS, "--output-root", str(root / "attacks"), "--device", "cpu",
            "--attack-seed", str(args.attack_seed), "--attack-scope", "completion",
            "--detection-context", "strip_prompt", "--blind-rates", "0.05", "0.10", "0.15",
            "--search-radius", str(args.search_radius), "--fallback-radius", str(args.fallback_radius)]


def generate_command(source, folder, n, budget, args):
    return [sys.executable, "-u", str(Path(__file__).with_name("long_payload_worker.py")),
            "--source-records", str(source), "--output-dir", str(folder), "--n", str(n),
            "--budget", str(budget), "--seed", str(args.generation_seed),
            "--search-radius", str(args.search_radius), "--fallback-radius", str(args.fallback_radius)]


def run_command(command, log, gpu=None, threads=1):
    if STOP.is_set():
        raise RuntimeError("Run interrupted")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), TOKENIZERS_PARALLELISM="false")
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Launch {'CPU' if gpu is None else 'GPU '+str(gpu)}] {log.name}", flush=True)
    with log.open("a") as handle:
        handle.write("\nCOMMAND: " + shlex.join(command) + "\n")
        handle.flush()
        proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=handle,
                                stderr=subprocess.STDOUT, start_new_session=True)
        with ACTIVE_LOCK:
            ACTIVE.add(proc)
            if STOP.is_set():
                os.killpg(proc.pid, signal.SIGTERM)
        try:
            status = proc.wait()
        finally:
            with ACTIVE_LOCK:
                ACTIVE.discard(proc)
    if status:
        raise RuntimeError(f"exit={status}: {log}")
    print(f"[Done] {log.name}", flush=True)


def stop_children(signum, frame):
    STOP.set()
    with ACTIVE_LOCK:
        for proc in list(ACTIVE):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def summarize(root):
    root = Path(root)
    plan_path = root / "manifests/plan.json"
    if not plan_path.exists():
        raise ValueError(f"Missing plan: {plan_path}")
    plan = json.loads(plan_path.read_text())
    rows = []
    missing = []
    generation = []
    for case in plan["corpora"]:
        source = root / "generated" / case["label"] / case["dataset"] / "sample_records.jsonl"
        if source.is_file() and source.with_name("generation_complete.json").is_file():
            recs = list(read_records(source))
            gen = {k: case[k] for k in ("label", "dataset", "bits", "n", "R", "budget")}
            gen["samples"] = len(recs)
            for key in ("wm_generation_time_sec", "wm_generated_tokens", "wm_completed_blocks",
                        "wm_planned_blocks", "wm_started_blocks", "wm_completed_symbols"):
                values = [float(r[key]) for r in recs if r.get(key) not in (None, "")]
                gen[key + "_mean"] = sum(values) / len(values) if values else ""
                gen[key + "_available_samples"] = len(values)
            generation.append(gen)
        for job in JOBS:
            attack, rate = job.split(":")
            path = root / "attacks" / case["label"] / case["dataset"] / (
                "no_attack" if attack == "none" else attack) / f"rate_{float(rate):.2f}".replace(".", "p")
            summary = path / "summary_metrics.csv"
            if not (path / ".done").exists() or not summary.exists():
                missing.append(str(path.relative_to(root)))
                continue
            with summary.open(newline="") as handle:
                row = next(csv.DictReader(handle))
            if int(row["num_samples"]) != case["samples"] or int(row["error_count"]) != 0:
                missing.append(str(path.relative_to(root)) + " (bad count/errors)")
                continue
            row.update({k: case[k] for k in ("label", "bits", "n", "R", "budget")})
            if row["blind_evaluated"] != "1":
                for key in list(row):
                    if key.startswith("blind_") and key != "blind_evaluated":
                        row[key] = ""
            rows.append(row)
    out = root / "reports"
    out.mkdir(exist_ok=True)
    for name, values in (("attack_results.csv", rows), ("generation_costs.csv", generation)):
        if values:
            fields = list(dict.fromkeys(k for row in values for k in row))
            tmp = out / (name + ".tmp")
            with tmp.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(values)
            tmp.replace(out / name)
    text = ["# Long-payload experiments", "", f"Completed cells: {len(rows)}/{len(plan['corpora']) * len(JOBS)}.",
            "", "All runs use one replica. Attacks edit the continuation and detection strips the saved prompt.",
            "Mean recovery uses the 12 attacked settings per dataset.", "",
            "| Configuration | Dataset | N | Clean exact | Attack cells | Mean exact | Accepted wrong / attacked texts |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for case in plan["corpora"]:
        selected = [r for r in rows if r['label'] == case['label'] and r['dataset'] == case['dataset']]
        clean = [r for r in selected if r['attack'] == 'none']
        attacked = [r for r in selected if r['attack'] != 'none']
        avg = f"{sum(float(r['verification_exact_recovery']) for r in attacked)/len(attacked):.4f}" if len(attacked) == 12 else "pending"
        blind = [r for r in attacked if r['blind_evaluated'] == '1']
        wrong = f"{sum(int(r['blind_accepted_wrong_count']) for r in blind)}/{sum(int(r['num_samples']) for r in blind)}" if len(blind) == 12 else "pending"
        clean_value = f"{float(clean[0]['verification_exact_recovery']):.4f}" if clean else "pending"
        text.append(f"| {case['label']} | {case['dataset']} | {case['samples']} | {clean_value} | {len(attacked)}/12 | {avg} | {wrong} |")
    if missing:
        text += ["", "## Pending or failed cells", "", *[f"- {x}" for x in missing]]
    tmp = out / "report.md.tmp"
    tmp.write_text("\n".join(text) + "\n")
    tmp.replace(out / "report.md")
    atomic_json(out / "completion.json", {"completed": len(rows), "expected": len(plan['corpora']) * len(JOBS), "missing": missing})
    print(f"[Report] {out / 'report.md'} ({len(rows)} completed cells)", flush=True)
    return not missing


def parse_case(value):
    try:
        bits, n, budget = map(int, value.split(':'))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use BITS:N:TOKENS, e.g. 64:24:512') from exc
    if bits not in (64, 128) or not bits//8 <= n <= 255 or budget <= 0:
        raise argparse.ArgumentTypeError('Require bits=64/128, bits/8 <= n <= 255, tokens > 0')
    return bits, n, budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("evaluation/results/tracer/long-payload"))
    parser.add_argument("--gpus", nargs="+", default=None)
    parser.add_argument("--cases", nargs="+", type=parse_case, default=None,
                        help="Override generation grid with BITS:N:TOKENS entries")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--c4-samples", type=int, default=500)
    parser.add_argument("--sample-start", type=int, default=0, help="Zero-based dataset index; retain global sample IDs")
    parser.add_argument("--cnn-samples", type=int, default=200)
    parser.add_argument("--limit", type=int, help="Smoke run: first N records; use a separate run root")
    parser.add_argument("--search-radius", type=int, default=24)
    parser.add_argument("--fallback-radius", type=int, default=96)
    parser.add_argument("--attack-seed", type=int, default=42)
    parser.add_argument("--generation-seed", type=int, default=1203)
    parser.add_argument("--payload-seed", default="1203")
    parser.add_argument("--model-c4")
    parser.add_argument("--model-cnn")
    parser.add_argument("--data-c4")
    parser.add_argument("--data-cnn")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.sample_start < 0:parser.error('--sample-start must be nonnegative')
    if args.gpus is None:
        args.gpus = [str(i) for i in range(len(args.cases or NEW_CASES))]
    if len(set(args.datasets)) != len(args.datasets) or (args.cases and len(set(args.cases)) != len(args.cases)):
        parser.error('Duplicate datasets/cases are not allowed')
    os.chdir(REPO)
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Prevent concurrent launch/resume/report writers for this result directory.
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_suite(args, root)


def run_suite(args, root):
    if args.summarize_only:
        return 0 if summarize(root) else 1
    cases = getattr(args, 'cases', None) or NEW_CASES
    datasets = getattr(args, 'datasets', DATASETS)
    if len(args.gpus) != len(cases) or len(set(args.gpus)) != len(cases):
        raise ValueError(f"Exactly {len(cases)} distinct GPU IDs are required")
    if min(args.cpu_workers, args.cpu_threads, args.c4_samples, args.cnn_samples) <= 0:
        raise ValueError("Worker/thread/sample counts must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if not 0 <= args.search_radius <= args.fallback_radius:
        raise ValueError("Require 0 <= search radius <= fallback radius")
    frozen = prepare_fresh_inputs(root, args)
    corpora = []
    for bits, n, budget in cases:
        for dataset in datasets:
            label = f"new{bits}_n{n}_R1_T{budget}"
            corpora.append(dict(label=label, bits=bits, n=n, R=1, budget=budget, dataset=dataset,
                                samples=frozen[(bits, dataset)][1],
                                records=str(root / "generated" / label / dataset / "sample_records.jsonl")))
    tracked = [REPO / "config/tracer.json", Path(__file__),
               Path(__file__).with_name("long_payload_worker.py"),
               REPO / "evaluation/experiments/examples/assess_robustness_from_clean_records.py",
               REPO / "evaluation/experiments/tools/multibit_eval_core.py", REPO / "evaluation/experiments/tools/text_editor.py",
               REPO / "evaluation/experiments/dataset.py", REPO / "utils/net_secret.py"]
    tracked += sorted((REPO / "watermark/tracer").glob("*.py"))
    plan = dict(corpora=corpora, jobs=JOBS, attack_seed=args.attack_seed,
                generation_seed=args.generation_seed, search_radius=args.search_radius,
                fallback_radius=args.fallback_radius,
                source_hashes={f"{b}/{d}": json.loads(p.with_name('config.json').read_text())["rebuttal_source_sha256"]
                               for (b, d), (p, _) in frozen.items()},
                implementation_hashes={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked})
    pp = root / "manifests/plan.json"
    if pp.exists() and json.loads(pp.read_text()) != plan:
        raise ValueError("Plan/code/config differs from this run; use a new RUN_ROOT")
    atomic_json(pp, plan)
    print(f"[Plan] {len(cases)} GPU generation lanes. All attacks run on CPU.", flush=True)
    for gpu, case in zip(args.gpus, cases):
        print(f"  GPU {gpu}: bits={case[0]}, n={case[1]}, R=1, budget={case[2]}, datasets={','.join(datasets)}", flush=True)
    if args.dry_run:
        for c in corpora:
            cmd = generate_command(frozen[(c["bits"], c["dataset"])][0], Path(c["records"]).parent,
                                   c["n"], c["budget"], args)
            print(shlex.join(cmd))
            print(shlex.join(replay_command(c['records'], c['label'], c['dataset'], c['samples'], root, args)))
        return 0
    signal.signal(signal.SIGINT, stop_children)
    signal.signal(signal.SIGTERM, stop_children)
    failures = []
    with futures.ThreadPoolExecutor(max_workers=args.cpu_workers) as cpu_pool, futures.ThreadPoolExecutor(max_workers=len(cases)) as gpu_pool:
        def attack(c):
            run_command(replay_command(c['records'], c['label'], c['dataset'], c['samples'], root, args),
                        root / 'logs' / f"attack_{c['label']}_{c['dataset']}.log", threads=args.cpu_threads)

        def lane(gpu, case):
            bits, n, budget = case
            pending = []
            for dataset in datasets:
                c = next(c for c in corpora if
                         (c["bits"], c["n"], c["budget"], c["dataset"]) == (bits, n, budget, dataset))
                run_command(generate_command(frozen[(bits,dataset)][0], Path(c['records']).parent, n, budget, args),
                            root / 'logs' / f"generate_{c['label']}_{dataset}.log", gpu=gpu)
                pending.append(cpu_pool.submit(attack, c))
            for future in pending:
                future.result()

        tasks = [gpu_pool.submit(lane, gpu, case) for gpu, case in zip(args.gpus, cases)]
        for task in futures.as_completed(tasks):
            try:
                task.result()
            except Exception as exc:
                failures.append(str(exc))
                print(f"[Failed] {exc}", file=sys.stderr, flush=True)
            summarize(root)
    complete = summarize(root)
    atomic_json(root / 'reports/run_status.json', dict(complete=complete and not failures, failures=failures, interrupted=STOP.is_set()))
    return 0 if complete and not failures and not STOP.is_set() else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
