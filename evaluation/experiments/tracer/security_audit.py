"""Audit blind false acceptance and block diagnostics on frozen corpora."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from evaluation.tracer.long_payload import atomic_json, read_records, record_path


RESULTS = Path("evaluation/results/tracer")
NEGATIVES = {
    "c4": "c4_neg_100000_500tok.jsonl",
    "cnn_dailymail": "cnn_dailymail_neg_100000_350tok.jsonl",
}
SYNC_ATTACKS = {"prefix_truncate", "contiguous_delete", "contiguous_insert"}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def block_metrics(result, count, expected=None):
    attempts = passes = err_attempts = err_passes = 0
    flags, failures = [0] * count, [1] * count
    for block in result["block_decode_results"]:
        idx = int(block["expected_block_index"])
        decoded = block.get("block_decode") or {}
        raw = str(decoded.get("raw_payload_bits") or "")
        full = len(raw) == 16
        ok = bool(block["local_check_ok"])
        attempts += int(full)
        passes += int(full and ok)
        flags[idx] = int(full and ok)
        if expected is not None:
            bad = full and raw != expected[idx].payload_bits
            err_attempts += int(bad)
            err_passes += int(bad and ok)
            failures[idx] = int(not (ok and block.get("recovered_symbol_value") == expected[idx].symbol_value))
    return dict(check_attempts=attempts, check_passes=passes, erroneous_check_attempts=err_attempts,
                erroneous_check_passes=err_passes, check_pass_flags=flags,
                block_failure_flags=failures if expected is not None else [])


def structured_inputs(roots, dataset):
    sources = []
    reference = None
    for root in roots:
        originals = record_path(root / "sources" / dataset).resolve()
        fingerprint = (sha(originals), sha(originals.with_name("config.json")))
        if reference is not None and fingerprint != reference:
            raise ValueError(f"Synchronization roots have different generation records for {dataset}")
        reference = fingerprint
        edited = root / "edited"
        for path in sorted(edited.glob(f"*/{dataset}/*/rate_*/sample_records.csv")):
            if path.parent.parent.name in SYNC_ATTACKS:
                result = root / "results" / path.parent.relative_to(edited)
                if not (result / ".done").is_file():
                    raise ValueError(f"Synchronization cell is incomplete: {path.parent}")
                sources.append({"path": str(path.resolve()), "sha256": sha(path)})
    if not sources:
        raise ValueError(f"Missing structured edits for {dataset} in {roots}")
    return originals, sources


def negative_rows(path, count, *, frozen):
    rows = list(read_records(path))
    if not frozen:
        random.Random(20261106).shuffle(rows)
    unique = []
    seen = set()
    for index, row in enumerate(rows):
        text = row["text"]
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if text_hash in seen:
            if frozen:
                raise ValueError(f"Duplicate text in the frozen held-out split: {path}")
            continue
        seen.add(text_hash)
        sample_id = str(row.get("sample_index", row.get("id", index)))
        unique.append(dict(id=sample_id, text=text, text_sha256=text_hash))
        if not frozen and len(unique) == count:
            break
    if len(unique) != count or len({row["id"] for row in unique}) != count:
        raise ValueError(f"Expected {count} distinct negative rows and IDs in {path}")
    return unique


def structured_rows(entry):
    originals = {int(row["sample_id"]): row for row in read_records(entry["records"])}
    sources = []
    seen = set()
    for source in entry["structured"]:
        for row in read_records(source["path"]):
            sample_id = int(row["sample_id"])
            key = f"{row['attack']}:{row['attack_ratio']}:{sample_id}"
            if key in seen:
                raise ValueError(f"Duplicate structured audit input {key}")
            seen.add(key)
            sources.append(dict(id=key, text=row["watermarked_text_edited"], attack=row["attack"],
                                rate=float(row["attack_ratio"]), original=originals[sample_id]))
    return sources


def worker(args):
    import torch
    torch.set_num_threads(1)
    from evaluation.examples import assess_robustness_from_clean_records as replay
    from evaluation.tools import multibit_eval_core as core

    contract = read(args.root / "manifest.json")
    entry = contract["source"][args.dataset]
    cfg = read(Path(entry["records"]).with_name("config.json"))
    layout = entry["layout"]
    tok, wm = replay._load_watermark(
        algorithm="tracer", source_config=cfg, device="cpu",
        search_radius=24, fallback_radius=96, ac_n=layout["n"], ac_r=layout["replicas"],
    )
    if not entry["structured"]:
        wm.config.extract_select_mode = cfg["algorithm_effective_config"].get("extract_select_mode", "start0_only")
    replay._validate_ac_detector_compatibility(cfg, core._extract_algorithm_effective_config(wm, "tracer"))
    checkpoint = args.root / "checkpoints" / f"{args.kind}_{args.dataset}_{args.shard}.jsonl"
    checkpoint.parent.mkdir(exist_ok=True)
    completed = {}
    if checkpoint.exists():
        for row in read_records(checkpoint):
            if row.get("error"):
                raise RuntimeError("Checkpoint contains errors. Use a new output root.")
            completed[row["id"]] = row

    if args.kind == "negative":
        sources = list(read_records(args.root / "inputs" / f"{args.dataset}.jsonl"))[args.shard::2]
    else:
        sources = structured_rows(entry)
        if contract["diagnostic_limit"]:
            sources = sources[:contract["diagnostic_limit"]]
    if not set(completed) <= {row["id"] for row in sources}:
        raise ValueError(f"Checkpoint IDs differ from the frozen inputs: {checkpoint}")

    with checkpoint.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(sources):
            if row["id"] in completed:
                continue
            result_row = dict(id=row["id"], dataset=args.dataset, kind=args.kind, error="")
            try:
                if args.kind == "negative":
                    ids = tok.encode(row["text"], add_special_tokens=False)
                    text = tok.decode(ids[:300], skip_special_tokens=True) if len(ids) > 300 else row["text"]
                    result = wm.detect_watermark(text, return_dict=True, detection_mode="blind")
                    expected = None
                    result_row.update(tokens=min(len(ids), 300), accepted=bool(result["is_watermarked"]))
                else:
                    original = row["original"]
                    bits = original["embedded_bits"]
                    result, extracted, _ = replay._detect(
                        watermark=wm, algorithm="tracer", text=row["text"], bits=bits,
                        device="cpu", mode="blind", prompt=original["prompt"],
                    )
                    plan = wm.utils.payload_codec.build_plan(bits)
                    expected = {block.block_index: block for block in plan.physical_block_records}
                    result_row.update(
                        attack=row["attack"], rate=row["rate"], matched=extracted == bits,
                        accepted=bool(result["is_watermarked"]),
                        wrong=bool(result["is_watermarked"]) and extracted != bits,
                    )
                result_row.update(block_metrics(result, layout["n"] * layout["replicas"], expected))
            except Exception as error:
                result_row["error"] = repr(error)
                handle.write(json.dumps(result_row) + "\n")
                raise
            handle.write(json.dumps(result_row) + "\n")
            handle.flush()
            if (index + 1) % 250 == 0:
                print(args.kind, args.dataset, args.shard, index + 1, "/", len(sources), flush=True)
    atomic_json(checkpoint.with_suffix(".done.json"), {"samples": len(sources)})


def detector_layout(records, *, frozen):
    cfg = read(records.with_name("config.json"))
    effective = cfg["algorithm_effective_config"]
    bits = cfg["net_secret_bit_length"]
    n = effective["ecc_codeword_symbols"]
    replicas = effective["block_replicas"]
    if cfg["algorithm"] != "tracer":
        raise ValueError(f"Expected a TRACER source config: {records}")
    if frozen:
        valid = bits in (16, 32) and (n, replicas) == (bits // 8 + 2, 1)
    else:
        valid = (bits, n, replicas) == (16, 8, 2)
    if not valid:
        raise ValueError(f"Unexpected detector layout {(bits, n, replicas)}: {records}")
    return cfg["dataset"], dict(bits=bits, n=n, replicas=replicas)


def make_contract(args):
    inputs = {}
    negatives = {}
    source_sets = {}
    if args.negative_only:
        records = record_path(args.source_records).resolve()
        dataset, _ = detector_layout(records, frozen=True)
        source_sets[dataset] = records, [], args.negative_input.resolve()
    else:
        roots = args.sync_root or [RESULTS / "sync-edits"]
        for dataset, filename in NEGATIVES.items():
            records, edited = structured_inputs(roots, dataset)
            source_sets[dataset] = records, edited, REPO / "dataset/calibration_negatives" / filename

    for dataset, (records, edited, path) in source_sets.items():
        source_dataset, layout = detector_layout(records, frozen=args.negative_only)
        if source_dataset != dataset:
            raise ValueError(f"Unexpected dataset {source_dataset}: {records}")
        inputs[dataset] = dict(records=str(records), config_sha256=sha(records.with_name("config.json")),
                               records_sha256=sha(records), layout=layout, structured=edited)
        rows = negative_rows(path, args.count, frozen=args.negative_only)
        negatives[dataset] = rows
        inputs[dataset].update(path=str(path), sha256=sha(path), selected_ids=[row["id"] for row in rows])
    return dict(count=args.count, diagnostic_limit=args.diagnostic_limit, seed=None if args.negative_only else 20261106,
                source=inputs, script_sha256=sha(Path(__file__)), token_cap=300,
                search_radius=24, fallback_radius=96), negatives


def launch(args, contract, negatives):
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.root / "manifest.json"
        if manifest.exists() and read(manifest) != contract:
            raise ValueError("Audit inputs changed. Use a new --root.")
        atomic_json(manifest, contract)
        (args.root / "logs").mkdir(exist_ok=True)
        (args.root / "inputs").mkdir(exist_ok=True)
        for dataset, rows in negatives.items():
            destination = args.root / "inputs" / f"{dataset}.jsonl"
            destination.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        datasets = contract["source"]
        jobs = [("negative", dataset, shard) for dataset in datasets for shard in range(2)]
        if not args.negative_only:
            jobs.extend(("structured", dataset, 0) for dataset in datasets)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")

        def run(job):
            kind, dataset, shard = job
            command = [sys.executable, "-u", __file__, "--worker", "--root", str(args.root),
                       "--kind", kind, "--dataset", dataset, "--shard", str(shard)]
            with (args.root / "logs" / f"{kind}_{dataset}_{shard}.log").open("a") as log:
                subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"Completed {kind} {dataset} shard {shard}", flush=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run, jobs))
        if args.negative_only:
            for dataset in datasets:
                rows = [row for shard in range(2) for row in
                        read_records(args.root / "checkpoints" / f"negative_{dataset}_{shard}.jsonl")]
                accepted = sum(row["accepted"] for row in rows)
                atomic_json(args.root / "false_acceptance.json",
                            dict(dataset=dataset, samples=len(rows), accepted=accepted,
                                 false_acceptance=accepted / len(rows)))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Place " + " and ".join(NEGATIVES.values()) + " under dataset/calibration_negatives/ for the paired audit.",
    )
    parser.add_argument("--root", type=Path, default=RESULTS / "security-audit")
    parser.add_argument("--sync-root", type=Path, action="append", help="Frozen structured edit root, repeat if needed")
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--diagnostic-limit", type=int, default=0)
    parser.add_argument("--negative-only", action="store_true", help="Use the clean R=1 detector on held-out negatives")
    parser.add_argument("--source-records", type=Path)
    parser.add_argument("--negative-input", type=Path, help="Frozen JSON Lines with one text field per example")
    parser.add_argument("--dry-run", action="store_true", help="Validate input and print the audit plan")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kind", choices=["negative", "structured"], help=argparse.SUPPRESS)
    parser.add_argument("--dataset", choices=NEGATIVES, help=argparse.SUPPRESS)
    parser.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.worker:
        worker(args)
        return
    if args.count < 1 or args.diagnostic_limit < 0:
        parser.error("--count must be positive and --diagnostic-limit must be non-negative")
    if args.negative_only and not (args.source_records and args.negative_input):
        parser.error("--negative-only requires --source-records and --negative-input")
    if not args.negative_only and (args.source_records or args.negative_input):
        parser.error("--source-records and --negative-input require --negative-only")
    contract, negatives = make_contract(args)
    if args.dry_run:
        for dataset, entry in contract["source"].items():
            print(dataset, entry["layout"], f'{len(negatives[dataset])} negatives and {len(entry["structured"])} structured cells')
        return
    launch(args, contract, negatives)


if __name__ == "__main__":
    main()
