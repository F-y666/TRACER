"""Generate one AC corpus from frozen prompts/payloads, with checkpoints.

Only watermark generation runs here. Attacks and text-only detection run in
separate CPU processes, so no generation-time token cache can help extraction.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from evaluation.tracer.long_payload import atomic_json, read_records


def generation_config(source, n, budget, count):
    cfg = copy.deepcopy(source)
    bits = int(cfg["net_secret_bit_length"])
    if n < bits // 8 or n > 255:
        raise ValueError("Require k <= n <= 255 for the 8-bit outer code")
    cfg.update(task="long_payload_generation", max_new_tokens=budget,
               max_samples=count, attack="none", attack_ratio=0,
               wm_text_editors=[], uwm_text_editors=[])
    cfg.pop("algorithm_representation_summary", None)
    cfg["algorithm_effective_config"].update(
        ecc_codeword_symbols=n, ecc_parity_symbols=n-bits//8,
        block_replicas=1, replica_count=1, block_count=n,
        use_cached_ids_for_clean_detect=False)
    return cfg


def read_checkpoint(path):
    """Recover only an interrupted final JSON line; reject other corruption."""
    if not path.exists():
        return []
    rows = []
    good_bytes = 0
    seen = set()
    with path.open("rb") as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if handle.read(1):
                    raise ValueError(f"Corrupt checkpoint before its final line: {path}")
                # Preserve the fragment separately before repairing this checkpoint.
                path.with_suffix(".interrupted_tail").write_bytes(line)
                with path.open("r+b") as writable:
                    writable.truncate(good_bytes)
                break
            sid = int(row["sample_id"])
            if sid in seen or row.get("error"):
                raise ValueError(f"Duplicate/failed sample in checkpoint: {sid}")
            seen.add(sid)
            rows.append(row)
            good_bytes = handle.tell()
    # A complete final object without newline must not merge with the next append.
    if path.stat().st_size:
        with path.open("rb") as handle:
            handle.seek(-1, 2)
            needs_newline = handle.read(1) != b"\n"
        if needs_newline:
            with path.open("ab") as handle:
                handle.write(b"\n")
    return rows


def trace_metrics(trace, planned):
    complete = [b for b in trace if b.get("completed")]
    fields = ("block_index", "logical_symbol_index", "replica_index", "completed",
              "actual_block_start", "actual_block_end", "anchor_tokens_used",
              "payload_tokens_used", "generation_error")
    return dict(wm_planned_blocks=planned, wm_started_blocks=len(trace),
                wm_completed_blocks=len(complete),
                wm_completed_symbols=len({b["logical_symbol_index"] for b in complete}),
                wm_generation_block_trace_json=[{k: b.get(k) for k in fields} for b in trace])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--search-radius", type=int, default=24)
    parser.add_argument("--fallback-radius", type=int, default=96)
    args = parser.parse_args()
    source_rows = list(read_records(args.source_records))
    source_cfg = json.loads(args.source_records.with_name("config.json").read_text())
    cfg = generation_config(source_cfg, args.n, args.budget, len(source_rows))
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    contract = dict(source_sha256=hashlib.sha256(args.source_records.read_bytes()).hexdigest(),
                    source_config_sha256=hashlib.sha256(args.source_records.with_name('config.json').read_bytes()).hexdigest(),
                    n=args.n, R=1, budget=args.budget, seed=args.seed,
                    search_radius=args.search_radius, fallback_radius=args.fallback_radius)
    manifest = folder / "generation_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != contract:
        raise ValueError(f"Generation contract changed: {folder}; use a new run directory")
    atomic_json(manifest, contract)
    records_path = folder / "sample_records.jsonl"
    existing = read_checkpoint(records_path)
    original = {int(r["sample_id"]): r for r in source_rows}
    for r in existing:
        src = original.get(int(r["sample_id"]))
        if src is None or any(r[k] != src[k] for k in ("prompt", "embedded_bits")):
            raise ValueError("Checkpoint inputs do not match frozen generation inputs")
    completed = {int(r["sample_id"]) for r in existing}
    if len(existing) == len(source_rows) and (folder / "generation_complete.json").exists():
        print(f"[Reuse generated corpus] {records_path}")
        return 0

    # Delay expensive imports/model initialization until after the resume check.
    import torch
    from tqdm import tqdm
    from evaluation.examples import assess_robustness_from_clean_records as replay
    from evaluation.tools import multibit_eval_core as core

    tokenizer, watermark = replay._load_watermark(
        algorithm="tracer", source_config=cfg, device="cuda",
        search_radius=args.search_radius, fallback_radius=args.fallback_radius,
        ac_n=args.n, ac_r=1, load_generation_model=True)
    effective = core._extract_algorithm_effective_config(watermark, "tracer")
    replay._validate_ac_detector_compatibility(cfg, effective)
    cfg["algorithm_effective_config"] = effective
    cfg["generation_protocol"] = dict(
        watermark_only=True, prompt_payload_source=str(args.source_records.resolve()),
        per_sample_seed="(base_seed + sample_id) mod 2**32", base_seed=args.seed,
        costs="generation method wall time with device synchronization; excludes model load and secret setup",
        incomplete_blocks="retained and evaluated, never regenerated for low recovery",
        search_radius=args.search_radius, fallback_radius=args.fallback_radius)
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError("Effective generation configuration changed on resume")
    atomic_json(config_path, cfg)
    with records_path.open("a", encoding="utf-8") as handle, tqdm(
        total=len(source_rows), initial=len(completed), desc=f"Generate {cfg['dataset']}",
        dynamic_ncols=True, leave=True,
    ) as progress:
        for position, source in enumerate(source_rows, 1):
            sid = int(source["sample_id"])
            if sid in completed:
                continue
            seed = (args.seed + sid) % (2**32)
            random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            runtime = core._prepare_sample_secret_runtime(
                algorithm_name="tracer", watermark=watermark,
                secret_bits=source["embedded_bits"])
            core.sync_backend("cuda")
            started = time.perf_counter()
            text = watermark.generate_watermarked_text(source["prompt"], **runtime.generation_kwargs)
            core.sync_backend("cuda")
            elapsed = time.perf_counter() - started
            if not text.startswith(source["prompt"]):
                raise ValueError(f"Generated text lost prompt prefix, sample {sid}")
            generated_ids = watermark._last_generated_continuation_ids
            if len(generated_ids) > args.budget:
                raise ValueError(f"Generation exceeded hard token budget, sample {sid}")
            row = dict(sample_id=sid, prompt=source["prompt"], embedded_bits=source["embedded_bits"],
                       watermarked_text=text, algorithm="tracer", dataset=cfg["dataset"],
                       wm_generation_time_sec=elapsed, wm_generated_tokens=len(generated_ids),
                       generation_seed=seed, error="")
            row.update(trace_metrics(watermark._last_generated_block_trace, args.n))
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            existing.append(row)
            progress.set_postfix_str(
                f"sample_id={sid} tokens={len(generated_ids)} "
                f"blocks={row['wm_completed_blocks']}/{args.n} generation_time={elapsed:.2f}s",
                refresh=False)
            progress.update(1)
    atomic_json(folder / "generation_complete.json", dict(
        samples=len(existing), n=args.n, R=1, budget=args.budget,
        mean_generated_tokens=sum(r["wm_generated_tokens"] for r in existing)/len(existing),
        mean_completed_blocks=sum(r["wm_completed_blocks"] for r in existing)/len(existing),
        all_blocks_written_count=sum(r["wm_completed_blocks"] == args.n for r in existing),
        total_generation_seconds=sum(r["wm_generation_time_sec"] for r in existing)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
