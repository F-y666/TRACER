"""Generate and locate fixed-grid SegmentWM records and aggregate their summaries."""

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def generate(args):
    dataset, bits, samples, root, manifest_name = args
    bits, samples = int(bits), int(samples)
    manifest_path = Path(manifest_name)
    expected_rs = dict(zip(("gf_segments_num", "segments_num", "segment_bit"),
                          {16: (6, 4, 4), 32: (6, 4, 8), 64: (12, 8, 8), 128: (24, 16, 8)}[bits]))
    def require_paper_rs(config, manifest=None):
        effective = config.get("algorithm_effective_config") or {}
        mismatch = effective.get("rs_parameter_policy") != "paper"
        mismatch |= any(effective.get(key) != value for key, value in expected_rs.items())
        for key, value in {"rs_min_code_rate": 0.6, "rs_min_recovery_rate": 0.15,
                           "rs_max_symbol_bits": 8}.items():
            if key in effective and effective[key] != value:
                mismatch = True
        if manifest is not None:
            mismatch |= manifest.get("rs_parameter_policy") != "paper"
            mismatch |= manifest.get("rs_parameters") != expected_rs
        if mismatch:
            raise ValueError(f"Incompatible or missing paper RS policy/parameters in {manifest_path}. "
                             "Choose a new OUTPUT_ROOT; existing results will not be overwritten.")
        return {key: effective[key] for key in expected_rs}

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("rs_parameter_policy") != "paper":
            raise ValueError(f"Old or incompatible clean manifest {manifest_path}: paper RS policy is required. "
                             "Choose a new OUTPUT_ROOT; existing results will not be overwritten.")
        for key, expected in {"algorithm": "SegmentWM", "dataset": dataset, "bits": bits,
                              "samples": samples, "max_new_tokens": 300, "generation_seed": 1203}.items():
            if manifest.get(key) != expected:
                raise ValueError(f"Incompatible clean manifest {manifest_path}: {key}")
        config = json.loads(Path(manifest["config_path"]).read_text())
        require_paper_rs(config, manifest)
        for key, expected in {"algorithm": "SegmentWM", "dataset": dataset,
                              "net_secret_bit_length": bits, "max_samples": samples,
                              "max_new_tokens": 300, "net_secret_seed": "1203"}.items():
            if config.get(key) != expected:
                raise ValueError(f"Incompatible saved clean config: {key}")
        csv.field_size_limit(2**31 - 1)
        with Path(manifest["records_path"]).open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != samples or not Path(manifest["summary_path"]).is_file():
            raise ValueError(f"Incomplete clean source: {manifest_path}")
        if any(row.get("error") for row in rows):
            raise ValueError(f"Clean source contains errors: {manifest_path}")
        print(f"[reuse] {manifest['records_path']}", flush=True)
        raise SystemExit(0)

    from transformers import set_seed
    from evaluation.tools import multibit_eval_core as core
    from evaluation.examples.assess_detectability import assess_detectability

    set_seed(1203)
    sampling = {}
    original_builder = core.build_transformers_config
    def capture_sampling(*args, **kwargs):
        config = original_builder(*args, **kwargs)
        sampling["model_generation_config"] = config.model.generation_config.to_dict()
        sampling["gen_kwargs"] = dict(config.gen_kwargs)
        return config
    core.build_transformers_config = capture_sampling
    result = assess_detectability(
        algorithm_name="SegmentWM", dataset=dataset,
        model_path="models/Llama-3.1-8B" if dataset == "c4" else "models/Qwen2.5-7B-Instruct",
        data_path="dataset/c4/processed_c4.json" if dataset == "c4" else "dataset/cnn_dailymail/test-00000-of-00001.jsonl",
        max_samples=samples, max_new_tokens=300, run_device="cuda",
        prompt_truncate_mode="token", net_secret_bit_length=bits,
        net_secret_seed="1203", detection_mode="verification", output_root=root,
        show_progress=True,
    )
    config = json.loads(Path(result.config_path).read_text())
    actual_rs = require_paper_rs(config)
    csv.field_size_limit(2**31 - 1)
    with Path(result.records_path).open(newline="", encoding="utf-8-sig") as handle:
        if sum(1 for _ in csv.DictReader(handle)) != samples:
            raise ValueError("Clean source did not produce the expected sample count")
    manifest = {
        "algorithm": "SegmentWM", "dataset": dataset, "bits": bits, "samples": samples,
        "rs_parameter_policy": "paper", "rs_parameters": actual_rs,
        "max_new_tokens": 300, "net_secret_seed": "1203", "generation_seed": 1203,
        "run_dir": str(Path(result.run_dir).resolve()),
        "records_path": str(Path(result.records_path).resolve()),
        "config_path": str(Path(result.config_path).resolve()),
        "summary_path": str(Path(result.summary_path).resolve()),
        **sampling,
    }
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(manifest_path)
    print(f"[manifest] {manifest_path}", flush=True)


def source_path(args):
    p = Path(args[0])
    dataset, bits, samples = args[1], int(args[2]), int(args[3])
    if not p.is_file():
        raise SystemExit(f"Missing {p}; run STAGE=clean first")
    m = json.loads(p.read_text())
    if m.get("rs_parameter_policy") != "paper":
        raise SystemExit(f"Old or incompatible clean manifest {p}: paper RS policy is required. "
                         "Choose a new OUTPUT_ROOT; existing results will not be overwritten.")
    expected_rs = dict(zip(("gf_segments_num", "segments_num", "segment_bit"),
                          {16: (6, 4, 4), 32: (6, 4, 8), 64: (12, 8, 8), 128: (24, 16, 8)}[bits]))
    config = json.loads(Path(m["config_path"]).read_text())
    effective = config.get("algorithm_effective_config") or {}
    incompatible = m.get("rs_parameters") != expected_rs or effective.get("rs_parameter_policy") != "paper"
    incompatible |= any(effective.get(key) != value for key, value in expected_rs.items())
    for key, value in {"rs_min_code_rate": 0.6, "rs_min_recovery_rate": 0.15,
                       "rs_max_symbol_bits": 8}.items():
        if key in effective and effective[key] != value:
            incompatible = True
    for key, value in {"algorithm": "SegmentWM", "dataset": dataset, "bits": bits,
                       "samples": samples, "max_new_tokens": 300, "generation_seed": 1203}.items():
        incompatible |= m.get(key) != value
    for key, value in {"algorithm": "SegmentWM", "dataset": dataset, "net_secret_bit_length": bits,
                       "max_samples": samples, "max_new_tokens": 300, "net_secret_seed": "1203"}.items():
        incompatible |= config.get(key) != value
    if incompatible:
        raise SystemExit(f"Incompatible paper RS source selected by {p}. "
                         "Choose a new OUTPUT_ROOT; existing results will not be overwritten.")
    csv.field_size_limit(2**31 - 1)
    with Path(m["records_path"]).open(newline="", encoding="utf-8-sig") as f:
        if sum(1 for _ in csv.DictReader(f)) != samples:
            raise SystemExit(f"Incomplete clean records selected by {p}")
    print(m["records_path"])


def summarize(args):
    root = Path(args[0])
    rows = []
    def add(stage, job, path):
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows.extend({"stage": stage, "job": job, "source_summary": str(path), **r} for r in csv.DictReader(f))
    for manifest in sorted(root.glob("clean_detectability/jobs/*/clean_run.json")):
        selected = json.loads(manifest.read_text())
        add("clean", manifest.parent.name, Path(selected["summary_path"]))
    for path in sorted(root.glob("robustness_from_clean/SegmentWM_*bit/*/*/rate_*/summary_metrics.csv")):
        stage = "clean_replay" if path.parents[1].name == "no_attack" else "robust"
        add(stage, str(path.parent.relative_to(root / "robustness_from_clean")), path)
    for job in sorted(root.glob("text_quality/jobs/*")):
        candidates = list(job.glob("quality_from_records/*/summary_metrics.csv"))
        if candidates:
            add("quality", job.name, max(candidates, key=lambda p: p.stat().st_mtime_ns))
    if not rows:
        print(f"No completed summaries under {root}")
        raise SystemExit(0)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[summary] {root / 'summary.csv'} ({len(rows)} rows)")
    print("[clean recovery] Use stage=clean_replay for the same exact-prefix handling as edited recovery.")


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    handlers = {"generate": generate, "source_path": source_path, "summarize": summarize}
    handlers[command](arguments)
