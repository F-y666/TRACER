"""C4 configurable watermark strength: parallel 64/128-bit generation, then shared two-GPU PPL."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
CASES = (64, 128)
DELTA = 10.0
DEFAULT_ROOT = 'evaluation/results/segment/strength_c4_delta10_20261107'
ATTACKS = ('word_delete', 'word_add', 'synonym_replace', 'copy_paste')


def budget_for(args, bits):
    return getattr(args, f'budget_{bits}', 300)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def first_row(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return next(csv.DictReader(f))


def job(root, bits, delta=DELTA):
    return root / 'clean_detectability' / f'c4_{bits}bit_delta{delta:g}'


def validate_source(manifest, bits, args):
    c = read(manifest['config_path'])
    expected = dict(algorithm='SegmentWM', dataset='c4', net_secret_bit_length=bits,
                    max_new_tokens=budget_for(args, bits), max_samples=args.samples, net_secret_seed='1203',
                    model_path=args.model, data_path=args.data)
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Incompatible generation config: {manifest["config_path"]}')
    start=getattr(args,'sample_start',0)
    if c.get('sample_start',0)!=start:
        raise ValueError('Generation sample_start differs from the requested dataset window')
    e = c.get('algorithm_effective_config', {})
    effective = dict(delta=getattr(args, 'delta', DELTA), gamma=0.5, rs_parameter_policy='paper',
                     segments_num=bits//8, gf_segments_num={64:12,128:24}[bits], segment_bit=8)
    if any(e.get(k) != v for k, v in effective.items()):
        raise ValueError(f'Unexpected delta/RS parameters: {e}')
    records = Path(manifest['records_path'])
    # JSONL records are separated by physical newlines, not Unicode NEL/LS/PS
    # characters that may legitimately occur inside a generated JSON string.
    with records.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if len(rows) != args.samples or {int(r['sample_id']) for r in rows} != set(range(start,start+args.samples)):
        raise ValueError(f'Incomplete or duplicate generation records: {records}')
    if any(r.get('error') or not r.get('watermarked_text') or not r.get('unwatermarked_text') for r in rows):
        raise ValueError(f'Failed/empty generation records: {records}')
    if any(len(str(r.get('embedded_bits', ''))) != bits for r in rows):
        raise ValueError(f'Incorrect payload length: {records}')
    if manifest['sha256'] != hashlib.sha256(records.read_bytes()).hexdigest():
        raise ValueError(f'Generation records changed: {records}')
    return records


def existing_source(args, bits):
    """Recover a missing manifest after generation, without generating text."""
    folder = job(args.root, bits, getattr(args, 'delta', DELTA))
    manifest_path = folder/'clean_run.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
    else:
        candidates = sorted(folder.glob('detectability/*/sample_records.jsonl'))
        if len(candidates) != 1:
            raise ValueError(f'Expected exactly one existing {bits}-bit generation, found {len(candidates)}')
        records = candidates[0].resolve()
        manifest = dict(config_path=str(records.with_name('config.json')),
                        records_path=str(records),
                        summary_path=str(records.with_name('summary_metrics.csv')),
                        generation_seed=1203,
                        sha256=hashlib.sha256(records.read_bytes()).hexdigest())
    validate_source(manifest, bits, args)
    summary = first_row(manifest['summary_path'])
    if int(summary['samples']) != args.samples:
        raise ValueError('Incomplete generation summary')
    return manifest


def replay_command(root, bits, records, args):
    jobs = ['none:0'] + [f'{a}:{r:.2f}' for a in ATTACKS for r in getattr(args, 'attack_rates', [])]
    return [sys.executable, '-u', str(REPO/'evaluation/experiments/examples/assess_robustness_from_clean_records.py'),
            '--algorithm','SegmentWM','--dataset','c4','--result-label',f'SegmentWM_{bits}bit_delta{getattr(args, "delta", DELTA):g}',
            '--source-records',str(records),'--expected-samples',str(args.samples),
            '--jobs',*jobs,'--attack-seed','42','--attack-scope','completion','--detection-context','strip_prompt',
            '--no-blind','--device','cuda','--output-root',str(root/'clean_replay')]


def clean_worker(args):
    bits = args.bits
    folder = job(args.root, bits, getattr(args, 'delta', DELTA))
    manifest_path = folder/'clean_run.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        records = validate_source(manifest, bits, args)
        print(f'[reuse clean] {records}', flush=True)
    else:
        from transformers import set_seed
        from evaluation.examples.assess_detectability import assess_detectability
        set_seed(1203)
        result = assess_detectability('SegmentWM', dataset='c4', model_path=args.model,
            data_path=args.data, max_samples=args.samples, sample_start=getattr(args,'sample_start',0),
            max_new_tokens=budget_for(args, bits),
            run_device='cuda', delta=getattr(args, 'delta', DELTA), prompt_truncate_mode='token',
            net_secret_bit_length=bits, net_secret_seed='1203', detection_mode='verification',
            output_root=str(folder), show_progress=True)
        records = Path(result.records_path).with_suffix('.jsonl').resolve()
        manifest = dict(config_path=str(Path(result.config_path).resolve()),
                        records_path=str(records), summary_path=str(Path(result.summary_path).resolve()),
                        generation_seed=1203, sha256=hashlib.sha256(records.read_bytes()).hexdigest())
        validate_source(manifest, bits, args)
        save(manifest_path, manifest)
    # Release allocator-held model memory before a separate replay process uses this GPU.
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    # Exact saved-prefix handling, matching the existing baseline replay protocol.
    subprocess.run(replay_command(args.root, bits, records, args), check=True)
    # The shared replay writer historically labels every attack as pure/local.
    # These jobs intentionally retain SegmentWM's split/join attack protocol.
    for config_path in (args.root/'clean_replay'/f'SegmentWM_{bits}bit_delta{getattr(args, "delta", DELTA):g}'/'c4').glob('*/*/config.json'):
        config = read(config_path)
        config['attack_implementation'] = ('none' if config['attack']=='none' else 'legacy non-pure split/join')
        save(config_path, config)


def quality_worker(args):
    # Import lazily: planning and scheduling do not load any models.
    from evaluation.tools import standalone_ppl as scoring
    import torch
    cached = None
    def build_once(**kwargs):
        nonlocal cached
        if cached is None:
            cached = scoring.build_analyzers(**kwargs)
            mapping = cached['ppl'].model.hf_device_map
            print(f'[Qwen PPL device map] {mapping}', flush=True)
            gpu_devices = {str(v).removeprefix('cuda:') for v in mapping.values()}
            if not {'0', '1'}.issubset(gpu_devices):
                raise RuntimeError('Qwen PPL model was not placed across both visible GPUs')
        return cached
    scoring.shared._build_analyzers = build_once
    for bits in getattr(args, 'payloads', CASES):
        manifest = read(job(args.root,bits,getattr(args, 'delta', DELTA))/'clean_run.json')
        records = validate_source(manifest,bits,args)
        dest = args.root/'text_quality'/f'c4_{bits}bit_delta{getattr(args, "delta", DELTA):g}'
        done = dest/'quality_run.json'
        if done.exists():
            previous = read(done)
            if previous['source_sha256'] != manifest['sha256'] or previous['ppl_model'] != args.ppl_model:
                raise ValueError('Quality provenance changed; use a new output root')
            summary = first_row(previous['summary_path'])
            if int(summary['samples']) != args.samples:
                raise ValueError('Incomplete quality summary')
            print(f'[reuse quality] {previous["summary_path"]}', flush=True)
            continue
        with torch.inference_mode():
            result = scoring.shared.assess_quality_from_records(input_path=str(records),
                metrics='ppl,log_diversity', output_root=str(dest), use_edited_text=False,
                strip_prompt='auto', max_records=args.samples, ppl_model_path=args.ppl_model,
                run_device='cuda', show_progress=True)
        if int(result['summary']['samples']) != args.samples:
            raise ValueError('Incomplete quality evaluation')
        save(done, dict(summary_path=str(Path(result['summary_path']).resolve()),
                        source_sha256=manifest['sha256'], ppl_model=args.ppl_model))


def summarize(root, allow_generation=False, delta=DELTA, payloads=CASES):
    rows=[]
    for bits in payloads:
        replay_path = root/'clean_replay'/f'SegmentWM_{bits}bit_delta{delta:g}'/'c4/no_attack/rate_0p00/summary_metrics.csv'
        manifest = read(job(root,bits,delta)/'clean_run.json') if allow_generation else None
        clean_source = 'clean_replay'
        if replay_path.exists() or not allow_generation:
            clean = first_row(replay_path)
        else:
            generated = first_row(manifest['summary_path'])
            clean = dict(num_samples=generated['samples'],
                         verification_exact_recovery=generated['wm_payload_match_rate'],
                         verification_bit_accuracy=generated['wm_payload_bit_accuracy'])
            clean_source = 'generation_detection'
        quality = first_row(read(root/'text_quality'/f'c4_{bits}bit_delta{delta:g}'/'quality_run.json')['summary_path'])
        saved_manifest = read(job(root,bits,delta)/'clean_run.json')
        saved_budget = read(saved_manifest['config_path'])['max_new_tokens']
        rows.append(dict(bits=bits, delta=delta, budget=saved_budget, samples=clean['num_samples'],
            clean_exact_recovery=clean['verification_exact_recovery'], clean_metric_source=clean_source,
            clean_bit_accuracy=clean['verification_bit_accuracy'],
            **{k:quality[k] for k in ('watermarked_ppl_mean','unwatermarked_ppl_mean',
                'delta_ppl_mean','delta_ppl_median','watermarked_log_diversity_mean')}))
    with (root/'summary.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f'[Summary] {root / "summary.csv"}', flush=True)
    for row in rows:print(json.dumps(row),flush=True)


def invoke(command, visible, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=visible, MARKLLM_SEGMENTWM_RS_POLICY='paper',
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    print(f'[Start GPUs={visible}] {log}',flush=True)
    with log.open('a') as f:
        subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f'[Done] {log}',flush=True)


def summarize_robustness(args):
    cells=[]; aggregates=[]
    rates=getattr(args, 'attack_rates', [])
    delta=getattr(args, 'delta', DELTA)
    for bits in getattr(args, 'payloads', CASES):
        group=[]
        for attack,rate in [('none',0.)]+[(a,r) for a in ATTACKS for r in rates]:
            folder=args.root/'clean_replay'/f'SegmentWM_{bits}bit_delta{delta:g}'/'c4'/('no_attack' if attack=='none' else attack)/f'rate_{rate:.2f}'.replace('.','p')
            row=first_row(folder/'summary_metrics.csv')
            if int(row['num_samples'])!=args.samples or int(row['error_count']):
                raise ValueError(f'Incomplete/failed robustness cell: {folder}')
            cell=dict(bits=bits,delta=delta,budget=budget_for(args,bits),samples=args.samples,
                attack=attack,rate=rate,exact_recovery=float(row['verification_exact_recovery']),
                bit_accuracy=float(row['verification_bit_accuracy']),error_count=0)
            cells.append(cell);group.append(cell)
        edited=[r for r in group if r['attack']!='none']
        aggregates.append(dict(bits=bits,delta=delta,budget=budget_for(args,bits),samples=args.samples,
            clean_exact=group[0]['exact_recovery'],
            edited_mean=sum(r['exact_recovery'] for r in edited)/len(edited) if edited else None,
            by_rate={str(rate):sum(r['exact_recovery'] for r in edited if r['rate']==rate)/4 for rate in rates}))
    with (args.root/'robustness_summary.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(cells[0]));writer.writeheader();writer.writerows(cells)
    save(args.root/'robustness_summary.json',dict(complete=True,cells=len(cells),aggregates=aggregates,
        attack_scope='completion',detection_context='strip_prompt',attack_implementation='legacy non-pure split/join'))
    print(json.dumps(aggregates,indent=2),flush=True)


def schedule(args):
    delta = getattr(args, 'delta', DELTA)
    payloads = getattr(args, 'payloads', CASES)
    common=[sys.executable,'-u',str(Path(__file__).resolve()),'--root',str(args.root),
            '--samples',str(args.samples),'--model',args.model,'--data',args.data,
            '--ppl-model',args.ppl_model,'--delta',str(delta)]
    common+=['--budget-64',str(budget_for(args,64)),'--budget-128',str(budget_for(args,128))]
    common+=['--sample-start',str(getattr(args,'sample_start',0))]
    common+=['--payloads',*[str(bits) for bits in payloads]]
    if getattr(args,'attack_rates',[]):
        common+=['--attack-rates',*[str(r) for r in args.attack_rates]]
    skip_quality=getattr(args,'skip_quality',False)
    jobs=[(common+['--worker','clean','--bits',str(bits)],gpu,args.root/'logs'/f'generate_{bits}bit_delta{delta:g}.log')
          for bits,gpu in zip(payloads,args.gpus)]
    quality=(common+['--worker','quality'],','.join(args.gpus),args.root/'logs/quality_qwen14b.log')
    if getattr(args, 'quality_only', False):
        # This recovery route keeps the original generation plan unchanged.
        # It never enters clean_worker, including when a source is missing.
        if args.dry_run:
            for bits in payloads:
                manifest = existing_source(args, bits)
                print(f'[validated existing {bits}-bit] {manifest["records_path"]}')
            cmd,gpu,log = quality
            print(f'CUDA_VISIBLE_DEVICES={gpu} {shlex.join(cmd)}\n  log: {log}')
            return
        with (args.root/'.run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            manifests = {bits: existing_source(args, bits) for bits in payloads}
            if not Path(args.ppl_model).exists():
                raise FileNotFoundError(args.ppl_model)
            for bits, manifest in manifests.items():
                path = job(args.root,bits,getattr(args, 'delta', DELTA))/'clean_run.json'
                if not path.exists():
                    save(path,manifest)
            save(args.root/'quality_only_plan.json', dict(
                mode='quality_only', delta=delta, ppl_model=args.ppl_model,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source_sha256={bits:m['sha256'] for bits,m in manifests.items()}))
            invoke(*quality)
            summarize(args.root, allow_generation=True, delta=delta, payloads=payloads)
        return
    if args.dry_run:
        for cmd,gpu,log in jobs+([] if skip_quality else [quality]):
            print(f'CUDA_VISIBLE_DEVICES={gpu} {shlex.join(cmd)}\n  log: {log}')
        print('Generation and replay finish before quality scoring.' if not skip_quality else 'Generation and replay only.')
        return
    for p in (args.model,args.data)+(() if skip_quality else (args.ppl_model,)):
        if not Path(p).exists():raise FileNotFoundError(p)
    args.root.mkdir(parents=True,exist_ok=True)
    with (args.root/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tracked=[Path(__file__),REPO/'config/SegmentWM.json',REPO/'watermark/segmentwm/segmentwm.py',
                 REPO/'evaluation/experiments/tools/multibit_eval_core.py',REPO/'evaluation/experiments/examples/assess_detectability.py',
                 REPO/'evaluation/experiments/examples/assess_robustness_from_clean_records.py',
                 REPO/'evaluation/experiments/examples/assess_quality_from_records.py',
                 REPO/'evaluation/experiments/tools/standalone_ppl.py']
        plan=dict(bits=payloads,delta=delta,budgets={b:budget_for(args,b) for b in payloads},samples=args.samples,model=args.model,
                  sample_start=getattr(args,'sample_start',0),
                  attack_rates=getattr(args,'attack_rates',[]),skip_quality=skip_quality,
                  data=args.data,ppl_model=args.ppl_model,seed=1203,
                  hashes={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked})
        plan=json.loads(json.dumps(plan))
        pp=args.root/'plan.json'
        if pp.exists() and read(pp)!=plan:raise ValueError('Plan/code changed; use a new OUTPUT_ROOT')
        save(pp,plan)
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks=[pool.submit(invoke,*j) for j in jobs]
            for task in tasks:task.result()
        if getattr(args,'attack_rates',[]) or skip_quality:
            summarize_robustness(args)
        if not skip_quality:
            invoke(*quality)
            summarize(args.root, delta=delta, payloads=payloads)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=None)
    p.add_argument('--delta',type=float,choices=[10.0,14.0],default=DELTA)
    p.add_argument('--gpus',nargs='+',default=['0','1'])
    p.add_argument('--payloads',type=int,nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--samples',type=int,default=500)
    p.add_argument('--sample-start',type=int,default=0)
    p.add_argument('--budget-64',type=int,default=300)
    p.add_argument('--budget-128',type=int,default=300)
    p.add_argument('--attack-rates',type=float,nargs='+',choices=[.05,.10,.15],default=[])
    p.add_argument('--skip-quality',action='store_true',help='Generate and replay only; no Qwen PPL job')
    p.add_argument('--model',default='models/Llama-3.1-8B')
    p.add_argument('--data',default='dataset/c4/processed_c4.json')
    p.add_argument('--ppl-model',default='models/Qwen2.5-14B')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--quality-only',action='store_true',
                   help='Validate/reuse existing generations and run two-GPU quality only')
    p.add_argument('--worker',choices=['clean','quality'])
    p.add_argument('--bits',type=int,choices=CASES)
    args=p.parse_args()
    if args.sample_start<0:p.error('--sample-start must be nonnegative')
    args.attack_rates=sorted(set(args.attack_rates))
    if min(args.budget_64,args.budget_128)<=0:p.error('Token budgets must be positive')
    if args.quality_only and args.skip_quality:p.error('--quality-only conflicts with --skip-quality')
    os.chdir(REPO)
    if args.root is None:
        args.root = Path(f'evaluation/results/tracer/quality-comparison/segmentwm_delta{args.delta:g}_t{args.budget_128}')
    args.root=args.root.resolve()
    if args.quality_only and args.worker:
        p.error('--quality-only cannot be combined with --worker')
    if args.samples <= 0 or len(set(args.payloads)) != len(args.payloads):
        p.error('Require a positive sample count and distinct payload lengths')
    gpu_count = len(args.payloads) if args.skip_quality else 2
    if len(set(args.gpus)) != len(args.gpus) or len(args.gpus) < gpu_count or len(args.gpus) > 2:
        p.error(f'Provide {gpu_count} to 2 distinct GPU IDs')
    if args.worker=='clean':
        if args.bits is None:raise ValueError('--bits is required for generation')
        clean_worker(args)
    elif args.worker=='quality':quality_worker(args)
    else:schedule(args)

if __name__=='__main__':main()
