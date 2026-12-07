"""Reuse paper generations for truncation, contiguous deletion, and insertion.
Preparation uses only the standard library; decoding reuses the existing worker.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


COUNTS = {'c4': 500, 'cnn_dailymail': 200}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def delete_words(text, attack, rate, seed, sample_id):
    """Delete floor(rate * N) consecutive whitespace-delimited words.
    Preserve every character outside the deleted interval. Seed is per sample,
    not stream order; the attack never reads the key, payload, or detector.
    """
    if attack not in ('none', 'prefix_truncate', 'contiguous_delete'):
        raise ValueError(attack)
    if not 0 <= rate <= 1:
        raise ValueError('Rate must be in [0,1]')
    words = list(re.finditer(r'\S+', text))
    count = 0 if attack == 'none' else math.floor(len(words) * rate + 1e-12)
    start = 0
    if count and attack == 'contiguous_delete':
        key = hashlib.sha256(f'{seed}|{sample_id}|{rate:.8f}'.encode()).digest()
        start = random.Random(int.from_bytes(key, 'big')).randrange(len(words)-count+1)
    lo = (0 if attack == 'prefix_truncate' else words[start].start()) if count else 0
    hi = (words[start+count].start() if start+count < len(words) else len(text)) if count else 0
    return text[:lo] + text[hi:], dict(original_words=len(words), deleted_words=count,
        start_word=start, deleted_char_start=lo, deleted_char_end=hi,
        realized_word_rate=count / len(words) if words else 0)



def wordnet_vocabulary(folder):
    """Read single-word lemmas from the same local WordNet used for synonyms.
    Exclude multiword lemmas, punctuation, and numbers for an exact word budget.
    """
    vocabulary, hashes = set(), {}
    for part in ('noun', 'verb', 'adj', 'adv'):
        path = folder / ('index.' + part)
        hashes[path.name] = digest(path)
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line or line[0].isspace():
                continue
            lemma = line.split()[0]
            if re.fullmatch(r'[A-Za-z]+', lemma):
                vocabulary.add(lemma.lower())
    if not vocabulary:
        raise ValueError('No single-word WordNet lemmas found')
    return sorted(vocabulary), hashes


def insert_words(text, rate, seed, sample_id, vocabulary):
    if not 0 <= rate <= 1 or not vocabulary:
        raise ValueError('Invalid rate or empty vocabulary')
    words = list(re.finditer(r'\S+', text))
    count = math.floor(len(words) * rate + 1e-12)
    key = hashlib.sha256(f'insert|{seed}|{sample_id}|{rate:.8f}'.encode()).digest()
    rng = random.Random(int.from_bytes(key, 'big'))
    boundary = rng.randrange(len(words)+1) if count else 0
    offset = words[boundary].start() if boundary < len(words) else len(text)
    chosen = [rng.choice(vocabulary) for _ in range(count)]
    addition = ' '.join(chosen)
    if addition:
        if offset and not text[offset-1].isspace():
            addition = ' ' + addition
        if offset < len(text) and not text[offset].isspace():
            addition += ' '
    return text[:offset] + addition + text[offset:], dict(
        original_words=len(words), inserted_words=count, insertion_word_boundary=boundary,
        insertion_char_offset=offset, inserted_text=addition,
        realized_word_rate=count / len(words) if words else 0)


def load_source(path, dataset, limit):
    if path.suffix == '.csv' and path.with_suffix('.jsonl').exists():
        path = path.with_suffix('.jsonl')
    cfg = json.loads(path.with_name('config.json').read_text())
    eff = cfg['algorithm_effective_config']
    expected = {'algorithm': 'tracer', 'dataset': dataset,
                'net_secret_bit_length': 16, 'max_new_tokens': 300}
    for key, value in expected.items():
        observed = cfg.get(key)
        if observed != value:
            raise ValueError(f'{path}: expected {key}={value}')
    for key, value in {'ecc_codeword_symbols': 8, 'block_replicas': 2,
                       'ecc_payload_symbols': 2}.items():
        if eff.get(key) != value:
            raise ValueError(f'{path}: expected {key}={value}')
    if eff.get('use_cached_ids_for_clean_detect', False):
        raise ValueError('Source enables cached token IDs; text-only extraction required')
    csv.field_size_limit(2**31-1)
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = [json.loads(x) for x in f if x.strip()] if path.suffix == '.jsonl' else list(csv.DictReader(f, escapechar='\\'))
    if len(rows) != COUNTS[dataset]:
        raise ValueError(f'{dataset}: expected {COUNTS[dataset]} sources, found {len(rows)}')
    if len({int(x['sample_id']) for x in rows}) != len(rows):
        raise ValueError('Duplicate source IDs')
    rows = rows[:limit] if limit else rows
    for x in rows:
        if not x['watermarked_text'].startswith(x['prompt']):
            raise ValueError(f"Prompt mismatch: {dataset}/{x['sample_id']}")
        bits = x['embedded_bits']
        if not isinstance(bits, str) or len(bits) != 16 or set(bits)-{'0', '1'}:
            raise ValueError('Expected a 16-bit string payload')
    return path, cfg, rows


def rate_label(rate):
    return f'{rate:.2f}'.replace('.', 'p')


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), escapechar='\\')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def summarize(root, tasks):
    tasks = [dict(t, jobs=[j for j in t['jobs'] if j[0] != 'none']) for t in tasks]
    rows, missing = [], []
    for task in tasks:
        for attack, rate in task['jobs']:
            folder = root/'results'/task['label']/task['dataset']/('no_attack' if attack == 'none' else attack)/f'rate_{rate_label(rate)}'
            p = folder/'summary_metrics.csv'
            if not (folder/'.done').exists() or not p.exists():
                missing.append(str(folder)); continue
            with p.open(newline='') as f:
                r = next(csv.DictReader(f))
            if int(r['error_count']) or int(r['num_samples']) != task['samples']:
                missing.append(str(folder) + ' (errors/count mismatch)'); continue
            rows.append(dict(dataset=task['dataset'], attack=attack, rate=rate, seed=task['seed'],
                samples=r['num_samples'], exact_recovery=r['verification_exact_recovery'],
                blind_exact_recovery=r['blind_exact_recovery'] if attack != 'none' else '',
                wrong_identifier_rate=r['blind_accepted_wrong_rate'] if attack != 'none' else '',
                decode_time_sec=r.get('verification_decode_time_sec', '')))
    if rows:
        write_csv(root/'reports/results.csv', rows)
    report = ['# Synchronization edit results', '',
        'Rates are fractions, not percentages. Wrong-identifier acceptance is measured on attacked watermarked texts, not FPR.', '',
        '| Dataset | Attack | Rate | Seed | N | Exact | Blind exact | Wrong ID | Decode time (s) |',
        '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        report.append('| ' + ' | '.join(str(v) for v in r.values()) + ' |')
    report += ['', f'Completed: {len(rows)}/{sum(len(t["jobs"]) for t in tasks)} cells. Missing/error cells: {len(missing)}.']
    (root/'reports').mkdir(exist_ok=True)
    (root/'reports/report.md').write_text('\n'.join(report)+'\n')
    save_json(root/'reports/completion.json', dict(completed=len(rows), missing=missing))
    return not missing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=next((x for x in Path(__file__).resolve().parents if (x/'evaluation/experiments/examples').is_dir()), Path.cwd()))
    p.add_argument('--run-root', type=Path, default=Path('evaluation/results/tracer/sync-edits'))
    p.add_argument('--source-c4', type=Path, help='C4 clean records from the 16-bit n=8, R=2 layout')
    p.add_argument('--source-cnn', type=Path, help='CNN/DailyMail clean records from the same layout')
    attacks = ('prefix_truncate', 'contiguous_delete', 'contiguous_insert')
    p.add_argument('--attacks', nargs='+', choices=attacks, default=attacks)
    p.add_argument('--wordnet-dir', type=Path, help='Local WordNet corpus with index.noun/verb/adj/adv')
    p.add_argument('--rates', nargs='+', type=float, default=[.05, .10, .15])
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int, help='Smoke test only; use a separate run root')
    p.add_argument('--search-radius', type=int, default=24)
    p.add_argument('--fallback-radius', type=int, default=96)
    p.add_argument('--dry-run', action='store_true', help='Validate/freeze inputs and edits; no ML imports or decoding')
    p.add_argument('--summarize-only', action='store_true')
    args = p.parse_args()
    if (args.workers < 1 or args.limit is not None and args.limit < 1 or
        any(not 0 < r < 1 for r in args.rates) or
        len({rate_label(r) for r in args.rates}) != len(args.rates) or
        any(abs(r-round(r,2)) > 1e-9 for r in args.rates) or
        len(set(args.attacks)) != len(args.attacks) or len(set(args.seeds)) != len(args.seeds) or min(args.search_radius,args.fallback_radius)<0):
        p.error('Invalid workers, limit, rates, seeds, or radii; rates must have at most two decimals')
    source_paths = {'c4': args.source_c4, 'cnn_dailymail': args.source_cnn}
    if not args.summarize_only and not all(source_paths.values()):
        p.error('Provide --source-c4 and --source-cnn for a new run')
    repo = args.repo.resolve()
    root = args.run_root if args.run_root.is_absolute() else repo/args.run_root
    root.mkdir(parents=True, exist_ok=True)
    # Prevent concurrent launchers from mixing frozen inputs/checkpoints.
    import fcntl
    lock = (root/'.launcher.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = root/'manifest.json'
    if args.summarize_only:
        return 0 if summarize(root, json.loads(manifest_path.read_text())['tasks']) else 1
    worker = repo/'evaluation/experiments/examples/assess_robustness_from_clean_records.py'
    loaded, sources, tasks = {}, {}, []
    vocabulary, vocab_info = [], None
    if 'contiguous_insert' in args.attacks:
        folder = args.wordnet_dir or repo/'dataset/nltk_data/corpora/wordnet'
        if not folder.is_absolute():
            folder = repo/folder
        vocabulary, hashes = wordnet_vocabulary(folder)
        vocab_info = dict(source=str(folder), index_sha256=hashes, size=len(vocabulary),
            vocabulary_sha256=hashlib.sha256(('\n'.join(vocabulary)+'\n').encode()).hexdigest(),
            sampling='uniform with replacement over sorted unique lowercase ASCII alphabetic lemmas')
    for ds, source in source_paths.items():
        if not source.is_absolute():
            source = repo/source
        path, cfg, records = load_source(source, ds, args.limit)
        loaded[ds] = (cfg, records)
        sources[ds] = dict(path=str(path), sha256=digest(path), config_sha256=digest(path.with_name('config.json')))
        specs = [(attack, seed) for attack in args.attacks for seed in ([0] if attack == 'prefix_truncate' else args.seeds)]
        for attack, seed in specs:
            tasks.append(dict(dataset=ds, label=f'{attack}_seed{seed}', seed=seed, samples=len(records),
                jobs=[(attack,r) for r in ([0.] if attack == 'none' else args.rates)]))
    code_files = [worker, repo/'evaluation/experiments/tools/multibit_eval_core.py'] + sorted((repo/'watermark/tracer').glob('*.py'))
    contract = dict(version=2, script_sha256=digest(__file__), sources=sources, tasks=tasks, vocabulary=vocab_info,
        search_radius=args.search_radius, fallback_radius=args.fallback_radius,
        code_sha256={str(f.relative_to(repo)):digest(f) for f in code_files})
    # Normalize tuple/list representation before comparison.
    contract = json.loads(json.dumps(contract))
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != contract:
        raise ValueError('Inputs/config/code changed. Use a new --run-root.')
    save_json(manifest_path, contract)
    if vocabulary:
        (root/'wordnet_vocabulary.txt').write_text('\n'.join(vocabulary)+'\n')
    for ds, (cfg, records) in loaded.items():
        folder = root/'sources'/ds
        folder.mkdir(parents=True, exist_ok=True)
        save_json(folder/'config.json', cfg)
        # Freeze only original text, never the historical attacked-text column.
        (folder/'sample_records.jsonl').write_text(''.join(json.dumps({k:r[k] for k in ('sample_id','prompt','watermarked_text','embedded_bits')},ensure_ascii=False)+'\n' for r in records))
    commands = []
    for t in tasks:
        pre = root/'edited'/t['label']/t['dataset']
        for attack, rate in t['jobs']:
            edited = []
            for row in loaded[t['dataset']][1]:
                prompt = row['prompt']; original = row['watermarked_text'][len(prompt):]
                if attack == 'contiguous_insert':
                    text, meta = insert_words(original, rate, t['seed'], row['sample_id'], vocabulary)
                else:
                    text, meta = delete_words(original, attack, rate, t['seed'], row['sample_id'])
                edited.append(dict(sample_id=row['sample_id'],attack=attack,attack_ratio=rate,
                    attack_scope='completion',watermarked_text_edited=prompt+text,error='',**meta))
            name = 'no_attack' if attack == 'none' else attack
            write_csv(pre/name/f'rate_{rate_label(rate)}'/'sample_records.csv', edited)
        cmd = [sys.executable,'-u',str(worker),'--algorithm','tracer','--dataset',t['dataset'],
            '--result-label',t['label'],'--source-records',str(root/'sources'/t['dataset']/'sample_records.jsonl'),
            '--jobs',*[f'{a}:{r:.2f}' for a,r in t['jobs']], '--output-root',str(root/'results'),
            '--device','cpu','--expected-samples',str(t['samples']),'--attack-seed',str(t['seed']),
            '--attack-scope','completion','--detection-context','strip_prompt','--preedited-root',str(pre),
            '--blind-rates',*[str(r) for r in args.rates], '--ac-n','8','--ac-r','2',
            '--search-radius',str(args.search_radius),'--fallback-radius',str(args.fallback_radius)]
        commands.append((t,cmd))
    print(f'Prepared {len(tasks)} workers, {sum(len(t["jobs"]) for t in tasks)} cells at {root}', flush=True)
    if args.dry_run:
        return 0
    (root/'logs').mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
    def run(item):
        t,cmd = item
        log = root/'logs'/f'{t["dataset"]}_{t["label"]}.log'
        with log.open('a') as f:
            status = subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        print(f'{t["dataset"]}/{t["label"]}: exit={status}; {log}',flush=True)
        return status
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        statuses = list(pool.map(run, commands))
    complete = summarize(root,tasks)
    return 0 if complete and not any(statuses) else 1

if __name__ == '__main__':
    raise SystemExit(main())
