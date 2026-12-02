"""Re-score the local slot comparison from archived engine traces, receipts and arrays."""
import argparse
import csv
from collections import Counter
import itertools
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'analysis'))
from score_deliveries import read_json, reference_from_archive, score_payload, policy_trace, write_tsv

MODES = ('native', 'fixed', 'adaptive')


def peak_consumers(path, keys, expected_hits):
    with path.open(encoding='utf-8', newline='') as stream:
        entries = list(csv.DictReader(stream, delimiter='\t'))
    producers = [r for r in entries if r['name'].startswith('PRODUCE (')]
    expected_names = {f'PRODUCE ({k})' for k in keys} if expected_hits else set()
    if len(producers) != expected_hits or {r['name'] for r in producers} != expected_names or any(r['status'] != 'CACHED' for r in producers):
        raise ValueError(f'Unexpected producer cache status in {path}')
    tasks = [r for r in entries if r['name'].startswith('CONSUME (')]
    if len(tasks) != len(keys) or {r['name'] for r in tasks} != {f'CONSUME ({k})' for k in keys}:
        raise ValueError(f'Missing or duplicated consumer in {path}')
    events = []
    for task in tasks:
        start, end = int(task['start']), int(task['complete'])
        if task['status'] != 'COMPLETED' or end <= start:
            raise ValueError(f'Invalid consumer interval in {path}')
        events.extend(((start, 1), (end, -1)))
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    return peak


def score(records, inputs, output):
    refs = {p.stem: reference_from_archive(p) for p in sorted(inputs.glob('case*.tar'))}
    design = read_json(records / 'design.json')
    if len(refs) != 12 or set(refs) != set(design['inputs']) or len(design['schedule']) != 5:
        raise ValueError('Design or input manifest does not match the study')
    times, traces = {}, {}
    batches, deliveries = [], []
    previous_finish = None
    for repeat, block in enumerate(design['schedule']):
        if sorted(map(tuple, block)) != sorted(itertools.product((1, 4), MODES)):
            raise ValueError(f'Incomplete block {repeat}')
        for position, (slots, mode) in enumerate(block):
            root = records / f'slots{slots}'
            b = read_json(root / 'batches' / f'valid_{repeat}_{mode}.json')
            hits = 0 if mode == 'native' else len(refs)
            if ((b['variant'], b['mode'], b['repeat'], b['cache_hits'], b['consumer_jobs']) != ('valid', mode, repeat, hits, 12)
                    or len(b['receipts']) != 12 or {r['key'] for r in b['receipts']} != set(refs)
                    or not math.isfinite(b['wall_s']) or b['wall_s'] <= 0
                    or (previous_finish and previous_finish > b['started_utc'])):
                raise ValueError(f'Invalid or out-of-order batch in block {repeat}')
            previous_finish = b['finished_utc']
            peak = peak_consumers(root / b['trace_file'], refs, hits)
            if peak > slots:
                raise ValueError('The engine trace exceeded the configured slot count')
            counts = Counter()
            for item in b['receipts']:
                key = item['key']
                ref = refs[key]
                receipt = read_json(root / item['receipt_file'])
                if (receipt['input_key'], receipt['entity'], receipt['mode'], receipt['path']) != (key, ref.entity, mode, item['route']):
                    raise ValueError(f'Receipt and batch disagree on {key}')
                checks = score_payload(ref, read_json(root / item['invocation_file']),
                                       np.load(root / item['array_file'], allow_pickle=False), receipt['value'])
                route = receipt['path']
                audit = receipt.get('audit', {})
                cert = audit.get('certificate') or {}
                replayed = bool(audit.get('decision') == 'accept' and cert.get('valid') and cert.get('decision') == 'accept')
                if route == 'reuse' and not replayed:
                    raise ValueError('Certified reuse expected')
                if mode != 'native':
                    traces[slots, repeat, key, mode] = policy_trace(audit, route)
                counts['correct'] += checks['meets_request']
                counts['reuse'] += int(route == 'reuse' and replayed)
                deliveries.append(dict(slots=slots, repeat=repeat, policy=mode, key=key, route=route, certified=int(replayed), **checks))
            times[slots, mode, repeat] = b['wall_s']
            batches.append(dict(repeat=repeat, position=position, slots=slots, policy=mode, wall_s=b['wall_s'],
                                consumer_peak=peak, producer_hits=hits, correct=counts['correct'], certified_reuse=counts['reuse']))
    output.mkdir(parents=True, exist_ok=True)
    write_tsv(output / 'batches.tsv', batches)
    write_tsv(output / 'deliveries.tsv', deliveries)
    for slots in (1, 4):
        for mode in MODES:
            rows = [r for r in batches if (r['slots'], r['policy']) == (slots, mode)]
            values = [r['wall_s'] for r in rows]
            print(slots, mode, *(f'{t:.2f}' for t in values), 'mean',f'{mean(values):.2f}',
                  'peak', sorted({r['consumer_peak'] for r in rows}), 'correct', sum(r['correct'] for r in rows),
                  'certified reuse', sum(r['certified_reuse'] for r in rows))
    for slots in (1, 4):
        pairs = [(traces[slots, repeat, key, 'fixed'], traces[slots, repeat, key, 'adaptive']) for repeat in range(5) for key in refs]
        print('fixed/adaptive pairs at',slots,'slots:',len(pairs),'same route',sum(f['route']==a['route'] for f,a in pairs),
              'same total bytes',sum(f['total_bytes']==a['total_bytes'] for f,a in pairs))
    for mode in MODES:
        ratios = [times[4, mode, r] / times[1, mode, r] for r in range(5)]
        print('four/one',mode,'mean paired ratio',f'{mean(ratios):.4f}','four faster',sum(r<1 for r in ratios))
    for slots in (1,4):
        deltas=[times[slots,'adaptive',r]-times[slots,'fixed',r] for r in range(5)]
        print('adaptive minus fixed at',slots,'slots:',f'{mean(deltas):.3f}','adaptive faster',sum(d<0 for d in deltas))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, default=HERE/'records')
    parser.add_argument('--inputs', type=Path, default=HERE.parent/'experiment/inputs')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    score(args.records, args.inputs, args.out)
