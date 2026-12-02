"""Post hoc matched audit timings; production selectors and contracts stay unchanged.

Cold is an empty application cache, not an OS cache flush. Preloading inputs and
artifacts is excluded from audit latency and recorded separately. Independent
certificate replay always rereads its evidence. Run serially, not concurrently
with builds or other benchmarks. A zero/negative adaptive gain is a valid result.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
import platform
import random
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from sciready_cf.active import runner
from sciready_cf.active.actions import Executor
from sciready_cf.active.contracts import compile_contract
from sciready_cf.active.io import contained

BASE = ROOT / 'data/active/main'
DEFAULT_OUT = ROOT / 'runs/active/contract-boundary-20261114/matched-paths-v2'
SEED = 20261114
GRIDS = (('unit', 3), ('cost', 4))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def read_tsv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def freeze(out):
    pairs = {r['key']: r for r in read_tsv(ROOT/'paper/supplementary-data/core-stopping-pairs.tsv')
             if r['condition'] == 'reselected' and (r['metric'], int(r['budget_index'])) in GRIDS}
    differing = [{k.split('|')[0] for k, r in pairs.items()
                  if (r['metric'], int(r['budget_index'])) == grid
                  and int(r['actions']) > int(r['cav_actions'])} for grid in GRIDS]
    assert differing[0] == differing[1] and len(differing[0]) == 118
    sources = {pairs[f'{tid}|unit|3']['source'] for tid in differing[0]}
    controls = sorted({k.split('|')[0] for k, r in pairs.items() if r['source'] in sources}
                      - differing[0])
    controls = [tid for tid in controls if all(
        pairs[f'{tid}|{metric}|{b}']['actions'] == pairs[f'{tid}|{metric}|{b}']['cav_actions']
        for metric, b in GRIDS)]
    # Equal action counts do not imply equal paths. Select controls from actual
    # archived trajectories before observing any new timing measurements.
    candidates=set(controls)
    fixed_paths,adaptive_paths={},{}
    with (ROOT/'runs/active/fgcs-fair-stopping-20261113/budget-parallel/episodes.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            r=json.loads(line)
            if r['condition']=='reselected' and r['task_id'] in candidates and (r['metric'],r['budget_index']) in GRIDS:
                fixed_paths[r['task_id'],r['metric']]=[o['action'] for o in r['certificate']['observations']]
    for metric,name in [('unit','main.jsonl'),('cost','cost-budget.jsonl')]:
        budget_index=dict(GRIDS)[metric]
        with (ROOT/'runs/active/formal-20261023'/name).open('rb') as stream:
            for line in stream:
                if b'"CAV-Plan"' not in line: continue
                r=json.loads(line)
                if r['method']=='CAV-Plan' and r.get('ablation') is None and r['budget_index']==budget_index and r['task_id'] in candidates:
                    adaptive_paths[r['task_id'],metric]=[o['action'] for o in r['certificate']['observations']]
    controls=[tid for tid in controls if all(fixed_paths[tid,m]==adaptive_paths[tid,m] for m,_ in GRIDS)][:12]
    assert len(controls) == 12
    old = ROOT/'runs/active/fgcs-fair-stopping-20261113/budget/freeze.json'
    if not old.exists():
        old = old.parent.parent/'budget-parallel/freeze.json'
    frozen = read(old)
    budget_pairs = {r['task_id']+'|'+r['metric']+'|'+r['budget_index']: r
                    for r in read_tsv(ROOT/'paper/supplementary-data/core-budget-specific-pairs.tsv')}
    # Context identities and budgets come from original fixed-policy execution,
    # never from a new optimization against the selected evaluation cohort.
    selected = set(differing[0]) | set(controls)
    contexts = {}
    with (ROOT/'runs/active/fgcs-comparators-20261110/budget-specific.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            r = json.loads(line)
            if r['task_id'] in selected and (r['metric'], r['budget_index']) in GRIDS:
                contexts[r['task_id'], r['metric']] = r['public_context']
    tasks = {t['id']: t for t in read(BASE/'public/tasks.json')}
    requests = []
    for tid in sorted(selected):
        for metric, b in GRIDS:
            key = f'{tid}|{metric}|{b}'
            p = pairs[key]
            context = contexts[tid, metric]
            objective = frozen['policies'][context]['objectives'][metric]
            choice = objective['budget_specific'][b]
            requests.append(dict(task_id=tid, source=p['source'], entity=p['entity'],
                cohort='difference' if tid in differing[0] else 'control', metric=metric,
                budget_index=b, budget=float(budget_pairs[key]['budget']), public_context=context,
                order=choice['order'], expected_decision=p['decision'],
                expected_fixed_actions=int(p['actions']), expected_cav_actions=int(p['cav_actions']),
                selector_context_grid_s=objective.get('wall_s', 0.)))
    assert len(requests) == 260
    result = dict(seed=SEED, requests=requests, costs=frozen['costs'],
        tasks={tid: tasks[tid] for tid in sorted(selected)},
        selected_sources=sorted(sources), entity_counts={c: len({(r['source'], r['entity'])
            for r in requests if r['cohort']==c}) for c in ('difference','control')},
        expected_audits=3120, public_fixed_selection=str(old.relative_to(ROOT)),
        full_selection_wall_s=frozen.get('wall_s'), evaluation_outcomes_used_for_policy=False,
        post_hoc_cohort=True, repeats=3,
        preload_roles=['inputs','artifact'], os_cache_flushed=False,
        environment=dict(python=sys.version, platform=platform.platform(), processor=platform.processor()))
    write_new(out/'freeze.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('requests','tasks','costs')}, indent=2))


@contextmanager
def cached_executor(cache):
    """Inject read-only preloaded records without adding observations or checks."""
    class PreloadedExecutor(Executor):
        def __init__(self, base, task, model):
            super().__init__(base, task, model)
            self.cache.update(cache)
    original = runner.Executor
    runner.Executor = PreloadedExecutor
    try:
        yield
    finally:
        runner.Executor = original


def audit(task, spec, costs, method, cache_mode):
    cache, preload_bytes = {}, 0
    preload_start = time.perf_counter()
    if cache_mode == 'preloaded':
        for role in ('inputs', 'artifact'):
            locator = task['records'][role]
            payload = contained(BASE, locator).read_bytes()
            preload_bytes += len(payload)
            cache[locator] = json.loads(payload)
    preload_s = time.perf_counter() - preload_start if cache_mode == 'preloaded' else 0.
    with cached_executor(cache):
        result = runner.run_episode(BASE, task, method=method, budget=spec['budget'],
            costs=costs, order=spec['order'], unit=spec['metric']=='unit',
            stop_unresolvable=True, seed=SEED)
    expected = spec['expected_cav_actions'] if method=='CAV-Plan' else spec['expected_fixed_actions']
    assert result['error'] is None and result['verification']['valid'], result
    assert result['decision'] == spec['expected_decision'], result
    assert result['new_actions'] == expected, (spec, result['new_actions'])
    assert not result['planner_fallback']
    observations = result['certificate']['observations']
    model = compile_contract(task, costs=costs)
    done, spent = [], 0.
    for obs in observations:
        if not obs['initial']:
            spent += model.incremental_cost(obs['action'], done)
        done.append(obs['action'])
    result.update(preload_s=preload_s, preload_bytes=preload_bytes,
        acquisition_bytes=sum(o['bytes_read'] for o in observations),
        replay_bytes=result['verification']['bytes_read'],
        acquisition_s=sum(o['wall_s'] for o in observations),
        estimated_action_cost=spent, action_path=[o['action'] for o in observations])
    return result


def run(out, pilot=False):
    frozen = read(out/'freeze.json')
    requests = frozen['requests']
    if pilot:
        ids = [next(r['task_id'] for r in requests if r['cohort']==c) for c in ('difference','control')]
        requests = [r for r in requests if r['task_id'] in ids]
    blocks = [(r, cache, repeat) for r in requests for cache in ('cold','preloaded')
              for repeat in range(1 if pilot else 3)]
    random.Random(SEED).shuffle(blocks)
    path = out/('pilot.jsonl' if pilot else 'audits.jsonl')
    existing = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            assert r['measurement_id'] not in existing
            existing[r['measurement_id']] = r
    started = time.perf_counter()
    count = 0
    with path.open('a', encoding='utf-8') as stream:
        for block_index, (spec, cache, repeat) in enumerate(blocks):
            methods = ('CAV-Plan','static') if block_index % 2 == 0 else ('static','CAV-Plan')
            paired = []
            for position, method in enumerate(methods):
                identity = '|'.join(map(str,(spec['task_id'],spec['metric'],cache,repeat,method)))
                if identity in existing:
                    row = existing[identity]
                else:
                    try:
                        result = audit(frozen['tasks'][spec['task_id']], spec, frozen['costs'], method, cache)
                    except Exception as exc:
                        with (out/'failures.jsonl').open('a', encoding='utf-8') as failed:
                            failed.write(json.dumps(dict(measurement_id=identity,error=repr(exc)),ensure_ascii=False)+'\n')
                        raise
                    row = dict(**spec, cache_mode=cache, repeat=repeat, pair_position=position,
                        block_index=block_index, measurement_id=identity, result=result)
                    stream.write(json.dumps(row, separators=(',',':'), ensure_ascii=False, allow_nan=False)+'\n')
                    stream.flush()
                    count += 1
                paired.append(row)
            if spec['cohort'] == 'control':
                assert paired[0]['result']['action_path'] == paired[1]['result']['action_path'], spec
            if (block_index+1) % 100 == 0:
                print(json.dumps(dict(blocks=block_index+1,new_audits=count,elapsed_s=time.perf_counter()-started)),flush=True)
    total = len(existing)+count
    assert total == (16 if pilot else 3120), total
    summary = dict(audits=total,new_audits=count,wall_s=time.perf_counter()-started,
                   completed=True,pilot=pilot,seed=SEED)
    (out/('pilot-summary.json' if pilot else 'run-summary.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


def analyze(out):
    import numpy as np
    frozen = read(out/'freeze.json')
    records = [json.loads(line) for line in (out/'audits.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(records)==3120 and len({r['measurement_id'] for r in records})==3120
    flat, grouped = [], defaultdict(dict)
    for r in records:
        v = r['result']
        row = {k:r[k] for k in ('task_id','source','entity','cohort','metric','budget_index','cache_mode','repeat','pair_position','public_context')}
        row.update(method=v['method'],decision=v['decision'],new_actions=v['new_actions'],
            bytes_read=v['bytes_read'],acquisition_bytes=v['acquisition_bytes'],replay_bytes=v['replay_bytes'],
            preload_bytes=v['preload_bytes'],preload_s=v['preload_s'],acquisition_s=v['acquisition_s'],
            estimated_action_cost=v['estimated_action_cost'],**v['timing'])
        row['residual_s'] = row['total_s']-row['compile_s']-row['plan_s']-row['acquisition_s']-row['certificate_s']
        assert row['residual_s'] > -1e-6
        flat.append(row)
        key = r['task_id'],r['metric'],r['cache_mode'],r['repeat']
        grouped[key][v['method']] = (row,r)
    pairs=[]
    for key, values in grouped.items():
        a,ar=values['CAV-Plan']; f,fr=values['static']
        assert a['decision']==f['decision'] and ar['result']['verification']['valid'] and fr['result']['verification']['valid']
        p={k:a[k] for k in ('task_id','source','entity','cohort','metric','cache_mode','repeat','public_context')}
        p.update(adaptive_s=a['total_s'],fixed_s=f['total_s'],fixed_minus_adaptive_s=f['total_s']-a['total_s'],
                 fixed_minus_adaptive_actions=f['new_actions']-a['new_actions'],
                 fixed_minus_adaptive_bytes=f['bytes_read']-a['bytes_read'],
                 selector_context_grid_s=ar['selector_context_grid_s'])
        pairs.append(p)
    summaries=[]
    for cohort in ('difference','control'):
        for metric,_ in GRIDS:
            for cache in ('cold','preloaded'):
                selected=[p for p in pairs if (p['cohort'],p['metric'],p['cache_mode'])==(cohort,metric,cache)]
                # First average repeats within request, then variants within input,
                # then inputs within source, finally equally weight sources.
                by_input=defaultdict(list)
                for p in selected: by_input[p['source'],p['entity']].append(p)
                source_groups=defaultdict(list)
                for (source,entity),rows in sorted(by_input.items()):
                    source_groups[source].append({field:mean(x[field] for x in rows) for field in
                        ('adaptive_s','fixed_s','fixed_minus_adaptive_s','fixed_minus_adaptive_actions','fixed_minus_adaptive_bytes')})
                estimate={field:mean(mean(v[field] for v in inputs) for inputs in source_groups.values())
                          for field in next(iter(source_groups.values()))[0]}
                rng=np.random.default_rng(SEED)
                boots=[]
                for _ in range(5000):
                    boots.append(mean(mean(inputs[i]['fixed_minus_adaptive_s'] for i in rng.integers(0,len(inputs),len(inputs)))
                                      for inputs in source_groups.values()))
                lo,hi=np.percentile(boots,[2.5,97.5])
                summary=dict(cohort=cohort,metric=metric,cache_mode=cache,requests=len(selected)//3,
                    inputs=len(by_input),sources=len(source_groups),technical_pairs=len(selected),
                    difference_ci_low_s=float(lo),difference_ci_high_s=float(hi),**estimate)
                for method in ('CAV-Plan','static'):
                    relevant=[r for r in flat if (r['cohort'],r['metric'],r['cache_mode'],r['method'])==(cohort,metric,cache,method)]
                    for field in ('compile_s','plan_s','acquisition_s','check_s','certificate_s','residual_s','bytes_read','preload_s'):
                        inputs=defaultdict(list)
                        for r in relevant: inputs[r['source'],r['entity']].append(r[field])
                        summary[method+'_'+field]=mean(mean(mean(vals) for (s,_),vals in inputs.items() if s==source)
                                                         for source in source_groups)
                summaries.append(summary)
    amortization=[]
    for context in sorted({p['public_context'] for p in pairs}):
        for metric,_ in GRIDS:
            for cache in ('cold','preloaded'):
                group=[p for p in pairs if (p['public_context'],p['metric'],p['cache_mode'])==(context,metric,cache)]
                if not group: continue
                delta=mean(p['adaptive_s']-p['fixed_s'] for p in group)
                selection=group[0]['selector_context_grid_s']
                amortization.append(dict(public_context=context,metric=metric,cache_mode=cache,
                    requests=len(group)//3,selection_all_nine_budgets_s=selection,
                    adaptive_minus_fixed_online_s=delta,
                    break_even_requests=math.ceil(selection/delta) if delta>0 else 'NA',
                    interpretation='fixed amortizes full context/grid enumeration only if its observed online latency is lower'))
    summary=dict(rows=3120,paired_blocks=len(pairs),decision_mismatches=0,
        summaries=summaries,full_fixed_selection_s=frozen['full_selection_wall_s'],
        inference='post hoc cohort; input-cluster bootstrap descriptive only; no workflow-level speedup claim')
    (out/'analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    target=ROOT/'paper/supplementary-data'
    tsv(target/'path-timing-measurements.tsv',flat)
    tsv(target/'path-timing-pairs.tsv',pairs)
    tsv(target/'path-timing-summary.tsv',summaries)
    tsv(target/'path-timing-amortization.tsv',amortization)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('freeze','pilot','run','analyze'))
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    if args.phase=='freeze': freeze(args.output_dir)
    elif args.phase in ('pilot','run'): run(args.output_dir,pilot=args.phase=='pilot')
    else: analyze(args.output_dir)
