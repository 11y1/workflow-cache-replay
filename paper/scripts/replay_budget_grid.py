"""Post hoc fixed-order selection for each known allowance, without label access."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from sciready_cf.active.contracts import ROLES, compile_contract, core_context_key, core_structure_key
from sciready_cf.active.io import read, tupled
from sciready_cf.active.runner import run_episode
from sciready_cf.active.static_selection import select_budget_order

BASE = ROOT / 'data/active/main'
OLD = ROOT / 'runs/active/fgcs-submission-core-20261024'
OUT = ROOT / 'runs/active/fgcs-comparators-20261110'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temp.replace(path)


def models_for(tasks, costs):
    representatives = {}
    for task in tasks.values():
        representatives.setdefault(core_structure_key(task), task)
    return {k: compile_contract(t, costs=costs) for k, t in representatives.items()}


def freeze():
    target = OUT / 'budget-specific-freeze.json'
    if target.exists():
        raise FileExistsError(target)
    old = read(OLD / 'main-freeze.json')
    tasks = {t['id']: t for t in read(BASE / 'public/tasks.json')}
    models = models_for(tasks, old['costs'])
    progress = OUT / 'budget-specific-freeze-progress.json'
    result = read(progress) if progress.exists() else dict(costs=old['costs'], policies={})
    for key, context in old['policies'].items():
        if key in result['policies']:
            continue
        entry = {k: context[k] for k in ('structure', 'initial_states', 'initial_done', 'initial_verdict')}
        entry['objectives'] = {}
        model = models[context['structure']]
        for metric in ('unit', 'cost'):
            grid = context['objectives'][metric]['budgets']
            if context['initial_verdict'] == 'defer':
                chosen = select_budget_order(model, grid, unit=metric == 'unit',
                                            initial_states=context['initial_states'],
                                            initial_done=context['initial_done'], timeout=240,
                                            include_budget_specific=True)
                assert abs(chosen['expected_auc'] - context['objectives'][metric]['expected_auc']) < 1e-12
                assert chosen['order'] == context['objectives'][metric]['order']
            else:
                chosen = dict(budgets=grid, orders_examined=0, wall_s=0., budget_specific=[
                    dict(budget=b, order=list(ROLES), expected_coverage=1., expected_spending=0.) for b in grid])
            entry['objectives'][metric] = chosen
        result['policies'][key] = entry
        write(progress, result)
        print('frozen public context', len(result['policies']), context['initial_verdict'], flush=True)
    assert len(result['policies']) == 144
    result.update(status='frozen', evaluation_outcomes_used=False,
                  analysis='post hoc extension on the original frozen cohort',
                  selection='public-prior coverage at each allowance; then expected spending; then action ID',
                  original_freeze=str((OLD / 'main-freeze.json').relative_to(ROOT)))
    write(target, result)


def evaluate(limit=None):
    frozen = read(OUT / 'budget-specific-freeze.json')
    tasks = {t['id']: t for t in read(BASE / 'public/tasks.json')}
    labels = {r['task_id']: r for r in read(BASE / 'private/labels.json') if r['split'] == 'evaluate'}
    models = models_for(tasks, frozen['costs'])
    target = OUT / ('budget-specific-pilot.jsonl' if limit else 'budget-specific.jsonl')
    seen = set()
    if target.exists():
        with target.open(encoding='utf-8') as f:
            seen = {json.loads(line)['key'] for line in f}
    started = time.perf_counter()
    with (OLD / 'main-static.jsonl').open(encoding='utf-8') as source, target.open('a', encoding='utf-8') as dest:
        for old in map(json.loads, source):
            if old['key'] in seen:
                continue
            task = tasks[old['task_id']]
            label = labels[task['id']]
            model = models[core_structure_key(task)]
            states = model.initial
            for obs in old['certificate']['observations']:
                if obs['initial']:
                    states = model.observe(states, obs['action'], tupled(obs['outcome']))
            context = core_context_key(task, states)
            assert context == old['public_context']
            policy = frozen['policies'][context]['objectives'][old['metric']]['budget_specific'][old['budget_index']]
            result = run_episode(BASE, task, method='static', budget=policy['budget'],
                                 costs=frozen['costs'], order=policy['order'], unit=old['metric'] == 'unit')
            assert result['verification']['valid'] and not result['error']
            assert result['decision'] == 'defer' or (result['decision'] == 'accept') == label['truth']
            done, spent = [], 0.
            for obs in result['certificate']['observations']:
                if not obs['initial']:
                    spent += model.incremental_cost(obs['action'], done)
                done.append(obs['action'])
            result.update(key=old['key'], metric=old['metric'], budget_index=old['budget_index'],
                          public_context=context, source=label['source'], entity=label['entity'],
                          estimated_spending=spent, selection='budget_specific',
                          nine_point_decision=old['decision'], nine_point_new_actions=old['new_actions'])
            dest.write(json.dumps(result, separators=(',', ':')) + '\n')
            dest.flush()
            seen.add(old['key'])
            if len(seen) % 288 == 0:
                status = dict(completed=len(seen), expected=55296, segment_s=time.perf_counter() - started)
                write(OUT / 'budget-specific-progress.json', status)
                print(json.dumps(status), flush=True)
            if limit and len(seen) >= limit:
                break
    if not limit:
        assert len(seen) == 55296
        write(OUT / 'budget-specific-progress.json', dict(status='complete', completed=len(seen), expected=55296))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['freeze', 'pilot', 'evaluate'])
    p.add_argument('--output-dir', type=Path, default=OUT)
    args = p.parse_args()
    OUT = args.output_dir.resolve()
    if args.phase == 'freeze':
        freeze()
    else:
        evaluate(288 if args.phase == 'pilot' else None)
