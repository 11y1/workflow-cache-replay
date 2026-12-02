"""Frozen-grid controls separating fixed-order stopping and reselection."""
import argparse
import json
from itertools import islice
from multiprocessing import Pool
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from sciready_cf.active.io import read, tupled
from sciready_cf.active.contracts import core_structure_key, ROLES
from sciready_cf.active.runner import run_episode
from sciready_cf.active.static_selection import select_budget_order
from replay_budget_grid import models_for

BASE = ROOT/'data/active/main'
OLD = ROOT/'runs/active/fgcs-comparators-20261110'


def freeze(out):
    old = read(OLD/'budget-specific-freeze.json')
    tasks = {t['id']:t for t in read(BASE/'public/tasks.json')}
    models = models_for(tasks, old['costs'])
    result = dict(costs=old['costs'], policies={}, evaluation_outcomes_used=False,
                  stop='no semantic branch can determine within remaining allowance')
    started = time.perf_counter()
    for key, context in old['policies'].items():
        entry = {k:context[k] for k in ('structure','initial_states','initial_done','initial_verdict')}
        entry['objectives'] = {}
        for metric in ('unit','cost'):
            prior = context['objectives'][metric]
            if context['initial_verdict']=='defer':
                chosen = select_budget_order(models[context['structure']], prior['budgets'],
                    unit=metric=='unit', initial_states=context['initial_states'],
                    initial_done=context['initial_done'], timeout=600,
                    include_budget_specific=True, stop_unresolvable=True)
            else:
                chosen = prior
            entry['objectives'][metric] = chosen
        result['policies'][key] = entry
        (out/'freeze-progress.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('context',len(result['policies']),context['initial_verdict'],flush=True)
    result['wall_s'] = time.perf_counter()-started
    with (out/'freeze.json').open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)


def initialize(freeze_path):
    global old, frozen, tasks, models
    old = read(OLD/'budget-specific-freeze.json'); frozen = read(freeze_path)
    tasks = {t['id']:t for t in read(BASE/'public/tasks.json')}
    models = models_for(tasks, old['costs'])


def replay_pair(prior):
    key, metric, b = prior['public_context'],prior['metric'],prior['budget_index']
    task = tasks[prior['task_id']]; model=models[core_structure_key(task)]
    orders = dict(retained=old['policies'][key]['objectives'][metric]['budget_specific'][b]['order'],
                  reselected=frozen['policies'][key]['objectives'][metric]['budget_specific'][b]['order'])
    results=[]
    for condition,order in orders.items():
        result = run_episode(BASE,task,method='static',budget=prior['budget'],costs=old['costs'],
                             order=order,unit=metric=='unit',stop_unresolvable=True)
        assert result['verification']['valid'] and not result['error']
        acquired=[]; spent=0.
        for ob in result['certificate']['observations']:
            if not ob['initial']:spent+=model.incremental_cost(ob['action'],acquired)
            acquired.append(ob['action'])
        result.update(condition=condition,key=prior['key'],metric=metric,budget_index=b,
            source=prior['source'],entity=prior['entity'],estimated_spending=spent,
            original_decision=prior['decision'],original_actions=prior['new_actions'])
        results.append(result)
    return results


def evaluate(out, limit, workers):
    target = out/('pilot.jsonl' if limit else 'episodes.jsonl')
    started=time.perf_counter(); count=0
    with (OLD/'budget-specific.jsonl').open() as src, target.open('x',encoding='utf-8') as dest, \
            Pool(workers,initializer=initialize,initargs=(out/'freeze.json',)) as pool:
        for results in pool.imap(replay_pair,islice(map(json.loads,src),limit),chunksize=32):
            for result in results:
                dest.write(json.dumps(result,separators=(',',':'))+'\n')
            count+=1
            if count%512==0:
                dest.flush();print('pairs',count,'elapsed',round(time.perf_counter()-started,1),flush=True)
    assert count==(limit or 55296)
    (out/('pilot-summary.json' if limit else 'summary.json')).write_text(json.dumps(
        dict(pairs=count,executions=count*2,workers=workers,wall_s=time.perf_counter()-started)),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','pilot','evaluate'])
    p.add_argument('--output-dir',type=Path,default=ROOT/'runs/active/fgcs-fair-stopping-20261113/budget')
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.phase=='freeze':freeze(args.output_dir)
    else:evaluate(args.output_dir,288 if args.phase=='pilot' else None,args.workers)
