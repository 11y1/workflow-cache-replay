"""Pair every post hoc budget-specific trajectory with the frozen adaptive run."""
from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from sciready_cf.active.contracts import compile_contract, core_structure_key

OUT = ROOT / 'runs/active/fgcs-comparators-20261110'
EXPORT = ROOT / 'paper'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tsv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def main():
    tasks = {t['id']: t for t in read(ROOT / 'data/active/main/public/tasks.json')}
    frozen = read(OUT / 'budget-specific-freeze.json')
    models = {}
    for task in tasks.values():
        k = core_structure_key(task)
        if k not in models:
            models[k] = compile_contract(task, costs=frozen['costs'])
    paired = {}
    with (OUT / 'budget-specific.jsonl').open(encoding='utf-8') as f:
        for r in map(json.loads, f):
            assert r['verification']['valid'] and not r['error']
            key = r['task_id'], r['metric'], r['budget_index']
            assert key not in paired
            paired[key] = dict(task_id=r['task_id'], source=r['source'], entity=r['entity'],
                              metric=r['metric'], budget_index=r['budget_index'], budget=r['budget'],
                              fixed_decision=r['decision'], fixed_actions=r['new_actions'],
                              fixed_estimated_cost=r['estimated_spending'],
                              grid_static_decision=r['nine_point_decision'],
                              grid_static_actions=r['nine_point_new_actions'])
    for metric, name in [('unit', 'main.jsonl'), ('cost', 'cost-budget.jsonl')]:
        count = 0
        with (ROOT / 'runs/active/formal-20261023' / name).open('rb') as f:
            for line in f:
                if b'"CAV-Plan"' not in line:
                    continue
                r = json.loads(line)
                if r['method'] != 'CAV-Plan' or r.get('ablation') is not None:
                    continue
                assert r['verification']['valid'] and not r['error']
                model = models[core_structure_key(tasks[r['task_id']])]
                done, cost = [], 0.
                for obs in r['certificate']['observations']:
                    if not obs['initial']:
                        cost += model.incremental_cost(obs['action'], done)
                    done.append(obs['action'])
                p = paired[r['task_id'], metric, r['budget_index']]
                assert abs(p['budget'] - r['budget']) < 1e-10
                p.update(cav_decision=r['decision'], cav_actions=r['new_actions'], cav_estimated_cost=cost,
                         same_decision=r['decision'] == p['fixed_decision'],
                         fixed_minus_cav_actions=p['fixed_actions'] - r['new_actions'],
                         fixed_minus_cav_estimated_cost=p['fixed_estimated_cost'] - cost)
                count += 1
        assert count == 27648
    assert len(paired) == 55296 and all('cav_decision' in p for p in paired.values())
    data = list(paired.values())
    curves, counts = [], []
    for metric in ('unit', 'cost'):
        for b in range(9):
            selected = [p for p in data if p['metric'] == metric and p['budget_index'] == b]
            groups = defaultdict(list)
            for p in selected:
                groups[p['source'], p['entity']].append(p)
            values = {}
            for col, field in [('fixed_coverage','fixed_decision'), ('cav_coverage','cav_decision'),
                               ('grid_static_coverage','grid_static_decision')]:
                source_means = {s: mean(mean(p[field] in ('accept', 'reject') for p in members)
                                       for (source, _), members in groups.items() if source == s)
                                for s in ('H01','H02','H03','H04')}
                values[col] = mean(source_means[s] for s in ('H01','H02','H03'))
                values['H04_' + col] = source_means['H04']
            for col in ('fixed_actions','cav_actions','fixed_estimated_cost','cav_estimated_cost'):
                values['mean_' + col] = mean(mean(mean(p[col] for p in members)
                                          for (source, _), members in groups.items() if source == s)
                                           for s in ('H01','H02','H03'))
            curves.append(dict(metric=metric, budget_index=b, allowance=b if metric=='unit' else b/8,
                               allowance_unit='additional_actions' if metric=='unit' else 'fraction_of_context_cost',
                               **values, decision_mismatches=sum(not p['same_decision'] for p in selected),
                               cav_fewer_actions=sum(p['fixed_minus_cav_actions'] > 0 for p in selected),
                               static_fewer_actions=sum(p['fixed_minus_cav_actions'] < 0 for p in selected)))
            groups_count = Counter((p['cav_decision'], p['fixed_decision'], p['fixed_minus_cav_actions']) for p in selected)
            counts.extend(dict(metric=metric, budget_index=b, cav_decision=k[0], fixed_decision=k[1],
                               fixed_minus_cav_actions=k[2], episodes=n) for k,n in sorted(groups_count.items()))
    three = Counter((p['cav_decision'],p['fixed_decision'],p['fixed_minus_cav_actions'])
                    for p in data if p['metric']=='unit' and p['budget_index']==3)
    with (ROOT/'paper/supplementary-data/core-three-action-pairs.tsv').open(encoding='utf-8') as f:
        expected = {(r['cav_decision'],r['budget_specific_static_decision'],int(r['static_minus_cav_new_actions'])):
                    int(r['episodes']) for r in csv.DictReader(f,delimiter='\t')}
    assert dict(three) == expected
    tsv(EXPORT/'supplementary-data/core-budget-specific-pairs.tsv',data)
    tsv(EXPORT/'supplementary-data/core-budget-specific-counts.tsv',counts)
    tsv(EXPORT/'figure-data/core-budget-specific-curves.tsv',curves)
    selection = [o for p in frozen['policies'].values() for o in p['objectives'].values() if o['orders_examined']]
    result = dict(status='complete', episodes=3072, paired_comparisons=len(data), curves=curves,
                  decision_mismatches=sum(not p['same_decision'] for p in data), three_action_pairs_unchanged=True,
                  selection_contexts=len(frozen['policies']), enumerations=len(selection),
                  offline_selection_s=sum(p['wall_s'] for p in selection),
                  max_enumeration_s=max(p['wall_s'] for p in selection),
                  analysis='post hoc; fixed order selected separately for each allowance')
    (OUT/'budget-specific-summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, default=OUT)
    parser.add_argument('--export-dir', type=Path, default=EXPORT)
    args = parser.parse_args()
    OUT, EXPORT = args.run_dir.resolve(), args.export_dir.resolve()
    main()
