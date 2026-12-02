"""Rebuild tables for the verification and representation controls."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics as st

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def export(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), delimiter='\t')
        writer.writeheader(); writer.writerows(values)


def interval(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261118)
    estimates = values[rng.integers(0, len(values), (10000, len(values)))].mean(axis=1)
    return tuple(float(v) for v in np.quantile(estimates, [.025, .975]))


def main(run, paper):
    cases = read(run / 'cases.json')['cases']
    jobs = rows(run / 'verification-jobs.jsonl')
    assert len(jobs) == len({r['key'] for r in jobs}) == 180
    assert all(r['status'] == 'completed' and r['correctness'] for r in jobs)
    paired = defaultdict(dict)
    for row in jobs:
        paired[(row['case_id'], row['repeat'])][row['method']] = row
    assert len(paired) == 90
    for group in paired.values():
        assert group['fresh']['decision'] == group['replay']['decision']
        assert group['fresh']['actions'] == group['replay']['actions']
        assert (group['fresh']['consumed'] is None) == (group['replay']['consumed'] is None)
        if group['fresh']['consumed']:
            assert group['fresh']['consumed']['value'] == group['replay']['consumed']['value']
    input_groups = defaultdict(lambda: defaultdict(list))
    for r in jobs:
        input_groups[(r['family'], r['variant'], r['entity'])][r['method']].append(r)
    input_rows = []
    for (family, variant, entity), methods in sorted(input_groups.items()):
        assert all(len(v) == 3 for v in methods.values())
        a, b = (st.mean(r['wall_s'] for r in methods[m]) for m in ('replay', 'fresh'))
        input_rows.append(dict(family=family, variant=variant, entity=entity,
            replay_s=a, fresh_s=b, ratio=a/b, actions=methods['fresh'][0]['actions']))
    summaries = []
    for family in ('sapporo', 'lowpass'):
        for variant in ('valid', 'binding', 'content'):
            values = [r for r in input_rows if (r['family'], r['variant']) == (family, variant)]
            lo, hi = interval([r['ratio'] for r in values])
            prep = [r['preparation_s'] for r in cases if (r['family'],r['variant']) == (family,variant)]
            summaries.append(dict(family=family, variant=variant, inputs=len(values),
                preparation_s=st.mean(prep), replay_s=st.mean(r['replay_s'] for r in values),
                fresh_s=st.mean(r['fresh_s'] for r in values), ratio=st.mean(r['ratio'] for r in values),
                low=lo, high=hi, actions_min=min(r['actions'] for r in values), actions_max=max(r['actions'] for r in values)))
    reps = rows(run / 'representation-jobs.jsonl')
    assert len(reps) == len({r['key'] for r in reps}) == 4860
    configurations = defaultdict(lambda: defaultdict(list))
    for row in reps:
        configurations[(row['context'], row['metric'], row['budget_index'])][row['method']].append(row)
    assert len(configurations) == 540
    rep_inputs = []
    for (context, metric, budget_index), methods in configurations.items():
        assert all(len(v) == 3 for v in methods.values())
        raw, compressed, greedy = (methods[m][0] for m in ('raw_exact','compressed_exact','EC2'))
        for key in ('coverage','expected_actions','expected_spending'):
            assert abs(raw[key]-compressed[key]) < 1e-10, (context, key)
        assert compressed['coverage']+1e-10 >= greedy['coverage']
        times = {m: st.mean(r['planning_s'] for r in values) for m,values in methods.items()}
        rep_inputs.append(dict(context=context, family=raw['family'], metric=metric, budget_index=budget_index,
            raw_states=raw['semantic_states'], compressed_states=compressed['semantic_states'],
            exact_coverage=compressed['coverage'], ec2_coverage=greedy['coverage'],
            exact_actions=compressed['expected_actions'], ec2_actions=greedy['expected_actions'],
            raw_s=times['raw_exact'], compressed_s=times['compressed_exact'], ec2_s=times['EC2'],
            compressed_raw_ratio=times['compressed_exact']/times['raw_exact']))
    rep_summary = []
    for family in ('core','sapporo','lowpass'):
        for metric in ('unit','cost'):
            values = [r for r in rep_inputs if (r['family'],r['metric']) == (family,metric)]
            gaps = [100*(r['exact_coverage']-r['ec2_coverage']) for r in values]
            # Zero-budget calls are trivial and excluded from timing summaries.
            timed = [r for r in values if r['budget_index'] > 0]
            rep_summary.append(dict(family=family, metric=metric, contexts=len({r['context'] for r in values}),
                cells=len(values), raw_states=sorted({r['raw_states'] for r in values}),
                compressed_states=sorted({r['compressed_states'] for r in values}),
                exact_greater=sum(g>1e-8 for g in gaps), maximum_gap_pp=max(gaps),
                raw_ms=1000*st.median(r['raw_s'] for r in timed),
                compressed_ms=1000*st.median(r['compressed_s'] for r in timed),
                ec2_ms=1000*st.median(r['ec2_s'] for r in timed),
                compressed_raw_ratio=st.median(r['compressed_raw_ratio'] for r in timed)))
    failures = read(run/'failure-controls.json')
    assert len(failures['rows']) == 7 and failures['all_no_release']
    assert read(run/'integrity.json')['unchanged']
    sensitivity = list(csv.DictReader((ROOT/'paper/supplementary-data/sensitivity-all-270.tsv').open(encoding='utf-8'), delimiter='\t'))
    maximum = max(float(r['cav_true_cost'])/float(r['oracle_cost']) for r in sensitivity)
    worst = [r for r in sensitivity if abs(float(r['cav_true_cost'])/float(r['oracle_cost'])-maximum)<1e-9]
    result = dict(verification_jobs=len(jobs), matched_verification_pairs=len(paired),
        decision_and_action_agreement=True, representation_calls=len(reps), representation_cells=len(configurations),
        representation_equivalence=True, unsafe_releases=sum(not r['truth']['valid'] for r in cases),
        unsafe_cases=len(cases), failures=len(failures['rows']), all_faults_no_release=True,
        verification=summaries, representation=rep_summary, sensitivity_maximum_ratio=maximum,
        sensitivity_worst=worst)
    (run/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    data=paper/'supplementary-data'; tables=paper/'tables'; tables.mkdir(parents=True,exist_ok=True)
    export(data/'verification-input-pairs.tsv',input_rows)
    export(data/'verification-controls.tsv',summaries)
    export(data/'representation-cells.tsv',rep_inputs)
    export(data/'representation-controls.tsv',rep_summary)
    lines=[r'\begin{tabular}{@{}llrrrrl@{}}',r'\toprule',
        r'Application & Candidate & Prepare (s) & Replay (s) & Fresh (s) & Actions & Replay/fresh [95\% CI] \\',r'\midrule']
    for r in summaries:
        actions=str(r['actions_min']) if r['actions_min']==r['actions_max'] else f"{r['actions_min']}--{r['actions_max']}"
        lines.append(f"{r['family'].capitalize()} & {r['variant'].capitalize()} & {r['preparation_s']:.4f} & {r['replay_s']:.4f} & {r['fresh_s']:.4f} & {actions} & {r['ratio']:.3f} [{r['low']:.3f}, {r['high']:.3f}] " + r'\\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (tables/'verification-controls.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=[r'\begin{tabular}{@{}llrrrrrr@{}}',r'\toprule',
        r'Model & Budget & Cells & Raw (ms) & Compressed (ms) & EC2 (ms) & Exact higher & Max. gap (pp) \\',r'\midrule']
    for r in rep_summary:
        lines.append(f"{r['family'].capitalize()} & {'Action' if r['metric']=='unit' else 'Cost'} & {r['cells']} & {r['raw_ms']:.3f} & {r['compressed_ms']:.3f} & {r['ec2_ms']:.3f} & {r['exact_greater']} & {r['maximum_gap_pp']:.2f} " + r'\\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (tables/'representation-controls.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,default=ROOT/'runs/active/fgcs-mechanism-evidence-20261117')
    parser.add_argument('--paper-dir',type=Path,default=ROOT/'paper')
    args=parser.parse_args(); main(args.run_dir,args.paper_dir)
