"""Input-level paired summaries for the new, serial complete-job batch."""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/active/fgcs-comparators-20261110'
EXPORT = ROOT / 'paper/supplementary-data'
METHODS = ('CAV-Plan', 'static', 'full_audit', 'always_rerun', 'LabChain', 'Consist')


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def tsv(name, rows):
    EXPORT.mkdir(parents=True, exist_ok=True)
    with (EXPORT / name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261110)
    samples = values[rng.integers(0, len(values), (10000, len(values)))].mean(axis=1)
    return float(values.mean()), *np.quantile(samples, [.025, .975]).tolist()


def main():
    raw = read_rows(OUT / 'complete-jobs.jsonl')
    assert len(raw) == 1296 and len({r['key'] for r in raw}) == 1296
    assert all(r['status'] == 'completed' and (not r['reused'] or r['truth_valid']) for r in raw)
    interruption = None
    reconciliation = OUT/'interrupted/standby-reconciliation.json'
    if reconciliation.exists():
        interruption = json.loads(reconciliation.read_text(encoding='utf-8'))
        original = read_rows(OUT/'interrupted/complete-jobs-before-standby-reconciliation.jsonl')
        excluded = {r['key'] for r in interruption['excluded']}
        current = {r['key']: r for r in raw}
        preserved = [r for r in original if r['key'] not in excluded]
        assert len(preserved) == interruption['retained_successes']
        assert all(current[r['key']] == r for r in preserved)
        assert all(current[key]['started_epoch'] > interruption['cutoff_epoch'] for key in excluded)
    grouped = defaultdict(list)
    for row in raw:
        grouped[row['family'], row['variant'], row['cache'], row['entity'], row['method']].append(row)
    assert all(len(v) == 3 and {r['repeat'] for r in v} == {0,1,2} for v in grouped.values())
    input_means, series = [], defaultdict(dict)
    for (family, variant, cache, entity, method), rows in sorted(grouped.items()):
        value = dict(family=family, variant=variant, cache=cache, entity=entity, method=method,
                     mean_wall_s=mean(r['wall_s'] for r in rows), technical_repeats=3,
                     reused_jobs=sum(r['reused'] for r in rows),
                     mean_lookup_s=mean(r['cache_lookup']['lookup_s'] if r['cache_lookup'] else 0. for r in rows),
                     mean_audit_s=mean(r['audit']['wall_s'] if r['audit'] else 0. for r in rows),
                     mean_replay_s=mean(r['audit']['certificate']['wall_s'] if r['audit'] and r['audit']['certificate'] else 0. for r in rows),
                     mean_planning_s=mean(r['audit']['planning_s'] if r['audit'] else 0. for r in rows),
                     mean_actions=mean(len(r['audit']['observations']) if r['audit'] else 0 for r in rows),
                     mean_native_s=mean(r['native']['wall_s'] if r['native'] else 0. for r in rows),
                     mean_consume_s=mean(r['consume']['wall_s'] for r in rows))
        input_means.append(value)
        series[family, variant, cache][entity, method] = value
    comparisons, timings = [], []
    for (family, variant, cache), cells in sorted(series.items()):
        entities = sorted({e for e,m in cells})
        assert len(entities) == (6 if family == 'sapporo' else 12)
        for method in METHODS:
            times = [cells[e,method]['mean_wall_s'] for e in entities]
            estimate, lower, upper = interval(times)
            timings.append(dict(family=family, variant=variant, cache=cache, method=method,
                                inputs=len(entities), mean_wall_s=estimate, lower_s=lower, upper_s=upper,
                                reused_jobs=sum(cells[e,method]['reused_jobs'] for e in entities)))
        for method, comparator in ([(m,'always_rerun') for m in METHODS if m != 'always_rerun']
                                   + [('CAV-Plan',m) for m in METHODS if m not in ('CAV-Plan','always_rerun')]):
            ratios = [cells[e,method]['mean_wall_s']/cells[e,comparator]['mean_wall_s'] for e in entities]
            differences = [cells[e,method]['mean_wall_s']-cells[e,comparator]['mean_wall_s'] for e in entities]
            ratio, lo, hi = interval(ratios)
            diff, dlo, dhi = interval(differences)
            comparisons.append(dict(family=family, variant=variant, cache=cache, method=method,
                comparator=comparator, inputs=len(entities), mean_paired_ratio=ratio, lower=lo, upper=hi,
                mean_paired_difference_s=diff, difference_lower_s=dlo, difference_upper_s=dhi,
                faster_inputs=sum(r < 1 for r in ratios)))
    registration = []
    for path in (OUT / 'registered-cache').rglob('registration-measurement.json'):
        data = json.loads(path.read_text())
        row = next(r for r in raw if r['case_id'] == data['case_id'])
        registration.append(dict(family=row['family'], entity=row['entity'], variant=row['variant'],
            method=data['system'], startup_s=data['startup_s'], registration_s=data['registration']['lookup_s'],
            registered_existing_candidate=True, first_import_executed=not data['registration']['cache_hit']))
    assert len(registration) == 72
    native = read_rows(OUT / 'native-cache.jsonl')
    assert len(native) == 432 and len({r['key'] for r in native}) == 432
    probes = [dict(case_id=r['case_id'],family=r['family'],entity=r['entity'],variant=r['variant'],
                   cache=r['cache'],method=r['method'],repeat=r['repeat'],hit=r['lookup']['cache_hit'],
                   lookup_s=r['lookup']['lookup_s'],resolve_and_consume_s=r['resolve_and_consume_s'],
                   certifies_contract=False,native_recomputation_included=False) for r in native]
    by_key = {(r['case_id'],r['cache'],r['repeat'],r['method']):r for r in raw}
    paths=[]
    for r in raw:
        if r['method']!='CAV-Plan':
            continue
        static=by_key[r['case_id'],r['cache'],r['repeat'],'static']
        cav_actions=[x['action'] for x in r['audit']['observations']]
        fixed_actions=[x['action'] for x in static['audit']['observations']]
        paths.append(dict(case_id=r['case_id'],family=r['family'],variant=r['variant'],cache=r['cache'],
                          repeat=r['repeat'],same_actions=cav_actions==fixed_actions,
                          cav_actions=';'.join(cav_actions),static_actions=';'.join(fixed_actions),
                          same_reuse_decision=r['reused']==static['reused']))
    tsv('comparator-input-means.tsv', input_means)
    tsv('comparator-paired-ratios.tsv', comparisons)
    tsv('comparator-absolute-times.tsv', timings)
    tsv('comparator-registration.tsv', registration)
    tsv('comparator-native-cache.tsv', probes)
    tsv('comparator-policy-paths.tsv',paths)
    summary = dict(status='complete', complete_jobs=1296, independent_inputs={'sapporo':6,'lowpass':12},
        technical_repeats=3, intervals='input bootstrap of within-input means; 10000 draws; seed 20261110',
        native_cache_probes=432, registrations=72, total_certified_reuses=sum(r['reused'] for r in raw),
        total_native=sum(not r['reused'] for r in raw), timings=timings, comparisons=comparisons)
    summary['cav_static_path_mismatches']=sum(not r['same_actions'] for r in paths)
    summary['cav_static_reuse_mismatches']=sum(not r['same_reuse_decision'] for r in paths)
    summary['interrupted_successes_excluded'] = interruption['excluded_successes'] if interruption else 0
    summary['pre_interruption_successes_preserved'] = interruption['retained_successes'] if interruption else 0
    summary['failed_attempts'] = len(read_rows(OUT/'execution-failures.jsonl')) if (OUT/'execution-failures.jsonl').exists() else 0
    (OUT / 'execution-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('timings','comparisons')},indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,default=OUT)
    parser.add_argument('--export-dir',type=Path,default=EXPORT)
    arguments=parser.parse_args()
    OUT,EXPORT=arguments.run_dir.resolve(),arguments.export_dir.resolve()
    main()
