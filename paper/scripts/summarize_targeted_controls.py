"""Paired input-level analysis and publication tables for directed controls."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics as st
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/active/fgcs-targeted-20261111'
EXPORT = ROOT / 'paper/supplementary-data'
TABLES = ROOT / 'paper/tables'
SEED = 20261111
METHODS = {
    'mechanism': ('CAV-Plan', 'static', 'omit_replay', 'unshared_reads', 'always_rerun'),
    'gate': ('CAV-Plan', 'static', 'LabChain', 'Consist', 'LabChain_gate', 'Consist_gate', 'always_rerun')}
LABELS = {'CAV-Plan': 'CAV-Plan', 'static': 'Model static', 'omit_replay': 'Omit replay cost',
          'unshared_reads': 'Unshared read costs', 'always_rerun': 'Native rerun',
          'LabChain': 'LabChain + audit', 'Consist': 'Consist + audit',
          'LabChain_gate': 'Gated LabChain', 'Consist_gate': 'Gated Consist'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x]


def tsv(name, values):
    EXPORT.mkdir(parents=True, exist_ok=True)
    with (EXPORT / name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(values)


def interval(values):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    means = a[rng.integers(0, len(a), (10000, len(a)))].mean(axis=1)
    return float(a.mean()), *np.quantile(means, [.025, .975]).tolist()


def analyze(kind):
    raw = rows(RUN / f'{kind}-jobs.jsonl')
    assert len(raw) == (720 if kind == 'mechanism' else 756)
    assert len({r['key'] for r in raw}) == len(raw)
    assert all(r['status'] == 'completed' for r in raw)
    assert all(not r['reused'] or r['audit']['certificate']['valid'] for r in raw)
    grouped = defaultdict(list)
    for r in raw:
        grouped[r['profile'], r['family'], r['entity'], r['cache'], r['method']].append(r)
    means, cells = [], defaultdict(dict)
    for (profile, family, entity, cache, method), values in sorted(grouped.items()):
        assert len(values) == 3 and {r['repeat'] for r in values} == {0, 1, 2}
        row = dict(profile=profile, family=family, entity=entity, cache=cache, method=method,
            wall_s=st.mean(r['wall_s'] for r in values), repeats=3,
            reuses=sum(r['reused'] for r in values),
            lookup_s=st.mean((r.get('cache_lookup') or {}).get('lookup_s', 0.) for r in values),
            planning_s=st.mean((r.get('audit') or {}).get('planning_s', 0.) for r in values),
            replay_s=st.mean(((r.get('audit') or {}).get('certificate') or {}).get('wall_s', 0.) for r in values))
        means.append(row)
        group = profile if kind == 'mechanism' else family
        cells[group, cache][entity, method] = row
    absolute, ratios = [], []
    for (group, cache), data in sorted(cells.items()):
        entities = sorted({e for e, m in data})
        assert len(entities) == (4 if kind == 'mechanism' else 6 if group == 'sapporo' else 12)
        for method in METHODS[kind]:
            middle, lo, hi = interval([data[e, method]['wall_s'] for e in entities])
            absolute.append(dict(group=group, cache=cache, method=method, inputs=len(entities),
                mean_s=middle, lower_s=lo, upper_s=hi, reuses=sum(data[e, method]['reuses'] for e in entities)))
        comparisons = [(m, 'always_rerun') for m in METHODS[kind] if m != 'always_rerun']
        comparisons += [(m, 'CAV-Plan') for m in METHODS[kind] if m not in ('always_rerun', 'CAV-Plan')]
        if kind == 'gate':
            comparisons += [('LabChain_gate', 'LabChain'), ('Consist_gate', 'Consist')]
        for method, comparator in comparisons:
            values = [data[e, method]['wall_s'] / data[e, comparator]['wall_s'] for e in entities]
            differences = [data[e, method]['wall_s'] - data[e, comparator]['wall_s'] for e in entities]
            middle, lo, hi = interval(values)
            dm, dl, du = interval(differences)
            ratios.append(dict(group=group, cache=cache, method=method, comparator=comparator,
                inputs=len(entities), ratio=middle, lower=lo, upper=hi, difference_s=dm,
                difference_lower_s=dl, difference_upper_s=du, faster_inputs=sum(v < 1 for v in values)))
    indexed = {(r['case_id'], r['cache'], r['repeat'], r['method']): r for r in raw}
    paired = []
    for r in raw:
        if r['method'] == 'CAV-Plan':
            continue
        ref = indexed[r['case_id'], r['cache'], r['repeat'], 'CAV-Plan']
        actions = lambda v: [x['action'] for x in (v.get('audit') or {}).get('observations', [])]
        paired.append(dict(case_id=r['case_id'], profile=r['profile'], cache=r['cache'], repeat=r['repeat'],
            method=r['method'], same_reuse=r['reused'] == ref['reused'], same_actions=actions(r) == actions(ref),
            actions=';'.join(actions(r)), cav_actions=';'.join(actions(ref)),
            gate_skipped_lookup=r.get('cache_lookup_skipped', False)))
    for name, data in [('input-means', means), ('absolute-times', absolute), ('paired-ratios', ratios), ('paths', paired)]:
        tsv(f'targeted-{kind}-{name}.tsv', data)
    summary = dict(jobs=len(raw), reuses=sum(r['reused'] for r in raw),
        native=sum(not r['reused'] for r in raw), absolute=absolute, ratios=ratios,
        comparisons={m: dict(pairs=sum(r['method'] == m for r in paired),
            different_reuse=sum(r['method'] == m and not r['same_reuse'] for r in paired),
            different_actions=sum(r['method'] == m and not r['same_actions'] for r in paired))
            for m in METHODS[kind] if m != 'CAV-Plan'})
    return summary


def num(v):
    rounded = f'{v:.3g}'
    return f'{float(rounded):.0f}' if v >= 1000 else rounded


def cell(row, absolute=False, scale=1.):
    keys = ('mean_s', 'lower_s', 'upper_s') if absolute else ('ratio', 'lower', 'upper')
    m, l, u = [num(row[k] * scale) for k in keys]
    return f'{m} [{l}, {u}]'


def table(name, header, body):
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = [r'\begin{tabular}{@{}l' + 'r' * (len(header) - 1) + r'@{}}', r'\toprule',
             ' & '.join(header) + r' \\', r'\midrule', *body, r'\bottomrule', r'\end{tabular}']
    (TABLES / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def make_tables(mechanism, gate, content):
    groups = sorted({r['group'] for r in mechanism['absolute']},
                    key=lambda s: tuple(int(x[1:]) for x in s.split('/')[1].split('-')))
    for cache in ('cold', 'warm_inputs'):
        body = []
        for group in groups:
            label = group.split('/')[1].replace('n', '').replace('w', '').replace('f', '').replace('-', ' / ')
            cells = []
            for m in ('CAV-Plan', 'static', 'omit_replay', 'unshared_reads'):
                r = next(r for r in mechanism['ratios'] if (r['group'], r['cache'], r['method'], r['comparator']) ==
                         (group, cache, m, 'always_rerun'))
                cells.append(cell(r))
            body.append(label + ' & ' + ' & '.join(cells) + r' \\')
        table(f'targeted-mechanism-{cache}.tex', ['Length / window / files', 'CAV-Plan', 'Model static', 'Omit replay', 'Unshared reads'], body)
    for absolute in (False, True):
        body = []
        for m in METHODS['gate'] if absolute else METHODS['gate'][:-1]:
            cells = []
            for group in ('sapporo', 'lowpass'):
                for cache in ('cold', 'warm_inputs'):
                    source = gate['absolute'] if absolute else gate['ratios']
                    r = next(r for r in source if (r['group'], r['cache'], r['method']) == (group, cache, m)
                             and (absolute or r['comparator'] == 'always_rerun'))
                    cells.append(cell(r, absolute, 1000. if absolute and group == 'lowpass' else 1.))
            body.append(LABELS[m] + ' & ' + ' & '.join(cells) + r' \\')
        table('targeted-gate-absolute.tex' if absolute else 'targeted-gate-ratios.tex',
              ['Policy', 'Sapporo cold' + (' (s)' if absolute else ''), 'Preloaded' + (' (s)' if absolute else ''),
               'Lowpass cold' + (' (ms)' if absolute else ''), 'Preloaded' + (' (ms)' if absolute else '')], body)
    body = []
    for r in content['results']:
        label = r['case_id'].split('/')[0] if r['family'] == 'sapporo' else r['entity'].split('/')[-1]
        hits = sum(v['lookup']['cache_hit'] for v in r['native_after'].values())
        rejects = sum(v['decision'] == 'reject' and v['certificate']['valid'] for v in r['contract_audits'].values())
        body.append(f'{label} & {hits}/2 & Failed & Reject & {rejects}/4 ' + r'\\')
    table('targeted-content.tex', ['Candidate', 'Cache hits', 'Old replay', 'Independent assertion', 'Certified rejects'], body)


def main():
    mechanism, gate = analyze('mechanism'), analyze('gate')
    content = read(RUN / 'content-summary.json')
    assert content['cases'] == 4 and all(r['independent_after']['decision'] == 'reject' for r in content['results'])
    content_rows = []
    for r in content['results']:
        for name, native in r['native_after'].items():
            content_rows.append(dict(case_id=r['case_id'], family=r['family'], entity=r['entity'], cache=name,
                cache_hit=native['lookup']['cache_hit'], old_replay_valid=r['old_replay']['valid'],
                independent_decision=r['independent_after']['decision'],
                fixed_audit_decision=r['contract_audits'][name]['decision'],
                cav_decision=r['contract_audits']['CAV-Plan']['decision'],
                static_decision=r['contract_audits']['static']['decision']))
    tsv('targeted-content.tsv', content_rows)
    registrations = []
    for path in sorted((RUN / 'gate-registries').rglob('registration.json')):
        r = read(path)
        registrations.append(dict(case_id=r['case_id'], method=r['method'], startup_s=r['startup_s'],
            registration_s=r['registration']['lookup_s'], registered_existing_candidate=True))
    assert len(registrations) == 36
    tsv('targeted-gate-registration.tsv', registrations)
    make_tables(mechanism, gate, content)
    summary = dict(mechanism=mechanism, gate=gate, content_cases=4, content_system_probes=len(content_rows),
        status='complete', seed=SEED, bootstrap_draws=10000, registrations=36)
    (RUN / 'targeted-summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: ({x: y for x, y in v.items() if x not in ('absolute', 'ratios')} if isinstance(v, dict) else v)
                      for k, v in summary.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--export-dir', type=Path, default=EXPORT)
    parser.add_argument('--table-dir', type=Path, default=TABLES)
    args = parser.parse_args()
    RUN, EXPORT, TABLES = args.run_dir.resolve(), args.export_dir.resolve(), args.table_dir.resolve()
    main()
