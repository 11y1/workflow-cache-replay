"""Check native engine receipts and export complete-batch time and request outcomes."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/active/fgcs-native-prior-20261120'
ENGINES = ('Nextflow', 'Pegasus', 'Galaxy')
VARIANTS = {'valid': 'Valid', 'binding': 'Binding', 'numerical': 'Numerical'}
MODES = {'native': 'Recompute', 'consume': 'Native cache', 'audit': 'Fixed audit',
         'fixed': 'Economic fixed', 'adaptive': 'CAV-Plan'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tsv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def build(run, engines, output):
    cases = {c['entity']: c for c in load(run/'engine-inputs/inputs.json')}
    assert len(cases) == 12
    batches, registrations, measured = [], [], []
    for engine in engines:
        folder = run/'engines'/engine
        setup = load(folder/'setup.json')
        assert setup['engine'] == engine and not setup['pilot'] and set(setup['entities']) == cases.keys()
        for variant in VARIANTS:
            record = load(folder/f'registered-{variant}.json')
            assert len(record['receipts']) == record['producer_jobs'] == len(cases)
            registrations.append(dict(engine=engine, candidate=variant, seconds=record['wall_s'],
                                      producer_jobs=record['producer_jobs']))
        originals = sorted(folder.glob('batch-*.json'))
        assert len(originals) == 45, (engine, len(originals))
        files = {p.name:p for p in originals}
        substitutions=folder/'repeated-blocks.json'
        if substitutions.exists():
            for block in load(substitutions):
                repeat_dir=folder/block['directory']
                expected={f"batch-{block['variant']}_{block['repeat']}_{m}.json" for m in MODES}
                repeated={p.name:p for p in repeat_dir.glob('batch-*.json')}
                assert set(repeated)==expected and expected<=files.keys()
                assert load(repeat_dir/'galaxy-objects.json')==load(folder/'native-galaxy-objects.json')
                files.update(repeated)
        coords = set()
        for path in files.values():
            r = load(path)
            variant, repeat, mode = r['variant'], r['repeat'], r['mode']
            coords.add((variant, repeat, mode))
            assert r['engine'] == engine and (0 if mode == 'native' else 12) == r['cache_hits']
            assert r['producer_jobs'] == 0
            results = r['receipts']
            assert len(results) == len(cases) and {v['entity'] for v in results} == cases.keys()
            count = Counter()
            for v in results:
                case = cases[v['entity']]
                truth = case['fixture_decisions'][variant] == 'accept'
                got = v['value']
                numeric = got['length'] == case['length'] and all(
                    abs(got[k]-case[k]) <= 1e-5*max(1, abs(case[k])) for k in ('mean_real','rms'))
                native = v['path'] == 'native'
                checked_reuse = v['path'] == 'reuse'
                assert v['path'] in ('native','consume','reuse')
                if checked_reuse:
                    assert truth and v['audit']['certificate']['valid']
                count['meets'] += numeric and (native or truth)
                count['replayed'] += checked_reuse
                count['candidate'] += not native
                count['numeric'] += numeric
            assert count['meets'] == r['meets_request']
            assert count['replayed'] == r['certificate_releases']
            assert count['candidate'] == r['candidates_consumed']
            if engine == 'Galaxy':
                prods = [j for j in r['jobs'] if j['tool_id'] == 'fgcs_candidate']
                consumers = [j for j in r['jobs'] if j['tool_id'] == 'fgcs_consumer']
                assert len(consumers)==12 and all(j['state']=='ok' and not j['copied_from_job_id'] for j in consumers)
                assert len(prods) == r['cache_hits'] and all(j['copied_from_job_id'] for j in prods)
            if engine == 'Pegasus':
                assert len(set(r['worker_records'])) == r['planned_worker_jobs'] == len(cases)
            batches.append(dict(engine=engine,candidate=variant,method=mode,repeat=repeat,
                batch_s=r['wall_s'],source=path.relative_to(folder).as_posix(),hits=r['cache_hits'],meets_request=count['meets'],
                numerical_pass=count['numeric'],certified_reuse=count['replayed'],candidates_consumed=count['candidate'],
                receipts=len(results),preparation_s=r.get('preparation_s'),integrity_s=r.get('integrity_s'),
                planning_s=r.get('plan_s'),execution_s=r.get('execution_s')))
        assert coords == set(product(VARIANTS, range(3), MODES)), engine
    grouped = defaultdict(list)
    for row in batches:
        grouped[row['engine'],row['candidate'],row['method']].append(row)
    for key in product(engines,VARIANTS,MODES):
        rows = grouped[key]
        times = [v['batch_s'] for v in rows]
        native_by_repeat = {v['repeat']:v['batch_s'] for v in grouped[key[0],key[1],'native']}
        measured.append(dict(engine=key[0],candidate=key[1],method=key[2],
            batches=len(rows),inputs_per_batch=len(cases),mean_s=statistics.mean(times),
            min_s=min(times),max_s=max(times),paired_ratio_to_native=statistics.mean(
                v['batch_s']/native_by_repeat[v['repeat']] for v in rows),
            **{k:sum(v[k] for v in rows) for k in ('hits','meets_request','numerical_pass',
                                                   'certified_reuse','candidates_consumed','receipts')}))
    output.mkdir(parents=True,exist_ok=True)
    tsv(output/'native-engine-batches.tsv',batches)
    tsv(output/'native-engine-summary.tsv',measured)
    tsv(output/'native-engine-registration.tsv',registrations)
    return measured


def make_table(values, path):
    means = {(v['engine'],v['candidate'],v['method']):v['mean_s'] for v in values}
    lines = [r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}',r'\toprule',
             'Engine & Candidate & '+' & '.join(MODES.values())+r' \\',r'\midrule']
    for e in ENGINES:
        if e != ENGINES[0]:
            lines.append(r'\midrule')
        for v, name in VARIANTS.items():
            line = [e if v=='valid' else '',name,*(f'{means[e,v,m]:.2f}' for m in MODES)]
            lines.append(' & '.join(line)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular*}']
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=RUN)
    parser.add_argument('--engines',nargs='+',choices=ENGINES,default=ENGINES)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--table',type=Path)
    args = parser.parse_args()
    summary = build(args.run_dir,args.engines,args.output_dir)
    if args.table:
        make_table(summary,args.table)
    print(len(summary),'engine/condition/strategy cells from',sum(v['batches'] for v in summary),'complete batches')
