"""Validate and export the completed mainstream, noise and DAG controls."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics as st
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT/'runs/active/fgcs-mainstream-robustness-20261112'
sys.path.insert(0, str(Path(__file__).parent))
from robustness_controls import records


def independent_consumers():
    values = {}
    for row in records():
        request = row['request']
        signal = np.concatenate([np.load(Path(row['sources'])/name) for name in request['signal_files']])
        reference = np.convolve(signal, np.load(Path(row['sources'])/request['window_file']))
        values[row['entity']] = dict(length=len(reference),
            rms=float(np.sqrt(np.mean(np.abs(reference)**2))), mean_real=float(reference.real.mean()),
            tolerance=request['tolerances']['single']*max(1., float(np.abs(reference).max())))
    return values


def verify_consumed(receipt, references):
    expected, observed = references[receipt['entity']], receipt['consumption']['value']
    assert observed['length'] == expected['length'], receipt['entity']
    for key in ('rms','mean_real'):
        assert abs(observed[key]-expected[key]) <= expected['tolerance'], (receipt['entity'],key,observed,expected)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def table(path, columns, header, rows, *, span=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    opening = '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}' if span else '\\begin{tabular}{@{}'
    text = opening+columns+'@{}}\n\\toprule\n'+' & '.join(header)+' \\\\\n\\midrule\n'
    text += '\n'.join(' & '.join(map(str, row))+' \\\\' for row in rows)
    text += '\n\\bottomrule\n'+('\\end{tabular*}\n' if span else '\\end{tabular}\n')
    path.write_text(text, encoding='utf-8')


def summarize(run, export, tables):
    summary = {}
    references = independent_consumers()
    engine_root = run/'mainstream-linux' if (run/'mainstream-linux').exists() else run
    engines, components, functionals, engine_jobs = [], [], [], []
    for engine in ('nextflow','pegasus'):
        base = engine_root/f'{engine}-local-run'
        data = read(base/'timings.json')
        rows = data['rows']
        assert len(rows) == 12 and len({(r['repeat'],r['strategy']) for r in rows}) == 12
        assert all(r['exit_code'] == 0 and len(r['receipts']) == 12 for r in rows)
        for r in rows:
            if engine == 'nextflow':
                assert r['cached_producers'] == (0 if r['strategy']=='native' else 12)
            else:
                assert r['integrity']['exit_code'] == 0
                metric = read(base/r['label']/'submit/run/lowpass-0.metrics')['wf_metrics']
                assert metric['deleted_tasks'] == (0 if r['strategy']=='native' else 12), metric
                engine_jobs.append(dict(strategy=r['strategy'],repeat=r['repeat'],**metric))
            for receipt in r['receipts']:
                verify_consumed(receipt, references)
                audit = receipt.get('audit')
                if audit:
                    assert audit['decision'] == 'accept' and audit['certificate']['valid']
                    assert len(audit['observations']) == 7
                components.append(dict(system=engine,strategy=r['strategy'],repeat=r['repeat'],
                    entity=receipt['entity'],worker_s=receipt['worker_s'],
                    audit_s=audit['wall_s'] if audit else 0.,
                    acquisition_s=sum(o['wall_s'] for o in audit['observations']) if audit else 0.,
                    replay_s=audit['certificate']['wall_s'] if audit else 0.,
                    planning_s=audit['planning_s'] if audit else 0.,
                    consume_s=receipt['consumption']['wall_s']))
        for strategy in ('native','resume','contract','adaptive'):
            group = [r for r in rows if r['strategy']==strategy]
            values = [r['wall_s'] for r in group]
            relative = [r['wall_s']/next(v['wall_s'] for v in rows if v['repeat']==r['repeat'] and v['strategy']=='native') for r in group]
            worker = [r for r in components if r['system']==engine and r['strategy']==strategy]
            engines.append(dict(system=engine,strategy=strategy,batch_mean_s=st.mean(values),
                batch_min_s=min(values),batch_max_s=max(values),paired_mean_native_ratio=st.mean(relative),
                worker_mean_ms=1000*st.mean(r['worker_s'] for r in worker),
                audit_mean_ms=1000*st.mean(r['audit_s'] for r in worker),
                replay_mean_ms=1000*st.mean(r['replay_s'] for r in worker),
                planning_mean_ms=1000*st.mean(r['planning_s'] for r in worker)))
            engines[-1]['integrity_batch_mean_s'] = st.mean(r.get('integrity',{}).get('wall_s',0.) for r in group)
        summary[engine] = dict(complete_batches=12, consumer_jobs=144,
            initial_materialization_s=data['registration']['wall_s'],initial_materialization_includes='producer and consumer execution',
            resumed_producers=108, input_count=12)
        functional = read(engine_root/f'{engine}-functional/functional-results.json')['rows']
        assert len(functional) == 6
        for record in functional:
            r = record['execution']
            observations = record['independent_candidates']
            assert len(observations) == 4
            receipts = r['receipts']
            if record['control'] not in ('changed_bytes_registered_digest','changed_bytes_refreshed_digest'):
                for receipt in receipts:
                    verify_consumed(receipt, references)
            if engine=='pegasus' and record['control'] in ('changed_bytes_registered_digest','within_tolerance_registered_digest'):
                assert r['integrity']['exit_code'] != 0 and not receipts
            functionals.append(dict(system=engine,control=record['control'],
                independently_eligible=sum(v['decision']=='accept' for v in observations),
                engine_exit=r['exit_code'],consumers_completed=len(receipts),
                audit_accept=sum(v.get('audit',{}).get('decision')=='accept' for v in receipts),
                audit_reject=sum(v.get('audit',{}).get('decision')=='reject' for v in receipts),
                recomputed=sum('recomputed' in v for v in receipts)))
    assert len(components) == 288
    tsv(export/'mainstream-batches.tsv',engines)
    tsv(export/'mainstream-components.tsv',components)
    tsv(export/'mainstream-functional.tsv',functionals)
    tsv(export/'mainstream-pegasus-jobs.tsv',engine_jobs)
    seconds = {(r['system'],r['strategy']):
               f"{r['batch_mean_s']:.2f} [{r['batch_min_s']:.2f}, {r['batch_max_s']:.2f}]" for r in engines}
    table(tables/'mainstream-time.tex','lrrrr',
          ['Engine','Recompute','Native cache','Cache + fixed audit','Cache + CAV-Plan'],
          [[name,*(seconds[name.lower(),s] for s in ('native','resume','contract','adaptive'))]
           for name in ('Nextflow','Pegasus')],span=True)

    noise = read(run/'noise/results.json')['rows']
    assert len(noise)==360 and all(r['policy_decision']==r['declared_decision'] and r['certificate_valid'] for r in noise)
    grouped = []
    for factor in (.1,1.,10.):
        rows = [r for r in noise if r['tolerance_factor']==factor]
        grouped.append(dict(tolerance_factor=factor,audits=len(rows),
            original_eligible=sum(r['original_decision']=='accept' for r in rows),
            original_ineligible=sum(r['original_decision']=='reject' for r in rows),
            original_false_accept=sum(r['original_decision']=='reject' and r['declared_decision']=='accept' for r in rows),
            original_false_reject=sum(r['original_decision']=='accept' and r['declared_decision']=='reject' for r in rows),
            declared_agreement=sum(r['declared_decision']==r['policy_decision'] for r in rows)))
    tsv(export/'robustness-noise.tsv',noise)
    tsv(export/'robustness-noise-summary.tsv',grouped)
    from revision_evidence import export_noise
    export_noise(noise, export, tables)
    lifecycle = read(run/'lifecycle/results.json')['rows']
    assert len(lifecycle) == 12
    life = []
    for name in ('changed_outcome','changed_digest','omitted_numeric','duplicate_action'):
        assert all(not r['corruption'][name]['valid'] for r in lifecycle)
        life.append(dict(control=name,inputs=12,old_certificate_invalid=12,fresh_decision='not evaluated'))
    assert all(not r['output_changed_old']['valid'] and r['output_changed_fresh']=='reject' for r in lifecycle)
    assert all(not r['annotation_changed_old']['valid'] and r['annotation_changed_fresh']=='accept' for r in lifecycle)
    assert all(r['consumed_bound_snapshot'] and r['unbound_reopen_changed'] for r in lifecycle)
    life.extend([dict(control='output_changed',inputs=12,old_certificate_invalid=12,fresh_decision='reject'),
                 dict(control='environment_annotation_changed',inputs=12,old_certificate_invalid=12,fresh_decision='accept')])
    tsv(export/'robustness-lifecycle.tsv',life)
    summary['consumer_reference_validation'] = dict(timed_consumer_jobs=288,reference='independent direct convolution',
        statistics=['length','rms','mean_real'],bound='single-precision contract tolerance times maximum of one and reference magnitude')
    summary['noise'] = grouped
    summary['lifecycle'] = dict(inputs=12,record_corruptions_rejected=48,old_records_after_file_change_rejected=24,
        bound_snapshot_unchanged=12,unbound_read_changed=12)

    dags = [json.loads(line) for line in (run/'dag-jobs-isolated.jsonl').read_text().splitlines()]
    assert len(dags)==108 and len({(r['nodes'],r['topology'],r['seed'],r['scenario'],r['method']) for r in dags})==108
    assert all(r['maximum_error']<=1e-10 and r['counts']['fallbacks']==0 for r in dags)
    adaptive_fixed = []
    for r in dags:
        if r['method']=='CAV-Plan':
            fixed = next(s for s in dags if s['method']=='static' and
                         all(r[k]==s[k] for k in ('nodes','topology','seed','scenario')))
            assert all(r['counts'][k]==fixed['counts'][k] for k in ('reuse','recompute'))
            if r['nodes']==10000:
                adaptive_fixed.append(r['wall_s']/fixed['wall_s'])
        if r['method']!='native':
            native = next(s for s in dags if s['method']=='native' and
                          all(r[k]==s[k] for k in ('nodes','topology','seed','scenario')))
            assert r['wall_s'] > native['wall_s']
    flat = [dict(**{k:v for k,v in r.items() if not isinstance(v,dict)},**r['counts'],**r['timings']) for r in dags]
    tsv(export/'robustness-dag.tsv',flat)
    dag_table = []
    for n in (100,1000,10000):
        group=[r for r in dags if r['nodes']==n]
        times=[]
        for method in ('native','static','CAV-Plan'):
            values=[r['wall_s'] for r in group if r['method']==method]
            times.append(f'{min(values):.3f}--{max(values):.3f}')
        memory=[r['sampled_peak_mib'] for r in group]
        dag_table.append((f'{n:,}',f'{min(r["edges"] for r in group):,}--{max(r["edges"] for r in group):,}',*times,
                          f'{min(memory):.1f}--{max(memory):.1f}'))
    table(tables/'robustness-dag.tex','rrrrrr',
        ['Nodes','Edges','Native (s)','Fixed (s)','Adaptive (s)','Sampled RSS (MiB)'],dag_table)
    summary['dag'] = dict(runs=len(dags),nodes_executed=sum(r['nodes'] for r in dags),
        maximum_error=max(r['maximum_error'] for r in dags),fallbacks=0,rows=dag_table,
        adaptive_fixed_ratio_10000=[min(adaptive_fixed),max(adaptive_fixed)])
    (export/'robustness-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--export-dir',type=Path,default=ROOT/'paper/supplementary-data')
    parser.add_argument('--table-dir',type=Path,default=ROOT/'paper/tables')
    args=parser.parse_args()
    summarize(args.run_dir,args.export_dir,args.table_dir)
