"""Export paired stopping, engine continuation and Pegasus stage measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[2]


def tsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def weighted(rows,field):
    groups=defaultdict(list)
    for r in rows:groups[r['source'],r['entity']].append(r[field])
    return mean(mean(mean(v) for (source,_),v in groups.items() if source==s) for s in ('H01','H02','H03'))


def budget(run,export):
    with (ROOT/'paper/supplementary-data/core-budget-specific-pairs.tsv').open() as stream:
        prior={r['task_id']+'|'+r['metric']+'|'+r['budget_index']:r for r in csv.DictReader(stream,delimiter='\t')}
    assert len(prior)==55296
    rows=[];keys=set()
    with (run/'budget-parallel/episodes.jsonl').open() as stream:
        for r in map(json.loads,stream):
            assert r['verification']['valid'] and r['error'] is None
            identity=r['key'],r['condition'];assert identity not in keys;keys.add(identity)
            p=prior[r['key']]
            rows.append(dict(key=r['key'],source=r['source'],entity=r['entity'],metric=r['metric'],
                budget_index=r['budget_index'],condition=r['condition'],decision=r['decision'],
                actions=r['new_actions'],cost=r['estimated_spending'],
                old_fixed_actions=int(p['fixed_actions']),old_fixed_cost=float(p['fixed_estimated_cost']),
                cav_decision=p['cav_decision'],cav_actions=int(p['cav_actions']),cav_cost=float(p['cav_estimated_cost']),
                determined=int(r['decision']!='defer'),reason=r['reason']))
    assert len(rows)==110592
    assert all(r['decision']==r['cav_decision'] for r in rows)
    tsv(export/'supplementary-data/core-stopping-pairs.tsv',rows)
    curves=[];counts=[]
    for metric in ('unit','cost'):
        for b in range(9):
            for condition in ('retained','reselected'):
                group=[r for r in rows if (r['metric'],r['budget_index'],r['condition'])==(metric,b,condition)]
                assert len(group)==3072
                curves.append(dict(metric=metric,budget_index=b,condition=condition,
                    coverage=weighted(group,'determined'),mean_actions=weighted(group,'actions'),
                    mean_cav_actions=weighted(group,'cav_actions'),mean_old_fixed_actions=weighted(group,'old_fixed_actions'),
                    mean_cost=weighted(group,'cost'),mean_cav_cost=weighted(group,'cav_cost'),
                    cav_fewer_actions=sum(r['actions']>r['cav_actions'] for r in group),
                    fixed_fewer_actions=sum(r['actions']<r['cav_actions'] for r in group),
                    action_ties=sum(r['actions']==r['cav_actions'] for r in group)))
                totals=Counter((r['decision'],r['actions']-r['cav_actions']) for r in group)
                counts.extend(dict(metric=metric,budget_index=b,condition=condition,decision=k[0],
                    fixed_minus_cav_actions=k[1],episodes=v) for k,v in sorted(totals.items()))
    tsv(export/'supplementary-data/core-stopping-curves.tsv',curves)
    tsv(export/'supplementary-data/core-stopping-counts.tsv',counts)
    table=[r'\begin{tabular}{@{}llrrrrrr@{}}',r'\toprule',
        r'Grid & Allowance & Coverage (\%) & C & Base F & Stop F & Reselect F & C fewer \\',r'\midrule']
    for metric in ('unit','cost'):
        for b in range(9):
            a,c=[r for r in curves if r['metric']==metric and r['budget_index']==b]
            allowance=str(b) if metric=='unit' else f'{b/8:.3f}'
            table.append(f"{'Actions' if metric=='unit' else 'Cost'} & {allowance} & {a['coverage']*100:.2f} & {a['mean_cav_actions']:.4f} & {a['mean_old_fixed_actions']:.4f} & {a['mean_actions']:.4f} & {c['mean_actions']:.4f} & {c['cav_fewer_actions']}"+r' \\')
        if metric=='unit':table.append(r'\midrule')
    table.extend([r'\bottomrule',r'\end{tabular}'])
    (export/'tables/core-stopping.tex').write_text('\n'.join(table)+'\n')
    result=dict(pairs=55296,new_audits=len(rows),decision_mismatches=0,curves=curves,
        three_action_counts=[r for r in counts if r['metric']=='unit' and r['budget_index']==3])
    (run/'budget-analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def stages(run,export):
    data=json.loads((run/'stages/pegasus-stages.json').read_text())
    names=['Preparation','Integrity preflight','Planner','Compute jobs','Stage-in jobs',
           'Stage-out jobs','Registration jobs','Directory jobs','Launcher/postscripts','Complete batch']
    fields=['preparation_s','integrity_s','planning_s','compute','stage_in','stage_out','registration','directory','launcher_and_postscript_s','complete_s']
    result=[]
    for name,key in zip(names,fields):
        row=dict(stage=name)
        for strategy in ('native','resume','contract','adaptive'):
            group=[r for r in data['batches'] if r['strategy']==strategy]
            values=[r['job_groups_s'][key] if key in r['job_groups_s'] else r[key] for r in group]
            row[strategy]=mean(values)
        result.append(row)
    for strategy in ('native','resume','contract','adaptive'):
        assert abs(sum(r[strategy] for r in result[:-1])-result[-1][strategy])<1e-8
    tsv(export/'supplementary-data/pegasus-stage-means.tsv',result)
    tsv(export/'supplementary-data/pegasus-stage-jobs.tsv',data['jobs'])
    table=[r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',r'Stage (s) & Native & Resume & Fixed audit & Adaptive audit \\',r'\midrule']
    for row in result:
        if row['stage']=='Complete batch':table.append(r'\midrule')
        table.append(row['stage']+' & '+' & '.join(f'{row[s]:.3f}' for s in ('native','resume','contract','adaptive'))+r' \\')
    table.extend([r'\bottomrule',r'\end{tabular}'])
    (export/'tables/pegasus-stages.tex').write_text('\n'.join(table)+'\n')
    print(json.dumps(result,indent=2))


def engines(run,export):
    batches=[];workers=[];registrations=[]
    freeze=json.loads((run/'engines/freeze.json').read_text())
    calibration=[]
    for profile,policy in freeze['policies'].items():
        calibration.append(dict(profile=profile,native_s=policy['rerun'],consumption_s=policy['reuse'],
            order=','.join(policy['order']),selection_s=policy['selection']['wall_s'],
            action_costs=json.dumps(policy['costs'],sort_keys=True),
            certificate_costs=json.dumps(policy['certificate'],sort_keys=True)))
    tsv(export/'supplementary-data/engine-economic-calibration.tsv',calibration)
    for system in ('Nextflow','Pegasus'):
        data=json.loads((run/'engines'/(system.lower()+'-economic')/'timings.json').read_text())
        assert len(data['rows'])==36 and len(data['independent_fixtures'])==36
        registrations.append(dict(system=system,wall_s=data['registration']['wall_s']))
        seen=set()
        for r in data['rows']:
            key=r['variant'],r['repeat'],r['strategy'];assert key not in seen;seen.add(key)
            assert r['exit_code']==0 and len(r['receipts'])==12
            batches.append(dict(system=system,variant=r['variant'],repeat=r['repeat'],strategy=r['strategy'],
                wall_s=r['wall_s'],load_1m=r['host_load_start'][0],
                continued_after_interruption=r.get('continued_after_interruption',False),
                cached_producers=r.get('cached_producers','NA'),
                preparation_s=r.get('preparation_s','NA'),
                integrity_s=r.get('integrity',{}).get('wall_s','NA'),
                planning_s=r.get('planning',{}).get('wall_s','NA'),
                execution_s=r.get('execution',{}).get('wall_s','NA')))
            for receipt in r['receipts']:
                audit=receipt.get('audit');cert=audit['certificate'] if audit else None
                if audit:
                    assert all('data_error' not in ob['detail'] for ob in audit['observations'])
                    if r['strategy']=='audit':assert audit['decision']==('accept' if r['variant']=='valid' else 'reject')
                if cert:
                    assert cert['valid'] and audit['decision']==('accept' if r['variant']=='valid' else 'reject')
                workers.append(dict(system=system,variant=r['variant'],repeat=r['repeat'],strategy=r['strategy'],
                    entity=receipt['entity'],path=receipt['path'],decision=audit['decision'] if audit else 'native',
                    worker_s=receipt['worker_s'],actions=len(audit['observations']) if audit else 0,
                    action_path=','.join(ob['action'] for ob in audit['observations']) if audit else '',
                    audit_s=audit['wall_s'] if audit else 0.,planning_s=audit['planning_s'] if audit else 0.,
                    planner_fallback=audit.get('planner_fallback',False) if audit else False,
                    replay_s=cert['wall_s'] if cert else 0.,native_s=receipt.get('native',{}).get('wall_s',0.),
                    consumption_s=receipt.get('consumption',{}).get('wall_s',0.)))
    assert len(batches)==72 and len(workers)==864
    tsv(export/'supplementary-data/engine-economic-batches.tsv',batches)
    tsv(export/'supplementary-data/engine-economic-workers.tsv',workers)
    tsv(export/'supplementary-data/engine-economic-registration.tsv',registrations)
    strategies=('native','audit','fixed','adaptive')
    variants=('valid','early','late');labels={'valid':'Valid','early':'Binding violation','late':'Numerical violation'}
    summary=[];ratios=[]
    table=[r'\begin{tabularx}{\textwidth}{@{}p{.09\textwidth}p{.15\textwidth}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X@{}}',r'\toprule',
        r'Engine & Candidate & Native & Fixed audit & Economic fixed & Economic CAV \\',r'\midrule']
    for system in ('Nextflow','Pegasus'):
        for variant in variants:
            values=[]
            for strategy in strategies:
                group=[r for r in batches if (r['system'],r['variant'],r['strategy'])==(system,variant,strategy)]
                times=[r['wall_s'] for r in group]
                summary.append(dict(system=system,variant=variant,strategy=strategy,mean_s=mean(times),min_s=min(times),max_s=max(times)))
                values.append(f'{mean(times):.2f}'+r'\newline '+f'[{min(times):.2f}, {max(times):.2f}]')
                for repeat in range(3):
                    numerator=next(r['wall_s'] for r in group if r['repeat']==repeat)
                    denominator=next(r['wall_s'] for r in batches if (r['system'],r['variant'],r['strategy'],r['repeat'])==(system,variant,'native',repeat))
                    ratios.append(dict(system=system,variant=variant,strategy=strategy,repeat=repeat,ratio=numerator/denominator))
            table.append(system+' & '+labels[variant]+' & '+' & '.join(values)+r' \\')
        if system=='Nextflow':table.append(r'\midrule')
    table.extend([r'\bottomrule',r'\end{tabularx}'])
    (export/'tables/engine-economic-time.tex').write_text('\n'.join(table)+'\n')
    tsv(export/'supplementary-data/engine-economic-summary.tsv',summary)
    tsv(export/'supplementary-data/engine-economic-ratios.tsv',ratios)
    components=[];pairs=[]
    for system in ('Nextflow','Pegasus'):
        for variant in variants:
            for strategy in strategies:
                group=[r for r in workers if (r['system'],r['variant'],r['strategy'])==(system,variant,strategy)]
                by_input=defaultdict(list)
                for r in group:by_input[r['entity']].append(r)
                assert len(by_input)==12 and all(len(rows)==3 for rows in by_input.values())
                component=dict(system=system,variant=variant,strategy=strategy)
                component.update({field:mean(mean(r[field] for r in rows) for rows in by_input.values())
                                  for field in ('worker_s','actions','audit_s','planning_s','replay_s','native_s','consumption_s')})
                component['reuses']=sum(r['path']=='reuse' for r in group)
                component['native_executions']=sum(r['path']=='native' for r in group)
                components.append(component)
            for repeat in range(3):
                fixed={r['entity']:r for r in workers if (r['system'],r['variant'],r['strategy'],r['repeat'])==(system,variant,'fixed',repeat)}
                adaptive={r['entity']:r for r in workers if (r['system'],r['variant'],r['strategy'],r['repeat'])==(system,variant,'adaptive',repeat)}
                for entity,f in fixed.items():
                    c=adaptive[entity]
                    pairs.append(dict(system=system,variant=variant,repeat=repeat,entity=entity,
                        same_continuation=f['path']==c['path'],same_decision=f['decision']==c['decision'],
                        same_action_path=f['action_path']==c['action_path'],fixed_actions=f['actions'],cav_actions=c['actions'],
                        worker_cav_fixed=c['worker_s']/f['worker_s']))
    tsv(export/'supplementary-data/engine-economic-components.tsv',components)
    tsv(export/'supplementary-data/engine-economic-policy-pairs.tsv',pairs)
    table=[r'\begin{tabular}{@{}lllrrrrrr@{}}',r'\toprule',
        r'Engine & Candidate & Strategy & Reuse & Actions & Worker (s) & Audit (ms) & Plan (ms) & Replay (ms) \\',r'\midrule']
    names=dict(native='Native',audit='Fixed audit',fixed='Econ. fixed',adaptive='Econ. CAV')
    compact=dict(valid='Valid',early='Binding',late='Numerical')
    for r in components:
        table.append(f"{r['system']} & {compact[r['variant']]} & {names[r['strategy']]} & {r['reuses']}/36 & {r['actions']:.2f} & {r['worker_s']:.4f} & {r['audit_s']*1000:.2f} & {r['planning_s']*1000:.2f} & {r['replay_s']*1000:.2f}"+r' \\')
    table.extend([r'\bottomrule',r'\end{tabular}'])
    (export/'tables/engine-economic-components.tex').write_text('\n'.join(table)+'\n')
    result=dict(batches=len(batches),consumers=len(workers),registration=registrations,components=components,
        continuation_mismatches=sum(not r['same_continuation'] for r in pairs),
        action_path_mismatches=sum(not r['same_action_path'] for r in pairs),
        fixed_fewer_actions=sum(r['fixed_actions']<r['cav_actions'] for r in pairs),
        cav_fewer_actions=sum(r['cav_actions']<r['fixed_actions'] for r in pairs),
        selection_s=sum(r['selection_s'] for r in calibration),summary=summary)
    (run/'engine-analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def economic_stages(run,export):
    data=json.loads((run/'stages/pegasus-economic-stages.json').read_text())
    fields=[('Preparation','preparation_s'),('Integrity preflight','integrity_s'),('Planner','planning_s'),
        ('Compute jobs','compute'),('Stage-in jobs','stage_in'),('Stage-out jobs','stage_out'),
        ('Registration jobs','registration'),('Directory jobs','directory'),
        ('Launcher/postscripts','launcher_and_postscript_s'),('Complete batch','complete_s')]
    strategies=('native','audit','fixed','adaptive');means=[];batch_rows=[]
    for record in data['batches']:
        row=dict(batch=record['batch'],strategy=record['strategy'])
        row.update({key:record[key] if key in record else record['job_groups_s'].get(key,0.) for _,key in fields})
        assert abs(sum(row[key] for _,key in fields[:-1])-row['complete_s'])<1e-8
        batch_rows.append(row)
    for label,key in fields:
        row=dict(stage=label)
        for strategy in strategies:
            group=[r for r in batch_rows if r['strategy']==strategy];assert len(group)==9
            row[strategy]=mean(r[key] for r in group)
        means.append(row)
    tsv(export/'supplementary-data/pegasus-economic-stage-batches.tsv',batch_rows)
    tsv(export/'supplementary-data/pegasus-economic-stage-jobs.tsv',data['jobs'])
    tsv(export/'supplementary-data/pegasus-economic-stage-means.tsv',means)
    table=[r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
        r'Stage (s) & Native & Fixed audit & Economic fixed & Economic CAV \\',r'\midrule']
    for row in means:
        if row['stage']=='Complete batch':table.append(r'\midrule')
        table.append(row['stage']+' & '+' & '.join(f'{row[s]:.3f}' for s in strategies)+r' \\')
    table.extend([r'\bottomrule',r'\end{tabular}'])
    (export/'tables/pegasus-economic-stages.tex').write_text('\n'.join(table)+'\n')
    print(json.dumps(means,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['budget','stages','engines','economic_stages'])
    parser.add_argument('--run-dir',type=Path,default=ROOT/'runs/active/fgcs-fair-stopping-20261113')
    parser.add_argument('--export-dir',type=Path,default=ROOT/'paper')
    args=parser.parse_args();globals()[args.phase](args.run_dir,args.export_dir)
