"""Export all cost cells and input-paired boundary measurements."""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
import statistics as st

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/active/fgcs-decision-boundary-20261117'
PAPER = ROOT / 'paper'
SEED = 20261117
METHODS = ('CAV-Plan','static','omit_replay','always_rerun')
LABELS = dict(zip(METHODS, ('CAV-Plan','Economic fixed','Omit replay cost','Native')))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def tsv(name, data):
    with (PAPER/'supplementary-data'/name).open('w', encoding='utf-8', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(data[0]), delimiter='\t')
        writer.writeheader();writer.writerows(data)


def tex(name, columns, header, data):
    text='\\begin{tabular}{@{}'+columns+'@{}}\n\\toprule\n'+header+' \\\\\n\\midrule\n'
    text += '\n'.join(' & '.join(r)+' \\\\' for r in data)
    text += '\n\\bottomrule\n\\end{tabular}\n'
    (PAPER/'tables'/name).write_text(text,encoding='utf-8')


def boot(values):
    values=np.asarray(values,dtype=float)
    sample=np.random.default_rng(SEED).choice(values,(10000,len(values)),replace=True).mean(axis=1)
    lo,hi=np.quantile(sample,[.025,.975])
    return float(values.mean()),float(lo),float(hi)


def main():
    freeze=read(RUN/'freeze.json')['policies']
    bounds=read(RUN/'boundary-freeze.json')['profiles']
    scan=rows(RUN/'scan.jsonl')
    jobs=rows(RUN/'jobs.jsonl')
    assert len(scan)==108 and len(jobs)==240
    assert len({r['key'] for r in jobs})==240
    assert read(RUN/'progress.json')['frozen_inputs_unchanged']
    assert read(RUN/'independent-validation.json')['all_accept']
    assert all(r['status']=='completed' for r in jobs)
    assert all(not r['reused'] or r['audit']['certificate']['valid'] for r in jobs)
    assert all(not r.get('audit') or not r['audit']['planner_fallback'] for r in jobs)
    calibration=[]; scanflat=[]; choicerows=[]
    for key,policy in freeze.items():
        profile,cache=key.rsplit('/',1);c=policy['calibration']
        threshold=bounds[profile]['threshold'] if cache=='cold' else None
        calibration.append(dict(profile=profile,cache=cache,native_s=c['rerun_s'],
            check_s=sum(c['costs'].values())+sum(c.get('resource_costs',{}).values()),
            replay_s=c['certificate_cost']['base']+sum(c['certificate_cost']['actions'].values()),
            consume_s=c['reuse_s'],boundary_multiplier=threshold))
        cells=[r for r in scan if r['profile']==profile and r['cache']==cache]
        counts=defaultdict(int)
        for r in cells:
            flags=tuple(r['policies'][m]['estimated']['starts_checking'] for m in ('CAV-Plan','static'))
            counts[flags]+=1
            for m in ('CAV-Plan','static'):
                v=r['policies'][m]
                scanflat.append(dict(profile=profile,cache=cache,check_factor=r['check_factor'],
                    replay_factor=r['replay_factor'],native_factor=r['native_factor'],method=m,
                    **v['estimated'],reference_cost_s=v['calibrated_reference']['expected_cost_s'],
                    oracle_cost_s=r['oracle_cost_s'],offline_selection_s=r['fixed']['wall_s']))
        choicerows.append(dict(profile=profile,cache=cache,both_rerun=counts[False,False],
            both_check=counts[True,True],C_check_F_rerun=counts[True,False],C_rerun_F_check=counts[False,True],
            offline_selection_s=sum(r['fixed']['wall_s'] for r in cells)))
    tsv('boundary-calibration.tsv',calibration)
    tsv('boundary-scan.tsv',scanflat)
    tsv('boundary-choices.tsv',choicerows)
    name=lambda p:'Sapporo' if p=='sapporo' else 'Lowpass'
    context=lambda c:'Cold' if c=='cold' else 'Preloaded'
    tex('boundary-calibration.tex','llrrrrr','Profile & Context & Native & Checks & Replay & Use & Switch',
        [[name(r['profile']),context(r['cache'])]+[f'{r[k]:.4f}' for k in ('native_s','check_s','replay_s','consume_s')]
         +['--' if r['boundary_multiplier'] is None else f'{r["boundary_multiplier"]:.4f}'] for r in calibration])
    tex('boundary-choices.tex','llrrrr','Profile & Context & Both rerun & Both check & C check / F rerun & C rerun / F check',
        [[name(r['profile']),context(r['cache'])]+[str(r[k]) for k in ('both_rerun','both_check','C_check_F_rerun','C_rerun_F_check')] for r in choicerows])

    grouped=defaultdict(list)
    for r in jobs:
        grouped[r['profile'],r['setting'],r['entity'],r['method']].append(r)
    assert all(len(v)==3 for v in grouped.values())
    inputrows=[]; summary=[]; pairrows=[]
    profiles=list(bounds)
    for profile in profiles:
        for setting in ('lower','upper'):
            entities=sorted({r['entity'] for r in jobs if r['profile']==profile and r['setting']==setting})
            n=6 if profile=='sapporo' else 4
            assert len(entities)==n
            for method in METHODS:
                values=[];ratios=[];reused=0;actions=[];plans=[];replays=[]
                for entity in entities:
                    v=grouped[profile,setting,entity,method]
                    baseline=st.mean(x['wall_s'] for x in grouped[profile,setting,entity,'always_rerun'])
                    total=st.mean(x['wall_s'] for x in v)
                    act=st.mean(len(x['audit']['observations']) if x.get('audit') else 0 for x in v)
                    plan=st.mean(x['audit']['planning_s'] if x.get('audit') else 0 for x in v)
                    replay=st.mean(x['audit']['certificate']['wall_s'] if x.get('audit') and x['audit']['certificate'] else 0 for x in v)
                    reused+=sum(x['reused'] for x in v)
                    values.append(total);ratios.append(total/baseline);actions.append(act);plans.append(plan);replays.append(replay)
                    inputrows.append(dict(profile=profile,setting=setting,entity=entity,method=method,
                        mean_s=total,native_mean_s=baseline,ratio=total/baseline,actions=act,
                        planning_s=plan,replay_s=replay,reuses=sum(x['reused'] for x in v)))
                mean,lo,hi=boot(ratios)
                sec,sec_lo,sec_hi=boot(values)
                summary.append(dict(profile=profile,setting=setting,method=method,inputs=n,jobs=n*3,
                    mean_s=sec,mean_s_low=sec_lo,mean_s_high=sec_hi,ratio=mean,ratio_low=lo,ratio_high=hi,
                    reuses=reused,mean_actions=st.mean(actions),planning_s=st.mean(plans),replay_s=st.mean(replays)))
            for left,right in [('CAV-Plan','static'),('omit_replay','CAV-Plan')]:
                vals=[]
                for entity in entities:
                    a=st.mean(x['wall_s'] for x in grouped[profile,setting,entity,left])
                    z=st.mean(x['wall_s'] for x in grouped[profile,setting,entity,right])
                    vals.append(a/z)
                mean,lo,hi=boot(vals)
                pairrows.append(dict(profile=profile,setting=setting,numerator=left,denominator=right,
                    ratio=mean,low=lo,high=hi,inputs=n))
    tsv('boundary-input-pairs.tsv',inputrows);tsv('boundary-time.tsv',summary);tsv('boundary-policy-pairs.tsv',pairrows)
    tex('boundary-time.tex','lllrrr','Profile & Setting & Policy & Mean (s) & Ratio [95\\% CI] & Reuses',
        [[name(r['profile']),r['setting'].capitalize(),LABELS[r['method']],f'{r["mean_s"]:.4f}',
          '--' if r['method']=='always_rerun' else f'{r["ratio"]:.3f} [{r["ratio_low"]:.3f}, {r["ratio_high"]:.3f}]',
          f'{r["reuses"]}/{r["jobs"]}'] for r in summary])
    matched=[]
    for profile in profiles:
        for setting in ('lower','upper'):
            for entity in sorted({r['entity'] for r in jobs if r['profile']==profile}):
                for rep in range(3):
                    a=next(r for r in jobs if r['profile']==profile and r['setting']==setting and r['entity']==entity and r['repeat']==rep and r['method']=='CAV-Plan')
                    f=next(r for r in jobs if r['profile']==profile and r['setting']==setting and r['entity']==entity and r['repeat']==rep and r['method']=='static')
                    matched.append(dict(profile=profile,setting=setting,entity=entity,repeat=rep,
                        same_choice=a['reused']==f['reused'],
                        same_actions=[o['action'] for o in a['audit']['observations']]==[o['action'] for o in f['audit']['observations']]))
    tsv('boundary-matched-decisions.tsv',matched)
    report=dict(completed=240,scan_cells=108,calibration_observations=24,
        certified_reuses=sum(r['reused'] for r in jobs),native_jobs=sum(not r['reused'] for r in jobs),
        all_correct=True,same_CAV_fixed_choices=sum(r['same_choice'] for r in matched),
        same_CAV_fixed_paths=sum(r['same_actions'] for r in matched),paired_blocks=len(matched),
        same_scan_initial_choice=sum(c['both_check']+c['both_rerun'] for c in choicerows),
        calibration=calibration,choices=choicerows,summary=summary,policy_pairs=pairrows)
    (RUN/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    statements=[f'All 240 results passed the independent consumer checks; {report["certified_reuses"]} used certified candidates and {report["native_jobs"]} used native execution.']
    statements.append(f'CAV-Plan and economic fixed ordering chose the same continuation in {report["same_CAV_fixed_choices"]} of {len(matched)} paired blocks; their acquired action sequences matched in {report["same_CAV_fixed_paths"]}.')
    for profile in profiles:
        boundary=bounds[profile]
        factors=[boundary['settings'][s]['native_factor'] for s in ('lower','upper')]
        statements.append(f'The {name(profile)} timing multipliers were {factors[0]:.4f} and {factors[1]:.4f}.')
    (PAPER/'tables/boundary-findings.tex').write_text('\n'.join(statements)+'\n',encoding='utf-8')

    old=rows(ROOT/'runs/active/fgcs-paper-ready-20261024/sensitivity.jsonl')
    assert len(old)==270
    retained=[]
    for profile in ('sapporo/cold','lowpass/n512-f1/cold'):
        for check in (.5,1,2):
            for rerun in (.25,1,4):
                cells=[r for r in old if r['profile']==profile and r['cost_factor']==check and r['rerun_factor']==rerun]
                assert len(cells)==15
                retained.append(['Sapporo' if profile.startswith('sapporo') else 'Lowpass 512',
                    str(check),str(rerun)]+[f'{max(r["modeled_true_costs"][m]/r["oracle_cost"] for r in cells):.4f}' for m in ('CAV-Plan','static')])
    tex('original-sensitivity.tex','lrrrr','Profile & Check/replay factor & Native factor & CAV-Plan & Economic fixed',retained)
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)},indent=2))
    for r in summary: print(r['profile'],r['setting'],r['method'],round(r['mean_s'],4),round(r['ratio'],3),r['reuses'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,default=RUN)
    parser.add_argument('--paper-dir',type=Path,default=PAPER)
    args=parser.parse_args()
    RUN,PAPER=args.run_dir.resolve(),args.paper_dir.resolve()
    (PAPER/'supplementary-data').mkdir(parents=True,exist_ok=True)
    (PAPER/'tables').mkdir(parents=True,exist_ok=True)
    main()
