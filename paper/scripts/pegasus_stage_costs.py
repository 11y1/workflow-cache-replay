"""Reconcile retained Pegasus kickstart durations with complete batch timers."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import statistics as st
import yaml


def extract(root,out,economic=False):
    batches=[];jobs=[]
    for directory in sorted(root.glob('*_*_*' if economic else 'r*_*')):
        record=json.loads((directory/'result.json').read_text())
        groups=defaultdict(float);counts=Counter()
        for path in sorted((directory/'submit/run').rglob('*.out.000')):
            data=yaml.safe_load(path.read_text())
            invocation=data[0]
            name=path.name.removesuffix('.out.000')
            category=next((group for prefix,group in [('worker_','compute'),('decision_','compute'),('stage_in_','stage_in'),
                ('stage_out_','stage_out'),('register_','registration'),('create_dir_','directory')]
                if name.startswith(prefix)),None)
            assert category is not None,(name,path)
            duration=float(invocation['duration']);groups[category]+=duration;counts[category]+=1
            jobs.append(dict(batch=directory.name,job=name,category=category,duration_s=duration,
                             source=str(path.relative_to(root)),start=str(invocation['start'])))
        metrics=list((directory/'submit/run').glob('*.metrics'))
        metric=json.loads(metrics[0].read_text());assert sum(counts.values())==metric['wf_metrics']['total_jobs']
        execution=record['execution']['wall_s'];unattributed=execution-sum(groups.values())
        assert unattributed>=0
        batches.append(dict(batch=directory.name,strategy=record['mode'] if economic else directory.name.split('_',1)[1],
            complete_s=record['wall_s'],preparation_s=record['preparation_s'],integrity_s=record['integrity']['wall_s'],
            planning_s=record['planning']['wall_s'],execution_s=execution,
            job_groups_s=dict(groups),job_counts=dict(counts),launcher_and_postscript_s=unattributed))
    assert len(batches)==(36 if economic else 12)
    out.mkdir(parents=True,exist_ok=True)
    (out/('pegasus-economic-stages.json' if economic else 'pegasus-stages.json')).write_text(json.dumps(dict(batches=batches,jobs=jobs,
        residual='execution timer minus sum of sequential kickstart invocation durations; includes exit-code postscripts, launcher and gaps'),indent=2))
    for strategy in (('native','audit','fixed','adaptive') if economic else ('native','resume','contract','adaptive')):
        rows=[r for r in batches if r['strategy']==strategy]
        print(strategy,{g:round(st.mean(r['job_groups_s'].get(g,0) for r in rows),3) for g in ['compute','stage_in','stage_out','registration','directory']},
              'residual',round(st.mean(r['launcher_and_postscript_s'] for r in rows),3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--economic',action='store_true')
    a=p.parse_args();extract(a.root,a.out,a.economic)
