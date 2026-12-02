"""Reconcile existing evidence and export the bounded revision's added tables."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'paper'
RUN=ROOT/'runs/active/contract-boundary-20261114/matched-paths-v2'


def rows(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream,delimiter='\t'))


def tsv(path,data):
    with path.open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(data[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(data)


def table(path,columns,header,data):
    lines=[r'\begin{tabular}{@{}'+columns+r'@{}}',r'\toprule',' & '.join(header)+r' \\',r'\midrule']
    lines.extend(' & '.join(map(str,row))+r' \\' for row in data)
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def export_noise(noise,export,tables):
    assert len(noise)==360
    confusion=[]
    for factor in (.1,1.,10.):
        group=[r for r in noise if float(r['tolerance_factor'])==factor]
        assert len(group)==120
        for name,field in [('Declared','declared_decision'),('Original','original_decision')]:
            counts=Counter((r[field],r['policy_decision']) for r in group)
            assert set(counts)<={('accept','accept'),('accept','reject'),('reject','accept'),('reject','reject')}
            tp,fn=counts['accept','accept'],counts['accept','reject']
            fp,tn=counts['reject','accept'],counts['reject','reject']
            confusion.append(dict(tolerance_factor=factor,reference=name,audits=120,
                eligible=tp+fn,ineligible=tn+fp,true_accept=tp,true_reject=tn,
                false_accept=fp,false_reject=fn,
                false_accept_rate=fp/(tn+fp) if tn+fp else 'NA',
                false_reject_rate=fn/(tp+fn) if tp+fn else 'NA'))
    assert all(r['false_accept']==r['false_reject']==0 for r in confusion if r['reference']=='Declared')
    original=[r for r in confusion if r['reference']=='Original']
    assert [(r['false_accept'],r['false_reject']) for r in original]==[(0,48),(0,0),(48,0)]
    assert all(r['eligible']==72 and r['ineligible']==48 for r in original)
    tsv(export/'robustness-confusion.tsv',confusion)
    table(tables/'robustness-noise.tex','rlrrrrrr',
          ['Factor','Reference','Eligible','Ineligible','TP','TN','FP','FN'],
          [(f"{r['tolerance_factor']:g}",r['reference'],r['eligible'],r['ineligible'],r['true_accept'],r['true_reject'],r['false_accept'],r['false_reject']) for r in confusion])
    return confusion


def main():
    export=PAPER/'supplementary-data'
    noise=export_noise(rows(export/'robustness-noise.tsv'),export,PAPER/'tables')
    summary=json.loads((RUN/'analysis.json').read_text(encoding='utf-8'))
    table(PAPER/'tables/path-timing.tex','lllrrl',
          ['Cohort','Budget','Context','CAV-Plan','Fixed','Fixed minus CAV-Plan'],
          [('D' if r['cohort']=='difference' else 'C','3 actions' if r['metric']=='unit' else 'Half cost',
            r['cache_mode'].capitalize(),f"{r['adaptive_s']*1000:.3f}",f"{r['fixed_s']*1000:.3f}",
            f"{r['fixed_minus_adaptive_s']*1000:.3f} [{r['difference_ci_low_s']*1000:.3f}, {r['difference_ci_high_s']*1000:.3f}]") for r in summary['summaries']])
    records=[json.loads(line) for line in (RUN/'audits.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(records)==summary['rows']==3120
    assert summary['paired_blocks']==1560 and summary['decision_mismatches']==0
    path_by_request={}
    read_by_request={}
    for r in records:
        key=r['task_id'],r['metric'],r['result']['method']
        path=r['result']['action_path']
        assert key not in path_by_request or path_by_request[key]==path
        path_by_request[key]=path
        value=r['result']
        assert value['bytes_read']==value['acquisition_bytes']+value['replay_bytes']
        read_by_request[key+(r['cache_mode'],r['repeat'])]=value
    for key in path_by_request:
        for repeat in range(3):
            cold=read_by_request[key+('cold',repeat)]
            warm=read_by_request[key+('preloaded',repeat)]
            assert cold['replay_bytes']==warm['replay_bytes']
            assert cold['acquisition_bytes']>=warm['acquisition_bytes']
    budget=rows(export/'core-stopping-pairs.tsv')
    assert len(budget)==110592 and all(r['decision']==r['cav_decision'] for r in budget)
    assert len({(r['metric'],r['budget_index']) for r in budget})==18
    engine=rows(export/'engine-economic-policy-pairs.tsv')
    # Inspect explicit names before using a field: schemas are retained, not guessed.
    validation=dict(path_audits=len(records),path_pairs=summary['paired_blocks'],
        path_decision_mismatches=summary['decision_mismatches'],cache_path_invariance=True,
        fresh_replay_bytes_invariant=True,common_stop_audits=len(budget),budget_points=18,
        noise_audits=360,noise_confusion=noise,engine_pair_rows=len(engine),engine_columns=list(engine[0]))
    assert len(engine)==216
    assert all(r['same_continuation']=='True' and r['same_decision']=='True' for r in engine)
    validation['engine_same_continuation']=216
    validation['engine_same_decision']=216
    scaling=json.loads((ROOT/'runs/active/formal-20261023/scaling.json').read_text(encoding='utf-8'))
    assert scaling['matrix_complete'] and scaling['unique_completed']==112
    assert len(scaling['measurements'])==112
    validation['scaling_measurements']=112
    validation['scaling_max_uncompressed_worlds']=max(r['uncompressed_worlds'] for r in scaling['measurements'])
    assert validation['scaling_max_uncompressed_worlds']==256
    shutil.copyfile(ROOT/'runs/active/formal-20261023/scaling.json',export/'scaling-core-112.json')
    shutil.copyfile(RUN/'freeze.json',export/'path-timing-freeze.json')
    for name in ('run-summary.json','pilot-summary.json'):
        shutil.copyfile(RUN/name,export/('path-timing-'+name))
    # Preserve every formal audit and certificate in the review package.
    raw=(RUN/'audits.jsonl').read_bytes()
    (export/'path-timing-audits.jsonl.gz').write_bytes(gzip.compress(raw,mtime=0))
    assert gzip.decompress((export/'path-timing-audits.jsonl.gz').read_bytes())==raw
    (export/'revision-validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
