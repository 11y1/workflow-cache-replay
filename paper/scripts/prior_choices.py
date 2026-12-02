"""Eligibility-prior switches, conditional savings and paired cold job execution."""
import argparse
from csv import DictWriter
from pathlib import Path
import random

import decision_boundaries as d
import compare_reuse_systems as b
import targeted_controls as t
from sciready_cf.active.planner import Planner

ROOT = b.ROOT
OUTPUT = ROOT / 'runs/active/fgcs-native-prior-20261120/prior'
PRIORS = (.01, .025, .05, .075, .10, .15, .20, .25, .30, .40, .50,
          .60, .70, .75, .80, .85, .90, .95, .99)
MIXES = (.1, .5, .9)
PROFILES = ('sapporo', d.PROFILE)
SEED = 20261120


def inputs():
    policies = b.read(d.OUT / 'freeze.json')['policies']
    fit = {r['profile']: r for r in d.records('fit')}
    return {p: (fit[p], policies[p + '/cold']['calibration']) for p in PROFILES}


def checking(record, cal, q, method):
    if method == 'static':
        best = d.select(record, cal, assumed_prior=q)
        return best['expected_cost'] < b.economics(cal)['rerun'] - 1e-12
    model = t.public_model(record, cal, prior_valid=q)
    planner = Planner(model)
    try:
        action = planner.choose(model.initial, (), mode='economic', **b.economics(cal))
        assert not planner.fallback
        return action != 'rerun'
    finally:
        planner.close()


def switch(record, base, q, method):
    # The set of paths that can beat immediate recomputation grows with its price.
    low, high = 0., 1.
    while not checking(record, d.scaled(base, native=high), q, method):
        high *= 2
        if high > 2048:
            raise ValueError('unbracketed native-cost threshold')
    while high-low > 0.0005*high:
        mid = (low+high)/2
        if checking(record, d.scaled(base, native=mid), q, method):
            high = mid
        else:
            low = mid
    return low, high


def table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def curves(out):
    thresholds, savings = [], []
    for profile,(record,base) in inputs().items():
        for q in PRIORS:
            for method in ('CAV-Plan','static'):
                lo,hi = switch(record,base,q,method)
                thresholds.append(dict(profile=profile, method=method, assumed_prior=q,
                    native_multiplier_low=lo, native_multiplier_high=hi, switch_estimate=(hi+lo)/2))
                for factor in ([1.] if profile=='sapporo' else [1.,4.]):
                    fitted=d.scaled(base,native=factor)
                    order=d.select(record,fitted,assumed_prior=q)['order'] if method=='static' else ()
                    for truth in MIXES:
                        v=d.model_summary(record,fitted,method,order,true_entry=base,
                                          assumed_prior=q,true_prior=truth)
                        native=b.economics(base)['rerun']
                        savings.append(dict(profile=profile, method=method, assumed_prior=q,
                            actual_prior=truth,native_price_multiplier=factor, first=v['first_action'],
                            expected_s=v['expected_cost_s'],reference_native_s=native,
                            saving_percent=100*(1-v['expected_cost_s']/native),
                            reuse_probability=v['expected_reuse_probability']))
            print(profile,q,flush=True)
    table(out/'prior-thresholds.tsv',thresholds)
    table(out/'prior-savings.tsv',savings)


def measured(out, pilot=False):
    records = d.records('evaluate')
    profiles = inputs()
    if pilot:
        records=[next(r for r in records if r['profile']==p) for p in PROFILES]
    blocks=[(r,i) for r in records for i in range(1 if pilot else 3)]
    random.Random(SEED).shuffle(blocks)
    dest=out/('pilot' if pilot else 'measured')
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/'jobs.jsonl'
    present={r['key'] for r in b.rows(path)}
    for r,rep in blocks:
        profile=r['profile']
        record,cal=profiles[profile]
        factor=1. if profile=='sapporo' else 4.
        entry=d.scaled(cal,native=factor)
        strategies=['native','prior-.01','prior-.90']
        random.Random(f'{SEED}/{r["entity"]}/{rep}').shuffle(strategies)
        for mode in strategies:
            key=f'{r["entity"]}|{rep}|{mode}'
            if key in present:
                continue
            q=.01 if mode=='prior-.01' else .90
            output=dest/'jobs'/r['entity']/str(rep)/mode
            row=d.job(r,'always_rerun' if mode=='native' else 'CAV-Plan',
                      {'calibration':entry,'static':{'order':[]}},output,assumed_prior=q)
            row.update(key=key,mode=mode,repeat=rep,assumed_prior=None if mode=='native' else q,
                       native_price_multiplier=factor,expected_eligible=True)
            b.append(path,row)
            present.add(key)
            print('job',len(present),'/',len(blocks)*3,key,round(row['wall_s'],3),flush=True)
    assert len(present)==len(blocks)*3


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['curves','pilot','measure'])
    p.add_argument('--output-dir',type=Path,default=OUTPUT)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.task=='curves':
        curves(args.output_dir)
    else:
        measured(args.output_dir,args.task=='pilot')


if __name__=='__main__':
    main()
