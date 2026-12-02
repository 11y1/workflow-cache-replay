"""Audit quotient errors and measure the production fallback against a known optimum."""
import argparse
from collections import defaultdict
from csv import DictWriter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from sciready_cf.active.model import Action, Model
from sciready_cf.active.planner import Planner


def observable(name,parents=()):
    return Action(name,name,'check',tuple(parents),cost=1.)


def zero_mass():
    # After origin=0 all residual states have zero mass. Three equivalent binding
    # violations, one numerical violation and one eligible world remain.
    worlds=((0,'support'),(1,'good'),(2,'num'),(3,'bind'),(4,'bind'),(5,'bind'))
    actions=tuple(observable(n) for n in ('origin','a_numeric','b_binding'))
    model=Model(worlds,(True,True,False,False,False,False),actions,
        {'origin':(1,0,0,0,0,0),'a_numeric':(True,True,False,True,True,True),
         'b_binding':(True,True,True,False,False,False)},(1.,0.,0.,0.,0.,0.))
    raw_states=model.observe(model.initial,'origin',0)
    report={}
    for kind,m in [('raw',model),('compressed',model.compressed())]:
        states=m.observe(m.initial,'origin',0)
        solver=Planner(m)
        try:
            a=solver.choose(states,('origin',),budget=1)
            raw_coverage=sum(model.verdict(model.observe(raw_states,a,model.responses[a][i]))!='defer'
                             for i in raw_states)/len(raw_states)
            coverage=sum(p for _,sub,p in m.branches(states,a) if m.verdict(sub)!='defer')
            report[kind]=dict(states=len(states),choice=a,predicted_conditional_coverage=coverage,
                              coverage_under_raw_uniform=raw_coverage)
        finally:
            solver.close()
    assert report['raw']['choice']=='b_binding' and report['compressed']['choice']=='a_numeric'
    return report


def frozen_errors():
    source=ROOT/'runs/active/fgcs-mechanism-evidence-20261117/representation-jobs.jsonl'
    groups=defaultdict(dict)
    for line in source.read_text('utf-8').splitlines():
        row=json.loads(line)
        if row['method'] in ('raw_exact','compressed_exact') and row['repeat']==0:
            groups[row['key'].rsplit('|',1)[0]][row['method']]=row
    assert len(groups)==540 and all(len(g)==2 for g in groups.values())
    return {k:max(abs(g['raw_exact'][k]-g['compressed_exact'][k]) for g in groups.values())
            for k in ('coverage','expected_actions','expected_spending')} | {'configurations':len(groups)}


def local_model(n,gated):
    # Each metadata combination occurs once with each label. No metadata check,
    # even after all the others, can reveal the Boolean verdict.
    bits=(n//2).bit_length()-1
    sizes=[4 if i<bits-6 else 2 for i in range(6)]
    worlds=tuple((v,*m) for m in product(*(range(size) for size in sizes)) for v in (False,True))
    assert len(worlds)==n
    metadata=[f'meta{i}' for i in range(6)]
    actions=tuple(observable(n) for n in metadata+['read'])+(observable('result',('read',) if gated else ()),)
    responses={name:tuple(w[i+1] for w in worlds) for i,name in enumerate(metadata)}
    labels=tuple(w[0] for w in worlds)
    responses.update(read=('loaded',)*n,result=labels)
    return Model(worlds,labels,actions,responses)


def fallback_value(model,budget):
    solver=Planner(model,max_states=0)
    @lru_cache(None)
    def evaluate(states,done,left):
        if model.verdict(states)!='defer':
            return 1.,0.
        action=solver.choose(states,done,budget=left) if budget is not None else solver.choose(
            states,done,mode='economic',rerun=10.,reuse=0.,certificate=0.)
        if action is None or action=='rerun':
            return 0.,0.
        nxt=tuple(sorted((*done,action)))
        children=[(p,evaluate(sub,nxt,left-1)) for _,sub,p in model.branches(states,action)]
        return sum(p*x[0] for p,x in children),1+sum(p*x[1] for p,x in children)
    try:
        t=time.perf_counter()
        cov,work=evaluate(model.initial,(),budget if budget is not None else 8)
        assert solver.fallback
        return cov,work,time.perf_counter()-t
    finally:
        evaluate.cache_clear()
        solver.close()


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    error=frozen_errors()
    (out/'compression.json').write_text(json.dumps({'frozen':error,'zero_mass':zero_mass()},indent=2),'utf-8')
    rows=[]
    for n in (256,1024,4096):
        for gated in (False,True):
            model=local_model(n,gated)
            assert len(model.compressed().worlds)==n
            minimum=2 if gated else 1
            for budget in (1,2,4,8,None):
                expected,work,elapsed=fallback_value(model,budget)
                row=dict(states=n,dependency='gated' if gated else 'direct',objective='economic' if budget is None else 'budget',
                    budget=budget,forced_coverage=expected,forced_checks=work,forced_traversal_s=elapsed,
                    oracle_coverage=None if budget is None else float(budget>=minimum),oracle_cost=None,forced_cost=None,
                    production_root_action=None,production_fallback=None,production_root_s=None,production_visited=None)
                if budget is None:
                    # All worlds reach a verdict; exactly half then need the native run.
                    assert abs(expected-1)<1e-12
                    row.update(oracle_cost=min(10.,minimum+5.),forced_cost=work+5.)
                if budget in (2,4):
                    normal=Planner(model)
                    try:
                        t=time.perf_counter()
                        action=normal.choose(model.initial,(),budget=budget)
                        row.update(production_root_action=action,production_fallback=normal.fallback,
                            production_root_s=time.perf_counter()-t,production_visited=normal.state_count)
                        if not normal.fallback:
                            assert abs(normal._budget(model.initial,(),float(budget),True)[0]-row['oracle_coverage'])<1e-12
                    finally:
                        normal.close()
                rows.append(row)
                print(n,gated,budget,expected,work,flush=True)
    with (out/'fallback-scale.tsv').open('w',encoding='utf-8',newline='') as f:
        writer=DictWriter(f,fieldnames=list(rows[0]),delimiter='\t')
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'runs/active/fgcs-native-prior-20261120/scale')
    run(p.parse_args().output_dir)
