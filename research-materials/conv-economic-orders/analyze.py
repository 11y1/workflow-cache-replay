"""Reproduce the paired whole-job estimates and source tables for Figure 2."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("fixed","adaptive","native","reference_delivery")
CONTEXTS = ("cold","warm_inputs")


def read_rows(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def write_table(path, rows):
    with path.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def profile_key(profile):
    return tuple(map(int,re.findall(r"\d+",profile)))


def summarize(records,out):
    jobs=read_rows(records/"jobs.jsonl.gz")
    checks=read_rows(records/"validation.jsonl.gz")
    builds=read_rows(records/"builds.jsonl.gz")
    frozen=json.loads((records/"order-freeze.json").read_bytes())
    assert len(jobs)==768 and len(checks)==len(jobs) and len(builds)==24
    assert len({r["id"] for r in jobs})==len(jobs)
    assert all(j["id"]==v["job"] and j["route"]==v["route"] and v["consumer_verified"]
               for j,v in zip(jobs,checks))
    assert frozen["frozen_epoch"] < min(b["started_epoch"] for b in builds)
    assert max(b["finished_epoch"] for b in builds) < min(j["started_epoch"] for j in jobs)
    assert set(frozen["fit_ids"]).isdisjoint(j["case_id"] for j in jobs)
    assert all(a["finished_epoch"]<=b["started_epoch"] for a,b in zip(jobs,jobs[1:]))
    assert len({b["receipt_sha256"] for b in builds})==24
    positions=defaultdict(list)
    blocks=defaultdict(dict)
    for r in jobs:
        key=(r["profile"],r["case_id"],r["context"])
        positions[key,r["method"]].append(r["position"])
        blocks[key+(r["repeat"],)][r["method"]]=r
    assert len(blocks)==192 and all(sorted(x)==[0,1,2,3] for x in positions.values())
    pairs=[]
    for (profile,case,context,rep),arms in sorted(blocks.items()):
        assert set(arms)==set(ARMS) and len({a["block"] for a in arms.values()})==1
        fixed,adaptive=[arms[a] for a in ARMS[:2]]
        def sequence(row):
            return ",".join(a["action"] for a in row["audit"]["observations"])
        a,b=fixed["audit"],adaptive["audit"]
        pairs.append(dict(profile=profile,case_id=case,context=context,repeat=rep,
                          **{n+"_s":arms[n]["wall_s"] for n in ARMS},
                          fixed_route=fixed["route"], adaptive_route=adaptive["route"],
                          fixed_actions=sequence(fixed),adaptive_actions=sequence(adaptive),
                          fixed_bytes=a["bytes_read"],adaptive_bytes=b["bytes_read"],
                          fixed_plan_ms=a["planning_s"]*1000,adaptive_plan_ms=b["planning_s"]*1000))
    out.mkdir(parents=True,exist_ok=True)
    write_table(out/"paired-blocks.tsv",pairs)
    inputs=[]
    groups=defaultdict(list)
    for r in pairs:
        groups[r["profile"],r["case_id"],r["context"]].append(r)
    for (p,i,c),group in groups.items():
        assert len(group)==4
        mu={m:mean(r[m+"_s"] for r in group) for m in ARMS}
        inputs.append(dict(profile=p,case_id=i,context=c,**{m+"_s":v for m,v in mu.items()},
                      **{m+"_to_native":mu[m]/mu["native"] for m in ARMS if m!="native"},
                      adaptive_minus_fixed_ms=1000*(mu["adaptive"]-mu["fixed"]),
                      adaptive_to_fixed=mu["adaptive"]/mu["fixed"],
                      **{m+"_reuses":sum(r[m+"_route"]=="certified_fft" for r in group) for m in ARMS[:2]}))
    write_table(out/"by-input.tsv",inputs)
    profiles=sorted({r["profile"] for r in inputs},key=profile_key)
    metrics=("adaptive_minus_fixed_ms","adaptive_to_fixed","fixed_to_native","adaptive_to_native","reference_delivery_to_native")
    settings=[]
    for p in profiles:
        for c in CONTEXTS:
            group=[r for r in inputs if (r["profile"],r["context"])==(p,c)]
            assert len(group)==4
            settings.append(dict(profile=p,context=c,
                **{k:sum(r[k] for r in group) for k in ("fixed_reuses","adaptive_reuses")},
                **{k:mean(r[k] for r in group) for k in metrics},
                **{a+"_ms":1000*mean(r[a+"_s"] for r in group) for a in ARMS}))
    write_table(out/"by-setting.tsv",settings)
    rng=np.random.default_rng(882742)
    draw=rng.integers(0,4,size=(10000,6,4))
    estimates={}
    for metric in metrics:
        cells=[]
        for p in profiles:
            ids=sorted({r["case_id"] for r in inputs if r["profile"]==p})
            cells.append([mean(r[metric] for r in inputs if r["case_id"]==i) for i in ids])
        v=np.asarray(cells)
        samples=v[np.arange(6)[None,:,None],draw].mean(axis=(1,2))
        lo,hi=np.quantile(samples,[.025,.975])
        estimates[metric]=dict(mean=float(v.mean()),lo95=float(lo),hi95=float(hi))
    route_counts=Counter((r["fixed_route"],r["adaptive_route"]) for r in pairs)
    same_route=sum(n for (f,a),n in route_counts.items() if f==a)
    selected=list(frozen["orders"].values())
    summary=dict(jobs=len(jobs),blocks=len(pairs),inputs=24,settings=12,
        estimates=estimates,matched_routes=same_route,
        route_counts={f+"/"+a:n for (f,a),n in route_counts.items()},
        matched_action_sequences=sum(r["fixed_actions"]==r["adaptive_actions"] for r in pairs),
        matched_bytes=sum(r["fixed_bytes"]==r["adaptive_bytes"] for r in pairs),
        reuse_blocks={m:sum(r[m+"_route"]=="certified_fft" for r in pairs) for m in ARMS[:2]},
        planner_limits=sum(bool(r["audit"]["planner_fallback"]) for r in jobs if r["audit"]),
        plan_ms={m:mean(r[m+"_plan_ms"] for r in pairs) for m in ARMS[:2]},
        service_seconds={m:sum(r[m+"_s"] for r in pairs) for m in ARMS},
        setup_seconds=sum(b["process_wall_s"] for b in builds),
        selection_seconds=sum(r["wall_s"] for r in selected),checked=len(checks),
        worst_full_or_padding_error=max(max(r["max_residual"],r["max_padding"])/r["reference_scale"] for r in checks))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    return summary


def sequencing(seq,setup,out):
    with seq.open(encoding="utf-8-sig",newline="") as s:
        times=list(csv.DictReader(s,delimiter="\t"))
    setup_rows=[json.loads(line) for line in setup.read_text(encoding="utf8").splitlines()]
    b={r["accession"]:r["wall_s"] for r in setup_rows}
    acc=sorted(b)
    assert len(acc)==6 and len(times)==12
    indiv=[]
    for m in ("fixed","adaptive"):
        for i in acc:
            eligible,omitted=[next(r for r in times if r["condition"]==condition and r["accession"]==i)
                              for condition in ("eligible","omitted")]
            gain=float(eligible["native_s"])-float(eligible[m+"_s"])
            loss=float(omitted[m+"_s"])-float(omitted["native_s"])
            indiv.append(dict(method=m,input=i,gain_s=gain,loss_s=loss,setup_s=b[i],
                              crossing=loss/(gain+loss)))
    write_table(out/"sequencing-input-effects.tsv",indiv)
    rows=[]
    for m in ("fixed","adaptive"):
        group=[r for r in indiv if r["method"]==m]
        g,l,s=[mean(r[k] for r in group) for k in ("gain_s","loss_s","setup_s")]
        for n in (0,5):
            # 0 denotes an existing reference with no setup charged to this decision.
            charge=s/n if n else 0.
            rows.append(dict(method=m,deliveries_per_build=n,eligible_gain_s=g,omission_loss_s=l,
                             mean_build_s=s,charge_per_job_s=charge,crossing=(l+charge)/(g+l)))
    write_table(out/"sequencing-mix.tsv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=Path,default=HERE/"records")
    parser.add_argument("--sequencing",type=Path,default=HERE.parent/"seq-four-file-policies/analysis/by-input.tsv")
    parser.add_argument("--setup",type=Path,default=HERE.parent/"seq-completeness/results/setup.jsonl")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=summarize(args.records,args.out)
    sequencing(args.sequencing,args.setup,args.out)
    print(json.dumps(result,indent=2))
