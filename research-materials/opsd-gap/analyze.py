"""Reconstruct paired costs, first-use totals, and conditional choices from scored requests."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import permutations
import json
from pathlib import Path
from statistics import mean

from policy import Gap

HERE=Path(__file__).resolve().parent
ARMS=("point_fixed","point_adaptive","fixed","adaptive","direct","registered")

def data(path):
    return json.loads(gzip.decompress(path.read_bytes()))

def lines(path):
    return [json.loads(s) for s in gzip.decompress(path.read_bytes()).splitlines()]

def table(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader();writer.writerows(rows)

def calc(records,source,out):
    out.mkdir(parents=True,exist_ok=True)
    metrics=[]; monthly=[]; timing=[]; cost_groups=defaultdict(list)
    effects=[]; branch_examples={}; setup=[]; sample=[]; tables={}; all_jobs=0
    for n in (15,30,60):
        base=records/str(n); model=Gap(60//n)
        freeze=json.loads((base/"freeze.json").read_bytes())
        env=json.loads((base/"environment.json").read_bytes())
        assert freeze["epoch"]<=env["scoring_started_epoch"] and not env["pilot"]
        assert freeze["point"]["orders_examined"]==freeze["unrestricted"]["orders_examined"]==24
        reqs=[r for r in data(source/str(n)/"requests.json.gz") if not r["month"].startswith("2016")]
        raw=lines(base/"jobs.jsonl.gz");scores=lines(base/"validation.jsonl.gz")
        assert len(reqs)*3*4*6==len(raw)==len(scores);all_jobs+=len(raw)
        by=defaultdict(dict);positions=defaultdict(Counter)
        for j,sc in zip(raw,scores):
            r=reqs[j["target"]]
            assert sc==dict(id=j["id"],ok=True,sha=j["receipt"]) and j["ns"]>=j["reg_ns"]>=0
            assert j["area"]==r["area"] and j["utc"]==r["utc"] and j["month"]==r["month"]
            assert (j["reg_ns"]>0)==(j["arm"]=="registered" and j["use"]==1)
            assert j["value"]==(None if r["native"] is None else round(r["native"],4))
            assert j["accept"]==(r["native"] is not None)
            by[j["target"],j["rep"],j["arm"]][j["use"]]=j
            if j["use"]==1:positions[j["arm"]][j["position"]]+=1
        assert all(max([c[i] for i in range(6)])-min([c[i] for i in range(6)])<=1 for c in positions.values())
        counts=Counter(); options=set(permutations(range(4))); branch=defaultdict(dict); target_rows=[]
        for i,r in enumerate(reqs):
            m=r["month"]; expected=r["native"]
            agree=(expected is None and r["published"] is None or expected is not None and r["published"] is not None and abs(r["published"]-expected)<=0.000051)
            sample.append(dict(minutes=n,area=r["area"],utc=r["utc"],month=m,gap_slots=r["end"]-r["start"]+1,
                               proposal_mw=r["proposal"],native_mw=expected,published_mw=r["published"],published_agrees=agree))
            assert len({j["receipt"] for rep in range(3) for arm in ARMS for j in by[i,rep,arm].values()})==1
            method={}
            for arm in ARMS:
                series=[by[i,rep,arm] for rep in range(3)]
                assert all(set(s)=={1,2,3,4} for s in series)
                path=series[0][1]["ops"]; dec=series[0][1]["decisions"]
                if arm!="registered":
                    assert all(j["ops"]==path and j["decisions"]==dec for s in series for j in s.values())
                else: assert all(s[k]["ops"]==[] for s in series for k in (2,3,4))
                a=dict(minutes=n,month=m,area=r["area"],utc=r["utc"],arm=arm,
                       first_ms=mean(s[1]["ns"] for s in series)/1e6,
                       later_ms=mean(s[k]["ns"] for s in series for k in (2,3,4))/1e6,
                       four_ms=mean(sum(j["ns"] for j in s.values()) for s in series)/1e6,
                       setup_ms=mean(s[1]["reg_ns"] for s in series)/1e6,
                       probes=len(path),ops=",".join(str(v) for v in path))
                target_rows.append(a);metrics.append(a);method[arm]=a
                if arm=="point_adaptive":
                    for state,act in dec:
                        if act.isdigit():
                            enabled=model.relevant(tuple(-1 if v=="u" else int(v) for v in state))
                            options={o for o in options if next(x for x in o if x in enabled)==int(act)}
                    for (s,act),(t,nxt) in zip(dec,dec[1:]):
                        if act.isdigit() and nxt.isdigit():
                            branch[s,act][t[int(act)]]=(nxt,r["area"],r["utc"])
            for pair in (("point_fixed","point_adaptive"),("fixed","adaptive")):
                f,a=pair
                counts[(a,"different")]+=int(method[f]["ops"]!=method[a]["ops"])
                counts[(a,"saved")]+=method[f]["probes"]-method[a]["probes"]
                counts[(a,"window")]+=int(method[a]["ops"]=="window")
            counts["fixedwindow"]+=int(method["fixed"]["ops"]=="window")
        branch_examples[str(n)]=[dict(state=s,check=act,outcomes=b) for (s,act),b in branch.items()
                                 if len({row[0] for row in b.values()})>1]
        tables[str(n)]=dict(targets=len(reqs),months=len({r["month"] for r in reqs}),areas=len({r["area"] for r in reqs}),
              filled=sum(r["native"] is not None for r in reqs),diff_point=counts["point_adaptive","different"],
              saved_point=counts["point_adaptive","saved"],diff_any=counts["adaptive","different"],
              adaptive_window=counts["adaptive","window"],fixed_window=counts["fixedwindow"],
              priorities_compatible=len(options),branching_states=len(branch_examples[str(n)]),
              development=freeze["calibrated_on"],price_probes=freeze["price_probes"])
        for mode in ("point","unrestricted"):
            for arm in ("fixed","adaptive"):
                order = ",".join(map(str, freeze[mode]["order"])) if arm == "fixed" else "conditional"
                setup.append(dict(minutes=n,mode=mode,arm=arm,
                                  compile_ms=1000*freeze[mode][arm+"_setup_s"],order=order))
        for m in sorted({r["month"] for r in reqs}):
            for arm in ARMS:
                group=[r for r in target_rows if r["month"]==m and r["arm"]==arm]
                row=dict(minutes=n,month=m,arm=arm,targets=len(group),
                         **{k:mean(r[k] for r in group) for k in ("first_ms","later_ms","four_ms","setup_ms","probes")})
                monthly.append(row)
        for arm in ARMS:
            with_arm=[r for r in monthly if r["minutes"]==n and r["arm"]==arm]
            row=dict(minutes=n,arm=arm,**{k:mean(r[k] for r in with_arm) for k in ("first_ms","later_ms","four_ms","setup_ms","probes")})
            timing.append(row);cost_groups[arm].append(row)
        for prefix in ("point_",""):
            for m in sorted({r["month"] for r in reqs}):
                f,a=({r["arm"]:r for r in monthly if r["minutes"]==n and r["month"]==m}[prefix+k] for k in ("fixed","adaptive"))
                effects.append(dict(minutes=n,month=m,mode="segment" if prefix else "range",
                                    **{k:a[k]-f[k] for k in ("first_ms","later_ms","four_ms","probes")}))
    for arm,group in cost_groups.items():
        timing.append(dict(minutes="equal-resolution",arm=arm,**{k:mean(r[k] for r in group) for k in ("first_ms","later_ms","four_ms","setup_ms","probes")}))
    summary=dict(formal_jobs=all_jobs,targets=len(sample),areas=len({r["area"] for r in sample}),
                 months=len({r["month"] for r in sample}),filled=sum(r["native_mw"] is not None for r in sample),
                 publication_matches=sum(r["published_agrees"] for r in sample),by_resolution=tables,branches=branch_examples)
    table(out/"targets.tsv",sample);table(out/"per-target.tsv",metrics);table(out/"per-month.tsv",monthly)
    table(out/"delivery-times.tsv",timing);table(out/"paired-effects.tsv",effects);table(out/"policy-setup.tsv",setup)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    return summary

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--records",type=Path,default=HERE/"records")
    ap.add_argument("--data",type=Path,default=HERE/"data");ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();print(json.dumps(calc(a.records,a.data,a.out),indent=1))
