"""Recover whole-delivery estimates and all route checks from the archived observations."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ARMS=("fixed","adaptive","native","indexed")
CONDITIONS=("matched","parent")


def enc(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"))+"\n").encode()


def table(out,name,rows):
    with (out/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def analyze(src,out):
    load=lambda name:json.loads((src/name).read_bytes())
    lines=lambda name:[json.loads(x) for x in (src/name).read_bytes().splitlines()]
    rows=lines("jobs.jsonl"); scores=lines("validation.jsonl"); freeze=load("freeze.json")
    reqs=load("requests.json"); reports=load("official-reports.json"); reg=load("registration.json")
    env=load("environment.json")
    assert not env["pilot"] and env["repeats"]==8 and len(rows)==len(scores)==256
    assert len({r["id"] for r in rows})==256 and freeze["epoch"]<=min(r["started_epoch"] for r in rows)
    assert all(x["finished_epoch"]<=y["started_epoch"] for x,y in zip(rows,rows[1:]))
    assert all(p["selection"]["orders_examined"]==120 and not p["selection"]["evaluation_outcomes_used"]
               for p in freeze["profiles"].values())
    by=defaultdict(dict)
    positions=defaultdict(list)
    for r,v in zip(rows,scores):
        key=r["key"]; req=reqs[key]; src_reports=reports[req["engine"]]
        correct=src_reports[req["action"]]; parent=src_reports[req["parent"]]
        assert correct["action"]!=parent["action"] and correct["step"] and parent["step"] is None
        assert req["file"] in [o[0] for o in correct["outputs"]] and req["file"] in [o[0] for o in parent["outputs"]]
        correct_sha=hashlib.sha256(enc(correct)).hexdigest()
        assert v["passed"] and v["job"]==r["id"] and v["report"]==correct_sha and v["mask"]==req["mask_sha256"]
        assert r["consumer"]["report_sha256"]==correct_sha and r["consumer"]["mask_sha256"]==req["mask_sha256"]
        assert r["consumer"]["action"]==correct["action"] and r["consumer"]["bytes"]==req["size"]
        if r["arm"] in ("fixed","adaptive"):
            audit=r["audit"]
            if r["route"]=="reuse":
                assert r["condition"]=="matched" and audit["certificate"]=="accept"
                assert all(o["passed"] for o in audit["observations"]) and len(audit["observations"])==5
            elif audit["reason"]=="rejected":
                assert r["condition"]=="parent" and audit["certificate"]=="reject"
                assert any(not o["passed"] for o in audit["observations"])
            else:
                assert r["route"]=="regenerate" and audit["reason"]=="economic"
        by[key,r["condition"],r["repeat"]][r["arm"]]=r
        positions[key,r["condition"],r["arm"]].append(r["position"])
    assert all(Counter(p)=={0:2,1:2,2:2,3:2} for p in positions.values())
    assert len(by)==64 and all(set(v)==set(ARMS) and len({r["block"] for r in v.values()})==1 for v in by.values())
    out.mkdir(parents=True,exist_ok=True)
    pairs=[]
    def sequence(r):
        return ",".join(o["check"] for o in r["audit"]["observations"])
    for (key,c,rep),v in sorted(by.items()):
        f,a=v["fixed"],v["adaptive"]
        pairs.append(dict(key=key,condition=c,repeat=rep,
            **{m+"_ms":1000*v[m]["seconds"] for m in ARMS},
            diff_ms=1000*(a["seconds"]-f["seconds"]),
            **{m+"_reason":v[m]["audit"]["reason"] for m in ARMS[:2]},
            **{m+"_route":v[m]["route"] for m in ARMS[:2]},
            **{m+"_sequence":sequence(v[m]) for m in ARMS[:2]},
            **{m+"_audit_replay_bytes":v[m]["audit"]["acquire_bytes"]+v[m]["audit"]["replay_bytes"] for m in ARMS[:2]}))
    table(out,"pairs.tsv",pairs)
    cases=[]
    for key in sorted({p["key"] for p in pairs}):
        for c in CONDITIONS:
            b=[p for p in pairs if p["key"]==key and p["condition"]==c]; assert len(b)==8
            cases.append(dict(key=key,condition=c,blocks=8,**{m+"_ms":mean(p[m+"_ms"] for p in b) for m in ARMS},
                diff_ms=mean(p["diff_ms"] for p in b),
                **{m+"_reuses":sum(p[m+"_route"]=="reuse" for p in b) for m in ARMS[:2]},
                **{m+"_rejects":sum(p[m+"_reason"]=="rejected" for p in b) for m in ARMS[:2]},
                **{m+"_economic":sum(p[m+"_reason"]=="economic" for p in b) for m in ARMS[:2]},
                same_order=sum(p["fixed_sequence"]==p["adaptive_sequence"] for p in b)))
    table(out,"by-action.tsv",cases)
    summary={}
    for c in CONDITIONS:
        b=[r for r in cases if r["condition"]==c]
        summary[c]=dict(**{m+"_ms":mean(r[m+"_ms"] for r in b) for m in ARMS},
            adaptive_minus_fixed_ms=mean(r["diff_ms"] for r in b),
            range_of_action_differences_ms=[min(r["diff_ms"] for r in b),max(r["diff_ms"] for r in b)],
            **{m+"_"+suffix:sum(r[m+"_"+suffix] for r in b) for m in ARMS[:2] for suffix in ("reuses","rejects","economic")},
            same_route=sum(p["fixed_route"]==p["adaptive_route"] for p in pairs if p["condition"]==c),
            same_order=sum(r["same_order"] for r in b))
    keys=sorted({p["key"] for p in pairs})
    times=[reg[k]["seconds"]*1000 for k in keys]
    summary.update(formal_jobs=len(rows),blocks=len(by),targets=keys,setup_ms=dict(mean=mean(times),range=[min(times),max(times)],
                   by_request={k:reg[k]["seconds"]*1000 for k in keys}),
                   written_mask_bytes=sum(v["size"] for v in scores))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    return summary


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records",type=Path,default=HERE/"records")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    print(json.dumps(analyze(args.records,args.out),indent=2))
