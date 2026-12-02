"""Time complete local deliveries and per-target registration lifecycles."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import random
from statistics import median
import struct
import sys
from time import perf_counter_ns, time

from itertools import product
from policy import Gap, compile_tables, tag

HERE=Path(__file__).resolve().parent
ARMS=("point_fixed","point_adaptive","fixed","adaptive","direct","registered")
SEED=20261127
ONE=struct.Struct("<d")

def encoded(obj):
    return (json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()

def load_zip(path):
    return json.loads(gzip.decompress(path.read_bytes()))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def point(f,h,i,model):
    offsets=model.windows[i]
    f.seek((h+min(offsets))*8)
    vals=struct.unpack("<"+"d"*model.size,f.read(8*model.size))
    return dict(zip(sorted(offsets),vals))

def window(f,h,model,check_target=True):
    width=model.size*2
    f.seek((h-width)*8)
    vals=struct.unpack("<"+"d"*(2*width+1),f.read(8*(2*width+1)))
    if check_target and not math.isnan(vals[width]): raise ValueError("target timestamp is present")
    return {i:vals[i+width] for i in range(-width,width+1) if i}

def point_values(values,model):
    return tuple(-1 if offsets[0] not in values else
                 next((j for j,offset in enumerate(offsets,1) if math.isfinite(values[offset])),0)
                 for offsets in model.windows.values())

def make_answer(req, bounds, values):
    value=None
    if bounds:
        left,right=bounds
        a=values[left]; b=values[right]
        value=a+(b-a)*(-left)/(right-left)
    agrees=value is not None and math.isclose(value,req["proposal"],rel_tol=0,abs_tol=1e-7)
    return dict(area=req["area"],utc=req["utc"],source=req["pin"],proposal_mw=req["proposal"],
                accept=agrees,load_mw=None if value is None else round(value,4))

def validate_source(req,path,arm,policy,model):
    """Independent second open; replay the recorded operations and verify all values."""
    h=req["hour"]; ops=[]; first={}; decisions=[]
    with path.open("rb") as f:
        while (bounds:=model.result(point_values(first,model))) is None:
            state=point_values(first,model)
            action="window" if arm=="direct" else policy[tag(state)]
            decisions.append([tag(state),action])
            if action=="window":
                first.update(window(f,h,model));ops.append("window")
            else:
                indices=[i for i in range(4) if state[i]<0] if action=="scan" else [int(action)]
                for i in indices:
                    first.update(point(f,h,i,model));ops.append(i)
    with path.open("rb") as other:
        replay={}
        for op in ops:
            if op=="window":replay.update(window(other,h,model))
            else:replay.update(point(other,h,op,model))
    if (model.result(point_values(replay,model))!=bounds or
        any(ONE.pack(v)!=ONE.pack(replay[k]) for k,v in first.items())):
        raise ValueError("source evidence changed during replay")
    return make_answer(req,bounds,replay),ops,decisions

def store_sources(folder, data):
    folder.mkdir()
    pins={}
    for name,series in load_zip(data/"source-hours.json.gz").items():
        raw=struct.pack("<"+"d"*len(series),*(math.nan if x is None else x for x in series))
        (folder/name).write_bytes(raw);pins[name]=digest(raw)
    return pins

def fit(development,probes,folder,model):
    samples={k:[] for k in ("0","1","2","3","window")};patterns=Counter()
    for req in development:
        p=folder/req["partition"];h=req["hour"]
        with p.open("rb") as f:
            patterns[point_values(window(f,h,model),model)]+=1
    for req in probes:
        p=folder/req["partition"];h=req["hour"]
        order=list(samples)
        random.Random(req["utc"]+req["area"]).shuffle(order)
        for rep in range(3):
            for key in order:
                with p.open("rb") as f, p.open("rb") as replay:
                    fn=(lambda stream:window(stream,h,model,False)) if key=="window" else (lambda stream:point(stream,h,int(key),model))
                    start=perf_counter_ns()
                    for _ in range(24):
                        fn(f);fn(replay)
                    samples[key].append((perf_counter_ns()-start)/24)
    prices=dict(point=[median(samples[str(i)]) for i in range(4)],**{"range":median(samples["window"])})
    weights=[16/len(model.worlds)+patterns[w] for w in model.worlds]
    return dict(prices_ns=prices,weights=weights,calibrated_on=len(development),price_probes=len(probes),
                measured_ns=samples,point=compile_tables(model,weights,prices,False),
                unrestricted=compile_tables(model,weights,prices,True),epoch=time(),size=model.size)

def service(req,arm,state,first,registry,delivery,source,freeze,model):
    ops=[]; decisions=[]; setup=0
    start=perf_counter_ns()
    if arm=="registered":
        if first:
            t=perf_counter_ns()
            answer,ops,decisions=validate_source(req,source,"direct",None,model)
            payload=encoded(answer)
            registry.write_bytes(payload)
            state["pin"]=digest(payload)
            setup=perf_counter_ns()-t
        else:
            payload=registry.read_bytes()
            if digest(payload)!=state["pin"]: raise ValueError("registry identity")
            answer=json.loads(payload)
            if (answer["source"],answer["utc"],answer["proposal_mw"])!=(req["pin"],req["utc"],req["proposal"]):
                raise ValueError("registered request mismatch")
    else:
        policy=None
        if arm!="direct":
            tables=freeze["point" if arm.startswith("point_") else "unrestricted"]
            policy=tables[arm.removeprefix("point_")]
        answer,ops,decisions=validate_source(req,source,arm,policy,model)
        payload=encoded(answer)
    delivery.write_bytes(payload)
    received=delivery.read_bytes()
    consumed=json.loads(received)
    receipt=digest(received)
    if consumed["utc"]!=req["utc"] or consumed["area"]!=req["area"]: raise ValueError("client binding")
    return dict(ns=perf_counter_ns()-start,reg_ns=setup,ops=ops,decisions=decisions,receipt=receipt,
                accept=consumed["accept"],value=consumed["load_mw"])

def run(args):
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    model=Gap(60//args.minutes)
    begin=perf_counter_ns()
    for s in product(range(-1,model.size+1),repeat=4):
        model.result(s)
    common_s=(perf_counter_ns()-begin)/1e9
    folder=args.data/str(args.minutes)
    files=out/"source";pins=store_sources(files,folder)
    data=load_zip(folder/"requests.json.gz")
    dev=[r for r in data if r["month"][:4]=="2016"]
    evaluation=dev[:8] if args.pilot else [r for r in data if r["month"][:4]!="2016"]
    rec=out/"records";rec.mkdir()
    if args.freeze is None: frozen=fit(dev,load_zip(folder/"price-probes.json.gz"),files,model)
    else: frozen=json.loads(args.freeze.read_bytes())
    (rec/"freeze.json").write_bytes(encoded(frozen))
    assert frozen["size"]==model.size
    env=dict(python=sys.version,platform=platform.platform(),seed=SEED,pilot=args.pilot,pins=pins,
             minutes=args.minutes,verdict_table_setup_s=common_s,scoring_started_epoch=time())
    (rec/"environment.json").write_bytes(encoded(env))
    (out/"responses").mkdir();(out/"registry").mkdir()
    reps=1 if args.pilot else 3
    blocks=[(i,rep) for i in range(len(evaluation)) for rep in range(reps)]
    rng=random.Random(SEED);rng.shuffle(blocks)
    records=[];scores=[]
    for bn,(index,rep) in enumerate(blocks):
        r=evaluation[index]
        # Supply service only the request, immutable source key and proposed value.
        req={k:r[k] for k in ("area","hour","utc","partition","proposal")}
        req["pin"]=pins[r["partition"]]
        source=files/r["partition"]
        if bn%len(ARMS)==0:
            order=list(ARMS);rng.shuffle(order)
        k=bn%len(ARMS)
        for pos,arm in enumerate(order[k:]+order[:k]):
            memo={};registry=out/"registry"/f"{bn}.json"
            for j in range(4):
                seq=len(records); delivery=out/"responses"/f"{seq}.json"
                job=service(req,arm,memo,j==0,registry,delivery,source,frozen,model)
                job.update(id=seq,area=r["area"],utc=r["utc"],month=r["month"],target=index,
                           rep=rep,block=bn,position=pos,arm=arm,use=j+1)
                records.append(job)
    for job in records:
        r=evaluation[job["target"]]
        raw=(out/"responses"/f'{job["id"]}.json').read_bytes(); got=json.loads(raw)
        v=r["native"]
        matched=(v is not None and abs(v-r["proposal"])<=1e-7)
        expected=dict(area=r["area"],utc=r["utc"],source=pins[r["partition"]],
                      proposal_mw=r["proposal"],load_mw=None if v is None else round(v,4),accept=matched)
        if got!=expected or job["receipt"]!=digest(raw):raise ValueError((job["id"],got,expected))
        scores.append(dict(id=job["id"],ok=True,sha=job["receipt"]))
    for name,rows in (("jobs",records),("validation",scores)):
        (rec/(name+".jsonl.gz")).write_bytes(gzip.compress(b"".join(encoded(r) for r in rows),mtime=0))
    print(len(evaluation),"targets",len(blocks),"lifecycles per method",len(records),"complete responses validated",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=HERE/"data")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--minutes",type=int,choices=(15,30,60),required=True)
    ap.add_argument("--freeze",type=Path)
    run(ap.parse_args())
