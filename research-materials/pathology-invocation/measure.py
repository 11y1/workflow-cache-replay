"""Matched real-archive delivery experiment, with the manuscript's shared economic planner."""
import argparse
from collections import Counter
from importlib.metadata import version
import itertools
import json
import os
from pathlib import Path
import platform
import random
import shutil
from statistics import median
import sys
import time

from artifacts import (ENGINES,FIELDS,STEPS,Evidence,deliver,encoded,graph_report,native_pair,
                       read_graph,requests_for,sha,whole_report)

HERE=Path(__file__).resolve().parent
ARMS=("fixed","adaptive","native","indexed")
SEED=273194


def write(path,data):
    path.write_bytes(encoded(data))


def timed(fn,*args):
    t=time.perf_counter()
    result=fn(*args)
    return time.perf_counter()-t,result


def setup(engine,folder,work):
    reqs=requests_for(folder,engine)
    full=whole_report(folder)
    idx=read_graph((folder/"ro-crate-metadata.json").read_bytes())
    target=work/"candidates"/engine
    target.mkdir(parents=True)
    for uid,r in full.items():
        write(target/(uid[1:]+".json"),r)
    for req in reqs.values():
        pair=native_pair(folder,req)
        if (json.loads(pair[0])!=full[req["action"]] or
                full[req["action"]]!=graph_report(idx,req["action"],req["control"])):
            raise ValueError("targeted official reporting disagrees with full command or independent reader")
        if full[req["parent"]]!=graph_report(idx,req["parent"],None):
            raise ValueError("parent report mismatch")
        (target/(req["file"]+".mask")).write_bytes(pair[1])
    return reqs,full


def candidate(req,condition,work):
    folder=work/"candidates"/req["engine"]
    uid=req["action"] if condition=="matched" else req["parent"]
    return folder/(uid[1:]+".json"),folder/(req["file"]+".mask")


def register(req,folder,dest):
    started=time.perf_counter()
    report,mask=native_pair(folder,req)
    record=dict(engine=req["engine"],action=req["action"],source_graph=req["graph_sha256"],
                mask_file=req["file"],mask_sha256=sha(mask),report=json.loads(report))
    dest.parent.mkdir(parents=True,exist_ok=True)
    raw=encoded(record)
    dest.write_bytes(raw)
    pin=sha(dest.read_bytes())
    return dict(seconds=time.perf_counter()-started,pin=pin,file_size=len(raw),mask_size=len(mask))


def serve_indexed(req,folder,path,pin):
    raw=path.read_bytes()
    if sha(raw)!=pin: raise ValueError("untrusted stored record")
    record=json.loads(raw)
    if (record["engine"],record["action"],record["source_graph"],record["mask_file"])!=(
            req["engine"],req["action"],req["graph_sha256"],req["file"]):
        raise ValueError("misdirected registration")
    mask=(folder/record["mask_file"]).read_bytes()
    if sha(mask)!=record["mask_sha256"]: raise ValueError("mask changed")
    return encoded(record["report"]),mask


def imports(package,selector):
    sys.path.insert(0,str(package/"experiment/code/src"))
    sys.path.insert(0,str(selector))
    global Action,Model,CertificateCost,Planner,select_economic_order
    from sciready_cf.active.model import Action,Model
    from sciready_cf.active.costs import CertificateCost
    from sciready_cf.active.planner import Planner
    from economic_order import select_economic_order


def model_for(cost):
    worlds=tuple(itertools.product((False,True),repeat=len(FIELDS)))
    labels=tuple(all(v) for v in worlds)
    weights=tuple(.5 if label else .5/(len(worlds)-1) for label in labels)
    actions=tuple(Action(k,k,"check",resources=("graph_report",) if k!="mask" else (),
                         cost=cost["checks"][k]) for k in FIELDS)
    responses={k:tuple(w[j] for w in worlds) for j,k in enumerate(FIELDS)}
    return Model(worlds,labels,actions,responses,weights,{"graph_report":cost["graph"]})


def economics(cost):
    return dict(rerun=cost["native"],reuse=cost["consumer"],future_plan=0.,
                certificate=CertificateCost.from_dict(cost["certificate"]))


def profiles(folder,req,work):
    rp,mp=candidate(req,"matched",work)
    root=work/"training"/req["engine"]
    root.mkdir(parents=True)
    timings=[]
    # Bytes for cost calibration are unrelated to the four evaluation invocations.
    probes=[("small",4096),("large",8*1024*1024)]
    probe_files={}
    for tag,n in probes:
        p=root/(tag+".bin")
        p.write_bytes((bytes(range(256))*(1+n//256))[:n]); probe_files[tag]=p
    for repeat in range(8):
        context=Evidence(folder,req,rp,mp)
        prime,_=timed(context.prime)
        actions={k:timed(context.perform,k)[0] for k in FIELDS}
        consumer,_=timed(deliver,context.raw_report,context.raw_mask,root/f"accepted-{repeat}")
        def native():
            return deliver(*native_pair(folder,req),root/f"native-{repeat}")
        native_s,_=timed(native)
        sizes={}
        for tag,_ in probes:
            path=probe_files[tag]
            def acquire():
                data=path.read_bytes(); return sha(data),data
            handle,(_,data)=timed(acquire)
            emit,_=timed(deliver,context.raw_report,data,root/f"volume-{repeat}-{tag}")
            sizes[tag]=dict(handle=handle,consume=emit)
        timings.append(dict(prime=prime,checks=actions,consumer=consumer,native=native_s,sizes=sizes))
    return timings


def estimate(training,cal_size,size):
    gap=8*1024*1024-4096
    def slope(k):
        return max(0.,median((t["sizes"]["large"][k]-t["sizes"]["small"][k])/gap for t in training))
    delta=size-cal_size
    observed=lambda k:median(r[k] for r in training)
    checks={k:median(r["checks"][k] for r in training) for k in FIELDS}
    checks["mask"]=max(1e-8,checks["mask"]+slope("handle")*delta)
    return dict(graph=observed("prime"),checks=checks,consumer=max(1e-8,observed("consumer")+slope("consume")*delta),
                native=max(1e-8,observed("native")+(slope("handle")+slope("consume"))*delta),
                certificate=dict(base=observed("prime"),actions=checks))


def policy(req,folder,paths,arm,cost,order):
    model=model_for(cost)
    planner=Planner(model)
    economic=economics(cost)
    mode="static" if arm=="fixed" else "CAV-Plan"
    evidence=Evidence(folder,req,*paths)
    replay=Evidence(folder,req,*paths)
    state=model.initial
    done=set()
    obs=[]
    plan_s=0.
    replay_s=0.
    certificate=None
    reason="economic"
    try:
        while model.verdict(state)=="defer":
            t=time.perf_counter()
            step=planner.choose(state,done,mode="economic",method=mode,order=order,**economic)
            plan_s+=time.perf_counter()-t
            if step=="rerun": break
            if step is None: raise ValueError("indeterminate economic stop")
            spent,(passed,h)=timed(evidence.perform,step)
            obs.append(dict(check=step,passed=passed,binding=h,seconds=spent))
            done.add(step); state=model.observe(state,step,passed)
        verdict=model.verdict(state)
        release=verdict=="accept"
        if release:
            t=time.perf_counter()
            release=planner.choose(state,done,mode="economic",method=mode,order=order,**economic)!="rerun"
            plan_s+=time.perf_counter()-t
        if release or verdict=="reject":
            t=time.perf_counter()
            replay_state=model.initial
            for v in obs:
                passed,h=replay.perform(v["check"])
                if (passed,h)!=(v["passed"],v["binding"]): raise ValueError("replay disagreement")
                replay_state=model.observe(replay_state,v["check"],passed)
            certificate=model.verdict(replay_state)
            if certificate!=verdict: raise ValueError("invalid certificate")
            replay_s=time.perf_counter()-t
            reason="certified" if release else "rejected"
        if planner.fallback: raise ValueError("unexpected planner limit")
        pair=(evidence.raw_report,evidence.raw_mask) if release else native_pair(folder,req)
        return pair,dict(reason=reason,verdict=verdict,certificate=certificate,observations=obs,
                         plan_s=plan_s,replay_s=replay_s,acquire_bytes=evidence.read_bytes,
                         replay_bytes=replay.read_bytes)
    finally:
        planner.close()


def job(key,req,folder,condition,arm,work,freeze,registers,dest):
    paths=candidate(req,condition,work)
    audit=None
    start=time.perf_counter()
    if arm in ("adaptive","fixed"):
        price=freeze[key]
        pair,audit=policy(req,folder,paths,arm,price["costs"],price["selection"]["order"])
        route="reuse" if audit["reason"]=="certified" else "regenerate"
    elif arm=="native":
        pair=native_pair(folder,req); route="regenerate"
    else:
        pair=serve_indexed(req,folder,work/"registry"/(key+".json"),registers[key]["pin"]); route="registered"
    consumed=deliver(*pair,dest)
    return dict(seconds=time.perf_counter()-start,route=route,audit=audit,consumer=consumed)


def run(args):
    imports(args.package_root.resolve(),args.selector.resolve())
    work=args.out.resolve(); work.mkdir(parents=True,exist_ok=False)
    records=work/"records"; records.mkdir()
    root=args.archives.resolve()
    folders={e:root/e for e in ENGINES}
    requests={}; reports={}; registers={}; frozen={}; observations={}
    for e,d in folders.items():
        found,full=setup(e,d,work)
        requests.update({e+"/"+step:r for step,r in found.items()}); reports[e]=full
        observations[e]=profiles(d,found[STEPS[0]],work)
        for step,req in found.items():
            key=e+"/"+step
            costs=estimate(observations[e],found[STEPS[0]]["size"],req["size"])
            selected=select_economic_order(model_for(costs),**economics(costs))
            assert selected["orders_examined"]==120 and not selected["evaluation_outcomes_used"]
            frozen[key]=dict(costs=costs,selection=selected)
    write(records/"fit.json",observations)
    write(records/"freeze.json",dict(epoch=time.time(),prior=.5,fields=FIELDS,profiles=frozen,
                                    fit_steps=[e+"/"+STEPS[0] for e in ENGINES]))
    write(records/"requests.json",requests); write(records/"official-reports.json",reports)
    for key,req in requests.items():
        registers[key]=register(req,folders[req["engine"]],work/"registry"/(key+".json"))
    write(records/"registration.json",registers)
    roles=STEPS[:1] if args.pilot else STEPS[1:]
    times=4 if args.pilot else 8
    cases=[e+"/"+s for e in ENGINES for s in roles]
    blocks=[(key,c,r) for key in cases for c in ("matched","parent") for r in range(times)]
    random.Random(SEED).shuffle(blocks)
    write(records/"environment.json",dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),
          packages={n:version(n) for n in ("runcrate","rocrate","numpy","rdflib")},seed=SEED,pilot=args.pilot,
          repeats=times,imported_model="experiment/code/src/sciready_cf/active",pid=os.getpid()))
    print("Cost and exhaustive fixed-priority selections frozen; starting paired jobs.",flush=True)
    rows=[]
    with (records/"jobs.jsonl").open("xb") as file:
        for block,(key,condition,repeat) in enumerate(blocks):
            req=requests[key]; e=req["engine"]
            rng=random.Random(f"{SEED}/{key}/{condition}/{repeat//4}")
            seq=list(ARMS); rng.shuffle(seq)
            offsets=list(range(4)); rng.shuffle(offsets); k=offsets[repeat%4]
            for pos,arm in enumerate(seq[k:]+seq[:k]):
                idx=len(rows); epoch=time.time()
                j=job(key,req,folders[e],condition,arm,work,frozen,registers,work/"deliveries"/str(idx))
                j.update(id=idx,block=block,key=key,condition=condition,repeat=repeat,position=pos,arm=arm,
                         started_epoch=epoch,finished_epoch=time.time())
                file.write(encoded(j)); file.flush(); rows.append(j)
    # Independent raw graph projection + official full CLI function + on-disk delivered artifact scoring.
    with (records/"validation.jsonl").open("xb") as file:
        for j in rows:
            req=requests[j["key"]]; e=req["engine"]; d=folders[e]
            truth=graph_report(read_graph((d/"ro-crate-metadata.json").read_bytes()),req["action"],req["control"])
            out=work/"deliveries"/str(j["id"])
            mask=(out/"mask.zip").read_bytes(); answer=(out/"invocation.json").read_bytes()
            if (json.loads(answer)!=truth or truth!=reports[e][req["action"]] or
                    mask!=(d/req["file"]).read_bytes() or sha(mask)!=j["consumer"]["mask_sha256"] or
                    sha(answer)!=j["consumer"]["report_sha256"] or len(mask)!=req["size"]):
                raise ValueError("delivered response failed independent scoring")
            file.write(encoded(dict(job=j["id"],passed=True,report=sha(answer),mask=sha(mask),size=len(mask))))
    print(len(rows),"complete jobs checked",dict(Counter(r["route"] for r in rows)),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archives",type=Path,required=True)
    ap.add_argument("--package-root",type=Path,default=HERE.parent)
    ap.add_argument("--selector",type=Path,default=HERE.parent/"conv-economic-orders")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--pilot",action="store_true")
    run(ap.parse_args())
