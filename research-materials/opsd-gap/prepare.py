"""Recover original load readings and natural gaps at the three OPSD 2020-10-06 resolutions."""
import argparse
import calendar
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "upstream"))
from imputation import choose_fill_method

def key(*parts):
    return hashlib.sha256("/".join(map(str, ("opsd-gap-v1", *parts))).encode()).hexdigest()

def gzip_json(path, obj):
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(gzip.compress(raw, compresslevel=7, mtime=0))

def obtain(row, folder):
    p = folder / row["name"]
    if not p.exists():
        with urllib.request.urlopen(row["url"], timeout=90) as response, p.with_suffix(".part").open("wb") as f:
            shutil.copyfileobj(response, f)
        p.with_suffix(".part").replace(p)
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"], p
    return p

def prepare(args):
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    args.raw.mkdir(parents=True, exist_ok=True)
    area = pd.read_csv(HERE / "upstream/areas.csv")
    primary = area.dropna(subset=["primary AreaName ENTSO-E","area ID"]).drop_duplicates("primary AreaName ENTSO-E")
    lookup = dict(zip(primary["primary AreaName ENTSO-E"], primary["area ID"]))
    colnames = [c for c in pd.read_csv(args.published, nrows=0).columns if c.endswith("_load_actual_entsoe_transparency")]
    public = pd.read_csv(args.published, usecols=["utc_timestamp"] + colnames).set_index("utc_timestamp")
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf8"))
    step=pd.Timedelta(minutes=args.minutes)
    stride=60//args.minutes
    kept = {}; inventory = []; requests = []; price_probes=[]
    for spec in sources:
        y,m = spec["year"],spec["month"]
        month = f"{y}-{m:02d}"
        index = pd.date_range(month+"-01", periods=calendar.monthrange(y,m)[1]*24*stride, freq=step)
        df = pd.read_csv(obtain(spec,args.raw), sep="\t", encoding="utf-16",
                         usecols=["DateTime","AreaName","ResolutionCode","TotalLoadValue"])
        df=df[df["ResolutionCode"].eq(f"PT{args.minutes}M") & df["AreaName"].isin(lookup)].copy()
        df["area"]=df["AreaName"].map(lookup)
        df["hour"]=pd.to_datetime(df["DateTime"])
        series_by_key={}; month_runs=[]; month_price=[]
        for area, rows in df.groupby("area",sort=True):
            field = area + "_load_actual_entsoe_transparency"
            if field not in colnames:
                continue
            assert not rows["hour"].duplicated().any(), (month,area)
            s=rows.set_index("hour")["TotalLoadValue"].astype(float).replace(0,np.nan).reindex(index)
            mask=s.isna().to_numpy()
            if s.count()<2: continue
            starts=np.flatnonzero(mask & ~np.r_[True,mask[:-1]])
            ends=np.flatnonzero(mask & ~np.r_[mask[1:],True])
            runs=[]
            for l in starts:
                later=ends[ends>=l]
                if len(later): runs.append((int(l),int(later[0])))
            area_key=month+"_"+area
            if y==2016:
                mid=len(s)//2
                month_price.append(dict(partition=area_key,hour=mid,area=area,utc=index[mid].isoformat()))
                series_by_key[area_key]=[None if pd.isna(v) else float(v) for v in s]
            if not runs: continue
            # Exercise the tagged publisher function on all internal blocks for this series.
            table=pd.DataFrame([dict(start_idx=index[l],till_idx=index[h],span=step*(h-l+1)) for l,h in runs])
            native,_=choose_fill_method("",s.to_frame().copy(),(area,"load","actual_entsoe_transparency"),
                                        table,None,step)
            offered=s.interpolate(limit_area="inside")
            for l,h in runs:
                choices=range(max(l,2*stride),min(h,len(s)-2*stride-1)+1)
                if not choices: continue
                t=min(choices,key=lambda i:key("hour",area_key,l,h,i))
                stamp=index[t].strftime("%Y-%m-%dT%H:%M:%SZ")
                target=public.at[stamp,field]
                native_value=native.iloc[t,0]
                native_value=None if pd.isna(native_value) else float(native_value)
                public_value=None if pd.isna(target) else float(target)
                assert (native_value is not None)==(h-l+1<=2*stride)
                record=dict(month=month,area=area,partition=area_key,hour=t,utc=stamp,
                            start=l,end=h,proposal=float(offered.iloc[t]),native=native_value,published=public_value)
                month_runs.append(record)
            series_by_key[area_key]=[None if pd.isna(v) else float(v) for v in s]
        sampled=sorted(month_runs,key=lambda r:key("run",r["partition"],r["start"],r["end"]))[:24]
        selected_probes=sorted(month_price,key=lambda p:key("cost",p["partition"]))[:24]
        for r in sampled+selected_probes:
            kept[r["partition"]]=series_by_key[r["partition"]]
        price_probes.extend(selected_probes)
        requests.extend(sampled); inventory.extend(month_runs)
        print(month,len(month_runs),"runs,",len(sampled),"sampled",flush=True)
    gzip_json(dest/"source-hours.json.gz",kept)
    gzip_json(dest/"inventory.json.gz",inventory)
    gzip_json(dest/"requests.json.gz",requests)
    gzip_json(dest/"price-probes.json.gz",price_probes)
    print("Selected",len(requests),"of",len(inventory),"natural episodes across",len(kept),"area-months")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--published",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--minutes",type=int,choices=(15,30,60),default=60)
    prepare(p.parse_args())
