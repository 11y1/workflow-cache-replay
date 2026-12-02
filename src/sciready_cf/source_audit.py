"""Source audits do not run any held-out evaluator or fit a predictor."""
from __future__ import annotations

import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def replace_atomic(temp: Path, path: Path):
    """Retry Windows sharing violations without repeating an API operation.

    The complete temporary response is deliberately retained if retries fail.
    """
    delays=(.01,.05,.2,.5,1.,2.)
    for attempt in range(len(delays)+1):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==len(delays):raise
            time.sleep(delays[attempt])


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n',encoding='utf-8')
    replace_atomic(temp,path)


def safe_member_path(root: Path, name: str) -> Path:
    parts=PurePosixPath(name).parts
    if not name or '\\' in name or ':' in name or '..' in parts or name.startswith('/'):
        raise ValueError('Unsafe archive member path')
    target=(root/name).resolve()
    target.relative_to(root.resolve())
    return target


def unpack_fd001(raw: Path):
    dest=raw/'FD001'
    with zipfile.ZipFile(raw/'turbofan.zip') as outer:
        names=[x for x in outer.namelist() if x.endswith('/CMAPSSData.zip')]
        if len(names)!=1: raise ValueError('Expected one official CMAPSS archive')
        with zipfile.ZipFile(io.BytesIO(outer.read(names[0]))) as z:
            member_list=[{'name':i.filename,'bytes':i.file_size} for i in z.infolist()]
            for i in z.infolist():
                name=PurePosixPath(i.filename).name
                if name in {'train_FD001.txt','test_FD001.txt','RUL_FD001.txt'} or name.lower().startswith('readme'):
                    if i.file_size>50_000_000: raise ValueError('Unexpected member size')
                    target=safe_member_path(dest,name)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists(): target.write_bytes(z.read(i))
    write_json(raw/'archive-members.json',member_list)


def audit_camels(root: Path):
    raw=root/'data'/'raw'/'H01'
    sources={}
    sets=[]
    for p in sorted(raw.glob('camels_*.txt')):
        df=pd.read_csv(p,sep=';',dtype={'gauge_id':str})
        sources[p.name]={'rows':len(df),'columns':list(df.columns),'duplicated_gauge_ids':int(df['gauge_id'].duplicated().sum())}
        sets.append(set(df['gauge_id']))
    if len(sets)!=7: raise ValueError('Expected seven CAMELS attribute tables')
    ids=sorted(set.intersection(*sets))
    selected=sorted(np.random.Generator(np.random.PCG64(20261011)).choice(ids,min(160,len(ids)),replace=False).tolist())
    timeseries=raw/'basin_timeseries_v1p2_metForcing_obsFlow.zip'
    result={'source_id':'H01','tables':sources,'common_gauges':len(ids),'selected_entities':selected,'clusters':len(selected),'selection_uses_model_outputs':False,'license':'CC-BY-4.0 on original-author Zenodo deposit','daily_time_series_complete':timeseries.exists()}
    if timeseries.exists():
        with zipfile.ZipFile(timeseries) as z:
            names=z.namelist()
            result['archive_members']=len(names)
            result['readme_members']=[n for n in names if 'readme' in n.lower()]
            matching=[]
            for i in z.infolist():
                name=PurePosixPath(i.filename).name
                wanted=(any(name.startswith(g+'_') for g in selected) and ('usgs_streamflow' in i.filename or '/daymet/' in i.filename)) or 'readme' in name.lower()
                if wanted and not i.is_dir():
                    target=safe_member_path(raw/'selected_timeseries',i.filename)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists(): target.write_bytes(z.read(i))
                    matching.append(i.filename)
            result['extracted_members']=matching
            result['daily_time_series_complete']=all(any(g+'_' in n and 'usgs_streamflow' in n for n in matching) and any(g+'_' in n and '/daymet/' in n for n in matching) for g in selected)
    return result


def audit_bidmc(root: Path):
    raw=root/'data'/'raw'/'H02'; records=[]
    for n in range(1,54):
        name=f'bidmc_{n:02d}'
        fix=(raw/(name+'_Fix.txt')).read_text()
        match=re.search(r'MIMIC II matched wdb ID:\s*(\S+)',fix)
        if not match: raise ValueError(f'Original subject unavailable for {name}')
        df=pd.read_csv(raw/(name+'_Numerics.csv'))
        df.columns=df.columns.str.strip()
        t=pd.to_numeric(df['Time [s]'])
        header=(raw/f'bidmc{n:02d}n.hea').read_text().splitlines()[0].split()
        records.append({'record_id':name,'cluster_id':match[1],'rows':len(df),'t_min_seconds':float(t.min()),'t_max_seconds':float(t.max()),'sampling_frequency_hz':float(header[2]),'header_samples':int(header[3]),'sample_count_matches':len(df)==int(header[3]),'time_step_is_1_second':bool(np.allclose(np.diff(t),1)),'missing_numeric_cells':int(df.drop(columns=['Time [s]']).isna().sum().sum())})
    return {'source_id':'H02','recordings':len(records),'clusters':len({r['cluster_id'] for r in records}),'records':records,'license':'Open Data Commons Attribution License v1.0; source modification notice retained','waveform_values_used_as_LLM_input':True,'waveform_input_scope':'Up to64 nonmissing digital samples from the first waveform channel, plus native headers; no full recording or clinical prediction task'}


def audit_nasa(root: Path):
    raw=root/'data'/'raw'/'H03';unpack_fd001(raw)
    tables={}
    for part in ['train','test']:
        df=pd.read_csv(raw/'FD001'/f'{part}_FD001.txt',sep=r'\s+',header=None)
        ids=sorted(int(x) for x in df[0].unique())
        duplicate=int(df.duplicated([0,1]).sum())
        tables[part]={'rows':len(df),'columns':df.shape[1],'engine_ids':ids,'engines':len(ids),'duplicate_engine_cycle':duplicate,'minimum_cycle':int(df[1].min()),'maximum_cycle':int(df[1].max()),'unit_names_must_come_from_readme':True}
    return {'source_id':'H03','subset':'FD001','tables':tables,'clusters':tables['train']['engines'],'final_test_rul_values_read':False,'data_nature':'simulated_degradation','raw_redistribution':'not_assumed; publish official acquisition recipe until terms recorded'}


def audit_opsd(root: Path):
    raw=root/'data'/'raw'/'H04'
    p=raw/'time_series_60min_singleindex.csv'
    cols=list(pd.read_csv(p,nrows=0).columns)
    loads=sorted(c for c in cols if c.endswith('_load_actual_entsoe_transparency'))
    df=pd.read_csv(p,usecols=['utc_timestamp','cet_cest_timestamp',*loads])
    ts=pd.to_datetime(df['utc_timestamp'],utc=True)
    years=ts.dt.year
    candidates=[]
    for col in loads:
        by_year={}
        for y in range(2015,2020):
            n_hours=int((pd.Timestamp(y+1,1,1)-pd.Timestamp(y,1,1)).total_seconds()/3600)
            by_year[str(y)]=float(df.loc[years==y,col].notna().sum()/n_hours)
        area=col.removesuffix('_load_actual_entsoe_transparency')
        candidates.append({'area':area,'column':col,'coverage_by_year':by_year,'eligible':all(v>=.9 for v in by_year.values()),'parent_area':area.split('_')[0]})
    selected=sorted([r for r in candidates if r['eligible']],key=lambda r:r['area'])[:16]
    local=pd.to_datetime(df['cet_cest_timestamp'],utc=True)
    return {'source_id':'H04','rows':len(df),'columns':len(cols),'duplicate_utc_timestamps':int(ts.duplicated().sum()),'utc_local_same_instant':bool((ts==local).all()),'hourly_utc_step':bool((ts.diff().dropna()==pd.Timedelta(hours=1)).all()),'candidates':candidates,'selected_entities':selected,'selected_areas':len(selected),'clusters':len({r['parent_area'] for r in selected}),'overlapping_area_warning':len(selected)!=len({r['parent_area'] for r in selected}),'license':'Original package provides attribution and upstream sources; no blanket redistribution license assumed'}


def run(root: Path):
    root=root.resolve();results=[]
    for fn in [audit_camels,audit_bidmc,audit_nasa,audit_opsd]:
        try:
            r=fn(root);r['audit_status']='completed'
        except Exception as e:
            r={'audit':fn.__name__,'audit_status':'failed','error':type(e).__name__,'detail':str(e)}
        results.append(r)
        print(json.dumps({k:v for k,v in r.items() if k not in ['tables','records','selected_entities','candidates','extracted_members']},ensure_ascii=False),flush=True)
    data_ok=all(r.get('audit_status')=='completed' for r in results) and results[0].get('daily_time_series_complete',False)
    remaining=[]
    if not data_ok:remaining.append('source_data_audit')
    if not (root/'src/sciready_cf/workflows/contracts.py').exists():remaining.append('contract_definitions')
    if not (root/'specs/source-use-notes.json').exists():remaining.append('license_use_notes')
    result={'created_at':datetime.now(timezone.utc).isoformat(),'stage':'G0','heldout_evaluator_outputs':0,'source_audits':results,
            'G0_complete':not remaining,'remaining':remaining,'G0_scope':'Data and controlled-contract feasibility only; no raw redistribution authorization or G1/method performance claim'}
    write_json(root/'data'/'active'/'source-audit.json',result)
    return result
