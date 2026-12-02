"""Execute source-derived workflows and capture honest controlled evidence views.

No method predictions or reserved-event files are read. Configurations describe
the requested processing; controlled faults may fail to obey that configuration.
"""
from copy import deepcopy
from pathlib import Path
import json
import re
import uuid
import numpy as np
import pandas as pd
from functools import lru_cache

from ..active.io import read
from .contracts import CONTRACTS, EVIDENCE_RULES, PARAMETER_RULES


@lru_cache(maxsize=64)
def _cached_csv(path, options):
    return pd.read_csv(path, **json.loads(options))


def table_read(path, **options):
    # Source tables are immutable; column operations occur on shallow copies.
    # Only the CAMELS gauge column needs a string dtype.
    if options.get('dtype') == {0: str}:
        return pd.read_csv(path, **options)
    return _cached_csv(str(path),json.dumps(options,sort_keys=True)).copy(deep=False)


def doc(locator, text, kind='source_excerpt'):
    return {'locator': locator, 'text': text, 'kind': kind}


def mean_scale(values):
    a = np.asarray(values, dtype=np.float64)
    return float(a.mean()), max(float(a.std(ddof=0)), 1e-12)


def native_inputs(root, workflow, selected):
    """Retain the exact small scope consumed by the executed producer."""
    docs = []
    if workflow.startswith('H01'):
        base = root / 'data/raw/H01/selected_timeseries/basin_dataset_public_v1p2'
        forcing = next((base/'basin_mean_forcing/daymet').rglob(selected+'_*forcing_leap.txt'))
        flow = next((base/'usgs_streamflow').rglob(selected+'_*streamflow_qc.txt'))
        header = forcing.read_text(encoding='utf-8').splitlines()[:4]
        frame = pd.read_csv(flow, sep=r'\s+', header=None, dtype={0: str})
        frame = frame[(frame[4] > 0) & np.isfinite(frame[4])].head(64)
        samples = [{'gauge': selected, 'date': f'{int(r[1]):04}-{int(r[2]):02}-{int(r[3]):02}', 'value': float(r[4])} for r in frame.to_numpy()]
        if len(samples) != 64: raise ValueError('insufficient_original_flow_rows')
        docs.append(doc(str(forcing.relative_to(root)).replace('\\','/'), '\n'.join(header)))
        snapshot = read(root / 'data/active/sources/nh-camels-v181.json')['body']
        lines = snapshot.splitlines()
        selected_lines = sorted({j for i,line in enumerate(lines) if any(t in line for t in ['area', '283168', 'QObs', '86400']) for j in range(max(0,i-1), min(len(lines),i+2))})
        docs.append(doc('neuralhydrology/v.1.8.1/datasetzoo/camelsus.py', '\n'.join(f'{i+1}: {lines[i]}' for i in selected_lines)))
        inp = {'entity': selected, 'forcing_header': header, 'samples': samples,
               'raw_locator': str(flow.relative_to(root)).replace('\\','/'), 'training_indices': list(range(48))}
        if workflow.endswith('Q-AREA'):
            settings = [{'output_unit': 'mm/day'}, {'output_unit': 'cm/day'}]
        else:
            settings = [{'fit_indices': list(range(24))}, {'fit_indices': list(range(24,48))}]
            # Normalized inputs are a captured upstream intermediate computed
            # from original discharge, not claims about physical model samples.
            center, scale = mean_scale([s['value'] for s in samples[:24]])
            inp['normalized'] = [(s['value']-center)/scale for s in samples[48:56]]
        return inp, settings, docs, selected
    if workflow.startswith('H02'):
        name = selected['record_id'].replace('_','')
        h = root/'data/raw/H02'/f'{name}.hea'; nh = root/'data/raw/H02'/f'{name}n.hea'
        header = h.read_text(encoding='utf-8').splitlines(); nheader = nh.read_text(encoding='utf-8').splitlines()
        nsignals = int(header[0].split()[1])
        channel = header[1].split(); match = re.fullmatch(r'([\d.eE+-]+)\(([+-]?\d+)\)/(\S+)',channel[2])
        if not match or channel[1] != '16': raise ValueError('unsupported_native_header_or_storage')
        samples = np.fromfile(root/'data/raw/H02'/f'{name}.dat',dtype='<i2').reshape(-1,nsignals)[:64,0]
        samples = [int(x) for x in samples if x != -32768]
        inp = {'entity': name, 'waveform_header': header[:2], 'numerics_header': nheader[:1],
               'digital': samples, 'channel': channel[-1], 'raw_locator': f'data/raw/H02/{name}.dat'}
        docs += [doc(f'data/raw/H02/{name}.hea','\n'.join(header[:2])), doc(f'data/raw/H02/{name}n.hea',nheader[0])]
        if workflow.endswith('DIGITAL-PHYSICAL'): settings = [{'output_multiplier':1}, {'output_multiplier':1000}]
        else: settings = [{'offset_seconds':0}, {'offset_seconds':6}]
        return inp,settings,docs,selected['cluster_id']
    if workflow.startswith('H03'):
        path = root/'data/raw/H03/FD001/train_FD001.txt'
        table = table_read(path,sep=r'\s+',header=None)
        frame = table[table[0] == selected]
        docs.append(doc('data/raw/H03/FD001/readme.txt',(root/'data/raw/H03/FD001/readme.txt').read_text(encoding='utf-8',errors='replace')[:3500]))
        inp = {'entity': selected, 'partition':'train', 'cycles':frame[1].astype(int).tolist(), 'raw_locator':'data/raw/H03/FD001/train_FD001.txt'}
        if workflow.endswith('PARTITION-RUL'):
            settings = [{'cap':80},{'cap':40}]
        else:
            engines = [selected, selected % 100 + 1, (selected+1) % 100 + 1]
            inp['training_engines'] = engines[:2]
            inp['fit_rows'] = [{'engine':int(r[0]),'cycle':int(r[1]),'value':float(r[6])} for e in engines for r in table[table[0]==e].head(16).to_numpy()]
            inp['feature_rows'] = [{'engine':selected,'cycle':int(r[1]),'value':float(r[6])} for r in frame.iloc[20:61].to_numpy()]
            inp['origin'] = 50
            settings = [{'window':20},{'window':10}]
        return inp,settings,docs,f'FD001/train/{selected}'
    column = selected['column']; path = root/'data/raw/H04/time_series_60min_singleindex.csv'
    table = table_read(path,usecols=['utc_timestamp',column])
    table['utc_timestamp'] = pd.to_datetime(table['utc_timestamp'],utc=True)
    fit = table[(table.utc_timestamp >= '2017-12-29') & (table.utc_timestamp < '2017-12-30')].dropna()
    frame = table[(table.utc_timestamp >= '2018-01-03') & (table.utc_timestamp < '2018-01-06')].dropna()
    if len(fit)!=24 or len(frame)!=72: raise ValueError('fixed_time_block_incomplete')
    def records(f): return [{'time':t.isoformat(),'value':float(v)} for t,v in f[['utc_timestamp',column]].itertuples(index=False,name=None)]
    inp = {'entity':selected['parent_area'],'series':column,'samples':records(frame), 'fit_rows':records(fit),
           'origin':records(frame)[24]['time'],'raw_locator':str(path.relative_to(root)).replace('\\','/')}
    fields = next(r for r in read(root / 'data/raw/H04/datapackage.json')['resources'] if r['path']==path.name)['schema']['fields']
    docs.append(doc('data/raw/H04/datapackage.json',json.dumps([f for f in fields if f['name'] in ['utc_timestamp',column]],ensure_ascii=False)))
    settings = [{'kind':'average_MW'},{'kind':'energy_MWh'}] if workflow.endswith('TIME-AGGREGATE') else [{'window':24},{'window':12}]
    return inp,settings,docs,selected['parent_area']


def produce(workflow, inp, settings, *, faulty=False):
    """Actually compute artifacts; faults are explicit only in private capture."""
    if workflow.endswith('Q-AREA'):
        area = int(inp['forcing_header'][2]); factor = 1000 if settings['output_unit']=='mm/day' else 100
        return [{'gauge':s['gauge'],'date':s['date'],'depth':s['value']*0.028316846592*86400/area*factor} for s in inp['samples'][:8]]
    if workflow.endswith('NORM-CLIP'):
        fit = [inp['samples'][i]['value'] for i in settings['fit_indices']]
        center,scale = mean_scale(fit)
        return [{'normalized':z,'physical':max(z*scale+center,0)} for z in inp['normalized']]
    if workflow.endswith('DIGITAL-PHYSICAL'):
        native = inp['waveform_header'][1].split()[2]
        match = re.fullmatch(r'([\d.eE+-]+)\(([+-]?\d+)\)/(\S+)',native)
        gain,baseline = float(match[1]),int(match[2])
        return [{'record':inp['entity'],'channel':inp['channel'],'digital':d,'physical':(d-baseline)/gain*settings['output_multiplier']} for d in inp['digital'][:8]]
    if workflow.endswith('TIME-ALIGN'):
        fs=float(inp['waveform_header'][0].split()[2]); ns=float(inp['numerics_header'][0].split()[2])
        return [{'record':inp['entity'],'waveform_index':int((i+settings['offset_seconds'])*fs),'numerics_index':int(i*ns)} for i in range(1,9)]
    if workflow.endswith('PARTITION-RUL'):
        endpoint = max(inp['cycles'])
        return [{'partition':'train','engine':inp['entity'],'cycle':c,'rul':min(endpoint-c,settings['cap'])} for c in inp['cycles'][::max(1,len(inp['cycles'])//8)][:8]]
    if workflow.endswith('PAST-ONLY'):
        fit = [r for r in inp['fit_rows'] if r['engine'] in inp['training_engines']]
        center,scale = mean_scale([r['value'] for r in fit])
        origin=inp['origin']; lower=origin-settings['window']+1
        deps=[r for r in inp['feature_rows'] if lower <= r['cycle'] <= origin]
        if faulty: deps=[r for r in inp['feature_rows'] if lower+1 <= r['cycle'] <= origin+1]
        return [{'engine':inp['entity'],'origin':origin,'dependencies':[r['cycle'] for r in deps],
                 'fit_engines':sorted(set(r['engine'] for r in fit)),'center':center,'scale':scale,
                 'feature':float(np.mean([(r['value']-center)/scale for r in deps]))}]
    if workflow.endswith('TIME-AGGREGATE'):
        rows=inp['samples'][:24]; vals=[r['value'] for r in rows]
        value=float(np.mean(vals)) if settings['kind']=='average_MW' else float(np.sum(vals))
        return [{'region':inp['entity'],'series':inp['series'],'starts':[r['time'] for r in rows], 'aggregate':value}]
    rows=inp['samples']; origin=24; n=settings['window']
    deps=rows[origin-n+1:origin+1] if not faulty else rows[origin-n+2:origin+2]
    center,scale=mean_scale([r['value'] for r in inp['fit_rows']])
    return [{'region':inp['entity'],'series':inp['series'],'origin':inp['origin'],'dependencies':[r['time'] for r in deps],
             'fit_times':[r['time'] for r in inp['fit_rows']],'center':center,'scale':scale,
             'feature':float(np.mean([(r['value']-center)/scale for r in deps]))}]

