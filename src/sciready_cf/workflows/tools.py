"""Public full-scope checks. No reference, construction-ledger or producer import."""
import json
import math
import re
from datetime import datetime
import numpy as np






def numeric(x):
    if isinstance(x,bool):raise ValueError('boolean_numeric')
    value=float(x)
    if not math.isfinite(value):raise ValueError('nonfinite_numeric')
    return value


def near(x,y):
    x=numeric(x);y=numeric(y)
    return abs(x-y)<=1e-8+1e-12*abs(y)


def stats(values):
    a=np.asarray([numeric(v) for v in values],dtype=np.float64)
    if not len(a):raise ValueError('empty_fit')
    return float(a.mean()),max(float(a.std()),1e-12)


def stamp(value):
    return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()


def execute(packet, settings):
    w=packet['contract']['workflow']; inp=packet['inputs']; rows=packet['artifact']; checks={}; failures={}
    if not rows:raise ValueError('empty_scope')
    def add(name,values):
        values=list(values);checks[name]=all(values);failures[name]=[i for i,v in enumerate(values) if not v]
    if w.endswith('Q-AREA'):
        sample=inp['samples'][:8];area=numeric(inp['forcing_header'][2])
        if area<=0:raise ValueError('area_nonpositive')
        add('identity',[len(sample)==len(rows)]+[r['gauge']==s['gauge'] and r['date']==s['date'] for r,s in zip(rows,sample)])
        checks['conversion']=None
        if settings is not None:
            factor={'mm/day':1000,'cm/day':100}[settings['output_unit']]
            add('conversion',[near(r['depth'],numeric(s['value'])*(0.3048**3)*86400*factor/area) for r,s in zip(rows,sample)])
    elif w.endswith('NORM-CLIP'):
        checks.update(fit_scope=None,inverse_clip=None)
        if settings is not None:
            idx=settings['fit_indices']
            if not idx or any(type(i)is not int or i<0 or i>=len(inp['samples']) for i in idx):raise ValueError('invalid_fit_indices')
            mu,sd=stats([inp['samples'][i]['value'] for i in idx])
            add('fit_scope',[len(idx)==len(set(idx)),set(idx).issubset(inp['training_indices'])])
            add('inverse_clip',[len(rows)==len(inp['normalized'])]+[numeric(r['normalized'])==numeric(z) and near(r['physical'],max(0,numeric(z)*sd+mu)) for r,z in zip(rows,inp['normalized'])])
    elif w.endswith('DIGITAL-PHYSICAL'):
        head=inp['waveform_header'];terms=head[1].split();match=re.fullmatch(r'([\d.eE+-]+)\(([+-]?\d+)\)/(\S+)',terms[2])
        if not match:raise ValueError('native_gain_parse')
        gain=numeric(match[1]);offset=numeric(match[2])
        if gain<=0:raise ValueError('gain_nonpositive')
        add('identity',[head[0].split()[0]==inp['entity'],terms[-1]==inp['channel'],len(rows)==min(8,len(inp['digital']))]+[r['digital']==d and r['record']==inp['entity'] and r['channel']==inp['channel'] for r,d in zip(rows,inp['digital'][:8])])
        checks['calibration']=None
        if settings is not None:
            mul=settings['output_multiplier']
            if mul not in (1,1000):raise ValueError('invalid_multiplier')
            add('calibration',[near(r['physical'],(numeric(r['digital'])-offset)/gain*mul) for r in rows])
    elif w.endswith('TIME-ALIGN'):
        h=inp['waveform_header'][0].split();n=inp['numerics_header'][0].split()
        add('identity',[h[0]==inp['entity'],n[0]==inp['entity']+'n']+[r['record']==inp['entity'] for r in rows]);checks['elapsed_time']=None
        if settings is not None:
            offset=settings['offset_seconds']
            if type(offset)is not int or not 0<=offset<=60:raise ValueError('invalid_offset')
            add('elapsed_time',[near(numeric(r['waveform_index'])*numeric(n[2]),numeric(r['numerics_index'])*numeric(h[2])+offset*numeric(h[2])*numeric(n[2])) for r in rows])
    elif w.endswith('PARTITION-RUL'):
        add('identity',[inp['partition']=='train']+[r['partition']==inp['partition'] and r['engine']==inp['entity'] and r['cycle'] in inp['cycles'] for r in rows]);checks['rul']=None
        if settings is not None:
            cap=settings['cap']
            if cap not in (40,80):raise ValueError('invalid_cap')
            add('rul',[numeric(r['rul'])==min(max(inp['cycles'])-r['cycle'],cap) for r in rows])
    elif w.endswith('PAST-ONLY'):
        fits=[];past=[];features=[]
        for r in rows:
            fit=[x['value'] for x in inp['fit_rows'] if x['engine'] in r['fit_engines']];mu,sd=stats(fit)
            fits.append(set(r['fit_engines']).issubset(inp['training_engines']))
            origin=r['origin'];deps=r['dependencies']
            valid=r['engine']==inp['entity'] and origin==inp['origin'] and len(deps)>0 and len(set(deps))==len(deps) and all(0<=origin-c<20 for c in deps)
            if settings is not None:
                size=settings['window']
                if type(size)is not int or not 1<=size<=20:raise ValueError('invalid_window')
                valid=valid and sorted(deps)==list(range(origin-size+1,origin+1))
            past.append(valid)
            by_cycle={x['cycle']:x['value'] for x in inp['feature_rows'] if x['engine']==r['engine']}
            values=[by_cycle[c] for c in deps if c in by_cycle]
            features.append(len(values)==len(deps) and bool(values) and near(r['center'],mu) and near(r['scale'],sd) and near(r['feature'],(float(np.mean(values))-mu)/sd))
        add('fit_scope',fits);add('past_window',past);add('feature_value',features)
        if settings is None and checks['past_window']:checks['past_window']=None
    elif w.endswith('TIME-AGGREGATE'):
        by_time={r['time']:r['value'] for r in inp['samples']}
        add('identity',[r['region']==inp['entity'] and r['series']==inp['series'] for r in rows])
        add('interval',[len(r['starts'])==24 and len(set(r['starts']))==24 and all(t in by_time for t in r['starts']) and np.all(np.diff([stamp(t) for t in r['starts']])==3600) for r in rows]);checks['aggregate']=None
        if settings is not None:
            kind=settings['kind']
            if kind not in ('average_MW','energy_MWh'):raise ValueError('invalid_aggregation')
            add('aggregate',[near(r['aggregate'],sum(numeric(by_time[t]) for t in r['starts'])/(24 if kind=='average_MW' else 1)) for r in rows])
    else:
        samples={x['time']:x['value'] for x in inp['samples']};fitmap={x['time']:x['value'] for x in inp['fit_rows']};fits=[];past=[];features=[]
        for r in rows:
            fit=[fitmap[t] for t in r['fit_times'] if t in fitmap];mu,sd=stats(fit)
            fits.append(len(fit)==len(r['fit_times']) and all(2015<=int(t[:4])<=2017 for t in r['fit_times']) and min(map(stamp,samples))-max(map(stamp,r['fit_times']))>=90000)
            deps=r['dependencies']; times=[stamp(t) for t in deps];origin=stamp(r['origin'])
            valid=r['region']==inp['entity'] and r['series']==inp['series'] and r['origin']==inp['origin'] and bool(times) and len(set(times))==len(times) and all(0<=origin-t<=23*3600 for t in times)
            if settings is not None:
                size=settings['window']
                if type(size)is not int or not 1<=size<=24:raise ValueError('invalid_window')
                valid=valid and sorted(times)==[origin-i*3600 for i in reversed(range(size))]
            past.append(valid);values=[samples[t] for t in deps if t in samples]
            features.append(len(values)==len(deps) and bool(values) and near(r['center'],mu) and near(r['scale'],sd) and near(r['feature'],(float(np.mean(values))-mu)/sd))
        add('fit_scope',fits);add('past_window',past);add('feature_value',features)
        if settings is None and checks['past_window']:checks['past_window']=None
    holds=False if False in checks.values() else True if all(v is True for v in checks.values()) else None
    return {'holds':holds,'obligations':checks,'counterexamples':failures,'checked_rows':len(rows)}


