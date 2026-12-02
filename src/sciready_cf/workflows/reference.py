"""Private exact oracle. Does not import the producer or evaluated methods."""
from decimal import Decimal, localcontext
from fractions import Fraction
from datetime import datetime
import json
import re



def f(value):
    if isinstance(value,bool): raise ValueError('boolean_not_numeric')
    return Fraction(str(value))


def close(actual, expected):
    return abs(f(actual)-f(expected)) <= f('1e-8')+abs(f(expected))*f('1e-12')


def mean_sd(values):
    vals=list(map(f,values)); n=len(vals)
    if not n: raise ValueError('empty_fit')
    mean=sum(vals)/n; variance=sum((x-mean)**2 for x in vals)/n
    with localcontext() as ctx:
        ctx.prec=50
        sd=(Decimal(variance.numerator)/Decimal(variance.denominator)).sqrt()
    return mean,max(f(sd),f('1e-12'))


def clock(value):
    return int(datetime.fromisoformat(value.replace('Z','+00:00')).timestamp())


def allowed(workflow, settings, inp):
    if workflow.endswith('Q-AREA'): return set(settings)=={'output_unit'} and settings['output_unit'] in {'mm/day','cm/day'}
    if workflow.endswith('NORM-CLIP'):
        idx=settings.get('fit_indices',[])
        return set(settings)=={'fit_indices'} and bool(idx) and len(idx)==len(set(idx)) and all(type(i) is int and 0<=i<len(inp['samples']) for i in idx)
    if workflow.endswith('DIGITAL-PHYSICAL'): return set(settings)=={'output_multiplier'} and type(settings['output_multiplier']) in (int,float) and settings['output_multiplier'] in {1,1000}
    if workflow.endswith('TIME-ALIGN'): return set(settings)=={'offset_seconds'} and type(settings['offset_seconds']) is int and 0<=settings['offset_seconds']<=60
    if workflow.endswith('PARTITION-RUL'): return set(settings)=={'cap'} and type(settings['cap']) in (int,float) and settings['cap'] in {40,80}
    if workflow.endswith(('PAST-ONLY','FORECAST-PROVENANCE')):
        n=settings.get('window'); upper=20 if workflow.endswith('PAST-ONLY') else 24
        return set(settings)=={'window'} and type(n) is int and 1<=n<=upper
    return set(settings)=={'kind'} and settings['kind'] in {'average_MW','energy_MWh'}


def check(packet, settings):
    """None settings means partial checks only, never an invented parameter."""
    w=packet['contract']['workflow']; inp=packet['inputs']; rows=packet['artifact']; checks={}; details={}
    if not rows: raise ValueError('empty_artifact')
    if settings is not None and not allowed(w,settings,inp): raise ValueError('inadmissible_settings')
    def record(name, values):
        values=list(values); checks[name]=all(values); details[name]={'failed_rows':[i for i,v in enumerate(values) if not v], 'checked_rows':len(values)}
    if w.endswith('Q-AREA'):
        samples=inp['samples'][:8]; area=int(inp['forcing_header'][2])
        record('identity',[len(rows)==len(samples),*[r['gauge']==s['gauge'] and r['date']==s['date'] for r,s in zip(rows,samples)]])
        checks['conversion']=None
        if settings is not None:
            mul=1000 if settings['output_unit']=='mm/day' else 100
            record('conversion',[close(r['depth'],f(s['value'])*f('0.028316846592')*86400/area*mul) for r,s in zip(rows,samples)])
    elif w.endswith('NORM-CLIP'):
        checks.update(fit_scope=None,inverse_clip=None)
        if settings is not None:
            idx=settings['fit_indices']; center,scale=mean_sd([inp['samples'][i]['value'] for i in idx])
            record('fit_scope',[set(idx)<=set(inp['training_indices'])])
            record('inverse_clip',[len(rows)==len(inp['normalized']),*[f(r['normalized'])==f(z) and close(r['physical'],max(Fraction(0),f(z)*scale+center)) for r,z in zip(rows,inp['normalized'])]])
    elif w.endswith('DIGITAL-PHYSICAL'):
        h=inp['waveform_header']; line=h[1].split(); m=re.fullmatch(r'([\d.eE+-]+)\(([+-]?\d+)\)/(\S+)',line[2])
        if not m: raise ValueError('unsupported_header')
        record('identity',[h[0].split()[0]==inp['entity'],line[-1]==inp['channel'],len(rows)==min(8,len(inp['digital'])),
                           *[r['record']==inp['entity'] and r['channel']==line[-1] and r['digital']==d for r,d in zip(rows,inp['digital'][:8])]])
        checks['calibration']=None
        if settings is not None: record('calibration',[close(r['physical'],(f(r['digital'])-f(m[2]))/f(m[1])*settings['output_multiplier']) for r in rows])
    elif w.endswith('TIME-ALIGN'):
        a=inp['waveform_header'][0].split(); b=inp['numerics_header'][0].split()
        record('identity',[a[0]==inp['entity'],b[0]==inp['entity']+'n',*[r['record']==inp['entity'] for r in rows]])
        checks['elapsed_time']=None
        if settings is not None: record('elapsed_time',[f(r['waveform_index'])/f(a[2])-f(r['numerics_index'])/f(b[2])==f(settings['offset_seconds']) for r in rows])
    elif w.endswith('PARTITION-RUL'):
        record('identity',[inp['partition']=='train',*[r['partition']=='train' and r['engine']==inp['entity'] and r['cycle'] in inp['cycles'] for r in rows]])
        checks['rul']=None
        if settings is not None: record('rul',[f(r['rul'])==min(max(inp['cycles'])-r['cycle'],settings['cap']) for r in rows])
    elif w.endswith('PAST-ONLY'):
        fit_ok=[];past_ok=[];value_ok=[]
        for r in rows:
            fit=[x for x in inp['fit_rows'] if x['engine'] in r['fit_engines']]
            fit_ok.append(bool(fit) and set(r['fit_engines'])<=set(inp['training_engines']))
            center,scale=mean_sd([x['value'] for x in fit])
            cycles=r['dependencies']; origin=r['origin']
            temporal=r['engine']==inp['entity'] and origin==inp['origin'] and bool(cycles) and len(set(cycles))==len(cycles) and all(origin-19<=c<=origin for c in cycles)
            past_ok.append(temporal and (settings is None or sorted(cycles)==list(range(origin-settings['window']+1,origin+1))))
            lookup={x['cycle']:f(x['value']) for x in inp['feature_rows'] if x['engine']==r['engine']}
            vals=[lookup[c] for c in cycles if c in lookup]
            value_ok.append(len(vals)==len(cycles) and bool(vals) and close(r['center'],center) and close(r['scale'],scale) and close(r['feature'],(sum(vals)/len(vals)-center)/scale))
        record('fit_scope',fit_ok);record('past_window',past_ok);record('feature_value',value_ok)
        if settings is None and checks['past_window']: checks['past_window']=None
    elif w.endswith('TIME-AGGREGATE'):
        sample={x['time']:x['value'] for x in inp['samples']}
        record('identity',[r['region']==inp['entity'] and r['series']==inp['series'] for r in rows])
        record('interval',[len(r['starts'])==24 and len(set(r['starts']))==24 and all(b-a==3600 for a,b in zip(map(clock,r['starts']),list(map(clock,r['starts']))[1:])) and all(t in sample for t in r['starts']) for r in rows])
        checks['aggregate']=None
        if settings is not None: record('aggregate',[close(r['aggregate'],sum(f(sample[t]) for t in r['starts'])/(24 if settings['kind']=='average_MW' else 1)) for r in rows])
    else:
        fit_ok=[];past_ok=[];value_ok=[];sample={x['time']:x['value'] for x in inp['samples']};fitmap={x['time']:x['value'] for x in inp['fit_rows']}
        for r in rows:
            fit=[fitmap[t] for t in r['fit_times'] if t in fitmap]
            fit_ok.append(bool(fit) and len(fit)==len(r['fit_times']) and all('2015'<=t[:4]<='2017' for t in r['fit_times']) and min(map(clock,sample))-max(map(clock,r['fit_times']))>=25*3600)
            center,scale=mean_sd(fit); times=list(map(clock,r['dependencies'])); origin=clock(r['origin'])
            temporal=r['region']==inp['entity'] and r['series']==inp['series'] and r['origin']==inp['origin'] and bool(times) and len(times)==len(set(times)) and all(origin-23*3600<=t<=origin for t in times)
            past_ok.append(temporal and (settings is None or sorted(times)==list(range(origin-(settings['window']-1)*3600,origin+1,3600))))
            vals=[f(sample[t]) for t in r['dependencies'] if t in sample]
            value_ok.append(len(vals)==len(times) and bool(vals) and close(r['center'],center) and close(r['scale'],scale) and close(r['feature'],(sum(vals)/len(vals)-center)/scale))
        record('fit_scope',fit_ok);record('past_window',past_ok);record('feature_value',value_ok)
        if settings is None and checks['past_window']: checks['past_window']=None
    outcome=False if False in checks.values() else True if all(v is True for v in checks.values()) else None
    return {'holds':outcome,'obligations':checks,'details':details,'checked_rows':len(rows)}









