"""Economic decisions inside an official engine task, with a common native command."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from sciready_cf.active import lowpass
from sciready_cf.active.external_workflows import Case
from sciready_cf.active.costs import CertificateCost


def native(row, sources, destination):
    destination=Path(destination).resolve(); destination.mkdir(parents=True,exist_ok=True)
    request=destination/'request.json';request.write_text(json.dumps(row))
    start=time.perf_counter()
    command=[sys.executable,str(ROOT/'paper/scripts/mainstream_worker.py'),'produce',str(request),
             str(destination/'candidate'),str(destination/'producer.json'),'--sources',str(sources)]
    run=subprocess.run(command,text=True,capture_output=True,check=True)
    (destination/'producer.stdout').write_text(run.stdout);(destination/'producer.stderr').write_text(run.stderr)
    produced=Case('lowpass',destination/'candidate',Path(sources),row['request'])
    consumed=lowpass.consume(produced)
    return dict(wall_s=time.perf_counter()-start,command=command,consumption=consumed,
                producer=json.loads((destination/'producer.json').read_text()))


def execute(request,bundle,sources,receipt,mode):
    row=json.loads(Path(request).read_text());start=time.perf_counter()
    result=dict(entity=row['entity'],mode=mode)
    if mode=='native':
        result['native']=native(row,sources,Path(receipt).parent/(Path(receipt).stem+'-native'))
        result['value']=result['native']['consumption']['value'];result['path']='native'
    elif mode=='consume':
        case=Case('lowpass',Path(bundle),Path(sources),row['request'])
        result['consumption']=lowpass.consume(case);result['value']=result['consumption']['value'];result['path']='consume'
    elif mode=='assertion':
        from nftest_contract_assertions import inspect
        # The assertion code opens the bytes independently of the audit, model and certificate.
        assertion_inputs = dict(id=row['entity'], family=row['family'], entity=row['entity'],
                                variant=None, request=row['request'],
                                sources=str(Path(sources).resolve()), bundle=str(Path(bundle).resolve()))
        result['assertion'] = inspect(assertion_inputs, stop_on_violation=True)
        if result['assertion']['decision']=='accept':
            case=Case('lowpass',Path(bundle),Path(sources),row['request'])
            result['consumption']=lowpass.consume(case)
            result['value']=result['consumption']['value'];result['path']='assertion'
        else:
            result['native']=native(row,sources,Path(receipt).parent/(Path(receipt).stem+'-native'))
            result['value']=result['native']['consumption']['value'];result['path']='native'
    else:
        case=Case('lowpass',Path(bundle),Path(sources),row['request']);policy=row['economic_policy']
        kwargs=dict(costs=policy['costs'],return_context=True)
        if mode=='audit':method='full_audit'
        else:
            method='static' if mode=='fixed' else 'CAV-Plan'
            kwargs.update(order=policy['order'],economic=dict(rerun=policy['rerun'],reuse=policy['reuse'],
                certificate=CertificateCost.from_dict(policy['certificate']),future_plan=0.0))
        audit,context=lowpass.audit(case,method,**kwargs);result['audit']=audit
        if audit['decision']=='accept':
            result['consumption']=lowpass.consume(case,context);result['value']=result['consumption']['value']
            result['path']='reuse'
        else:
            result['native']=native(row,sources,Path(receipt).parent/(Path(receipt).stem+'-native'))
            result['value']=result['native']['consumption']['value'];result['path']='native'
    result['worker_s']=time.perf_counter()-start
    Path(receipt).write_text(json.dumps(result,allow_nan=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('request');p.add_argument('bundle');p.add_argument('sources')
    p.add_argument('receipt');p.add_argument('mode',choices=['native','audit','fixed','adaptive','consume','assertion'])
    execute(**vars(p.parse_args()))
