"""Shared lowpass source, registration and consumer commands for native engine runs."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
import engine_economic_worker as decision
from sciready_cf.active import lowpass
from sciready_cf.active.external_workflows import Case


def add_bytes(tar, name, data):
    info=tarfile.TarInfo(name)
    info.size=len(data)
    tar.addfile(info,BytesIO(data))


def read_member(tar,name):
    member=tar.getmember(name)
    if not member.isfile() or Path(name).name!=name:
        raise ValueError('expected a flat scientific file')
    return tar.extractfile(member).read()


def unpack_sources(data,folder):
    with tarfile.open(data) as tar:
        row=json.loads(read_member(tar,'request.json'))
        for name in ['request.json',*row['request']['inputs']]:
            (folder/name).write_bytes(read_member(tar,name))
    return row


def unpack_candidate(path,folder):
    folder.mkdir(exist_ok=True)
    with tarfile.open(path) as tar:
        for name in ('invocation.json','filtered.npy'):
            (folder/name).write_bytes(read_member(tar,name))


def produce(source,variant,output):
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        folder=Path(tmp)
        row=unpack_sources(source,folder)
        bundle=folder/'candidate'
        case=Case('lowpass',bundle,folder,row['request'])
        lowpass.rerun(case,bundle,method='fft',precision='single')
        if variant=='binding':
            inv=bundle/'invocation.json'
            content=json.loads(inv.read_text())
            content['parameters']['cutoff']+=1
            inv.write_text(json.dumps(content))
        elif variant=='numerical':
            result=bundle/'filtered.npy'
            values=np.load(result);values[0]+=1
            np.save(result,values)
        with tarfile.open(output,'w') as tar:
            for name in ('invocation.json','filtered.npy'):
                add_bytes(tar,name,(bundle/name).read_bytes())


def consume(source,candidate,mode,output):
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        folder=Path(tmp)
        unpack_sources(source,folder)
        if mode!='native':
            unpack_candidate(candidate,folder/'candidate')
        record=decision.execute(folder/'request.json',folder/'candidate',folder,folder/'receipt.json',mode)
        Path(output).write_text(json.dumps(record,allow_nan=False))


def prepare(destination):
    from robustness_controls import records
    import engine_economic_controls as control
    import nftest_contract_assertions as independent
    root=Path(__file__).resolve().parents[2]
    freeze=json.loads((root/'runs/active/fgcs-fair-stopping-20261113/engines/freeze.json').read_text())
    destination.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for i,row in enumerate(records()):
        key=f'case{i:02d}'
        source=destination/(key+'.tar')
        spec={k:row[k] for k in ('family','entity','request')}
        spec['economic_policy']=freeze['policies'][control.profile(row)]
        with tarfile.open(source,'w') as tar:
            add_bytes(tar,'request.json',json.dumps(spec,sort_keys=True).encode())
            for name in row['request']['inputs']:
                add_bytes(tar,name,(Path(row['sources'])/name).read_bytes())
        checks={}
        for var in ('valid','binding','numerical'):
            with tempfile.TemporaryDirectory(dir=destination) as tmp:
                fixture=Path(tmp)/'candidate.tar'
                produce(source,var,fixture)
                unpack_candidate(fixture,Path(tmp)/'bundle')
                check=independent.inspect(dict(row,bundle=str((Path(tmp)/'bundle').resolve())))
                assert check['decision']==('accept' if var=='valid' else 'reject')
                checks[var]=check['decision']
        signal=np.concatenate([np.load(Path(row['sources'])/n) for n in row['request']['signal_files']])
        ref=np.convolve(signal,np.load(Path(row['sources'])/row['request']['window_file']))
        manifest.append(dict(key=key,entity=row['entity'],fixture_decisions=checks,length=len(ref),
            rms=float(np.sqrt(np.mean(abs(ref)**2))),mean_real=float(np.mean(ref.real))))
    (destination/'inputs.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='op',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('destination',type=Path)
    prod=sub.add_parser('produce');prod.add_argument('source');prod.add_argument('variant',choices=['valid','binding','numerical']);prod.add_argument('output')
    cons=sub.add_parser('consume');cons.add_argument('source');cons.add_argument('candidate');cons.add_argument('mode',choices=['native','consume','audit','fixed','adaptive']);cons.add_argument('output')
    a=vars(p.parse_args());op=a.pop('op')
    {'prepare':prepare,'produce':produce,'consume':consume}[op](**a)
