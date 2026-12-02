"""Registered-candidate economic strategies in Nextflow and Pegasus."""
import argparse
from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
import random
import statistics as st
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
import mainstream_controls as m
from robustness_controls import relocate,records
import engine_economic_worker as worker
import nftest_contract_assertions as independent
from sciready_cf.active import lowpass
from sciready_cf.active.external_workflows import Case
from sciready_cf.active.costs import CertificateCost
from sciready_cf.active.static_selection import select_economic_order
import numpy as np

OUT=Path(os.environ.get('FGCS_RUN_DIR',ROOT/'runs/active/fgcs-fair-stopping-20261113/engines'))
DECIDER=ROOT/'paper/scripts/engine_economic_worker.py'


def profile(row):
    return str(row['request']['parameters']['length'])+'-'+str(len(row['request']['signal_files']))


def calibrate():
    source=json.loads((ROOT/'runs/active/fgcs-paper-ready-20261024/cases.json').read_text())['cases']
    fit=[deepcopy(r) for r in source if (r['family'],r['partition'],r['variant'])==('lowpass','fit','fft_single')]
    assert len(fit)==6
    result=dict(policies={},measurements=[],prior_valid=.5,native='same fresh Python producer command for direct and fallback')
    for row in fit:
        row['sources']=str(relocate(row['sources']));row['bundle']=str(relocate(row['bundle']))
        case=Case('lowpass',Path(row['bundle']),Path(row['sources']),row['request']);values=[]
        for rep in range(3):
            context=lowpass.LowpassContext(case);pending=dict(lowpass.SCHEMA);obs=[]
            rng=random.Random(str((20261113,row['entity'],rep)))
            while pending:
                name=rng.choice(sorted(n for n,parents in pending.items() if set(parents)<=context.done))
                obs.append(context.perform(name));del pending[name]
            cert=lowpass.verify(case,obs,'accept');assert cert['valid']
            consumed=lowpass.consume(case,context)
            rerun=worker.native(row,row['sources'],OUT/'calibration'/profile(row)/str(rep))
            values.append(dict(observations=obs,certificate=cert,consume=consumed,native=rerun))
        costs={n:st.median(next(o['wall_s'] for o in v['observations'] if o['action']==n) for v in values) for n,_ in lowpass.SCHEMA}
        cert=dict(base=st.median(max(0.,v['certificate']['wall_s']-sum(v['certificate']['action_costs'].values())) for v in values),
            actions={n:st.median(v['certificate']['action_costs'][n] for v in values) for n,_ in lowpass.SCHEMA})
        economic=dict(rerun=st.median(v['native']['wall_s'] for v in values),reuse=st.median(v['consume']['wall_s'] for v in values),certificate=CertificateCost.from_dict(cert),future_plan=0.)
        selected=select_economic_order(lowpass.make_model(row['request'],costs=costs),**economic,timeout=240)
        result['policies'][profile(row)]=dict(costs=costs,certificate=cert,rerun=economic['rerun'],reuse=economic['reuse'],order=selected['order'],selection=selected)
        result['measurements'].append(dict(entity=row['entity'],values=values))
        print('calibrated',profile(row),flush=True)
    with (OUT/'freeze.json').open('x') as f:json.dump(result,f,indent=2)


class Nextflow(m.Nextflow):
    def __init__(self,dest,rows):
        super().__init__(dest,rows)
        pipeline=(dest/'main.nf').read_text()
        pipeline=pipeline.replace('process CONSUME {','process CONSUME {\n    stageInMode \'copy\'')
        pipeline=pipeline.replace("params.mode = 'native'","params.mode = 'native'\nparams.direct = false")
        pipeline=pipeline.replace("tuple val(entity), path(request), path('candidate')","tuple val(entity), path(request), path(source_files), path('candidate')")
        pipeline=pipeline.replace('tuple val(entity), path(request), path(candidate)','tuple val(entity), path(request), path(source_files), path(candidate)')
        old=f'{m.PYTHON} {m.WORKER} consume ${{request}} ${{candidate}} receipt.json --mode ${{params.mode}}'
        pipeline=pipeline.replace(old,f"{m.PYTHON} {DECIDER} ${{request}} ${{candidate ? candidate : '.'}} . receipt.json ${{params.mode}}")
        pipeline=pipeline.replace('CONSUME(PRODUCE(inputs))',"if (params.direct) { CONSUME(inputs.map { id, req, src -> tuple(id, req, src, []) }) }\n    else { CONSUME(PRODUCE(inputs)) }")
        (dest/'main.nf').write_text(pipeline)

    def run(self,label,mode,resume=True):
        # A native batch has the same decision task, but omits cached-producer lookup.
        (self.dest/'nextflow.config').write_text("executor.name='local'\nexecutor.queueSize=1\ntrace.fields='task_id,hash,name,status,workdir,duration,realtime,read_bytes,write_bytes'\nparams.direct="+str(mode=='native' and label!='registration').lower()+'\n')
        return super().run(label,'consume' if label=='registration' else mode,resume)


class Pegasus(m.Pegasus):
    def run(self,label,mode,resume=True,refresh_checksums=False):
        # Generate the official workflow with the native producer available for
        # initial materialization; economic runs replace it by registered outputs.
        if label=='registration':return super().run(label,'native',False)
        a=self.api;dest=self.dest/label;dest.mkdir(exist_ok=False);start=time.perf_counter()
        site=a['Site']('local',arch=a['Arch'].X86_64,os_type=a['OS'].LINUX).add_directories(
            a['Directory'](a['Directory'].SHARED_SCRATCH,str(dest/'scratch')).add_file_servers(a['FileServer']('file://'+str(dest/'scratch'),a['Operation'].ALL)),
            a['Directory'](a['Directory'].LOCAL_STORAGE,str(dest/'storage')).add_file_servers(a['FileServer']('file://'+str(dest/'storage'),a['Operation'].ALL)))
        site.add_profiles(a['Namespace'].ENV,PEGASUS_HOME=str(m.INSTALL))
        tr=a['Transformation']('decision',site='local',pfn=str(m.PYTHON),is_stageable=False)
        wf=a['Workflow']('economic').add_site_catalog(a['SiteCatalog']().add_sites(site)).add_transformation_catalog(a['TransformationCatalog']().add_transformations(tr))
        rc=a['ReplicaCatalog']();entries=[];files=[]
        def register(file,path):
            digest=m.sha(path);rc.add_replica('local',file,str(path),checksum={'sha256':digest})
            entries.append({'_id':file.lfn,'_attributes':{'checksum.type':'sha256','checksum.value':digest}})
            files.append(file.lfn+'='+str(path))
        for i,row in enumerate(self.rows):
            entity=f'case{i:02d}';request=a['File'](entity+'.json');register(request,self.dest/'requests'/request.lfn)
            sources=[]
            for name in row['request']['inputs']:
                file=a['File'](entity+'/sources/'+name);register(file,Path(row['sources'])/name);sources.append(file)
            candidate=[]
            if mode!='native':
                for name in ('filtered.npy','invocation.json'):
                    file=a['File'](entity+'/'+name);register(file,self.registered[file.lfn]['path']);candidate.append(file)
            receipt=a['File'](entity+'-receipt.json')
            job=a['Job'](tr).add_args(str(DECIDER),request,entity,entity+'/sources',receipt,mode).add_inputs(request,*sources,*candidate).add_outputs(receipt,stage_out=True,register_replica=False)
            wf.add_jobs(job)
        wf.add_replica_catalog(rc).write(dest/'workflow.yml');m.write(dest/'registered.meta',entries)
        (dest/'pegasus.properties').write_text('pegasus.code.generator=Shell\npegasus.data.configuration=sharedfs\npegasus.metrics.app=off\npegasus.transfer.threads=1\n')
        preparation=time.perf_counter()-start
        integrity=m.command([m.INSTALL/'bin/pegasus-integrity','--verify',';;;'.join(files),'--print-timings'],dest,dest/'integrity',self.env)
        assert integrity['exit_code']==0
        plan=m.command([m.INSTALL/'bin/pegasus-plan','--conf','pegasus.properties','--dir','submit','--relative-submit-dir','run','--sites','local','--output-sites','local','--cleanup','none','workflow.yml'],dest,dest/'planning',self.env)
        assert plan['exit_code']==0
        execution=m.command([m.INSTALL/'bin/pegasus-run',dest/'submit/run'],dest,dest/'execution',self.env)
        result=dict(system='Pegasus',label=label,mode=mode,preparation_s=preparation,integrity=integrity,planning=plan,execution=execution,
            wall_s=preparation+integrity['wall_s']+plan['wall_s']+execution['wall_s'],exit_code=execution['exit_code'],
            receipts=[json.loads(p.read_text()) for p in sorted((dest/'storage').rglob('*-receipt.json'))])
        m.write(dest/'result.json',result);return result


def evaluate(system_name,pilot,tag,resume_matrix=False):
    frozen=json.loads((OUT/'freeze.json').read_text());rows=records()
    if pilot:rows=[rows[0],rows[-1]]
    for row in rows:row['economic_policy']=frozen['policies'][profile(row)]
    dest=OUT/(system_name.lower()+('-pilot' if pilot else '-economic')+tag)
    if resume_matrix:
        assert system_name=='Nextflow' and not pilot
        saved=json.loads((dest/'timings.json').read_text())
        system=Nextflow.__new__(Nextflow)
        system.dest,system.rows=dest,rows
        system.env=dict(os.environ,NXF_HOME=str(ROOT/'.lab/tools/nextflow'),NXF_VER='25.10.2',
            NXF_OFFLINE='true',NXF_ANSI_LOG='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
            PATH='/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin')
        registration=saved['registration'];system.registration=registration
    else:
        system=(Nextflow if system_name=='Nextflow' else Pegasus)(dest,rows)
        registration=system.run('registration','native',False)
    assert registration['exit_code']==0
    if system_name=='Nextflow':
        bundles={json.loads(next(Path(p).parent.glob('case*.json')).read_text())['entity']:Path(p) for p in registration['bundles']}
    else:bundles={r['entity']:Path(system.registered[f'case{i:02d}/filtered.npy']['path']).parent for i,r in enumerate(rows)}
    if resume_matrix:
        pristine={}
        for row in rows:
            path=dest/'restored-registration'/row['entity']
            lowpass.rerun(Case('lowpass',Path(row['bundle']),Path(row['sources']),row['request']),path,
                method='fft',precision='single')
            pristine[row['entity']]=path
    else:pristine=bundles
    originals={key:((p/'invocation.json').read_bytes(),np.load(p/'filtered.npy').copy()) for key,p in pristine.items()}
    references={}
    for row in rows:
        signal=np.concatenate([np.load(Path(row['sources'])/n) for n in row['request']['signal_files']])
        ref=np.convolve(signal,np.load(Path(row['sources'])/row['request']['window_file']))
        references[row['entity']]=dict(length=len(ref),rms=float(np.sqrt(np.mean(abs(ref)**2))),mean_real=float(np.mean(ref.real)))
    matrix=[(variant,repeat,mode) for variant in ('valid','early','late') for repeat in range(1 if pilot else 3) for mode in ('native','audit','fixed','adaptive')]
    random.Random(20261113).shuffle(matrix)
    observations=saved['rows'] if resume_matrix else []
    fixtures=saved['independent_fixtures'] if resume_matrix else {}
    completed={(r['variant'],r['repeat'],r['strategy']) for r in observations}
    if pilot:matrix.sort(key=lambda item:item!=('valid',0,'audit'))
    for variant,repeat,mode in matrix:
        if (variant,repeat,mode) in completed:continue
        for row in rows:
            path=bundles[row['entity']];inv,values=originals[row['entity']];inv=json.loads(inv)
            if variant=='early':inv['parameters']['cutoff']+=1
            (path/'invocation.json').write_text(json.dumps(inv))
            values=values.copy()
            if variant=='late':values[0]+=1
            np.save(path/'filtered.npy',values)
            fixture_key=variant+'/'+row['entity']
            if fixture_key not in fixtures:
                check_row=deepcopy(row);check_row['bundle']=str(path)
                check=independent.inspect(check_row)
                assert check['decision']==('accept' if variant=='valid' else 'reject')
                fixtures[fixture_key]=check
        host_load_start=os.getloadavg()
        label=f'{variant}_{repeat}_{mode}'+('_continued' if resume_matrix else '')
        result=system.run(label,mode,True)
        result['continued_after_interruption']=resume_matrix
        result['host_load_start']=host_load_start;result['host_load_end']=os.getloadavg()
        assert result['exit_code']==0 and len(result['receipts'])==len(rows)
        if system_name=='Nextflow':
            assert result['cached_producers']==(0 if mode=='native' else len(rows))
        for receipt in result['receipts']:
            audit=receipt.get('audit')
            if audit is not None:
                assert all('data_error' not in ob['detail'] for ob in audit['observations'])
                if mode=='audit':assert audit['decision']==('accept' if variant=='valid' else 'reject')
                if audit['certificate'] is not None:
                    assert audit['decision']==('accept' if variant=='valid' else 'reject')
            expected=references[receipt['entity']];actual=receipt['value']
            assert actual['length']==expected['length']
            assert abs(actual['rms']-expected['rms'])<=1e-5*max(1,abs(expected['rms']))
            assert abs(actual['mean_real']-expected['mean_real'])<=1e-5*max(1,abs(expected['mean_real']))
        observations.append(dict(variant=variant,repeat=repeat,strategy=mode,**result))
        m.write(dest/'timings.json',dict(rows=observations,registration=registration,independent_fixtures=fixtures))
        print(system_name,variant,repeat,mode,round(result['wall_s'],3),[r['path'] for r in result['receipts']],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['calibrate','pilot','evaluate']);p.add_argument('--system',choices=['Nextflow','Pegasus'])
    p.add_argument('--tag',default='')
    p.add_argument('--resume-matrix',action='store_true')
    p.add_argument('--command-timeout',type=float,default=300)
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    m.command=partial(m.command,timeout=args.command_timeout)
    if args.phase=='calibrate':calibrate()
    else:evaluate(args.system,args.phase=='pilot',args.tag,args.resume_matrix)
