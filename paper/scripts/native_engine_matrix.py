"""Time official engine caching, audits and recomputation on identical lowpass inputs."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def store(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def command(args,cwd,label,env):
    start=time.perf_counter()
    with (cwd/(label+'.stdout')).open('w') as so,(cwd/(label+'.stderr')).open('w') as se:
        result=subprocess.run(list(map(str,args)),cwd=cwd,env=env,stdout=so,stderr=se,timeout=900)
    if result.returncode:
        raise RuntimeError(f'{label} exited {result.returncode}: '+(cwd/(label+'.stderr')).read_text()[-800:])
    return time.perf_counter()-start


class Nextflow:
    def __init__(self,setup):
        self.s=setup
        p=setup.path
        self.env=dict(os.environ,NXF_HOME=str(setup.nxf_home),NXF_VER='25.10.2',NXF_OFFLINE='true',
                      NXF_ANSI_LOG='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        entries=',\n'.join(f"tuple('{r['key']}',file('{setup.inputs/(r['key']+'.tar')}'))" for r in setup.cases)
        script="""nextflow.enable.dsl=2
params.variant='valid'
params.mode='native'
process PRODUCE {
 cache 'deep'
 maxForks 1
 input:
 tuple val(id),path(src)
 output:
 tuple val(id),path(src),path('candidate.tar')
 script:
 "PYT WORKER produce ${src} ${params.variant} candidate.tar"
}
process CONSUME {
 cache false
 maxForks 1
 input:
 tuple val(id),path(src),path(bundle)
 output:
 path('receipt.json')
 script:
 "PYT WORKER consume ${src} ${bundle ? bundle : 'unused'} ${params.mode} receipt.json"
}
workflow {
 inputs=channel.of(ENTRIES)
 if(params.mode=='native') { CONSUME(inputs.map { id,src -> tuple(id,src,[]) }) }
 else { CONSUME(PRODUCE(inputs)) }
}
""".replace('PYT',str(setup.python)).replace('WORKER',str(setup.worker)).replace('ENTRIES',entries)
        (p/'main.nf').write_text(script)
        (p/'nextflow.config').write_text("executor.name='local'\nexecutor.queueSize=1\ntrace.fields='task_id,hash,name,status,workdir,duration'\n")
        self.seeds={}

    def run(self,var,mode,label,registration=False):
        p=self.s.path
        trace=p/(label+'.trace')
        name='fgcs_'+label.replace('-','_')
        args=[self.s.nextflow,'-log',str(p/(label+'.nf.log')),'run','-name',name,'-with-trace',trace]
        if not registration and mode!='native':args+=['-resume',self.seeds[var]]
        args+=['main.nf','--mode',mode,'--variant',var]
        start=time.perf_counter()
        outer=command(args,p,label,self.env)
        with trace.open() as stream:rows=list(csv.DictReader(stream,delimiter='\t'))
        receipts=[read(Path(r['workdir'])/'receipt.json') for r in rows if 'CONSUME' in r['name']]
        cached=sum(r['status']=='CACHED' and 'PRODUCE' in r['name'] for r in rows)
        wall=time.perf_counter()-start
        if registration:
            matches=[l.split('\t')[5] for l in (p/'.nextflow/history').read_text().splitlines()
                     if l.split('\t')[2]==name and l.split('\t')[3]=='OK']
            assert len(matches)==1
            self.seeds[var]=matches[0]
        return dict(wall_s=wall,engine_s=outer,cache_hits=cached,receipts=receipts,
                    producer_jobs=sum('PRODUCE' in r['name'] and r['status']=='COMPLETED' for r in rows))


class Pegasus:
    def __init__(self,setup):
        self.s=setup
        self.home=setup.pegasus
        sys.path[:0]=[str(self.home/'lib/python3.12/dist-packages'),str(self.home/'lib/pegasus/externals/python')]
        import Pegasus.api as api
        self.a=api
        self.env=dict(os.environ,PATH=str(self.home/'bin')+':'+os.environ['PATH'],
                      PEGASUS_PYTHON=str(setup.python),PEGASUS_HOME=str(self.home),
                      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        self.catalog={}

    def run(self,var,mode,label,registration=False):
        a,s=self.a,self.s
        p=s.path/label;p.mkdir(exist_ok=True)
        clock=time.perf_counter()
        site=a.Site('local',arch=a.Arch.X86_64,os_type=a.OS.LINUX).add_directories(
            a.Directory(a.Directory.SHARED_SCRATCH,str(p/'scratch')).add_file_servers(a.FileServer('file://'+str(p/'scratch'),a.Operation.ALL)),
            a.Directory(a.Directory.LOCAL_STORAGE,str(p/'storage')).add_file_servers(a.FileServer('file://'+str(p/'storage'),a.Operation.ALL)))
        site.add_profiles(a.Namespace.ENV,PEGASUS_HOME=str(self.home))
        tr=a.Transformation('worker',site='local',pfn=str(s.python),is_stageable=False)
        wf=a.Workflow('lowpass').add_site_catalog(a.SiteCatalog().add_sites(site)).add_transformation_catalog(a.TransformationCatalog().add_transformations(tr))
        rc=a.ReplicaCatalog();verified=[];metadata=[]
        def register(file,path):
            h=sha256(path.read_bytes()).hexdigest()
            rc.add_replica('local',file,str(path),checksum={'sha256':h})
            verified.append(file.lfn+'='+str(path))
            metadata.append({'_id':file.lfn,'_attributes':{'checksum.type':'sha256','checksum.value':h}})
        for r in s.cases:
            k=r['key']
            src=a.File(k+'.tar');register(src,s.inputs/(k+'.tar'))
            receipt=a.File(k+'-receipt.json')
            if mode=='native':
                consumer=a.Job(tr).add_args(str(s.worker),'consume',src,'unused',mode,receipt).add_inputs(src)
            else:
                candidate=a.File(k+'-'+var+'-candidate.tar')
                producer=a.Job(tr).add_args(str(s.worker),'produce',src,var,candidate).add_inputs(src).add_outputs(candidate,stage_out=registration,register_replica=False)
                wf.add_jobs(producer)
                if not registration:register(candidate,self.catalog[var,k])
                consumer=a.Job(tr).add_args(str(s.worker),'consume',src,candidate,mode,receipt).add_inputs(src,candidate)
            wf.add_jobs(consumer.add_outputs(receipt,stage_out=True,register_replica=False))
        wf.add_replica_catalog(rc).write(p/'workflow.yml')
        store(p/'registered.meta',metadata)
        (p/'pegasus.properties').write_text('pegasus.code.generator=Shell\npegasus.data.configuration=sharedfs\npegasus.integrity.checking=full\npegasus.metrics.app=off\npegasus.transfer.threads=1\n')
        prep=time.perf_counter()-clock
        check=command([self.home/'bin/pegasus-integrity','--verify',';;;'.join(verified),'--print-timings'],p,'integrity',self.env)
        plan=command([self.home/'bin/pegasus-plan','--conf','pegasus.properties','--dir','submit','--relative-submit-dir','run','--sites','local','--output-sites','local','--cleanup','none','workflow.yml'],p,'plan',self.env)
        execution=command([self.home/'bin/pegasus-run',p/'submit/run'],p,'execution',self.env)
        receipts=[read(x) for x in sorted((p/'storage').rglob('*-receipt.json'))]
        wall=time.perf_counter()-clock
        if registration:
            for r in s.cases:
                k=r['key']
                candidates=list((p/'storage').rglob(k+'-'+var+'-candidate.tar'))
                assert len(candidates)==1
                self.catalog[var,k]=candidates[0]
        # The official Shell executor records one kickstart file per executed job.
        jobs=sorted(f.name for f in (p/'submit/run').rglob('worker_*.out.000'))
        assert len(jobs)==len(s.cases)*(2 if registration else 1),(label,jobs)
        return dict(wall_s=wall,preparation_s=prep,integrity_s=check,plan_s=plan,execution_s=execution,
                    receipts=receipts,planned_worker_jobs=len(jobs),worker_records=jobs,
                    cache_hits=(len(s.cases) if mode!='native' and not registration and len(jobs)==len(s.cases) else 0),
                    producer_jobs=len(s.cases) if registration else 0)


def check(row,var,mode,cases):
    records={r['entity']:r for r in row['receipts']}
    assert len(records)==len(cases) and len(row['receipts'])==len(cases)
    meets,valid_releases,consumed=0,0,0
    for case in cases:
        r=records[case['entity']];value=r['value']
        numeric=(value['length']==case['length'] and all(abs(value[k]-case[k])<=1e-5*max(1,abs(case[k])) for k in ('rms','mean_real')))
        accepted=case['fixture_decisions'][var]=='accept'
        if r['path']=='native':assert numeric
        else:consumed+=1
        if r['path']=='reuse':
            assert accepted and r['audit']['certificate']['valid']
            valid_releases+=1
        meets+=int(numeric and (r['path']=='native' or accepted))
    return dict(meets_request=meets,certificate_releases=valid_releases,candidates_consumed=consumed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine',choices=['Nextflow','Pegasus','Galaxy']);p.add_argument('path',type=Path)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--pilot',action='store_true')
    p.add_argument('--resume',action='store_true',help='Continue an interrupted matrix using its registrations')
    p.add_argument('--galaxy-repeat-block',nargs=2,metavar=('VARIANT','REPEAT'),
                   help='Repeat all five strategies from a Galaxy randomization block')
    p.add_argument('--registered-from',type=Path,help='Completed Galaxy matrix whose registered objects are reused')
    p.add_argument('--nextflow',type=Path);p.add_argument('--nxf-home',type=Path);p.add_argument('--pegasus',type=Path)
    p.add_argument('--galaxy-url',default='http://127.0.0.1:18763');p.add_argument('--galaxy-key-file',type=Path)
    args=p.parse_args();args.path=args.path.resolve();args.inputs=args.inputs.resolve()
    args.path.mkdir(exist_ok=args.resume,parents=True)
    args.worker=Path(__file__).resolve().with_name('native_cache_worker.py');args.python=Path(sys.executable)
    args.cases=read(args.inputs/'inputs.json')
    if args.pilot:args.cases=[args.cases[0]]
    if bool(args.galaxy_repeat_block)!=bool(args.registered_from):
        p.error('Use --galaxy-repeat-block together with --registered-from.')
    if args.registered_from:
        variant,rep=args.galaxy_repeat_block
        if args.engine!='Galaxy' or args.pilot or variant not in ('valid','binding','numerical') or rep not in ('0','1','2'):
            p.error('Select a full Galaxy block using a candidate condition and repeat 0, 1 or 2.')
        original=read(args.registered_from/'setup.json')
        assert original['engine']=='Galaxy' and not original['pilot'] and original['entities']==[r['entity'] for r in args.cases]
    if args.engine=='Galaxy':
        from galaxy_native_matrix import Galaxy
        system=Galaxy(args)
    else:system={'Nextflow':Nextflow,'Pegasus':Pegasus}[args.engine](args)
    variants=('valid','binding','numerical')
    store(args.path/'setup.json',{'engine':args.engine,'entities':[r['entity'] for r in args.cases],
                                  'seed':20261120,'pilot':args.pilot})
    for var in variants if not args.pilot else ('valid',):
        saved=args.path/('registered-'+var+'.json')
        if args.registered_from:
            assert len(read(args.registered_from/saved.name)['receipts'])==len(args.cases)
            continue
        if args.resume and saved.exists():
            state=read(saved)
            if args.engine=='Nextflow':system.seeds[var]=state['session_uuid']
            elif args.engine=='Pegasus':
                for k,v in state['registered_files'].items():system.catalog[var,k]=Path(v)
            continue
        row=system.run(var,'consume','seed_'+var,True)
        assert len(row['receipts'])==len(args.cases)
        if args.engine=='Nextflow':row['session_uuid']=system.seeds[var]
        elif args.engine=='Pegasus':row['registered_files']={r['key']:str(system.catalog[var,r['key']]) for r in args.cases}
        store(saved,row)
    blocks=[(var,rep) for var in variants for rep in range(3)]
    random.Random(20261120).shuffle(blocks)
    if args.pilot:blocks=[('valid',0)]
    if args.galaxy_repeat_block:blocks=[(variant,int(rep))]
    for var,rep in blocks:
        methods=['native','consume','audit','fixed','adaptive']
        random.Random(f'20261120/{var}/{rep}').shuffle(methods)
        for mode in methods:
            label=f'{var}_{rep}_{mode}'
            saved=args.path/('batch-'+label+'.json')
            if args.resume and saved.exists():
                old=read(saved)
                if old.get('cache_hits')==(0 if mode=='native' else len(args.cases)) and old.get('meets_request')==(0 if mode=='consume' and var!='valid' else len(args.cases)):
                    continue
            run_label=label+'_r'+str(int(time.time())) if args.resume else label
            start=time.time()
            row=system.run(var,mode,run_label)
            row.update(started_epoch=start,finished_epoch=time.time())
            row.update(variant=var,repeat=rep,mode=mode,engine=args.engine,**check(row,var,mode,args.cases))
            store(saved,row)
            assert row['cache_hits']==(0 if mode=='native' else len(args.cases)),(label,row['cache_hits'])
            assert row['meets_request']==(0 if mode=='consume' and var!='valid' else len(args.cases))
            print(args.engine,label,round(row['wall_s'],3),row['meets_request'],flush=True)


if __name__=='__main__':
    main()
