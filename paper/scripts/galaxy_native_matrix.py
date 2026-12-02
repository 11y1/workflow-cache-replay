"""Galaxy Tools and Workflows API adapter for the native-cache benchmark."""
import argparse
import json
from pathlib import Path
import secrets
import time
from uuid import NAMESPACE_URL, uuid5

import requests
import yaml

from native_engine_matrix import read, store


def configure(root,python,worker):
    data=root.parent/'galaxy-study-data';data.mkdir(exist_ok=True)
    tools=root/'tools'/'fgcs';tools.mkdir(exist_ok=True)
    def select(name,options):
        return '<param name="'+name+'" type="select">'+''.join(
            f'<option value="{opt}">{opt}</option>' for opt in options)+'</param>'
    variants=('valid','binding','numerical')
    modes=('native','consume','audit','fixed','adaptive')
    outside='<param name="src" type="data" format="data" label="Source archive"/>'
    for tool,argv,params,out,fmt in [
        ('candidate','produce "$src" "$variant" "$candidate"',outside+select('variant',variants),'candidate','data'),
        ('consumer','consume "$src" "$bundle" "$mode" "$receipt"',outside+
         '<param name="bundle" type="data" format="data" optional="true" label="Registered candidate"/>'+
         select('mode',modes)+'<param name="ticket" type="text" value="registration" label="Consumer invocation"/>','receipt','txt')]:
        (tools/(tool+'.xml')).write_text(f'''<tool id="fgcs_{tool}" name="FGCS {tool}" version="1.0" profile="24.2">
<command detect_errors="exit_code"><![CDATA[{python} {worker} {argv}]]></command>
<inputs>{params}</inputs><outputs><data name="{out}" format="{fmt}" /></outputs></tool>''')
    (root/'config/fgcs_tools.xml').write_text('<toolbox><tool file="data_source/upload.xml"/><tool file="fgcs/candidate.xml"/><tool file="fgcs/consumer.xml"/></toolbox>')
    (root/'config/fgcs_jobs.yml').write_text(yaml.safe_dump({'runners':{'local':{
        'load':'galaxy.jobs.runners.local:LocalJobRunner','workers':1}},'execution':{'default':'local','environments':{'local':{'runner':'local'}}}}))
    key=data/'admin-key';credential=data/'study-password'
    for file in (key,credential):
        if not file.exists():
            file.write_text(secrets.token_hex(24));file.chmod(0o600)
    config=root/'config/fgcs.yml'
    conf=dict(data_dir=str(data),database_connection='sqlite:///'+str(data/'galaxy.sqlite'),database_auto_migrate=True,
              tool_config_file=str(root/'config/fgcs_tools.xml'),job_config_file=str(root/'config/fgcs_jobs.yml'),
              bootstrap_admin_api_key=key.read_text(),admin_users='study@fgcs.invalid',allow_user_creation=True,
              conda_auto_install=False,conda_auto_init=False,enable_celery_tasks=False,
              job_handler_monitor_sleep=.25,job_runner_monitor_sleep=.25,workflow_monitor_sleep=.25)
    config.write_text(yaml.safe_dump({'galaxy':conf}));config.chmod(0o600)


def authorize(url,data):
    key=data/'study-key'
    if key.exists():return
    email='study@fgcs.invalid';pw=(data/'study-password').read_text()
    s=requests.Session()
    r=s.post(url+'/api/users',headers={'x-api-key':(data/'admin-key').read_text()},
             json=dict(email=email,password=pw,username='fgcsstudy'),timeout=30)
    if r.status_code not in (200,201) and 'already' not in r.text.lower():r.raise_for_status()
    import base64
    credential=base64.b64encode((email+':'+pw).encode()).decode()
    auth=s.get(url+'/api/authenticate/baseauth',headers={'Authorization':'Basic '+credential},timeout=30)
    auth.raise_for_status()
    key.write_text(auth.json()['api_key']);key.chmod(0o600)


def workflow(variant,mode):
    def step(i,kind,name,state,connections):
        return {'id':i,'type':kind,'name':name,'label':None,'position':{'left':120+200*i,'top':40},
                'tool_id':name if kind=='tool' else None,'tool_version':'1.0' if kind=='tool' else None,
                'tool_state':json.dumps(state),'input_connections':connections,'inputs':[],'outputs':[],
                'post_job_actions':{},'workflow_outputs':[],'content_id':name if kind=='tool' else None}
    conn=lambda n,k:{'id':n,'output_name':k}
    connected={'__class__':'ConnectedValue'}
    source=step(0,'data_input','Source',{'name':'Source','optional':False},{})
    steps=[source]
    if mode!='native':
        steps.append(step(1,'tool','fgcs_candidate',{'src':connected,'variant':variant},{'src':conn(0,'output')}))
    idx=len(steps)
    inputs={'src':conn(0,'output')};state={'src':connected,'bundle':None,'mode':mode,'ticket':'registration'}
    if mode!='native':inputs['bundle']=conn(1,'candidate');state['bundle']=connected
    con=step(idx,'tool','fgcs_consumer',state,inputs)
    con['workflow_outputs']=[{'label':'receipt','output_name':'receipt','uuid':str(uuid5(NAMESPACE_URL,'fgcs/receipt'))}]
    steps.append(con)
    return {'a_galaxy_workflow':'true','format-version':'0.1','annotation':'','name':'FGCS_'+variant+'_'+mode,
            'steps':{str(x['id']):x for x in steps}}


class Galaxy:
    def __init__(self,setup):
        self.s=setup;self.http=requests.Session();self.url=setup.galaxy_url.rstrip('/')
        self.http.headers['x-api-key']=setup.galaxy_key_file.read_text().strip()
        path=setup.path/'galaxy-objects.json'
        registered=getattr(setup,'registered_from',None)
        if registered or setup.resume and path.exists():
            objects=read(registered/path.name if registered else path)
            if registered:store(path,objects)
            self.history,self.sources,self.workflows=objects['history'],objects['sources'],objects['workflows']
            return
        self.history=self.api('POST','/api/histories',json={'name':'FGCS '+setup.path.name})['id']
        self.sources={};self.workflows={}
        for case in setup.cases:
            k=case['key']
            with (setup.inputs/(k+'.tar')).open('rb') as f:
                payload={'history_id':self.history,'tool_id':'upload1','inputs':json.dumps({'dbkey':'?','file_type':'tar',
                       'files_0|type':'upload_dataset','files_0|NAME':k+'.tar','files_0|to_posix_lines':False})}
                result=self.api('POST','/api/tools',data=payload,files={'files_0|file_data':(k+'.tar',f,'application/octet-stream')})
            self.sources[k]=result['outputs'][0]['id']
        for dataset in self.sources.values():self.wait_dataset(dataset)
        for v in ('valid','binding','numerical'):
            for m in ('native','consume','audit','fixed','adaptive'):
                result=self.api('POST','/api/workflows',json={'workflow':workflow(v,m)})
                self.workflows[v+'/'+m]=result['id']
        store(path,dict(history=self.history,sources=self.sources,workflows=self.workflows))

    def api(self,method,path,**kwargs):
        r=self.http.request(method,self.url+path,timeout=60,**kwargs)
        if not r.ok:raise RuntimeError(f'Galaxy {method} {path} HTTP {r.status_code}: {r.text[:450]}')
        return r.json()

    def wait_dataset(self,id):
        end=time.monotonic()+300
        while time.monotonic()<end:
            d=self.api('GET','/api/datasets/'+id)
            if d['state']=='ok':return
            if d['state'] in ('error','failed_metadata','discarded'):raise ValueError((id,d.get('misc_info')))
            time.sleep(.25)
        raise TimeoutError(id)

    def run(self,var,mode,label,registration=False):
        start=time.perf_counter();invocations=[]
        for r in self.s.cases:
            params={str(1 if mode=='native' else 2):{'ticket':self.s.path.name+'_'+label}}
            data={'history':'hist_id='+self.history,'inputs_by':'step_index','inputs':{'0':{'src':'hda','id':self.sources[r['key']]}},
                  'parameters':params,'parameters_normalized':True,'use_cached_job':mode!='native' and not registration}
            res=self.api('POST','/api/workflows/'+self.workflows[var+'/'+mode]+'/invocations',json=data)
            invocations.append((res[0] if isinstance(res,list) else res)['id'])
        receipts=[];elapsed_ids=[]
        for id in invocations:
            end=time.monotonic()+600
            while time.monotonic()<end:
                inv=self.api('GET','/api/invocations/'+id)
                if inv['state'] in ('failed','cancelled'):raise RuntimeError((id,inv.get('messages')))
                if inv.get('outputs',{}).get('receipt'):break
                time.sleep(.25)
            else:raise TimeoutError(id)
            output=inv['outputs']['receipt']['id']
            self.wait_dataset(output)
            receipts.append(self.api('GET',f'/api/histories/{self.history}/contents/{output}/display'))
            elapsed_ids.append(output)
        wall=time.perf_counter()-start
        jobs=[]
        for id in invocations:
            for job in self.api('GET','/api/jobs',params={'invocation_id':id}):
                detail=self.api('GET','/api/jobs/'+job['id'],params={'full':'true'})
                jobs.append({k:detail.get(k) for k in ('id','tool_id','state','copied_from_job_id')})
        assert all(j['state']=='ok' for j in jobs)
        consumers=[j for j in jobs if j['tool_id']=='fgcs_consumer']
        assert len(consumers)==len(self.s.cases) and all(not j['copied_from_job_id'] for j in consumers)
        producers=[j for j in jobs if j['tool_id']=='fgcs_candidate']
        return dict(wall_s=wall,cache_hits=sum(bool(j['copied_from_job_id']) for j in producers),
                    producer_jobs=sum(not j['copied_from_job_id'] for j in producers),receipts=receipts,
                    invocations=invocations,output_ids=elapsed_ids,jobs=jobs)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='phase',required=True)
    config=sub.add_parser('configure');config.add_argument('root',type=Path);config.add_argument('python',type=Path);config.add_argument('worker',type=Path)
    auth=sub.add_parser('authorize');auth.add_argument('url');auth.add_argument('data',type=Path)
    kv=vars(p.parse_args());phase=kv.pop('phase')
    {'configure':configure,'authorize':authorize}[phase](**kv)
