"""Official Nextflow/Pegasus local execution, cache and content controls.

Run under Ubuntu/WSL. The producer is the published lowpass CPU FFT adaptation.
Process startup and workflow planning remain inside complete-batch timings.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from robustness_controls import records

OUT = Path(os.environ.get('FGCS_RUN_DIR', ROOT / 'runs/active/fgcs-mainstream-robustness-20261112'))
INSTALL = Path(os.environ.get('FGCS_PEGASUS_HOME', ROOT / '.lab/tools/pegasus/unpacked/pegasus-5.1.3'))
PYTHON = Path(os.environ.get('FGCS_LINUX_PYTHON', ROOT / '.lab/envs/nf-test-linux/bin/python'))
WORKER = ROOT / 'paper/scripts/mainstream_worker.py'
NEXTFLOW = ROOT / '.lab/tools/nf-test/nextflow'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def command(args, cwd, prefix, env=None, timeout=300):
    start = time.perf_counter()
    result = subprocess.run([str(a) for a in args], cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout)
    elapsed = time.perf_counter()-start
    Path(str(prefix)+'.stdout').write_text(result.stdout, encoding='utf-8')
    Path(str(prefix)+'.stderr').write_text(result.stderr, encoding='utf-8')
    return dict(command=[str(a) for a in args], exit_code=result.returncode, wall_s=elapsed)


class Nextflow:
    def __init__(self, dest, selected):
        self.dest, self.rows = dest, selected
        dest.mkdir(parents=True, exist_ok=False)
        self.env = dict(os.environ, NXF_HOME=str(ROOT/'.lab/tools/nextflow'), NXF_VER='25.10.2',
                        NXF_OFFLINE='true', NXF_ANSI_LOG='false', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                        PATH='/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin')
        for i, row in enumerate(selected):
            write(dest/'requests'/f'case{i:02d}.json', row)
        entries = [f"tuple('case{i:02d}', file('{dest}/requests/case{i:02d}.json'), [" +
                   ','.join(f"file('{row['sources']}/{n}')" for n in row['request']['inputs']) + '])'
                   for i, row in enumerate(selected)]
        pipeline = '''nextflow.enable.dsl=2
params.mode = 'native'
process PRODUCE {
    cache 'deep'
    maxForks 1
    input:
    tuple val(entity), path(request), path(source_files)
    output:
    tuple val(entity), path(request), path('candidate')
    script:
    """
    PYTHON WORKER produce ${request} candidate producer.json --sources .
    """
}
process CONSUME {
    cache false
    maxForks 1
    input:
    tuple val(entity), path(request), path(candidate)
    output:
    path('receipt.json')
    script:
    """
    PYTHON WORKER consume ${request} ${candidate} receipt.json --mode ${params.mode}
    """
}
workflow {
    inputs = channel.of(ENTRIES)
    CONSUME(PRODUCE(inputs))
}
'''.replace('PYTHON', str(PYTHON)).replace('WORKER', str(WORKER)).replace('ENTRIES', ',\n'.join(entries))
        (dest/'main.nf').write_text(pipeline)
        (dest/'nextflow.config').write_text("executor.name='local'\nexecutor.queueSize=1\ntrace.fields='task_id,hash,name,status,workdir,duration,realtime,read_bytes,write_bytes'\n")
        self.registration = None

    def run(self, label, mode, resume=True):
        prefix = self.dest/label
        args = [NEXTFLOW, '-log', str(prefix)+'.nextflow.log', 'run', 'main.nf', '-name', label,
                '-with-trace', str(prefix)+'.trace.tsv', '--mode', mode]
        if resume:
            args += ['-resume', 'registration']
        result = command(args, self.dest, prefix, self.env)
        trace = []
        trace_path = Path(str(prefix)+'.trace.tsv')
        if trace_path.exists():
            with trace_path.open() as stream:
                trace = list(csv.DictReader(stream, delimiter='\t'))
        result.update(system='Nextflow', version='25.10.2', executor='local; queueSize=1',
                      mode=mode, resume=resume, label=label, trace=trace)
        receipts = []
        bundles = []
        for task in trace:
            work = Path(task['workdir'])
            if task['name'].startswith('CONSUME') and (work/'receipt.json').exists():
                receipts.append(json.loads((work/'receipt.json').read_text()))
            if task['name'].startswith('PRODUCE'):
                bundles.append(str(work/'candidate'))
        result.update(receipts=receipts, bundles=bundles,
                      cached_producers=sum(t['name'].startswith('PRODUCE') and t['status']=='CACHED' for t in trace))
        write(Path(str(prefix)+'.json'), result)
        if label == 'registration':
            self.registration = result
        return result


class Pegasus:
    def __init__(self, dest, selected):
        sys.path[:0] = [str(INSTALL/'lib/python3.12/dist-packages'), str(INSTALL/'lib/pegasus/externals/python')]
        from Pegasus.api import Workflow, Job, File, Site, Directory, FileServer, SiteCatalog, Transformation, TransformationCatalog, ReplicaCatalog, Operation, Arch, OS, Namespace
        self.api = dict(locals())
        self.dest, self.rows = dest, selected
        dest.mkdir(parents=True, exist_ok=False)
        self.env = dict(os.environ, PATH=str(INSTALL/'bin')+':/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
                        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PEGASUS_PYTHON=str(PYTHON))
        self.registered = {}
        for i, row in enumerate(selected):
            write(dest/'requests'/f'case{i:02d}.json', row)

    def run(self, label, mode, resume=True, refresh_checksums=False):
        a = self.api
        dest = self.dest/label
        dest.mkdir(exist_ok=False)
        start = time.perf_counter()
        site = a['Site']('local', arch=a['Arch'].X86_64, os_type=a['OS'].LINUX).add_directories(
            a['Directory'](a['Directory'].SHARED_SCRATCH, str(dest/'scratch')).add_file_servers(a['FileServer']('file://'+str(dest/'scratch'), a['Operation'].ALL)),
            a['Directory'](a['Directory'].LOCAL_STORAGE, str(dest/'storage')).add_file_servers(a['FileServer']('file://'+str(dest/'storage'), a['Operation'].ALL)))
        site.add_profiles(a['Namespace'].ENV, PEGASUS_HOME=str(INSTALL))
        tr = a['Transformation']('worker', site='local', pfn=str(PYTHON), is_stageable=False)
        wf = a['Workflow']('lowpass').add_site_catalog(a['SiteCatalog']().add_sites(site)).add_transformation_catalog(a['TransformationCatalog']().add_transformations(tr))
        rc = a['ReplicaCatalog']()
        integrity_entries = []
        integrity_files = []
        def register(file, path, digest, verify=True):
            rc.add_replica('local', file, str(path), checksum={'sha256': digest})
            if verify:
                integrity_entries.append({'_id': file.lfn, '_attributes': {'checksum.type': 'sha256', 'checksum.value': digest}})
                integrity_files.append(file.lfn+'='+str(path))
        for i, row in enumerate(self.rows):
            entity = f'case{i:02d}'
            request = a['File'](entity+'.json')
            register(request, self.dest/'requests'/request.lfn, sha(self.dest/'requests'/request.lfn))
            data, invocation, receipt = a['File'](entity+'/filtered.npy'), a['File'](entity+'/invocation.json'), a['File'](entity+'-receipt.json')
            sources = []
            for name in row['request']['inputs']:
                source = a['File'](entity+'/sources/'+name)
                register(source, Path(row['sources'])/name, sha(Path(row['sources'])/name),
                         verify=not resume or mode in ('contract','adaptive'))
                sources.append(source)
            produce = a['Job'](tr).add_args(str(WORKER), 'produce', request, entity, entity+'-producer.json', '--sources', entity+'/sources').add_inputs(request, *sources).add_outputs(data, invocation, stage_out=True, register_replica=True)
            audit_sources = sources if mode in ('contract','adaptive') else []
            consume = a['Job'](tr).add_args(str(WORKER), 'consume', request, entity, receipt, '--mode', mode, '--sources', entity+'/sources').add_inputs(request, data, invocation, *audit_sources).add_outputs(receipt, stage_out=True, register_replica=False)
            wf.add_jobs(produce, consume)
            if resume:
                for f in (data, invocation):
                    entry = self.registered[f.lfn]
                    register(f, entry['path'], sha(entry['path']) if refresh_checksums else entry['sha256'])
        wf.add_replica_catalog(rc).write(dest/'workflow.yml')
        # Shell/sharedfs does not insert PegasusLite integrity jobs. Invoke the
        # official standalone checker explicitly; include it in all timings.
        write(dest/'registered.meta', integrity_entries)
        (dest/'pegasus.properties').write_text('pegasus.code.generator=Shell\npegasus.data.configuration=sharedfs\npegasus.integrity.checking=full\npegasus.metrics.app=off\npegasus.transfer.threads=1\n')
        registration_s = time.perf_counter()-start
        integrity = command([INSTALL/'bin/pegasus-integrity', '--verify', ';;;'.join(integrity_files), '--print-timings'], dest, dest/'integrity', self.env)
        if integrity['exit_code'] != 0:
            result = dict(system='Pegasus', version='5.1.3', executor='Shell; sharedfs; explicit official integrity preflight',
                          label=label, mode=mode, resume=resume, refresh_checksums=refresh_checksums,
                          preparation_s=registration_s, integrity=integrity, planning=None, execution=None,
                          wall_s=registration_s+integrity['wall_s'], exit_code=integrity['exit_code'],
                          receipts=[], bundles=[], metrics=[], reduced_workflows=[])
            write(dest/'result.json', result)
            return result
        plan = command([INSTALL/'bin/pegasus-plan', '--conf', 'pegasus.properties', '--dir', 'submit',
                        '--relative-submit-dir', 'run', '--sites', 'local', '--output-sites', 'local', '--cleanup', 'none', 'workflow.yml'], dest, dest/'planning', self.env)
        execution = None
        if plan['exit_code'] == 0:
            execution = command([INSTALL/'bin/pegasus-run', dest/'submit/run'], dest, dest/'execution', self.env)
        receipts = [json.loads(p.read_text()) for p in sorted((dest/'storage').rglob('*-receipt.json'))]
        # One storage location per logical output; preserve its originally registered digest.
        bundles = []
        if not resume and execution and execution['exit_code'] == 0:
            for i in range(len(self.rows)):
                for name in ('filtered.npy', 'invocation.json'):
                    paths = list((dest/'storage').rglob(f'case{i:02d}/{name}'))
                    assert len(paths) == 1, paths
                    if label == 'registration':
                        self.registered[f'case{i:02d}/{name}'] = dict(path=str(paths[0]), sha256=sha(paths[0]))
                    if name == 'filtered.npy':
                        bundles.append(str(paths[0].parent))
        reduced = list((dest/'submit').rglob('*.reduced.yml'))
        plan_metrics = [str(p) for p in (dest/'submit').rglob('*metrics*')]
        result = dict(system='Pegasus', version='5.1.3', executor='Shell; sharedfs; explicit official integrity preflight', label=label,
                      mode=mode, resume=resume, refresh_checksums=refresh_checksums,
                      preparation_s=registration_s, integrity=integrity, planning=plan, execution=execution,
                      wall_s=registration_s+integrity['wall_s']+plan['wall_s']+(execution['wall_s'] if execution else 0.),
                      exit_code=plan['exit_code'] if not execution else execution['exit_code'],
                      receipts=receipts, bundles=bundles, metrics=plan_metrics, reduced_workflows=[str(p) for p in reduced])
        write(dest/'result.json', result)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('system', choices=['Nextflow', 'Pegasus'])
    parser.add_argument('phase', choices=['pilot', 'run'])
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    selected = records()[:1] if args.phase == 'pilot' else records()
    if args.tag and not args.tag.replace('-', '').isalnum():
        raise ValueError('invalid_run_tag')
    dest = OUT/(args.system.lower()+'-local-'+args.phase+('-'+args.tag if args.tag else ''))
    cls = Nextflow if args.system == 'Nextflow' else Pegasus
    system = cls(dest, selected)
    registration = system.run('registration', 'native', False)
    assert registration['exit_code'] == 0 and len(registration['receipts']) == len(selected), registration
    matrix = [(i, mode) for i in range(1 if args.phase=='pilot' else 3) for mode in ('native', 'resume', 'contract', 'adaptive')]
    random.Random(20261112).shuffle(matrix)
    observations = []
    for repeat, mode in matrix:
        result = system.run(f'r{repeat}_{mode}', 'native' if mode in ('native','resume') else mode, mode!='native')
        assert result['exit_code'] == 0 and len(result['receipts']) == len(selected), result
        if args.system == 'Nextflow' and mode != 'native':
            assert result['cached_producers'] == len(selected)
        observations.append(dict(repeat=repeat, strategy=mode, **result))
        print(args.system, repeat, mode, round(result['wall_s'], 3), flush=True)
    write(dest/'timings.json', dict(rows=observations, registration=registration,
        scope='12 lowpass producers and consumers per batch; local engine execution; startup included; warm OS cache not flushed'))


if __name__ == '__main__':
    main()
