"""Collect completed batches and their native execution records from one engine."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile


def collect(engine, source, destination):
    batches = sorted(source.glob('batch-*.json'))
    registrations = sorted(source.glob('registered-*.json'))
    assert len(batches)==45 and len(registrations)==3
    assert not json.loads((source/'setup.json').read_text())['pilot']
    destination.mkdir(parents=True, exist_ok=True)
    files = [source/'setup.json',*registrations,*batches]
    for file in files:
        out=destination/file.name
        if out.exists():
            assert out.read_bytes()==file.read_bytes(),file
        else:
            pending=out.with_suffix(out.suffix+'.tmp')
            shutil.copyfile(file,pending)
            pending.replace(out)
    if engine=='Nextflow':
        traces = [source/'main.nf',source/'nextflow.config',source/'.nextflow/history',*sorted(source.glob('*.trace'))]
        assert len(traces)==51
    elif engine=='Pegasus':
        traces=[]
        metrics={}
        for folder in sorted(p for p in source.iterdir() if p.is_dir() and (p/'workflow.yml').exists()):
            traces.extend([folder/'workflow.yml',folder/'pegasus.properties',folder/'submit/run/workflow.yml',
                           folder/'submit/run/jobstate.log'])
            traces.extend(sorted((folder/'submit/run').rglob('*.out.000')))
            metrics[folder.name]=json.loads((folder/'submit/run/lowpass-0.metrics').read_text())['wf_metrics']
        assert len(metrics)==48
        metric_file=destination/'native-plan-metrics.json'
        if metric_file.exists():assert json.loads(metric_file.read_text())==metrics
        else:metric_file.write_text(json.dumps(metrics,indent=2))
    else:
        traces=[source/'galaxy-objects.json']
        objects=destination/'native-galaxy-objects.json'
        if objects.exists():
            assert objects.read_bytes()==traces[0].read_bytes()
        else:
            shutil.copyfile(traces[0],objects)
    target=destination/'native-traces.tar.gz'
    if target.exists():
        with tarfile.open(target) as archive:
            assert set(archive.getnames())=={f.relative_to(source).as_posix() for f in traces}
            for file in traces:
                assert archive.extractfile(file.relative_to(source).as_posix()).read()==file.read_bytes()
    else:
        pending=target.with_suffix('.gz.tmp')
        with tarfile.open(pending,'w:gz') as archive:
            for file in traces:
                archive.add(file,arcname=file.relative_to(source))
        pending.replace(target)
    print(engine,len(batches),'batches;',len(traces),'native trace files')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine',choices=('Nextflow','Pegasus','Galaxy'))
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    collect(args.engine,args.source,args.destination)
