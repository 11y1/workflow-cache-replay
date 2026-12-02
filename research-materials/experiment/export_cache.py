"""Query the three native Nextflow registration records while their local cache is mounted."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess


def export(formal, runtime, launcher, nxf_home):
    archive = formal / 'registration_cache'
    archive.mkdir(exist_ok=True, parents=True)
    design = json.loads((formal / 'design.json').read_text(encoding='utf-8'))
    env = dict(os.environ, NXF_HOME=str(nxf_home), NXF_VER='25.10.2', NXF_OFFLINE='true',
               NXF_ANSI_LOG='false', NXF_DISABLE_CHECK_LATEST='true', NXF_TEMP=str(runtime / 'tmp'),
               TMPDIR=str(runtime / 'tmp'), NXF_OPTS=design['java_options'])
    report = []
    for index in sorted((formal / 'registrations').glob('*.json')):
        reg = json.loads(index.read_text(encoding='utf-8'))
        name = reg['command'][reg['command'].index('-name') + 1]
        session = reg['session_uuid']
        if not (runtime / 'formal/.nextflow/cache' / session).is_dir():
            raise RuntimeError(f'live registration session unavailable: {session}')
        prefix = reg['variant'] + '_' + session
        out = archive / (prefix + '.tsv')
        err = archive / (prefix + '.stderr.txt')
        command = [str(launcher), '-log', str(archive / (prefix + '.nextflow.log')), 'log', name,
                   '-f', 'hash,name,status,exit,workdir']
        with out.open('w', encoding='utf-8') as stdout, err.open('w', encoding='utf-8') as stderr:
            result = subprocess.run(command, cwd=runtime / 'formal', env=env, stdout=stdout, stderr=stderr)
        if result.returncode:
            raise RuntimeError(f'cache query failed ({result.returncode}); see {err}')
        queried = {}
        with out.open(encoding='utf-8') as stream:
            for fields in csv.reader(stream, delimiter='\t'):
                if len(fields) == 5 and fields[1].startswith('PRODUCE ('):
                    queried[fields[1]] = (fields[0], fields[4])
        with (formal / reg['trace_file']).open(encoding='utf-8') as stream:
            expected = {r['name']: (r['hash'], r['workdir']) for r in csv.DictReader(stream, delimiter='\t')
                        if r['name'].startswith('PRODUCE (')}
        if len(expected) != 12 or queried != expected:
            raise RuntimeError(f'cache query does not match the registered producer trace; inspect {out}')
        report.append(dict(variant=reg['variant'], session_uuid=session, run_name=name, command=command,
                           fields=['hash','name','status','exit','workdir'], raw_output=out.name,
                           producer_identities_matching_trace=len(queried), exit_code=result.returncode))
    (archive / 'index.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Archived {len(report)} official registration queries and {sum(r["producer_identities_matching_trace"] for r in report)} producer identities.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--nextflow', type=Path, required=True)
    parser.add_argument('--nxf-home', type=Path, required=True)
    args = parser.parse_args()
    export(args.formal.resolve(), args.runtime.resolve(), args.nextflow.resolve(), args.nxf_home.resolve())
