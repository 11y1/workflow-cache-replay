"""Native execution of the published Galaxy and Sapporo workflow recipes.

This executes all declared transformations/tools, not the Galaxy/Sapporo server
or CWL engine. The distinction is recorded in every execution receipt.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from .external_workflows import GALAXY_CONCAT, GALAXY_HEAD, RECIPE, TRIM_PARTS
from .io import write


def rerun(case, output, tools, *, timeout=300):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if case.family == 'galaxy':
        started = datetime.now(timezone.utc).isoformat()
        request = case.request
        merged = list(dict.fromkeys(sum(request['collections'], [])))
        concat = b''.join((case.sources / name).read_bytes() for name in merged)
        head = b''.join(concat.splitlines(keepends=True)[:request['n']])
        for name, raw in [(GALAXY_CONCAT, concat), (GALAXY_HEAD, head)]:
            path = output / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
        receipt = {'family': 'galaxy', 'replay_kind': 'native merge keep-first, concatenate, head recipe',
                   'engine_execution': False, 'steps': ['merge_keep_first', 'concatenate', 'head'],
                   'n': request['n'], 'members': merged, 'run_id': 'native-'+str(uuid.uuid4()),
                   'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
                   'wall_s': time.perf_counter()-start, 'status': 'completed'}
        # New executions have their own provenance. Do not relabel the original
        # archive's 2023 run identity/timestamps as a freshly executed n=1/3 run.
        if 'workflow' in request:
            graph = [
                {'@id': './', '@type': 'Dataset', 'isBasedOn': {'@id': 'https://zenodo.org/records/7785861'}},
                {'@id': '#num_lines_param-param', '@type': 'FormalParameter', 'additionalType': 'Integer'},
                {'@id': '#num_lines_param-pv', '@type': 'PropertyValue', 'value': str(request['n']),
                 'exampleOfWork': {'@id': '#num_lines_param-param'}},
                {'@id': request['workflow'], '@type': 'ComputationalWorkflow', 'name': 'native reproduction of published merge/concat/head recipe'},
                {'@id': '#'+receipt['run_id'], '@type': 'CreateAction', 'name': receipt['replay_kind'],
                 'instrument': {'@id': request['workflow']}, 'startTime': receipt['started_utc'], 'endTime': receipt['finished_utc'],
                 'object': [{'@id': '#dataset_collection-14'}, {'@id': '#dataset_collection-15'}, {'@id': '#num_lines_param-pv'}],
                 'result': [{'@id': '#dataset_collection-16'}, {'@id': GALAXY_CONCAT}, {'@id': GALAXY_HEAD}],
                 'engineExecution': False}]
            for identifier, members in zip(('#dataset_collection-14', '#dataset_collection-15', '#dataset_collection-16'),
                                            [*request['collections'], merged]):
                graph.append({'@id': identifier, '@type': 'Collection', 'hasPart': [{'@id': n} for n in members]})
            for name in merged: graph.append({'@id': name, '@type': 'File'})
            for name, raw in [(GALAXY_CONCAT, concat), (GALAXY_HEAD, head)]:
                graph.append({'@id': name, '@type': 'File', 'contentSize': len(raw)})
            write(output/'ro-crate-metadata.json', {'@context': 'https://w3id.org/ro/crate/1.1/context', '@graph': graph})
        write(output / 'execution.json', receipt)
        receipt['wall_s'] = time.perf_counter()-start
        return receipt
    if case.family != 'sapporo': raise ValueError('no_native_pathology_engine')
    fastqc = tools / 'FastQC'
    trim = tools / 'Trimmomatic-0.38'
    cp = os.pathsep.join([str(fastqc)] + [str(p) for p in sorted(fastqc.glob('*.jar'))])
    qc = ['java', '-Djava.awt.headless=true', '-Xmx500m', '-Dfastqc.threads=2',
          '-Dfastqc.unzip=true', '-Dfastqc.output_dir=' + str(output), '-cp', cp,
          'uk.ac.babraham.FastQC.FastQCApplication']
    inputs = [str((case.sources / name).resolve()) for name in case.request['inputs']]
    trim_args = ['java', '-Xmx512m', '-jar', str(trim / 'trimmomatic-0.38.jar'), 'PE', '-threads', '2'] + inputs
    trim_args += [str(output / case.request['outputs'][part]) for part in TRIM_PARTS]
    trim_args += ['ILLUMINACLIP:adapters/TruSeq2-PE.fa:2:40:15', 'LEADING:20', 'TRAILING:20', 'SLIDINGWINDOW:4:15', 'MINLEN:36']
    steps = [('qc1', qc + [inputs[0]], fastqc), ('trimming', trim_args, trim), ('qc2', qc + [inputs[1]], fastqc)]
    receipt = {'family': 'sapporo', 'replay_kind': 'native Java commands from published CWL',
               'engine_execution': False, 'recipe': deepcopy(RECIPE), 'inputs': case.request['inputs'],
               'steps': [], 'write_retry_events': []}
    for step, command, cwd in steps:
        remaining = timeout - (time.perf_counter()-start)
        if remaining <= 0: raise TimeoutError('native_workflow_timeout')
        log = output / (step + '.log')
        step_start = time.perf_counter()
        with log.open('w', encoding='utf-8') as stream:
            process = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                     timeout=remaining, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        receipt['steps'].append({'step': step, 'command': command, 'cwd': str(cwd),
                                 'exit_code': process.returncode, 'wall_s': time.perf_counter()-step_start,
                                 'log': str(log)})
        write(output / 'invocation.json', receipt, retry_log=receipt['write_retry_events'])
        if process.returncode: raise RuntimeError('native_workflow_failed:' + step)
    receipt['status'] = 'completed'
    receipt['wall_s'] = time.perf_counter()-start
    write(output / 'invocation.json', receipt, retry_log=receipt['write_retry_events'])
    receipt['wall_s'] = time.perf_counter()-start
    return receipt
