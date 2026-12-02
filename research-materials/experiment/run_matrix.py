"""Run real, serial Nextflow requests and archive the delivered files after receipt retrieval."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parent
MODES = ('native', 'consume', 'assertion', 'audit', 'fixed', 'adaptive')
VARIANTS = ('valid', 'binding', 'numerical')
SEED = 20261125


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def archive_history(runtime_history, archive):
    """Retain official Nextflow history order across process or runtime restarts."""
    existing = archive.read_text(encoding='utf-8').splitlines() if archive.is_file() else []
    names = {line.split('\t')[2] for line in existing}
    completed = []
    for line in runtime_history.read_text(encoding='utf-8').splitlines():
        fields = line.split('\t')
        if len(fields) >= 6 and fields[3] != '-' and fields[2] not in names:
            completed.append(line)
            names.add(fields[2])
    if completed:
        with archive.open('a', encoding='utf-8') as stream:
            stream.write('\n'.join(completed) + '\n')


def timings_order():
    blocks = [(variant, repeat) for variant in VARIANTS for repeat in range(5)]
    random.Random(SEED).shuffle(blocks)
    schedule = []
    for variant, repeat in blocks:
        modes = list(MODES)
        random.Random(f'{SEED}/{variant}/{repeat}').shuffle(modes)
        schedule.append(dict(variant=variant, repeat=repeat, modes=modes))
    return schedule


def input_records(source):
    records = {}
    for item in sorted(source.glob('case*.tar')):
        with tarfile.open(item) as archive:
            row = json.load(archive.extractfile('request.json'))
        records[item.stem] = dict(entity=row['entity'], sha256=hashlib.sha256(item.read_bytes()).hexdigest())
    if len(records) != 12 or len({r['entity'] for r in records.values()}) != 12:
        raise ValueError('expected the twelve distinct frozen inputs')
    return records


class Nextflow:
    def __init__(self, args, phase, all_inputs):
        self.phase = phase
        self.output = args.output_root / phase
        self.cwd = args.runtime / phase
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.code = args.runtime / 'code'
        self.inputs = args.runtime / 'inputs'
        self.launcher = args.nextflow
        self.cases = (dict(list(all_inputs.items())[:1]) if phase == 'pilot' else all_inputs)
        self.seeds = {}
        self.env = dict(os.environ, NXF_HOME=str(args.nxf_home), NXF_VER='25.10.2',
                        NXF_OFFLINE='true', NXF_ANSI_LOG='false', NXF_DISABLE_CHECK_LATEST='true',
                        NXF_TEMP=str(args.runtime / 'tmp'), TMPDIR=str(args.runtime / 'tmp'),
                        NXF_OPTS=f'-XX:ActiveProcessorCount=2 -XX:TieredStopAtLevel=1 -XX:-UsePerfData -Duser.home={args.runtime}/user',
                        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                        NUMEXPR_NUM_THREADS='1', BLIS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                        PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
        (args.runtime / 'tmp').mkdir(exist_ok=True)
        (args.runtime / 'user').mkdir(exist_ok=True)
        self.output.mkdir(parents=True, exist_ok=True)
        self.schedule = timings_order() if phase == 'formal' else [
            dict(variant='valid', repeat=0, modes=list(MODES)),
            dict(variant='binding', repeat=0, modes=['assertion']),
            dict(variant='numerical', repeat=0, modes=['assertion']),
        ]
        import numpy
        import scipy
        import platform
        config = dict(phase=phase, seed=SEED, inputs=self.cases, schedule=self.schedule,
                      python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__,
                      kernel=platform.release(), nextflow='25.10.2', executor='local', concurrent_tasks=1,
                      library_threads=1, java_options=self.env['NXF_OPTS'], executor_poll_ms=100,
                      timing='before CLI process creation through JSON receipt retrieval from every trace workdir',
                      secondary_archive='actual task-local invocation and array copied after wall clock stops')
        configuration = self.output / 'design.json'
        if configuration.exists() and read(configuration) != config:
            raise RuntimeError('existing design differs from this run')
        store(configuration, config)

    def run(self, variant, repeat, mode, *, registration=False):
        label = f'register_{variant}' if registration else f'{variant}_{repeat}_{mode}'
        unique = f'{label}_{time.time_ns()}'
        name = f'acc_{self.phase}_{unique}'
        log_dir = self.cwd / 'calls' / unique
        log_dir.mkdir(parents=True)
        trace = log_dir / 'trace.tsv'
        command = [str(self.launcher), '-log', str(log_dir / 'nextflow.log'), 'run',
                   '-name', name, '-with-trace', str(trace), '-w', str(self.cwd / 'work')]
        if not registration and mode != 'native':
            command += ['-resume', self.seeds[variant]]
        command += [str(self.code / 'main.nf'), '--mode', mode, '--variant', variant,
                    '--keys', ','.join(self.cases), '--input_dir', str(self.inputs),
                    '--worker', str(self.code / 'paper/scripts/native_cache_worker.py'),
                    '--python', sys.executable]
        started_utc = datetime.now(timezone.utc).isoformat()
        with (log_dir / 'stdout.txt').open('w') as so, (log_dir / 'stderr.txt').open('w') as se:
            start = time.perf_counter()
            process = subprocess.run(command, stdout=so, stderr=se, cwd=self.cwd, env=self.env)
            engine_s = time.perf_counter() - start
        call_archive = self.output / 'calls' / unique
        if process.returncode:
            shutil.copytree(log_dir, call_archive)
            raise RuntimeError(f'Nextflow exited {process.returncode}; see {call_archive}')
        with trace.open() as stream:
            tasks = list(csv.DictReader(stream, delimiter='\t'))
        received = [(r, read(Path(r['workdir']) / 'receipt.json')) for r in tasks
                    if r['name'].startswith('CONSUME (')]
        wall = time.perf_counter() - start
        finished_utc = datetime.now(timezone.utc).isoformat()
        # Everything below runs outside the batch timer, including all archiving and validation.
        shutil.copytree(log_dir, call_archive)
        archive_history(self.cwd / '.nextflow/history', self.output / 'nextflow-history.tsv')
        store(call_archive / 'command.json', command)
        producers = [r for r in tasks if r['name'].startswith('PRODUCE (')]
        delivered = []
        for task, record in received:
            key = record['input_key']
            if (key not in self.cases or record['entity'] != self.cases[key]['entity']
                    or task['name'] != f'CONSUME ({key})' or record['mode'] != mode
                    or task['status'] != 'COMPLETED'):
                raise ValueError(f'inconsistent task or receipt in {unique}: {task["name"]}')
            work = Path(task['workdir'])
            destination = self.output / 'deliveries' / unique / key
            destination.mkdir(parents=True)
            bundle = work / record['delivered_bundle']
            files = {}
            for name0, field, source in [('receipt.json', 'receipt_file', work),
                                         ('invocation.json', 'invocation_file', bundle),
                                         ('filtered.npy', 'array_file', bundle)]:
                target = destination / name0
                shutil.copyfile(source / name0, target)
                files[field] = target.relative_to(self.output).as_posix()
            delivered.append(dict(key=key, entity=record['entity'], route=record['path'], **files))
        hits = sum(task['status'] == 'CACHED' for task in producers)
        expected_producers = 0 if mode == 'native' else len(self.cases)
        if (len(producers) != expected_producers
                or hits != (0 if registration or mode == 'native' else len(self.cases))
                or any(t['status'] not in ('CACHED', 'COMPLETED') for t in producers)
                or Counter(x['key'] for x in delivered) != Counter(self.cases.keys())):
            raise RuntimeError(f'cache registration or delivery inventory mismatch in {unique}: '
                               f'{len(producers)} producer tasks, {hits} cached, {len(delivered)} deliveries')
        row = dict(variant=variant, repeat=repeat, mode=mode, wall_s=wall, engine_s=engine_s,
                   cache_hits=hits, producer_jobs=len(producers)-hits, consumer_jobs=len(received),
                   started_utc=started_utc, finished_utc=finished_utc, command=command,
                   trace_file=(call_archive / 'trace.tsv').relative_to(self.output).as_posix(),
                   receipts=sorted(delivered, key=lambda x: x['key']))
        if registration:
            history = (self.cwd / '.nextflow/history').read_text().splitlines()
            sessions = [l.split('\t')[5] for l in history if l.split('\t')[2:4] == [name, 'OK']]
            if len(sessions) != 1:
                raise RuntimeError('registration did not yield exactly one successful Nextflow session')
            row['session_uuid'] = self.seeds[variant] = sessions[0]
            # Keep evidence of the actual objects the engine subsequently resolves by cache key.
            registered = {}
            for task in producers:
                key = task['name'].removeprefix('PRODUCE (').removesuffix(')')
                cached = Path(task['workdir']) / 'candidate.tar'
                destination = self.output / 'registered_inputs' / unique / (key + '.tar')
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, destination)
                registered[key] = destination.relative_to(self.output).as_posix()
            row['registered_files'] = registered
            registration_index = self.output / 'registrations' / f'{unique}.json'
            store(registration_index, row)
            store(self.cwd / f'registered_{variant}.json', dict(session_uuid=sessions[0],
                  keys=list(self.cases), registration_index=str(registration_index)))
        else:
            store(self.output / 'batches' / f'{label}.json', row)
        print(self.phase, label, f'{wall:.3f}s', f'{hits} producer hits',
              dict(Counter(r['route'] for r in delivered)), flush=True)
        return row

    def valid_batch(self, path, variant, repeat, mode):
        if not path.is_file():
            return False
        row = read(path)
        if ((row['variant'], row['repeat'], row['mode']) != (variant, repeat, mode)
                or row['wall_s'] <= 0 or row['cache_hits'] != (0 if mode == 'native' else len(self.cases))
                or Counter(r['key'] for r in row['receipts']) != Counter(self.cases.keys())
                or not (self.output / row['trace_file']).is_file()):
            return False
        for delivery in row['receipts']:
            if delivery['entity'] != self.cases[delivery['key']]['entity']:
                return False
            for field in ('receipt_file', 'array_file', 'invocation_file'):
                if not (self.output / delivery[field]).is_file():
                    return False
            receipt = read(self.output / delivery['receipt_file'])
            if (receipt['entity'], receipt['mode'], receipt['path']) != (
                    delivery['entity'], mode, delivery['route']):
                return False
        return True

    def execute(self):
        remaining = []
        for block in self.schedule:
            variant, repeat, modes = block['variant'], block['repeat'], block['modes']
            paths = {mode: self.output / 'batches' / f'{variant}_{repeat}_{mode}.json' for mode in modes}
            if all(self.valid_batch(paths[m], variant, repeat, m) for m in modes):
                continue
            if any(path.exists() for path in paths.values()):
                archive = self.output / 'excluded_partial_blocks' / f'{variant}_{repeat}_{time.time_ns()}'
                archive.mkdir(parents=True)
                for path in paths.values():
                    if path.exists():
                        path.replace(archive / path.name)
            remaining.append(block)
        if not remaining:
            return
        for variant in VARIANTS:
            saved = self.cwd / f'registered_{variant}.json'
            if saved.exists():
                session = read(saved)
                index = Path(session.get('registration_index', ''))
                if not index.name:
                    matching = [p for p in (self.output / 'registrations').glob(f'register_{variant}_*.json')
                                if read(p)['session_uuid'] == session['session_uuid']]
                    if len(matching) == 1:
                        index = matching[0]
                if (session['keys'] == list(self.cases) and
                        index.parent == self.output / 'registrations' and index.is_file() and
                        read(index)['session_uuid'] == session['session_uuid'] and
                        (self.cwd / '.nextflow/cache' / session['session_uuid']).is_dir()):
                    self.seeds[variant] = session['session_uuid']
                    continue
            self.run(variant, -1, 'consume', registration=True)
        for block in remaining:
            for mode in block['modes']:
                self.run(block['variant'], block['repeat'], mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nextflow', type=Path, required=True)
    parser.add_argument('--nxf-home', type=Path, required=True, help='initialized Nextflow 25.10.2 home')
    parser.add_argument('--runtime', type=Path, required=True, help='writable Linux/POSIX work directory')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'runs')
    parser.add_argument('--phase', choices=['both','pilot','formal'], default='both')
    args = parser.parse_args()
    for field in ('nextflow','nxf_home','runtime','output_root'):
        setattr(args, field, getattr(args, field).resolve())
    with ExitStack() as locks:
        for location in {args.runtime, args.output_root}:
            location.mkdir(exist_ok=True, parents=True)
            lock = locks.enter_context((location / '.matrix.lock').open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f'another matrix is using {location}') from error
        for name in ('code', 'inputs'):
            destination = args.runtime / name
            shutil.copytree(ROOT / name, destination, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
        all_inputs = input_records(args.runtime / 'inputs')
        if all_inputs != input_records(ROOT / 'inputs'):
            raise RuntimeError('runtime input copy differs')
        phases = ['pilot', 'formal'] if args.phase == 'both' else [args.phase]
        for phase in phases:
            Nextflow(args, phase, all_inputs).execute()


if __name__ == '__main__':
    main()
