"""Run the local Nextflow slot comparison with the original cache and receipt driver."""
import argparse
import itertools
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys

import numpy
import scipy

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent / 'experiment'
sys.path.insert(0, str(EXPERIMENT))
from run_matrix import Nextflow, input_records, store

MODES = ('native', 'fixed', 'adaptive')
SLOTS = (1, 4)
SEED = 20261126


class SlotRun(Nextflow):
    """Supply a slot-specific workflow to the published Nextflow.run timing path."""

    def __init__(self, slots, runtime, output, launcher, nxf_home, cases):
        self.phase = f'slots{slots}'
        self.cwd = runtime / self.phase
        self.cwd.mkdir()
        self.code = self.cwd / 'code'
        shutil.copytree(EXPERIMENT / 'code', self.code, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        script = self.code / 'main.nf'
        template = script.read_text(encoding='utf-8')
        if template.count('maxForks 1') != 2:
            raise ValueError('Expected both frozen process slot limits')
        script.write_text(template.replace('maxForks 1', f'maxForks {slots}'), encoding='utf-8')
        config = self.code / 'nextflow.config'
        original = config.read_text(encoding='utf-8')
        if original.count('executor.queueSize = 1') != 1 or original.count("workdir,duration'") != 1:
            raise ValueError('Unexpected base executor or trace configuration')
        config.write_text(original.replace('executor.queueSize = 1', f'executor.queueSize = {slots}')
                          .replace("workdir,duration'", "workdir,duration,start,complete'")
                          + '\ntrace.raw = true\n', encoding='utf-8')
        self.inputs = runtime / 'inputs'
        self.launcher = launcher
        self.cases = cases
        self.seeds = {}
        self.output = output / self.phase
        self.output.mkdir()
        for name in ('nextflow.config', 'main.nf'):
            shutil.copyfile(self.code / name, self.output / name)
        self.env = dict(os.environ, NXF_HOME=str(nxf_home), NXF_VER='25.10.2', NXF_OFFLINE='true',
                        NXF_ANSI_LOG='false', NXF_DISABLE_CHECK_LATEST='true', TZ='UTC',
                        NXF_TEMP=str(runtime / 'tmp'), TMPDIR=str(runtime / 'tmp'), HOME=str(runtime / 'user'),
                        NXF_OPTS=f'-XX:ActiveProcessorCount=4 -XX:TieredStopAtLevel=1 -XX:-UsePerfData -Duser.timezone=UTC -Duser.home={runtime}/user',
                        PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
        for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                    'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            self.env[var] = '1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True, help='empty POSIX working directory')
    parser.add_argument('--out', type=Path, required=True, help='new persistent results directory')
    parser.add_argument('--nextflow', type=Path, required=True)
    parser.add_argument('--nxf-home', type=Path, required=True, help='existing home with the official 25.10.2 JAR')
    args = parser.parse_args()
    runtime, out = args.runtime.resolve(), args.out.resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    if any(runtime.iterdir()):
        raise ValueError('A new, empty runtime is required')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('tmp', 'user'):
        (runtime / name).mkdir()
    framework = Path('framework/25.10.2/nextflow-25.10.2-one.jar')
    jar = runtime / 'nxf' / framework
    jar.parent.mkdir(parents=True)
    shutil.copyfile(args.nxf_home.resolve() / framework, jar)
    shutil.copytree(EXPERIMENT / 'inputs', runtime / 'inputs')
    cases = input_records(runtime / 'inputs')
    generator = random.Random(SEED)
    schedule = []
    for repeat in range(5):
        arms = list(itertools.product(SLOTS, MODES))
        generator.shuffle(arms)
        schedule.append(arms)
    engines = {s: SlotRun(s, runtime, out, args.nextflow.resolve(), runtime/'nxf', cases) for s in SLOTS}
    design = dict(seed=SEED, schedule=schedule, inputs=cases, workers=list(SLOTS), policies=list(MODES),
                  python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__, kernel=platform.release(),
                  cpu_affinity=len(os.sched_getaffinity(0)), library_threads=1, jvm_active_processors=4,
                  java=subprocess.run(['java','-version'],capture_output=True,text=True,check=True).stderr.splitlines()[0],
                  nextflow='25.10.2', filesystem=subprocess.check_output(['stat','-f','-c','%T',runtime],text=True).strip(),
                  timer='before CLI creation through retrieval of twelve JSON receipts', condition='eligible',
                  warmup='one registration and one untimed adaptive batch per slot count')
    store(out / 'design.json', design)
    for engine in engines.values():
        engine.run('valid', 0, 'consume', registration=True)
        engine.run('valid', 'warmup', 'adaptive')
    for repeat, arms in enumerate(schedule):
        for slots, mode in arms:
            engines[slots].run('valid', repeat, mode)


if __name__ == '__main__':
    main()
