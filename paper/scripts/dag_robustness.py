"""Bounded local-contract composition on real in-memory numerical DAGs.

This measures sequential node composition, not a distributed engine or a global
DAG optimizer. Every candidate has three checks; the planner uses eight worlds.
"""
import argparse
import gc
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import random
import sys
import time
import atexit

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from sciready_cf.active.model import Model, Action
from sciready_cf.active.planner import Planner, greedy

OUT = Path(os.environ.get('FGCS_RUN_DIR', ROOT / 'runs/active/fgcs-mainstream-robustness-20261112'))
WIDTH = 256
ORDER = ('binding', 'shape', 'numeric')


def graph(n, topology):
    if topology == 'chain':
        return [() if i == 0 else (i-1,) for i in range(n)]
    # Layers of width 32 with two distinct parents, including boundary layers.
    return [() if i < 32 else tuple(sorted({i-32, (i//32-1)*32+(i+1)%32})) for i in range(n)]


def native(values, i):
    return np.convolve(np.pad(values, (7, 0)), np.arange(1., 9.) / 36., 'valid') + (i % 17) * 1e-4


def reference(values, i):
    padded = np.pad(values, (7, 0))
    return sum(padded[7-k:7-k+WIDTH] * ((k+1)/36.) for k in range(8)) + (i % 17) * 1e-4


def digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def make_model():
    worlds = tuple(product((False, True), repeat=3))
    return Model(worlds, tuple(all(w) for w in worlds),
        tuple(Action(a, a, 'check', cost=c) for a, c in zip(ORDER, (1., 1., 8.))),
        {a: tuple(w[j] for w in worlds) for j, a in enumerate(ORDER)})


def prepare(n, topology, seed, scenario):
    rng = np.random.default_rng(seed)
    parents = graph(n, topology)
    source = rng.normal(size=WIDTH)
    previous, bindings = [], []
    for i, links in enumerate(parents):
        value = sum(previous[j] for j in links)/len(links) if links else source
        bindings.append(digest(value))
        previous.append(native(value, i))
    corrupted = set(rng.choice(n, max(1, n//20), replace=False).tolist())
    for i in corrupted:
        previous[i] = previous[i].copy()
        previous[i][0] += .1
    missing = set(rng.choice(n, max(1, n//20), replace=False).tolist())
    if scenario == 'source_changed':
        source = source.copy()
        source[0] += .1
    return parents, source, previous, bindings, corrupted, missing


def run(n, topology, seed, scenario, method):
    parents, source, cached, identities, corrupted, missing = prepare(n, topology, seed, scenario)
    gc.collect()
    process = psutil.Process()
    rss_base = process.memory_info().rss
    peak = rss_base
    model = make_model()
    output = []
    counts = dict(reuse=0, recompute=0, actions=0, replay_actions=0, fallbacks=0,
                  rejected=0, missing=len(missing), solver_states=0)
    timings = dict(planning_s=0., checking_s=0., replay_s=0., compute_s=0.)
    t0 = time.perf_counter()
    for i, links in enumerate(parents):
        values = sum(output[j] for j in links)/len(links) if links else source
        accepted = False
        if method != 'native' and i not in missing:
            def check(action):
                if action == 'binding':
                    return digest(values) == identities[i]
                if action == 'shape':
                    return cached[i].shape == (WIDTH,) and bool(np.isfinite(cached[i]).all())
                return bool(np.max(np.abs(cached[i] - reference(values, i))) <= 1e-10)
            states, done, evidence = model.initial, set(), []
            planner = Planner(model)
            try:
                while model.verdict(states) == 'defer':
                    t = time.perf_counter()
                    a = (planner.choose(states, done, budget=3-len(done)) if method == 'CAV-Plan'
                         else greedy(model, states, done, 'static', order=ORDER, budget=3-len(done)))
                    timings['planning_s'] += time.perf_counter()-t
                    assert a is not None
                    t = time.perf_counter()
                    result = check(a)
                    timings['checking_s'] += time.perf_counter()-t
                    states = model.observe(states, a, result)
                    done.add(a)
                    evidence.append((a, result))
                verdict = model.verdict(states)
                counts['actions'] += len(evidence)
                counts['fallbacks'] += planner.fallback
                counts['solver_states'] += planner.state_count
                t = time.perf_counter()
                # Replay independently reconstructs the decision on immutable arrays.
                replay_state = model.initial
                for a, result in evidence:
                    actual = check(a)
                    assert actual == result
                    replay_state = model.observe(replay_state, a, actual)
                assert model.verdict(replay_state) == verdict
                counts['replay_actions'] += len(evidence)
                timings['replay_s'] += time.perf_counter()-t
                accepted = verdict == 'accept'
                counts['rejected'] += verdict == 'reject'
            finally:
                planner.close()
        if accepted:
            output.append(cached[i])
            counts['reuse'] += 1
        else:
            t = time.perf_counter()
            output.append(native(values, i))
            timings['compute_s'] += time.perf_counter()-t
            counts['recompute'] += 1
        if i % 100 == 0:
            peak = max(peak, process.memory_info().rss)
        if time.perf_counter()-t0 > 300:
            raise TimeoutError('300-second per-graph cap')
    elapsed = time.perf_counter()-t0
    # Independent reference outside the timed execution, all intermediate nodes.
    expected = []
    maximum_error = 0.
    for i, links in enumerate(parents):
        values = sum(expected[j] for j in links)/len(links) if links else source
        expected.append(reference(values, i))
        maximum_error = max(maximum_error, float(np.max(np.abs(output[i] - expected[i]))))
    assert maximum_error <= 1e-10
    return dict(nodes=n, edges=sum(map(len, parents)), topology=topology, seed=seed,
        scenario=scenario, method=method, wall_s=elapsed, rss_base_mib=rss_base/2**20,
        sampled_peak_mib=peak/2**20, sampled_increment_mib=(peak-rss_base)/2**20,
        counts=counts, timings=timings, maximum_error=maximum_error,
        data_width=WIDTH, model_worlds=8, model_actions=3,
        scope='single-process in-memory local composition; no distributed scheduling or global DAG optimization')


if __name__ == '__main__':
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        atexit.register(lambda: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['pilot', 'run'])
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.tag and not args.tag.replace('-', '').isalnum():
        raise ValueError('invalid_run_tag')
    output = OUT / (('dag-pilot' if args.mode == 'pilot' else 'dag-jobs') + ('-'+args.tag if args.tag else '') + '.jsonl')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        if args.mode == 'pilot':
            configurations = [(1000, 'layered', 3100, 'source_changed', 'CAV-Plan')]
        else:
            configurations = list(product((100, 1000, 10000), ('chain', 'layered'),
                (3101, 3102, 3103), ('unchanged', 'source_changed'), ('native', 'static', 'CAV-Plan')))
            random.Random(20261112).shuffle(configurations)
        for config in configurations:
            value = run(*config)
            stream.write(json.dumps(value, allow_nan=False) + '\n')
            stream.flush()
            print(config, round(value['wall_s'], 3), value['counts']['reuse'], flush=True)
