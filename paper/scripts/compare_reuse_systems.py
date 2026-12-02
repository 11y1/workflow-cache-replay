"""Matched complete-job comparison with official, version-pinned cache systems."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from sciready_cf.active import external_workflows as ext, lowpass
from sciready_cf.active.cache_baselines import LabChainCache, ConsistCache, bundle_files
from sciready_cf.active.costs import CertificateCost
from sciready_cf.active.external_replay import rerun as external_rerun
from sciready_cf.active.static_selection import select_economic_order

OUT = ROOT / 'runs/active/fgcs-comparators-20261110'
OLD = ROOT / 'runs/active/fgcs-submission-core-20261024'
LOW = ROOT / 'runs/active/fgcs-paper-ready-20261024'
METHODS = ('CAV-Plan', 'static', 'full_audit', 'always_rerun', 'LabChain', 'Consist')
CACHES = ('cold', 'warm_inputs')
CACHE_TYPES = {'LabChain': LabChainCache, 'Consist': ConsistCache}


@contextmanager
def prevent_idle_sleep():
    """Keep this serial measurement process awake without changing power settings."""
    if os.name != 'nt':
        yield
        return
    import ctypes
    continuous, system_required = 0x80000000, 0x00000001
    if not ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required):
        raise OSError('Could not inhibit idle sleep during measurement')
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(continuous)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding='utf-8')


def append(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(data, default=str, allow_nan=False) + '\n')


def rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def records(partition='evaluate'):
    result = []
    for row in read(OLD / 'sapporo-cases.json')['cases']:
        if row['partition'] == partition:
            result.append(dict(row, family='sapporo', profile='sapporo'))
    for row in read(LOW / 'cases.json')['cases']:
        if row['family'] == 'lowpass' and row['partition'] == partition and row['variant'] in ('fft_single', 'bad_source_binding'):
            if partition != 'fit' or row['variant'] == 'fft_single':
                result.append(row)
    return result


def case_of(record, bundle=None):
    # Resolve archived paths against this checkout, including after relocation.
    def local(path):
        raw = str(path).replace('\\', '/')
        for tree in ('data', 'runs'):
            marker = '/' + tree + '/'
            if marker in raw:
                return ROOT / tree / raw.split(marker, 1)[1]
        parsed = Path(path)
        return parsed if parsed.is_absolute() else ROOT / parsed
    return ext.Case(record['family'], Path(bundle) if bundle is not None else local(record['bundle']),
                    local(record['sources']), record['request'])


def module_of(record):
    return lowpass if record['family'] == 'lowpass' else ext


def context_of(record, cache):
    cls = lowpass.LowpassContext if record['family'] == 'lowpass' else ext.Context
    context = cls(case_of(record))
    if cache == 'warm_inputs':
        for name in record['request']['inputs']:
            context.get(name, source=True)
        context.bytes_read = 0
        context.accesses.clear()
        context.metrics = {key: 0 for key in context.metrics}
    return context


def economics(entry):
    return dict(rerun=entry['rerun_s'], reuse=entry['reuse_s'], future_plan=0.,
                certificate=CertificateCost.from_dict(entry['certificate_cost']))


def native(record, output):
    case, module = case_of(record), module_of(record)
    start = time.perf_counter()
    recipe = (lowpass.rerun(case, output) if case.family == 'lowpass' else
              external_rerun(case, output, ROOT / 'data/active/external-strengthening/tools'))
    materialized = module.consume(case_of(record, output))
    return dict(wall_s=time.perf_counter() - start, recipe=recipe, materialized=materialized,
                output=str(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output))


def check_value(record, value):
    if record['family'] == 'sapporo':
        assert value == record['expected_value'], 'wrong_consumer_value'
    else:
        reference_bundle = case_of(record).bundle.parent / 'pointwise_double'
        expected = lowpass.consume(case_of(record, reference_bundle))['value']
        assert value['length'] == expected['length']
        for name in ('rms', 'mean_real'):
            assert abs(value[name] - expected[name]) <= 1e-5 * max(1., abs(expected[name]))


def validate_native(record, output):
    checked = module_of(record).reference(case_of(record, output))
    assert checked['valid']
    digests = {}
    if record['family'] == 'sapporo':
        for name in record['request']['outputs'].values():
            digest = hashlib.sha256((output / name).read_bytes()).hexdigest()
            expected = hashlib.sha256((case_of(record).bundle.parent / 'clean' / name).read_bytes()).hexdigest()
            assert digest == expected
            digests[name] = digest
    return dict(reference=checked, trimmed_sha256=digests)


def environment():
    packages = ['framework3', 'consist', 'numpy', 'scipy', 'pandas', 'torch', 'duckdb', 'sqlalchemy', 'sciready-cf']
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                packages={p: importlib.metadata.version(p) for p in packages},
                thread_limits={'native_recipe': 2, 'numerical_libraries': 1},
                timing='serial; fresh acquisition context; OS page cache not flushed')


def pilot():
    selected = [next(r for r in records('fit') if r['family'] == family) for family in ('sapporo', 'lowpass')]
    observations = []
    for i, record in enumerate(selected):
        for name, cls in CACHE_TYPES.items():
            started = time.perf_counter()
            cache = cls(OUT / 'pilot-cache' / name / str(i))
            startup = time.perf_counter() - started
            registered = cache.register(case_of(record))
            hit = cache.lookup(case_of(record), context_of(record, 'cold'))
            assert hit['cache_hit'] and hit['paths']
            # A request change must invoke the official miss path.
            changed = deepcopy(record)
            first = next(iter(changed['request']['inputs']))
            changed['request']['inputs'][first] = '0' * 64
            miss = cache.lookup(case_of(changed), context_of(changed, 'cold'))
            assert not miss['cache_hit']
            observations.append(dict(family=record['family'], system=name, startup_s=startup,
                                     registration=registered, hit=hit, changed_request=miss))
            print('official-cache pilot passed', record['family'], name, flush=True)
    write(OUT / 'cache-pilot.json', dict(status='passed', observations=observations, environment=environment()))


def calibrate():
    target = OUT / 'execution-freeze.json'
    if target.exists():
        raise FileExistsError(target)
    progress_path = OUT / 'execution-freeze-progress.json'
    result = read(progress_path) if progress_path.exists() else dict(policies={})
    grouped = defaultdict(list)
    for record in records('fit'):
        grouped[record['profile']].append(record)
    for profile, selected in grouped.items():
        for cache in CACHES:
            key = profile + '/' + cache
            if key in result['policies']:
                continue
            values = []
            for record in selected:
                for repeat in range(3):
                    module, case = module_of(record), case_of(record)
                    context = context_of(record, cache)
                    schema = lowpass.SCHEMA if record['family'] == 'lowpass' else ext.SCHEMAS['sapporo']
                    pending, observations = dict(schema), []
                    rng = random.Random(20261110 + repeat)
                    while pending:
                        action = rng.choice(sorted(a for a, pre in pending.items() if set(pre) <= context.done))
                        observations.append(context.perform(action))
                        del pending[action]
                    cert = module.verify(case, observations, 'accept')
                    assert cert['valid']
                    consumed = module.consume(case, context)
                    output = OUT / 'calibration-jobs' / record['id'] / cache / str(repeat)
                    executed = native(record, output)
                    correctness = validate_native(record, output)
                    check_value(record, executed['materialized']['value'])
                    values.append(dict(case_id=record['id'], observations=observations,
                                       certificate=cert, consume=consumed, native=executed, correctness=correctness))
                    print('calibrated', key, record['id'], repeat, flush=True)
            checks, certs, residuals = defaultdict(list), defaultdict(list), []
            for value in values:
                for obs in value['observations']:
                    checks[obs['action']].append(obs['wall_s'])
                for action, cost in value['certificate']['action_costs'].items():
                    certs[action].append(cost)
                residuals.append(max(0., value['certificate']['wall_s'] - sum(value['certificate']['action_costs'].values())))
            entry = dict(costs={a: max(1e-9, statistics.median(v)) for a, v in checks.items()},
                         certificate_cost=dict(base=statistics.median(residuals),
                                               actions={a: statistics.median(v) for a, v in certs.items()}),
                         reuse_s=statistics.median(v['consume']['wall_s'] for v in values),
                         rerun_s=statistics.median(v['native']['wall_s'] for v in values))
            record = selected[0]
            model = (lowpass.make_model(record['request'], costs=entry['costs']) if record['family'] == 'lowpass'
                     else ext.make_model('sapporo', costs=entry['costs']))
            order = select_economic_order(model, **economics(entry), timeout=240)
            result['policies'][key] = dict(calibration=entry, static=order, measurements=values)
            write(progress_path, result)
    assert len(result['policies']) == 14
    result.update(status='frozen', evaluation_outcomes_used=False, prior_valid=.5,
                  environment=environment(), seed=20261110,
                  matrix=dict(inputs=18, variants=2, caches=2, repeats=3, methods=METHODS, complete_jobs=1296),
                  cache_registration='existing candidate file locations; no claim of original producer execution',
                  cache_identity='declared scientific recipe; current inputs; separate registry per candidate',
                  consist_options=dict(code_identity='callable_source', validate_cached_outputs='eager', hashing_strategy='full'))
    write(target, result)


def registered_caches(selected):
    result = {}
    for record in selected:
        for name, cls in CACHE_TYPES.items():
            folder = OUT / 'registered-cache' / name / record['id']
            started = time.perf_counter()
            cache = cls(folder)
            startup = time.perf_counter() - started
            metadata = folder / 'registration-measurement.json'
            if not metadata.exists():
                measured = cache.register(case_of(record))
                write(metadata, dict(system=name, case_id=record['id'], startup_s=startup,
                                     version=cls.expected_version, registration=measured,
                                     registered_existing_candidate=True))
                print('registered', name, record['id'], flush=True)
            result[record['id'], name] = cache
    return result


def native_cache_probe(selected, systems):
    path = OUT / 'native-cache.jsonl'
    seen = {r['key'] for r in rows(path)}
    for record in selected:
        for cache in CACHES:
            for repeat in range(3):
                for name in CACHE_TYPES:
                    key = '|'.join((record['id'], cache, str(repeat), name))
                    if key in seen:
                        continue
                    context = context_of(record, cache)
                    start = time.perf_counter()
                    found = systems[record['id'], name].lookup(case_of(record), context)
                    consumed = None
                    if found['cache_hit']:
                        consumed = module_of(record).consume(case_of(record))
                    elapsed = time.perf_counter() - start
                    append(path, dict(key=key, case_id=record['id'], family=record['family'], entity=record['entity'],
                                      variant=record['variant'], cache=cache, repeat=repeat, method=name,
                                      system_version=CACHE_TYPES[name].expected_version,
                                      mode='native_cache_probe', registration_state='registered',
                                      lookup=found, consume=consumed,
                                      resolve_and_consume_s=elapsed, certifies_contract=False,
                                      native_recomputation_included=False))


def one_job(record, cache, method, policy, system, output):
    module, case = module_of(record), case_of(record)
    context = context_of(record, cache)
    start = time.perf_counter()
    started_epoch = time.time()
    acquired, found, executed = None, None, None
    check_method = method
    should_check = method != 'always_rerun'
    if method in CACHE_TYPES:
        found = system.lookup(case, context)
        should_check = found['cache_hit']
        check_method = 'full_audit'
        if should_check:
            assert {Path(p).resolve() for p in found['paths']} == {p.resolve() for p in bundle_files(case).values()}
    if should_check:
        acquired, context = module.audit(
            case, check_method, budget=8, costs=policy['calibration']['costs'], order=policy['static']['order'],
            economic=None if check_method == 'full_audit' else economics(policy['calibration']),
            warm=cache == 'warm_inputs', prepared_context=context, return_context=True)
    reused = acquired is not None and acquired['decision'] == 'accept' and acquired['terminal'] != 'rerun'
    if reused:
        consumed = module.consume(case, context)
    else:
        executed = native(record, output)
        consumed = executed['materialized']
    elapsed = time.perf_counter() - start
    finished_epoch = time.time()
    assert not reused or record['truth']['valid']
    check_value(record, consumed['value'])
    correctness = validate_native(record, output) if executed else dict(certificate_valid=acquired['certificate']['valid'])
    return dict(case_id=record['id'], family=record['family'], entity=record['entity'],
                variant=record['variant'], cache=cache, method=method, wall_s=elapsed,
                started_epoch=started_epoch, finished_epoch=finished_epoch,
                reused=reused, truth_valid=record['truth']['valid'], audit=acquired,
                cache_lookup=found, native=executed, consume=consumed, correctness=correctness,
                system_version=CACHE_TYPES[method].expected_version if method in CACHE_TYPES else '0.4.0',
                mode='common_contract', registration_state='registered' if method in CACHE_TYPES else 'not_applicable',
                candidate_updated_after_rerun=False,
                guarantee='common frozen artifact contract', status='completed')


def evaluate(probe_only=False):
    frozen = read(OUT / 'execution-freeze.json')
    selected = records()
    assert len(selected) == 36 and len({r['entity'] for r in selected}) == 18
    systems = registered_caches(selected)
    if probe_only:
        native_cache_probe(selected, systems)
        return
    target = OUT / 'complete-jobs.jsonl'
    seen = {r['key'] for r in rows(target)}
    blocks = [(r, cache, repeat) for r in selected for cache in CACHES for repeat in range(3)]
    random.Random(20261110).shuffle(blocks)
    start = time.perf_counter()
    append(OUT / 'execution-segments.jsonl', dict(event='start', completed=len(seen), epoch=time.time(),
                                                idle_sleep_inhibited=os.name == 'nt'))
    for record, cache, repeat in blocks:
        order = list(METHODS)
        random.Random(record['id'] + cache + str(repeat) + '/20261110').shuffle(order)
        for method in order:
            key = '|'.join((record['id'], cache, str(repeat), method))
            if key in seen:
                continue
            output = OUT / 'native-jobs' / str(len(seen))
            attempt = 0
            while output.exists():
                attempt += 1
                output = OUT / 'native-jobs' / f'{len(seen)}-attempt-{attempt}'
            try:
                result = one_job(record, cache, method, frozen['policies'][record['profile'] + '/' + cache],
                                 systems.get((record['id'], method)), output)
            except Exception:
                append(OUT / 'execution-failures.jsonl', dict(key=key, output=str(output),
                       traceback=traceback.format_exc(), epoch=time.time(), completed=len(seen)))
                raise
            result.update(key=key, repeat=repeat)
            append(target, result)
            seen.add(key)
            status = dict(completed=len(seen), expected=1296, segment_s=time.perf_counter() - start)
            write(OUT / 'execution-progress.json', status)
            print(json.dumps(dict(status, last=key)), flush=True)
    assert len(seen) == 1296
    write(OUT / 'execution-progress.json', dict(status='complete', completed=1296, expected=1296))


if __name__ == '__main__':
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['pilot', 'calibrate', 'native-cache', 'evaluate'])
    parser.add_argument('--output-dir', type=Path, default=OUT,
                        help='Use a fresh directory for a new calibrated batch; frozen records are retained.')
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    with prevent_idle_sleep(), threadpool_limits(limits=1):
        if args.phase == 'native-cache':
            evaluate(probe_only=True)
        else:
            globals()[args.phase]()
