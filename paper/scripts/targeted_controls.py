"""Frozen, directed cost-model, cache-content and economic-gate controls."""
import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import shutil
import statistics as st
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import compare_reuse_systems as b
import nftest_contract_assertions as independent
from sciready_cf.active.costs import CertificateCost, certificate_value
from sciready_cf.active.model import Model
from sciready_cf.active.planner import Planner, greedy
from sciready_cf.active.static_selection import select_economic_order

OUT = ROOT / 'runs/active/fgcs-targeted-20261111'
SEED = 20261111
PROFILES = [(n, w, f) for n, w in [(2048, 256), (32768, 4096), (131072, 16384)] for f in (1, 32)]
ABLATIONS = ('CAV-Plan', 'static', 'omit_replay', 'unshared_reads', 'always_rerun')
GATES = ('CAV-Plan', 'static', 'always_rerun', 'LabChain', 'Consist', 'LabChain_gate', 'Consist_gate')


def safe_new(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def remember_originals(check=False):
    target = OUT / 'frozen-inputs.json'
    if check:
        inventory = b.read(target)
        changed = [p for p, digest in inventory.items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != digest]
        if changed:
            raise AssertionError(changed)
        return {'unchanged_files': len(inventory)}
    safe_new(target)
    paths = set()
    for folder in (b.OLD, b.LOW, b.OUT):
        paths.update(folder.glob('*.json'))
        paths.update(folder.glob('*.jsonl'))
    for r in b.records('fit') + b.records():
        case = b.case_of(r)
        paths.update(b.bundle_files(case).values())
        paths.update(case.sources / n for n in r['request']['inputs'])
    b.write(target, {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})


def prepare():
    target = safe_new(OUT / 'mechanism-cases.json')
    if not (OUT / 'frozen-inputs.json').exists():
        remember_originals()
    cases = []
    for j, (n, w, files) in enumerate(PROFILES):
        profile = f'lowpass/n{n}-w{w}-f{files}'
        for partition, count, seedbase in [('fit', 2, 1000), ('evaluate', 4, 2000)]:
            for i in range(count):
                seed = seedbase + j * 10 + i
                entity = f'{profile}-s{seed}'
                folder = OUT / 'mechanism-inputs' / partition / entity
                request = b.lowpass.prepare_sources(folder, dict(length=n, window_length=w, samplerate=5000,
                    cutoff=600, frequencies=[440, 800, 1000, 2000], seed=seed), chunks=files)
                case = b.ext.Case('lowpass', folder / 'fft_single', folder, request)
                b.lowpass.rerun(case, case.bundle, method='fft', precision='single')
                b.lowpass.rerun(case, folder / 'pointwise_double')
                record = dict(id=f'{partition}/{entity}/fft_single', entity=entity, family='lowpass',
                              partition=partition, profile=profile, variant='fft_single', request=request,
                              bundle=str(case.bundle), sources=str(folder), truth={'valid': True})
                assertion = independent.inspect(record)
                assert assertion['decision'] == 'accept', assertion
                record['independent_reference'] = assertion
                cases.append(record)
                print('prepared', record['id'], flush=True)
    b.write(target, dict(cases=cases, profiles=PROFILES, seed=SEED, environment=b.environment()))


class ReadTimedContext(b.lowpass.LowpassContext):
    def __init__(self, case):
        super().__init__(case)
        self.file_read_s = defaultdict(float)

    def get(self, name, *, source=False):
        before = self.metrics['read_s']
        value = super().get(name, source=source)
        self.file_read_s[('source:' if source else 'bundle:') + name] += self.metrics['read_s'] - before
        return value


def measured_calibration(record, cache, repeat, *, physical=False):
    case, module = b.case_of(record), b.module_of(record)
    context = ReadTimedContext(case) if physical else b.context_of(record, cache)
    if physical and cache == 'warm_inputs':
        for name in record['request']['inputs']:
            context.get(name, source=True)
        context.file_read_s.clear()
        context.bytes_read = 0
        context.accesses.clear()
        context.metrics = {k: 0 for k in context.metrics}
    schema = b.lowpass.SCHEMA if case.family == 'lowpass' else b.ext.SCHEMAS['sapporo']
    pending, observed = dict(schema), []
    rng = random.Random(f'{SEED}/{repeat}/calibration')
    while pending:
        action = rng.choice(sorted(a for a, pre in pending.items() if set(pre) <= context.done))
        observed.append(context.perform(action))
        del pending[action]
    certificate = module.verify(case, observed, 'accept')
    assert certificate['valid']
    consumption = module.consume(case, context)
    output = OUT / 'calibration-native' / ('physical' if physical else 'gate') / record['id'] / cache / str(repeat)
    safe_new(output)
    executed = b.native(record, output)
    b.check_value(record, executed['materialized']['value'])
    return dict(case_id=record['id'], observations=observed, certificate=certificate, consume=consumption,
                native=executed, file_read_s=dict(context.file_read_s) if physical else None)


def cost_entry(values, physical=False):
    costs, replay, resources, file_times = defaultdict(list), defaultdict(list), defaultdict(set), defaultdict(list)
    base = []
    for v in values:
        for obs in v['observations']:
            residual = obs['wall_s'] - obs['timings']['read_s'] if physical else obs['wall_s']
            costs[obs['action']].append(max(0., residual))
            resources[obs['action']].update(obs['files'])
        for a, c in v['certificate']['action_costs'].items():
            replay[a].append(c)
        for name, elapsed in (v.get('file_read_s') or {}).items():
            file_times[name].append(elapsed)
        base.append(max(0., v['certificate']['wall_s'] - sum(v['certificate']['action_costs'].values())))
    return dict(costs={a: max(1e-9, st.median(c)) for a, c in costs.items()},
                certificate_cost=dict(base=st.median(base), actions={a: st.median(c) for a, c in replay.items()}),
                rerun_s=st.median(v['native']['wall_s'] for v in values),
                reuse_s=st.median(v['consume']['wall_s'] for v in values),
                resources={a: sorted(c) for a, c in resources.items()} if physical else {},
                resource_costs={a: st.median(c) for a, c in file_times.items()} if physical else {})


def public_model(record, calibration, method='CAV-Plan', *, prior_valid=.5):
    model = (b.lowpass.make_model(record['request'], costs=calibration['costs'], prior_valid=prior_valid)
             if record['family'] == 'lowpass'
             else b.ext.make_model('sapporo', costs=calibration['costs'], prior_valid=prior_valid))
    if calibration.get('resource_costs'):
        actions = []
        for a in model.actions:
            names = tuple(calibration['resources'][a.id])
            if method == 'unshared_reads':
                actions.append(replace(a, cost=a.cost + sum(calibration['resource_costs'][r] for r in names)))
            else:
                actions.append(replace(a, resources=names))
        model = Model(model.worlds, model.labels, tuple(actions), model.responses, model.weights,
                      calibration['resource_costs'] if method != 'unshared_reads' else {})
    return model


def fixed_audit_expected(model, econ):
    @lru_cache(None)
    def value(states, done):
        verdict = model.verdict(states)
        if verdict == 'accept':
            return certificate_value(econ['certificate'], done) + econ['reuse']
        if verdict == 'reject':
            return certificate_value(econ['certificate'], done) + econ['rerun']
        action = greedy(model, states, done, 'full_audit')
        if action is None:
            return econ['rerun']
        nxt = tuple(sorted((*done, action)))
        return model.incremental_cost(action, done) + sum(p * value(sub, nxt) for _, sub, p in model.branches(states, action))
    return value(model.initial, ())


def calibrate(kind):
    target = safe_new(OUT / f'{kind}-freeze.json')
    cases = (b.read(OUT / 'mechanism-cases.json')['cases'] if kind == 'mechanism' else b.records('fit'))
    selected = [r for r in cases if r['partition'] == 'fit' and r['truth']['valid']]
    grouped = defaultdict(list)
    for record in selected:
        grouped[record['profile']].append(record)
    result = dict(policies={}, environment=b.environment(), evaluation_outcomes_used=False, seed=SEED)
    for profile, records in grouped.items():
        for cache in b.CACHES:
            values = [measured_calibration(r, cache, repeat, physical=kind == 'mechanism')
                      for r in records for repeat in range(3)]
            c = cost_entry(values, physical=kind == 'mechanism')
            model = public_model(records[0], c)
            order = select_economic_order(model, **b.economics(c), timeout=240)
            policy = dict(calibration=c, static=order, measurements=values)
            if kind == 'gate':
                lookups = defaultdict(list)
                registrations = []
                for r in records:
                    for name, cls in b.CACHE_TYPES.items():
                        folder = OUT / 'fit-registries' / cache / name / r['id']
                        safe_new(folder)
                        started = time.perf_counter()
                        system = cls(folder)
                        startup = time.perf_counter() - started
                        registration = system.register(b.case_of(r))
                        registrations.append(dict(case_id=r['id'], method=name, startup_s=startup, registration=registration))
                        for _ in range(3):
                            found = system.lookup(b.case_of(r), b.context_of(r, cache))
                            assert found['cache_hit']
                            lookups[name].append(found['lookup_s'])
                policy['registrations'] = registrations
                policy['lookup_measurements'] = dict(lookups)
                began = time.perf_counter()
                expected = fixed_audit_expected(model, b.economics(c))
                policy['gate'] = {name: dict(lookup_s=st.median(samples), expected_contract_s=expected,
                    estimated_total_s=st.median(samples) + expected, native_s=c['rerun_s'],
                    audit=st.median(samples) + expected < c['rerun_s'], assumed_identity_hit_probability=1.)
                    for name, samples in lookups.items()}
                policy['gate_precomputation_s'] = time.perf_counter() - began
            result['policies'][profile + '/' + cache] = policy
            b.write(OUT / f'{kind}-freeze-progress.json', result)
            print('calibrated', kind, profile, cache, policy.get('gate', {}), flush=True)
    result['status'] = 'frozen'
    b.write(target, result)


def mechanism_job(record, cache, method, policy, output):
    if method == 'always_rerun':
        return b.one_job(record, cache, method, policy, None, output)
    case, context = b.case_of(record), b.context_of(record, cache)
    epoch, started = time.time(), time.perf_counter()
    model = public_model(record, policy['calibration'], method)
    econ = b.economics(policy['calibration'])
    if method == 'omit_replay':
        econ['certificate'] = 0.
    audit, context = b.ext.audit(case, 'static' if method == 'static' else 'CAV-Plan',
        budget=8, order=policy['static']['order'], economic=econ, prepared_context=context,
        return_context=True, warm=cache == 'warm_inputs', context_type=b.lowpass.LowpassContext,
        model_factory=lambda *a, **kw: model, certificate_verifier=b.lowpass.verify)
    reused = audit['decision'] == 'accept' and audit['terminal'] != 'rerun'
    executed = None if reused else b.native(record, output)
    consumed = b.lowpass.consume(case, context) if reused else executed['materialized']
    elapsed = time.perf_counter() - started
    b.check_value(record, consumed['value'])
    assert not reused or audit['certificate']['valid']
    return dict(case_id=record['id'], family='lowpass', entity=record['entity'], variant=record['variant'],
        cache=cache, method=method, wall_s=elapsed, started_epoch=epoch, finished_epoch=time.time(),
        reused=reused, audit=audit, native=executed, consume=consumed, status='completed',
        correctness={'independent_consumer_reference': True}, cost_ablation=method)


def gate_job(record, cache, method, policy, systems, output):
    if not method.endswith('_gate'):
        return b.one_job(record, cache, method, policy, systems.get(method), output)
    name = method.removesuffix('_gate')
    start = time.perf_counter()
    gate = policy['gate'][name]
    check = gate['estimated_total_s'] < gate['native_s']
    gate_s = time.perf_counter() - start
    actual = name if check else 'always_rerun'
    result = b.one_job(record, cache, actual, policy, systems.get(name), output)
    result.update(method=method, wall_s=result['wall_s'] + gate_s, gate=dict(gate, gate_s=gate_s),
                  system_version=b.CACHE_TYPES[name].expected_version,
                  registration_state='registered', cache_lookup_skipped=not check)
    return result


def evaluate(kind):
    freeze = b.read(OUT / f'{kind}-freeze.json')
    selected = ([r for r in b.read(OUT / 'mechanism-cases.json')['cases'] if r['partition'] == 'evaluate']
                if kind == 'mechanism' else [r for r in b.records() if r['truth']['valid']])
    methods = ABLATIONS if kind == 'mechanism' else GATES
    systems = {}
    if kind == 'gate':
        for record in selected:
            systems[record['id']] = {}
            for name, cls in b.CACHE_TYPES.items():
                folder = OUT / 'gate-registries' / name / record['id']
                started = time.perf_counter()
                system = cls(folder)
                startup = time.perf_counter() - started
                if not (folder / 'registration.json').exists():
                    registered = system.register(b.case_of(record))
                    b.write(folder / 'registration.json', dict(startup_s=startup, registration=registered,
                        case_id=record['id'], method=name))
                systems[record['id']][name] = system
    path = OUT / f'{kind}-jobs.jsonl'
    seen = {r['key'] for r in b.rows(path)}
    blocks = [(r, cache, rep) for r in selected for cache in b.CACHES for rep in range(3)]
    random.Random(SEED).shuffle(blocks)
    expected = len(blocks) * len(methods)
    b.append(OUT / 'segments.jsonl', dict(kind=kind, event='start', completed=len(seen), epoch=time.time()))
    for record, cache, rep in blocks:
        order = list(methods)
        random.Random(f'{SEED}/{record["id"]}/{cache}/{rep}').shuffle(order)
        for method in order:
            key = '|'.join((record['id'], cache, str(rep), method))
            if key in seen:
                continue
            output = OUT / f'{kind}-native' / str(len(seen))
            suffix = 0
            while output.exists():
                suffix += 1
                output = OUT / f'{kind}-native' / f'{len(seen)}-attempt-{suffix}'
            try:
                policy = freeze['policies'][record['profile'] + '/' + cache]
                result = (mechanism_job(record, cache, method, policy, output) if kind == 'mechanism' else
                          gate_job(record, cache, method, policy, systems[record['id']], output))
            except Exception:
                b.append(OUT / 'failures.jsonl', dict(kind=kind, key=key, epoch=time.time(),
                    output=str(output), traceback=traceback.format_exc()))
                raise
            result.update(key=key, repeat=rep, profile=record['profile'])
            b.append(path, result)
            seen.add(key)
            b.write(OUT / f'{kind}-progress.json', dict(completed=len(seen), expected=expected))
            print(kind, len(seen), '/', expected, key, flush=True)
    assert len(seen) == expected
    b.write(OUT / f'{kind}-progress.json', dict(status='complete', completed=len(seen), expected=expected))
    b.append(OUT / 'segments.jsonl', dict(kind=kind, event='complete', completed=len(seen), epoch=time.time()))


def content():
    safe_new(OUT / 'content-summary.json')
    selected = []
    for family in ('sapporo', 'lowpass'):
        available = [r for r in b.records() if r['family'] == family and r['truth']['valid']]
        if family == 'sapporo':
            key = lambda r: (r['pairs'], r['id'])
        else:
            key = lambda r: (r['request']['parameters']['length'], len(r['request']['signal_files']), r['id'])
        selected.extend([min(available, key=key), max(available, key=key)])
    results = []
    frozen = b.read(b.OUT / 'execution-freeze.json')
    for original in selected:
        record = deepcopy(original)
        bundle = safe_new(OUT / 'content-fixtures' / record['id'])
        shutil.copytree(b.case_of(original).bundle, bundle)
        record['bundle'], record['sources'] = str(bundle), str(b.case_of(original).sources)
        record['variant'] = 'identity_preserving_content_change'
        case, module = b.case_of(record), b.module_of(record)
        before = independent.inspect(record)
        assert before['decision'] == 'accept'
        old = module.audit(case, 'full_audit', budget=8)
        assert old['certificate']['valid'] and old['decision'] == 'accept'
        systems, native_before, registrations = {}, {}, {}
        for name, cls in b.CACHE_TYPES.items():
            folder = safe_new(OUT / 'content-registries' / name / record['id'])
            system = cls(folder)
            registrations[name] = system.register(case)
            native_before[name] = system.lookup(case)
            assert native_before[name]['cache_hit']
            systems[name] = system
        if record['family'] == 'lowpass':
            output = bundle / record['request']['output']
            values = np.load(output, allow_pickle=False)
            values[0] += 1.
            np.save(output, values, allow_pickle=False)
            mutation = 'add 1 to first complex output value; preserve shape, invocation and inputs'
        else:
            # Preserve sequences, qualities, pairing and record count. The new
            # paired identifier is absent from both immutable source mates.
            for mate in ('1P', '2P'):
                output = bundle / record['request']['outputs'][mate]
                lines = output.read_bytes().splitlines(keepends=True)
                suffix = b'/1' if mate == '1P' else b'/2'
                lines[0] = b'@foreign-contract-control-20261111' + suffix + b'\n'
                output.write_bytes(b''.join(lines))
            mutation = 'replace first paired identifier with a foreign identifier; preserve sequence, quality and pair count'
        oracle = independent.inspect(record)
        assert oracle['decision'] == 'reject', oracle
        try:
            old_replay = module.verify(case, old['observations'], 'accept')
        except ValueError as exc:
            old_replay = dict(valid=False, error=str(exc))
        assert not old_replay['valid']
        native_after, contract_audits = {}, {}
        for name, system in systems.items():
            found = system.lookup(case)
            consumed = module.consume(case) if found['cache_hit'] else None
            native_after[name] = dict(lookup=found, consumption=consumed,
                                     contract_result=oracle['decision'], certifies_contract=False)
            if found['cache_hit']:
                audit = module.audit(case, 'full_audit', budget=8)
                assert audit['decision'] == 'reject' and audit['certificate']['valid']
                contract_audits[name] = audit
        order = frozen['policies'][record['profile'] + '/cold']['static']['order']
        for name in ('CAV-Plan', 'static'):
            audit = module.audit(case, name, budget=8, order=order)
            assert audit['decision'] == 'reject' and audit['certificate']['valid']
            contract_audits[name] = audit
        row = dict(case_id=record['id'], family=record['family'], entity=record['entity'], mutation=mutation,
                   before=before, independent_after=oracle, old_replay=old_replay,
                   registration=registrations, native_before=native_before, native_after=native_after,
                   contract_audits=contract_audits, original_unchanged=True)
        b.append(OUT / 'content-results.jsonl', row)
        results.append(row)
        print('content control completed', record['id'], flush=True)
    b.write(OUT / 'content-summary.json', dict(status='complete', cases=len(results),
        original_integrity=remember_originals(check=True), results=results))


if __name__ == '__main__':
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'mechanism-calibrate', 'mechanism-evaluate',
        'gate-calibrate', 'gate-evaluate', 'content', 'integrity'])
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    with b.prevent_idle_sleep(), threadpool_limits(limits=1):
        if args.phase == 'integrity':
            print(json.dumps(remember_originals(check=True)))
        elif args.phase.endswith('-calibrate'):
            calibrate(args.phase.split('-')[0])
        elif args.phase.endswith('-evaluate'):
            evaluate(args.phase.split('-')[0])
        else:
            globals()[args.phase]()
