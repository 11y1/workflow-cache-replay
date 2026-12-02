"""Development-calibrated cost boundaries and paired complete-job controls."""
import argparse
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import statistics as st
import time
import traceback

import numpy as np
import compare_reuse_systems as b
import targeted_controls as t
import nftest_contract_assertions as independent
from sciready_cf.active.costs import certificate_value
from sciready_cf.active.planner import Planner
from sciready_cf.active.static_selection import select_economic_order

ROOT = b.ROOT
OUT = ROOT / 'runs/active/fgcs-decision-boundary-20261117'
TARGETED = ROOT / 'runs/active/fgcs-targeted-20261111'
PROFILE = 'lowpass/n32768-w4096-f1'
METHODS = ('CAV-Plan', 'static', 'omit_replay', 'always_rerun')
SEED = 20261117


def records(partition):
    a = [r for r in b.records(partition) if r['family'] == 'sapporo' and r['truth']['valid']]
    c = b.read(TARGETED / 'mechanism-cases.json')['cases']
    a += [r for r in c if r['profile'] == PROFILE and r['partition'] == partition]
    return sorted(a, key=lambda r: r['id'])


def inventory():
    paths = set()
    for r in records('fit') + records('evaluate'):
        case = b.case_of(r)
        paths.update(b.bundle_files(case).values())
        paths.update(case.sources / n for n in r['request']['inputs'])
    for folder in (b.OLD, b.LOW, b.OUT, TARGETED):
        paths.update(folder.glob('*.json'))
        paths.update(folder.glob('*.jsonl'))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def prepare():
    OUT.mkdir(parents=True, exist_ok=False)
    fit, evaluate = records('fit'), records('evaluate')
    assert len(fit) == 4 and len(evaluate) == 10
    assert not {r['entity'] for r in fit} & {r['entity'] for r in evaluate}
    for r in fit + evaluate:
        assert independent.inspect(r)['decision'] == 'accept', r['id']
    b.write(OUT / 'inputs.json', dict(fit=fit, evaluate=evaluate, seed=SEED,
        candidate_scope='valid candidates only', environment=b.environment()))
    b.write(OUT / 'frozen-inputs.json', inventory())
    print('Prepared four development and ten evaluation inputs.', flush=True)


def calibrate():
    path = OUT / 'calibration.jsonl'
    seen = {r['key'] for r in b.rows(path)}
    t.OUT, t.SEED = OUT, SEED
    for r in records('fit'):
        for cache in b.CACHES:
            for repeat in range(3):
                key = f'{r["id"]}|{cache}|{repeat}'
                if key in seen:
                    continue
                measured = t.measured_calibration(r, cache, repeat, physical=r['family'] == 'lowpass')
                measured.update(key=key, profile=r['profile'], cache=cache, repeat=repeat,
                                entity=r['entity'], case_id=r['id'])
                b.append(path, measured)
                seen.add(key)
                print('calibration', len(seen), '/24', key, flush=True)
    assert len(seen) == 24
    grouped = defaultdict(list)
    for v in b.rows(path):
        grouped[(v['profile'], v['cache'])].append(v)
    policies = {}
    for (profile, cache), values in grouped.items():
        entry = t.cost_entry(values, physical=profile != 'sapporo')
        policies[profile + '/' + cache] = dict(calibration=entry)
    b.write(OUT / 'freeze.json', dict(policies=policies, status='frozen', prior_valid=.5,
        seed=SEED, evaluation_outcomes_used=False, calibration_observations=24,
        model_planning_charge=0, calibration_epoch=time.time()))


def scaled(entry, check=1., replay=1., native=1.):
    c = deepcopy(entry)
    c['costs'] = {a: value * check for a, value in c['costs'].items()}
    c['resource_costs'] = {r: value * check for r, value in c.get('resource_costs', {}).items()}
    c['certificate_cost']['base'] *= replay
    c['certificate_cost']['actions'] = {a: value * replay for a, value in c['certificate_cost']['actions'].items()}
    c['rerun_s'] *= native
    return c


def model_summary(record, entry, method='CAV-Plan', order=(), true_entry=None, *,
                  assumed_prior=.5, true_prior=None):
    model = t.public_model(record, entry, prior_valid=assumed_prior)
    truth = t.public_model(record, true_entry or entry,
                           prior_valid=assumed_prior if true_prior is None else true_prior)
    econ, actual = b.economics(entry), b.economics(true_entry or entry)
    planner = Planner(model)
    @lru_cache(None)
    def visit(states, done):
        verdict = model.verdict(states)
        if verdict == 'reject':
            return actual['rerun'] + certificate_value(actual['certificate'], done), 0., 0.
        if verdict == 'conflict':
            return actual['rerun'], 0., 0.
        choice = planner.choose(states, done, mode='economic', method=method, order=order, **econ)
        if choice == 'rerun':
            return actual['rerun'], 0., 0.
        if verdict == 'accept':
            return actual['reuse'] + certificate_value(actual['certificate'], done), 0., 1.
        assert choice is not None
        nxt = tuple(sorted((*done, choice)))
        children = [(p, visit(sub, nxt)) for _, sub, p in truth.branches(states, choice)]
        return (truth.incremental_cost(choice, done) + sum(p*v[0] for p,v in children),
                1 + sum(p*v[1] for p,v in children), sum(p*v[2] for p,v in children))
    try:
        first = planner.choose(model.initial, (), mode='economic', method=method, order=order, **econ)
        value, actions, reuse = visit(model.initial, ())
        assert not planner.fallback
        return dict(first_action=first, starts_checking=first != 'rerun', expected_cost_s=value,
                    expected_actions=actions, expected_reuse_probability=reuse)
    finally:
        planner.close()


def select(record, entry, *, assumed_prior=.5):
    return select_economic_order(t.public_model(record, entry, prior_valid=assumed_prior),
                                 **b.economics(entry), timeout=240)


def scan():
    freeze = b.read(OUT / 'freeze.json')['policies']
    representatives = {r['profile']: r for r in records('fit')}
    path = OUT / 'scan.jsonl'
    seen = {r['key'] for r in b.rows(path)}
    for key, policy in freeze.items():
        profile, cache = key.rsplit('/', 1)
        record, base = representatives[profile], policy['calibration']
        oracle = model_summary(record, base)
        for check in (.5, 1., 2.):
            for replay in (.5, 1., 2.):
                for native in (.25, 1., 4.):
                    cell = f'{key}|{check}|{replay}|{native}'
                    if cell in seen:
                        continue
                    entry = scaled(base, check, replay, native)
                    fixed = select(record, entry)
                    plans = {}
                    for method in ('CAV-Plan', 'static'):
                        estimated = model_summary(record, entry, method, fixed['order'])
                        actual = model_summary(record, entry, method, fixed['order'], true_entry=base)
                        plans[method] = dict(estimated=estimated, calibrated_reference=actual)
                    assert plans['CAV-Plan']['estimated']['expected_cost_s'] <= fixed['expected_cost'] + 1e-8
                    assert abs(plans['static']['estimated']['expected_cost_s'] - fixed['expected_cost']) < 1e-8
                    b.append(path, dict(key=cell, profile=profile, cache=cache, check_factor=check,
                        replay_factor=replay, native_factor=native, policies=plans, fixed=fixed,
                        oracle_cost_s=oracle['expected_cost_s'], scope='estimated costs; hardware unchanged'))
                    seen.add(cell)
                    print('scan', len(seen), '/108', cell, flush=True)
    assert len(seen) == 108


def boundaries():
    path = OUT / 'boundary-freeze.json'
    assert not path.exists()
    freeze = b.read(OUT / 'freeze.json')['policies']
    representatives = {r['profile']: r for r in records('fit')}
    result = {}
    for profile, record in representatives.items():
        base = freeze[profile + '/cold']['calibration']
        low, high = 1/16, 16.
        trace = []
        def starts(factor):
            value = model_summary(record, scaled(base, native=factor))
            trace.append(dict(native_factor=factor, **value))
            return value['starts_checking']
        lo_check, hi_check = starts(low), starts(high)
        crossing = not lo_check and hi_check
        if crossing:
            for _ in range(12):
                middle = math.sqrt(low * high)
                if starts(middle):
                    high = middle
                else:
                    low = middle
            threshold = math.sqrt(low * high)
            factors = [max(1/16, .8 * threshold), min(16., 1.2 * threshold)]
        else:
            threshold, factors = None, [low, high]
        settings = {}
        for name, factor in zip(('lower', 'upper'), factors):
            entry = scaled(base, native=factor)
            fixed = select(record, entry)
            settings[name] = dict(native_factor=factor, calibration=entry, static=fixed,
                CAV=model_summary(record, entry),
                fixed_decision=model_summary(record, entry, 'static', fixed['order']))
        if crossing:
            assert not settings['lower']['CAV']['starts_checking']
            assert settings['upper']['CAV']['starts_checking']
        result[profile] = dict(crossing=crossing, threshold=threshold, final_bracket=[low,high],
            search=trace, settings=settings)
    b.write(path, dict(profiles=result, status='frozen', evaluation_outcomes_used=False,
                      seed=SEED, freeze_epoch=time.time()))
    print('Boundary settings frozen:', {p:v['threshold'] for p,v in result.items()}, flush=True)


def job(record, method, policy, output, *, assumed_prior=.5):
    if method == 'always_rerun':
        return b.one_job(record, 'cold', method, policy, None, output)
    module, case = b.module_of(record), b.case_of(record)
    context = b.context_of(record, 'cold')
    epoch, began = time.time(), time.perf_counter()
    model = t.public_model(record, policy['calibration'], prior_valid=assumed_prior)
    econ = b.economics(policy['calibration'])
    if method == 'omit_replay':
        econ['certificate'] = 0.
    audit, context = b.ext.audit(case, 'static' if method == 'static' else 'CAV-Plan',
        order=policy['static']['order'], economic=econ, prepared_context=context,
        return_context=True, model_factory=lambda *args, **kwargs: model,
        certificate_verifier=module.verify)
    reused = audit['decision'] == 'accept' and audit['terminal'] != 'rerun'
    executed = None if reused else b.native(record, output)
    consumed = module.consume(case, context) if reused else executed['materialized']
    elapsed = time.perf_counter() - began
    b.check_value(record, consumed['value'])
    checked = (dict(certificate_valid=audit['certificate']['valid']) if reused
               else b.validate_native(record, output))
    assert not reused or checked['certificate_valid']
    return dict(case_id=record['id'], entity=record['entity'], family=record['family'],
        variant=record['variant'], cache='cold', method=method, wall_s=elapsed,
        started_epoch=epoch, finished_epoch=time.time(), reused=reused, audit=audit,
        native=executed, consume=consumed, correctness=checked, status='completed')


def evaluate():
    frozen = b.read(OUT / 'boundary-freeze.json')
    path = OUT / 'jobs.jsonl'
    seen = {r['key'] for r in b.rows(path)}
    blocks = [(r,s,i) for r in records('evaluate') for s in ('lower','upper') for i in range(3)]
    random.Random(SEED).shuffle(blocks)
    for r, setting, repeat in blocks:
        methods = list(METHODS)
        random.Random(f'{SEED}/{r["id"]}/{setting}/{repeat}').shuffle(methods)
        policy = frozen['profiles'][r['profile']]['settings'][setting]
        for method in methods:
            key = f'{r["id"]}|{setting}|{repeat}|{method}'
            if key in seen:
                continue
            output = OUT / 'native-jobs' / str(len(seen))
            result = job(r, method, policy, output)
            result.update(key=key, setting=setting, repeat=repeat, profile=r['profile'],
                          native_estimate_factor=policy['native_factor'])
            b.append(path, result)
            seen.add(key)
            b.write(OUT / 'progress.json', dict(completed=len(seen), expected=240, last=key))
            print('job', len(seen), '/240', key, flush=True)
    assert len(seen) == 240
    assert b.read(OUT / 'frozen-inputs.json') == inventory()
    b.write(OUT / 'progress.json', dict(status='complete', completed=240, frozen_inputs_unchanged=True))


def curves():
    """Derive the figure's switch points without changing the timed settings."""
    freeze = b.read(OUT / 'freeze.json')['policies']
    representatives = {r['profile']:r for r in records('fit')}
    result = []
    for profile, record in representatives.items():
        base = freeze[profile + '/cold']['calibration']
        for replay in (.5,1.,2.):
            for method in ('CAV-Plan','static'):
                def choice(factor):
                    entry = scaled(base, replay=replay, native=factor)
                    order = select(record, entry)['order'] if method=='static' else ()
                    return model_summary(record, entry, method, order)['starts_checking']
                low, high = 1/16,16.
                left, right = choice(low), choice(high)
                crossed = not left and right
                if crossed:
                    for _ in range(12):
                        middle=math.sqrt(low*high)
                        if choice(middle): high=middle
                        else: low=middle
                result.append(dict(profile=profile,cache='cold',method=method,check_factor=1.,
                    replay_factor=replay,crossed=crossed,lower=low,upper=high,
                    threshold=math.sqrt(low*high) if crossed else None,
                    lower_choice='check' if left else 'rerun',upper_choice='check' if right else 'rerun'))
    b.write(OUT/'boundary-curves.json',dict(rows=result,source='frozen development calibration',
        search='12 logarithmic bisections; native estimate [1/16,16]; check estimate=1',
        changes_timing_settings=False))


def validate():
    originals={r['id']:r for r in records('evaluate')}
    jobs=b.rows(OUT/'jobs.jsonl')
    checked={}
    for j in jobs:
        r=deepcopy(originals[j['case_id']])
        if not j['reused']:
            output=Path(j['native']['output'])
            r['bundle']=str(output if output.is_absolute() else ROOT/output)
        key=r['bundle']
        if key not in checked:
            assertion=independent.inspect(r)
            assert assertion['decision']=='accept', (j['key'],assertion)
            checked[key]=assertion
    assert b.read(OUT/'frozen-inputs.json')==inventory()
    b.write(OUT/'independent-validation.json',dict(jobs=len(jobs),distinct_bundles=len(checked),
        all_accept=True,checks=checked,frozen_inputs_unchanged=True))
    print('Independent full-content checks:',len(checked),'bundles,',len(jobs),'jobs.',flush=True)


def main():
    global OUT, SEED
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare','calibrate','scan','boundaries','evaluate','curves','validate','all'])
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    OUT, SEED = args.output_dir.resolve(), args.seed
    from threadpoolctl import threadpool_limits
    with b.prevent_idle_sleep(), threadpool_limits(limits=1):
        try:
            for phase in (['prepare','calibrate','scan','boundaries','evaluate','curves','validate'] if args.phase == 'all' else [args.phase]):
                globals()[phase]()
        except Exception:
            if OUT.exists():
                b.append(OUT / 'failures.jsonl', dict(phase=phase, epoch=time.time(), traceback=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
