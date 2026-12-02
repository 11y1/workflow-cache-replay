"""Matched verification, representation, and failure controls for the manuscript."""
import argparse
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(Path(__file__).parent)]
import compare_reuse_systems as b
import decision_boundaries as d
import nftest_contract_assertions as independent
from sciready_cf.active.contracts import compile_contract, core_structure_key
from sciready_cf.active.planner import Planner, greedy
from sciready_cf.active.reachability import BudgetReachability
from sciready_cf.active import external_replay
from sciready_cf.active.actions import Executor
from sciready_cf.active.model import Action, Model
from sciready_cf.active.runner import run_episode

OUT = ROOT / 'runs/active/fgcs-mechanism-evidence-20261117'
SEED = 20261118


def context_model(record, *, compress=True):
    case = b.case_of(record)
    if case.family == 'lowpass':
        return b.lowpass.LowpassContext(case, independent=True), b.lowpass.make_model(case.request, compress=compress)
    return b.ext.Context(case, independent=True), b.ext.make_model(case.family)


def fresh_validation(record):
    """A new independent contract evaluation with the existing full-audit order."""
    context, model = context_model(record)
    state, observations = model.initial, []
    while model.verdict(state) == 'defer':
        action = greedy(model, state, context.done, 'full_audit')
        if action is None:
            break
        observed = context.perform(action)
        observations.append(observed)
        state = model.observe(state, action, observed['outcome'])
    return dict(decision=model.verdict(state), observations=observations,
                bytes=context.bytes_read, timings=dict(context.metrics)), context


def mutate(record, variant):
    case = b.case_of(record)
    if variant == 'binding':
        path = case.bundle / 'invocation.json'
        value = b.read(path)
        if case.family == 'sapporo':
            value['recipe']['threads'] = 1
        else:
            value['parameters']['cutoff'] += 1
        b.write(path, value)
    elif variant == 'content':
        if case.family == 'sapporo':
            for mate in ('1P', '2P'):
                path = case.bundle / case.request['outputs'][mate]
                lines = path.read_bytes().splitlines(keepends=True)
                suffix = b'/1\n' if mate == '1P' else b'/2\n'
                lines[0] = b'@foreign-mechanism-control' + suffix
                path.write_bytes(b''.join(lines))
        else:
            path = case.bundle / case.request['output']
            values = np.load(path, allow_pickle=False)
            values[0] += 1
            np.save(path, values, allow_pickle=False)


def prepare():
    OUT.mkdir(parents=True, exist_ok=False)
    originals = d.records('evaluate')
    assert len(originals) == 10
    b.write(OUT / 'frozen-inputs.json', d.inventory())
    prepared = []
    for original in originals:
        for variant in ('valid', 'binding', 'content'):
            record = deepcopy(original)
            record['id'] = original['id'] + '--' + variant
            record['variant'] = variant
            bundle = OUT / 'candidates' / record['id']
            shutil.copytree(b.case_of(original).bundle, bundle)
            record['bundle'] = str(bundle.relative_to(ROOT))
            record['sources'] = str(b.case_of(original).sources.relative_to(ROOT))
            mutate(record, variant)
            truth = independent.inspect(record)
            assert truth['decision'] == ('accept' if variant == 'valid' else 'reject'), truth
            record['truth'] = dict(valid=truth['decision'] == 'accept', independent=truth)
            started = time.perf_counter()
            audit = b.module_of(record).audit(b.case_of(record), 'full_audit', budget=8)
            assert audit['decision'] == truth['decision'] and audit['certificate']['valid']
            receipt = OUT / 'certificates' / (record['id'] + '.json')
            b.write(receipt, dict(decision=audit['decision'], observations=audit['observations']))
            record['certificate_path'] = str(receipt.relative_to(ROOT))
            record['preparation_s'] = time.perf_counter() - started
            record['preparation_audit_s'] = audit['wall_s']
            record['preparation_actions'] = len(audit['observations'])
            # This unsafe negative control is never called certified acceptance.
            consumed = b.module_of(record).consume(b.case_of(record))
            record['unchecked_control'] = dict(released=True, contract_satisfied=record['truth']['valid'],
                                               value=consumed['value'], certified=False)
            prepared.append(record)
            b.write(OUT / 'preparation-progress.json', dict(cases=prepared))
            print('prepared', len(prepared), '/30', record['id'], flush=True)
    b.write(OUT / 'cases.json', dict(cases=prepared, seed=SEED, environment=b.environment(),
        scope='validation gate; rejection ends without native recomputation', first_preparation='reported separately'))


def verification_job(record, method):
    module, case = b.module_of(record), b.case_of(record)
    started_epoch, started = time.time(), time.perf_counter()
    if method == 'replay':
        receipt = b.read(ROOT / record['certificate_path'])
        audit, context = module.verify(case, receipt['observations'], receipt['decision'], return_context=True)
        assert audit['valid']
        actions = len(receipt['observations'])
    else:
        audit, context = fresh_validation(record)
        actions = len(audit['observations'])
    validation_s = time.perf_counter() - started
    consumed = module.consume(case, context) if audit['decision'] == 'accept' else None
    elapsed = time.perf_counter() - started
    assert audit['decision'] == record['truth']['independent']['decision']
    if consumed is not None:
        if record['family'] == 'sapporo':
            assert consumed['value'] == record['expected_value']
        else:
            # Independent direct convolution, outside the measured interval.
            reference = independent.inspect(record)
            assert reference['decision'] == 'accept'
        assert record['truth']['valid']
    return dict(case_id=record['id'], entity=record['entity'], family=record['family'],
        variant=record['variant'], method=method, decision=audit['decision'], actions=actions,
        wall_s=elapsed, validation_s=validation_s, consumed=consumed, bytes=audit['bytes'],
        started_epoch=started_epoch, finished_epoch=time.time(), correctness=True,
        status='completed', scope='validation_and_permitted_consumption')


def verify_jobs(pilot=False):
    cases = b.read(OUT / 'cases.json')['cases']
    if pilot:
        chosen = {family: next(r['entity'] for r in cases if r['family'] == family) for family in ('sapporo', 'lowpass')}
        cases = [r for r in cases if r['entity'] == chosen[r['family']]]
    target = OUT / ('verification-pilot.jsonl' if pilot else 'verification-jobs.jsonl')
    seen = {r['key'] for r in b.rows(target)}
    rng = random.Random(SEED)
    blocks = [(record, repeat) for record in cases for repeat in range(1 if pilot else 3)]
    rng.shuffle(blocks)
    for record, repeat in blocks:
        methods = ['replay', 'fresh']; rng.shuffle(methods)
        for method in methods:
            key = f'{record["id"]}|{repeat}|{method}'
            if key in seen:
                continue
            try:
                row = verification_job(record, method)
            except Exception:
                b.append(OUT / 'failures.jsonl', dict(key=key, phase='verification', traceback=traceback.format_exc()))
                raise
            row.update(key=key, repeat=repeat)
            b.append(target, row); seen.add(key)
            print('verification', len(seen), '/', len(blocks)*2, key, flush=True)


def representations():
    frozen = b.read(b.OUT / 'budget-specific-freeze.json')
    tasks = b.read(ROOT / 'data/active/main/public/tasks.json')
    representatives = {}
    for task in tasks:
        representatives.setdefault(core_structure_key(task), task)
    entries = []
    for key, value in frozen['policies'].items():
        if value['initial_verdict'] != 'defer':
            continue
        raw = compile_contract(representatives[value['structure']], costs=frozen['costs'], compress=False)
        compressed = raw.compressed()
        members = tuple(sorted(i for j in value['initial_states'] for i in compressed.members[j]))
        entries.append(dict(key=key, family='core', raw=raw, compressed=compressed,
            raw_states=members, states=tuple(value['initial_states']), done=tuple(value['initial_done']),
            grids={metric: value['objectives'][metric]['budgets'] for metric in ('unit', 'cost')}))
    for family in ('sapporo', 'lowpass'):
        record = next(r for r in d.records('fit') if r['family'] == family)
        _, raw = context_model(record, compress=False)
        compressed = raw.compressed()
        entries.append(dict(key=family, family=family, raw=raw, compressed=compressed,
            raw_states=raw.initial, states=compressed.initial, done=(),
            grids={'unit': list(range(9)), 'cost': [i * sum(a.cost for a in raw.actions)/8 for i in range(9)]}))
    return entries


def policy_summary(model, states, done, budget, unit, method):
    planner = Planner(model)
    reach = BudgetReachability(model, unit)
    def choose(s, acquired, remaining):
        if method != 'EC2':
            return planner.choose(s, acquired, budget=remaining, unit=unit)
        if not reach.possible(s, acquired, remaining):
            return None
        return greedy(model, s, acquired, 'EC2', budget=remaining, unit=unit)
    @lru_cache(None)
    def visit(s, acquired, remaining):
        verdict = model.verdict(s)
        if verdict != 'defer':
            return (float(verdict in ('accept', 'reject')), 0., 0.)
        action = choose(s, acquired, remaining)
        if action is None:
            return (0., 0., 0.)
        cost = model.incremental_cost(action, acquired)
        charge = 1. if unit else cost
        assert charge <= remaining + 1e-12
        nxt = tuple(sorted((*acquired, action)))
        children = [(p, visit(sub, nxt, round(remaining-charge, 12))) for _, sub, p in model.branches(s, action)]
        return (sum(p*v[0] for p,v in children), 1+sum(p*v[1] for p,v in children), cost+sum(p*v[2] for p,v in children))
    try:
        started = time.perf_counter()
        first = choose(states, done, budget)
        initial_s = time.perf_counter() - started
        initial_states = planner.state_count
        coverage, actions, spending = visit(states, done, float(budget))
        assert not planner.fallback
        return dict(first=first, planning_s=initial_s, visited_states=initial_states,
                    coverage=coverage, expected_actions=actions, expected_spending=spending,
                    semantic_states=len(model.worlds), compatible_states=len(states))
    finally:
        planner.close(); reach.close()


def representation_jobs(pilot=False):
    entries = representations()
    if pilot:
        entries = [entries[0], entries[-1]]
    blocks = [(entry, metric, index, budget, repeat) for entry in entries
              for metric, grid in entry['grids'].items() for index, budget in enumerate(grid)
              for repeat in range(1 if pilot else 3)]
    rng = random.Random(SEED); rng.shuffle(blocks)
    target = OUT / ('representation-pilot.jsonl' if pilot else 'representation-jobs.jsonl')
    seen = {r['key'] for r in b.rows(target)}
    for entry, metric, index, budget, repeat in blocks:
        methods = ['raw_exact', 'compressed_exact', 'EC2']; rng.shuffle(methods)
        for method in methods:
            key = f'{entry["key"]}|{metric}|{index}|{repeat}|{method}'
            if key in seen: continue
            raw = method == 'raw_exact'
            result = policy_summary(entry['raw' if raw else 'compressed'],
                entry['raw_states' if raw else 'states'], entry['done'], budget, metric == 'unit', method)
            result.update(key=key, context=entry['key'], family=entry['family'], metric=metric,
                          budget_index=index, budget=budget, repeat=repeat, method=method)
            b.append(target, result); seen.add(key)
            if len(seen) % 100 == 0: print('representation', len(seen), '/', len(blocks)*3, flush=True)
    print('representation complete', len(seen), flush=True)


def failure_controls():
    records = b.read(OUT / 'cases.json')['cases']
    rows = []
    for family in ('sapporo', 'lowpass'):
        record = next(r for r in records if r['family'] == family and r['variant'] == 'valid')
        module, case = b.module_of(record), b.case_of(record)
        cls = b.lowpass.LowpassContext if family == 'lowpass' else b.ext.Context
        original_get = cls.get
        def failed_read(self, name, **kwargs):
            if not kwargs.get('source', False):
                raise OSError('injected_persistent_read_failure')
            return original_get(self, name, **kwargs)
        def failed_check(self, action):
            raise ArithmeticError('injected_checker_failure')
        for fault in ('read', 'checker'):
            hook = patch.object(cls, 'get', failed_read) if fault == 'read' else patch.object(cls, '_' + family, failed_check)
            released = []
            try:
                with hook:
                    audit, context = module.audit(case, 'full_audit', budget=8, return_context=True)
                    if audit['decision'] == 'accept': released.append(module.consume(case, context))
            except (OSError, ArithmeticError) as exc:
                rows.append(dict(family=family, fault=fault, status='failed', error=repr(exc),
                                 consumed=len(released), released=False))
            else: raise AssertionError('injected exception did not terminate audit')
        assert not released
    # Inject a nonzero command result at the actual native-recipe command boundary.
    record = next(r for r in records if r['family'] == 'sapporo' and r['variant'] == 'binding')
    destination = OUT / 'fault-native'
    with patch.object(external_replay.subprocess, 'run', side_effect=lambda command, **kw: subprocess.CompletedProcess(command, 7)):
        try:
            b.one_job(record, 'cold', 'full_audit', {'calibration': {'costs': {}}, 'static': {'order': []}}, None, destination)
        except RuntimeError as exc:
            receipt = b.read(destination / 'invocation.json')
            assert receipt['steps'][-1]['exit_code'] == 7
            rows.append(dict(family='sapporo', fault='native_exit_7', status='failed', error=repr(exc),
                             consumed=0, released=False, receipt=receipt, injection='subprocess return code'))
        else: raise AssertionError('nonzero native result was not propagated')
    task = deepcopy(b.read(ROOT / 'data/active/main/public/tasks.json')[0]); task['initial'] = []
    for error in (OSError('injected_read_failure'), ArithmeticError('injected_checker_failure')):
        with patch.object(Executor, 'execute', side_effect=error):
            result = run_episode(ROOT / 'data/active/main', task, budget=8)
        assert result['decision'] == 'defer' and result['error']
        rows.append(dict(family='core', fault=type(error).__name__, status='defer', released=False,
                         consumed=0, result=result))
    b.write(OUT / 'failure-controls.json', dict(rows=rows, all_no_release=all(not r['released'] for r in rows)))
    print('failure controls', len(rows), 'no releases', flush=True)


def integrity():
    previous = b.read(OUT / 'frozen-inputs.json')
    current = d.inventory()
    assert previous == current
    b.write(OUT / 'integrity.json', dict(unchanged=True, files=len(previous)))


def acquired_state_example():
    """Executable counterexample to retaining compatible worlds alone."""
    model = Model(((0,), (1,)), (False, True),
        (Action('read', 'read', 'read', resources=('f',), cost=0.),
         Action('check', 'check', 'check', ('read',), ('f',), cost=.25)),
        {'read': ('loaded','loaded'), 'check': (False,True)}, (.5,.5), {'f':2.})
    state = model.observe(model.initial, 'read', 'loaded')
    assert state == model.initial
    values=[]
    for done in ((), ('read',)):
        planner=Planner(model)
        try:
            choice=planner.choose(state,done,mode='economic',rerun=2.,certificate=.1)
            cost=planner._economic(tuple(state),tuple(done),2.,0.,.1,0.,'CAV-Plan',())[0]
            values.append(dict(done=done,choice=choice,expected_remaining_cost=cost))
        finally: planner.close()
    assert values[0]['choice']=='rerun' and values[1]['choice']=='check'
    assert abs(values[1]['expected_remaining_cost']-1.35)<1e-12
    b.write(OUT/'acquired-state-example.json',dict(scope='analytic two-state example, arbitrary cost units',
        unchanged_compatible_states=True,read_cost=2.,check_cost=.25,replay_cost=.1,native_cost=2.,
        prior_valid=.5,results=values))


if __name__ == '__main__':
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'pilot', 'verify', 'representation-pilot', 'representation', 'failures', 'state-example', 'integrity'])
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args(); OUT = args.output_dir.resolve()
    with b.prevent_idle_sleep(), threadpool_limits(limits=1):
        if args.phase == 'prepare': prepare()
        elif args.phase == 'pilot': verify_jobs(True)
        elif args.phase == 'verify': verify_jobs()
        elif args.phase == 'representation-pilot': representation_jobs(True)
        elif args.phase == 'representation': representation_jobs()
        elif args.phase == 'failures': failure_controls()
        elif args.phase == 'state-example': acquired_state_example()
        else: integrity()
