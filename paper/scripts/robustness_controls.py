"""Independent contract perturbations and certificate lifecycle controls.

Writes new records only. Historical candidates and frozen requests are never edited.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(Path(__file__).parent)]
from sciready_cf.active import lowpass
from sciready_cf.active.external_workflows import Case
import nftest_contract_assertions as independent

OUT = Path(os.environ.get('FGCS_RUN_DIR', ROOT / 'runs/active/fgcs-mainstream-robustness-20261112'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def relocate(path):
    raw = str(path).replace('\\', '/')
    for tree in ('data', 'runs'):
        if '/' + tree + '/' in raw:
            return ROOT / tree / raw.split('/' + tree + '/', 1)[1]
    return ROOT / path


def records():
    source = ROOT / 'runs/active/fgcs-paper-ready-20261024/cases.json'
    result = []
    for original in json.loads(source.read_text())['cases']:
        if (original['family'], original['partition'], original['variant']) == ('lowpass', 'evaluate', 'fft_single'):
            row = deepcopy(original)
            row['sources'] = str(relocate(row['sources']))
            row['bundle'] = str(relocate(row['bundle']))
            result.append(row)
    assert len(result) == 12
    return result


def case(row):
    return Case('lowpass', Path(row['bundle']), Path(row['sources']), row['request'])


def clone(row, dest):
    result = deepcopy(row)
    shutil.copytree(row['bundle'], dest)
    result['bundle'] = str(dest)
    return result


def replay(row, observations, decision='accept'):
    try:
        value = lowpass.verify(case(row), observations, decision)
        return dict(valid=value['valid'], decision=value['decision'])
    except (ValueError, KeyError) as exc:
        return dict(valid=False, error=str(exc))


def noise(pilot=False):
    selected = records()[:1] if pilot else records()
    dest = OUT / ('noise-pilot' if pilot else 'noise')
    dest.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    rows = []
    for r in selected:
        signal = np.concatenate([np.load(Path(r['sources']) / n) for n in r['request']['signal_files']])
        reference = np.convolve(signal, np.load(Path(r['sources']) / r['request']['window_file']))
        scale = max(1., float(np.max(np.abs(reference))))
        for precision in ('single', 'double'):
            for amplitude in (0., .5, .99, 1.01, 2.):
                folder = dest / r['entity'] / f'{precision}-{amplitude}'
                modified = clone(r, folder)
                manifest_path = folder / 'invocation.json'
                manifest = json.loads(manifest_path.read_text())
                manifest.update(method='pointwise', precision=precision)
                manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
                values = reference.astype(np.complex64 if precision == 'single' else np.complex128)
                values[np.argmax(np.abs(reference))] += amplitude * r['request']['tolerances'][precision] * scale
                np.save(folder / r['request']['output'], values)
                original = independent.inspect(modified)
                for factor in (.1, 1., 10.):
                    declared = deepcopy(modified)
                    # Both thresholds change together, preserving their ordering.
                    declared['request']['tolerances'] = {k: v * factor for k, v in r['request']['tolerances'].items()}
                    truth = independent.inspect(declared)
                    audit = lowpass.audit(case(declared), 'full_audit', budget=7)
                    assert audit['decision'] == truth['decision']
                    assert audit['certificate']['valid']
                    rows.append(dict(entity=r['entity'], precision=precision, amplitude=amplitude,
                        tolerance_factor=factor, original_decision=original['decision'],
                        declared_decision=truth['decision'], policy_decision=audit['decision'],
                        certificate_valid=True, residual=original['details']['maximum_residual'],
                        original_threshold=original['details']['allowed_residual'],
                        declared_threshold=truth['details']['allowed_residual'],
                        audit_s=audit['wall_s'], replay_s=audit['certificate']['wall_s']))
        print('noise', r['entity'], len(rows), flush=True)
    write(dest / 'results.json', dict(rows=rows, elapsed_s=time.perf_counter()-started,
        design='12 frozen inputs x 2 precisions x 5 residual amplitudes x 3 tolerance factors',
        truth='independent direct-convolution assertions; original and declared contracts reported separately'))


def lifecycle():
    dest = OUT / 'lifecycle'
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for r in records():
        fresh = clone(r, dest / r['entity'])
        audit, context = lowpass.audit(case(fresh), 'full_audit', budget=7, return_context=True)
        assert audit['decision'] == 'accept'
        evidence = audit['observations']
        corrupt = {}
        altered = deepcopy(evidence)
        observed = next(e for e in altered if e['action'] == 'numeric')
        observed['outcome'] = 'bad'
        corrupt['changed_outcome'] = replay(fresh, altered)
        altered = deepcopy(evidence)
        observed = next(e for e in altered if e['files'])
        # Actual format is a locator-to-digest mapping.
        locator = next(iter(observed['files']))
        observed['files'][locator] = '0' * 64
        corrupt['changed_digest'] = replay(fresh, altered)
        corrupt['omitted_numeric'] = replay(fresh, [e for e in evidence if e['action'] != 'numeric'])
        corrupt['duplicate_action'] = replay(fresh, evidence + evidence[:1])
        for value in corrupt.values():
            assert not value['valid']
        before = lowpass.consume(case(fresh), context)['value']
        output = Path(fresh['bundle']) / r['request']['output']
        values = np.load(output)
        values[0] += 1.
        np.save(output, values)
        old_after_change = replay(fresh, evidence)
        assert not old_after_change['valid']
        reread = lowpass.audit(case(fresh), 'full_audit', budget=7)
        assert reread['decision'] == independent.inspect(fresh)['decision'] == 'reject'
        bound = lowpass.consume(case(fresh), context)['value']
        reopened = lowpass.consume(case(fresh))['value']
        assert bound == before and reopened != before
        # Restore only this disposable copy to prepare an independent annotation control.
        shutil.copyfile(Path(r['bundle']) / r['request']['output'], output)
        manifest_path = Path(fresh['bundle']) / 'invocation.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['environment_note'] = 'declared-drift-control'
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        environment_old = replay(fresh, evidence)
        environment_fresh = lowpass.audit(case(fresh), 'full_audit', budget=7)
        assert not environment_old['valid'] and environment_fresh['decision'] == 'accept'
        rows.append(dict(entity=r['entity'], corruption=corrupt, output_changed_old=old_after_change,
            output_changed_fresh=reread['decision'], annotation_changed_old=environment_old,
            annotation_changed_fresh=environment_fresh['decision'],
            consumed_bound_snapshot=bound == before, unbound_reopen_changed=reopened != before,
            environment_scope='Annotation change only; no runtime environment execution was varied.'))
        print('lifecycle', r['entity'], flush=True)
    write(dest / 'results.json', dict(rows=rows, unsigned_evidence=True,
        trust='Caller supplies the authoritative contract and trusted checker; issuer identity is not authenticated.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['noise-pilot', 'noise', 'lifecycle'])
    args = parser.parse_args()
    if args.command == 'lifecycle':
        lifecycle()
    else:
        noise(args.command == 'noise-pilot')
