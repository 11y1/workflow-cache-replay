"""Content/identity controls on disposable, separately registered engine results."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mainstream_controls as m
import nftest_contract_assertions as independent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('system', choices=['Nextflow', 'Pegasus'])
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    selected = [m.records()[i] for i in (0, 4, 6, 10)]
    if args.tag and not args.tag.replace('-', '').isalnum():
        raise ValueError('invalid_run_tag')
    dest = m.OUT/(args.system.lower()+'-functional'+('-'+args.tag if args.tag else ''))
    system = (m.Nextflow if args.system == 'Nextflow' else m.Pegasus)(dest, selected)
    registration = system.run('registration', 'native', False)
    assert registration['exit_code'] == 0 and len(registration['receipts']) == 4
    bundles = {}
    if args.system == 'Nextflow':
        for p in registration['bundles']:
            # The adjacent staged request identifies the task independent of scheduling order.
            request_file = next(Path(p).parent.glob('case*.json'))
            entity = json.loads(request_file.read_text())['entity']
            bundles[entity] = Path(p)
    else:
        bundles = {r['entity']: Path(system.registered[f'case{i:02d}/filtered.npy']['path']).parent for i, r in enumerate(selected)}
    original = {entity: np.load(folder/'filtered.npy').copy() for entity, folder in bundles.items()}
    for entity, values in original.items():
        snapshot = dest/'original-outputs'/entity
        snapshot.mkdir(parents=True, exist_ok=False)
        np.save(snapshot/'filtered.npy', values)
        (snapshot/'invocation.json').write_bytes((bundles[entity]/'invocation.json').read_bytes())
    results = []

    def observed(label, mode, *, refresh=False):
        checked = []
        for row in selected:
            r = deepcopy(row)
            r['bundle'] = str(bundles[row['entity']])
            checked.append(independent.inspect(r))
        kwargs = {'refresh_checksums': refresh} if args.system == 'Pegasus' else {}
        outcome = system.run(label, mode, True, **kwargs)
        results.append(dict(control=label, independent_candidates=checked, execution=outcome))
        m.write(dest/'functional-results.json', dict(system=args.system, rows=results,
            fixture='four representative frozen lowpass inputs; engine outputs copied/generated in this directory only'))
        print(args.system, label, outcome['exit_code'], len(outcome['receipts']), flush=True)
        return outcome, checked

    initial, checks = observed('unchanged', 'native')
    assert initial['exit_code'] == 0 and all(r['decision']=='accept' for r in checks)
    for entity, folder in bundles.items():
        values = original[entity].copy()
        values[0] += 1.
        np.save(folder/'filtered.npy', values)
    bad, checks = observed('changed_bytes_registered_digest', 'native')
    assert all(r['decision']=='reject' for r in checks)
    if args.system == 'Nextflow':
        assert bad['cached_producers'] == 4 and len(bad['receipts']) == 4
    else:
        # Preserve actual integrity behavior; failure is an expected successful detection.
        assert bad['exit_code'] != 0 and not bad['receipts'], bad
        fresh, _ = observed('changed_bytes_refreshed_digest', 'native', refresh=True)
        assert fresh['exit_code'] == 0 and len(fresh['receipts']) == 4
    repaired, _ = observed('changed_bytes_contract', 'contract', refresh=True)
    assert len(repaired['receipts']) == 4
    assert all(r['audit']['decision']=='reject' and 'recomputed' in r for r in repaired['receipts'])
    for row in selected:
        folder = bundles[row['entity']]
        signal = np.concatenate([np.load(Path(row['sources'])/n) for n in row['request']['signal_files']])
        ref = np.convolve(signal, np.load(Path(row['sources'])/row['request']['window_file']))
        values = original[row['entity']].copy()
        values[0] += .25*row['request']['tolerances']['single']*max(1., float(np.max(np.abs(ref))))
        np.save(folder/'filtered.npy', values)
    if args.system == 'Pegasus':
        benign_old, checks = observed('within_tolerance_registered_digest', 'native')
        assert benign_old['exit_code'] != 0 and all(r['decision']=='accept' for r in checks)
    accepted, checks = observed('within_tolerance_contract', 'contract', refresh=True)
    assert all(r['decision']=='accept' for r in checks)
    assert all(r['audit']['decision']=='accept' and 'recomputed' not in r for r in accepted['receipts'])
    if args.system == 'Nextflow':
        for path in (dest/'requests').glob('case*.json'):
            row = json.loads(path.read_text())
            row['cache_identity_probe'] = 1
            m.write(path, row)
        changed, _ = observed('changed_input_identity', 'native')
        assert changed['cached_producers'] == 0 and len(changed['receipts']) == 4
        pipeline = dest/'main.nf'
        content = pipeline.read_text()
        content = content.replace(' candidate producer.json --sources .', ' candidate producer.json --sources .\n    # changed task script identity')
        pipeline.write_text(content)
        changed, _ = observed('changed_script_identity', 'native')
        assert changed['cached_producers'] == 0 and len(changed['receipts']) == 4


if __name__ == '__main__':
    main()
