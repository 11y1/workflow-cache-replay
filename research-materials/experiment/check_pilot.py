"""Check the new short-circuit option, missing-evidence route and registered interventions outside formal timing."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code/paper/scripts'))
import native_cache_worker as worker
from nftest_contract_assertions import inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'runs')
    args = parser.parse_args()
    pilot = args.output_root.resolve() / 'pilot'
    source = ROOT / 'inputs/case00.tar'
    records = {}
    for variant in ('valid', 'binding', 'numerical'):
        registration, = (pilot / 'registrations').glob(f'register_{variant}_*.json')
        meta = json.loads(registration.read_text())
        with tarfile.open(pilot / meta['registered_files']['case00']) as archive:
            records[variant] = (json.loads(worker.read_member(archive, 'invocation.json')),
                                worker.read_member(archive, 'filtered.npy'))
    assert records['valid'][1] == records['binding'][1]
    valid_invocation, raw = records['valid']
    bound = json.loads(json.dumps(valid_invocation))
    bound['parameters']['cutoff'] += 1
    assert bound == records['binding'][0] and valid_invocation == records['numerical'][0]
    values = np.load(BytesIO(raw), allow_pickle=False)
    values[0] += 1
    assert np.array_equal(values, np.load(BytesIO(records['numerical'][1]), allow_pickle=False))
    (ROOT / '.runtime').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as scratch:
        temporary = Path(scratch)
        row = worker.unpack_sources(source, temporary)
        bundle = temporary / 'bundle'
        bundle.mkdir()
        (bundle / 'invocation.json').write_text(json.dumps(bound))
        (bundle / 'filtered.npy').write_bytes(raw)
        observation = dict(row, id=row['entity'], variant=None, sources=str(temporary), bundle=str(bundle))
        full, early = inspect(observation), inspect(observation, stop_on_violation=True)
        assert full['decision'] == early['decision'] == 'reject'
        assert len(full['clauses']) == 4 and list(early['clauses']) == ['request_binding']
        # A registered fixture with no invocation has a complete native recomputation route.
        with tarfile.open(temporary / 'incomplete.tar', 'w') as archive:
            worker.add_bytes(archive, 'filtered.npy', raw)
        previous = Path.cwd()
        try:
            os.chdir(temporary)
            worker.consume(source, temporary / 'incomplete.tar', 'assertion', temporary / 'receipt.json')
        finally:
            os.chdir(previous)
        missing = json.loads((temporary / 'receipt.json').read_text())
        assert missing['assertion']['decision'] == 'defer' and missing['path'] == 'native'
        assert (temporary / missing['delivered_bundle'] / 'invocation.json').is_file()
        report = dict(input='case00', registration_interventions_verified=True,
                      binding_full=full['clauses'], binding_short_circuit=early['clauses'],
                      missing_invocation_assertions=missing['assertion']['clauses'],
                      missing_invocation_decision=missing['assertion']['decision'],
                      missing_invocation_delivery=missing['path'])
        (pilot / 'assertion_checks.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))


if __name__ == '__main__':
    main()
