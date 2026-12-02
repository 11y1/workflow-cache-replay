"""Assign unique case IDs to previously frozen official nf-test snapshots.

nf-test requires a snapshot name to be used only once within a test. Several
candidates share one native reference, so their expected snapshot objects are
copied without recomputing fingerprints from candidate outputs.
"""
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/active/fgcs-comparators-20261110/nf-test'
SNAP = ROOT / 'paper/scripts/nf-test/contracts.nf.test.snap'


def main():
    if (OUT/'summary.json').exists():
        raise FileExistsError('Preserve evaluated snapshots; select a fresh --run-dir in a separate checkout.')
    snapshots = json.loads(SNAP.read_text(encoding='utf-8'))
    cases = json.loads((OUT/'cases.json').read_text(encoding='utf-8'))['cases']
    mapping = {}
    for row in cases:
        for scope, reference in [('native',row['entity']),('configuration',row['configuration_key'])]:
            alias = row['id'] + '/snapshot/' + scope
            assert reference in snapshots
            if alias in snapshots:
                assert snapshots[alias] == snapshots[reference]
            snapshots[alias] = deepcopy(snapshots[reference])
            mapping[alias] = reference
    assert len(mapping) == 220
    SNAP.write_text(json.dumps(snapshots,indent=4)+'\n',encoding='utf-8')
    (OUT/'snapshot-aliases.json').write_text(json.dumps(dict(mapping=mapping,
         source='official nf-test reference snapshot objects; candidate bytes are not read',
         frozen_sha256=hashlib.sha256(SNAP.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    print('Created',len(mapping),'aliases of',len(set(mapping.values())),'native reference snapshots')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.run_dir.resolve()
    main()
