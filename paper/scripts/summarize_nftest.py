"""Aggregate observed nf-test output comparisons and independent assertions."""
from collections import defaultdict
import argparse
import csv
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/active/fgcs-comparators-20261110/nf-test'
EXPORT = ROOT / 'paper/supplementary-data'


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def tsv(name, rows):
    EXPORT.mkdir(parents=True, exist_ok=True)
    with (EXPORT / name).open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def main():
    snapshot_file = ROOT/'paper/scripts/nf-test/contracts.nf.test.snap'
    assert hashlib.sha256(snapshot_file.read_bytes()).hexdigest() == read('snapshot-aliases.json')['frozen_sha256']
    content, snapshots = read('content-results.json'), read('snapshot-results.json')
    cases = {r['id']:r for r in read('cases.json')['cases']}
    images = {r['id']:r for r in snapshots}
    assert len(content) == len(images) == len(cases) == 110
    rows, clauses, groups = [], [], defaultdict(list)
    for r in content:
        assert r['decision'] == cases[r['id']]['expected_decision']
        snapshot = images[r['id']]
        case = cases[r['id']]
        def fingerprints(folder):
            return [hashlib.md5((ROOT/folder/name).read_bytes()).hexdigest() for name in case['snapshot_files']]
        actual = fingerprints(case['bundle'])
        assert snapshot['output_snapshot_match'] == (actual == fingerprints(case['reference_bundle']))
        assert snapshot['configuration_snapshot_match'] == (actual == fingerprints(case['configuration_reference']))
        row = dict(case_id=r['id'],family=r['family'],entity=r['entity'],variant=r['variant'],
                   single_reference_snapshot_match=snapshot['output_snapshot_match'],
                   configuration_snapshot_match=snapshot['configuration_snapshot_match'],
                   content_decision=r['decision'],expected_contract_decision=cases[r['id']]['expected_decision'],
                   certificate_replay='not applicable')
        rows.append(row)
        groups[r['family'],r['variant']].append(row)
        clauses.extend(dict(case_id=r['id'],family=r['family'],variant=r['variant'],
                            clause=c,outcome=value,error=r['errors'].get(c,'')) for c,value in r['clauses'].items())
    summary = []
    for (family,variant),group in sorted(groups.items()):
        summary.append(dict(family=family,variant=variant,cases=len(group),
            single_reference_matches=sum(r['single_reference_snapshot_match'] for r in group),
            configuration_matches=sum(r['configuration_snapshot_match'] for r in group),
            content_accept=sum(r['content_decision']=='accept' for r in group),
            content_reject=sum(r['content_decision']=='reject' for r in group),
            content_defer=sum(r['content_decision']=='defer' for r in group)))
    tsv('nf-test-cases.tsv', rows)
    tsv('nf-test-clauses.tsv', clauses)
    tsv('nf-test-summary.tsv', summary)
    result = dict(status='complete',main_cases=108,boundary_cases=2,content_decision_mismatches=0,
                  nftest_version='0.9.5',nextflow_version='25.10.2',
                  reference_updates_during_evaluation=False,groups=summary,
                  certificate_boundary=read('certificate-boundary.json'))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, default=OUT)
    parser.add_argument('--export-dir', type=Path, default=EXPORT)
    args = parser.parse_args()
    OUT, EXPORT = args.run_dir.resolve(), args.export_dir.resolve()
    main()
