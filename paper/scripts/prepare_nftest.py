"""Create relocated nf-test inputs and a copied omitted-pair boundary fixture."""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from sciready_cf.active import external_workflows as ext

OUT = ROOT / 'runs/active/fgcs-comparators-20261110/nf-test'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def relative(path):
    text = str(path).replace('\\', '/')
    return 'data/' + text.split('/data/', 1)[1]


def main():
    if (OUT / 'cases.json').exists():
        raise FileExistsError('Preserve the frozen manifest; choose a fresh --output-dir.')
    OUT.mkdir(parents=True, exist_ok=True)
    sapporo = [dict(row, family='sapporo') for row in read(ROOT / 'runs/active/fgcs-submission-core-20261024/sapporo-cases.json')['cases']
               if row['partition'] == 'evaluate']
    lowpass = [row for row in read(ROOT / 'runs/active/fgcs-paper-ready-20261024/cases.json')['cases']
               if row['partition'] == 'evaluate' and row['family'] == 'lowpass']
    assert len(sapporo) == 12 and len(lowpass) == 96
    cases = []
    for original in sapporo + lowpass:
        row = deepcopy(original)
        row['bundle'], row['sources'] = relative(row['bundle']), relative(row['sources'])
        row['reference_bundle'] = str(Path(row['bundle']).parent / ('clean' if row['family'] == 'sapporo' else 'pointwise_double')).replace('\\', '/')
        config = (row['variant'] if row['variant'] in ('pointwise_double','pointwise_single','fft_double','fft_single')
                  else 'fft_single') if row['family'] == 'lowpass' else 'clean'
        row['configuration_reference'] = str(Path(row['bundle']).parent / config).replace('\\', '/')
        row['configuration_key'] = row['entity'] + '/' + config
        row['snapshot_files'] = (list(row['request']['outputs'].values()) + row['request']['qc_reports']
                                 if row['family'] == 'sapporo' else [row['request']['output']])
        row['expected_decision'] = 'accept' if row['truth']['valid'] else 'reject'
        cases.append(row)
    original = next(row for row in cases if row['id'] == 'DRR018436/clean')
    original_case = ext.Case('sapporo', ROOT / original['bundle'], ROOT / original['sources'], original['request'])
    audit = ext.audit(original_case, 'full_audit')
    assert audit['decision'] == 'accept'
    before = ext.consume(original_case)['value']
    for variant in ('omitted_pair', 'missing_invocation'):
        row = deepcopy(original)
        folder = OUT / 'fixtures' / variant
        folder.mkdir(parents=True, exist_ok=True)
        for name in ['invocation.json', *row['snapshot_files']]:
            if name != 'invocation.json' or variant != 'missing_invocation':
                shutil.copyfile(original_case.bundle / name, folder / name)
        row.update(id='DRR018436/' + variant, variant=variant,
                   bundle=folder.relative_to(ROOT).as_posix(), expected_decision='accept' if variant == 'omitted_pair' else 'defer')
        if variant == 'omitted_pair':
            for part in ('1P', '2P'):
                target = folder / row['request']['outputs'][part]
                lines = target.read_bytes().splitlines(keepends=True)
                target.write_bytes(b''.join(lines[:-4]))
            changed = ext.Case('sapporo', folder, original_case.sources, original_case.request)
            try:
                stale_valid = ext.verify(changed, audit['observations'], 'accept')['valid']
            except ValueError as exc:
                assert str(exc) == 'external_certificate_mismatch'
                stale_valid = False
            fresh = ext.audit(changed, 'full_audit')
            assert not stale_valid and fresh['decision'] == 'accept' and fresh['certificate']['valid']
            after = ext.consume(changed)['value']
            for part in ('1P', '2P'):
                assert before['outputs'][part]['records'] == after['outputs'][part]['records'] + 1
            (OUT / 'certificate-boundary.json').write_text(json.dumps(dict(old_certificate_valid=stale_valid,
                new_decision=fresh['decision'], new_certificate_valid=fresh['certificate']['valid'],
                original_consumer=before, changed_consumer=after, nf_test_certificate='not applicable'), indent=2))
        cases.append(row)
    target = OUT / 'cases.json'
    target.write_text(json.dumps(dict(cases=cases, main_cases=108, boundary_cases=2,
        snapshot_scope='output files and QC reports only; reference bytes from the native frozen candidate',
        content_scope='independently implemented matching assertions; unavailable evidence remains unresolved'), indent=2))
    original_aliases = ROOT / 'runs/active/fgcs-comparators-20261110/nf-test/snapshot-aliases.json'
    if original_aliases.exists() and original_aliases.parent != OUT:
        shutil.copyfile(original_aliases, OUT / 'snapshot-aliases.json')
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=OUT)
    OUT = parser.parse_args().output_dir.resolve()
    OUT.relative_to(ROOT)
    main()
