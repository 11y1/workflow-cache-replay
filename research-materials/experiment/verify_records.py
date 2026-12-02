"""Verify the frozen interventions, registered Nextflow task identities, batch order and archived delivery lineage."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile

import numpy as np


ROOT = Path(__file__).resolve().parent
ALLOWED_ROUTES = dict(native={'native'}, consume={'consume'}, assertion={'assertion', 'native'},
                      audit={'reuse', 'native'}, fixed={'reuse', 'native'}, adaptive={'reuse', 'native'})


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tasks(root, row):
    with (root / row['trace_file']).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def task_index(trace, process):
    selected = [t for t in trace if t['name'].startswith(process + ' (')]
    index = {t['name'][len(process) + 2:-1]: t for t in selected}
    assert len(index) == len(selected), 'duplicate task identity'
    return index


def bundle(path):
    with tarfile.open(path) as archive:
        return tuple(archive.extractfile(n).read() for n in ('invocation.json', 'filtered.npy'))


def consumer_concurrency(log_path, keys):
    outstanding, submitted, completed = set(), [], []
    peak = 0
    log = log_path.read_text(encoding='utf-8')
    assert 'N E X T F L O W  ~  version 25.10.2' in log
    for line in log.splitlines():
        start = re.search(r'Submitted process > CONSUME \((case\d+)\)', line)
        finish = re.search(r'Task completed > TaskHandler\[.*?name: CONSUME \((case\d+)\); status: COMPLETED;', line)
        if start:
            key = start[1]
            outstanding.add(key)
            submitted.append(key)
            peak = max(peak, len(outstanding))
        elif finish:
            key = finish[1]
            outstanding.remove(key)
            completed.append(key)
    assert not outstanding and Counter(submitted) == Counter(keys) == Counter(completed)
    return peak


def verify(root):
    design = read(root / 'design.json')
    keys = set(design['inputs'])
    assert len(keys) == 12
    for key in keys:
        source = ROOT / 'inputs' / (key + '.tar')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == design['inputs'][key]['sha256']
        with tarfile.open(source) as archive:
            row = json.load(archive.extractfile('request.json'))
            assert row['entity'] == design['inputs'][key]['entity']
            for name, digest in row['request']['inputs'].items():
                assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest

    sessions, reference = {}, {}
    for registration in sorted((root / 'registrations').glob('*.json')):
        row = read(registration)
        variant = row['variant']
        producers = task_index(tasks(root, row), 'PRODUCE')
        assert set(producers) == keys and all(t['status'] == 'COMPLETED' for t in producers.values())
        assert set(row['registered_files']) == keys
        objects = {k: bundle(root / path) for k, path in row['registered_files'].items()}
        if variant in reference:
            assert objects == reference[variant], 'registration contents changed after restart'
        reference[variant] = objects
        sessions[row['session_uuid']] = (variant, producers)
    assert set(reference) == {'valid', 'binding', 'numerical'}
    for key in keys:
        original_manifest, original_array = reference['valid'][key]
        changed_manifest, binding_array = reference['binding'][key]
        numeric_manifest, changed_array = reference['numerical'][key]
        expected = json.loads(original_manifest)
        expected['parameters']['cutoff'] += 1
        assert json.loads(changed_manifest) == expected and binding_array == original_array
        assert numeric_manifest == original_manifest
        expected_array = np.load(BytesIO(original_array), allow_pickle=False)
        expected_array[0] += 1
        measured_array = np.load(BytesIO(changed_array), allow_pickle=False)
        assert expected_array.dtype == measured_array.dtype and np.array_equal(measured_array, expected_array)

    expected_batches = [(b['variant'], b['repeat'], m) for b in design['schedule'] for m in b['modes']]
    assert len(expected_batches) == 90 and len(set(expected_batches)) == 90
    available = list((root / 'batches').glob('*.json'))
    assert {p.stem for p in available} == {f'{v}_{r}_{m}' for v, r, m in expected_batches}
    total_hits, total_consumers, sessions_used = 0, 0, set()
    publisher_byte_matches, routes = Counter(), Counter()
    issues = []
    actual_history = [line.split('\t') for line in (root / 'nextflow-history.tsv').read_text(encoding='utf-8').splitlines()]
    history_by_name = {line[2]: line for line in actual_history}
    selected_names = []
    previous_end = None
    gaps = []
    utc_reversals = 0
    highest_concurrency = 0
    for variant, repeat, mode in expected_batches:
        batch = read(root / 'batches' / f'{variant}_{repeat}_{mode}.json')
        assert (batch['variant'], batch['repeat'], batch['mode']) == (variant, repeat, mode)
        assert batch['wall_s'] >= batch['engine_s'] > 0
        start = datetime.fromisoformat(batch['started_utc'])
        end = datetime.fromisoformat(batch['finished_utc'])
        if previous_end is not None and start < previous_end:
            utc_reversals += 1
        gaps.append(abs((end - start).total_seconds() - batch['wall_s']))
        previous_end = end
        command = batch['command']
        name = command[command.index('-name') + 1]
        selected_names.append(name)
        assert history_by_name[name][3] == 'OK'
        assert command[command.index('--mode') + 1] == mode
        assert command[command.index('--variant') + 1] == variant
        trace = tasks(root, batch)
        producers, consumers = task_index(trace, 'PRODUCE'), task_index(trace, 'CONSUME')
        assert set(consumers) == keys and all(t['status'] == 'COMPLETED' for t in consumers.values())
        highest_concurrency = max(highest_concurrency, consumer_concurrency(
            (root / batch['trace_file']).with_name('nextflow.log'), keys))
        total_consumers += len(consumers)
        if mode == 'native':
            assert not producers and '-resume' not in command and batch['cache_hits'] == 0
        else:
            session = command[command.index('-resume') + 1]
            registered_variant, original = sessions[session]
            sessions_used.add(session)
            assert registered_variant == variant and set(producers) == keys and batch['cache_hits'] == len(keys)
            assert history_by_name[name][5] == session
            for key, producer in producers.items():
                assert producer['status'] == 'CACHED'
                assert (producer['hash'], producer['workdir']) == (original[key]['hash'], original[key]['workdir'])
            total_hits += len(producers)
        assert len(batch['receipts']) == len(keys) and {r['key'] for r in batch['receipts']} == keys
        for delivery in batch['receipts']:
            key, route = delivery['key'], delivery['route']
            receipt = read(root / delivery['receipt_file'])
            assert receipt['entity'] == delivery['entity'] == design['inputs'][key]['entity']
            assert receipt['input_key'] == key and receipt['mode'] == mode and receipt['path'] == route
            if route not in ALLOWED_ROUTES[mode]:
                issues.append(dict(batch=name, key=key, route=route, issue='route outside policy'))
            paths = ('invocation_file', 'array_file')
            delivered = tuple((root / delivery[field]).read_bytes() for field in paths)
            comparison = reference['valid' if route == 'native' else variant][key]
            publisher_byte_matches[route] += int(delivered == comparison)
            if route != 'native' and delivered != comparison:
                issues.append(dict(batch=name, key=key, route=route, issue='delivered bytes differ from registered object'))
            routes[route] += 1
    selected = set(selected_names)
    assert [line[2] for line in actual_history if line[2] in selected] == selected_names, 'engine call order differs from schedule'
    assert highest_concurrency == 1, 'consumer submission/completion records overlap'
    return dict(formal_batches=len(expected_batches), distinct_sources=len(keys),
                verified_source_hashes_and_interventions=len(keys),
                registered_sessions=len(sessions), used_sessions=len(sessions_used),
                fresh_consumers=total_consumers, verified_cached_producer_identities=total_hits,
                deliveries_by_route=dict(routes), archived_deliveries_matching_route_bytes=dict(publisher_byte_matches),
                route_or_cached_content_issues=issues, native_byte_identity='descriptive comparison. Native deliveries are scored against the scientific contract.',
                maximum_utc_vs_monotonic_difference_s=max(gaps), utc_order_reversals=utc_reversals,
                completed_engine_calls_in_declared_serial_order=True,
                peak_outstanding_consumers_in_engine_logs=highest_concurrency, elapsed_source='time.perf_counter')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal', type=Path, default=ROOT / 'runs/formal')
    args = parser.parse_args()
    result = verify(args.formal)
    output = json.dumps(result, indent=2) + '\n'
    (args.formal / 'integrity.json').write_text(output, encoding='utf-8')
    print(output, end='')
    if result['route_or_cached_content_issues']:
        raise SystemExit(1)
