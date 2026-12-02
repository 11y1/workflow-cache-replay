"""Create the registered fixture or run one consumer in its own Nextflow work directory."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
import engine_economic_worker as decision
from sciready_cf.active import lowpass
from sciready_cf.active.external_workflows import Case


def add_bytes(archive, name, data):
    entry = tarfile.TarInfo(name)
    entry.size = len(data)
    archive.addfile(entry, BytesIO(data))


def read_member(archive, name):
    member = archive.getmember(name)
    if not member.isfile() or Path(name).name != name:
        raise ValueError('expected a flat scientific file')
    return archive.extractfile(member).read()


def unpack_sources(path, folder):
    with tarfile.open(path) as archive:
        row = json.loads(read_member(archive, 'request.json'))
        for name in ['request.json', *row['request']['inputs']]:
            (folder / name).write_bytes(read_member(archive, name))
    return row


def unpack_candidate(path, folder):
    folder.mkdir()
    with tarfile.open(path) as archive:
        for name in ('invocation.json', 'filtered.npy'):
            if name in archive.getnames():
                (folder / name).write_bytes(read_member(archive, name))


def produce(source, variant, output):
    # Identical producer and interventions to the frozen native-engine fixture.
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
        folder = Path(temporary)
        row = unpack_sources(source, folder)
        bundle = folder / 'candidate'
        case = Case('lowpass', bundle, folder, row['request'])
        lowpass.rerun(case, bundle, method='fft', precision='single')
        if variant == 'binding':
            invocation = bundle / 'invocation.json'
            content = json.loads(invocation.read_text())
            content['parameters']['cutoff'] += 1
            invocation.write_text(json.dumps(content))
        elif variant == 'numerical':
            output_array = bundle / 'filtered.npy'
            values = np.load(output_array, allow_pickle=False)
            values[0] += 1
            np.save(output_array, values, allow_pickle=False)
        with tarfile.open(output, 'w') as archive:
            for name in ('invocation.json', 'filtered.npy'):
                add_bytes(archive, name, (bundle / name).read_bytes())


def consume(source, candidate, mode, output):
    # Retaining the task-local directories lets the post-timer archiver copy the
    # very files that lowpass.consume opened. Only the receipt is a Nextflow output.
    stage = Path.cwd() / 'stage'
    stage.mkdir()
    unpack_sources(source, stage)
    if mode != 'native':
        unpack_candidate(candidate, stage / 'candidate')
    record = decision.execute(stage / 'request.json', stage / 'candidate', stage,
                              stage / 'receipt.json', mode)
    record['input_key'] = Path(source).stem
    record['delivered_bundle'] = ('stage/receipt-native/candidate' if record['path'] == 'native'
                                  else 'stage/candidate')
    Path(output).write_text(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    producer = operations.add_parser('produce')
    producer.add_argument('source')
    producer.add_argument('variant', choices=['valid', 'binding', 'numerical'])
    producer.add_argument('output')
    consumer = operations.add_parser('consume')
    consumer.add_argument('source')
    consumer.add_argument('candidate')
    consumer.add_argument('mode', choices=['native','consume','assertion','audit','fixed','adaptive'])
    consumer.add_argument('output')
    arguments = vars(parser.parse_args())
    action = arguments.pop('operation')
    {'produce': produce, 'consume': consume}[action](**arguments)
