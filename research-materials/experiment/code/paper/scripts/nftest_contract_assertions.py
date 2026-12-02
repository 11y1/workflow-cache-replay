"""Independent file assertions for nf-test; deliberately imports no CAV code."""
import gzip
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RECIPE = {'trimmomatic': '0.38', 'fastqc': '0.11.9', 'threads': 2,
          'trim': ['ILLUMINACLIP:TruSeq2-PE.fa:2:40:15', 'LEADING:20', 'TRAILING:20',
                   'SLIDINGWINDOW:4:15', 'MINLEN:36']}


def fastq(path):
    opener = gzip.open if path.suffix == '.gz' else open
    records = []
    with opener(path, 'rb') as stream:
        while header := stream.readline():
            sequence, separator, quality = (stream.readline().rstrip(b'\r\n') for _ in range(3))
            if not header.startswith(b'@') or not separator.startswith(b'+') or len(sequence) != len(quality):
                raise ValueError('malformed FASTQ record')
            identifier = header[1:].split()[0]
            if identifier[-2:] in (b'/1', b'/2'):
                identifier = identifier[:-2]
            records.append((identifier, sequence, quality))
    return records


class Cells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside, self.current, self.values = False, '', []

    def handle_starttag(self, tag, attrs):
        if tag == 'td':
            self.inside, self.current = True, ''

    def handle_data(self, value):
        if self.inside:
            self.current += value

    def handle_endtag(self, tag):
        if tag == 'td' and self.inside:
            self.values.append(self.current.strip())
            self.inside = False


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect(row, *, stop_on_violation=False):
    bundle, sources, request = ROOT / row['bundle'], ROOT / row['sources'], row['request']
    clauses, details, errors = {}, {}, {}

    def clause(name, fn):
        try:
            clauses[name] = 'satisfied' if bool(fn()) else 'violated'
        except FileNotFoundError:
            clauses[name] = 'unavailable'
            errors[name] = 'missing evidence'
        except (ValueError, KeyError, IndexError, TypeError, EOFError) as exc:
            clauses[name] = 'violated'
            errors[name] = type(exc).__name__

    def manifest():
        return json.loads((bundle / 'invocation.json').read_text())

    if row['family'] == 'sapporo':
        def binding():
            record = manifest()
            return (record['recipe'] == RECIPE and record['inputs'] == request['inputs']
                    and [s['step'] for s in record['steps']] == ['qc1', 'trimming', 'qc2']
                    and all(s['exit_code'] == 0 for s in record['steps']))

        source_reads, candidate_reads = {}, {}

        def original(name):
            if name not in source_reads:
                source_reads[name] = fastq(sources / name)
            return source_reads[name]

        def retained(part):
            if part not in candidate_reads:
                candidate_reads[part] = fastq(bundle / request['outputs'][part])
            return candidate_reads[part]

        def inputs():
            identifiers = [[r[0] for r in original(n)] for n in request['inputs']]
            return (bool(identifiers[0]) and identifiers[0] == identifiers[1]
                    and len(set(identifiers[0])) == len(identifiers[0])
                    and all(sha(sources / n) == digest for n, digest in request['inputs'].items()))

        def structure():
            for part in ('1P', '1U', '2P', '2U'):
                records = retained(part)
                if len({r[0] for r in records}) != len(records):
                    return False
                if any(len(seq) < 36 or any(q < 33 or q > 126 for q in qual) for _, seq, qual in records):
                    return False
            left, right = retained('1P'), retained('2P')
            details['paired_counts'] = [len(left), len(right)]
            return bool(left) and [r[0] for r in left] == [r[0] for r in right]

        def lineage():
            for mate, name in enumerate(request['inputs'], 1):
                originals = {identifier: (sequence, quality) for identifier, sequence, quality in original(name)}
                kept = retained(f'{mate}P') + retained(f'{mate}U')
                if len({r[0] for r in kept}) != len(kept):
                    return False
                for identifier, sequence, quality in kept:
                    if identifier not in originals:
                        return False
                    sequence0, quality0 = originals[identifier]
                    if not any(sequence0[offset:offset+len(sequence)] == sequence
                               and quality0[offset:offset+len(sequence)] == quality
                               for offset in range(len(sequence0)-len(sequence)+1)):
                        return False
            return True

        def qc():
            totals = []
            for name, report in zip(request['inputs'], request['qc_reports']):
                cells = Cells()
                cells.feed((bundle / report).read_text())
                total = int(cells.values[cells.values.index('Total Sequences') + 1])
                filename = cells.values[cells.values.index('Filename') + 1]
                totals.append(total)
                if total != len(original(name)) or filename != Path(name).name:
                    return False
            details['qc_counts'] = totals
            return True

        for name, fn in [('request_binding', binding), ('input_identity', inputs),
                         ('structure', structure), ('retained_lineage', lineage), ('input_qc', qc)]:
            clause(name, fn)
            if stop_on_violation and clauses[name] == 'violated':
                break
    else:
        arrays = {}

        def array(name, source=True):
            key = (source, name)
            if key not in arrays:
                value = np.load((sources if source else bundle) / name, allow_pickle=False)
                if value.ndim != 1 or value.dtype.kind not in 'fc' or not np.isfinite(value).all():
                    raise ValueError('invalid numerical array')
                arrays[key] = value
            return arrays[key]

        def signal_window():
            return (np.concatenate([array(n) for n in request['signal_files']]), array(request['window_file']))

        def binding():
            record = manifest()
            return (record['method'] in ('pointwise', 'fft') and record['precision'] in ('double', 'single')
                    and record['parameters'] == request['parameters'] and record['inputs'] == request['inputs'])

        def inputs():
            signal, window = signal_window()
            return (len(signal) == request['parameters']['length']
                    and len(window) == request['parameters']['window_length']
                    and all(sha(sources / n) == digest for n, digest in request['inputs'].items()))

        def structure():
            record = manifest()
            full = request['parameters']['length'] + request['parameters']['window_length'] - 1
            length = full if record['method'] == 'pointwise' else 2 ** (full - 1).bit_length() - 1
            return len(array(request['output'], False)) == length

        def numerical():
            signal, window = signal_window()
            reference = np.convolve(signal, window, mode='full')
            values = array(request['output'], False)
            if len(values) < len(reference):
                return False
            residual = max(float(np.max(np.abs(values[:len(reference)] - reference))),
                           float(np.max(np.abs(values[len(reference):]))) if len(values) > len(reference) else 0.)
            tolerance = request['tolerances'][manifest()['precision']] * max(1., float(np.max(np.abs(reference))))
            details.update(maximum_residual=residual, allowed_residual=tolerance)
            return residual <= tolerance

        for name, fn in [('request_binding', binding), ('input_identity', inputs),
                         ('structure', structure), ('numerical_tolerance', numerical)]:
            clause(name, fn)
            if stop_on_violation and clauses[name] == 'violated':
                break
    decision = ('reject' if 'violated' in clauses.values() else
                'defer' if 'unavailable' in clauses.values() else 'accept')
    return dict(id=row['id'], family=row['family'], variant=row['variant'], entity=row['entity'],
                clauses=clauses, decision=decision, details=details, errors=errors,
                certificate_mechanism='not applicable')


if __name__ == '__main__':
    manifest_path = Path(sys.argv[1])
    data = json.loads(manifest_path.read_text())
    print(json.dumps([inspect(row) for row in data['cases']], allow_nan=False))
