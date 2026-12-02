"""Executable, public-workflow contracts for the independent extension study.

Policies see a finite public action model. They cannot inspect a bundle, an
intervention identifier, or the independently computed reference verdict.
The acquisition context and the certificate verifier reopen actual files.
"""
from collections import OrderedDict
from dataclasses import dataclass
import gzip
import hashlib
from html.parser import HTMLParser
import io
from itertools import product
import json
from pathlib import Path
import re
import time
import zipfile
import zlib

from .model import Action, Model
from .planner import Planner, greedy


GALAXY_CONCAT = 'datasets/Concatenate_dataset_collection_(for_test_workflows)_on_data_5,_data_4,_and_data_3_7.txt'
GALAXY_HEAD = 'datasets/Select_first_on_data_7_8.txt'
TRIM_PARTS = ('1P', '1U', '2P', '2U')
RECIPE = {'trimmomatic': '0.38', 'fastqc': '0.11.9', 'threads': 2,
          'trim': ['ILLUMINACLIP:TruSeq2-PE.fa:2:40:15', 'LEADING:20', 'TRAILING:20',
                   'SLIDINGWINDOW:4:15', 'MINLEN:36']}

# An action is a physical read or a declared program check, with prerequisites
# derived from the files/parsed objects it actually uses. No action outcomes are
# filled from an offline outcome table at evaluation time.
SCHEMAS = {
    'galaxy': (
        ('metadata', ()), ('sources', ()), ('outputs', ()),
        ('binding', ('metadata',)), ('collection', ('metadata',)),
        ('source_identity', ('sources',)),
        ('concatenation', ('metadata', 'sources', 'outputs')),
        ('head', ('outputs',))),
    'sapporo': (
        ('metadata', ()), ('binding', ('metadata',)),
        ('inputs', ()), ('paired', ()), ('orphans', ()),
        ('lineage', ('inputs', 'paired', 'orphans')),
        ('qc', ('inputs',))),
    'pathology': (
        ('metadata', ()), ('workflow', ()),
        ('binding', ('metadata', 'workflow')), ('source_identity', ('metadata',)),
        ('parameters', ('metadata', 'workflow')),
        ('low', ('metadata',)), ('high', ('metadata',)), ('tumor', ('metadata',)))
}
READ_ACTIONS = {'metadata', 'sources', 'outputs', 'workflow'}


def integer_parameter(value):
    if type(value) is int: return value
    if isinstance(value,str) and re.fullmatch(r'[+-]?\d+',value): return int(value)
    raise ValueError('invalid_integer_parameter')


def make_model(family, *, costs=None, prior_valid=0.5):
    """Decision-balanced prior, frozen before extension evaluation.

The prior changes efficiency only. All Boolean assignments remain possible.
No empirical test truth or realized action outcome enters this constructor.
"""
    if not 0 < prior_valid < 1: raise ValueError('prior_must_have_full_support')
    schema = SCHEMAS[family]
    predicates = [name for name, _ in schema if name not in READ_ACTIONS]
    worlds = tuple(product((False, True), repeat=len(predicates)))
    labels = tuple(all(w) for w in worlds)
    weights = tuple(prior_valid if label else (1-prior_valid)/(len(worlds)-1) for label in labels)
    actions = tuple(Action(name, name, 'read' if name in READ_ACTIONS else 'check', parents,
                           cost=(costs or {}).get(name, 1.0)) for name, parents in schema)
    responses = {name: ('loaded',) * len(worlds) if name in READ_ACTIONS else
                 tuple(w[predicates.index(name)] for w in worlds) for name, _ in schema}
    return Model(worlds, labels, actions, responses, weights)


def fastq_records(raw, *, independent=False):
    """Strict parsing; the verifier uses a streaming implementation."""
    if independent:
        stream = io.BytesIO(raw)
        records = []
        while True:
            header = stream.readline()
            if not header: break
            seq, plus, qual = stream.readline(), stream.readline(), stream.readline()
            if not qual: raise ValueError('incomplete_fastq')
            fields = [x.rstrip(b'\r\n') for x in (header, seq, plus, qual)]
            if not fields[0].startswith(b'@') or not fields[2].startswith(b'+') or len(fields[1]) != len(fields[3]):
                raise ValueError('invalid_fastq')
            name = fields[0][1:].split()[0]
            name = name[:-2] if name.endswith((b'/1', b'/2')) else name
            records.append((name, fields[1], fields[3]))
        return records
    lines = raw.splitlines()
    if len(lines) % 4: raise ValueError('incomplete_fastq')
    result = []
    for i in range(0, len(lines), 4):
        head, seq, plus, qual = lines[i:i+4]
        if not head.startswith(b'@') or not plus.startswith(b'+') or len(seq) != len(qual):
            raise ValueError('invalid_fastq')
        name = re.sub(rb'/[12]$', b'', head[1:].split()[0])
        result.append((name, seq, qual))
    return result


class TableCells(HTMLParser):
    def __init__(self):
        super().__init__(); self.cells = []; self.current = None
    def handle_starttag(self, tag, attrs):
        if tag == 'td': self.current = []
    def handle_data(self, data):
        if self.current is not None: self.current.append(data)
    def handle_endtag(self, tag):
        if tag == 'td' and self.current is not None:
            self.cells.append(''.join(self.current)); self.current = None


@dataclass(frozen=True)
class Case:
    family: str
    bundle: Path
    sources: Path
    request: dict


def sapporo_case_from_record(data_dir, record, *, bundle=None):
    """Resolve archived Sapporo files under this copy of the accession tree."""
    sources = Path(data_dir) / record["accession"]
    return Case("sapporo", sources / record["variant"] if bundle is None else Path(bundle),
                sources, record["request"])


class Context:
    @property
    def schema(self):
        return SCHEMAS[self.case.family]

    def __init__(self, case, *, independent=False, memo_digests=True, fast_quality=True):
        self.case = case
        self.independent = independent
        self.cache = {}
        self.parsed = {}
        self.bytes_read = 0
        self.done = set()
        self.accesses = []
        self.memo_digests = memo_digests
        self.fast_quality = fast_quality
        self._digests = {}
        self.metrics = dict(access_s=0.0, read_s=0.0, parse_s=0.0, hash_s=0.0,
                            compute_s=0.0, hash_calls=0, hash_computations=0)

    def get(self, name, *, source=False):
        started = time.perf_counter()
        try:
            root = (self.case.sources if source else self.case.bundle).resolve()
            path = (root / name).resolve()
            if not path.is_relative_to(root): raise ValueError('public_path_escape')
            key = ('source:' if source else 'bundle:') + name
            self.accesses.append(key)
            if key not in self.cache:
                reading = time.perf_counter()
                try:
                    self.cache[key] = path.read_bytes()
                finally:
                    self.metrics['read_s'] += time.perf_counter() - reading
                self.bytes_read += len(self.cache[key])
            return self.cache[key]
        finally:
            self.metrics['access_s'] += time.perf_counter() - started

    def _json(self, raw):
        started = time.perf_counter()
        try:
            return json.loads(raw)
        finally:
            self.metrics['parse_s'] += time.perf_counter() - started

    def graph(self):
        if 'graph' not in self.parsed:
            self.parsed['graph'] = {x['@id']: x for x in self._json(self.get('ro-crate-metadata.json'))['@graph']}
        return self.parsed['graph']

    def reads(self, name, *, source=False, compressed=False):
        key = ('source:' if source else 'bundle:') + name
        if key not in self.parsed:
            raw = self.get(name, source=source)
            started = time.perf_counter()
            try:
                if compressed: raw = gzip.decompress(raw)
                self.parsed[key] = fastq_records(raw, independent=self.independent)
            finally:
                self.metrics['parse_s'] += time.perf_counter() - started
        return self.parsed[key]

    def _digest(self, raw, algorithm='sha256'):
        started = time.perf_counter()
        self.metrics['hash_calls'] += 1
        key = (algorithm, id(raw))
        try:
            if self.memo_digests and isinstance(raw, bytes) and key in self._digests:
                original, digest = self._digests[key]
                if original is raw:
                    return digest
            self.metrics['hash_computations'] += 1
            if self.independent:
                h = hashlib.new(algorithm)
                stream = io.BytesIO(raw)
                while chunk := stream.read(65536): h.update(chunk)
                digest = h.hexdigest()
            else:
                digest = hashlib.new(algorithm, raw).hexdigest()
            if self.memo_digests and isinstance(raw, bytes):
                # Strong reference prevents id reuse. Never shared across contexts.
                self._digests[key] = (raw, digest)
            return digest
        finally:
            self.metrics['hash_s'] += time.perf_counter() - started

    def _quality_valid(self, quality):
        if not self.fast_quality:
            return all(33 <= c <= 126 for c in quality)
        if self.independent:
            return not quality or (min(quality) >= 33 and max(quality) <= 126)
        return re.search(rb'[^\x21-\x7e]', quality) is None

    def _normalize_outcome(self, action, outcome):
        return bool(outcome)

    def _error_outcome(self, action):
        return 'loaded' if action in READ_ACTIONS else False

    def perform(self, action):
        prerequisites = dict(self.schema)[action]
        if not set(prerequisites) <= self.done: raise ValueError('unsatisfied_prerequisites')
        start, before = time.perf_counter(), self.bytes_read
        previous_metrics = dict(self.metrics)
        access_start = len(self.accesses)
        try:
            if action in READ_ACTIONS:
                self._read_action(action)
                outcome, detail = 'loaded', {}
            else:
                outcome, detail = getattr(self, '_' + self.case.family)(action)
                outcome = self._normalize_outcome(action, outcome)
        except (FileNotFoundError, IsADirectoryError, UnicodeError, json.JSONDecodeError,
                KeyError, IndexError, ValueError, zipfile.BadZipFile, gzip.BadGzipFile, EOFError, zlib.error) as exc:
            # An attempted read satisfies the execution prerequisite. Later
            # content checks report missing or malformed data in their alphabet.
            outcome = self._error_outcome(action)
            detail = {'data_error': type(exc).__name__}
        self.done.add(action)
        files = sorted(set(self.accesses[access_start:]))
        # Hashes bind the certificate to bytes actually acquired. Missing files
        # are explicit, so a later created file invalidates that observation.
        binding = {key: self._digest(self.cache[key]) if key in self.cache else None for key in files}
        elapsed = time.perf_counter() - start
        measured = sum(self.metrics[k] - previous_metrics[k] for k in ('access_s', 'parse_s', 'hash_s'))
        self.metrics['compute_s'] += max(0.0, elapsed - measured)
        return {'action': action, 'outcome': outcome, 'detail': detail,
                'files': binding, 'bytes': self.bytes_read-before,
                'wall_s': elapsed,
                'timings': {k: self.metrics[k] - previous_metrics[k] for k in self.metrics}}

    def _read_action(self, action):
        if action == 'metadata':
            self.get('invocation.json' if self.case.family == 'sapporo' else 'ro-crate-metadata.json')
        elif action == 'workflow': self.get('packed.cwl')
        elif action == 'sources':
            for name in self.case.request['inputs']: self.get(name, source=True)
        elif action == 'outputs':
            self.get(GALAXY_CONCAT); self.get(GALAXY_HEAD)

    def _galaxy(self, action):
        req = self.case.request
        if action == 'source_identity':
            return all(self._digest(self.get(n, source=True)) == h for n, h in req['inputs'].items()), {'files': len(req['inputs'])}
        if action == 'head':
            # Requested n and file locators are public task inputs. Checking
            # output bytes does not require acquiring an invocation record.
            raw = self.get(GALAXY_CONCAT)
            if self.independent:
                stream = io.BytesIO(raw)
                expected = b''.join(stream.readline() for _ in range(req['n']))
            else: expected = b''.join(raw.splitlines(keepends=True)[:req['n']])
            return self.get(GALAXY_HEAD) == expected, {'n': req['n'], 'bytes': len(expected)}
        g = self.graph()
        if action == 'binding':
            p = g['#num_lines_param-pv']
            actions = [x for x in g.values() if x.get('@type') == 'CreateAction']
            expected_results = {'#dataset_collection-16', GALAXY_CONCAT, GALAXY_HEAD}
            valid = (int(p['value']) == req['n'] and req['n'] >= 0
                     and p['exampleOfWork']['@id'] == '#num_lines_param-param'
                     and any(a['instrument']['@id'] == req['workflow']
                             and {v['@id'] for v in a['result']} == expected_results for a in actions))
            return valid, {'n': int(p['value'])}
        left = [v['@id'] for v in g['#dataset_collection-14']['hasPart']]
        right = [v['@id'] for v in g['#dataset_collection-15']['hasPart']]
        observed = [v['@id'] for v in g['#dataset_collection-16']['hasPart']]
        if self.independent:
            merged = []
            for n in left + right:
                if n not in merged: merged.append(n)
        else: merged = list(dict.fromkeys(left + right))
        if action == 'collection':
            return left == req['collections'][0] and right == req['collections'][1] and observed == merged, {'merged_members': len(observed)}
        if action == 'concatenation':
            if self.independent:
                stream = io.BytesIO()
                for n in observed: stream.write(self.get(n, source=True))
                expected = stream.getvalue()
            else: expected = b''.join(self.get(n, source=True) for n in observed)
            return self.get(GALAXY_CONCAT) == expected, {'bytes': len(expected)}
        raise RuntimeError('unknown_galaxy_action')

    def _sapporo(self, action):
        req = self.case.request
        if action == 'binding':
            receipt = self._json(self.get('invocation.json'))
            valid = receipt['recipe'] == RECIPE and receipt['inputs'] == req['inputs']
            steps = receipt['steps']
            valid &= [s['step'] for s in steps] == ['qc1', 'trimming', 'qc2']
            valid &= all(s['exit_code'] == 0 for s in steps)
            return valid, {'steps': len(steps)}
        if action == 'inputs':
            parts = [self.reads(n, source=True, compressed=True) for n in req['inputs']]
            digests = all(self._digest(self.get(n, source=True)) == h for n, h in req['inputs'].items())
            ids = [[r[0] for r in rows] for rows in parts]
            valid = bool(ids[0]) and ids[0] == ids[1] and len(set(ids[0])) == len(ids[0]) and digests
            return valid, {'records': [len(p) for p in parts]}
        if action in ('paired', 'orphans'):
            suffixes = ('1P', '2P') if action == 'paired' else ('1U', '2U')
            parts = [self.reads(req['outputs'][p]) for p in suffixes]
            valid = all(len(seq) >= 36 and self._quality_valid(qual)
                        for rows in parts for _, seq, qual in rows)
            valid &= all(len({r[0] for r in rows}) == len(rows) for rows in parts)
            if action == 'paired': valid &= bool(parts[0]) and [r[0] for r in parts[0]] == [r[0] for r in parts[1]]
            return valid, {'records': [len(p) for p in parts], 'minimum_length': 36}
        if action == 'lineage':
            valid = True
            counts = []
            for mate, name in enumerate(req['inputs'], 1):
                originals = {row[0]: row[1:] for row in self.reads(name, source=True, compressed=True)}
                retained = self.reads(req['outputs'][f'{mate}P']) + self.reads(req['outputs'][f'{mate}U'])
                counts.append(len(retained))
                valid &= len({r[0] for r in retained}) == len(retained)
                for identifier, seq, qual in retained:
                    if identifier not in originals: valid = False; continue
                    source_seq, source_qual = originals[identifier]
                    if self.independent:
                        matches = [i for i in range(len(source_seq)-len(seq)+1)
                                   if source_seq[i:i+len(seq)] == seq and source_qual[i:i+len(seq)] == qual]
                        valid &= bool(matches)
                    else:
                        start = source_seq.find(seq)
                        matched = False
                        while start >= 0:
                            if source_qual[start:start+len(seq)] == qual: matched = True; break
                            start = source_seq.find(seq, start+1)
                        valid &= matched
            return valid, {'retained_records': counts}
        if action == 'qc':
            counts = []
            valid = True
            for input_name, report in zip(req['inputs'], req['qc_reports']):
                raw = self.get(report).decode('utf-8')
                if self.independent:
                    parser = TableCells(); parser.feed(raw)
                    cells = parser.cells
                    total = int(cells[cells.index('Total Sequences')+1])
                    filename = cells[cells.index('Filename')+1]
                else:
                    count_match = re.search(r'<td>Total Sequences</td>\s*<td>(\d+)</td>', raw)
                    name_match = re.search(r'<td>Filename</td>\s*<td>([^<]+)</td>', raw)
                    if not count_match or not name_match: raise ValueError('missing_fastqc_statistics')
                    total, filename = int(count_match.group(1)), name_match.group(1)
                actual = len(self.reads(input_name, source=True, compressed=True))
                valid &= total == actual and filename == Path(input_name).name
                counts.append(total)
            return valid, {'total_sequences': counts}
        raise RuntimeError('unknown_sapporo_action')

    def _pathology(self, action):
        req, g = self.case.request, self.graph()
        if action == 'source_identity':
            valid = True
            for name, expected in req['inputs'].items():
                valid &= g[name]['sha1'] == expected and self._digest(self.get(name, source=True), 'sha1') == expected
            return valid, {'constituents': len(req['inputs'])}
        if action in ('binding', 'parameters'):
            packed = self._json(self.get('packed.cwl'))
            definitions = {x['id']: x for x in packed['$graph']}
            main = definitions['#main']
            if action == 'binding':
                actions = [x for x in g.values() if x.get('@type') == 'CreateAction']
                observed = {a['name'].rsplit('/', 1)[-1]: a for a in actions if a['instrument']['@id'] != 'packed.cwl'}
                valid = set(observed) == {'extract-tissue-low', 'extract-tissue-high', 'classify-tumor'}
                low = req['outputs']['low']
                valid &= all(low in [v['@id'] for v in observed[s]['object']] for s in ('extract-tissue-high', 'classify-tumor'))
                steps = {s['id'].rsplit('/',1)[-1]:s for s in main['steps']}
                runs = {'extract-tissue-low':'#extract_tissue.cwl','extract-tissue-high':'#extract_tissue.cwl','classify-tumor':'#classify_tumor.cwl'}
                valid &= set(steps)==set(runs)
                for step,run in runs.items():
                    valid &= steps[step]['run']==run and observed[step]['instrument']['@id']=='packed.cwl'+run
                    if step!='extract-tissue-low':
                        links = {v['id'].rsplit('/',1)[-1]:v['source'] for v in steps[step]['in']}
                        valid &= links['filter_slide']=='#main/extract-tissue-low/tissue'
                return valid, {'steps': len(observed)}
            pairs = [('tissue-low', 'extract-tissue-low'), ('tissue-high', 'extract-tissue-high'), ('tumor', 'classify-tumor')]
            valid = True
            for public,step in pairs:
                tool = '#classify_tumor.cwl' if step=='classify-tumor' else '#extract_tissue.cwl'
                types = {v['id'].rsplit('/',1)[-1]:v['type'] for v in definitions[tool]['inputs']}
                for field,declared_type in [('label','string'),('level','int')]:
                    parent,child = g[f'#pv-main/{public}-{field}'],g[f'#pv-main/{step}/{field}']
                    valid &= types[field]==declared_type
                    valid &= parent['exampleOfWork']['@id']==f'packed.cwl#main/{public}-{field}'
                    valid &= child['exampleOfWork']['@id']=='packed.cwl'+tool+'/'+field
                    if field=='level': valid &= integer_parameter(parent['value'])==integer_parameter(child['value'])
                    else: valid &= isinstance(parent['value'],str) and parent['value']==child['value']
            return valid, {'propagated_values': 6}
        if action in ('low', 'high', 'tumor'):
            name = req['outputs'][action]
            raw = self.get(name)
            if self._digest(raw, 'sha1') != req['output_sha1'][name] or g[name]['sha1'] != req['output_sha1'][name]:
                return False, {'archive_identity': False}
            public = {'low': 'tissue-low', 'high': 'tissue-high', 'tumor': 'tumor'}[action]
            label = g[f'#pv-main/{public}-label']['value']
            level = integer_parameter(g[f'#pv-main/{public}-level']['value'])
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                attrs = self._json(z.read(label + '/.zattrs'))
                array = self._json(z.read(label + '/.zarray'))
                valid = attrs['extraction_level'] == level and array['zarr_format'] == 2
                valid &= len(array['shape']) == 2 and all(v > 0 for v in array['shape'])
                valid &= array['dtype'] == '|u1' and attrs['round_to_0_100'] is True
            return valid, {'label': label, 'level': level, 'shape': array['shape']}
        raise RuntimeError('unknown_pathology_action')


def verify(case, evidence, decision, *, context_options=None, return_context=False):
    """Reopen acquired bytes and recompute each predicate independently."""
    start = time.perf_counter()
    context = Context(case, independent=True, **(context_options or {}))
    model = make_model(case.family)
    state = model.initial
    action_costs = {}
    for observed in evidence:
        if observed['action'] in context.done: raise ValueError('duplicate_certificate_action')
        actual = context.perform(observed['action'])
        action_costs[observed['action']] = actual['wall_s']
        if (actual['outcome'] != observed['outcome'] or actual['files'] != observed['files']
                or actual['detail'] != observed['detail']):
            raise ValueError('external_certificate_mismatch')
        state = model.observe(state, observed['action'], actual['outcome'])
    valid = decision in ('accept', 'reject') and model.verdict(state) == decision
    result = {'valid': valid, 'decision': model.verdict(state), 'wall_s': time.perf_counter()-start,
            'bytes': context.bytes_read, 'predicates_checked': sum(e['action'] not in READ_ACTIONS for e in evidence),
            'timings': dict(context.metrics), 'action_costs': action_costs}
    return (result, context) if return_context else result


def reference(case):
    context = Context(case, independent=True)
    outcomes = {}
    for name, _ in SCHEMAS[case.family]:
        outcomes[name] = context.perform(name)['outcome']
    return {'valid': all(v is True for n, v in outcomes.items() if n not in READ_ACTIONS), 'outcomes': outcomes}


def audit(case, method, *, budget=8, costs=None, order=(), prior_valid=0.5, unit=True,
          economic=None, warm=False, initial=(), return_context=False, prepared_context=None,
          context_type=Context, model_factory=make_model, certificate_verifier=verify):
    """Return a measured decision; job execution is performed by the experiment runner."""
    context = prepared_context or context_type(case)
    if context.case != case or context.done or any(k.startswith('bundle:') for k in context.cache):
        raise ValueError('invalid_prepared_input_context')
    if warm and prepared_context is None:
        # Only immutable public input files are preloaded for the warm cache.
        for name in case.request['inputs']: context.get(name, source=True)
        context.bytes_read = 0
        context.accesses.clear()
    if warm:
        # Input preloading is outside the declared warm-cache audit timer.
        context.metrics = {key: 0 for key in context.metrics}
    start, cpu = time.perf_counter(), time.process_time()
    model = model_factory(case.family, costs=costs, prior_valid=prior_valid)
    planner = Planner(model)
    state, done, evidence, spent = model.initial, set(), [], 0.0
    terminal = None
    planning_s = 0.0
    try:
        for action in initial:
            observed = context.perform(action)
            observed['initial'] = True
            evidence.append(observed)
            state = model.observe(state, action, observed['outcome'])
            done.add(action)
        while model.verdict(state) == 'defer':
            t = time.perf_counter()
            if economic is not None:
                action = planner.choose(state, done, mode='economic', method=method, order=order, **economic)
            elif method == 'CAV-Plan':
                action = planner.choose(state, done, budget=max(0, budget-spent), unit=unit)
            else:
                action = greedy(model, state, done, method, order=order, budget=max(0, budget-spent), unit=unit)
            planning_s += time.perf_counter()-t
            if action in (None, 'rerun'):
                terminal = action; break
            observed = context.perform(action)
            evidence.append(observed)
            spent += 1.0 if unit else model.incremental_cost(action, done)
            state = model.observe(state, action, observed['outcome'])
            done.add(action)
            if not state: raise ValueError('actual_observation_outside_semantics')
        decision = model.verdict(state)
        if economic is not None and decision == 'accept':
            t = time.perf_counter()
            terminal = planner.choose(state, done, mode='economic', method=method, order=order, **economic)
            planning_s += time.perf_counter()-t
        model_verdict = decision
        if terminal == 'rerun' and decision == 'accept':
            # The economic model may abandon certification and rerun. A model
            # verdict alone is not exposed as a certified acceptance.
            decision = 'defer'
        certificate = certificate_verifier(case, evidence, decision, context_options={
            'memo_digests': context.memo_digests, 'fast_quality': context.fast_quality}) if decision in ('accept', 'reject') else None
        if certificate is not None and not certificate['valid']: raise ValueError('invalid_external_certificate')
        result = {'method': method, 'budget': budget, 'unit': unit, 'decision': decision,
                'terminal': terminal, 'observations': evidence, 'spent': spent,
                'certificate': certificate, 'wall_s': time.perf_counter()-start,
                'cpu_s': time.process_time()-cpu, 'planning_s': planning_s,
                'bytes_read': context.bytes_read + (certificate['bytes'] if certificate else 0),
                'planner_fallback': planner.fallback, 'warm_inputs': warm}
        result['timings'] = dict(context.metrics)
        result['model_verdict'] = model_verdict
        return (result, context) if return_context else result
    finally: planner.close()


def consume(case, context=None):
    """Materialize the declared downstream artifact, sharing acquired reads.

Galaxy returns the actual requested text. Sapporo returns retained read counts
and base counts, plus QC report sizes. This measures artifact retrieval, not a
new predictive-accuracy claim.
"""
    context = context or Context(case)
    start, before = time.perf_counter(), context.bytes_read
    if case.family == 'galaxy':
        concat, head = context.get(GALAXY_CONCAT), context.get(GALAXY_HEAD)
        result = {'concatenated_sha256': hashlib.sha256(concat).hexdigest(),
                  'head_sha256': hashlib.sha256(head).hexdigest(), 'head_lines': len(head.splitlines())}
    elif case.family == 'sapporo':
        result = {'outputs': {}}
        for part in TRIM_PARTS:
            records = context.reads(case.request['outputs'][part])
            result['outputs'][part] = {'records': len(records), 'bases': sum(len(r[1]) for r in records)}
        # HTML rendering timestamps/formatting can differ across platforms.
        # The consumed scientific QC totals are independently contract-checked.
        result['qc_totals'] = []
        for name in case.request['qc_reports']:
            parser = TableCells(); parser.feed(context.get(name).decode('utf-8'))
            result['qc_totals'].append(int(parser.cells[parser.cells.index('Total Sequences')+1]))
    else: raise ValueError('no_pathology_operational_consumer')
    return {'value': result, 'wall_s': time.perf_counter()-start, 'bytes': context.bytes_read-before}
