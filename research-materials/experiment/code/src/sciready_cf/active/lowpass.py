"""Conditional contracts for published DALiuGE lowpass CPU components.

The native filter mathematics follows dlg_lowpass_components v0.2, Zenodo
6999896, with workflow parameters from Zenodo 6999672 and FGCS 107684.
Storage is adapted from pickle/DALiuGE DROPs to safe NumPy files. This module
executes the two CPU filter components; it does not execute the DALiuGE engine.
Third-party notice: see external/lowpass/LICENSE and SOURCE.md.
"""
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import fftconvolve

from .external_workflows import Case, Context, audit as generic_audit
from .model import Action, Model
from .io import tupled


SCHEMA = (('metadata', ()), ('sources', ()), ('outputs', ()),
          ('configuration', ('metadata',)), ('inputs', ('sources',)),
          ('shape', ('outputs',)), ('numeric', ('sources', 'outputs')))
METHODS = ('pointwise', 'fft')
PRECISIONS = ('double', 'single')
# Declared application contract, frozen before new evaluation generation.
RELATIVE_TOLERANCE = {'double': 1e-10, 'single': 1e-5}


def output_lengths(request):
    full = int(request['parameters']['length']) + int(request['parameters']['window_length']) - 1
    padded = int(2 ** np.ceil(np.log2(full))) - 1
    if padded < full:
        raise ValueError('published_fft_padding_unsupported_boundary')
    return full, padded


def make_model(request, *, costs=None, prior_valid=.5, compress=True):
    if not 0 < prior_valid < 1:
        raise ValueError('prior_must_have_full_support')
    full, padded = output_lengths(request)
    shapes = ('both', 'invalid') if full == padded else ('pointwise', 'fft', 'invalid')
    worlds = tuple(product(METHODS, PRECISIONS, (False, True), (False, True), shapes,
                           ('tight', 'loose', 'bad')))
    labels = tuple(bool(config and inputs and shape in (method, 'both')
                        and (numeric == 'tight' or (precision == 'single' and numeric == 'loose')))
                   for method, precision, config, inputs, shape, numeric in worlds)
    positives = sum(labels)
    weights = tuple(prior_valid / positives if label else (1 - prior_valid) / (len(labels) - positives)
                    for label in labels)
    actions = tuple(Action(name, name, 'read' if name in ('metadata', 'sources', 'outputs') else 'check',
                           parents, cost=(costs or {}).get(name, 1.0)) for name, parents in SCHEMA)
    responses = {}
    for name, _ in SCHEMA:
        responses[name] = tuple(
            ((w[0], w[1]) if w[2] else ('invalid', 'invalid')) if name == 'configuration' else
            w[3] if name == 'inputs' else w[4] if name == 'shape' else w[5] if name == 'numeric'
            else 'loaded' for w in worlds)
    model = Model(worlds, labels, actions, responses, weights)
    return model.compressed() if compress else model


def generated_inputs(parameters):
    """Published signal/noise/window formulas, vectorized on CPU."""
    n, m = int(parameters['length']), int(parameters['window_length'])
    rate, cutoff = parameters['samplerate'], parameters['cutoff']
    index = np.arange(n, dtype=np.float64)
    signal = sum(np.sin(2 * np.pi * index * f / rate) for f in parameters['frequencies'])
    noise = np.random.RandomState(parameters['seed']).normal(0, 1, n) * .1
    signal = signal + noise + np.sin(2 * np.pi * index * 1200 / rate)
    j = np.arange(m, dtype=np.float64)
    alpha = 2 * cutoff / rate
    window = (.54 - .46 * np.cos(2 * np.pi * j / m)) * alpha * np.sinc(alpha * (j - m / 2))
    return signal, window


def native_filter(signal, window, method, precision):
    """CPU numerical kernel, preserving v0.2 padding and precision choices."""
    if method not in METHODS or precision not in PRECISIONS:
        raise ValueError('unsupported_filter')
    floating = np.float64 if precision == 'double' else np.float32
    complex_type = np.complex128 if precision == 'double' else np.complex64
    if method == 'pointwise':
        return np.convolve(signal, window, mode='full').astype(complex_type)
    nfft = int(2 ** np.ceil(np.log2(len(signal) + len(window) - 1))) - 1
    if nfft < len(signal) + len(window) - 1:
        raise ValueError('published_fft_padding_unsupported_boundary')
    signal_pad, window_pad = np.zeros(nfft, floating), np.zeros(nfft, floating)
    signal_pad[:len(signal)] = signal
    window_pad[:len(window)] = window
    return np.fft.ifft(np.fft.fft(signal_pad) * np.fft.fft(window_pad)).astype(complex_type)


def prepare_sources(folder, parameters, *, chunks=1):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signal, window = generated_inputs(parameters)
    if not 1 <= chunks <= len(signal):
        raise ValueError('invalid_signal_chunk_count')
    names = []
    for i, part in enumerate(np.array_split(signal, chunks)):
        name = f'signal-{i:03d}.npy'
        np.save(folder / name, part, allow_pickle=False)
        names.append(name)
    np.save(folder / 'window.npy', window, allow_pickle=False)
    inputs = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in (*names, 'window.npy')}
    request = {'schema': 'lowpass-request-v1', 'parameters': dict(parameters), 'signal_files': names,
               'window_file': 'window.npy', 'inputs': inputs,
               'tolerances': dict(RELATIVE_TOLERANCE), 'output': 'filtered.npy'}
    output_lengths(request)
    return request


def rerun(case, output, *, method='pointwise', precision='double'):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    signal = np.concatenate([np.load(case.sources / name, allow_pickle=False) for name in case.request['signal_files']])
    window = np.load(case.sources / case.request['window_file'], allow_pickle=False)
    values = native_filter(signal, window, method, precision)
    np.save(output / case.request['output'], values, allow_pickle=False)
    manifest = {'method': method, 'precision': precision, 'parameters': case.request['parameters'],
                'inputs': case.request['inputs'], 'component': 'dlg_lowpass_components-v0.2-cpu-adaptation'}
    (output / 'invocation.json').write_text(json.dumps(manifest, sort_keys=True), encoding='utf-8')
    return {'wall_s': time.perf_counter() - started, 'engine_execution': False,
            'recipe': 'published_cpu_filter_component', 'method': method, 'precision': precision}


class LowpassContext(Context):
    schema = SCHEMA

    def array(self, name, *, source=False):
        key = ('source:' if source else 'bundle:') + name
        if key not in self.parsed:
            raw = self.get(name, source=source)
            started = time.perf_counter()
            try:
                array = np.load(io.BytesIO(raw), allow_pickle=False)
                if array.ndim != 1 or array.dtype.kind not in 'fc' or not np.isfinite(array).all():
                    raise ValueError('invalid_numeric_array')
                self.parsed[key] = array
            finally:
                self.metrics['parse_s'] += time.perf_counter() - started
        else:
            self.get(name, source=source)  # Every evidence item binds the bytes it uses.
        return self.parsed[key]

    def signal_window(self):
        request = self.case.request
        signal = np.concatenate([self.array(name, source=True) for name in request['signal_files']])
        return signal, self.array(request['window_file'], source=True)

    def _read_action(self, action):
        if action == 'metadata':
            self.get('invocation.json')
        elif action == 'sources':
            for name in self.case.request['inputs']:
                self.get(name, source=True)
        elif action == 'outputs':
            self.get(self.case.request['output'])
        else:
            raise ValueError('unknown_lowpass_read')

    def _lowpass(self, action):
        request = self.case.request
        if action == 'configuration':
            manifest = self._json(self.get('invocation.json'))
            method, precision = manifest['method'], manifest['precision']
            valid = (method in METHODS and precision in PRECISIONS
                     and manifest['parameters'] == request['parameters'] and manifest['inputs'] == request['inputs'])
            return (method, precision) if valid else ('invalid', 'invalid'), {}
        if action == 'inputs':
            valid = all(self._digest(self.get(name, source=True)) == digest for name, digest in request['inputs'].items())
            signal, window = self.signal_window()
            valid &= len(signal) == request['parameters']['length'] and len(window) == request['parameters']['window_length']
            return bool(valid), {'lengths': [len(signal), len(window)]}
        if action == 'shape':
            values = self.array(request['output'])
            full, padded = output_lengths(request)
            category = ('both' if len(values) == full == padded else
                        'pointwise' if len(values) == full else 'fft' if len(values) == padded else 'invalid')
            return category, {'length': len(values)}
        if action == 'numeric':
            signal, window = self.signal_window()
            values = self.array(request['output'])
            reference = np.convolve(signal, window, mode='full') if self.independent else fftconvolve(signal, window, mode='full')
            full = len(reference)
            if len(values) < full:
                return 'bad', {'numerical_class': 'bad'}
            error = max(float(np.max(np.abs(values[:full] - reference))),
                        float(np.max(np.abs(values[full:]))) if len(values) > full else 0.0)
            scale = max(1.0, float(np.max(np.abs(reference))))
            category = ('tight' if error <= request['tolerances']['double'] * scale else
                        'loose' if error <= request['tolerances']['single'] * scale else 'bad')
            # Do not compare floats from two independent numerical methods as exact witnesses.
            return category, {'numerical_class': category}
        raise ValueError('unknown_lowpass_check')

    def _normalize_outcome(self, action, outcome):
        return outcome

    def _error_outcome(self, action):
        return {'configuration': ('invalid', 'invalid'), 'numeric': 'bad', 'shape': 'invalid',
                'inputs': False}.get(action, 'loaded')


def verify(case, evidence, decision, *, context_options=None, return_context=False):
    started = time.perf_counter()
    context = LowpassContext(case, independent=True, **(context_options or {}))
    model = make_model(case.request)
    state = model.initial
    action_costs = {}
    for observed in evidence:
        if observed['action'] in context.done:
            raise ValueError('duplicate_certificate_action')
        actual = context.perform(observed['action'])
        action_costs[actual['action']] = actual['wall_s']
        if (actual['outcome'] != tupled(observed['outcome'])
                or any(actual[key] != observed[key] for key in ('files', 'detail'))):
            raise ValueError('lowpass_certificate_mismatch')
        state = model.observe(state, observed['action'], actual['outcome'])
    verdict = model.verdict(state)
    result = {'valid': verdict == decision and decision in ('accept', 'reject'), 'decision': verdict,
            'wall_s': time.perf_counter() - started, 'bytes': context.bytes_read,
            'action_costs': action_costs, 'timings': dict(context.metrics)}
    return (result, context) if return_context else result


def audit(case, method, **kwargs):
    def public_model(family, **options):
        return make_model(case.request, **options)
    return generic_audit(case, method, context_type=LowpassContext, model_factory=public_model,
                         certificate_verifier=verify, **kwargs)


def reference(case):
    """Direct scalar contract over independently parsed files, outside planner labels."""
    context = LowpassContext(case, independent=True)
    outcome = {name: context.perform(name)['outcome'] for name, _ in SCHEMA}
    method, precision = outcome['configuration']
    valid = (method in METHODS and precision in PRECISIONS and outcome['inputs']
             and outcome['shape'] in (method, 'both')
             and (outcome['numeric'] == 'tight' or (precision == 'single' and outcome['numeric'] == 'loose')))
    return {'valid': bool(valid), 'outcomes': outcome}


def consume(case, context=None):
    context = context or LowpassContext(case)
    started, before = time.perf_counter(), context.bytes_read
    values = context.array(case.request['output'])[:output_lengths(case.request)[0]]
    # A declared downstream statistic; exact array identity is intentionally not required.
    value = {'length': len(values), 'rms': float(np.sqrt(np.mean(np.abs(values) ** 2))),
             'mean_real': float(np.mean(values.real))}
    return {'value': value, 'wall_s': time.perf_counter() - started, 'bytes': context.bytes_read - before}
