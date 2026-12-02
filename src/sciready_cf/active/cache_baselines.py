"""Adapters to the unmodified LabChain 1.2.1 and Consist 0.3.5 caches.

These adapters resolve one registered candidate. They do not issue a domain
certificate. The caller performs the same fixed audit/replay as other policies.
The registration callable imports existing file locations; its elapsed time is
reported separately from the historical production of those files.
"""
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from .external_workflows import RECIPE


class CacheMiss(RuntimeError):
    """The official cache requested execution of an unregistered computation."""


@contextmanager
def working_directory(folder):
    previous = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(previous)


def scientific_identity(case, *, recorded=False):
    if recorded:
        manifest = json.loads((case.bundle / 'invocation.json').read_text(encoding='utf-8'))
    if case.family == 'sapporo':
        data = dict(component='Trimmomatic-0.38/FastQC-0.11.9',
                    recipe=manifest['recipe'] if recorded else RECIPE,
                    inputs=manifest['inputs'] if recorded else case.request['inputs'])
    else:
        data = dict(component='dlg_lowpass_components-v0.2-cpu-adaptation',
                    method=manifest['method'] if recorded else 'fft',
                    precision=manifest['precision'] if recorded else 'single',
                    parameters=manifest['parameters'] if recorded else case.request['parameters'],
                    inputs=manifest['inputs'] if recorded else case.request['inputs'])
    return json.dumps(data, sort_keys=True, separators=(',', ':'))


def bundle_files(case):
    names = (list(case.request['outputs'].values()) + case.request['qc_reports']
             if case.family == 'sapporo' else [case.request['output']])
    return {name: (case.bundle / name).resolve() for name in ['invocation.json', *names]}


def input_identity(case, context=None):
    values = {}
    for name in sorted(case.request['inputs']):
        raw = context.get(name, source=True) if context is not None else (case.sources / name).read_bytes()
        values[name] = hashlib.sha256(raw).hexdigest()
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _import_existing_bundle(identity, *, registered_files=None, registration=False):
    if not registration:
        raise CacheMiss('official_cache_requested_execution')
    return {name: Path(path) for name, path in registered_files.items()}


class LabChainCache:
    name = 'LabChain'
    package = 'framework3'
    expected_version = '1.2.1'

    def __init__(self, folder):
        assert version(self.package) == self.expected_version
        from labchain.base import BaseFilter, XYData
        from labchain.plugins.filters.cache.cached_filter import Cached
        from labchain.plugins.storage.local_storage import LocalStorage

        class StoredFiles(BaseFilter):
            def __init__(self, identity: str):
                super().__init__(identity=identity, verbose=False)
                self._registration = False
                self._files = []
                self._calls = 0

            def predict(self, x: XYData) -> XYData:
                self._calls += 1
                if not self._registration:
                    raise CacheMiss('official_cache_requested_execution')
                return XYData.mock(list(self._files))

        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.filter_type, self.data_type = StoredFiles, XYData
        self.cached_type, self.storage_type = Cached, LocalStorage

    def _call(self, case, *, registration=False, context=None):
        started = time.perf_counter()
        identity = scientific_identity(case, recorded=registration)
        root_hash = input_identity(case, context)
        filt = self.filter_type(identity=identity)
        filt._registration = registration
        filt._files = [str(p) for p in bundle_files(case).values()]
        # Empty storage root uses the official relative-path mode. Every
        # candidate has its own directory, so no alternative candidate leaks
        # into the matched single-candidate experiment.
        with working_directory(self.folder):
            wrapper = self.cached_type(filter=filt, cache_data=True, cache_filter=False,
                                       storage=self.storage_type(storage_path=''))
            wrapper.verbose(False)
            try:
                result = wrapper.predict(self.data_type(_hash=root_hash, _path='inputs', _value=[]))
                paths = [Path(p) for p in result.value]  # Force the official lazy load inside the timer.
                hit = filt._calls == 0
                if not all(p.exists() for p in paths):
                    raise FileNotFoundError('registered_bundle_missing')
            except CacheMiss:
                hit, paths = False, []
        return dict(cache_hit=hit, paths=paths, lookup_s=time.perf_counter() - started,
                    official_callable_executed=bool(filt._calls), identity=identity)

    def register(self, case):
        return self._call(case, registration=True)

    def lookup(self, case, context=None):
        return self._call(case, context=context)


class ConsistCache:
    name = 'Consist'
    package = 'consist'
    expected_version = '0.3.5'

    def __init__(self, folder):
        assert version(self.package) == self.expected_version
        from consist import Tracker, CacheOptions, ExecutionOptions
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.tracker = Tracker(run_dir=self.folder / 'runs', db_path=self.folder / 'provenance.duckdb',
                               project_root=str(self.folder), hashing_strategy='full')
        self.cache_options = CacheOptions(code_identity='callable_source', validate_cached_outputs='eager')
        self.execution_type = ExecutionOptions

    def _call(self, case, *, registration=False):
        started = time.perf_counter()
        identity = scientific_identity(case, recorded=registration)
        names = list(bundle_files(case))
        try:
            result = self.tracker.run(
                fn=_import_existing_bundle, name='stored_scientific_component',
                config={'identity': identity},
                inputs={f'input_{i}': (case.sources / name).resolve()
                        for i, name in enumerate(sorted(case.request['inputs']))},
                outputs=names, cache_options=self.cache_options,
                execution_options=self.execution_type(input_binding='none', runtime_kwargs={
                    'registered_files': {k: str(v) for k, v in bundle_files(case).items()},
                    'registration': registration}), profile_file_schema=False)
            paths = [result.output_path(name, tracker=self.tracker) for name in names]
            hit = result.cache_hit
        except CacheMiss:
            paths, hit = [], False
        return dict(cache_hit=hit, paths=paths, lookup_s=time.perf_counter() - started,
                    identity=identity)

    def register(self, case):
        return self._call(case, registration=True)

    def lookup(self, case, context=None):
        # Consist obtains input identity through its own full-file hashing API.
        return self._call(case)
