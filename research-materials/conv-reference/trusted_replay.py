"""Independent certificate replay using a request-specific trusted reference."""
import io
import json
from pathlib import Path
import time

import numpy as np

from reference_builder import encoded, locations, SCHEMA, sha
from sciready_cf.active import lowpass
from sciready_cf.active.io import tupled


class ReferenceUnavailable(RuntimeError):
    pass


class FileReplayContext(lowpass.LowpassContext):
    def __init__(self, case, registry, identity, **options):
        super().__init__(case, independent=True, **options)
        self.registry, self.identity = registry, identity
        self.file_metrics = dict(read_s=0., validate_s=0., compare_s=0.,
                                 pin_bytes=0, manifest_bytes=0, array_bytes=0)

    def _reference_bytes(self, path, kind):
        started = time.perf_counter()
        raw = path.read_bytes()
        self.file_metrics["read_s"] += time.perf_counter() - started
        self.file_metrics[kind + "_bytes"] += len(raw)
        return raw

    def _load_reference(self):
        started = time.perf_counter()
        request = self.case.request
        pin, folder = locations(self.registry, request)
        try:
            expected = self._reference_bytes(pin, "pin").decode("ascii").strip()
            manifest = self._reference_bytes(folder / "receipt.json", "manifest")
            if sha(manifest) != expected:
                raise ReferenceUnavailable("untrusted_manifest")
            receipt = json.loads(manifest)
            if receipt["schema"] != SCHEMA or receipt["implementation"] != self.identity:
                raise ReferenceUnavailable("implementation_mismatch")
            if encoded(receipt["request"]) != encoded(request):
                raise ReferenceUnavailable("request_mismatch")
            raw = self._reference_bytes(folder / "reference.npy", "array")
            if sha(raw) != receipt["npy_sha256"] or len(raw) != receipt["array_bytes"]:
                raise ReferenceUnavailable("reference_digest_mismatch")
            values = np.load(io.BytesIO(raw), allow_pickle=False)
            full, _ = lowpass.output_lengths(request)
            if (values.ndim != 1 or values.dtype != np.dtype("<f8") or len(values) != full
                    or receipt["length"] != full or not np.isfinite(values).all()):
                raise ReferenceUnavailable("reference_schema_mismatch")
        except (OSError, KeyError, ValueError, EOFError, TypeError) as exc:
            raise ReferenceUnavailable(type(exc).__name__) from exc
        self.file_metrics["validate_s"] += time.perf_counter() - started - self.file_metrics["read_s"]
        return values

    def _lowpass(self, action):
        if action != "numeric":
            return super()._lowpass(action)
        request = self.case.request
        # Preserve the existing numerical observation's exact evidence-file bindings.
        for name in (*request["signal_files"], request["window_file"]):
            if self._digest(self.get(name, source=True)) != request["inputs"][name]:
                raise ReferenceUnavailable("live_source_mismatch")
        values = self.array(request["output"])
        reference = self._load_reference()
        started = time.perf_counter()
        full = len(reference)
        category = "bad"
        if len(values) >= full:
            error = max(float(np.max(np.abs(values[:full] - reference))),
                        float(np.max(np.abs(values[full:]))) if len(values) > full else 0.0)
            scale = max(1.0, float(np.max(np.abs(reference))))
            category = ("tight" if error <= request["tolerances"]["double"] * scale else
                        "loose" if error <= request["tolerances"]["single"] * scale else "bad")
        self.file_metrics["compare_s"] += time.perf_counter() - started
        return category, {"numerical_class": category}


def verify(case, evidence, decision, registry, identity, *, context_options=None):
    # Same replay and finite-model verdict as packaged lowpass.verify, with the
    # one numeric action above and separately measured reference-store I/O.
    started = time.perf_counter()
    context = FileReplayContext(case, registry, identity, **(context_options or {}))
    model = lowpass.make_model(case.request)
    state = model.initial
    costs = {}
    for observed in evidence:
        action = observed["action"]
        if action in context.done:
            raise ValueError("duplicate_certificate_action")
        actual = context.perform(action)
        costs[action] = actual["wall_s"]
        if (actual["outcome"] != tupled(observed["outcome"]) or
                any(actual[key] != observed[key] for key in ("files", "detail"))):
            raise ValueError("lowpass_certificate_mismatch")
        state = model.observe(state, action, actual["outcome"])
    verdict = model.verdict(state)
    bytes_read = context.bytes_read + sum(context.file_metrics[k] for k in ("pin_bytes", "manifest_bytes", "array_bytes"))
    return dict(valid=verdict == decision and decision in ("accept", "reject"),
                decision=verdict, wall_s=time.perf_counter() - started, bytes=bytes_read,
                action_costs=costs, timings=dict(context.metrics), reference=dict(context.file_metrics))
