"""Actual on-demand file reads and numeric checks, with shared parsed-file cache."""
from copy import deepcopy
import json
import time
from .contracts import IDS
from .io import contained
from ..workflows import tools


def settings_allowed(workflow, settings, inp):
    """Public domain validation; independent implementation in reference.allowed."""
    if not isinstance(settings, dict): return False
    if workflow.endswith("NORM-CLIP"):
        ids = settings.get("fit_indices", [])
        return (set(settings) == {"fit_indices"} and isinstance(ids, list) and bool(ids)
                and all(type(i) is int and 0 <= i < len(inp["samples"]) for i in ids)
                and len(ids) == len(set(ids)))
    domains = {"Q-AREA": ("output_unit", ("mm/day", "cm/day")),
               "DIGITAL-PHYSICAL": ("output_multiplier", (1, 1000)),
               "TIME-ALIGN": ("offset_seconds", range(61)),
               "PARTITION-RUL": ("cap", (40, 80)),
               "PAST-ONLY": ("window", range(1, 21)),
               "TIME-AGGREGATE": ("kind", ("average_MW", "energy_MWh")),
               "FORECAST-PROVENANCE": ("window", range(1, 25))}
    suffix = workflow.split("-", 1)[1]
    key, domain = domains[suffix]
    value = settings.get(key)
    correct_type = type(value) in (int, float) if suffix in ("DIGITAL-PHYSICAL", "PARTITION-RUL") else type(value) is type(next(iter(domain)))
    return set(settings) == {key} and correct_type and value in domain


def configuration_flags(task, obj):
    rows = obj.get("revisions", [])
    if len(rows) != 2: raise ValueError("incomplete_revision_history")
    # NORM-CLIP indices are bounded by a public scope size, not private input values.
    inp = {"samples": [None] * task["scope"]["sample_count"]}
    flags = []
    for revision, row in enumerate(rows):
        if not isinstance(row, dict): raise ValueError("malformed_revision_record")
        flags.append(row.get("run") == task["run"] and type(row.get("revision")) is int and row.get("revision") == revision
                     and row.get("role") == "configuration"
                     and row.get("file") == task["records"]["configurations"]
                     and settings_allowed(task["workflow"], row.get("settings"), inp))
    return tuple(flags)


def run_outcome(task, obj):
    revision = obj.get("revision", "*")
    if revision not in (0, 1, "*") or isinstance(revision, bool): raise ValueError("invalid_revision")
    binding = (obj.get("run") == task["run"] and obj.get("role") == "execution"
               and obj.get("configuration_file") == task["records"]["configurations"]
               and obj.get("input_file") == task["records"]["inputs"]
               and obj.get("artifact_file") == task["records"]["artifact"])
    return (revision, binding)


class Executor:
    """The planner receives observations only; it never receives this object's cache."""
    def __init__(self, base, task, model):
        self.base, self.task, self.model = base, deepcopy(task), model
        self.cache = {}
        self.check_cache = {}
        self.done = set()
        self.observations = []
        self.bytes_read = 0
        self.read_seconds = self.check_seconds = self.cpu_seconds = 0.0

    def _read(self, role):
        locator = self.task["records"][role]
        if locator in self.cache: return self.cache[locator]
        start = time.perf_counter()
        try:
            payload = contained(self.base, locator).read_bytes()
            self.bytes_read += len(payload)
            obj = json.loads(payload)
            expected_type = list if role == "artifact" else dict
            if not isinstance(obj, expected_type): raise ValueError("record_schema_type")
            self.cache[locator] = obj
            return obj
        finally:
            # Failed parsing and failed opens still consume measured I/O time.
            self.read_seconds += time.perf_counter() - start

    def _packet(self):
        inp = self._read("inputs")
        artifact = self._read("artifact")
        return {"contract": {"workflow": self.task["workflow"]}, "inputs": inp, "artifact": artifact}

    def execute(self, action_id, *, initial=False):
        action = next(a for a in self.model.actions if a.id == action_id)
        if not action.available: raise ValueError("record_unavailable")
        if action_id in self.done: raise ValueError("action_already_acquired")
        if not set(action.prerequisites) <= self.done: raise ValueError("unsatisfied_prerequisites")
        start, cpu, before = time.perf_counter(), time.process_time(), self.bytes_read
        witness = {"role": action.role, "scope": self.task["scope"]}
        if action.role == "run":
            obj = self._read("run")
            outcome = run_outcome(self.task, obj)
        elif action.role in ("configurations", "receipt"):
            obj = self._read(action.role)
            outcome = configuration_flags(self.task, obj)
        elif action.kind == "read":
            self._read(action.role)
            outcome = "loaded"
        else:
            check_start = time.perf_counter()
            packet = self._packet()
            if "structure" not in self.check_cache:
                partial = tools.execute(packet, None)
                self.check_cache["structure"] = partial
            partial = self.check_cache["structure"]
            structure = False not in partial["obligations"].values()
            if action.role == "structure":
                outcome, witness["check"] = structure, partial
            else:
                revision = int(action.role[-1])
                obj = self._read("configurations")
                valid = configuration_flags(self.task, obj)[revision]
                key = f"check_{revision}"
                if key not in self.check_cache:
                    self.check_cache[key] = tools.execute(packet, obj["revisions"][revision]["settings"]) if valid else {"holds": False, "reason": "invalid_configuration"}
                result = self.check_cache[key]
                outcome = (structure, result["holds"] is True)
                witness.update(check=result, structure=partial, revision=revision)
            self.check_seconds += time.perf_counter() - check_start
        self.done.add(action_id)
        elapsed = time.perf_counter() - start
        cpu_elapsed = time.process_time() - cpu
        self.cpu_seconds += cpu_elapsed
        obs = {"action": action_id, "outcome": outcome, "initial": initial, "witness": witness,
               "locators": list(action.resources), "wall_s": elapsed, "cpu_s": cpu_elapsed,
               "bytes_read": self.bytes_read - before}
        self.observations.append(obs)
        return outcome
