"""Independent evidence replay using Fraction/Decimal scientific reference checks.

Does not import the action executor, compiler or planner. Only acquired files and
checks are replayed; a defer witness concerns the finite public abstraction.
"""
from itertools import product
import time
from .io import contained, read, tupled
from ..workflows import reference


def make(task, observations, model, states):
    decision = model.verdict(states)
    witnesses = []
    if decision == "defer":
        witnesses = [list(model.worlds[next(i for i in states if model.labels[i] == label)]) for label in (False, True)]
    return {"schema": "active-certificate-v1", "task_id": task["id"], "run": task["run"],
            "workflow": task["workflow"], "scope": task["scope"], "decision": decision,
            "observations": observations, "opposite_worlds": witnesses}


def verify(base, task, certificate):
    start, cpu = time.perf_counter(), time.process_time()
    cache, reference_cache, observed, outcomes = {}, {}, set(), {}
    bytes_read = 0
    try:
        if certificate.get("schema") != "active-certificate-v1": raise ValueError("certificate_schema")
        for key, expected in (("task_id", task["id"]), ("run", task["run"]), ("workflow", task["workflow"]), ("scope", task["scope"])):
            if certificate.get(key) != expected: raise ValueError("certificate_target_binding")
        roles = ("run", "configurations", "inputs", "artifact", "structure", "check_0", "check_1", "receipt")

        def load(role):
            nonlocal bytes_read
            locator = task["records"][role]
            if locator not in cache:
                path = contained(base, locator)
                raw = path.read_bytes()
                bytes_read += len(raw)
                import json
                cache[locator] = json.loads(raw)
            return cache[locator]

        def config():
            c = load("configurations")
            values = c.get("revisions", [])
            if len(values) != 2: raise ValueError("reference_incomplete_revisions")
            def allowed(settings):
                if not isinstance(settings, dict): return False
                try: return reference.allowed(task["workflow"], settings, {"samples": [None] * task["scope"]["sample_count"]})
                except (ValueError, TypeError, KeyError): return False
            return tuple(bool(r.get("run") == task["run"] and type(r.get("revision")) is int and r.get("revision") == i
                              and r.get("role") == "configuration" and r.get("file") == task["records"]["configurations"]
                              and allowed(r.get("settings")))
                         for i, r in enumerate(values))

        for obs in certificate["observations"]:
            a = obs["action"]
            if a not in {f"a{i:02d}" for i in range(8)}: raise ValueError("unknown_action")
            role = roles[int(a[1:])]
            if role in task.get("unavailable", ()) or role in observed: raise ValueError("unavailable_or_duplicate_action")
            prereqs = {"inputs", "artifact"} if role == "structure" else {"configurations", "inputs", "artifact"} if role.startswith("check_") else set()
            if not prereqs <= observed: raise ValueError("reference_prerequisites")
            locators = [task["records"][role]] if role in task["records"] else []
            if obs["locators"] != locators or obs["witness"]["role"] != role or obs["witness"]["scope"] != task["scope"]:
                raise ValueError("witness_scope_or_locator")
            if role == "run":
                r = load(role)
                z = (r.get("revision", "*"), all((r.get("run") == task["run"], r.get("role") == "execution",
                     r.get("configuration_file") == task["records"]["configurations"], r.get("input_file") == task["records"]["inputs"],
                     r.get("artifact_file") == task["records"]["artifact"])))
            elif role in ("configurations", "receipt"):
                # A receipt is checked on its own bytes. It is never a second vote.
                if role == "receipt":
                    receipt = load(role)
                    saved = cache.get(task["records"]["configurations"])
                    cache[task["records"]["configurations"]] = receipt
                    z = config()
                    if saved is None: cache.pop(task["records"]["configurations"])
                    else: cache[task["records"]["configurations"]] = saved
                else: z = config()
            elif role in ("inputs", "artifact"):
                load(role)
                z = "loaded"
            else:
                packet = {"contract": {"workflow": task["workflow"]}, "inputs": load("inputs"), "artifact": load("artifact")}
                if "structure" not in reference_cache:
                    reference_cache["structure"] = reference.check(packet, None)
                partial = reference_cache["structure"]
                s = all(value is not False for value in partial["obligations"].values())
                if role == "structure":
                    z, expected_check = s, partial
                else:
                    index = int(role[-1])
                    if role not in reference_cache:
                        reference_cache[role] = reference.check(packet, load("configurations")["revisions"][index]["settings"]) if config()[index] else {"holds": False}
                    expected_check = reference_cache[role]
                    z = (s, expected_check["holds"] is True)
                    if obs["witness"].get("revision") != index: raise ValueError("wrong_check_revision")
                    if obs["witness"].get("structure", {}).get("obligations") != partial["obligations"]: raise ValueError("tampered_structure_witness")
                check = obs["witness"].get("check", {})
                if check.get("holds") != expected_check["holds"] or check.get("obligations") != expected_check.get("obligations"):
                    raise ValueError("tampered_check_witness")
                for name, detail in expected_check.get("details", {}).items():
                    failed = detail["failed_rows"]
                    if task["workflow"].endswith("NORM-CLIP") and name == "fit_scope":
                        # Public checker has [unique_indices, training_subset];
                        # reference.allowed already checked uniqueness, so the
                        # reference detail contains only the subset predicate.
                        failed = [1 for _ in failed]
                    if check.get("counterexamples", {}).get(name) != failed: raise ValueError("tampered_counterexample")
            if tupled(obs["outcome"]) != z: raise ValueError("observation_replay_mismatch")
            observed.add(role)
            outcomes[role] = z
        compatible = []
        for w in product((0, 1), repeat=7):
            r, b, c0, c1, s, n0, n1 = w
            if task["workflow"].endswith("NORM-CLIP") and s != 1: continue
            if (n0 and not (s and c0)) or (n1 and not (s and c1)): continue
            response = {"run": (r if task.get("revision_visible", True) else "*", bool(b)),
                        "configurations": (bool(c0), bool(c1)), "receipt": (bool(c0), bool(c1)),
                        "inputs": "loaded", "artifact": "loaded", "structure": bool(s),
                        "check_0": (bool(s), bool(n0)), "check_1": (bool(s), bool(n1))}
            if all(response[k] == v for k, v in outcomes.items()):
                compatible.append((w, bool(b and (c0, c1)[r] and s and (n0, n1)[r])))
        labels = {v for _, v in compatible}
        decision = "conflict" if not compatible else "accept" if labels == {True} else "reject" if labels == {False} else "defer"
        if certificate["decision"] != decision: raise ValueError("certificate_decision_mismatch")
        witnesses = certificate.get("opposite_worlds", [])
        if decision == "defer":
            matching = [v for w, v in compatible if list(w) in witnesses]
            if len(witnesses) != 2 or set(matching) != {False, True}: raise ValueError("invalid_opposite_witnesses")
        elif witnesses: raise ValueError("unexpected_opposite_witnesses")
        result = {"valid": True, "decision": decision, "compatible_worlds": len(compatible)}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, ArithmeticError) as exc:
        result = {"valid": False, "error": f"{type(exc).__name__}:{exc}"}
    return {**result, "wall_s": time.perf_counter() - start, "cpu_s": time.process_time() - cpu, "bytes_read": bytes_read}
