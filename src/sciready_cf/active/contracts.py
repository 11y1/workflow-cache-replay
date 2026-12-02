"""Compile symbolic outcomes; never open a record or evaluate numeric checks."""
from itertools import product
import json
from .model import Action, Model
from ..workflows.contracts import public_contract

ROLES = ("run", "configurations", "inputs", "artifact", "structure", "check_0", "check_1", "receipt")
IDS = {role: f"a{i:02d}" for i, role in enumerate(ROLES)}


def core_structure_key(task):
    """Key used by the frozen core policy for a class of public task structures."""
    return json.dumps([task["workflow"].endswith("NORM-CLIP"), task["revision_visible"],
                       task["unavailable"], task["initial"]], separators=(",", ":"))


def core_context_key(task, states):
    return core_structure_key(task) + "|" + ",".join(map(str, states))


def compile_contract(task, *, costs=None, prior=None, compress=True):
    public_contract(task["workflow"])  # validates the public contract name
    if task.get("schema") != "active-task-v1": raise ValueError("unsupported_task_schema")
    costs = costs or {}
    # Schema-level field accounting, used only as the counterfactual cost-model
    # ablation. Actual reads remain physical groups for every policy.
    shape = {"H01-Q-AREA": (5, 3), "H01-NORM-CLIP": (6, 2), "H02-DIGITAL-PHYSICAL": (6, 5),
             "H02-TIME-ALIGN": (6, 3), "H03-PARTITION-RUL": (4, 4), "H03-PAST-ONLY": (8, 7),
             "H04-TIME-AGGREGATE": (6, 4), "H04-FORECAST-PROVENANCE": (6, 8)}[task["workflow"]]
    fields = {"run": 6 if task.get("revision_visible", True) else 5, "configurations": 10,
              "inputs": shape[0], "artifact": shape[1], "receipt": 13}
    prerequisites = {"structure": ("inputs", "artifact"),
                     "check_0": ("configurations", "inputs", "artifact"),
                     "check_1": ("configurations", "inputs", "artifact")}
    actions = tuple(Action(IDS[role], role, "check" if role in prerequisites else "read",
                           tuple(IDS[r] for r in prerequisites.get(role, ())),
                           (task["records"][role],) if role in task["records"] else (),
                           float(costs.get(role, 1.0)), role not in task.get("unavailable", ()),
                           int(role[-1]) if role.startswith("check_") else None,
                           fields.get(role, 1))
                    for role in ROLES)
    worlds = []
    # The configuration values are not inspected. Atomic booleans summarize all
    # allowed settings, including invalid captured configurations. N_j is full
    # compliance for revision j; false structure or invalid settings entails N_j=0.
    for revision, binding, c0, c1, structure, n0, n1 in product(range(2), repeat=7):
        if task["workflow"].endswith("NORM-CLIP") and not structure: continue
        if (n0 and (not c0 or not structure)) or (n1 and (not c1 or not structure)): continue
        worlds.append((revision, binding, c0, c1, structure, n0, n1))
    labels = tuple(bool(w[1] and w[2 + w[0]] and w[4] and w[5 + w[0]]) for w in worlds)
    responses = {IDS[role]: tuple(
        (w[0] if task.get("revision_visible", True) else "*", bool(w[1])) if role == "run" else
        (bool(w[2]), bool(w[3])) if role in ("configurations", "receipt") else
        bool(w[4]) if role == "structure" else
        (bool(w[4]), bool(w[5 + int(role[-1])])) if role.startswith("check_") else "loaded"
        for w in worlds) for role in ROLES}
    weights = tuple(prior.get(str(w), 0.0) for w in worlds) if prior is not None else ()
    model = Model(tuple(worlds), labels, actions, responses, weights, binding_action=IDS["run"])
    return model.compressed() if compress else model
