"""Repeat the post hoc three-action audit (§5.2) and write the paired counts (§6.3)."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sciready_cf.active.contracts import ROLES, compile_contract, core_context_key, core_structure_key
from sciready_cf.active.io import read, tupled
from sciready_cf.active.runner import run_episode
from sciready_cf.active.static_selection import select_budget_order

BASE = ROOT / "data/active/main"
ARCHIVE = ROOT / "runs/active/fgcs-submission-core-20261024"


def public_orders(tasks, frozen):
    representatives = {}
    for task in tasks.values():
        representatives.setdefault(core_structure_key(task), task)
    models = {k: compile_contract(t, costs=frozen["costs"]) for k, t in representatives.items()}
    orders = {}
    for key, context in frozen["policies"].items():
        model = models[context["structure"]]
        states = tuple(context["initial_states"])
        assert model.verdict(states) == context["initial_verdict"]
        if context["initial_verdict"] == "defer":
            # Coverage at zero is independent of the order. AUC over [0,3]
            # therefore maximizes coverage at three with the frozen tie-break.
            chosen = select_budget_order(model, [0, 3], unit=True, initial_states=states,
                                         initial_done=context["initial_done"], timeout=240)
            assert chosen["orders_examined"] == 40320
            orders[key] = chosen["order"]
        else:
            orders[key] = ROLES
    assert len(orders) == 144
    return models, orders


def main():
    frozen = read(ARCHIVE / "main-freeze.json")
    tasks = {t["id"]: t for t in read(BASE / "public/tasks.json")}
    models, orders = public_orders(tasks, frozen)
    print("Orders selected on the public model for 144 contexts.", file=sys.stderr, flush=True)

    labels = {r["task_id"]: r for r in read(BASE / "private/labels.json") if r["split"] == "evaluate"}
    groups = defaultdict(list)
    changes, decisions, fixed = Counter(), Counter(), {}
    with (ARCHIVE / "main-static.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["metric"] != "unit" or row["budget_index"] != 3:
                continue
            tid = row["task_id"]
            task, label = tasks[tid], labels[tid]
            assert tid not in fixed and row["verification"]["valid"] and not row["error"]
            model = models[core_structure_key(task)]
            state = model.initial
            for obs in row["certificate"]["observations"]:
                if obs["initial"]:
                    state = model.observe(state, obs["action"], tupled(obs["outcome"]))
            key = core_context_key(task, state)
            assert key == row["public_context"]
            replay = run_episode(BASE, task, method="static", budget=3, costs=frozen["costs"],
                                 order=orders[key], unit=True)
            decision = replay["decision"]
            assert replay["verification"]["valid"] and not replay["error"] and replay["new_actions"] <= 3
            assert decision == "defer" or decision == ("accept" if label["truth"] else "reject")
            decisions[decision] += 1
            changes[row["decision"], decision] += 1
            fixed[tid] = decision, replay["new_actions"]
            groups[label["source"], label["entity"]].append((row["decision"] != "defer", decision != "defer"))
    assert set(fixed) == set(labels) and len(labels) == 3072
    sources = {s: [mean(mean(v[i] for v in episodes)
                       for (source, _), episodes in groups.items() if source == s) for i in (0, 1)]
               for s in ("H01", "H02", "H03", "H04")}
    primary = [mean(sources[s][i] for s in ("H01", "H02", "H03")) for i in (0, 1)]
    with (ROOT / "paper/figure-data/fig02-budget-curves.tsv").open(encoding="utf-8") as stream:
        chart = {r["method"]: float(r["coverage"]) for r in csv.DictReader(stream, delimiter="\t")
                 if r["metric"] == "unit" and r["budget_index"] == "3"}
    assert abs(primary[0] - chart["static"]) < 1e-14

    # Join whole episodes, including deferrals, before comparing action counts.
    paired = Counter()
    with (ROOT / "runs/active/formal-20261023/main.jsonl").open("rb") as stream:
        for line in stream:
            if b'"CAV-Plan"' not in line:
                continue
            row = json.loads(line)
            if row["method"] != "CAV-Plan" or row["budget_index"] != 3 or row["ablation"] is not None:
                continue
            assert row["budget_unit"] == "action_groups" and row["verification"]["valid"] and not row["error"]
            decision, actions = fixed.pop(row["task_id"])
            paired[row["decision"], decision, actions - row["new_actions"]] += 1
    assert not fixed and sum(paired.values()) == len(labels)
    target = ROOT / "paper/supplementary-data/core-three-action-pairs.tsv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("cav_decision", "budget_specific_static_decision", "static_minus_cav_new_actions", "episodes"))
        for key, count in sorted(paired.items()):
            writer.writerow((*key, count))
    print(json.dumps(dict(evaluation_tasks=len(labels), unit_budget=3, chart=chart,
                          original_and_budget_specific_static=primary, by_source=sources,
                          decisions=decisions, decision_changes={str(k): v for k, v in changes.items()}), indent=2))


if __name__ == "__main__":
    main()
