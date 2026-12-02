"""Recalculate the Nextflow economic policies with frozen and observed native prices."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys
import tarfile


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiment"
FORMAL = EXPERIMENT / "runs/formal"
sys.path.insert(0, str(EXPERIMENT / "code/src"))
from sciready_cf.active import lowpass
from sciready_cf.active.costs import CertificateCost
from sciready_cf.active.io import read, tupled
from sciready_cf.active.planner import Planner


def batch_receipts(variant, repeat, mode, requests):
    batch = read(FORMAL / "batches" / f"{variant}_{repeat}_{mode}.json")
    items = batch["receipts"]
    if ((batch["variant"], batch["repeat"], batch["mode"]) != (variant, repeat, mode)
            or len(items) != len(requests) or {item["key"] for item in items} != requests.keys()):
        raise ValueError("Unexpected batch coordinates or input keys")
    for item in items:
        key = item["key"]
        receipt = read(FORMAL / item["receipt_file"])
        if ((receipt["entity"], receipt["input_key"], receipt["mode"], receipt["path"])
                != (requests[key]["entity"], key, mode, item["route"])):
            raise ValueError(f"Receipt and batch disagree for {variant}/{repeat}/{mode}/{key}")
        yield key, receipt


def policy_path(model, policy, mode, price, observations):
    options = dict(mode="economic", method="static" if mode == "fixed" else "CAV-Plan",
                   rerun=price, reuse=policy["reuse"], order=policy["order"], future_plan=0.0,
                   certificate=CertificateCost.from_dict(policy["certificate"]))
    outcomes = {o["action"]: tupled(o["outcome"]) for o in observations}
    state, actions = model.initial, []
    planner = Planner(model)
    try:
        while model.verdict(state) == "defer":
            action = planner.choose(state, actions, **options)
            if action in ("rerun", None):
                break
            if action not in outcomes:
                raise ValueError(f"Cannot score an unrecorded observation: {action}")
            state = model.observe(state, action, outcomes[action])
            actions.append(action)
            if not state:
                raise ValueError(f"Recorded observation conflicts with the model: {action}")
        reuse = (model.verdict(state) == "accept"
                 and planner.choose(state, actions, **options) != "rerun")
        if planner.fallback:
            raise ValueError("Planner reached its search limit")
        return ("reuse" if reuse else "native"), tuple(actions)
    finally:
        planner.close()


def main():
    requests, models, layouts = {}, {}, {}
    for path in sorted((EXPERIMENT / "inputs").glob("case*.tar")):
        with tarfile.open(path) as archive:
            spec = json.load(archive.extractfile("request.json"))
        request = spec["request"]
        requests[path.stem] = spec
        models[path.stem] = lowpass.make_model(request, costs=spec["economic_policy"]["costs"])
        layouts[path.stem] = request["parameters"]["length"], len(request["signal_files"])
    if len(requests) != 12 or len(set(layouts.values())) != 6:
        raise ValueError("Expected twelve requests and six signal layouts")

    measured = defaultdict(list)
    for repeat in range(5):
        for key, receipt in batch_receipts("valid", repeat, "native", requests):
            measured[layouts[key]].append(receipt["native"]["wall_s"])
    prices = {}
    print("samples\tsignal_files\tnative_receipts\tfrozen_s\tobserved_median_s\tfrozen_over_median")
    for layout in sorted(measured):
        keys = [key for key in requests if layouts[key] == layout]
        frozen = {requests[key]["economic_policy"]["rerun"] for key in keys}
        if len(keys) != 2 or len(frozen) != 1 or len(measured[layout]) != 10:
            raise ValueError(f"Expected two inputs, one frozen price and ten timings for {layout}")
        original = frozen.pop()
        observed = prices[layout] = median(measured[layout])
        print(*layout, len(measured[layout]), f"{original:.6f}", f"{observed:.6f}",
              f"{original / observed:.6f}", sep="\t")

    print("mode\tprice\trequests\tmatching_routes\tmatching_action_sequences\tmatching_both")
    for mode in ("fixed", "adaptive"):
        matches = defaultdict(list)
        for variant in ("valid", "binding", "numerical"):
            for repeat in range(5):
                for key, receipt in batch_receipts(variant, repeat, mode, requests):
                    policy = requests[key]["economic_policy"]
                    observations = receipt["audit"]["observations"]
                    recorded_actions = tuple(o["action"] for o in observations)
                    for name, price in (("frozen", policy["rerun"]), ("observed", prices[layouts[key]])):
                        route, actions = policy_path(models[key], policy, mode, price, observations)
                        matches[name].append((route == receipt["path"], actions == recorded_actions))
        for name, rows in matches.items():
            both = sum(a and b for a, b in rows)
            print(mode, name, len(rows), sum(a for a, _ in rows), sum(b for _, b in rows), both, sep="\t")
            if name == "frozen" and both != len(rows):
                raise ValueError(f"The frozen {mode} policy did not reproduce the archived paths")


if __name__ == "__main__":
    main()
