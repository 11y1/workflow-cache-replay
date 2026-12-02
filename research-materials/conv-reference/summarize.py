"""Summarize paired input means and check every receipt in the frozen matrix."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("force_direct", "force_file", "plan_direct", "plan_file", "native")
CONTEXTS = ("cold", "warm_inputs")
COMPARISONS = {
    "file_vs_direct_replay": ("force_file", "force_direct"),
    "file_vs_native": ("force_file", "native"),
    "direct_replay_vs_native": ("force_direct", "native"),
    "file_plan_vs_native": ("plan_file", "native"),
    "direct_plan_vs_native": ("plan_direct", "native"),
    "file_plan_vs_direct_plan": ("plan_file", "plan_direct"),
}


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def table(path, data):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def break_even(cost, saving):
    return max(1, math.ceil(cost / saving)) if saving > 0 else None


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def layout(profile):
    n, w, f = profile.split("/")[-1].split("-")
    return int(n[1:]), int(w[1:]), int(f[1:])


def calculate(records, dest):
    data = rows(records / "jobs.jsonl.gz")
    builds = rows(records / "builds.jsonl.gz")
    fit = rows(records / "fit.jsonl.gz")
    freeze = json.loads((records / "cost-freeze.json").read_bytes())
    valid = json.loads((records / "validation.json").read_bytes())
    controls = json.loads((records / "controls.json").read_bytes())
    all_builds = {b["case_id"]: b for b in builds}
    eval_builds = {k:v for k,v in all_builds.items() if v["partition"] == "evaluate"}
    grouped = defaultdict(lambda: defaultdict(dict))
    profiles = {r["profile"] for r in data}
    if (len(all_builds) != 36 or len(eval_builds) != 24 or len(data) != 792 or len(fit) != 72 or
            len(freeze["policies"]) != 12 or len(profiles) != 6 or valid["jobs"] != len(data) or
            valid["checked_consumers"] != len(data) or len(controls) != 41):
        raise ValueError("incomplete formal experiment")
    if (set(freeze["fit_ids"]) != set(all_builds) - set(eval_builds) or
            set(freeze["fit_ids"]) != {r["case_id"] for r in fit} or
            max(b["finished_epoch"] for b in builds if b["partition"] == "fit") > freeze["frozen_epoch"] or
            min(b["started_epoch"] for b in eval_builds.values()) < freeze["frozen_epoch"] or
            min(r["started_epoch"] for r in data) < max(b["finished_epoch"] for b in eval_builds.values())):
        raise ValueError("development/evaluation boundary failed")
    for r in data:
        if (r["case_id"] not in eval_builds or r["wall_s"] <= 0 or r["reference_error"] or
                r["reused"] != (r["native"] is None)):
            raise ValueError("inconsistent evaluation receipt")
        if r["reused"]:
            if r["audit"]["certificate"]["decision"] != "accept" or not r["audit"]["certificate"]["valid"]:
                raise ValueError("uncertified reuse")
        if r["method"].startswith("force") and not r["reused"]:
            raise ValueError("failed forced control")
        key = (r["profile"], r["case_id"], r["context"])
        by_arm = grouped[key][r["method"]]
        if r["repeat"] in by_arm:
            raise ValueError("duplicate job")
        by_arm[r["repeat"]] = r
    if sum(r["reused"] for r in data) != valid["certified_reuses"] or len(grouped) != 48:
        raise ValueError("matrix/validation mismatch")
    per_input = []
    for (profile, entity, context), arms in sorted(grouped.items(), key=lambda x:(layout(x[0][0]), x[0][1:])):
        arm_names = set(ARMS)
        if context == "warm_inputs":
            arm_names.add("native_disk")
        if set(arms) != arm_names or any(set(r) != {0,1,2} for r in arms.values()):
            raise ValueError("missing arm or repeat")
        built = eval_builds[entity]
        row = dict(profile=profile, case_id=entity, context=context, build_s=built["process_wall_s"],
                   build_worker_s=built["worker_s"], build_kernel_s=built["kernel_s"],
                   reference_array_bytes=built["reference_bytes"])
        for arm in (*ARMS, "native_disk"):
            row[arm + "_s"] = mean(r["wall_s"] for r in arms[arm].values()) if arm in arms else None
        for name in ("plan_direct", "plan_file"):
            rr = arms[name].values()
            row[name + "_reuses"] = sum(r["reused"] for r in rr)
            row[name + "_immediate_reruns"] = sum(not r["reused"] and not r["audit"]["observations"] for r in rr)
        for name, (current, baseline) in COMPARISONS.items():
            row[name + "_ratio"] = row[current + "_s"] / row[baseline + "_s"]
        file_jobs = list(arms["force_file"].values())
        direct_jobs = list(arms["force_direct"].values())
        for name, jobs in (("file", file_jobs), ("direct", direct_jobs)):
            row[name + "_acquire_s"] = mean(sum(o["wall_s"] for o in r["audit"]["observations"]) for r in jobs)
            row[name + "_certificate_s"] = mean(r["audit"]["certificate"]["wall_s"] for r in jobs)
            row[name + "_numeric_action_s"] = mean(r["audit"]["certificate"]["action_costs"]["numeric"] for r in jobs)
            row[name + "_consume_s"] = mean(r["consume"]["wall_s"] for r in jobs)
        for field in ("read_s", "validate_s", "compare_s", "pin_bytes", "manifest_bytes", "array_bytes"):
            row["reference_" + field] = mean(r["audit"]["certificate"]["reference"][field] for r in file_jobs)
        for baseline in ("force_direct", "native"):
            row["break_even_file_vs_" + baseline] = break_even(row["build_s"], row[baseline+"_s"] - row["force_file_s"])
            row["worker_only_break_even_file_vs_" + baseline] = break_even(
                row["build_worker_s"], row[baseline+"_s"] - row["force_file_s"])
        row["break_even_plan_vs_native_if_used"] = (
            break_even(row["build_s"], row["native_s"] - row["plan_file_s"]) if row["plan_file_reuses"] else None)
        per_input.append(row)
    dest.mkdir(parents=True, exist_ok=True)
    table(dest / "paired-inputs.csv", per_input)
    cells = []
    rng = np.random.default_rng(20261126)
    for profile in sorted(profiles, key=layout):
        for context in CONTEXTS:
            selection = [r for r in per_input if r["profile"] == profile and r["context"] == context]
            if len(selection) != 4:
                raise ValueError("incomplete profile")
            out = dict(profile=profile, context=context, inputs=4, repetitions_per_input=3)
            for key in ("force_direct_s", "force_file_s", "native_s", "native_disk_s", "plan_direct_s", "plan_file_s",
                        "build_s", "build_kernel_s", "file_certificate_s", "direct_certificate_s",
                        "file_acquire_s", "file_consume_s", "direct_numeric_action_s", "file_numeric_action_s",
                        "reference_read_s", "reference_validate_s", "reference_compare_s", "reference_array_bytes"):
                out[key] = mean(r[key] for r in selection) if selection[0][key] is not None else None
            for key in ("plan_direct_reuses", "plan_file_reuses", "plan_direct_immediate_reruns", "plan_file_immediate_reruns"):
                out[key] = sum(r[key] for r in selection)
            choices = rng.integers(0, 4, (10000, 4))
            for name in COMPARISONS:
                ratios = np.array([r[name+"_ratio"] for r in selection])
                out[name + "_ratio"] = float(ratios.mean())
                out[name + "_lower95"],out[name + "_upper95"] = interval(ratios[choices].mean(axis=1))
                out[name + "_faster_inputs"] = int((ratios < 1.).sum())
            for base in ("force_direct", "native"):
                key = "break_even_file_vs_" + base
                finite = [r[key] for r in selection if r[key] is not None]
                out[key + "_finite_inputs"] = len(finite)
                out[key + "_min"] = min(finite, default=None)
                out[key + "_max"] = max(finite, default=None)
            cells.append(out)
    table(dest / "profile-contexts.csv", cells)
    overall = {}
    # Both contexts share each input. Bootstrap only the four seeds within each
    # of six fixed layout strata; the same seed draw retains its two contexts.
    for name, (current, baseline) in COMPARISONS.items():
        by_layout = []
        for profile in sorted(profiles, key=layout):
            inputs = sorted(b["case_id"] for b in eval_builds.values() if b["profile"] == profile)
            by_layout.append([mean(r[name + "_ratio"] for r in per_input if r["case_id"] == key) for key in inputs])
        arr = np.array(by_layout)
        draws = rng.integers(0, 4, (10000, 6, 4))
        sims = arr[np.arange(6)[None, :, None], draws].mean(axis=(1,2))
        t_new = sum(r[current + "_s"] for r in per_input)
        t_old = sum(r[baseline + "_s"] for r in per_input)
        overall[name] = dict(mean_input_ratio=float(arr.mean()), stratified_input_95=interval(sims),
                             faster_input_contexts=sum(r[name+"_ratio"] < 1 for r in per_input),
                             mean_job_s_current=t_new/48, mean_job_s_baseline=t_old/48,
                             total_wall_ratio=t_new/t_old, total_s_current_for_144=t_new*3,
                             total_s_baseline_for_144=t_old*3)
    schedule = [r["build_s"] for r in per_input if r["context"] == "cold"]
    components = ("file_acquire_s", "file_certificate_s", "file_consume_s", "direct_certificate_s",
                  "direct_numeric_action_s", "file_numeric_action_s", "reference_read_s", "reference_validate_s",
                  "reference_compare_s", "reference_pin_bytes", "reference_manifest_bytes", "reference_array_bytes")
    report = dict(evaluation=valid, possible_input_contexts=48, paired_input_count=24,
                  pairs=overall, file_components_mean={k:mean(r[k] for r in per_input) for k in components},
                  build=dict(n_inputs=24, all_s=sum(schedule), mean_s=mean(schedule), median_s=median(schedule),
                             range_s=[min(schedule),max(schedule)],
                             mean_worker_s=mean(b["worker_s"] for b in eval_builds.values()),
                             mean_kernel_s=mean(b["kernel_s"] for b in eval_builds.values()),
                             array_bytes=sum(b["reference_bytes"] for b in eval_builds.values()),
                             fit_build_s=sum(b["process_wall_s"] for b in builds if b["partition"] == "fit"),
                             fit_probe_matrix_wall_s=freeze["fit_elapsed_s"]),
                  plan_file_reused=sum(r["plan_file_reuses"] for r in per_input),
                  plan_direct_reused=sum(r["plan_direct_reuses"] for r in per_input),
                  plan_file_immediate_reruns=sum(r["plan_file_immediate_reruns"] for r in per_input),
                  plan_direct_immediate_reruns=sum(r["plan_direct_immediate_reruns"] for r in per_input),
                  planner_limit_fallbacks=sum(bool(r["audit"] and r["audit"]["planner_fallback"]) for r in data),
                  candidate_controls=dict(Counter(r["expected"] for r in controls if r["kind"] == "candidate")),
                  reference_controls=sum(r["kind"]=="reference" for r in controls))
    for base in ("force_direct", "native"):
        key = "break_even_file_vs_" + base
        finite = [r[key] for r in per_input if r[key] is not None]
        report[key] = dict(finite_input_contexts=len(finite), no_finite=48-len(finite),
                           finite_range=[min(finite,default=None),max(finite,default=None)],
                           finite_median=median(finite) if finite else None)
    used = [r for r in per_input if r["plan_file_reuses"]]
    used_finite = [r["break_even_plan_vs_native_if_used"] for r in used
                   if r["break_even_plan_vs_native_if_used"] is not None]
    report["planned_break_even_vs_native"] = dict(reference_used_contexts=len(used), finite=len(used_finite),
        no_finite_among_users=len(used)-len(used_finite), reference_unused_contexts=48-len(used),
        finite_range=[min(used_finite,default=None),max(used_finite,default=None)],
        finite_median=median(used_finite) if used_finite else None)
    baskets = {}
    for context in (*CONTEXTS, "one_job_in_each_context"):
        subset = [r for r in per_input if context == "one_job_in_each_context" or r["context"] == context]
        basket = dict(jobs_per_pass=len(subset), unique_references=24, build_once_s=sum(schedule),
                      recurring_s={a:sum(r[a+"_s"] for r in subset) for a in ARMS})
        for base in ("force_direct", "native"):
            saving = basket["recurring_s"][base] - basket["recurring_s"]["force_file"]
            basket["break_even_full_passes_vs_" + base] = break_even(sum(schedule), saving)
        ids_used = {r["case_id"] for r in subset if r["plan_file_reuses"] > 0}
        on_demand = sum(eval_builds[k]["process_wall_s"] for k in sorted(ids_used))
        savings = basket["recurring_s"]["native"] - basket["recurring_s"]["plan_file"]
        basket["planned_unique_references_used"] = len(ids_used)
        basket["planned_build_s_only_if_used"] = on_demand
        basket["planned_passes_vs_native_if_all_provisioned"] = break_even(sum(schedule), savings)
        basket["planned_passes_vs_native_if_only_used_provisioned"] = break_even(on_demand, savings)
        basket["measured_three_repetitions"] = dict(
            native_service_s=3*basket["recurring_s"]["native"],
            file_plan_service_s=3*basket["recurring_s"]["plan_file"],
            file_plan_with_all_builds_s=3*basket["recurring_s"]["plan_file"] + sum(schedule),
            file_plan_with_observed_used_builds_s=3*basket["recurring_s"]["plan_file"] + on_demand,
            forced_file_service_s=3*basket["recurring_s"]["force_file"],
            forced_file_with_all_builds_s=3*basket["recurring_s"]["force_file"] + sum(schedule))
        baskets[context] = basket
    report["full_matrix_amortization"] = baskets
    (dest/"totals.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=Path,default=HERE/"records")
    parser.add_argument("--out",type=Path,required=True,help="directory for the three derived result files")
    args = parser.parse_args()
    calculate(args.records, args.out)
