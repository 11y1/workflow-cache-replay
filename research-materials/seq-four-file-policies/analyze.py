"""Rebuild paired four-file results from complete-job receipts and frozen references."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from run import CONDITIONS, HERE, METHOD, MODES, SEED, read, schedule


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_tsv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_interval(values):
    means = sorted(sum(seq) / len(values) for seq in itertools.product(values, repeat=len(values)))
    def quantile(p):
        rank = (len(means) - 1) * p
        lo = int(rank)
        return means[lo] + (rank-lo) * (means[math.ceil(rank)]-means[lo])
    return {"mean": mean(values), "lo95": quantile(.025), "hi95": quantile(.975)}


def verify_job(j, trial, expected, ref_key):
    a, state, mode = j["accession"], j["condition"], j["mode"]
    require(all(j[k] == v for k, v in trial.items()) and math.isfinite(j["wall_s"]) and j["wall_s"] > 0,
            "schedule or timer mismatch")
    scored = j["post_timer_score"]
    require(j["consumer"] == expected["consumer"] and scored["trimmed_sha256"] == expected["trimmed_sha256"] and
            scored["consumer_matches"] and scored["native_invocation_matches"] and scored["exit_codes"] == [0,0,0],
            f"{a} incorrect delivery")
    if j["route"] == "native":
        require([s["step"] for s in j["native_steps"]] == ["qc1","trimming","qc2"] and
                all(s["exit_code"] == 0 and s["wall_s"] > 0 for s in j["native_steps"]),
                "failed native recovery or native comparator")
    else:
        require(j["route"] == "reuse" and state == "eligible" and mode in METHOD, "ineligible delivery")
    if mode == "native":
        require("audit" not in j and j["route"] == "native", "native arm used candidate")
        return
    audit = j["audit"]
    require(audit["method"] == METHOD[mode] and audit["audit_and_replay_bytes"] >= audit["replay_bytes"] >= 0,
            "incorrect policy or resource count")
    seq = [e["action"] for e in audit["observations"]]
    require(len(seq) == len(set(seq)), "duplicate action")
    if audit["retained_decision"] == "accept":
        require(audit["retained_replay_valid"] and set(seq) ==
                {"binding","inputs","lineage","metadata","orphans","paired","qc"}, "missing acceptance evidence")
        gates = audit["gates"]
        for phase in ("acquisition","replay"):
            checks = gates[phase]
            require(checks["request_key"] == ref_key and
                    checks["roles_match"] == {r: state == "eligible" or r.endswith("U")
                                               for r in expected["request"]["outputs"]} and
                    checks["accept"] == all(checks["roles_match"].values()), "incorrect four-file verdict")
        require((j["route"] == "reuse") == (gates["acquisition"]["accept"] and gates["replay"]["accept"]),
                "route disagrees with exact-output gates")
    else:
        require(j["route"] == "native" and not audit["gates"], "incomplete evidence released")


def analyze(root, observed, out):
    design = read(observed / "design.json")
    completion = read(observed / "completion.json")
    candidates = read(observed / "candidates.json")
    native_file = root / "prior-study/sequencing/native-references.json"
    archive = read(native_file)
    refs = archive["evaluation"]
    accs = sorted(refs)
    n = len(accs)
    require(not design["pilot"] and design["accessions"] == accs and n == len(set(design["biosamples"].values())) == 6
            and set(design["biosamples"].values()).isdisjoint(read(HERE / "cold-selection.json")["fit_biosamples"])
            and design["seed"] == SEED and design["schedule"] == schedule(accs, False)
            and design["native_reference_sha256"] == hashlib.sha256(native_file.read_bytes()).hexdigest(),
            "design or archived independent inputs changed")
    require(completion["status"] == "ok" and not (observed / "failures.jsonl").exists(), "incomplete formal design")
    key_by_accession = {}
    require(len(candidates) == 2*n and {(x["accession"], x["condition"]) for x in candidates} ==
            set(itertools.product(accs, CONDITIONS)), "candidate manifest missing cases")
    for candidate in candidates:
        a, state, key = candidate["accession"], candidate["condition"], candidate["request_key"]
        rec = read(root / "seq-completeness/results/references" / (key + ".json"))
        require(rec["binding"]["request"] == refs[a]["request"] and rec["trimmed_sha256"] == refs[a]["trimmed_sha256"]
                and rec["request_key"] == key, "trusted reference does not match source request")
        for role, name in refs[a]["request"]["outputs"].items():
            eq = candidate["four_hashes"][name] == rec["trimmed_sha256"][name]
            require(eq == candidate["roles_match"][role] == (state == "eligible" or role.endswith("U")),
                    "incorrect controlled candidate")
        key_by_accession[a] = key
    jobs = [json.loads(line) for line in (observed / "jobs.jsonl").read_bytes().splitlines()]
    require(len(jobs) == len(design["schedule"]) == completion["jobs"] == 108, "incomplete jobs")
    blocks = {}
    for index, (j, trial) in enumerate(zip(jobs, design["schedule"]), 1):
        require(j["index"] == index, "job index mismatch")
        verify_job(j, trial, refs[j["accession"]], key_by_accession[j["accession"]])
        blocks.setdefault((j["accession"], j["condition"], j["repeat"]), {})[j["mode"]] = j
    order_rows, input_rows, summary = [], [], {}
    for state in CONDITIONS:
        comparisons = []
        for a in accs:
            three = [blocks[a,state,r] for r in (1,2,3)]
            for m in MODES:
                require(sorted(b[m]["position"] for b in three) == [1,2,3], "unbalanced arm positions")
            for i, b in enumerate(three, 1):
                fixed, adaptive = b["fixed"], b["adaptive"]
                f, d = fixed["audit"], adaptive["audit"]
                actions = lambda audit: tuple(e["action"] for e in audit["observations"])
                row = dict(accession=a, condition=state, repeat=i, fixed_s=fixed["wall_s"], adaptive_s=adaptive["wall_s"],
                           native_s=b["native"]["wall_s"], adaptive_minus_fixed_s=adaptive["wall_s"]-fixed["wall_s"],
                           fixed_route=fixed["route"], adaptive_route=adaptive["route"],
                           same_route=fixed["route"] == adaptive["route"], same_sequence=actions(f) == actions(d),
                           fixed_sequence=",".join(actions(f)), adaptive_sequence=",".join(actions(d)),
                           fixed_checks=len(actions(f)), adaptive_checks=len(actions(d)),
                           fixed_audit_replay_bytes=f["audit_and_replay_bytes"], adaptive_audit_replay_bytes=d["audit_and_replay_bytes"],
                           fixed_replay_bytes=f["replay_bytes"], adaptive_replay_bytes=d["replay_bytes"],
                           fixed_plan_s=f["planning_s"], adaptive_plan_s=d["planning_s"],
                           fixed_gate_decision=f.get("gates",{}).get("replay",{}).get("accept"),
                           adaptive_gate_decision=d.get("gates",{}).get("replay",{}).get("accept"))
                comparisons.append(row)
            times = {k:mean(b[k]["wall_s"] for b in three) for k in MODES}
            row = dict(accession=a, biosample=design["biosamples"][a], condition=state,
                       **{k+"_s":v for k,v in times.items()},
                       adaptive_minus_fixed_s=times["adaptive"]-times["fixed"],
                       adaptive_to_fixed=times["adaptive"]/times["fixed"],
                       fixed_saving_pct=100*(1-times["fixed"]/times["native"]),
                       adaptive_saving_pct=100*(1-times["adaptive"]/times["native"]))
            input_rows.append(row)
        order_rows.extend(comparisons)
        measures = [r for r in input_rows if r["condition"] == state]
        summary[state] = dict(
            paired_blocks=len(comparisons), inputs=n, jobs=3*len(comparisons),
            fixed_mean_s=mean(r["fixed_s"] for r in measures), adaptive_mean_s=mean(r["adaptive_s"] for r in measures),
            native_mean_s=mean(r["native_s"] for r in measures),
            **{key: paired_interval([r[key] for r in measures]) for key in
               ("adaptive_minus_fixed_s","adaptive_to_fixed","fixed_saving_pct","adaptive_saving_pct")},
            adaptive_faster_inputs=sum(r["adaptive_minus_fixed_s"] < 0 for r in measures),
            adaptive_faster_blocks=sum(r["adaptive_minus_fixed_s"] < 0 for r in comparisons),
            identical_routes=sum(r["same_route"] for r in comparisons),
            identical_sequences=sum(r["same_sequence"] for r in comparisons),
            identical_audit_replay_bytes=sum(r["fixed_audit_replay_bytes"] == r["adaptive_audit_replay_bytes"] for r in comparisons),
            routes={k:dict(Counter(r[k+"_route"] for r in comparisons)) for k in METHOD},
            replay_verdicts={k:dict(Counter(str(r[k+"_gate_decision"]) for r in comparisons)) for k in METHOD})
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / "by-input.tsv", input_rows)
    write_tsv(out / "paired-blocks.tsv", order_rows)
    data = dict(eligible=summary["eligible"], omitted=summary["omitted"], evaluated_jobs=len(jobs),
                native_productions=sum(j["route"] == "native" for j in jobs),
                certified_reuses=sum(j["route"] == "reuse" for j in jobs), paired_units=n,
                empirical_resamples=n**n)
    (out / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",encoding="utf8")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-root", type=Path, default=HERE.parent)
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--out", type=Path, default=HERE / "analysis")
    opts = p.parse_args()
    print(json.dumps(analyze(opts.bundle_root,opts.results,opts.out),indent=2))
