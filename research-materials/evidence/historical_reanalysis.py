"""Reanalyse the archived native-engine batches from their individual consumer receipts."""

import argparse
import csv
from collections import defaultdict
from io import BytesIO, StringIO
from itertools import product
import json
import math
from pathlib import Path
import statistics
import tarfile
import zipfile


HERE = Path(__file__).resolve().parent
ENGINES = ("Nextflow", "Pegasus", "Galaxy")
CONDITIONS = {"valid": "Valid", "binding": r"Cutoff \(+1\)", "numerical": r"Sample \(+1\)"}
METHODS = {"native": "Recompute", "consume": "Unchecked", "audit": "Fixed audit",
           "fixed": "Economic fixed", "adaptive": "Adaptive"}
REPEATS = range(3)
REFERENCE = "published-reference/native-engine-summary.tsv"
COUNTS = ("receipts", "cache_hits", "correct_deliveries", "summary_passes",
          "certified_reuses", "candidates_consumed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(run, reference, destination):
    """Package original JSON, source arrays, and the raw Nextflow trace tables."""
    paths = [run / "engine-inputs/inputs.json", *sorted((run / "engine-inputs").glob("case*.tar"))]
    for engine in ENGINES:
        paths.extend(sorted((run / "engines" / engine).rglob("*.json")))
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for path in paths:
            archive.writestr(path.relative_to(run).as_posix(), path.read_bytes())
        with tarfile.open(run / "engines/Nextflow/native-traces.tar.gz", "r:gz") as traces:
            for member in traces:
                if member.isfile() and member.name.endswith(".trace"):
                    archive.writestr("engines/Nextflow/traces/" + member.name,
                                     traces.extractfile(member).read())
        archive.writestr(REFERENCE, reference.read_bytes())


def read_json(archive, name):
    return json.loads(archive.read(name))


def batch_filename(condition, repeat, method):
    return f"batch-{condition}_{repeat}_{method}.json"


def select_batches(archive, engine):
    prefix = f"engines/{engine}/"
    expected = {batch_filename(*key) for key in product(CONDITIONS, REPEATS, METHODS)}
    originals = {p[len(prefix):]: p for p in archive.namelist()
                 if p.startswith(prefix + "batch-") and "/" not in p[len(prefix):]}
    require(originals.keys() == expected, f"{engine}: original batch filenames do not cover the design")
    manifest = prefix + "repeated-blocks.json"
    if manifest in archive.namelist():
        replaced = set()
        for block in read_json(archive, manifest):
            directory = prefix + block["directory"] + "/"
            wanted = {batch_filename(block["variant"], block["repeat"], m) for m in METHODS}
            replacements = {p[len(directory):]: p for p in archive.namelist()
                            if p.startswith(directory + "batch-") and p.endswith(".json")}
            require(wanted == replacements.keys() and wanted <= expected and not wanted & replaced,
                    f"{directory}: replacement must cover one entire original block")
            require(read_json(archive, directory + "galaxy-objects.json") ==
                    read_json(archive, prefix + "native-galaxy-objects.json"),
                    f"{directory}: registered Galaxy objects changed")
            originals.update(replacements)
            replaced.update(wanted)
    return originals


def check_native_jobs(archive, engine, label, batch, registrations, plan_metrics):
    hit_count = batch["cache_hits"]
    size = len(batch["receipts"])
    if engine == "Nextflow":
        raw = archive.read(f"engines/Nextflow/traces/{label}.trace").decode("utf-8")
        jobs = list(csv.DictReader(StringIO(raw), delimiter="\t"))
        consumers = [j["status"] for j in jobs if "CONSUME" in j["name"]]
        producers = [j["status"] for j in jobs if "PRODUCE" in j["name"]]
        require(consumers == ["COMPLETED"] * size and producers == ["CACHED"] * hit_count,
                f"{engine}/{label}: trace differs from receipt population or producer count")
    elif engine == "Pegasus":
        require(len(set(batch["worker_records"])) == batch["planned_worker_jobs"] == size and
                plan_metrics[label]["deleted_tasks"] == hit_count,
                f"{engine}/{label}: planned jobs or eliminated tasks differ from the batch")
    else:
        consumers = [j for j in batch["jobs"] if j["tool_id"] == "fgcs_consumer"]
        producers = [j for j in batch["jobs"] if j["tool_id"] == "fgcs_candidate"]
        require(len(consumers) == size and all(j["state"] == "ok" and j["copied_from_job_id"] is None
                                               for j in consumers), f"{engine}/{label}: consumer jobs")
        registered = {j["id"] for j in registrations[batch["variant"]]["jobs"]
                      if j["tool_id"] == "fgcs_candidate"}
        require(len(producers) == hit_count and all(j["state"] == "ok" for j in producers) and
                {j["copied_from_job_id"] for j in producers} == (registered if hit_count else set()),
                f"{engine}/{label}: producer copies differ from registered jobs")


def check_arrays(archive, cases):
    """Optional independent regeneration of the three reference summaries from source shards."""
    import numpy as np

    for case in cases.values():
        with tarfile.open(fileobj=BytesIO(archive.read(f"engine-inputs/{case['key']}.tar"))) as tar:
            spec = json.load(tar.extractfile("request.json"))
            require(spec["entity"] == case["entity"], f"{case['key']}: source/request mismatch")
            request = spec["request"]

            def array(name):
                return np.load(BytesIO(tar.extractfile(name).read()), allow_pickle=False)

            signal = np.concatenate([array(name) for name in request["signal_files"]])
            result = np.convolve(signal, array(request["window_file"]), mode="full")
        rms = float(np.sqrt(np.mean(np.abs(result) ** 2)))
        mean_real = float(np.mean(result.real))
        require(len(result) == case["length"] and math.isclose(rms, case["rms"], rel_tol=0, abs_tol=1e-12) and
                math.isclose(mean_real, case["mean_real"], rel_tol=0, abs_tol=1e-12),
                f"{case['key']}: frozen summaries differ from direct convolution")


def score_batch(batch, cases, source):
    engine, condition, method, repeat = (batch[k] for k in ("engine", "variant", "mode", "repeat"))
    keys = dict(engine=engine, condition=condition, method=method, repeat=repeat)
    values = batch["receipts"]
    require(len(values) == len(cases) and {v["entity"] for v in values} == cases.keys(),
            f"{source}: receipt entities differ from the frozen input manifest")
    paths = {"native": {"native"}, "consume": {"consume"}}.get(method, {"native", "reuse"})
    rows = []
    for receipt in sorted(values, key=lambda r: r["entity"]):
        case = cases[receipt["entity"]]
        path = receipt["path"]
        require(receipt["mode"] == method and path in paths, f"{source}: inconsistent policy or path")
        # Historical workers wrote a default receipt.variant. The batch specified the registered input.
        eligible = case["fixture_decisions"][condition] == "accept"
        value = receipt["value"]
        require(set(value) == {"length", "mean_real", "rms"}, f"{source}: unexpected value schema")
        summary_pass = (value["length"] == case["length"] and
                        all(abs(value[k] - case[k]) <= 1e-5 * max(1, abs(case[k]))
                            for k in ("rms", "mean_real")))
        if path == "reuse":
            cert = receipt["audit"]["certificate"]
            require(eligible and cert["valid"] is True and cert["decision"] == "accept",
                    f"{source}: released candidate lacks a valid acceptance certificate")
        correct = summary_pass and (path == "native" or eligible)
        rows.append(dict(**keys, entity=receipt["entity"], delivery_path=path, **value,
                         candidate_eligible=int(eligible), summary_pass=int(summary_pass),
                         correct_delivery=int(correct)))
    counts = dict(receipts=len(rows), cache_hits=batch["cache_hits"],
                  correct_deliveries=sum(v["correct_delivery"] for v in rows),
                  summary_passes=sum(v["summary_pass"] for v in rows),
                  certified_reuses=sum(v["delivery_path"] == "reuse" for v in rows),
                  candidates_consumed=sum(v["delivery_path"] != "native" for v in rows))
    for field, original in (("correct_deliveries", "meets_request"), ("certified_reuses", "certificate_releases"),
                            ("candidates_consumed", "candidates_consumed")):
        require(counts[field] == batch[original], f"{source}: receipt count disagrees for {field}")
    require(counts["cache_hits"] == (0 if method == "native" else len(cases)) and batch["producer_jobs"] == 0,
            f"{source}: unexpected producer executions or hits")
    require(math.isfinite(batch["wall_s"]) and batch["wall_s"] > 0, f"{source}: invalid batch time")
    return dict(**keys, **counts, batch_s=batch["wall_s"], source=source), rows


def analyse(archive, verify_arrays=False):
    manifest = read_json(archive, "engine-inputs/inputs.json")
    cases = {v["entity"]: v for v in manifest}
    require(len(cases) == len(manifest) == 12, "expected 12 distinct reference inputs")
    if verify_arrays:
        check_arrays(archive, cases)
    batches, receipts = [], []
    groups = defaultdict(dict)
    for engine in ENGINES:
        prefix = f"engines/{engine}/"
        setup = read_json(archive, prefix + "setup.json")
        require(setup["engine"] == engine and not setup["pilot"] and set(setup["entities"]) == cases.keys(),
                f"{engine}: setup differs from the full design")
        regs = {c: read_json(archive, prefix + f"registered-{c}.json") for c in CONDITIONS}
        for condition, row in regs.items():
            require(row["producer_jobs"] == len(row["receipts"]) == len(cases) and
                    {r["entity"] for r in row["receipts"]} == cases.keys(),
                    f"{engine}/{condition}: incomplete registration")
        plans = read_json(archive, prefix + "native-plan-metrics.json") if engine == "Pegasus" else None
        paths = select_batches(archive, engine)
        for condition, method, repeat in product(CONDITIONS, METHODS, REPEATS):
            filename = batch_filename(condition, repeat, method)
            source = paths[filename]
            raw = read_json(archive, source)
            require((raw["engine"], raw["variant"], raw["mode"], raw["repeat"]) ==
                    (engine, condition, method, repeat), f"{source}: batch coordinates disagree")
            check_native_jobs(archive, engine, f"{condition}_{repeat}_{method}", raw, regs, plans)
            batch, individual = score_batch(raw, cases, source)
            groups[engine, condition, method][repeat] = batch
            batches.append(batch)
            receipts.extend(individual)
    summary = []
    for engine, condition, method in product(ENGINES, CONDITIONS, METHODS):
        rows = groups[engine, condition, method]
        baseline = groups[engine, condition, "native"]
        times = [r["batch_s"] for r in rows.values()]
        paired_ratio = statistics.mean(rows[i]["batch_s"] / baseline[i]["batch_s"] for i in REPEATS)
        summary.append(dict(engine=engine, condition=condition, method=method, batches=len(rows),
                            inputs_per_batch=len(cases), **{k: sum(r[k] for r in rows.values()) for k in COUNTS},
                            mean_batch_s=statistics.mean(times), min_batch_s=min(times), max_batch_s=max(times),
                            mean_paired_ratio_to_recompute=paired_ratio))
    return summary, batches, receipts


def check_published(archive, summary):
    baseline = list(csv.DictReader(StringIO(archive.read(REFERENCE).decode("utf-8")), delimiter="\t"))
    original = {(r["engine"], r["candidate"], r["method"]): r for r in baseline}
    require(len(baseline) == len(original) == len(summary), "historical summary contains duplicate or missing cells")
    count_fields = {"batches": "batches", "inputs_per_batch": "inputs_per_batch", "receipts": "receipts",
                    "cache_hits": "hits", "correct_deliveries": "meets_request", "summary_passes": "numerical_pass",
                    "certified_reuses": "certified_reuse", "candidates_consumed": "candidates_consumed"}
    time_fields = {"mean_batch_s": "mean_s", "min_batch_s": "min_s", "max_batch_s": "max_s",
                   "mean_paired_ratio_to_recompute": "paired_ratio_to_native"}
    max_delta = 0.0
    for row in summary:
        key = tuple(row[k] for k in ("engine", "condition", "method"))
        ref = original[key]
        for k, alias in count_fields.items():
            require(row[k] == int(ref[alias]), f"{key}: archived count differs for {k}")
        for k, alias in time_fields.items():
            delta = abs(row[k] - float(ref[alias]))
            require(delta <= 1e-10, f"{key}: archived value differs for {k} by {delta:g}")
            max_delta = max(max_delta, delta)
    return max_delta


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def tables(summary, out):
    lookup = {(r["engine"], r["condition"], r["method"]): r for r in summary}
    row_end = r" \\"
    main = [r"{\footnotesize\setlength{\tabcolsep}{2pt}%",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}", r"\toprule",
            r"& & \multicolumn{2}{c}{Unchecked receipts (of 36)} & \multicolumn{5}{c}{Mean time per 12-request batch (s)}" + row_end,
            r"\cmidrule(lr){3-4}\cmidrule(l){5-9}",
            "Engine & Candidate & Correct & Summary match & " + " & ".join(METHODS.values()) + row_end,
            r"\midrule"]
    supplement = [r"{\scriptsize\setlength{\tabcolsep}{2pt}%",
                  r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}", r"\toprule",
                  " & & " + " & ".join(r"\multicolumn{3}{c}{" + c + "}" for c in CONDITIONS.values()) + row_end,
                  r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
                  "Engine & Policy & " + " & ".join(["C & S & Mean [min, max]"] * 3) + row_end, r"\midrule"]
    for engine in ENGINES:
        if engine != ENGINES[0]:
            main.append(r"\midrule")
            supplement.append(r"\midrule")
        for condition, label in CONDITIONS.items():
            unchecked = lookup[engine, condition, "consume"]
            cells = [engine if condition == "valid" else "", label, str(unchecked["correct_deliveries"]),
                     str(unchecked["summary_passes"])]
            cells.extend(f"{lookup[engine, condition, m]['mean_batch_s']:.2f}" for m in METHODS)
            main.append(" & ".join(cells) + row_end)
        for method, label in METHODS.items():
            cells = [engine if method == "native" else "", label]
            for condition in CONDITIONS:
                r = lookup[engine, condition, method]
                cells += [str(r["correct_deliveries"]), str(r["summary_passes"]),
                          f"{r['mean_batch_s']:.2f} [{r['min_batch_s']:.2f}, {r['max_batch_s']:.2f}]"]
            supplement.append(" & ".join(cells) + row_end)
    main += [r"\bottomrule", r"\end{tabular*}}"]
    supplement += [r"\bottomrule",
                   r"\multicolumn{11}{@{}l}{C = correct deliveries of 36. S = summary matches of 36. Times are seconds per 12-request batch.}" + row_end,
                   r"\end{tabular*}}"]
    for file, lines in (("historical-main.tex", main), ("historical-supplement.tex", supplement)):
        (out / file).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("freeze", help="Package the original run and its earlier summary.")
    pack.add_argument("run", type=Path)
    pack.add_argument("earlier_summary", type=Path)
    pack.add_argument("--archive", type=Path, default=HERE / "historical-inputs.zip")
    export = commands.add_parser("analyze", help="Score archived batches, check earlier totals, and write tables.")
    export.add_argument("--archive", type=Path, default=HERE / "historical-inputs.zip")
    export.add_argument("--out", type=Path, default=HERE)
    export.add_argument("--check-arrays", action="store_true", help="Recompute source references using NumPy.")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.run, args.earlier_summary, args.archive)
        return
    with zipfile.ZipFile(args.archive) as archive:
        summary, batches, receipts = analyse(archive, args.check_arrays)
        delta = check_published(archive, summary)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summary), ("batches", batches), ("receipts", receipts)):
        write_tsv(args.out / f"historical-{name}.tsv", rows)
    tables(summary, args.out)
    print(f"{len(batches)} measured batches, {len(receipts)} receipts, {len(summary)} cells.")
    print(f"All archived counts agree. Maximum absolute timing/ratio difference: {delta:g}.")


if __name__ == "__main__":
    main()
