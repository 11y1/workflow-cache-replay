"""Local declared-scope checks over three independently published RO-Crate families.

Archive downloads are materialized once. Reading members is cached per audit.
These certificates concern explicit saved-record clauses, not engine execution.
"""
from itertools import product
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import zipfile
from .io import read, write
from .model import Action, Model
from .planner import Planner, greedy

ARCHIVES = {
    "galaxy": ("7785861", "Galaxy-Invocation-of-collectionworkflow.crate.zip"),
    "sapporo": ("10134581", "sapporo-example.crate.zip"),
    "pathology": ("7774351", "ml-predict-pipeline-cwltool-runcrate.crate.zip"),
}


def prepare(root):
    import requests
    base = root / "data/active/external"
    base.mkdir(parents=True, exist_ok=True)
    rows = []
    for family, (record, filename) in ARCHIVES.items():
        dest = base / (record + ".zip")
        source = root / ".lab/series/active-audit-design-20261023/external-inspection" / dest.name
        if not dest.exists():
            if source.exists(): shutil.copyfile(source, dest)
            else:
                response = requests.get(f"https://zenodo.org/records/{record}/files/{filename}?download=1", timeout=120)
                response.raise_for_status()
                temporary = dest.with_suffix(".download")
                temporary.write_bytes(response.content)
                with zipfile.ZipFile(temporary) as archive:
                    if "ro-crate-metadata.json" not in archive.namelist(): raise ValueError("not_a_rocrate")
                temporary.replace(dest)
        rows.append({"family": family, "record": record, "archive": dest.name, "bytes": dest.stat().st_size,
                     "url": f"https://zenodo.org/records/{record}/files/{filename}?download=1"})
    write(base / "manifest.json", {"families": rows, "engine_replay": False})
    return rows


class Archive:
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self.cache = {}
        self.bytes = 0

    def get(self, member):
        if member not in self.cache:
            self.cache[member] = self.zip.read(member)
            self.bytes += len(self.cache[member])
        return self.cache[member]

    def graph(self):
        return {r["@id"]: r for r in json.loads(self.get("ro-crate-metadata.json"))["@graph"]}

    def close(self): self.zip.close()


def fastq(raw):
    lines = raw.decode("ascii").splitlines()
    if len(lines) % 4: raise ValueError("incomplete_fastq")
    out = []
    for i in range(0, len(lines), 4):
        header, sequence, plus, quality = lines[i:i+4]
        if not header.startswith("@") or not plus.startswith("+") or len(sequence) != len(quality): raise ValueError("invalid_fastq_record")
        name = header[1:].split()[0]
        if name.endswith(("/1", "/2")): name = name[:-2]
        out.append((name, len(sequence)))
    return out


def clauses(family):
    return {"galaxy": ("parameter_binding", "saved_head_transform"),
            "sapporo": ("fastq_structure_minlen", "paired_identifiers"),
            "pathology": ("multifile_identity", "parameter_propagation")}[family]


def check(archive, family, clause, *, independent=False):
    graph = archive.graph()
    if family == "galaxy":
        parameter = graph["#num_lines_param-pv"]
        n = int(parameter["value"])
        concat = "datasets/Concatenate_dataset_collection_(for_test_workflows)_on_data_5,_data_4,_and_data_3_7.txt"
        output = "datasets/Select_first_on_data_7_8.txt"
        if clause == "parameter_binding":
            valid = n >= 0 and parameter.get("exampleOfWork", {}).get("@id") in graph
            return valid, {"parameter": parameter["@id"], "n": n}
        raw, result = archive.get(concat), archive.get(output)
        if independent:
            stream = io.BytesIO(raw)
            expected = b"".join(stream.readline() for _ in range(n))
        else: expected = b"".join(raw.splitlines(keepends=True)[:n])
        return result == expected, {"inputs": [concat], "output": output, "lines": n}
    if family == "sapporo":
        names = sorted(n for n in archive.zip.namelist() if n.startswith("outputs/") and n.endswith(".fq"))
        if independent:
            parsed = {}
            for name in names:
                stream = io.StringIO(archive.get(name).decode("ascii"))
                rows = []
                while True:
                    header = stream.readline().rstrip("\n\r")
                    if not header: break
                    seq, plus, quality = (stream.readline().rstrip("\n\r") for _ in range(3))
                    if not header.startswith("@") or not plus.startswith("+") or len(seq) != len(quality): raise ValueError("reference_fastq_structure")
                    token = header.split()[0][1:]
                    rows.append((token[:-2] if token[-2:] in ("/1", "/2") else token, len(seq)))
                parsed[name] = rows
        else: parsed = {n: fastq(archive.get(n)) for n in names}
        if clause == "fastq_structure_minlen":
            logs = [n for n in archive.zip.namelist() if "stderr" in n and not n.endswith("/")]
            command_bound = any(b"MINLEN:36" in archive.get(n) for n in logs)
            lengths = [v for rows in parsed.values() for _, v in rows]
            return bool(lengths and min(lengths) >= 36 and command_bound), {"files": names, "records": {n: len(v) for n, v in parsed.items()}, "minimum_length": min(lengths) if lengths else None}
        left = next(v for n, v in parsed.items() if n.endswith(".1P.fq"))
        right = next(v for n, v in parsed.items() if n.endswith(".2P.fq"))
        return bool(left) and [x[0] for x in left] == [x[0] for x in right], {"paired_records": len(left)}
    if clause == "multifile_identity":
        collections = [r for r in graph.values() if r.get("@type") == "Collection" and "mainEntity" in r]
        if len(collections) != 1: raise ValueError("ambiguous_slide_collection")
        collection = collections[0]
        members = []
        pending = [r["@id"] for r in collection["hasPart"]]
        while pending:
            identifier = pending.pop()
            node = graph[identifier]
            if "hasPart" in node: pending.extend(p["@id"] for p in node["hasPart"])
            else: members.append(identifier)
        valid = bool(members)
        for identifier in members:
            raw = archive.get(identifier)
            digest = hashlib.sha1()
            if independent:
                for i in range(0, len(raw), 65536): digest.update(raw[i:i+65536])
            else: digest.update(raw)
            valid &= digest.hexdigest() == graph[identifier]["sha1"]
        return bool(valid), {"collection": collection["@id"], "members": sorted(members), "rule": "all declared constituent SHA1 values match archive bytes"}
    pairs = [("tissue-low", "extract-tissue-low"), ("tissue-high", "extract-tissue-high"), ("tumor", "classify-tumor")]
    matches = []
    for public, step in pairs:
        for key in ("label", "level"):
            parent = graph[f"#pv-main/{public}-{key}"]
            child = graph[f"#pv-main/{step}/{key}"]
            matches.append(parent["value"] == child["value"])
    return all(matches), {"propagated_parameter_pairs": len(matches), "workflow": "packed.cwl"}


def audit(path, family, method="CAV-Plan"):
    names = clauses(family)
    worlds = tuple(product((False, True), repeat=len(names)))
    actions = (Action("metadata", "metadata", "read"),) + tuple(Action(name, name, "check", ("metadata",)) for name in names)
    model = Model(worlds, tuple(all(w) for w in worlds), actions,
                  {"metadata": ("loaded",) * len(worlds), **{name: tuple(w[i] for w in worlds) for i, name in enumerate(names)}})
    planner = Planner(model)
    state, done, evidence = model.initial, set(), []
    start, cpu = time.perf_counter(), time.process_time()
    archive = Archive(path)
    try:
        while model.verdict(state) == "defer":
            action = planner.choose(state, done) if method == "CAV-Plan" else greedy(model, state, done, method)
            if action is None: break
            before, t = archive.bytes, time.perf_counter()
            if action == "metadata": archive.graph(); outcome, witness = "loaded", {"locator": "ro-crate-metadata.json"}
            else: outcome, witness = check(archive, family, action)
            evidence.append({"action": action, "outcome": outcome, "witness": witness, "wall_s": time.perf_counter() - t, "bytes": archive.bytes - before})
            state = model.observe(state, action, outcome); done.add(action)
        decision = model.verdict(state)
        certificate = {"family": family, "archive": str(path), "scope": list(names), "decision": decision, "observations": evidence}
        # Reopen and independently parse/recompute only acquired checks.
        verifier = Archive(path)
        checked = []
        verify_start = time.perf_counter()
        try:
            for obs in evidence:
                if obs["action"] == "metadata": verifier.graph(); continue
                value, witness = check(verifier, family, obs["action"], independent=True)
                if value != obs["outcome"] or witness != obs["witness"]: raise ValueError("external_certificate_mismatch")
                checked.append(value)
            valid = (decision == "reject" and False in checked) or (decision == "accept" and len(checked) == len(names) and all(checked))
            certificate_s = time.perf_counter() - verify_start
            total_bytes = archive.bytes + verifier.bytes
        finally: verifier.close()
        return {"certificate": certificate, "valid": valid, "wall_s": time.perf_counter() - start, "cpu_s": time.process_time() - cpu,
                "bytes_read": total_bytes, "certificate_s": certificate_s, "method": method,
                "scope_note": "saved-record clauses only; no workflow engine replay or whole scientific-output claim"}
    finally:
        planner.close()
        archive.close()


def run(root, *, output=None):
    archives = prepare(root)
    result = [audit(root / "data/active/external" / row["archive"], row["family"]) for row in archives]
    write(output or root / "runs/active/external.json", {"families": len(result), "audits": result,
          "sapporo_identity_status": "action ID and raw log path ID differ; full-run identity remains unresolved and is excluded from the FASTQ-only certificate"})
    return result
