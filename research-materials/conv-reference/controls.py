"""Independent labels, exact evidence comparisons, and rejected reference lookups."""
import json
from pathlib import Path
import shutil

import numpy as np

from reference_builder import build, encoded, locations, sha


def candidate_labels(record, registry, identity):
    import targeted_controls as original
    import trusted_replay as trusted
    lowpass = original.lowpass
    case = original.case_of(record)
    independent = original.independent.inspect(record)
    decision = independent["decision"]
    context = lowpass.LowpassContext(case)
    model = lowpass.make_model(case.request)
    state, evidence = model.initial, []
    for action, _ in lowpass.SCHEMA:
        observed = context.perform(action)
        evidence.append(observed)
        state = model.observe(state, action, observed["outcome"])
        if model.verdict(state) != "defer":
            break
    direct = lowpass.verify(case, evidence, decision)
    stored = trusted.verify(case, evidence, decision, registry, identity)
    if not (direct["valid"] and stored["valid"]):
        raise ValueError("control certificate disagrees with independent clauses")
    result = dict(independent=independent, direct_verdict=direct["decision"], file_verdict=stored["decision"],
                  evidence_outcomes={x["action"]: x["outcome"] for x in evidence})
    if independent["clauses"]["input_identity"] == "violated":
        unverified = trusted.FileReplayContext(case, registry, identity)
        for dep in ("sources", "outputs"):
            unverified.perform(dep)
        try:
            unverified.perform("numeric")
        except trusted.ReferenceUnavailable as exc:
            if str(exc) != "live_source_mismatch":
                raise
            result["numeric_before_inputs"] = str(exc)
        else:
            raise ValueError("accepted a reference for changed live sources")
    return result


def controls(evaluated, fitted, work, registry, identity, result_dir, job):
    root = work / "controls"
    root.mkdir()
    results = []
    first_per_profile = {}
    for r in evaluated:
        first_per_profile.setdefault(r["profile"], r)
    for i, record in enumerate(first_per_profile.values()):
        req = record["request"]
        src, original_bundle = Path(record["sources"]), Path(record["bundle"])
        ref = np.load(locations(registry, req)[1] / "reference.npy", allow_pickle=False)
        scale = max(1., float(np.max(np.abs(ref))))
        for name, clause in (("clean", None), ("within_tolerance", None),
                             ("wrong_value", "numerical_tolerance"), ("wrong_padding", "numerical_tolerance"),
                             ("wrong_invocation", "request_binding"), ("source_drift", "input_identity")):
            folder = root / str(i) / name
            folder.mkdir(parents=True)
            row = dict(record)
            if name in ("within_tolerance", "wrong_value", "wrong_padding", "wrong_invocation"):
                bundle = folder / "candidate"
                shutil.copytree(original_bundle, bundle)
                row["bundle"] = str(bundle)
                if name == "wrong_invocation":
                    manifest = json.loads((bundle / "invocation.json").read_bytes())
                    manifest["parameters"]["cutoff"] += 1
                    (bundle / "invocation.json").write_bytes(encoded(manifest))
                else:
                    values = np.load(bundle / req["output"], allow_pickle=False)
                    if name == "wrong_padding" and len(values) <= len(ref):
                        raise ValueError("padding control requires a padded FFT candidate")
                    index = len(ref) if name == "wrong_padding" else len(ref) // 2
                    delta = (.2 * req["tolerances"]["single"] if name == "within_tolerance" else .01) * scale
                    values[index] += delta
                    np.save(bundle / req["output"], values, allow_pickle=False)
            elif name == "source_drift":
                sources = folder / "sources"
                sources.mkdir()
                for filename in req["inputs"]:
                    shutil.copy2(src / filename, sources / filename)
                filename = req["signal_files"][0]
                values = np.load(sources / filename, allow_pickle=False)
                values[0] += .125
                np.save(sources / filename, values, allow_pickle=False)
                row["sources"] = str(sources)
                try:
                    build(src / "request.json", sources, folder / "unpublished-registry")
                except ValueError as exc:
                    if "source digest mismatch" not in str(exc):
                        raise
                else:
                    raise ValueError("builder accepted changed source")
            outcome = candidate_labels(row, registry, identity)
            expected = "reject" if clause else "accept"
            if (outcome["file_verdict"] != expected or
                    (clause and outcome["independent"]["clauses"][clause] != "violated")):
                raise ValueError(f"unexpected {name} control: {outcome}")
            results.append(dict(kind="candidate", case_id=record["id"], control=name, expected=expected, **outcome))

    # Mismatched valid receipts use a distinct seed with the same shape.
    target = evaluated[0]
    other = next(r for r in fitted if r["profile"] == target["profile"] and r["id"] != target["id"])
    req = target["request"]
    actual_pin, actual_folder = locations(registry, req)
    other_pin, other_folder = locations(registry, other["request"])
    ref_array = np.load(actual_folder / "reference.npy", allow_pickle=False)
    for name, expected in (("missing_array", "FileNotFoundError"), ("changed_array", "reference_digest_mismatch"),
                           ("changed_manifest", "untrusted_manifest"), ("swapped_request", "request_mismatch"),
                           ("implementation_drift", "implementation_mismatch")):
        reg = root / "invalid-reference" / name
        pin, folder = locations(reg, req)
        pin.parent.mkdir(parents=True)
        shutil.copytree(other_folder if name == "swapped_request" else actual_folder, folder)
        shutil.copy2(other_pin if name == "swapped_request" else actual_pin, pin)
        if name == "missing_array":
            (folder / "reference.npy").unlink()
        elif name == "changed_array":
            with (folder / "reference.npy").open("ab") as stream:
                stream.write(b"altered")
        elif name in ("changed_manifest", "implementation_drift"):
            receipt = json.loads((folder / "receipt.json").read_bytes())
            receipt["implementation"]["algorithm"] += "-different"
            manifest = encoded(receipt)
            (folder / "receipt.json").write_bytes(manifest)
            if name == "implementation_drift":
                # A trusted registry can hold a valid pin for an obsolete implementation.
                pin.write_text(sha(manifest) + "\n", encoding="ascii")
        result = job(target, "cold", "force_file", {}, reg, identity, reg / "fallback")
        actual = np.load(reg / "fallback" / req["output"], allow_pickle=False)
        if (result["reused"] or result["reference_error"] != expected or result["native"] is None
                or not np.array_equal(actual, ref_array)):
            raise ValueError(f"failed reference rejection: {name}, {result['reference_error']}")
        results.append(dict(kind="reference", case_id=target["id"], control=name,
                            reason=result["reference_error"], fallback="native", full_native_array_equal=True))
    (result_dir / "controls.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
