"""Execute real source workflows and prepare the frozen entity partitions."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import time
import uuid
from .io import read, write
from ..workflows.build import native_inputs, produce
from ..workflows import reference
from ..workflows.contracts import CONTRACTS

VIEWS = ("sufficient", "one_record_missing", "complementary_records_missing",
         "redundant_and_distracting_records", "ambiguous_revision_binding", "required_record_unavailable")
EXECUTIONS = ("default_valid", "alternative_valid", "numeric_temporal_violation", "identity_fit_violation")


def populations(root):
    audit = read(root / "data/active/source-audit.json")
    sources = {a["source_id"]: a for a in audit["source_audits"]}
    people, regions = {}, {}
    for row in sorted(sources["H02"]["records"], key=lambda x: x["record_id"]): people.setdefault(row["cluster_id"], row)
    for row in sorted(sources["H04"]["selected_entities"], key=lambda x: x["column"]): regions.setdefault(row["parent_area"], row)
    return {"H01": {e: e for e in sources["H01"]["selected_entities"]}, "H02": people,
            "H03": {f"FD001/train/{e}": e for e in sources["H03"]["tables"]["train"]["engine_ids"]}, "H04": regions}


def execution(workflow, inputs, settings, variant):
    inp = deepcopy(inputs)
    configs = deepcopy(settings)
    revision = int(variant == "alternative_valid")
    if variant == "identity_fit_violation" and workflow.endswith("NORM-CLIP"):
        configs[0] = {"fit_indices": list(range(48, 64))}
    artifact = produce(workflow, inp, configs[revision], faulty=variant == "numeric_temporal_violation")
    if variant == "numeric_temporal_violation":
        fields = {"Q-AREA": "depth", "NORM-CLIP": "physical", "DIGITAL-PHYSICAL": "physical",
                  "TIME-ALIGN": "waveform_index", "PARTITION-RUL": "rul", "TIME-AGGREGATE": "aggregate"}
        field = fields.get(workflow.split("-", 1)[1])
        if field: artifact[0][field] += max(1.0, abs(artifact[0][field]) * .1)
    if variant == "identity_fit_violation":
        if workflow.endswith("Q-AREA"): artifact[0]["gauge"] = "foreign-gauge"
        elif workflow.endswith(("DIGITAL-PHYSICAL", "TIME-ALIGN")): artifact[0]["record"] = "foreign-record"
        elif workflow.endswith("PARTITION-RUL"): artifact[0]["partition"] = "test"
        elif workflow.endswith("PAST-ONLY"):
            artifact[0]["engine"] = -1
        elif workflow.endswith("TIME-AGGREGATE"): artifact[0]["region"] = "foreign-region"
        elif workflow.endswith("FORECAST-PROVENANCE"):
            bad = deepcopy(inp)
            bad["fit_rows"] = deepcopy(inp["samples"][:24])
            artifact = produce(workflow, bad, configs[0])
            inp["fit_rows"] += bad["fit_rows"]
    packet = {"contract": {"workflow": workflow}, "inputs": inp, "artifact": artifact}
    checks = [reference.check(packet, s) for s in configs]
    truth = checks[revision]["holds"]
    if truth != (variant in EXECUTIONS[:2]): raise ValueError("execution_oracle_disagreement:" + workflow + ":" + variant)
    structure = False not in reference.check(packet, None)["obligations"].values()
    actual_world = (revision, 1, 1, 1, int(structure), int(checks[0]["holds"]), int(checks[1]["holds"]))
    return inp, artifact, configs, revision, truth, actual_world


def build(root, *, pilot=False, output=None):
    root = Path(root).resolve()
    base = Path(output) if output else root / "data/active" / ("pilot" if pilot else "main")
    base.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    partitions = read(root / "configs/source-exposure.json")["prior_entity_partition"]
    population = populations(root)
    identity = base / "private/identity.json"
    namespace = uuid.UUID(read(identity)["namespace"]) if identity.exists() else uuid.uuid4()
    write(identity, {"namespace": str(namespace)})
    tasks, labels, executions, excluded = [], [], [], []
    selected = {}
    for source, split in partitions.items():
        eligible = sorted(e for e in split if not pilot or split[e] == "fit")
        selected[source] = eligible[:2] if pilot else eligible
        for entity in selected[source]:
            for workflow in (w for w in CONTRACTS if w.startswith(source)):
                try:
                    selected_input = population[source][entity]
                    inputs, settings, docs, _ = native_inputs(root, workflow, selected_input)
                    if workflow.endswith("PAST-ONLY"):
                        # Each entity cluster must be self-contained. The legacy
                        # adapter used neighbouring engines in its scaler capture.
                        inputs["training_engines"] = [inputs["entity"]]
                        inputs["fit_rows"] = [r for r in inputs["fit_rows"] if r["engine"] == inputs["entity"]]
                except (ValueError, KeyError, FileNotFoundError, StopIteration) as exc:
                    excluded.append({"source": source, "entity": entity, "workflow": workflow, "split": split[entity], "reason": str(exc)})
                    continue
                for variant in EXECUTIONS:
                    run = uuid.uuid5(namespace, workflow + "|" + entity + "|" + variant).hex
                    inp, artifact, configs, revision, truth, actual_world = execution(workflow, inputs, settings, variant)
                    folder = f"records/{run}"
                    records = {k: f"{folder}/{v}.json" for k, v in {"run": "run", "configurations": "configurations", "inputs": "inputs", "artifact": "artifact", "receipt": "receipt"}.items()}
                    config_record = {"revisions": [{"run": run, "revision": i, "role": "configuration", "file": records["configurations"], "settings": s} for i, s in enumerate(configs)]}
                    manifest = {"run": run, "role": "execution", "revision": revision, "configuration_file": records["configurations"], "input_file": records["inputs"], "artifact_file": records["artifact"]}
                    write(base / records["inputs"], inp)
                    write(base / records["artifact"], artifact)
                    write(base / records["configurations"], config_record)
                    write(base / records["receipt"], {**config_record, "copied_from": records["configurations"], "unrelated": {"run": "other-run", "settings": configs[1]}})
                    write(base / records["run"], manifest)
                    write(base / folder / "ambiguous.json", {k: v for k, v in manifest.items() if k != "revision"})
                    scope = {"artifact_rows": len(artifact), "sample_count": len(inp.get("samples", [])), "input_locator": inp["raw_locator"]}
                    executions.append({"run": run, "workflow": workflow, "entity": entity, "split": split[entity], "variant": variant,
                                       "truth": truth, "actual_settings": configs[revision], "actual_world": actual_world, "source_documents": docs})
                    for view in VIEWS:
                        task_records = dict(records)
                        visible = view != "ambiguous_revision_binding"
                        if not visible: task_records["run"] = f"{folder}/ambiguous.json"
                        initial = {
                            "sufficient": ["run", "configurations", "inputs", "artifact", "structure", "check_0", "check_1"],
                            "one_record_missing": ["configurations", "inputs", "artifact", "structure", "check_0", "check_1"],
                            "complementary_records_missing": ["inputs", "artifact"],
                            "redundant_and_distracting_records": ["receipt", "inputs"],
                            "ambiguous_revision_binding": ["run", "configurations", "inputs", "artifact"],
                            "required_record_unavailable": ["run", "inputs", "artifact"]}[view]
                        tid = uuid.uuid5(namespace, run + "|" + view).hex
                        task = {"schema": "active-task-v1", "id": tid, "run": run, "workflow": workflow,
                                "records": task_records, "scope": scope, "revision_visible": visible, "initial": initial,
                                "unavailable": ["configurations", "receipt"] if view == "required_record_unavailable" else []}
                        tasks.append(task)
                        labels.append({"task_id": tid, "source": source, "entity": entity, "workflow": workflow, "run": run,
                                       "split": split[entity], "view": view, "variant": variant, "truth": truth, "actual_world": actual_world})
        print({"prepared": source, "executions": len(executions), "episodes": len(tasks), "excluded": len(excluded)}, flush=True)
    write(base / "public/tasks.json", tasks)
    write(base / "private/labels.json", labels)
    write(base / "private/executions.json", executions)
    manifest = {"schema": "active-dataset-v1", "pilot": pilot, "entities": {s: len(v) for s, v in selected.items()},
                "executions": len(executions), "episodes": len(tasks), "partitions": dict(Counter(r["split"] for r in labels)),
                "excluded": excluded, "partition_source": "configs/source-exposure.json:prior_entity_partition", "wall_s": time.perf_counter() - start}
    write(base / "manifest.json", manifest)
    return manifest
