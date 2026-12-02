"""Extract the linked public requests and the separate, controlled omitted-pair observation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def verified_zip(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name} does not match the file checksum published in this Zenodo version")
    return ZipFile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sapporo", required=True, type=Path, help="sapporo-example.crate.zip")
    parser.add_argument("--galaxy", required=True, type=Path, help="Galaxy-Invocation-of-collectionworkflow.crate.zip")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--out", required=True, type=Path, help="Output JSON file")
    args = parser.parse_args()
    with verified_zip(args.sapporo, "e40abc8c7b5895e57df21b3fbacb5eda") as z:
        request = json.loads(z.read("run_request.json"))
        fastq = json.loads(request["workflow_params"])
        sapporo = dict(doi="10.5281/zenodo.10134581", workflow_url=request["workflow_url"],
                       workflow_type=request["workflow_type"], version=request["workflow_type_version"],
                       engine=request["workflow_engine_name"], inputs=[fastq[k]["path"] for k in ("fastq_1", "fastq_2")],
                       start=z.read("start_time.txt").decode().strip(), end=z.read("end_time.txt").decode().strip(),
                       state=z.read("state.txt").decode().strip(), exit_code=int(z.read("exit_code.txt")),
                       outputs=[r["file_name"] for r in json.loads(z.read("outputs.json"))])
    with verified_zip(args.galaxy, "5767655fc8ad0a59c6e44955d7599834") as z:
        invocation, = json.loads(z.read("invocation_attrs.txt"))
        workflow = json.loads(z.read("workflows/" + invocation["workflow"] + ".ga"))
        jobs = json.loads(z.read("jobs_attrs.txt"))
        inputs = invocation["input_step_parameters"]
        param, = inputs
        head, = [s for s in workflow["steps"].values() if s["name"] == "head"]
        if head["input_connections"]["lineNum"]["id"] != param["order_index"]:
            raise ValueError("Galaxy input step does not bind the recorded line count to head")
        parameters = {x["name"]: x["value"] for x in invocation["input_parameters"]}
        galaxy = dict(doi="10.5281/zenodo.7785861", invocation=invocation["encoded_id"],
                      workflow_steps=len(invocation["steps"]), request_line_count=int(param["parameter_value"]),
                      use_cached_job=json.loads(parameters["use_cached_job"]), job_records=len(jobs),
                      job_tools=Counter(j["tool_id"] for j in jobs), job_states=Counter(j["state"] for j in jobs))
    with ZipFile(args.root / "prior-study/supplementary-data.zip") as z:
        dropped = json.loads(z.read("paper/supplementary-data/sapporo-omitted-pair.json"))
    seq = json.loads((args.root / "prior-study/sequencing/native-references.json").read_text(encoding="utf-8"))
    local = dict(evaluation_accessions=sorted(seq["evaluation"]), intervention=dropped["intervention"],
                 case=dropped["case"], archived_native_pairs=dropped["original_consumer"]["outputs"]["1P"]["records"],
                 changed_pairs=dropped["changed_consumer"]["outputs"]["1P"]["records"],
                 native_qc_inputs=dropped["original_consumer"]["qc_totals"],
                 changed_qc_inputs=dropped["changed_consumer"]["qc_totals"],
                 old_certificate_on_changed_bytes=dropped["old_certificate_valid_on_changed_bytes"],
                 fresh_retained_read_verdict=dropped["new_decision"], fresh_certificate_valid=dropped["new_certificate_valid"])
    result = dict(sapporo_public=sapporo, galaxy_public=galaxy, local_controlled_sequencing=local)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
