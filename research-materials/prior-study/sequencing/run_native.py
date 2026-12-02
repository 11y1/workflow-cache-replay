"""Rerun one archived evaluation request from its public ENA read prefixes."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiment/code/src"))
from sciready_cf.active import external_workflows as ext
from sciready_cf.active.costs import CertificateCost
from sciready_cf.active.external_replay import rerun


def archive_bytes(name):
    with ZipFile(HERE.parent / "supplementary-data.zip") as archive:
        return archive.read("paper/supplementary-data/" + name)


def fetch_prefix(row, destination):
    """Copy exactly N original four-line records and recreate their archival gzip."""
    with urlopen(row["source_url"], timeout=60) as response:
        with gzip.GzipFile(fileobj=response) as reads, destination.open("xb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=9, mtime=0) as prefix:
                for _ in range(int(row["records"])):
                    header, seq, plus, qual = (reads.readline() for _ in range(4))
                    if not (header.startswith(b"@") and plus.startswith(b"+")
                            and qual.endswith(b"\n") and len(seq.rstrip()) == len(qual.rstrip())):
                        raise ValueError("Short or malformed FASTQ source: " + row["source_url"])
                    prefix.write(header + seq + plus + qual)


def check_digest(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} (expected {expected})")


def omitted_pair(case, policy, bundle):
    economic = dict(rerun=policy["rerun_s"], reuse=policy["reuse_s"], future_plan=0.0,
                    certificate=CertificateCost.from_dict(policy["certificate_cost"]))

    def audit(candidate):
        result, context = ext.audit(candidate, "CAV-Plan", costs=policy["costs"],
                                    economic=economic, order=policy["order"], return_context=True)
        if result["decision"] != "accept" or not result["certificate"]["valid"]:
            raise ValueError("The frozen policy did not issue a replayed acceptance")
        return result, ext.consume(candidate, context)["value"]

    original, before = audit(case)
    bundle.mkdir()
    outputs = case.request["outputs"]
    for name in ["invocation.json", *outputs.values(), *case.request["qc_reports"]]:
        shutil.copyfile(case.bundle / name, bundle / name)
    for part in ("1P", "2P"):
        path = bundle / outputs[part]
        lines = path.read_bytes().splitlines(keepends=True)
        if len(lines) < 8 or len(lines) % 4:
            raise ValueError("Expected complete paired FASTQ records")
        path.write_bytes(b"".join(lines[:-4]))
    changed = ext.Case("sapporo", bundle, case.sources, case.request)
    try:
        old_valid = ext.verify(changed, original["observations"], original["decision"])["valid"]
    except ValueError as exc:
        if str(exc) != "external_certificate_mismatch":
            raise
        old_valid = False
    fresh, after = audit(changed)
    results = dict(old_certificate_valid_on_changed_bytes=old_valid,
                   original_decision=original["decision"], new_decision=fresh["decision"],
                   new_certificate_valid=fresh["certificate"]["valid"],
                   original_consumer=before, changed_consumer=after,
                   equals_archived_native_consumer=after == before)
    archived = json.loads(archive_bytes("sapporo-omitted-pair.json"))
    if any(value != archived[key] for key, value in results.items()):
        raise ValueError("The omitted-pair outcome differs from the archived experiment")
    return results


def main():
    references = json.loads((HERE / "native-references.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accession", choices=sorted(references["evaluation"]), default="DRR018436")
    parser.add_argument("--tools", type=Path, required=True, help="parent of FastQC and Trimmomatic-0.38")
    parser.add_argument("--out", type=Path, required=True, help="new directory for this execution")
    parser.add_argument("--prefix-dir", type=Path, help="use the two archived prefix files in this directory")
    parser.add_argument("--omitted-pair", action="store_true", help="repeat the S2 DRR018436 intervention")
    args = parser.parse_args()
    if args.omitted_pair and args.accession != "DRR018436":
        parser.error("--omitted-pair uses DRR018436")
    tools = args.tools.resolve()
    for name in ("FastQC/uk/ac/babraham/FastQC/FastQCApplication.class",
                 "Trimmomatic-0.38/trimmomatic-0.38.jar", "Trimmomatic-0.38/adapters/TruSeq2-PE.fa"):
        if not (tools / name).is_file():
            parser.error(f"missing {tools / name}")
    if not shutil.which("java"):
        parser.error("java must be on PATH")
    ref = references["evaluation"][args.accession]
    rows = csv.DictReader(io.StringIO(archive_bytes("input-files.tsv").decode("utf-8")), delimiter="\t")
    files = [row for row in rows if row["accession"] == args.accession]
    if {r["name"]: r["sha256"] for r in files} != ref["request"]["inputs"]:
        raise ValueError("The input manifest and frozen request disagree")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources = args.prefix_dir.resolve() if args.prefix_dir else out / "inputs"
    if not args.prefix_dir:
        sources.mkdir()
    for row in files:
        path = sources / row["name"]
        if not args.prefix_dir:
            print(f"Fetching {row['records']} records from {row['source_url']}", flush=True)
            fetch_prefix(row, path)
        check_digest(path, row["sha256"])
    case = ext.Case("sapporo", out / "native", sources, ref["request"])
    receipt = rerun(case, case.bundle, tools)
    for name, digest in ref["trimmed_sha256"].items():
        check_digest(case.bundle / name, digest)
    checks = ext.reference(case)
    consumer = ext.consume(case)["value"]
    if not checks["valid"] or consumer != ref["consumer"]:
        raise ValueError("Native output failed the retained-read checks or differed from the archived consumer")
    report = dict(accession=args.accession, status=receipt["status"], trimmed_sha256=ref["trimmed_sha256"],
                  reference=checks, consumer=consumer)
    if args.omitted_pair:
        report["omitted_pair"] = omitted_pair(case, references["cold_policy"], out / "omitted-pair")
    formatted = json.dumps(report, indent=2)
    (out / "comparison.json").write_text(formatted + "\n", encoding="utf-8")
    print(formatted)


if __name__ == "__main__":
    main()
