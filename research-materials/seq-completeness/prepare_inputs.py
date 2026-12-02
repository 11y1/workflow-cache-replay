"""Prepare eligible candidate bundles independently of the benchmark's reference builder."""
import argparse
import csv
import io
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new input/candidate tree")
    parser.add_argument("--cached-prefixes", type=Path, help="copy ACCESSION/NAME.fastq.gz instead of downloading")
    parser.add_argument("--accession", help="prepare one of the six archived accessions (e.g., for a pilot)")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    root, tools, out = (p.resolve() for p in (args.bundle_root, args.tools, args.out))
    prior = root / "prior-study/sequencing"
    run.load_implementation(root)
    run.check_tools(tools)
    sys.path.insert(0, str(prior))
    from run_native import fetch_prefix
    references = json.loads((prior / "native-references.json").read_bytes())["evaluation"]
    if args.accession not in [None, *references]:
        parser.error("unknown accession")
    with ZipFile(root / "prior-study/supplementary-data.zip") as z:
        rows = list(csv.DictReader(io.StringIO(z.read("paper/supplementary-data/input-files.tsv").decode()), delimiter="\t"))
    out.mkdir(parents=True, exist_ok=False)
    for accession, ref in references.items():
        if args.accession and accession != args.accession:
            continue
        source = out / accession
        source.mkdir()
        inputs = [r for r in rows if r["accession"] == accession]
        run.require({r["name"]: r["sha256"] for r in inputs} == ref["request"]["inputs"], "input manifest differs")
        for row in inputs:
            target = source / row["name"]
            if args.cached_prefixes:
                shutil.copyfile(args.cached_prefixes / accession / row["name"], target)
            else:
                print(f"{accession}  {row['records']} records  {row['source_url']}", flush=True)
                fetch_prefix(row, target)
            run.require(run.digest_file(target) == row["sha256"], "source prefix differs " + row["name"])
        case = run.ext.Case("sapporo", source / "clean", source, ref["request"])
        receipt = run.rerun(case, case.bundle, tools)
        run.validate_native(receipt, case.request)
        score = run.score(case, ref, run.ext.consume(case)["value"])
        print(f"{accession}  {len(score['trimmed_sha256'])} archived output digests matched", flush=True)


if __name__ == "__main__":
    main()
