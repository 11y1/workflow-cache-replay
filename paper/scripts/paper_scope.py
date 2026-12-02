"""Repeat the S2 omitted-pair experiment on a temporary copy of DRR018436."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from sciready_cf.active import external_workflows as ext
from sciready_cf.active.costs import CertificateCost
from sciready_cf.active.io import read


def main(output=None):
    archive = ROOT / "runs/active/fgcs-submission-core-20261024"
    record = next(r for r in read(archive / "sapporo-cases.json")["cases"]
                  if r["id"] == "DRR018436/clean")
    request = record["request"]
    case = ext.sapporo_case_from_record(ROOT / "data/active/sapporo-independent", record)
    policy = read(archive / "sapporo-freeze.json")["policies"]["cold"]
    cost = policy["calibration"]
    economic = dict(rerun=cost["rerun_s"], reuse=cost["reuse_s"], future_plan=0.0,
                    certificate=CertificateCost.from_dict(cost["certificate_cost"]))

    def observe(candidate):
        audit, context = ext.audit(candidate, "CAV-Plan", costs=cost["costs"], economic=economic,
                                   order=policy["static"]["order"], return_context=True)
        return audit, ext.consume(candidate, context)["value"]

    original, before = observe(case)
    assert original["decision"] == "accept" and original["certificate"]["valid"]
    assert before == record["expected_value"]
    with TemporaryDirectory(prefix="sapporo-omitted-pair-") as folder:
        bundle = Path(folder)
        for name in ["invocation.json", *request["outputs"].values(), *request["qc_reports"]]:
            shutil.copyfile(case.bundle / name, bundle / name)
        for part in ("1P", "2P"):
            path = bundle / request["outputs"][part]
            lines = path.read_bytes().splitlines(keepends=True)
            assert len(lines) > 4 and len(lines) % 4 == 0
            path.write_bytes(b"".join(lines[:-4]))
        changed = ext.Case("sapporo", bundle, case.sources, request)
        try:
            old_valid = ext.verify(changed, original["observations"], original["decision"])["valid"]
        except ValueError as exc:
            if str(exc) != "external_certificate_mismatch":
                raise
            old_valid = False
        fresh, after = observe(changed)

    assert not old_valid and fresh["decision"] == "accept" and fresh["certificate"]["valid"]
    assert after["qc_totals"] == before["qc_totals"]
    for part in ("1P", "2P"):
        assert after["outputs"][part]["records"] + 1 == before["outputs"][part]["records"]
    result = dict(case=record["id"], policy="frozen cold CAV-Plan",
                  intervention="drop final paired record from 1P and 2P",
                  old_certificate_valid_on_changed_bytes=old_valid, original_decision=original["decision"],
                  new_decision=fresh["decision"], new_certificate_valid=fresh["certificate"]["valid"],
                  original_consumer=before, changed_consumer=after,
                  equals_archived_native_consumer=(after == record["expected_value"]))
    target = Path(output) if output is not None else ROOT / "paper/supplementary-data/sapporo-omitted-pair.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    formatted = json.dumps(result, indent=2)
    target.write_text(formatted + "\n", encoding="utf-8", newline="\n")
    print(formatted)


if __name__ == "__main__":
    main()
