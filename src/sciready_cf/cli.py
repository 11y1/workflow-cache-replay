"""CLI for the v2 active-verification study."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sciready-cf")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("command", nargs="?", default="status", choices=("status", "prepare", "validate", "freeze", "evidence", "evaluate", "prepare-jobs", "operations", "external"))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--partition", choices=("fit", "select", "evaluate"), default="evaluate")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(range(9)))
    parser.add_argument("--cost-budget", action="store_true", help="secondary frozen-cost budget; --budgets selects levels 0 through 8")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--freeze-file", type=Path)
    parser.add_argument("--holdout-workflow")
    parser.add_argument("--holdout-view")
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("--ablation", choices=("one_step", "fieldwise_cost", "no_prerequisites", "no_compression", "fit_prior"))
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0: parser.error("--limit must be positive")
    if args.repeats <= 0 or any(b < 0 or b > 8 for b in args.budgets): parser.error("invalid repeat count or budget")
    root = args.root.resolve()
    base = root / "data/active" / ("pilot" if args.pilot else "main")
    results = root / "runs/active"
    from .active.io import read
    if args.command == "status":
        result = {"study": "active-verification-v2", "dataset": read(base / "manifest.json") if (base / "manifest.json").exists() else None,
                  "frozen": (results / "freeze.json").exists(), "job_data": (root / "data/active/jobs/public/jobs.json").exists(), "model_api_calls": 0}
    elif args.command == "prepare":
        from .active.benchmark import build
        result = build(root, pilot=args.pilot)
    elif args.command == "validate":
        from .active.validation import validate_dataset
        result = validate_dataset(base, methods=tuple(args.methods or ("CAV-Plan", "EC2", "full_audit")), limit=args.limit,
                                  output=args.output or results / ("pilot-validation.json" if args.pilot else "data-validation.json"))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0 if result["passed"] else 1
    elif args.command == "freeze":
        from .active.selection import freeze
        result = freeze(base, args.output or args.freeze_file or results / "freeze.json",
                        holdout_workflow=args.holdout_workflow, holdout_view=args.holdout_view)
    elif args.command == "evaluate":
        from .active.evaluation import evaluate
        result = evaluate(base, args.freeze_file or results / "freeze.json", args.output or results / (args.partition + ".jsonl"),
                          partition=args.partition, methods=tuple(args.methods or ("CAV-Plan", "static", "EC2")),
                          budgets=tuple(args.budgets), limit=args.limit, ablation=args.ablation, holdout_only=args.holdout_only,
                          cost_budget=args.cost_budget)
    elif args.command == "evidence":
        from .active.evaluation import evidence_analysis
        result = evidence_analysis(base, args.output or results / "evidence.json", partition=args.partition, limit=args.limit,
                                   freeze_path=args.freeze_file or results / "freeze.json")
    elif args.command == "prepare-jobs":
        from .active.operations import prepare
        result = prepare(root)
    elif args.command == "operations":
        from .active.operations import run
        result = run(root, repeats=args.repeats, methods=tuple(args.methods or ("always_rerun", "full_audit", "static", "EC2", "CAV-Plan")), output=args.output)
    else:
        from .active.external import run
        audits = run(root, output=args.output)
        result = {"families": len(audits), "valid_certificates": sum(a["valid"] for a in audits)}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__": raise SystemExit(main())
