#!/usr/bin/env python3
"""Apply the committed go rule to the per-fit solver study's report again (issue #476), and check
what holds at either tier: the rule read is the committed one, no fit changed solver without saying
so, and a choice is the same at every thread count.

    uv run python3 validation/scripts/verify_per_fit_solver.py --mode smoke|full [ROOT]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from per_fit_solver import LAYER, STEM, verdict  # noqa: E402


def check(condition, message):
    if not condition:
        raise SystemExit(f"{LAYER}: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / LAYER
    report = json.loads(evidence_tier.report_path(layer / "reports", STEM, args.mode).read_text())
    rule = json.loads((layer / "per_fit_go_rule.json").read_text())
    check(report["mode"] == args.mode, "the report's tier")
    check(report["rule"] == rule, "the report was judged by the committed rule")
    check(report["verdict"] == verdict(report["rows"], rule), "the verdict follows from the rows")
    optimizers = rule["optimizers"] if args.mode == "full" else ["lbfgs"]
    check([(r["model"], r["optimizer"]) for r in report["rows"]]
          == [(m, o) for kind in ("stiff", "ordinary") for m in rule[kind] for o in optimizers],
          "every declared model under every optimizer")
    for r in report["rows"]:
        name, fit = f"{r['model']} {r['optimizer']}", r["per_fit"]
        if "failed" in fit:
            continue
        choice = fit["choice"]
        check(choice is not None, f"{name}: the choice is recorded")
        ran = (fit["execution"] or {}).get("ode_solver", "declared")
        check(ran == choice["solver"], f"{name}: the solver named is the one that ran")
        if choice.get("restart"):
            check(choice["solver"] == "declared", f"{name}: a restart ends on the declared solver")
        check("choice" not in r["today"] or r["today"]["choice"] is None, f"{name}: a declared solver records none")
        if choice["solver"] == "declared" and "failed" not in r["today"]:
            check(fit["objective"] == r["today"]["objective"] and fit["iterations"] == r["today"]["iterations"],
                  f"{name}: on the declared solver the fit is today's fit")
        for count, at in r["threads"].items():
            check(at["same_result"] and at["choice"] == choice, f"{name}: the same result at {count} threads")
    print(f"{LAYER} per-fit solver ({args.mode}): the report is consistent; "
          + ("every part of the go rule passes" if report["verdict"]["all_pass"] else "the go rule does not pass"))


if __name__ == "__main__":
    main()
