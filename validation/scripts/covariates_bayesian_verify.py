#!/usr/bin/env python3
"""Asserts what `validation/covariates_bayesian`'s pages state of their reports (issues #379, #368).

Every tier: each arm ran, was skipped by name or is a counted failure; the decision leaf's
selected set is the summaries'; the bank's full model agrees with the exact one; the catalog group
LASSO (`mantra fit --optimizer group-lasso`) is the path's solution at the same penalty, converged
on its proximal condition, named `lasso(LaplaceContinuous)`, with its uncertainty refused and no
penalty of the path left without a fit; the prior predictive grid's chosen settings. The full tier
adds the calibration verdicts and the protocol's digest.
"""

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_tier  # noqa: E402
from covariates_bayesian_common import read_json  # noqa: E402

LAYER = "validation/covariates_bayesian"


def check(condition, message):
    if not condition:
        raise SystemExit(f"covariates_bayesian: {message}")


def study(report, mode):
    arms = set(report["arms"])
    for r in report["replicates"]:
        where = f"{r['cell']} replicate {r['replicate']}"
        check("inputs" not in r["failures"], f"{where}: the inputs failed: {r['failures'].get('inputs')}")
        accounted = set(r["arms"]) | set(r["failures"]) | set(r["skipped"])
        check(arms <= accounted, f"{where}: unaccounted arms {sorted(arms - accounted)}")
        if mode == "smoke":
            check(not r["failures"], f"{where}: failures {r['failures']}")
        for name, arm in r["arms"].items():
            if "decision_selected" in arm:
                mine = sorted(p for p, e in arm["estimates"].items() if e["selected"])
                check(mine == arm["decision_selected"], f"{where} {name}: `postre decide` selected "
                      f"{arm['decision_selected']}, the summaries {mine}")
        if {"exact_ffem", "bank_ffem"} <= set(r["arms"]):
            exact, bank = r["arms"]["exact_ffem"]["estimates"], r["arms"]["bank_ffem"]["estimates"]
            worst = max(abs(exact[p]["estimate"] - bank[p]["estimate"]) / exact[p]["sd"] for p in exact
                        if exact[p].get("sd"))
            # Held on the smoke cell; the full tier reports the distance per cell.
            check(mode != "smoke" or worst < 0.5, f"{where}: the bank's full model is {worst:.2f} standard errors from the exact one")
        lasso = r["arms"].get("lasso")
        if lasso:
            c = lasso["catalog"]
            # A penalty with no fit is a finding of the full tier, counted in its table.
            check(mode != "smoke" or lasso["path_failures"] == 0, f"{where}: {lasso['path_failures']} path penalties have no fit")
            check(c["converged"], f"{where}: the catalog group LASSO did not meet its proximal condition")
            check(c["objective"] == "lasso(LaplaceContinuous)", f"{where}: objective {c['objective']}")
            check(c["uncertainty_unavailable"], f"{where}: a penalized fit reported an uncertainty")
            check(c["selected"] == c["path_selected"], f"{where}: catalog groups {c['selected']}, "
                  f"path {c['path_selected']}")
            check(c["largest_coefficient_difference"] < 1e-3 and abs(c["likelihood"] - c["path_likelihood"]) < 1e-2
                  and abs(c["penalty"] - c["path_penalty"]) < 1e-2,
                  f"{where}: the catalog fit is not the path's solution ({c})")
    for cell in report["cells"]:
        for m in cell["metrics"]:
            check(m["planned"] == cell["replicates"], f"{cell['cell']} {m['arm']}: denominator")


def prior_grid(grid):
    chosen = grid["chosen"]
    at = next(r for r in grid["regularized_horseshoe"] if r["setting"] == chosen["tau0"])
    check(0.05 <= at["q50"]["median"] <= 0.25, "the horseshoe's chosen global scale is not near 10% sparsity")
    at = next(r for r in grid["bayesian_group_lasso"] if r["setting"] == chosen["lambda2_mean"])
    check(0.03 <= at["q50"]["median"] <= 0.25, "the group LASSO's chosen rate is not near 10% sparsity")


def sbc(report, mode):
    for name, arm in report["arms"].items():
        check(arm["ranked"] == arm["replicates"] or arm["failed"], f"sbc {name}: unranked replicates unnamed")
        check(arm["short_of_kept"] == 0, f"sbc {name}: a replicate kept fewer than its thinned draws")
        if mode == "full":
            outside = [q for q, u in arm["uniformity"].items() if not u["passes"]]
            if name == "control":
                check(outside, "sbc: the control passed, so the criterion detects nothing")
            else:
                check(not outside, f"sbc {name}: outside the band: {outside}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root).resolve() / LAYER
    report = read_json(evidence_tier.report_path(layer / "reports", "study", args.mode))
    study(report, args.mode)
    prior_grid(read_json(layer / "reports" / "prior_grid.json"))
    sbc(read_json(evidence_tier.report_path(layer / "reports", "sbc", args.mode)), args.mode)
    if args.mode == "full":
        protocol = layer / "protocol.json"
        digest = hashlib.sha256(protocol.read_bytes()).hexdigest()
        check(report.get("protocol_sha256") == digest, "the study did not run under the committed protocol")
    print(f"covariates_bayesian {args.mode}: verified")


if __name__ == "__main__":
    main()
