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


# What section 6 of the page states of the recorded run.
LASSO_AGREEMENT = {"same": 31, "same_with_a_negligible_group": 1, "higher_objective": 4}


def study(report, mode):
    arms = set(report["arms"])
    lasso_agreement = dict.fromkeys(LASSO_AGREEMENT, 0)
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
            gap = c["likelihood"] + c["penalty"] - c["path_likelihood"] - c["path_penalty"]
            same = (c["largest_coefficient_difference"] < 1e-3 and abs(c["likelihood"] - c["path_likelihood"]) < 1e-2
                    and abs(c["penalty"] - c["path_penalty"]) < 1e-2)
            if mode == "smoke":
                check(c["selected"] == c["path_selected"], f"{where}: catalog groups {c['selected']}, "
                      f"path {c['path_selected']}")
                check(same, f"{where}: the catalog fit is not the path's solution ({c})")
            elif same:
                # At a penalty where a group enters, a group of negligible norm is the same solution.
                lasso_agreement["same"] += 1
                lasso_agreement["same_with_a_negligible_group"] += c["selected"] != c["path_selected"]
            else:
                # Issue #392: the catalog fit starts its mode searches cold; a subject with two
                # conditional modes then gives it another, higher, objective at the same parameters.
                check(gap > 0.0, f"{where}: the catalog fit is below the path's solution by {-gap}")
                lasso_agreement["higher_objective"] += 1
    if mode == "full":
        check(lasso_agreement == LASSO_AGREEMENT, f"the catalog fits against the path: {lasso_agreement}, "
              f"the page states {LASSO_AGREEMENT}")
    for cell in report["cells"]:
        for m in cell["metrics"]:
            check(m["planned"] == cell["replicates"], f"{cell['cell']} {m['arm']}: denominator")
    if mode == "full":
        findings(report)


def findings(report):
    """What "Findings and decision" states of the recorded run."""
    runs = report["replicates"]
    check(len(runs) == 47 and len(report["cells"]) == 15, "47 datasets over 15 cells")
    check(sum(len(r["failures"]) for r in runs) == 120 and sum(len(r["arms"]) for r in runs) == 407,
          "120 failures against 407 arms that ran")
    of = lambda cell, arm: next(m for m in cell["metrics"] if m["arm"] == arm)  # noqa: E731
    priors = ["direct_rhs_gibbs", "direct_bgl_gibbs"]
    type_1 = [of(c, a)["type_1"] for c in report["cells"] for a in priors]
    check(max(type_1) <= 0.05 and sum(all(of(c, a)["type_1"] == 0 for a in priors) for c in report["cells"]) == 12,
          "the priors' Type 1 error")
    small = [c for c in report["cells"] if c["subjects"] == 12]
    full = [of(c, a)["type_1"] for c in small for a in ("exact_ffem", "native_frem") if c["share_nonzero"] > 0]
    check(min(full) >= 0.42 and max(full) <= 0.73, f"the estimators' Type 1 error at 12 subjects: {full}")
    for c in small:
        if c["share_nonzero"] >= 0.5:
            check(all(of(c, a)["type_2"] == 1 for a in priors), f"{c['cell']}: the priors' Type 2 error")
            check(of(c, "exact_ffem")["lpd_gain_over_null"]["mean"] < -1e97, f"{c['cell']}: the full model's held-out density")
    paired = [p for p in report["paired"] if p["arm"].startswith("bank_")]
    inside = [p for p in paired if p["median_abs_z"] < 0.5 and 0.8 <= p["median_sd_ratio"] <= 1.25]
    check(len(paired) == 18 and len(inside) == 17, f"paired comparisons inside the tolerance: {len(inside)} of {len(paired)}")
    qualified = lambda arm: [bool(r["arms"][arm]["qualified"]) for r in runs if arm in r["arms"]]  # noqa: E731
    check(qualified("direct_rhs_gibbs") == [False] * 47, "the horseshoe's Gibbs fits' qualification")
    check(sum(qualified("direct_bgl_gibbs")) == 17 and len(qualified("direct_bgl_gibbs")) == 47,
          "the group-LASSO prior's Gibbs fits' qualification")
    truth = {c["cell"]: c["truth"] for c in report["cells"]}

    def largest(cell, arm):
        """Mean signed estimate, and share selected, of the effects of size one."""
        rows = [(e["estimate"] * (1 if truth[cell][p]["effect"] > 0 else -1), bool(e.get("selected")))
                for r in runs if r["cell"] == cell and arm in r["arms"]
                for p, e in r["arms"][arm]["estimates"].items() if abs(abs(truth[cell][p]["effect"]) - 1.0) < 1e-9]
        return round(sum(v for v, _ in rows) / len(rows), 2), round(sum(s for _, s in rows) / len(rows), 2)

    stated = {("n12_s10", "direct_rhs_gibbs"): (0.74, 0.33), ("n12_s50", "direct_rhs_gibbs"): (0.05, 0.0),
              ("n12_s70", "direct_rhs_gibbs"): (0.06, 0.0), ("n12_s50", "cossac"): (0.85, 0.83),
              ("n40_s50", "direct_rhs_gibbs"): (1.0, 1.0), ("n300_s50", "direct_rhs_gibbs"): (0.99, 1.0)}
    for (cell, arm), expected in stated.items():
        check(largest(cell, arm) == expected, f"{cell} {arm}: the size-one effects {largest(cell, arm)}, the page states {expected}")
    banks = [r["bank"] for r in runs]
    check(sum(bool(b["built"]) for b in banks) == 41 and sum(bool(b["built"] and b["passed"]) for b in banks) == 13,
          "banks built and passing their check")
    for c in report["cells"]:
        mine = of(c, "direct_rhs_gibbs")["mse"]
        others = [of(c, a)["mse"] for a in ("exact_ffem", "native_frem")]
        check(all(o is None or mine < o for o in others), f"{c['cell']}: the horseshoe's mean-square error")
    gain = {c["cell"]: of(c, "direct_rhs_gibbs")["lpd_gain_over_null"]["mean"] for c in small}
    check([round(gain[k]) for k in ("n12_s10", "n12_s50", "n12_s70")] == [188, 236, -467], f"held-out gains at 12 subjects: {gain}")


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


def stan(report):
    """What the page states of the comparison with Stan (`reports/stan.json`)."""
    import render_covariates_bayesian as render
    rows = render.stan_rows(report)
    check(len(rows) == 12, f"{len(rows)} Stan comparisons, the page states 12")
    for r in rows:
        where = f"{r['design']}, dataset {r['replicate']}, {r['prior']}"
        check(r["stan_r_hat"] < 1.03 and r["stan_divergences"] <= 5, f"{where}: Stan did not sample cleanly")
        # The two starts give one posterior.
        check(abs(r["gibbs"][0] - r["gibbs"][1]) <= 0.02, f"{where}: the two Gibbs starts differ, {r['gibbs']}")
    close = [r for r in rows if r["difference"] <= 0.25]
    check(len(close) == 11 and max(r["difference"] for r in rows) < 0.45,
          f"{len(close)} of 12 comparisons within 0.25 SD, largest {max(r['difference'] for r in rows):.2f}")
    exported = [r for r in rows if r["design"] == "as the study generates" and r["prior"] == render.STAN_PRIORS[0][0]]
    # As recorded: Stan too puts the size-one effects near zero, and agrees with Gibbs and NUTS.
    check(all(r["stan"] <= 0.11 and abs(r["stan"] - g) <= 0.02 for r in exported for g in r["gibbs"] + r["nuts"]),
          "Stan and MANTRA do not agree on the recorded design under the exported prior")
    check(all(r["omega_cl"][0] > 4.0 for r in exported), "the clearance variance is not large under the flat prior")
    proper = [r for r in rows if r["design"] == "as the study generates" and r["prior"] != render.STAN_PRIORS[0][0]]
    check(all(0.3 <= r["stan"] <= 0.4 and 0.35 <= r["gibbs"][0] <= 0.6 for r in proper),
          "the variance prior does not bring the effects partway back")
    both = [r for r in rows if r["design"] != "as the study generates" and r["prior"] != render.STAN_PRIORS[0][0]]
    check(all(0.6 <= r["stan"] <= 0.9 and abs(r["stan"] - r["gibbs"][0]) <= 0.02 and r["stan_selected"] == 3
              and r["gibbs_selected"] == 3 for r in both),
          "the balanced design under the variance prior does not recover the effects as stated")
    flat_balanced = [r for r in rows if r["design"] != "as the study generates" and r["prior"] == render.STAN_PRIORS[0][0]]
    check(all(0.4 <= r["stan"] <= 0.65 for r in flat_balanced), "the balanced design under the flat prior moved")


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
        stan(read_json(layer / "reports" / "stan.json"))
        protocol = layer / "protocol.json"
        digest = hashlib.sha256(protocol.read_bytes()).hexdigest()
        check(report.get("protocol_sha256") == digest, "the study did not run under the committed protocol")
    print(f"covariates_bayesian {args.mode}: verified")


if __name__ == "__main__":
    main()
