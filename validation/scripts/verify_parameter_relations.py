#!/usr/bin/env python3
"""Hold `validation/parameter_relations/`'s report to what its page states (issue #98).

    python3 validation/scripts/verify_parameter_relations.py [ROOT] --mode smoke|full

Both tiers: every scenario's every arm has its replicates, each with a convergence verdict or a
named failure, and every dependent a relation fit reports carries its relation's tag. The full tier
is also held to the tolerances the driver declared before its first run (`TOLERANCES`, copied into
the report): each relation arm converges, each dependent's standard error covers at the declared
rate, its estimate is unbiased within the declared share, the likelihood ratios follow their laws,
`ge` reaches the boundary on about half the replicates, and the flip-flop fits are the same fits in
hours and in minutes.
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
ROOT = Path(args.root).resolve()

sys.argv = [sys.argv[0], str(ROOT), "--mode", args.mode, "--no-figure"]
import render_parameter_relations as page  # noqa: E402

REPORT = page.REPORT
SC = page.SC
TOL = page.TOL
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


DEPENDENTS = {
    ("flipflop", "ratio_h"): ("Ka", "derived"), ("flipflop", "difference_h"): ("Ka", "derived"),
    ("flipflop", "ratio_min"): ("Ka", "derived"),
    ("flipflop", "difference_min"): ("Ka", "derived"),
    ("sigma_equal", "same"): ("S2", "tied_to"), ("sigma_equal", "ge"): ("S2", "derived"),
    ("sigma_equal", "gt"): ("S2", "derived"), ("sigma_factor", "factor"): ("S2", "derived"),
    ("theta_factor", "factor"): ("CL_B", "derived"),
    ("omega_factor", "factor"): ("omega_variance[ETA_KA]", "derived"),
}

for name, scenario in SC.items():
    for arm, records in scenario["arms"].items():
        check(len(records) == REPORT["replicates"], f"{name}/{arm}: {len(records)} replicates")
        for record in records:
            check("converged" in record or "failure" in record,
                  f"{name}/{arm} #{record['replicate']}: no verdict")
for (name, arm), (parameter, kind) in DEPENDENTS.items():
    for record in SC[name]["arms"][arm]:
        if "derivations" in record:
            check(record["derivations"].get(parameter) == kind,
                  f"{name}/{arm} #{record['replicate']}: {parameter} tagged "
                  f"{record['derivations'].get(parameter)}, not {kind}")

if args.mode == "full":
    for (name, arm), (parameter, _) in DEPENDENTS.items():
        s = page.arm_summary(SC[name]["arms"][arm], parameter,
                             SC[name]["truth"][parameter],
                             60.0 if arm.endswith("_min") else 1.0)
        check(s["converged"] / s["n"] >= TOL["relation_convergence_min"],
              f"{name}/{arm}: converged {s['converged']}/{s['n']}")
        if (name, arm) in {("sigma_equal", "ge"), ("sigma_equal", "gt"), ("sigma_equal", "same")}:
            continue
        low, high = TOL["coverage_band"]
        check(low <= s["coverage"] <= high, f"{name}/{arm}: coverage {s['coverage']:.3f}")
        check(abs(s["relative_bias"]) <= TOL["relative_bias_max"],
              f"{name}/{arm}: relative bias {s['relative_bias']:+.3f}")
    low, high = TOL["lr_exceedance_band"]
    for constrained, control, scenario in [("same", "untied", "sigma_equal"),
                                           ("factor", "untied", "theta_factor")]:
        lr = page.likelihood_ratios(SC[scenario]["arms"][constrained],
                                    SC[scenario]["arms"][control])
        exceed = sum(1 for x in lr if x > page.CHI2_95) / max(1, len(lr))
        check(low <= exceed <= high, f"{scenario} {constrained}: LR exceedance {exceed:.3f}")
    lr_ge = page.likelihood_ratios(SC["sigma_equal"]["arms"]["ge"],
                                   SC["sigma_equal"]["arms"]["untied"])
    exceed = sum(1 for x in lr_ge if x > page.MIXTURE_95) / max(1, len(lr_ge))
    check(low <= exceed <= high, f"sigma_equal ge: LR exceedance {exceed:.3f}")
    ge = SC["sigma_equal"]["arms"]["ge"]
    at = sum(1 for r in ge if r.get("converged") and r["estimates"]["D"] < 1e-4) / len(ge)
    low, high = TOL["ge_boundary_share_band"]
    check(low <= at <= high, f"sigma_equal ge: boundary share {at:.3f}")
    for form in ("ratio", "difference", "untied"):
        for a, b in zip(SC["flipflop"]["arms"][f"{form}_h"], SC["flipflop"]["arms"][f"{form}_min"]):
            if a.get("converged") and b.get("converged"):
                change = abs(a["estimates"]["Ka"] - 60.0 * b["estimates"]["Ka"]) / a["estimates"]["Ka"]
                check(change < 1e-8, f"flipflop {form} #{a['replicate']}: Ka moved {change:.2e} "
                                     "between hours and minutes")
            check(a.get("converged") == b.get("converged"),
                  f"flipflop {form} #{a['replicate']}: convergence differs between units")

if failures:
    for message in failures:
        print(f"FAIL {message}")
    sys.exit(1)
print(f"parameter relations ({args.mode}): every check holds")
