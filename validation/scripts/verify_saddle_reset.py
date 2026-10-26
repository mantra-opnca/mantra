#!/usr/bin/env python3
"""Assert what `validation/saddle_reset/README.md` states about its reports (issue #286), so a
rerun cannot leave the page describing an older run.

    python3 validation/scripts/verify_saddle_reset.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

EXPECTED_ANALYTIC = {
    ("strict_saddle", "escape"): "no_negative_curvature_to_tolerance",
    ("strict_saddle", "audit"): "negative_curvature_remains",
    ("strict_saddle", "escape, observed Hessian replaced by the identity (wrong implementation)"):
        "no_negative_curvature_to_tolerance",
    ("positive_quadratic", "escape"): "no_negative_curvature_to_tolerance",
    ("null_direction", "escape"): "near_flat",
    ("higher_order_saddle", "escape"): "near_flat",
    ("repeated_eigenvalue", "escape"): "near_flat",
    ("chain", "escape, max_resets 0"): "negative_curvature_remains",
    ("chain", "escape, max_resets 1"): "negative_curvature_remains",
    ("chain", "escape, max_resets 3"): "no_negative_curvature_to_tolerance",
}
# Every optimizer the audit supports that converges within the budget after the escape; the
# Euclidean comparator reaches the reference but runs out of iterations.
CONVERGING = {"rtr", "rbfgs", "bfgs", "lbfgs", "natural-gradient", "fisher"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "saddle_reset"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())
    claims = []

    def claim(text, holds):
        claims.append((text, bool(holds)))

    claim("every independent check passes", oracle["passed"])
    analytic = {(r["case"], r["run"]): r for r in study["analytic"]}
    for key, outcome in EXPECTED_ANALYTIC.items():
        claim(f"analytic {key[0]} ({key[1]}) ends `{outcome}`",
              analytic[key]["saddle_audit"]["outcome"] == outcome)
    wrong = analytic[("strict_saddle", "escape, observed Hessian replaced by the identity (wrong implementation)")]
    claim("a positive-definite stand-in for the observed Hessian does not see the saddle and "
          "leaves the point where it was",
          wrong["saddle_audit"]["resets_attempted"] == 0 and wrong["final_point"] == wrong["start"])
    chain = {r["run"]: r for r in study["analytic"] if r["case"] == "chain"}
    claim("the chain needs three accepted resets, one per negative direction, most negative first",
          chain["escape, max_resets 3"]["saddle_audit"]["resets_accepted"] == 3
          and [a["smallest_eigenvalue"] for a in chain["escape, max_resets 3"]["saddle_audit"]["audits"][:3]]
          == [-6.0, -4.0, -2.0])
    claim("a reset budget is never renewed: max_resets 0, 1 and 3 attempt exactly that many",
          all(chain[f"escape, max_resets {n}"]["saddle_audit"]["resets_attempted"] == n for n in (0, 1, 3)))
    orthogonal = next(r for r in study["analytic"] if r["case"] == "orthogonal_gradient")
    claim("a gradient orthogonal to the negative direction tries both signs",
          orthogonal["saddle_audit"]["audits"][0]["tied_sign"]
          and {t["sign"] for t in orthogonal["saddle_audit"]["audits"][0]["trials"]} == {1, -1})

    s3 = study["s3"]
    tolerances = s3["tolerances"]
    claim("without the audit the S3 start is accepted as converged more than 200 NLL units above "
          "the reference minimum",
          s3["without_audit"]["converged"]
          and s3["without_audit"]["objective"] > s3["best_reference_objective"] + 200)
    for escape in s3["escapes"]:
        name = escape["optimizer"]
        audit = escape["with_escape"]["saddle_audit"]
        first = audit["audits"][0]
        claim(f"{name}: the first audit detects the negative curvature, -270.2 along "
              "(log KA, log KE) = (+-1, -+1)/sqrt 2",
              first["classification"] == "negative_curvature_detected"
              and abs(first["smallest_eigenvalue"] + 270.2) < 0.1)
        claim(f"{name}: one reset is accepted and the fit reaches a reference twin within the "
              "preregistered objective, rate and prediction tolerances",
              audit["resets_accepted"] == 1
              and escape["objective_relative_difference"] <= tolerances["objective_relative"]
              and escape["rate_relative_difference"] <= tolerances["rate_relative"]
              and escape["prediction_relative_difference"] <= tolerances["prediction_relative"])
        if name in CONVERGING:
            claim(f"{name}: converged after the escape", escape["with_escape"]["converged"])
    euclidean = next(e for e in s3["escapes"] if e["optimizer"] == "euclidean")
    claim("euclidean: escapes but uses the whole budget, so its final point is not audited",
          not euclidean["with_escape"]["converged"]
          and euclidean["with_escape"]["saddle_audit"]["outcome"] == "not_audited")
    information = s3["information_metric"]["saddle_audit"]
    claim("the information metric reports it is singular instead of hiding the saddle, and "
          "nothing moves",
          information["outcome"] == "inconclusive"
          and information["audits"][0]["detail"].startswith("metric_singular")
          and information["resets_attempted"] == 0)
    claim("an audit-only request names the saddle and leaves the fit where it stopped",
          s3["audit_only"]["saddle_audit"]["outcome"] == "negative_curvature_remains"
          and s3["audit_only_point_unchanged"])
    claim("the off path is byte-identical to a default request", s3["off_path_identical"])
    claim("an escape gives the same result on one thread and on four", s3["threads_identical"])

    for control in study["controls"]:
        audit = control["with_escape"]["saddle_audit"]
        claim(f"{control['id']}: no reset is accepted and the point is the one the fit reports "
              "without the audit",
              audit["resets_accepted"] == 0 and control["point_unchanged"])
        claim(f"{control['id']}: the audit does not report negative curvature",
              audit["outcome"] not in ("negative_curvature_remains", "negative_curvature_unconfirmed"))
    controls = {c["id"]: c for c in study["controls"]}
    claim("S1's exact null reads as near flat against its reference (issue #297), not as a saddle",
          controls["S1"]["with_escape"]["saddle_audit"]["outcome"] == "near_flat")

    if args.mode == "full":
        comparison = json.loads((layer / "reports" / "comparison.json").read_text())
        claim("no comparison child failed (every run is in its denominator)",
              comparison["child_failures"] == [])
        cases = {c["case"]: c for c in comparison["cases"]}

        def row(case, stratum, optimizer, arm):
            return next(r for r in cases[case]["summary"] if r["stratum"] == stratum
                        and r["optimizer"] == optimizer and r["arm"] == arm)

        for case in cases.values():
            starts = {"constructed": len(case["populations"]),
                      "natural": len(case["populations"]) * case["natural_starts"]}
            claim(f"{case['case']}: every summary row counts every start",
                  all(r["runs"] == starts[r["stratum"]] for r in case["summary"]))
        for case, optimizers in (("s3", ("rtr", "bfgs")), ("ode", ("rtr",))):
            for optimizer in optimizers:
                plain = row(case, "constructed", optimizer, "no_reset")
                escape = row(case, "constructed", optimizer, "curvature_escape")
                claim(f"{case} {optimizer}: from every constructed start the plain fit recovers nothing and "
                      "the escape recovers every one",
                      plain["successes"] == 0 and escape["successes"] == escape["runs"])
                claim(f"{case} {optimizer}: the restart arms spend the whole budget, the escape a fraction of it",
                      all(row(case, "constructed", optimizer, arm)["mean_iterations"] == 200
                          for arm in ("chart_jitter", "metric_ball"))
                      and escape["mean_iterations"] <= 0.2 * 200)
                claim(f"{case} {optimizer}: the directional baseline recovers every constructed start too",
                      row(case, "constructed", optimizer, "directional_baseline")["successes"] == escape["runs"])
        for case in ("s3", "ode"):
            plain = row(case, "natural", "rtr", "no_reset")
            escape = row(case, "natural", "rtr", "curvature_escape")
            directional = row(case, "natural", "rtr", "directional_baseline")
            claim(f"{case}: every natural rtr start reaches a reference twin with no audit, and the audit "
                  "finds no negative curvature to escape",
                  plain["successes"] == plain["runs"] and escape["resets_accepted"] == 0
                  and row(case, "natural", "rtr", "audit_only")["negative_curvature_remains"] == 0)
            claim(f"{case}: from a minimum the directional baseline costs iterations the escape does not",
                  directional["mean_iterations"] > escape["mean_iterations"])
        plain = row("s3", "natural", "bfgs", "no_reset")
        audit = row("s3", "natural", "bfgs", "audit_only")
        escape = row("s3", "natural", "bfgs", "curvature_escape")
        claim("s3 bfgs natural starts mostly fail (under 10% succeed), and the escape does not change that",
              plain["successes"] < 0.1 * plain["runs"] and escape["successes"] == plain["successes"])
        claim("s3 bfgs: the audit reads negative curvature at 66 natural exits and the escape resets each",
              audit["negative_curvature_remains"] == 66 and escape["resets_accepted"] == 66)
        claim("s3 bfgs: the restart arms reach the minimum a few more times, with intervals that overlap "
              "the plain fit's",
              all(plain["successes"] < row("s3", "natural", "bfgs", arm)["successes"]
                  and row("s3", "natural", "bfgs", arm)["success_interval"][0] <= plain["success_interval"][1]
                  for arm in ("chart_jitter", "metric_ball")))
        s4 = next(c for c in study["controls"] if c["id"] == "S4")
        claim("S4 does not converge within the budget, so its audit never runs",
              s4["with_escape"]["saddle_audit"]["outcome"] == "not_audited")

    failed = [text for text, holds in claims if not holds]
    for text in failed:
        print(f"FAIL {text}", file=sys.stderr)
    print(f"{len(claims) - len(failed)} of {len(claims)} claims hold")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
