#!/usr/bin/env python3
"""Hold the uncertainty-failure README's prose (issue #106) to its report.

Every claim the page makes in words is asserted here against `reports/study{_smoke}.json` and
`reports/oracle{_smoke}.json`, so a rerun that changes an outcome fails instead of leaving the
page describing an older run. A claim about a scenario the tier does not run is skipped.

    python3 validation/scripts/verify_uncertainty_failure.py [ROOT] --mode smoke|full
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

GEOMETRY = ("geometry_full_observed_laplace_hessian", "geometry_expected_block_product_information")
SIR = ("sir_fitted_block_covariance", "sir_full_observed_geometry", "sir_expected_product_geometry")
OBSERVED = ("geometry_full_observed_laplace_hessian", "sir_fitted_block_covariance", "sir_full_observed_geometry")
EXPECTED = ("geometry_expected_block_product_information", "sir_expected_product_geometry")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "uncertainty_failure"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())
    scenarios = {scenario["id"]: scenario for scenario in study["scenarios"]}
    failures = []

    def claim(text, holds):
        if not holds:
            failures.append(text)

    def outcome(sid, method):
        return scenarios[sid]["methods"][method].get("metric_spectrum", {}).get("outcome")

    def category(sid, method):
        return scenarios[sid]["methods"][method]["covariance"]

    claim("the independent oracle passes every check", oracle["failed"] == 0)
    claim("no method returned no covariance in any scenario",
          all(m["covariance"] != "unavailable" for s in scenarios.values() for m in s["methods"].values()))

    if "S0" in scenarios:
        s0 = scenarios["S0"]
        claim("S0: the fit converged with no boundary diagnostic",
              s0["fit"]["converged"] and not s0["fit"]["boundary_diagnostics"])
        claim("S0: both geometry methods and the two Hessian-based SIR proposals are estimated with no ridge",
              all(category("S0", m) == "estimated" for m in GEOMETRY + SIR[:2])
              and all(s0["methods"][m]["metric_spectrum"]["effective_relative_ridge"] == 0 for m in GEOMETRY + SIR))
        claim("S0: SIR from the expected-product geometry is unqualified only by its under-dispersed proposal",
              s0["methods"]["sir_expected_product_geometry"]["unqualified_because"] in ([], ["sir_proposal_under_dispersed"]))

    if "S1" in scenarios:
        s1 = scenarios["S1"]
        claim("S1: the fit converged", s1["fit"]["converged"])
        claim("S1: every method's metric is rank-deficient and regularized, whether or not it factors as it is (issue #297)",
              all(outcome("S1", m) == "regularized_rank_deficient" for m in GEOMETRY + SIR))
        observed_null = s1["methods"]["geometry_full_observed_laplace_hessian"]["metric_spectrum"]
        claim("S1: the observed Hessian's null is decided by its reference, which resolves it below the rank tolerance (issue #297)",
              observed_null["directions"][0]["sign"] == "numerically_zero"
              and abs(observed_null["directions"][0]["reference_eigenvalue"]) <= observed_null["rank_tolerance"]
              and observed_null["negative"] == 0)
        claim("S1: SIR's resample passes its dOFV test along the null (only the metric and the fit unqualify it)",
              all("d_ofv_cdf_above_chi_square" not in s1["methods"][m]["unqualified_because"]
                  and "sir_final_resample_not_adequate" not in s1["methods"][m]["unqualified_because"]
                  for m in SIR[:2]))
        claim("S1: most SIR candidates fall outside the declared domain",
              all(s1["methods"][m]["sir"]["candidate_counts"]["outside_declared_domain"]
                  > s1["methods"][m]["sir"]["candidate_counts"]["requested"] / 2 for m in SIR))
        claim("S1: no SIR candidate failed its evaluation",
              all(s1["methods"][m]["sir"]["candidate_counts"]["evaluation_failed"] == 0 for m in SIR))

    if "S2" in scenarios:
        s2 = scenarios["S2"]
        claim("S2: the fit converged with boundary diagnostics", s2["fit"]["converged"] and s2["fit"]["boundary_diagnostics"])
        claim("S2: the observed Hessian factors with full numerical rank",
              outcome("S2", "geometry_full_observed_laplace_hessian") == "positive_definite")
        claim("S2: the observed-Hessian report is unqualified by the fit and its draws, not by its metric",
              "fit_boundary_diagnostics" in s2["methods"]["geometry_full_observed_laplace_hessian"]["unqualified_because"]
              and not any(r.startswith("metric_") for r in s2["methods"]["geometry_full_observed_laplace_hessian"]["unqualified_because"]))
        claim("S2: geometry draws fail by name in both methods, most of them from the expected metric",
              all(s2["methods"][m]["draws"]["failed"] > 0 for m in GEOMETRY)
              and s2["methods"]["geometry_expected_block_product_information"]["draws"]["failed"]
              > s2["methods"]["geometry_expected_block_product_information"]["draws"]["requested"] / 2)
        claim("S2: SIR candidates are refused for a natural-space covariance that is not positive definite",
              all(any("not numerically positive definite" in reason for reason in s2["methods"][m]["sir"]["candidate_failure_reasons"])
                  for m in SIR))
        claim("S2: the expected information factors but is rank-deficient, and takes the ridge",
              outcome("S2", "geometry_expected_block_product_information") == "regularized_rank_deficient"
              and s2["methods"]["geometry_expected_block_product_information"]["metric_spectrum"]["factors_unregularized"])
        weakest = s2["methods"]["geometry_expected_block_product_information"]["metric_spectrum"]
        claim("S2: the expected information's null direction is the Ka variance",
              max(zip((abs(v) for v in weakest["directions"][0]["vector"]), weakest["parameters"]))[1]
              == "omega_log_cholesky_2_2")

    if "S3" in scenarios:
        s3 = scenarios["S3"]
        tied = s3["construction"]["tied_fit"]
        claim("S3: the full fit converged on the diagonal KA = KE",
              s3["fit"]["converged"] and s3["fit"]["estimates"]["KA"] == s3["fit"]["estimates"]["KE"])
        claim("S3: its objective equals the tied optimum's", abs(s3["fit"]["objective"] - tied["objective"]) < 1e-6)
        claim("S3: the observed Hessian is indefinite in every method that reads it",
              all(outcome("S3", m) == "regularized_indefinite" for m in OBSERVED))
        claim("S3: the expected information is rank-deficient in every method that reads it",
              all(outcome("S3", m) == "regularized_rank_deficient" for m in EXPECTED))
        claim("S3: the observed Hessian took a ridge of one",
              s3["methods"]["geometry_full_observed_laplace_hessian"]["metric_spectrum"]["effective_relative_ridge"] == 1.0)
        claim("S3: the geometry draws find objectives below the fitted one",
              all(s3["methods"][m]["d_ofv"]["below_fitted_objective"] > 0 for m in GEOMETRY))
        runs = s3["construction"].get("from_the_symmetric_package_start")
        if runs:
            best = min(run["objective"] for run in runs)
            claim("S3: Fisher from the symmetric start converges where Omega collapses",
                  all(run["optimizer"] != "fisher" or run["objective"] - best > 100 for run in runs))
            claim("S3: from the symmetric start no optimizer stays on the diagonal",
                  all(run["KA"] != run["KE"] or run["KA"] < 1e-3 for run in runs))
            claim("S3: the saddle is more than 200 objective units above the best fit from the symmetric start",
                  s3["fit"]["objective"] - best > 200)
            # Which twin a start on the symmetry plane breaks toward is decided by rounding (issue
            # #296): the claim is that every optimizer at the minimum is on a twin, not which one.
            at_minimum = [run for run in runs if abs(run["objective"] - best) < 1e-6]
            claim("S3: every optimizer that reaches the minimum from the symmetric start is on a flip-flop twin (KA != KE), more than one does",
                  len(at_minimum) > 1 and all(run["KA"] != run["KE"] for run in at_minimum))

    if "S4" in scenarios:
        s4 = scenarios["S4"]
        flagged = s4["fit"]["conditional_hessian_audit_flagged"] or []
        claim("S4: the conditional-Hessian audit flags subject s20", [f["block"] for f in flagged] == ["s20"])
        claim("S4: the fit did not converge", not s4["fit"]["converged"])
        claim("S4: the observed Hessian is indefinite in every method that reads it",
              all(outcome("S4", m) == "regularized_indefinite" for m in OBSERVED))
        claim("S4: the expected information factors with full numerical rank",
              all(outcome("S4", m) == "positive_definite" for m in EXPECTED))
        claim("S4: the expected-information reports are unqualified by the fit, not by their metric",
              all(category("S4", m) == "unqualified" and "fit_boundary_diagnostics" in s4["methods"][m]["unqualified_because"]
                  for m in EXPECTED))
        # Which subject a draw loses its Laplace term at depends on the draws, which move with the
        # metric (issue #330 moved the expected metric's: s20 before, s12 and s19 after).
        claim("S4: a geometry draw fails where a subject has no Laplace term, named",
              any(re.search(r"subject s\d+ failed during LaplaceLogDeterminant", reason)
                  for m in GEOMETRY for reason in (s4["methods"][m].get("draws") or {}).get("failure_reasons", {})))

    for failure in failures:
        print(f"FAILED: {failure}")
    print(f"uncertainty-failure prose ({args.mode}): {'all claims hold' if not failures else f'{len(failures)} claims fail'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
