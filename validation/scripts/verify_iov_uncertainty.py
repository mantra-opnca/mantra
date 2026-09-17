#!/usr/bin/env python3
"""Checks the invariants of
validation/iov_uncertainty/reports/occasion_uncertainty_monte_carlo.json (issue #52 Stage 4).

Every Monte Carlo replicate must be accounted for (converged, non-converged, or errored — none
silently dropped, per AGENTS.md); every analytic SD must be finite and positive; and the
non-fixed-effect parameters (V, omega_variance, pi_variance, SIGMA_ADD — CL is a documented
exception, see the module README) must calibrate within a generous tolerance band against the
empirical Monte Carlo SD, for both the dense and block-diagonal analytic comparators. Which
comparator calibrates closer is reported, not asserted in a specific direction — like
`occasion_information::tests::omega_pi_cross_information_relative_magnitude`, the measured
magnitude is the evidence, not a hardcoded expectation of exactly how large it should be.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORT = ROOT / "validation" / "iov_uncertainty" / "reports" / "occasion_uncertainty_monte_carlo.json"
if not REPORT.exists():
    sys.exit(f"missing {REPORT}; run `just iov-uncertainty-spike` first")
report = json.loads(REPORT.read_text())
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


counts = report["replicate_counts"]
check(
    counts["converged"] + counts["non_converged"] + counts["errored"] == counts["requested"],
    f"replicate counts do not sum to the requested count: {counts}",
)
check(
    len(report["replicates"]) == counts["requested"],
    "not every replicate has a recorded outcome",
)
check(counts["converged"] >= counts["requested"] // 4, f"fewer than 25% of replicates converged: {counts}")

# CL (a fixed effect under a lognormal-multiplicative random effect, information evaluated at
# latent=0 per `occasion_fixed_information_at_zero`) is a documented exception to the tolerance
# band below — see validation/iov_uncertainty/README.md for why this parameter alone is excluded.
TOLERANCE_EXEMPT_PARAMETERS = {"CL"}
LOWER_RATIO, UPPER_RATIO = 0.4, 2.5

dense_errors = []
block_errors = []
for entry in report["per_parameter"]:
    name = entry["parameter"]
    check(entry["dense_analytic_sd"] > 0.0, f"{name}: dense analytic SD not positive")
    check(entry["block_diagonal_analytic_sd"] > 0.0, f"{name}: block-diagonal analytic SD not positive")
    if entry["empirical_sd"] is None:
        continue
    check(entry["empirical_sd"] > 0.0, f"{name}: empirical SD not positive")
    if name in TOLERANCE_EXEMPT_PARAMETERS:
        continue
    dense_ratio = entry["empirical_over_dense_ratio"]
    block_ratio = entry["empirical_over_block_diagonal_ratio"]
    check(
        LOWER_RATIO <= dense_ratio <= UPPER_RATIO,
        f"{name}: dense-metric empirical/analytic SD ratio {dense_ratio:.3f} outside [{LOWER_RATIO}, {UPPER_RATIO}]",
    )
    check(
        LOWER_RATIO <= block_ratio <= UPPER_RATIO,
        f"{name}: block-diagonal empirical/analytic SD ratio {block_ratio:.3f} outside [{LOWER_RATIO}, {UPPER_RATIO}]",
    )
    dense_errors.append(abs(dense_ratio - 1.0))
    block_errors.append(abs(block_ratio - 1.0))

if dense_errors:
    dense_mean_error = sum(dense_errors) / len(dense_errors)
    block_mean_error = sum(block_errors) / len(block_errors)
    print(
        f"mean |empirical/analytic ratio - 1|: dense={dense_mean_error:.4f}, "
        f"block-diagonal={block_mean_error:.4f} "
        f"({'dense' if dense_mean_error < block_mean_error else 'block-diagonal'} closer on average, "
        "not asserted in a specific direction)"
    )

if failures:
    print("verify_iov_uncertainty: FAILED")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print("verify_iov_uncertainty: ok")
