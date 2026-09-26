#!/usr/bin/env python3
"""Checks the invariants of
validation/group_uncertainty/reports/group_uncertainty_monte_carlo.json (issue #81 axis 1 phase
4b-ii-D-iv).

Every Monte Carlo replicate must be accounted for (converged, non-converged, or errored — none
silently dropped, per AGENTS.md); every analytic SD must be finite and positive; and the
non-fixed-effect parameters (V, omega_variance, sigma_group_variance, SIGMA — CL is a documented
exception, see the module README, the same exception `verify_iov_uncertainty.py` documents one
tier up) must calibrate within a generous tolerance band against the empirical Monte Carlo SD.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORT = (
    ROOT / "validation" / "group_uncertainty" / "reports" / "group_uncertainty_monte_carlo.json"
)
if not REPORT.exists():
    sys.exit(f"missing {REPORT}; run `just group-uncertainty-full` first")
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
# latent=0 per `group_fixed_information_at_zero`) is a documented exception to the tolerance band
# below — a group hub adds a *second* variance-component tier of averaging noise on top of the
# same phenomenon `verify_iov_uncertainty.py` already documents for occasion/IOV.
TOLERANCE_EXEMPT_PARAMETERS = {"CL"}
LOWER_RATIO, UPPER_RATIO = 0.4, 2.5

errors = []
for entry in report["per_parameter"]:
    name = entry["parameter"]
    check(entry["analytic_sd"] > 0.0, f"{name}: analytic SD not positive")
    if entry["empirical_sd"] is None:
        continue
    check(entry["empirical_sd"] > 0.0, f"{name}: empirical SD not positive")
    if name in TOLERANCE_EXEMPT_PARAMETERS:
        continue
    ratio = entry["empirical_over_analytic_ratio"]
    check(
        LOWER_RATIO <= ratio <= UPPER_RATIO,
        f"{name}: empirical/analytic SD ratio {ratio:.3f} outside [{LOWER_RATIO}, {UPPER_RATIO}]",
    )
    errors.append(abs(ratio - 1.0))

if errors:
    mean_error = sum(errors) / len(errors)
    print(f"mean |empirical/analytic ratio - 1|: {mean_error:.4f}")

if failures:
    print("verify_group_uncertainty: FAILED")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print("verify_group_uncertainty: ok")
