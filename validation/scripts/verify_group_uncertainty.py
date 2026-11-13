#!/usr/bin/env python3
"""Checks the invariants of
validation/group_uncertainty/reports/group_uncertainty_monte_carlo.json (issue #81 axis 1 phase
4b-ii-D-iv).

Every Monte Carlo replicate must be accounted for (converged, non-converged, or errored — none
silently dropped, per AGENTS.md); every analytic SD must be finite and positive; and every
parameter (CL, V, omega_variance, sigma_group_variance, SIGMA; CL included since issue #330) must
calibrate within a generous tolerance band against the empirical Monte Carlo SD.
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

# Every parameter, CL included: since issue #330 the analytic fixed block is the linearized
# marginal law's information, which carries the random effects' variance (CL's ratio was 4.11
# while it was `J^T R^-1 J` at latent = 0).
LOWER_RATIO, UPPER_RATIO = 0.4, 2.5

errors = []
for entry in report["per_parameter"]:
    name = entry["parameter"]
    check(entry["analytic_sd"] > 0.0, f"{name}: analytic SD not positive")
    if entry["empirical_sd"] is None:
        continue
    check(entry["empirical_sd"] > 0.0, f"{name}: empirical SD not positive")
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
