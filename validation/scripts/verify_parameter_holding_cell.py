#!/usr/bin/env python3
"""Asserts what `validation/parameter_holding/README.md` Comparison 4 states about
`reports/interior_cell.json` (issue #209), against the tolerances the evidence script declared.

    python3 validation/scripts/verify_parameter_holding_cell.py [ROOT]
"""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
report = json.loads((root / "validation" / "parameter_holding" / "reports" / "interior_cell.json").read_text())
tol = report["tolerances"]
free = report["free"]
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


check(free["converged"], "the all-free control did not converge")

# 4a: every optimizer that converged on both sides reaches the free fit, the cell to the bit.
compared = 0
for row in report["at_free_optimum"]:
    name = row["optimizer"]
    check(row["held_cell"] == free["cell"], f"{name}: the held cell moved")
    control, held = row["control"], row["held"]
    if control["converged"] and held["converged"]:
        compared += 1
        check(abs(held["objective"] - free["objective"]) <= tol["at_optimum_objective_relative"] * abs(free["objective"]),
              f"{name}: objective {held['objective']} against the free optimum {free['objective']}")
        for i in range(3):
            expected = free["omega"][i][i]
            check(abs(held["omega"][i][i] - expected) <= tol["at_optimum_variance"] * expected,
                  f"{name}: variance {i}")
check(compared >= 4, f"only {compared} optimizers converged on both sides; the page claims four or more")
not_compared = {row["optimizer"] for row in report["at_free_optimum"]
                if not (row["control"]["converged"] and row["held"]["converged"])}
check(not_compared == {"fisher", "natural-gradient", "joint-simultaneous"},
      f"the page names fisher, natural-gradient and joint-simultaneous as the uncompared rows, not {not_compared}")

# 4b: the profile's floor and its minimum.
profile = report["profile"]
for point in profile:
    check(point["held_cell"] == point["cell"], f"profile {point['cell']}: the held cell moved")
    check(point["converged"], f"profile {point['cell']}: did not converge")
    check(point["objective"] >= free["objective"] - tol["profile_floor"],
          f"profile {point['cell']}: below the all-free objective")
at_estimate = min(profile, key=lambda p: abs(p["cell"] - free["cell"]))
check(abs(at_estimate["cell"] - free["cell"]) < 1e-12, "the grid has no point at the all-free estimate")
check(at_estimate["objective"] == min(p["objective"] for p in profile),
      "the profile's minimum is not at the all-free estimate")

# 4c: a held zero cell stays exactly zero.
zero = report["held_zero_cell"]
check(zero["held_cell"] == 0.0, "the held zero cell is not exactly zero")
check(zero["held"]["objective"] >= zero["free"]["objective"] - tol["profile_floor"],
      "the held-zero objective is below the all-free one")

# 4d: the order of declaration.
order = report["ordering"]
check(abs(order["declared"]["objective"] - order["reversed"]["objective"]) <= tol["ordering_objective"],
      "the objective depends on the order of declaration")
check(order["reversed_cell"] == order["declared"]["omega"][1][0], "the reversed fit moved the held cell")

# 4e: every objective with both sides converged agrees, the cell to the bit.
for name, row in report["objectives"].items():
    check(row["free_cell"] == row["held_cell"], f"{name}: the held cell moved")
    if row["free"]["converged"] and row["held"]["converged"]:
        check(abs(row["free"]["objective"] - row["held"]["objective"]) <= tol["at_optimum_objective_relative"] * abs(row["free"]["objective"]),
              f"{name}: held and free objectives differ")
check(not report["objectives"]["iterative_two_stage"]["free"]["converged"],
      "the page says iterative_two_stage does not converge on either side")

# 4f: held_fixed on the cell alone, with no standard error.
for u in report["uncertainty"]["held"]:
    held_cell = u["parameter"] == "omega_covariance[ETA_V,ETA_CL]"
    check((u["derivation"]["kind"] == "held_fixed") == held_cell, f"{u['parameter']}: derivation {u['derivation']['kind']}")
    check((u["standard_deviation"] is None) == held_cell, f"{u['parameter']}: standard error presence")
check(report["uncertainty"]["held_qualified"], "the held fit's uncertainty report is not qualified")

# 4g: every rejection fails.
for row in report["rejections"]:
    check(row["exit_code"] != 0, f"{row['case']} was accepted")

if failures:
    print("\n".join(failures))
    raise SystemExit(1)
print(f"parameter holding, interior cell: {len(report['rejections'])} rejections, {compared} optimizers compared")
