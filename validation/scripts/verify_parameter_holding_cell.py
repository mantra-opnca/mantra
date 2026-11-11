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

# 5 (issue #325): a held correlation.
rho = report["correlation"]
compared_rho = 0
for row in rho["at_free_optimum"]:
    name = row["optimizer"]
    check(abs(row["held_correlation"] - rho["free_correlation"]) <= tol["correlation_held"],
          f"{name}: the held correlation moved to {row['held_correlation']}")
    control, held = row["control"], row["held"]
    if control["converged"] and held["converged"]:
        compared_rho += 1
        check(abs(held["objective"] - control["objective"]) <= tol["at_optimum_objective_relative"] * abs(control["objective"]),
              f"{name}: held-correlation objective {held['objective']} against its control {control['objective']}")
check(compared_rho >= 4, f"only {compared_rho} optimizers converged on both sides of the correlation comparison")
rho_free_objective = min(r["control"]["objective"] for r in rho["at_free_optimum"] if r["control"]["converged"])
for point in rho["profile"]:
    check(abs(point["held_correlation"] - point["correlation"]) <= tol["correlation_held"],
          f"profile {point['correlation']}: the held correlation moved")
    check(point["converged"], f"profile {point['correlation']}: did not converge")
    check(point["objective"] >= rho_free_objective - tol["profile_floor"],
          f"profile {point['correlation']}: below the all-free objective")
at_rho = min(rho["profile"], key=lambda p: abs(p["correlation"] - rho["free_correlation"]))
check(abs(at_rho["correlation"] - rho["free_correlation"]) < 1e-12, "the correlation grid has no point at the all-free estimate")
check(at_rho["objective"] == min(p["objective"] for p in rho["profile"]),
      "the correlation profile's minimum is not at the all-free estimate")
zero = rho["zero_equivalence"]
check(zero["by_correlation"]["converged"] and zero["by_covariance"]["converged"], "a zero-slice fit did not converge")
check(abs(zero["by_correlation"]["objective"] - zero["by_covariance"]["objective"])
      <= tol["zero_equivalence_relative"] * abs(zero["by_covariance"]["objective"]),
      "a zero correlation and a zero covariance are different slices")
for u in rho["uncertainty"]:
    cell = u["parameter"] == "omega_covariance[ETA_V,ETA_CL]"
    check((u["derivation"]["kind"] == "held_correlation") == cell, f"{u['parameter']}: derivation {u['derivation']['kind']}")
    check(u["standard_deviation"] is not None, f"{u['parameter']}: a held correlation's cell has a standard error")
    if cell:
        check(abs(u["derivation"]["declared_correlation"] - rho["free_correlation"]) <= tol["correlation_held"],
              "the declared correlation in the report is not the held one")
check(rho["uncertainty_qualified"], "the held-correlation fit's uncertainty report is not qualified")
for row in rho["rejections"]:
    check(row["exit_code"] != 0, f"{row['case']} was accepted")

# 5f (issue #325): a correlation beside a later column, held in the order that puts its effect first.
later = rho["later_column"]
compared_later = 0
for row in later["at_free_optimum"]:
    name = row["optimizer"]
    check(abs(row["held_correlation"] - later["free_correlation"]) <= tol["correlation_held"],
          f"{name}: the later-column correlation moved")
    check(row["reordered"]["effects"][0] == "ETA_V", f"{name}: the fitted model does not list ETA_V first")
    control, reordered, first = row["control"], row["reordered"], row["declared_first"]
    if reordered["converged"] and first["converged"]:
        # The property of the reorder: the plan's order is the declared-first fit, whatever the stopping rule.
        check(abs(reordered["objective"] - first["objective"]) <= tol["at_optimum_objective_relative"] * abs(first["objective"]),
              f"{name}: the reordered fit {reordered['objective']} is not the declared-first fit {first['objective']}")
    # Against the all-free control only where that control itself reached the all-free optimum: an optimizer
    # whose own stopping rule leaves its control short of it (joint-simultaneous, 88.6075 against 88.6011)
    # says nothing about the held fit.
    if (control["converged"] and reordered["converged"] and first["converged"]
            and abs(control["objective"] - free["objective"]) <= tol["at_optimum_objective_relative"] * abs(free["objective"])):
        compared_later += 1
        check(abs(reordered["objective"] - control["objective"]) <= tol["at_optimum_objective_relative"] * abs(control["objective"]),
              f"{name}: later-column objective {reordered['objective']} against its control {control['objective']}")
check(compared_later >= 4, f"only {compared_later} optimizers converged on every side of the later-column comparison")

# 5g (issue #325): a correlation and a covariance cell in different rows, both held.
mixed = rho["with_cell"]
compared_mixed = 0
for row in mixed["at_free_optimum"]:
    name = row["optimizer"]
    check(abs(row["held_correlation"] - mixed["free_correlation"]) <= tol["correlation_held"],
          f"{name}: the correlation beside a cell moved")
    check(row["held_cell"] == mixed["free_cell"], f"{name}: the held cell beside a correlation moved")
    control, held = row["control"], row["held"]
    if (control["converged"] and held["converged"]
            and abs(control["objective"] - free["objective"]) <= tol["at_optimum_objective_relative"] * abs(free["objective"])):
        compared_mixed += 1
        check(abs(held["objective"] - control["objective"]) <= tol["at_optimum_objective_relative"] * abs(control["objective"]),
              f"{name}: correlation and cell held, objective {held['objective']} against its control {control['objective']}")
check(compared_mixed >= 4, f"only {compared_mixed} optimizers reached the free optimum on both sides of the correlation-and-cell comparison")

# 6 (issue #325): an inverse-Wishart over the unit that holds the cell.
prior = report["prior"]
check(prior["map_free"]["converged"], "the all-free MAP control did not converge")
compared_prior = 0
for row in prior["at_map_optimum"]:
    name = row["optimizer"]
    check(row["held_cell"] == prior["map_cell"], f"{name}: the held cell moved under the prior")
    control, held = row["control"], row["held"]
    if control["converged"] and held["converged"]:
        compared_prior += 1
        check(abs(held["objective"] - control["objective"]) <= tol["at_optimum_objective_relative"] * abs(control["objective"]),
              f"{name}: held MAP objective {held['objective']} against its control {control['objective']}")
        for i in range(3):
            expected = control["omega"][i][i]
            check(abs(held["omega"][i][i] - expected) <= tol["at_optimum_variance"] * expected, f"{name}: MAP variance {i}")
check(compared_prior >= 3, f"only {compared_prior} optimizers converged on both sides of the prior comparison")

if failures:
    print("\n".join(failures))
    raise SystemExit(1)
print(f"parameter holding, interior cell: {len(report['rejections']) + len(rho['rejections'])} rejections, "
      f"{compared} optimizers compared ({compared_rho} correlation, {compared_prior} prior)")
