#!/usr/bin/env python3
"""Assert what `validation/ode_solver_cost/README.md` states of its report (issue #437).

    python3 validation/scripts/verify_ode_solver_cost.py [ROOT]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ode_solver_cost import CASES, OPTIMIZERS  # noqa: E402
from render_ode_solver_cost import arm, declared, gate  # noqa: E402


def check(condition, message):
    if not condition:
        raise SystemExit(f"validation/ode_solver_cost: {message}")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    report = json.loads((root / "validation/ode_solver_cost/reports/ode_solver_cost.json").read_text())
    gate(report)
    stages = report["stages"]
    check(len(stages) >= 2, "a baseline and at least one landed stage")
    last = stages[-1]
    # "Every default arm converged, at every stage."
    for stage in stages:
        for case in CASES:
            for optimizer in OPTIMIZERS:
                row = arm(stage, "default", case, optimizer)
                check(row["converged"], f"{stage['label']}: default {case} {optimizer} converged")
    # The declared realizations converge within 1e-3 nats of the default at the same tolerance and
    # no higher; the affine split is refused by name where the whole system is affine.
    for row in last["result"]["declared"]:
        name = f"{row['realization']} {row['tolerance']} {row['case']} {row['optimizer']}"
        if "affine_split" in row["realization"] and row["case"] == "warfarin_ode_laplace":
            check("affine" in row.get("failed", ""), f"{name}: refused by name")
            continue
        check("failed" not in row and row["converged"], f"{name}: converged")
        base = (arm(last, "default", row["case"], row["optimizer"]) if row["tolerance"] == "default"
                else declared(last, "default", row["tolerance"], row["case"], row["optimizer"]))
        if base is not None and row is not base:
            check(abs(row["objective"] - base["objective"]) <= 1e-3, f"{name}: its objective")
    # Every fit of `warfarin_ode_laplace` on its own backend converges, to the default's objective.
    for row in last["result"]["own_backend"]:
        name = f"own backend {row['realization']} {row['optimizer']}"
        check("failed" not in row and row["converged"], f"{name}: converged")
        base = next(r for r in last["result"]["own_backend"]
                    if r["realization"] == "default" and r["optimizer"] == row["optimizer"])
        check(abs(row["objective"] - base["objective"]) <= 1e-3, f"{name}: its objective")
    # FeRx's warfarin objective is the same to the bit at both tolerances (its exact linear route),
    # and its `mm_oral_ode` objective is not (it integrates that case).
    ferx = report["ferx"]["rows"]
    for case, same in (("warfarin_ode_laplace", True), ("mm_oral_ode", False)):
        for optimizer in {r["optimizer"] for r in ferx}:
            values = {r["tolerance"]: r["objective"] for r in ferx if r["case"] == case and r["optimizer"] == optimizer}
            check(len(values) == 2, f"ferx {case} {optimizer}: both tolerances")
            check((values["default"] == values["ferx"]) == same,
                  f"ferx {case} {optimizer}: objective {'equal' if same else 'differs'} across tolerances")
    # The lane loop takes the node passes with four lanes and none without.
    for row in last["result"]["lanes"]:
        check((row["passes_in_lanes"] > 0) == (row["lanes"] > 1), f"lanes {row['case']} {row['lanes']}: in lanes")
    print("validation/ode_solver_cost: every claim holds")


if __name__ == "__main__":
    main()
