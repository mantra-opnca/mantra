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
    # The lane loop takes the node passes with four lanes and none without.
    for row in last["result"]["lanes"]:
        check((row["passes_in_lanes"] > 0) == (row["lanes"] > 1), f"lanes {row['case']} {row['lanes']}: in lanes")
    # The reading.
    base = stages[0]
    flat = next(stage for stage in stages if stage["label"] == "flat drive")
    ferx = {(r["case"], r["optimizer"]): r["wall_seconds"] for r in report["ferx"]["rows"]}

    def wall(stage, realization, case, optimizer):
        return arm(stage, realization, case, optimizer)["wall_seconds"]

    def declared_wall(realization, tolerance, case, optimizer):
        row = declared(last, realization, tolerance, case, optimizer)
        check(row is not None and "failed" not in row, f"{realization} {tolerance} {case} {optimizer} ran")
        return row["wall_seconds"]

    gains = [wall(base, "factored tsit45_jet", c, o) / wall(flat, "factored tsit45_jet", c, o)
             for c in CASES for o in OPTIMIZERS]
    check(round(min(gains), 2) == 1.37 and round(max(gains), 2) == 1.69,
          f"the flat drive's gains are 1.37x to 1.69x (got {min(gains):.3f} to {max(gains):.3f})")
    for stage in stages[1:]:
        for c in CASES:
            for o in OPTIMIZERS:
                check(abs(wall(stage, "default", c, o) / wall(base, "default", c, o) - 1) <= 0.05,
                      f"{stage['label']}: default {c} {o} within 5% of the baseline")
    mm, wf = "mm_oral_ode", "warfarin_ode_laplace"
    for o, pair in (("lbfgs", "nlopt_lbfgs"), ("bfgs", "bfgs")):
        check(declared_wall("factored vern7_jet", "default", mm, o) < ferx[(mm, pair)],
              f"vern7_jet at the default tolerance is under FeRx on {mm} {o}")
    vern7 = declared_wall("factored vern7_jet", "default", mm, "lbfgs")
    check(2.4 <= wall(base, "factored tsit45_jet", mm, "lbfgs") / vern7 <= 2.6, "about 2.5x the baseline")
    for o in OPTIMIZERS:
        row = declared(last, "factored vern7_jet", "default", mm, o)
        check(abs(row["objective"] - arm(last, "default", mm, o)["objective"]) <= 1e-4, f"vern7 {o} within 1e-4")
    ratio = declared_wall("factored vern7_jet", "ferx", mm, "lbfgs") / ferx[(mm, "nlopt_lbfgs")]
    check(1.7 <= ratio <= 1.9, f"vern7_jet at FeRx's tolerance is 1.8x FeRx (got {ratio:.2f})")
    check(declared_wall("factored vern7_jet", "default", wf, "lbfgs") > 5 * ferx[(wf, "nlopt_lbfgs")],
          "the integrated warfarin gap is not closed")
    for pair in ("tsit45_jet", "vern7_jet"):
        check(declared_wall(f"factored {pair} affine_split", "default", mm, "lbfgs")
              > declared_wall(f"factored {pair}", "default", mm, "lbfgs"), f"the affine split is slower under {pair}")
    for c in CASES:
        check(declared_wall("factored tsit45_jet predictor", "default", c, "rtr conventional")
              < declared_wall("factored tsit45_jet", "default", c, "rtr conventional"), f"the predictor is faster on {c}")
    ladder = {(r["rtol"], r["optimizer"]): r for r in last["result"]["ladder"]}
    tightest = max(ladder, key=lambda k: -k[0])[0]
    for o, low, high in (("lbfgs", 3.8, 4.0), ("rtr", 3.1, 3.3)):
        cost = ladder[(tightest, o)]["wall_seconds"] / ladder[(1e-6, o)]["wall_seconds"]
        check(low <= cost <= high, f"the ladder's cost under {o} (got {cost:.2f})")
        check(abs(ladder[(1e-8, o)]["objective"] - ladder[(tightest, o)]["objective"]) < 1e-6, f"1e-8 {o}")
    check(abs(ladder[(1e-6, "lbfgs")]["objective"] - ladder[(tightest, "lbfgs")]["objective"]) > 1e-4, "1e-6 off")
    lanes = {(r["case"], r["lanes"]): r for r in last["result"]["lanes"]}
    for c in CASES:
        share = lanes[(c, 4)]["wall_seconds"] / lanes[(c, 1)]["wall_seconds"]
        check(abs(share - 1) <= 0.02, f"four lanes within 2% of one on {c} (got {share:.3f})")
    print("validation/ode_solver_cost: every claim holds")


if __name__ == "__main__":
    main()
