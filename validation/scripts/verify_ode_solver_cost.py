#!/usr/bin/env python3
"""Assert what `validation/ode_solver_cost/README.md` states of its report (issue #437).

    python3 validation/scripts/verify_ode_solver_cost.py [ROOT]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ode_solver_cost import CASES, FERX_PAIRS, LADDER, OPTIMIZERS  # noqa: E402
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
    reading(report, stages, last, ferx)
    print("validation/ode_solver_cost: every claim holds")


def reading(report, stages, last, ferx):
    """The page's "Reading" section, claim by claim."""
    labels = [stage["label"] for stage in stages]
    flat, lane, startup = (stages[labels.index(name)] for name in ("flat drive", "lane loop", "startup"))
    wall = lambda row: row["wall_seconds"] * 1e3  # noqa: E731
    # "The flat drive holds bits and pays 1.38-1.71x"; "no stage moved [the default arms] by more
    # than 3%"; "No gated arm moved by more than 3% from the lane-loop stage."
    for case in CASES:
        for optimizer in OPTIMIZERS:
            gain = wall(arm(stages[0], "factored tsit45_jet", case, optimizer)) / wall(
                arm(flat, "factored tsit45_jet", case, optimizer))
            check(1.35 <= gain <= 1.75, f"flat drive {case} {optimizer}: gain {gain:.2f}")
            walls = [wall(arm(stage, "default", case, optimizer)) for stage in stages]
            check(max(walls) / min(walls) <= 1.03, f"default {case} {optimizer}: moved by stage")
            for realization in ("default", "factored tsit45_jet"):
                ratio = wall(arm(startup, realization, case, optimizer)) / wall(arm(lane, realization, case, optimizer))
                check(abs(ratio - 1) <= 0.03, f"startup {realization} {case} {optimizer}: {ratio:.3f}")

    def ferx_ms(case, optimizer, tolerance):
        return next(wall(r) for r in ferx if r["case"] == case and r["tolerance"] == tolerance
                    and r["optimizer"] in (optimizer, FERX_PAIRS[optimizer]))

    def row(realization, tolerance, case, optimizer):
        found = declared(last, realization, tolerance, case, optimizer)
        if found is None and tolerance == "default":
            found = arm(last, realization, case, optimizer)
        check(found is not None, f"{realization} {tolerance} {case} {optimizer}: recorded")
        return wall(found)

    # `mm_oral_ode`: `vern7_jet` under FeRx at both tolerances, and wider at FeRx's; `tsit45_jet`
    # level at 1e-8 and over at 1e-11; the default about twice FeRx at both.
    for optimizer in FERX_PAIRS:
        vern = {t: row("factored vern7_jet", t, "mm_oral_ode", optimizer) / ferx_ms("mm_oral_ode", optimizer, t)
                for t in ("default", "ferx")}
        check(vern["ferx"] < vern["default"] < 0.8, f"mm_oral_ode vern7_jet {optimizer} against FeRx: {vern}")
        tsit = {t: row("factored tsit45_jet", t, "mm_oral_ode", optimizer) / ferx_ms("mm_oral_ode", optimizer, t)
                for t in ("default", "ferx")}
        check(0.95 <= tsit["default"] <= 1.06 and 1.1 <= tsit["ferx"] <= 1.3,
              f"mm_oral_ode tsit45_jet {optimizer} against FeRx: {tsit}")
        for t in ("default", "ferx"):
            ratio = row("default", t, "mm_oral_ode", optimizer) / ferx_ms("mm_oral_ode", optimizer, t)
            check(1.9 <= ratio <= 2.5, f"mm_oral_ode default {optimizer} {t} against FeRx: {ratio:.2f}")
    # The fastest MANTRA arm on `mm_oral_ode` is `rtr`'s conventional step under `vern7_jet`.
    for t in ("default", "ferx"):
        times = {(r["realization"], r["optimizer"]): wall(r) for r in last["result"]["declared"]
                 if r["case"] == "mm_oral_ode" and r["tolerance"] == t and "failed" not in r}
        check(min(times, key=times.get) == ("factored vern7_jet", "rtr conventional"), f"fastest at {t}: {times}")
    # `warfarin_ode_laplace` on its own backend: factored `bfgs` at FeRx's time, `lbfgs` 1.15x,
    # the predictor under FeRx, the default about 2.2x; MANTRA in fewer iterations than FeRx.
    own = {(r["realization"], r["optimizer"]): r for r in last["result"]["own_backend"]}
    case = "warfarin_ode_laplace"
    ferx_fastest = min(ferx_ms(case, o, t) for o in FERX_PAIRS for t in ("default", "ferx"))
    check(wall(own[("factored", "bfgs")]) / ferx_ms(case, "bfgs", "default") <= 1.02, "own backend factored bfgs")
    check(1.0 < wall(own[("factored", "lbfgs")]) / ferx_ms(case, "lbfgs", "default") <= 1.2, "own backend factored lbfgs")
    check(wall(own[("factored predictor", "rtr conventional")]) < ferx_fastest, "own backend predictor")
    for optimizer in FERX_PAIRS:
        ratio = wall(own[("default", optimizer)]) / ferx_ms(case, optimizer, "default")
        check(2.1 <= ratio <= 2.3, f"own backend default {optimizer}: {ratio:.2f}")
        check(max(own[(r, optimizer)]["iterations"] for r in ("default", "factored"))
              < min(r["iterations"] for r in ferx if r["case"] == case), f"own backend {optimizer}: iterations")
    # The affine split is slower than the same stepper without it on every `mm_oral_ode` arm.
    for t in ("default", "ferx"):
        for stepper in ("tsit45_jet", "vern7_jet"):
            for optimizer in OPTIMIZERS:
                check(row(f"factored {stepper} affine_split", t, "mm_oral_ode", optimizer)
                      > row(f"factored {stepper}", t, "mm_oral_ode", optimizer), f"affine split {stepper} {optimizer} {t}")
    # The eta predictor cuts `rtr`'s conventional step by 14-26%.
    for case in CASES:
        for t in ("default", "ferx"):
            cut = 1 - (row("factored tsit45_jet predictor", t, case, "rtr conventional")
                       / row("factored tsit45_jet", t, case, "rtr conventional"))
            check(0.13 <= cut <= 0.27, f"predictor {case} {t}: cut {cut:.2f}")
    # The ladder: about 3.9x from 1e-6 to 1e-11 under `lbfgs`, time rising at every step, and the
    # objective within 1e-6 of the tightest's from 1e-8.
    for optimizer in LADDER["optimizers"]:
        rungs = sorted((r for r in last["result"]["ladder"] if r["optimizer"] == optimizer), key=lambda r: -r["rtol"])
        times = [wall(r) for r in rungs]
        check(times == sorted(times), f"ladder {optimizer}: time rises as the tolerance tightens")
        tightest = rungs[-1]["objective"]
        for r in rungs:
            if r["rtol"] <= 1e-8:
                check(abs(r["objective"] - tightest) < 1e-6, f"ladder {optimizer} {r['rtol']}: objective")
    lbfgs = sorted((r for r in last["result"]["ladder"] if r["optimizer"] == "lbfgs"), key=lambda r: -r["rtol"])
    check(3.6 <= wall(lbfgs[-1]) / wall(lbfgs[0]) <= 4.2, "ladder lbfgs: 3.9x")
    # The lane loop gives no CPU gain: four lanes within 3% of none.
    lanes = last["result"]["lanes"]
    for case in CASES:
        times = {r["lanes"]: wall(r) for r in lanes if r["case"] == case}
        check(abs(times[4] / times[1] - 1) <= 0.03, f"lanes {case}: {times}")


if __name__ == "__main__":
    main()
