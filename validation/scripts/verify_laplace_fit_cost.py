#!/usr/bin/env python3
"""Assert what `validation/laplace_fit_cost/README.md` states of its report (issue #434).

    python3 validation/scripts/verify_laplace_fit_cost.py [ROOT]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from laplace_fit_cost import CASES  # noqa: E402
from render_laplace_fit_cost import arm, declared, gate  # noqa: E402

CLOSED = ["one_cpt_iv_bolus", "warfarin_laplace", "warfarin_block_omega_laplace", "two_cpt_iv"]


def check(condition, message):
    if not condition:
        raise SystemExit(f"validation/laplace_fit_cost: {message}")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    report = json.loads((root / "validation/laplace_fit_cost/reports/laplace_fit_cost.json").read_text())
    gate(report)
    stages = report["stages"]
    check(len(stages) >= 2, "a baseline and at least one landed stage")
    first, last = stages[0], stages[-1]
    # "Every arm converged, at every stage."
    for stage in stages:
        for row in stage["result"]["arms"]:
            check(row["converged"], f"{stage['label']}: {row['case']} {row['optimizer']} {row['backend']} converged")
    # "No arm is slower at the last stage than at the baseline by more than the timing noise (10%)."
    for row in first["result"]["arms"]:
        late = arm(last, row["case"], row["optimizer"], row["backend"])
        check(late["wall_seconds"] <= 1.10 * row["wall_seconds"],
              f"{row['case']} {row['optimizer']} {row['backend']}: not slower at the last stage")
    # "Writing a point once makes every lbfgs fit on the closed-form cases faster."
    one_write = next(s for s in stages if s["label"] == "one write per point")
    for case in CLOSED:
        check(arm(one_write, case, "lbfgs")["wall_seconds"] < arm(first, case, "lbfgs")["wall_seconds"],
              f"{case}: one write per point is faster under lbfgs")
    # "Seeding the exponential's value pass with no tangent makes warfarin_ode_laplace on its own
    # backend faster under every optimizer."
    values = next(s for s in stages if s["label"] == "value pass with no tangent")
    for optimizer in ("lbfgs", "bfgs", "rtr", "rtr conventional"):
        check(arm(values, "warfarin_ode_laplace", optimizer)["wall_seconds"]
              < arm(one_write, "warfarin_ode_laplace", optimizer)["wall_seconds"],
              f"warfarin_ode_laplace {optimizer}: the value pass with no tangent is faster")
    # "The conventional step reaches rtr's objective within 1e-6 nats on every case."
    for case in CASES:
        a, b = arm(last, case, "rtr"), arm(last, case, "rtr conventional")
        check(abs(a["objective"] - b["objective"]) <= 1e-6, f"{case}: the conventional step's objective")
    # "Leaving the infusion convolution unformed makes two_cpt_iv faster under lbfgs and rtr."
    offsets = next(s for s in stages if s["label"] == "planned offsets")
    unformed = next(s for s in stages if s["label"] == "infusion convolution left unformed")
    for optimizer in ("lbfgs", "rtr"):
        check(arm(unformed, "two_cpt_iv", optimizer)["wall_seconds"]
              < arm(offsets, "two_cpt_iv", optimizer)["wall_seconds"],
              f"two_cpt_iv {optimizer}: the unformed convolution is faster")
    # The declared realizations, at the last stage: every one converges on the closed-form cases
    # and the affine ODE on its exponential within 1e-6 nats of the default's objective; the
    # factored pass is refused by name on the integrated case under the default integrator, and
    # covers it under `tsit45_jet`, whose fits (another solve of the same ODE, its derivatives those
    # of the solution its values come from) converge within 1e-3 nats of the default's and no
    # higher; it makes lbfgs and rtr faster than the default on every
    # closed-form case and rtr on the integrated case; and under lbfgs its adjoint gradient is
    # what auto takes.
    rows = last["result"].get("declared")
    check(rows, "the last stage measured the declared realizations")
    for row in rows:
        base = arm(last, row["case"], row["optimizer"])
        name = f"{row['realization']} {row['case']} {row['optimizer']}"
        if row["case"] in CLOSED + ["warfarin_ode_laplace"]:
            check("failed" not in row and row["converged"], name)
            check(abs(row["objective"] - base["objective"]) <= 1e-6, f"{name}: its objective")
        elif "tsit45_jet" in row["realization"]:
            check("failed" not in row and row["converged"], name)
            check(abs(row["objective"] - base["objective"]) <= 1e-3, f"{name}: its objective")
            check(row["objective"] <= base["objective"] + 1e-6, f"{name}: no higher than the default's")
        elif row["realization"].startswith("factored"):
            check("factored joint pass" in row.get("failed", ""), f"{name}: refused by name")
    check(declared(last, "factored tsit45_jet", "mm_oral_ode", "rtr")["wall_seconds"]
          < arm(last, "mm_oral_ode", "rtr")["wall_seconds"], "mm_oral_ode rtr: factored tsit45_jet is faster")
    for case in CLOSED:
        for optimizer in ("lbfgs", "rtr"):
            check(declared(last, "factored", case, optimizer)["wall_seconds"]
                  < arm(last, case, optimizer)["wall_seconds"], f"{case} {optimizer}: the factored pass is faster")
        for optimizer in ("lbfgs", "bfgs"):
            check(declared(last, "factored", case, optimizer)["gradient_backend"] == "implicit_adjoint",
                  f"{case} {optimizer}: auto takes the adjoint under the factored pass")
    print("validation/laplace_fit_cost: every claim holds")


if __name__ == "__main__":
    main()
