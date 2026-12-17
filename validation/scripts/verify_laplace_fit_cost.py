#!/usr/bin/env python3
"""Assert what `validation/laplace_fit_cost/README.md` states of its report (issue #434).

    python3 validation/scripts/verify_laplace_fit_cost.py [ROOT]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from laplace_fit_cost import CASES  # noqa: E402
from render_laplace_fit_cost import arm, gate  # noqa: E402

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
    print("validation/laplace_fit_cost: every claim holds")


if __name__ == "__main__":
    main()
