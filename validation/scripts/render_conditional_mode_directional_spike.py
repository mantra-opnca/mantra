#!/usr/bin/env python3
"""Render the matrix-free conditional-mode directional spike's check errors and dimension-sweep
benchmark into `validation/conditional_mode_directional_spike/README.md` from
`reports/conditional_mode_directional_oracle_validation.json` (issue #174). `--check` writes
nothing and fails when the page is out of date. The gates (`1e-6` exact, `1e-4` finite
difference) are the example's own constants; this script asserts the report clears them so the
page's "well inside the gate" stays true.

    python3 validation/scripts/render_conditional_mode_directional_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

GATE_EXACT = 1e-6
GATE_FD = 1e-4


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def power(value):
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def duration(us):
    if us >= 1e6:
        return f"{us / 1e6:.1f} **seconds**"
    return f"{us / 1e3:.1f} ms"


def check_block(error, gate):
    assert error < gate, (error, gate)
    return f"**max relative error: {sci(error)}** (gate `{power(gate)}`)."


def benchmark_block(sweep):
    points = sweep["points"]
    rows = [
        [
            str(p["p"]),
            f"{p['directional_us_per_direction']:.0f}",
            f"{p['dense_joint_hessian_us']:.0f}",
            str(p["dense_repeats"]),
            f"{p['crossover_directions']:.1f}",
        ]
        for p in points
    ]
    first, last = points[0], points[-1]
    directional = [p["directional_us_per_direction"] for p in points]
    dense = [p["dense_joint_hessian_us"] for p in points]
    assert dense == sorted(dense)
    return (
        table(
            ["p", "directional (µs, per direction)", "dense joint Hessian (µs)", "dense repeats", "crossover directions"],
            ["---:", "---:", "---:", "---:", "---:"],
            rows,
        )
        + f"\n\nThe directional primitive's cost grows slowly with `p` ({duration(directional[0])} to "
        f"{duration(directional[-1])} from `p={first['p']}` to `p={last['p']}`,\n"
        "roughly the fixed augmented-solve overhead plus a small per-parameter chart contraction), while\n"
        f"the dense joint Hessian's cost explodes ({duration(dense[0])} to {duration(dense[-1])} across the same range),\n"
        "consistent with the \"quartic-ish blowup\" issue #129 recorded for the same function. \"Crossover\n"
        "directions\" is how many directions would need to be requested before the dense joint Hessian's\n"
        "amortized per-direction cost beats calling the directional primitive that many times\n"
        f"separately; at `p={last['p']}` that is about {last['crossover_directions']:.0f} directions, far beyond any realistic\n"
        "Krylov/quasi-Newton use case (which typically needs a handful of directions per outer\n"
        "iteration, not `O(p)`). This is the measured runtime crossover research question 2's decision\n"
        f"gate asks for. The dense timing is time-budgeted (the `dense repeats` column; the directional\n"
        f"timing is the mean of {sweep['directional_repeats']} calls), so its top points rest on one or two calls."
    )


def decision_block(report):
    exact = max(
        report["check_1_algebraic_identity_vs_dense_joint_hessian"]["max_rel_error"],
        report["check_2_vs_production_ift_closure"]["max_rel_error"],
    )
    fd = report["check_3_finite_difference_oracle"]["best_max_rel_error"]
    return (
        "A concrete, validated, matrix-free primitive for `Qηθ_fixed · v` exists, agrees with the dense\n"
        f"joint Hessian and the production IFT closure to within {sci(exact)} relative and with an\n"
        f"independent finite-difference oracle to {sci(fd)} relative (best step), and decisively beats the\n"
        "dense approach's amortized cost at realistic direction counts. Consistent with the issue's\n"
        "decision gate: it generalizes issue #128's seeding trick to second order and measures the\n"
        "runtime crossover the research question asked for."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "conditional_mode_directional_spike"
    report = json.loads((layer / "reports" / "conditional_mode_directional_oracle_validation.json").read_text())
    fd = report["check_3_finite_difference_oracle"]
    steps = ", ".join(power(s["h"]) for s in fd["sweep"])
    render(
        layer / "README.md",
        {
            "check-1": check_block(report["check_1_algebraic_identity_vs_dense_joint_hessian"]["max_rel_error"], GATE_EXACT),
            "check-2": check_block(report["check_2_vs_production_ift_closure"]["max_rel_error"], GATE_EXACT),
            "check-3": f"Swept `h ∈ {{{steps}}}`:\n\n"
            + check_block(fd["best_max_rel_error"], GATE_FD).replace("max relative error", "best max relative error"),
            "benchmark": benchmark_block(report["dimension_sweep_benchmark"]),
            "decision": decision_block(report),
        },
        args.check,
        "python3 validation/scripts/render_conditional_mode_directional_spike.py",
    )


if __name__ == "__main__":
    main()
