#!/usr/bin/env python3
"""Render the four convergence and isometry tables of `validation/manifolds/README.md` from
`reports/manifold_validation.json`, which the `manifold_validation` example writes (issue #174).
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_manifolds.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_manifolds.py"


def tex(value, digits=2):
    """`$1.57 \\times 10^{-5}$` (zero is `$0.00 \\times 10^0$`)."""
    if value == 0:
        return f"$0.{'0' * digits} \\times 10^0$"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def require(condition, message):
    if not condition:
        raise SystemExit(f"{message}; the page's prose no longer matches its report")


def power(value):
    """`+10^4` for 1e4, `-10^5` for -1e5."""
    exponent = round(math.log10(abs(value)))
    require(math.isclose(abs(value), 10.0**exponent), f"tangent entry {value} is not a power of ten")
    return f"{'+' if value > 0 else '-'}10^{exponent}"


def blocks(report):
    ordered = report["ordered_simplex"]
    ordered_table = table(
        ["Step Size $h$", "Max Jacobian Error vs. Oracle", "Max Hessian Error vs. Oracle"],
        [":---:", ":---:", ":---:"],
        [
            [tex(row["h"], 1), tex(row["max_jacobian_error"]), tex(row["max_hessian_error"])]
            for row in ordered["rows"]
        ],
    )
    probability_table = table(
        ["Step Size $h$", "Max Jacobian Error vs. Oracle"],
        [":---:", ":---:"],
        [[tex(row["h"], 1), tex(row["max_jacobian_error"])] for row in report["probability_simplex"]["rows"]],
    )
    stress_rows = []
    for row in report["retraction_stress"]["rows"]:
        require(row["valid_interior"], f"retraction of {row['tangent']} left the interior")
        tangent = ", ".join(power(entry) for entry in row["tangent"])
        stress_rows.append(
            [
                f"Tangent $[{tangent}]$",
                tex(row["min_increment"]),
                tex(row["normalized_margin"]),
                "**PASS** (interior preserved)",
            ]
        )
    stress_table = table(
        ["Adversarial Perturbation", "Minimum Increment $\\Delta_{min}$", "Normalized Margin $\\mu$", "Boundary Valid?"],
        [":---:", ":---:", ":---:", ":---:"],
        stress_rows,
    )
    transport = report["vector_transport"]
    require(transport["within_1e_14"], "the transport isometry error is no longer below 1e-14")
    isometry = "\n".join(
        [
            f"- Metric $G_x$ inner product: ${transport['inner_product_at_x']:.12f}$",
            f"- Metric $G_y$ transported inner product: ${transport['inner_product_at_y_transported']:.12f}$",
            f"- **Isometry Error:** {tex(transport['isometry_error'])} (exact to $< 10^{{-14}}$)",
        ]
    )
    return {
        "ordered-simplex": ordered_table,
        "probability-simplex": probability_table,
        "retraction-stress": stress_table,
        "transport": isometry,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "manifolds"
    report = json.loads((layer / "reports" / "manifold_validation.json").read_text())
    render(layer / "README.md", blocks(report), args.check, COMMAND)


if __name__ == "__main__":
    main()
