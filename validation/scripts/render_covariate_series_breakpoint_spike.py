#!/usr/bin/env python3
"""Render the series-change breakpoint spike's check table into
`validation/covariate_series_breakpoint_spike/README.md` from
`reports/covariate_series_breakpoint_spike.json` (issue #174). `--check` writes nothing and fails
when the page is out of date.

    python3 validation/scripts/render_covariate_series_breakpoint_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def checks_block(report):
    n = len(report["cases"])
    rows = [
        ("Segmented `ForwardValue` value vs. closed-form oracle", report["max_value_relative_error"], "< 1e-10", lambda v: v < 1e-10),
        ("Segmented `ForwardValue` gradient vs. symbolic oracle", report["max_gradient_relative_error_vs_symbolic"], "< 1e-10", lambda v: v < 1e-10),
        ("Symbolic oracle vs. finite-difference (oracle self-check)", report["max_symbolic_vs_finite_difference_relative_error"], "< 1e-4", lambda v: v < 1e-4),
    ]
    body = [[label, sci(value), gate, "yes" if ok(value) else "**no**"] for label, value, gate, ok in rows]
    control = report["min_monolithic_wrong_value_relative_difference"]
    body.append(
        [
            "Monolithic-wrong-value vs. truth (negative control, *min* across cases)",
            sci(control),
            "must be large",
            "n/a (read the value)",
        ]
    )
    return table(
        ["Check", f"Max across {n} cases", "Gate", "Met"],
        ["---", "---:", "---:", "---"],
        body,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "covariate_series_breakpoint_spike"
    report = json.loads((layer / "reports" / "covariate_series_breakpoint_spike.json").read_text())
    n = len(report["cases"])
    render(
        layer / "README.md",
        {"checks": checks_block(report), "case-count": NUMBER_WORDS.get(n, str(n))},
        args.check,
        "python3 validation/scripts/render_covariate_series_breakpoint_spike.py",
    )


if __name__ == "__main__":
    main()
