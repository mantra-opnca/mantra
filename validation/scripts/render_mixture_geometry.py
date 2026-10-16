#!/usr/bin/env python3
"""Render the Q1 product-rule check into `validation/mixture_geometry/README.md` from
`reports/evidence.json` (issue #174); the `evidence` block itself is written by
`plot_mixture_geometry.py`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_mixture_geometry.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render  # noqa: E402


def product_rule_block(evidence):
    q1 = evidence["q1_prediction_semantics"]
    residuals = [abs(subject["product_rule_residual"]) for config in q1["configs"] for subject in config["subjects"]]
    return (
        "The posterior-weighted derivative is the sum of its prediction and reassignment terms to a "
        f"largest absolute residual of {max(residuals):.1e} over the {len(residuals)} subject rows of the "
        "Q1 table below (`product_rule_residual`)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "mixture_geometry"
    evidence = json.loads((layer / "reports" / "evidence.json").read_text())
    render(
        layer / "README.md",
        {"q1-product-rule": product_rule_block(evidence)},
        args.check,
        "python3 validation/scripts/render_mixture_geometry.py",
    )


if __name__ == "__main__":
    main()
