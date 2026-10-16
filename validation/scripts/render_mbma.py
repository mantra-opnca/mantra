#!/usr/bin/env python3
"""Render the Stage 6 invariants table of `validation/mbma/README.md` from `reports/evidence.json` and
`fixtures/clt_grid.json` (issue #174). The recovery, moment, order-statistic and central-limit
blocks and the biomarker example are owned by `plot_mbma.py` and `plot_mbma_biomarker.py`.
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_mbma.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

PARAMETERS = ("mu", "sigma")


def sci(value):
    return f"{value:.1e}".replace("e-0", "e-").replace("e+0", "e+")


def invariants_block(evidence, grid):
    points = grid["points"]
    agreement = evidence["clt_grid"]
    k0 = min(p["retained"] for p in points)
    score = max(p["information"][n]["score_mean_in_standard_errors"] for p in points for n in PARAMETERS)
    exact = max(abs(p["information"][n]["information_ratio"] - 1.0) for p in points if p["censored_fraction"] == 0.0 for n in PARAMETERS)
    tv = [p["total_variation"] / p["total_variation_noise_floor"] for p in points if p["retained"] == k0 and p["censored_fraction"] > 0.0]
    fractions = sorted({p["censored_fraction"] for p in points})
    retained = sorted({p["retained"] for p in points})
    rows = [
        [
            "The bound applies to the shipped expressions, not to a formula written twice",
            f"`examples/mbma_evidence.rs` evaluates the production tree at all {len(points)} grid points × 3 probe positions and "
            f"reproduces scipy's whole-record NLL to {sci(agreement['max_nll_absolute_error'])} and the truncated moments to "
            f"{sci(agreement['max_moment_relative_error'])} relative",
            "The mean factor carries the $\\ln\\sigma$ Jacobian of the standardised grid and the count factor, a probability, "
            "must not: getting either wrong fails",
        ],
        [
            "With nothing censored the approximation is *exact*",
            f"KS distance at the Monte Carlo noise floor and $B/A$ within {exact:.3f} of 1 at every $k$",
            "The noise floor is measured on draws from the normal itself, not assumed",
        ],
        [
            "The score is unbiased at the truth",
            f"{agreement['draws'] // 1000}k draws per point; worst deviation {score:.1f} standard errors",
            "A composite that had truncation wrong would fail here first",
        ],
        [
            "The error falls off at the theoretical rates",
            "KS as $k^{-1/2}$, the information misstatement between $k^{-1/2}$ (skewness) and $k^{-1}$ (kurtosis), fitted and "
            "asserted per censored fraction",
            "A column that had degenerated into sampling noise has slope $\\approx 0$",
        ],
        [
            "The metric stands clear of its own noise",
            f"Total variation at $k = {k0}$ exceeds its noise floor by {min(tv):.1f}–{max(tv):.1f}x over the censored fractions "
            f"{min(f for f in fractions if f > 0):.0%}–{max(fractions):.0%}",
            "—",
        ],
    ]
    return table(["Invariant", "Oracle", "Negative control"], ["---", "---", "---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "mbma"
    evidence = json.loads((layer / "reports" / "evidence.json").read_text())
    grid = json.loads((layer / "fixtures" / "clt_grid.json").read_text())
    render(
        layer / "README.md",
        {"clt-invariants": invariants_block(evidence, grid)},
        args.check,
        "python3 validation/scripts/render_mbma.py .",
    )


if __name__ == "__main__":
    main()
