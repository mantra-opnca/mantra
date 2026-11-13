#!/usr/bin/env python3
"""Render the occasion-aware Monte Carlo cross-check into `validation/iov_uncertainty/README.md` from
`reports/occasion_uncertainty_monte_carlo.json` (`just iov-uncertainty-spike`; issue #174).
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_iov_uncertainty.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

NAMES = {"omega_variance[ETA_CL]": "omega_variance", "pi_variance[KAPPA_CL]": "pi_variance"}
# The run at 4f3bc5ca, before issue #330, when the analytic fixed block was `J^T R^-1 J` at
# latent = 0 (issue #279: a superseded run the page still reads keeps its own name).
SUPERSEDED = "occasion_uncertainty_monte_carlo_4f3bc5ca.json"


def values(entries):
    return ", ".join(f"{name} {value:g}" for name, value in entries.items())


def monte_carlo_block(report):
    counts = report["replicate_counts"]
    design = report["design"]
    rows, dense, block = [], [], []
    for entry in report["per_parameter"]:
        rows.append(
            [
                f"`{NAMES.get(entry['parameter'], entry['parameter'])}`",
                f"{entry['empirical_sd']:#.3g}",
                f"{entry['dense_analytic_sd']:#.3g}",
                f"{entry['empirical_over_dense_ratio']:.3f}",
                f"{entry['block_diagonal_analytic_sd']:#.3g}",
                f"{entry['empirical_over_block_diagonal_ratio']:.3f}",
            ]
        )
        dense.append(entry["empirical_over_dense_ratio"])
        block.append(entry["empirical_over_block_diagonal_ratio"])
    ratios = dense + block
    others = ", ".join(row[0] for row in rows)
    return (
        f"Design: {design['subjects']} subjects x {design['occasions_per_subject']} occasions; truth "
        f"`{values(report['truth'])}`; start `{values(report['start'])}`.\n\n"
        f"**Result ({counts['requested']} replicates, seed {report['seed']}): {counts['converged']} "
        f"converged, {counts['non_converged']} non-converged, {counts['errored']} errored.**\n\n"
        + table(
            ["parameter", "empirical SD", "dense SD", "empirical / dense", "block-diagonal SD",
             "empirical / block-diagonal"],
            ["---", "--:", "--:", "--:", "--:", "--:"],
            rows,
        )
        + f"\n\n{others} calibrate close to 1 (empirical/analytic SD ratio {min(ratios):.2f}–"
        f"{max(ratios):.2f} over both comparators); which comparator is closer varies by parameter "
        f"and is close either way (mean `abs(ratio - 1)` over those {len(dense)} parameters: dense "
        f"{sum(abs(r - 1) for r in dense) / len(dense):.3f}, block-diagonal "
        f"{sum(abs(r - 1) for r in block) / len(block):.3f})."
    )


def cl_block(report, superseded):
    def cl(document):
        return next(item for item in document["per_parameter"] if item["parameter"] == "CL")

    entry, before = cl(report), cl(superseded)
    same = entry["empirical_over_dense_ratio"] == entry["empirical_over_block_diagonal_ratio"]
    return (
        f"**`CL`'s empirical/analytic SD ratio is {entry['empirical_over_dense_ratio']:.2f}"
        + (", for both comparators identically.**" if same else
           f" (dense) and {entry['empirical_over_block_diagonal_ratio']:.2f} (block-diagonal).**")
        + f" Before issue #330 it was {before['empirical_over_dense_ratio']:.2f} (dense analytic SD "
        f"{before['dense_analytic_sd']:#.3g} against an empirical SD of "
        f"{before['empirical_sd']:#.3g}; `reports/{SUPERSEDED}`)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "iov_uncertainty"
    report = json.loads((layer / "reports" / "occasion_uncertainty_monte_carlo.json").read_text())
    render(
        layer / "README.md",
        {
            "monte-carlo": monte_carlo_block(report),
            "cl-ratio": cl_block(
                report, json.loads((layer / "reports" / SUPERSEDED).read_text())
            ),
        },
        args.check,
        "python3 validation/scripts/render_iov_uncertainty.py",
    )


if __name__ == "__main__":
    main()
