#!/usr/bin/env python3
"""Render the group-hub Monte Carlo cross-check into `validation/group_uncertainty/README.md` from
`reports/group_uncertainty_monte_carlo.json` (`just group-uncertainty-full`; issue #174).
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_group_uncertainty.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

NAMES = {
    "omega_variance[ETA_CL]": "omega_variance",
    "sigma_group_variance[KAPPA_SITE]": "sigma_group_variance",
    "SIGMA": "SIGMA_ADD",
}
EXEMPT = "CL"


def values(entries):
    return ", ".join(f"{name} {value:g}" for name, value in entries.items())


def monte_carlo_block(report):
    counts = report["replicate_counts"]
    design = report["design"]
    rows = []
    ratios = []
    for entry in report["per_parameter"]:
        if entry["parameter"] == EXEMPT:
            continue
        ratios.append(entry["empirical_over_analytic_ratio"])
        rows.append(
            [
                f"`{NAMES.get(entry['parameter'], entry['parameter'])}`",
                f"{entry['analytic_sd']:#.3g}",
                f"{entry['empirical_sd']:#.3g}",
                f"{entry['empirical_over_analytic_ratio']:.2f}",
            ]
        )
    names = ", ".join(row[0] for row in rows)
    return (
        f"Design: {design['groups']} groups x {design['subjects_per_group']} subjects; truth "
        f"`{values(report['truth'])}`; start `{values(report['start'])}`.\n\n"
        f"**Result ({counts['requested']} replicates, seed {report['seed']}): {counts['converged']} "
        f"converged, {counts['non_converged']} non-converged, {counts['errored']} errored.**\n\n"
        + table(
            ["parameter", "analytic SD", "empirical SD", "empirical / analytic"],
            ["---", "--:", "--:", "--:"],
            rows,
        )
        + f"\n\n{names} calibrate close to 1 (empirical/analytic SD ratio {min(ratios):.2f}–"
        f"{max(ratios):.2f}), on a single-seed run rather than a repeated-seed sweep; the occasion "
        "tier's comparators are in [`../iov_uncertainty`](../iov_uncertainty/README.md#evidence)."
    )


def cl_block(report):
    entry = next(item for item in report["per_parameter"] if item["parameter"] == EXEMPT)
    return (
        f"**`CL`'s empirical/analytic SD ratio is {entry['empirical_over_analytic_ratio']:.2f}** "
        f"(analytic SD {entry['analytic_sd']:#.3g}, empirical SD {entry['empirical_sd']:#.3g})."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "group_uncertainty"
    report = json.loads((layer / "reports" / "group_uncertainty_monte_carlo.json").read_text())
    render(
        layer / "README.md",
        {"monte-carlo": monte_carlo_block(report), "cl-ratio": cl_block(report)},
        args.check,
        "python3 validation/scripts/render_group_uncertainty.py",
    )


if __name__ == "__main__":
    main()
