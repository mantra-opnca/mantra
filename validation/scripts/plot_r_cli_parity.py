#!/usr/bin/env python3
"""The R/CLI parity matrix (issue #43) as a figure: one row per case, one column per check.

Each cell is identical (teal), differs (orange) or not applicable (blank). The checks are the
report, the other files the command writes, the run bundle's files, its manifest outside the run
fields, and whether the R bundle verifies. Drawn from `reports/r_cli_parity.json` into
`assets/r-cli-parity.{svg,png}`.

    python3 validation/scripts/plot_r_cli_parity.py [ROOT]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

CHECKS = ("Report", "Other files", "Bundle files", "Bundle manifest", "R bundle verifies")


def cells(case):
    if case.get("error"):
        return [0] * len(CHECKS)
    files = case["files"]
    bundle = case.get("bundle")
    value = lambda holds: 1 if holds else 0  # noqa: E731
    return [
        value(case["report_identical"]),
        value(all(f["identical"] for f in files)) if files else -1,
        value(bundle["files_identical"] == bundle["files"]) if bundle else -1,
        value(bundle["manifest_identical"]) if bundle else -1,
        value(bundle["r_bundle_valid"]) if bundle else -1,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "r_cli_parity"
    report = json.loads((layer / "reports" / "r_cli_parity.json").read_text())
    cases = report["cases"]
    grid = [cells(case) for case in cases]
    ds.use()
    figure, axes = plt.subplots(figsize=(7.5, 0.24 * len(cases) + 1.6))
    colours = ListedColormap([ds.BG_CARD, ds.ORANGE, ds.TEAL])
    axes.imshow([[value + 1 for value in row] for row in grid], cmap=colours, vmin=0, vmax=2, aspect="auto")
    axes.set_xticks(range(len(CHECKS)), CHECKS, rotation=20, ha="right", fontsize=8)
    axes.set_yticks(range(len(cases)), [case["id"] for case in cases], fontsize=7)
    axes.set_xticks([x - 0.5 for x in range(1, len(CHECKS))], minor=True)
    axes.set_yticks([y - 0.5 for y in range(1, len(cases))], minor=True)
    axes.grid(which="minor", color=ds.BG_DARK, linewidth=1.5)
    axes.tick_params(which="minor", length=0)
    passed = sum(1 for case in cases if case["passed"])
    axes.set_title(f"R vs CLI, same arguments: {passed} / {len(cases)} cases identical\n"
                   "teal identical, orange differs, blank not applicable", fontsize=9)
    figure.tight_layout()
    assets = layer / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    figure.savefig(assets / "r-cli-parity.svg", metadata={"Date": None})
    figure.savefig(assets / "r-cli-parity.png", dpi=110, metadata={"Software": None})
    plt.close(figure)


if __name__ == "__main__":
    main()
