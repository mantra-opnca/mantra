#!/usr/bin/env python3
"""Render the matrix and the refusal table of `validation/optimizer_capabilities/README.md` from
`reports/matrix.json` (issue #308). `--check` writes nothing and fails when the page is out of
date.

    python3 validation/scripts/render_optimizer_capabilities.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# The columns share a page this way; every optimizer of the report must be in one of them.
GROUPS = {
    "Marginal optimizers": [
        "natural-gradient", "fisher", "euclidean", "bfgs", "lbfgs", "rbfgs", "rtr",
        "joint-simultaneous", "group-lasso",
    ],
    "Population searches": ["gage", "cma-es", "multistart", "ess"],
    "Stages with their own objective": [
        "full-fisher-rao-trust-region", "iterative-two-stage", "saem", "importance-sampling",
        "importance-em", "variational", "nuts", "metropolis-gibbs", "npag",
    ],
}


def matrix_block(report):
    cells = report["cells"]
    names = [o["name"] for o in report["optimizers"]]
    grouped = [name for group in GROUPS.values() for name in group]
    if sorted(grouped) != sorted(names):
        raise SystemExit(f"GROUPS does not list the report's optimizers: {sorted(set(grouped) ^ set(names))}")
    parts = []
    for title, group in GROUPS.items():
        rows = [
            [feature] + ["runs" if cells[feature][name] == "runs" else "refused" for name in group]
            for feature in report["features"]
        ]
        parts.append(f"**{title}**\n\n" + table(["Feature"] + [f"`{n}`" for n in group], ["---"] * (len(group) + 1), rows))
    total = len(names) * len(report["features"])
    runs = sum(cells[f][n] == "runs" for f in report["features"] for n in names)
    parts.append(f"{runs} of {total} cells run; the other {total - runs} are refused by name before any step.")
    return "\n\n".join(parts)


def refusal_block(report):
    rows = []
    for feature in report["features"]:
        by_text = {}
        for optimizer in report["optimizers"]:
            name = optimizer["name"]
            found = report["cells"][feature][name]
            if found == "runs":
                continue
            if not found.startswith("refused: "):
                raise SystemExit(f"{feature} / {name} is neither run nor refused: {found}")
            text = found.removeprefix("refused: ").replace("|", "\\|")
            by_text.setdefault(text, []).append(f"`{name}`")
        rows += [[feature, ", ".join(names), text] for text, names in by_text.items()]
    return table(["Feature", "Optimizers", "What the refusal says"], ["---", "---", "---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = Path(args.root) / "validation/optimizer_capabilities"
    report = json.loads((folder / "reports/matrix.json").read_text())
    blocks = {"matrix": matrix_block(report), "refusals": refusal_block(report)}
    render(
        folder / "README.md",
        blocks,
        args.check,
        "python3 validation/scripts/render_optimizer_capabilities.py .",
    )


if __name__ == "__main__":
    main()
