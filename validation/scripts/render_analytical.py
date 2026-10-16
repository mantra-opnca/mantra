#!/usr/bin/env python3
"""Render the K0KA oracle table and the dose and observation designs of
`validation/analytical/README.md` from `reports/special_absorption_oracle.json` and the committed events
fixtures (issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_analytical.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

MODELS = [
    ("k0ka", "K0KA", "mammillary_k0ka"),
    ("k0ka_linked", "K0KA*", "mammillary_k0ka"),
    ("k0ka_single", "K0KA (single)", "mammillary_k0ka_single"),
    ("k0ka_star_single", "K0KA* (single)", "mammillary_k0ka_single"),
]


def events(root, name):
    document = json.loads((root / "fixtures" / f"{name}.events.json").read_text())
    doses = [r for r in document["records"] if r["kind"] == "dose"]
    observed = sorted(r["time"] for r in document["records"] if r["kind"] == "observation")
    return doses, observed


def oracle_block(root, report):
    rows = []
    for key, label, fixture in MODELS:
        item = report["models"][key]
        doses, _ = events(root, fixture)
        rows.append([label, len(doses), item["observations"], f"{item['max_absolute_error']:.2e}", f"{item['tolerance']:.0e}"])
    return table(
        ["model", "doses", "observations", "maximum absolute error", "tolerance"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    )


def two_dose_block(root):
    doses, observed = events(root, "mammillary_k0ka")
    parts = [f"{d['amount']:g} mg at t={d['time']:g} h" for d in doses]
    number = {2: "two", 3: "three"}.get(len(doses), str(len(doses)))
    return (
        f"The multi-dose regression figure (`special-absorption-oracle.svg`) uses {number} doses ({', '.join(parts)}) and "
        f"{len(observed)} observations, and shows two distinct absorption humps, one per dose. This is **correct and\n"
        "expected behavior**: K0KA uses linear superposition (each dose contributes independently), so\n"
        "every dose produces its own peak. A second hump in the multi-dose profile is not a bug; it is the\n"
        "direct consequence of a second dose arriving during the elimination phase of the first."
    )


def single_dose_block(root):
    doses, observed = events(root, "mammillary_k0ka_single")
    return (
        f"`fixtures/mammillary_k0ka_single.events.json` uses {'a single' if len(doses) == 1 else len(doses)} "
        f"{doses[0]['amount']:g} mg dose with {len(observed)} dense observations (t = {observed[0]:g} to {observed[-1]:g} h) that "
        "span the lag phase, zero-order absorption phase, transition at `Tlag + TK0`, first-order peak, and full "
        "elimination tail."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "analytical"
    report = json.loads((layer / "reports" / "special_absorption_oracle.json").read_text())
    render(
        layer / "README.md",
        {
            "special-absorption-oracle": oracle_block(root, report),
            "two-dose-design": two_dose_block(root),
            "single-dose-design": single_dose_block(root),
        },
        args.check,
        "python3 validation/scripts/render_analytical.py .",
    )


if __name__ == "__main__":
    main()
