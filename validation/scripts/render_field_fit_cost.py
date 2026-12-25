#!/usr/bin/env python3
"""Render `validation/field_fit_cost/README.md`'s table from its report and hold the page's statements
to it (issue #165). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_field_fit_cost.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_field_fit_cost.py"
ROUTES = ("matrix_exponential", "integrator_default", "integrator_rodas4_jet")


def verify(held):
    """What the page says in words."""
    def seconds(cells, route):
        return held[cells][route].get("seconds", float("inf"))
    fastest = {cells: min(ROUTES, key=lambda r: seconds(cells, r)) for cells in held}
    assert fastest[16] == fastest[32] == "matrix_exponential"
    assert fastest[64] == fastest[128] == "integrator_rodas4_jet"
    assert seconds(64, "matrix_exponential") > 1.5 * seconds(64, "integrator_rodas4_jet")
    assert seconds(128, "matrix_exponential") > 4 * seconds(128, "integrator_rodas4_jet")
    default, jet = seconds(256, "integrator_default"), seconds(256, "integrator_rodas4_jet")
    assert max(default, jet) < 1.3 * min(default, jet)
    assert held[256]["matrix_exponential"]["status"] == "over_limit"
    assert all(row["status"] != "ended" for row in held[512].values())
    for routes in held.values():
        values = [row["objective"] for row in routes.values() if row["status"] == "ended"]
        assert all(abs(v - values[0]) <= 1e-6 * abs(values[0]) for v in values)


def shown(row, limit):
    return {"ended": lambda: f"{row['seconds']:.2f}", "over_limit": lambda: f"over {limit}",
            "not_run_after_limit": lambda: "not run", "failed": lambda: "failed"}[row["status"]]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = args.root / "validation/field_fit_cost"
    report = json.loads((folder / "reports/field_fit_cost.json").read_text())
    held = {}
    for row in report["rows"]:
        held.setdefault(row["cells"], {})[row["route"]] = row
    verify(held)
    rows = [[cells, *(shown(routes[r], report["limit_seconds"]) for r in ROUTES)]
            for cells, routes in held.items()]
    text = table(["cells", "matrix exponential (default)", "integrator, default steppers",
                  "integrator, `rodas4_jet`"], ["---:"] * 4, rows)
    render(folder / "README.md", {"seconds": text}, args.check, COMMAND)


if __name__ == "__main__":
    main()
