#!/usr/bin/env python3
"""Render the tables of `validation/design_comparison/README.md` from `reports/comparison.json`
(issue #49), failing when a statement of the page no longer holds: every block-diagonal stage agrees,
every FIM and criterion stage agrees within its tolerance, the refused case is refused, and the
`hlf` study's difference is smallest at a step of at least `1e-4` and grows below it. `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_design_comparison.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def sci(value):
    if value is None:
        return ""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fail(message):
    raise SystemExit(f"design_comparison: {message}")


def yes(flag):
    return "yes" if flag else "**no**"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "design_comparison"
    c = json.loads((layer / "reports" / "comparison.json").read_text())
    rows, hlf_rows, optima_rows = [], [], []
    for key, e in c.items():
        if not isinstance(e, dict) or "tool" not in e:
            if isinstance(e, dict) and "refused" in e:
                rows.append([f"`{key}`", "", "refused: " + e["refused"], "", "", "", ""])
            continue
        case, tool, variant = key.split(".")
        for stage in ("fim", "criterion"):
            if not e[stage]["agrees"]:
                fail(f"{key}: the {stage} stage disagrees ({e[stage]['difference']:.2e} > {e[stage]['tolerance']:.2e})")
        if variant == "block_diagonal" and e["gradient"] and not e["gradient"]["agrees"]:
            fail(f"{key}: the gradient stage disagrees")
        if e["gradient"] and e["gradient"]["coarse_difference"] > 1e-2:
            fail(f"{key}: at PopED's steps x10 its gradient is {e['gradient']['coarse_difference']:.1e} from mantra's")
        for name, o in e["optima"].items():
            if abs(o["mantra_value_at"] - o["tool_value"]) > 1e-4:
                fail(f"{key}: mantra's value of {name}'s design differs from the tool's by more than 1e-4")
            if not o["agrees"] and o["efficiency"] > 1.0 + 1e-9:
                fail(f"{key}: {name}'s design beats mantra's optimum")
        g = e["gradient"]
        rows.append([f"`{case}`", f"{e['tool']} {e['tool_fim'].split(' ', 1)[1]}", f"`{variant}`",
                     f"{sci(e['fim']['difference'])} (tol. {sci(e['fim']['tolerance'])}) {yes(e['fim']['agrees'])}",
                     f"{sci(e['criterion']['difference'])} (tol. {sci(e['criterion']['tolerance'])}) {yes(e['criterion']['agrees'])}",
                     (f"{sci(g['difference'])} (tol. {sci(g['tolerance'])}) {yes(g['agrees'])}; "
                      f"at steps x10: {sci(g['coarse_difference'])}") if g else "not exposed",
                     f"{e['fim']['largest_at']}"])
        for name, o in e["optima"].items():
            optima_rows.append([f"`{case}`", f"{e['tool']} `{variant}`", name,
                                ", ".join(f"{t:.3f}" for t in o["times"]),
                                ", ".join(f"{t:.3f}" for t in e["mantra_optimum_times"]),
                                f"{o['efficiency']:.6f}", sci(abs(o["mantra_value_at"] - o["tool_value"])), yes(o["agrees"])])
        if "hlf_study" in e:
            study = e["hlf_study"]
            best = min(study, key=lambda r: r["difference"])
            if best["hlf"] < 1e-4:
                fail(f"{key}: the hlf study's smallest difference is at {best['hlf']}")
            below = [r["difference"] for r in study if r["hlf"] <= 1e-5]
            if below != sorted(below):
                fail(f"{key}: below 1e-5 the difference does not grow as the step shrinks")
            for r in study:
                hlf_rows.append([f"`{case}`", f"{r['hlf']:g}" + (" (default)" if r["hlf"] == 1e-5 else ""), sci(r["difference"])])
    stages = table(["case", "tool FIM", "mantra", "FIM: max scaled difference", "ln det: difference",
                    "time gradient: relative difference", "FIM: largest at"],
                   ["---", "---", "---", "---", "---", "---", "---"], rows)
    hlf = table(["case", "PopED `hlf`", "full FIM: max scaled difference from mantra"], ["---", "---:", "---:"], hlf_rows)
    optima = table(["case", "tool, mantra variant", "tool optimizer", "tool's optimum (h)", "mantra's optimum (h)",
                    "tool design's D-efficiency", "mantra vs tool value of the tool's design", "agrees"],
                   ["---", "---", "---", "---", "---", "---:", "---:", "---"], optima_rows)
    render(layer / "README.md", {"stages": stages, "hlf": hlf, "optima": optima}, args.check,
           "python3 validation/scripts/render_design_comparison.py")


if __name__ == "__main__":
    main()
