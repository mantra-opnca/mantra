#!/usr/bin/env python3
"""Render the tables of `validation/design_allocation/README.md` from `reports/comparison.json`
(issue #49), failing when a statement of the page no longer holds: the relaxed weights within 1e-6 of
the multiplicative algorithm's, the weight derivatives within 1e-5 of `p` off the floors and below it at
a floor, the exact allocation the exhaustive optimum, and the joint optimum's value within 1e-6 of the
oracle's. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_design_allocation.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def sci(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def fail(message):
    raise SystemExit(f"design_allocation: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "design_allocation"
    c = json.loads((layer / "reports" / "comparison.json").read_text())
    rows, eq_rows = [], []
    for name in ["relaxed", "floored"]:
        e = c[name]
        if e["max_abs_weight_difference"] > 1e-6:
            fail(f"{name}: relaxed weights differ by {e['max_abs_weight_difference']:.2e}")
        if e["selected"] != e["oracle_exact"] or not e["exchange_reached_best"]:
            fail(f"{name}: exact allocation {e['selected']} vs oracle {e['oracle_exact']}")
        groups = list(e["relaxed_weights"])
        fmt = lambda d, f: ", ".join(f"{g} {f(d[g])}" for g in groups)
        rows.append([f"`{name}`", ", ".join(f"{g} >= {v}" for g, v in e["floors"].items() if v) or "none",
                     fmt(e["relaxed_weights"], lambda v: f"{v:.6f}"), fmt(e["oracle_weights"], lambda v: f"{v:.6f}"),
                     sci(e["max_abs_weight_difference"]), fmt(e["rounded"], str), str(e["exchange_moves"]),
                     fmt(e["selected"], str), fmt(e["oracle_exact"], str), f"{e['exhaustive_count']}",
                     f"{e['relaxation_gap']:.2e}"])
        for g in groups:
            floor = e["floors"].get(g, 0)
            at_floor = floor and abs(e["relaxed_weights"][g] * 30 - floor) < 1e-6
            d = e["weight_gradient"][g]
            if at_floor:
                if not d < e["p"]:
                    fail(f"{name}: {g} at its floor has derivative {d}")
            elif abs(d - e["oracle_directional"][g]) > 1e-5 * e["p"] or (not e["floors"] and abs(d - e["p"]) > 1e-5 * e["p"]):
                fail(f"{name}: {g} derivative {d} vs oracle {e['oracle_directional'][g]}")
            eq_rows.append([f"`{name}`", g, "yes" if at_floor else "no", f"{d:.8f}", f"{e['oracle_directional'][g]:.8f}"])
    allocation = table(["case", "floors", "relaxed weights (mantra)", "relaxed weights (oracle)", "max abs. difference",
                        "efficient rounding", "exchange moves", "exact allocation", "oracle exact (exhaustive)",
                        "integer allocations", "relaxation gap"],
                       ["---", "---", "---", "---", "---:", "---", "---:", "---", "---", "---:", "---:"], rows)
    equivalence = table(["case", "group", "at its floor", "dPhi/dw_g (mantra)", "tr(M(w)^-1 M_g) (oracle)"],
                        ["---", "---", "---", "---:", "---:"], eq_rows)
    j = c["joint"]
    if abs(j["value_gap"]) > 1e-6:
        fail(f"joint value differs by {j['value_gap']:.2e}")
    joint = table(["", "mantra (relaxed)", "oracle"], ["---", "---", "---"], [
        ["group a times (h)", ", ".join(f"{t:.4f}" for t in j["relaxed_times"]["a"]), ", ".join(f"{t:.4f}" for t in j["oracle_times"]["a"])],
        ["group b times (h)", ", ".join(f"{t:.4f}" for t in j["relaxed_times"]["b"]), ", ".join(f"{t:.4f}" for t in j["oracle_times"]["b"])],
        ["weight of a", f"{j['relaxed_weight_a']:.6f}", f"{j['oracle_weight_a']:.6f}"],
        ["criterion", f"{j['relaxed_value']:.9f}", f"{j['oracle_value']:.9f}"],
        ["pressed constraints", ", ".join(f"`{p}`" for p in j["pressing"]) or "none", ""],
        ["exact allocation (a, b)", f"{j['exact_sizes'][0]}, {j['exact_sizes'][1]} ({j['exact_value']:.6f})", ""],
    ])
    render(layer / "README.md", {"allocation": allocation, "equivalence": equivalence, "joint": joint}, args.check,
           "python3 validation/scripts/render_design_allocation.py")


if __name__ == "__main__":
    main()
