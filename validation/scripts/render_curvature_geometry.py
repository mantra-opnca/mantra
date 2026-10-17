#!/usr/bin/env python3
"""Render the findings and the cost table of `validation/curvature_geometry/README.md` from its reports
(issue #48, issue #174).

The analytic fixtures, baselines, gate tables and sweep table between the GENERATED markers belong to
`curvature_geometry_evidence.py`; this script renders the prose around them: the four findings (from
`reports/pkpd_gate.json`, `reports/pkpd_gate_mle.json`, `reports/mc_sweep.json` and the oral and
Michaelis-Menten curvature reports) and the reproducing table (the sweep's cost is the sum of its
recorded seconds). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_curvature_geometry.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

GATE_RHO = 0.7


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties (the evidence script's rule)."""

    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    a, b = rank(x), rank(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return num / den if den else float("nan")


PREDICTORS = {
    "scalar": lambda r: abs(r["scalar_curvature"]),
    "sectional": lambda r: r["max_abs_sectional"],
    "condition": lambda r: r["log10_condition"],
    "inverse_lambda": lambda r: 1.0 / r["lambda_min"],
    "straight": lambda r: r["straight_probe_asymmetry"],
    "geodesic": lambda r: r["geodesic_departure"],
}


def gate_rhos(gate):
    scenarios = gate["scenarios"]
    usable = [
        r
        for r in scenarios
        if r["geometry_status"] != "failed" and r["profile_asymmetry"] is not None and r["scalar_curvature"] is not None
    ]
    rho = {}
    for name, f in PREDICTORS.items():
        pairs = [(f(r), r["profile_asymmetry"]) for r in usable if f(r) is not None]
        rho[name] = spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) > 2 else float("nan")
    baselines = [abs(v) for k, v in rho.items() if k not in ("scalar", "sectional") and not math.isnan(v)]
    best = max(baselines, default=float("nan"))
    met = not math.isnan(rho["scalar"]) and rho["scalar"] >= GATE_RHO and rho["scalar"] > best
    return {
        "rho": rho,
        "n": len(usable),
        "total": len(scenarios),
        "failed": [r for r in scenarios if r["geometry_status"] == "failed"],
        "met": met,
        "best_baseline": best,
        "usable": usable,
    }


def number(x, digits=3):
    return f"{x:.{digits}g}"


def finding_1(pkpd, mle, oral, mm):
    k_gate = [abs(r["scalar_curvature"]) for g in (pkpd, mle) for r in g["scenarios"] if r["geometry_status"] != "failed"]
    k_base = [abs(oral["curvature"]["scalar_curvature"]), abs(mm["curvature"]["scalar_curvature"])]
    # K ~ squared residual scale in v1: the ratio to the residual-scale-1 scenario at the same anchor
    by = {(r["ic50"], r["residual_scale"]): r for r in pkpd["scenarios"] if r["geometry_status"] != "failed"}
    ratios = []
    for (ic50, scale), r in by.items():
        if scale != 1.0 and (ic50, 1.0) in by:
            ratios.append((scale, r["scalar_curvature"] / by[(ic50, 1.0)]["scalar_curvature"]))
    proportional = ratios and all(abs(ratio / scale**2 - 1.0) < 0.15 for scale, ratio in ratios)
    def spread(scale):
        values = [v for s, v in ratios if s == scale]
        lo, hi = f"{min(values):.1f}", f"{max(values):.1f}"
        return lo if lo == hi else f"{lo}-{hi}"

    ratio_text = ", ".join(f"{spread(scale)} for a residual scale of {scale:g}" for scale in sorted({s for s, _ in ratios}))
    return (
        "1. **Curvature is real but tiny at the information scales these models have.** In `K` units of\n"
        "   inverse squared information distance, every eta=0 expected-FIM scenario here whose geometry did not fail has\n"
        f"   `|K| <= {number(max(k_gate))}` (oral and MM baselines: `|K| <= {number(max(k_base))}`). Because `K` scales like `1 / G`, it grows as the data get noisier\n"
        + (
            f"   (in v1, where the data and anchor are held fixed, `K` is almost exactly proportional to the squared\n"
            f"   residual scale: the ratio to the residual-scale-1 scenario at the same anchor is {ratio_text}) and\n"
            if proportional
            else "   (v1 holds the data and anchor fixed; `K` is **not** proportional to the squared residual scale there) and\n"
        )
        + "   it is largely a restatement of \"less information\", which `1 / lambda_min` and the condition\n"
        "   number already measure."
    )


def finding_2(g):
    r = g["rho"]
    anchors = sorted({x["ic50"] for x in g["failed"]})
    failed = "at IC50 = " + ", ".join(f"{a:g}" for a in anchors) + " mg"
    negative = sum(1 for x in g["usable"] if x["profile_delta_minus"] < 0 or x["profile_delta_plus"] < 0)
    straight = {x["straight_probe_asymmetry"] for x in g["scenarios_all"]}
    verdict = "met" if g["met"] else "not met"
    lines = [
        f"2. **PKPD gate, v1 (truth anchor): {verdict}.** `rho(|K|, A) = {r['scalar']:.3f}` over the {g['n']} scenarios whose",
        f"   geometry did not fail ({g['total']} in the design), "
        + ("below" if r["scalar"] < GATE_RHO else "not below")
        + f" the predeclared {GATE_RHO}, "
        + ("and below" if r["scalar"] < max(abs(r["inverse_lambda"]), abs(r["geodesic"])) else "and not below")
        + f" `1 / lambda_min` ({r['inverse_lambda']:.3f}) and the geodesic",
        f"   departure ({r['geodesic']:.3f}). The {len(g['failed'])} scenarios that fail explicitly ({failed}; the expected FIM is",
        "   rank deficient there) stay in the table. v1 also showed a design flaw: "
        + (
            f"the anchor is not the profile minimum ({negative} of {g['n']} usable scenarios have a negative `D`), and the straight-probe baseline is a constant {straight.pop():g}."
            if len(straight) == 1
            else f"the anchor is not the profile minimum ({negative} of {g['n']} usable scenarios have a negative `D`)."
        ),
    ]
    return "\n".join(lines)


def finding_3(g):
    r = g["rho"]
    verdict = "met" if g["met"] else "not met"
    return (
        f"3. **PKPD gate, v2 (MLE anchor, declared after seeing v1): {verdict}.** `rho(|K|, A) = {r['scalar']:.2f}` over {g['n']}\n"
        f"   scenarios against {r['geodesic']:.2f} for geodesic departure and {r['condition']:.2f} for the condition number. "
        + (
            "Curvature does\n   not beat the simpler baselines on this outcome."
            if not g["met"]
            else "Curvature beats\n   the simpler baselines on this outcome."
        )
    )


def finding_4(sweep):
    runs = sweep["monte_carlo"]
    values = [r["scalar_curvature"] for r in runs]
    samples = sorted({r["samples"] for r in runs})
    seeds = sorted({r["seed"] for r in runs})
    stable = all(r["scalar_stable"] for r in runs)
    det = sweep["deterministic"]["scalar_curvature"]
    near = [r for r in runs if abs(r["scalar_curvature"] - det) <= 0.1 * abs(det)]
    return (
        "4. **Monte Carlo curvature is not trustworthy at these replicate counts even though it passes the\n"
        "   step-stability check, so the kind is rejected for curvature.** "
        + (f"All {len(runs)} runs" if stable else f"{sum(r['scalar_stable'] for r in runs)} of {len(runs)} runs")
        + f" ({samples[0]}-{samples[-1]} replicates x {len(seeds)} seeds) report `scalar_stable = "
        + ("true" if stable else "true` for the stable ones")
        + f"`, yet\n   the scalar curvature ranges from {min(values):+.2f} to {max(values):+.2f} across seeds and counts, does not settle as\n"
        f"   replicates grow, and "
        + ("none is" if not near else f"{len(near)} of {len(runs)} are")
        + f" within 10% of the deterministic {det:+.3f}. A fixed seed (common random numbers)\n"
        "   makes the field smooth, not unbiased: the derivative of a sampled metric is dominated by its\n"
        "   sampling structure. `reports/oral_curvature_report.monte_carlo.json`\n"
        "   is the explicit rejection report (`status: unsupported`)."
    )


def gate_cost(pkpd, mle):
    """The gate's cost from the wall times its two reports record (`curvature_pkpd_gate.py`)."""
    recorded = [report.get("wall_seconds") for report in (pkpd, mle)]
    if any(value is None for value in recorded):
        return "release run; its wall time is recorded by the next run of the recipe (the committed reports predate it)"
    total = sum(recorded)
    return f"{total / 60:.1f} min ({recorded[0]:.0f} s for v1 and {recorded[1]:.0f} s for v2, release, from the reports)"


def reproducing(sweep, pkpd, mle):
    seconds = sum(r["seconds"] for r in sweep["monte_carlo"])
    return table(
        ["Evidence", "Command", "Cost"],
        ["---", "---", "---"],
        [
            ["Analytic fixtures, baselines, tables and plots below", "`just validation`", "seconds"],
            [
                "PKPD gate (v1 and v2)",
                "`just curvature-pkpd-gate`",
                gate_cost(pkpd, mle),
            ],
            [
                "Monte Carlo replicate sweep",
                "recorded, not a recipe: `reports/mc_sweep.json` was produced by `validation/scripts/curvature_mc_sweep.py` "
                "before the kind was demoted (see its docstring for what re-running needs)",
                f"{seconds / 60:.1f} min ({seconds:.0f} s, summed from the report)",
            ],
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "curvature_geometry"
    reports = layer / "reports"

    def load(name):
        return json.loads((reports / name).read_text())

    pkpd, mle = load("pkpd_gate.json"), load("pkpd_gate_mle.json")
    sweep = load("mc_sweep.json")
    oral, mm = load("oral_curvature_report.json"), load("mm_curvature_report.json")
    g1, g2 = gate_rhos(pkpd), gate_rhos(mle)
    g1["scenarios_all"] = pkpd["scenarios"]
    render(
        layer / "README.md",
        {
            "finding-1": finding_1(pkpd, mle, oral, mm),
            "finding-2": finding_2(g1),
            "finding-3": finding_3(g2),
            "finding-4": finding_4(sweep),
            "reproducing": reproducing(sweep, pkpd, mle),
        },
        args.check,
        "python3 validation/scripts/render_curvature_geometry.py",
    )


if __name__ == "__main__":
    main()
