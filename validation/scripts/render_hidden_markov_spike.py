#!/usr/bin/env python3
"""Render the cost table and the expected-information and simulation numbers of
`validation/hidden_markov_spike/README.md` from `reports/cost.json` and `reports/information.json`
(issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_hidden_markov_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COLUMNS = [(2, 3), (2, 12), (3, 6), (4, 6)]


def milliseconds(rows):
    return {(r["states"], r["records"], r["order"], r["dimension"]): 1000 * r["seconds"] for r in rows}


def cost_block(rows):
    ms = milliseconds(rows)
    states = sorted({r["states"] for r in rows})
    records = sorted({r["records"] for r in rows})
    body = []
    for k in states:
        for t in records:
            body.append([k, t, *[f"{ms[(k, t, o, d)]:.2f}" for o, d in COLUMNS]])
    shown = table(
        ["K", "T", "order 2, dim 3", "order 2, dim 12", "order 3, dim 6", "order 4, dim 6"],
        ["---", "---", "---", "---", "---", "---"],
        body,
    )
    t_lo, t_hi, k_lo, k_hi = records[0], records[-1], states[0], states[-1]
    t_ratios = [ms[(k, t_hi, o, d)] / ms[(k, t_lo, o, d)] for k in states for o, d in COLUMNS]
    k_ratios = [ms[(k_hi, t_hi, o, d)] / ms[(k_lo, t_hi, o, d)] for o, d in COLUMNS]
    prose = (
        "Milliseconds for one forward pass, release build (`cost.json`). "
        f"The cost grows with `T` (from `T = {t_lo}` to `T = {t_hi}` by {min(t_ratios):.1f}x to {max(t_ratios):.1f}x across the "
        f"cells, against a ratio of {t_hi / t_lo:.0f} for linear growth) and only weakly with `K` (from `K = {k_lo}` to `K = {k_hi}` "
        f"at `T = {t_hi}` by {min(k_ratios):.1f}x to {max(k_ratios):.1f}x, against {(k_hi / k_lo) ** 2:.2f} for `K^2`). "
        f"The largest cell is `K = {k_hi}`, `T = {t_hi}`, order 4, dimension 6 at {ms[(k_hi, t_hi, 4, 6)]:.2f} ms."
    )
    return f"{prose}\n\n{shown}"


def information_block(info):
    sampler = info["correct_sampler"]
    k = len(info["coordinates"])
    diagonal = [
        f"{sampler['mean_hessian'][i][i]:.3f} vs {sampler['mean_score_outer_product'][i][i]:.3f}" for i in range(k)
    ]
    return (
        f"- **Observed information** (the Hessian of the forward objective) is not usable as a metric: it is not\n"
        f"  positive definite in **{100 * sampler['fraction_hessian_not_positive_definite']:.1f} %** of datasets.\n"
        "- **Monte Carlo score outer product** `mean(s s^T)` is positive semi-definite by construction and unbiased\n"
        f"  for the expected information: its diagonal against the mean Hessian's is {', '.join(diagonal)} (coordinate order "
        f"{', '.join(f'`{c}`' for c in info['coordinates'])}), and the `H - s s^T` identity holds "
        f"(z = {sampler['hessian_minus_outer_z']:.2f} on the checked entry)."
    )


def information_setup_block(info):
    return (
        f"Measured on {info['draws']:,} simulated {info['records']}-record datasets at the true parameters "
        f"(`information.json`, {len(info['coordinates'])} coordinates):"
    )


def simulation_block(info):
    right, wrong = info["correct_sampler"], info["wrong_axis_sampler"]
    z = lambda s: [m / e for m, e in zip(s["mean_score"], s["score_se"])]  # noqa: E731
    correct_z, wrong_z = z(right), z(wrong)
    transition = {name: value for name, value in zip(info["coordinates"], wrong_z) if name.startswith("logit")}
    shown = " and ".join(f"{value:+.1f}" for value in transition.values())
    return (
        "Simulating the latent path then the emissions and scoring the result with the forward objective gives\n"
        f"scores with mean zero (all {len(correct_z)} coordinates within |z| <= {max(abs(v) for v in correct_z):.1f} at "
        f"{info['draws']:,} draws). A sampler that walks the transition matrix along the wrong axis gives\n"
        f"transition-logit scores at z = {shown}, so the check has power."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "hidden_markov_spike"
    cost = json.loads((layer / "reports" / "cost.json").read_text())
    info = json.loads((layer / "reports" / "information.json").read_text())
    render(
        layer / "README.md",
        {
            "cost": cost_block(cost),
            "information-setup": information_setup_block(info),
            "information": information_block(info),
            "simulation": simulation_block(info),
        },
        args.check,
        "python3 validation/scripts/render_hidden_markov_spike.py .",
    )


if __name__ == "__main__":
    main()
