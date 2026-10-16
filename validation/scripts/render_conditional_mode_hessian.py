#!/usr/bin/env python3
"""Render the numbers of `validation/conditional_mode_hessian/README.md` from
`reports/conditional_mode_hessian_spike.json` (issue #174). `--check` writes nothing and fails when
the page is out of date.

    python3 validation/scripts/render_conditional_mode_hessian.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

PRIOR_SD = 0.2  # sqrt of the fixture's ETA_VMAX variance, 0.04
LANDING = 1e-3  # a search "lands on the minimum" within this distance, in eta
OPTIMIZERS = [("fisher_scoring", "`FisherScoring`"), ("trust_region", "`TrustRegion`"), ("damped_newton", "`DampedNewton`")]


def sci(value, digits=1):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def variants(report):
    rows = []
    for variant in report["variants"]:
        points = variant["stationary_points"]
        if len(points) != 1 or points[0]["classification"] != "minimum":
            raise SystemExit(f"{variant['label']}: not exactly one stationary minimum; rewrite the Results prose")
        rows.append(
            [
                variant["label"],
                f"{variant['dose']:g}",
                f"{points[0]['eta']:.6f}",
                f"{points[0]['hessian']:.2f}",
            ]
        )
    return table(["variant", "dose", "stationary eta", "hessian"], ["---", "---:", "---:", "---:"], rows)


def fd_checks(report):
    checks = report["fd_cross_checks"]
    body = table(
        ["eta", "analytic hessian", "FD hessian", "relative diff"],
        ["---:", "---:", "---:", "---:"],
        [
            [f"{c['eta']:.6f}", f"{c['analytic_hessian']:.6f}", f"{c['fd_hessian']:.6f}", f"{c['hessian_rel_diff']:.3e}"]
            for c in checks
        ],
    )
    worst = max(c["hessian_rel_diff"] for c in checks)
    return body + f"\n\nBoth agree to a relative difference of at most {sci(worst, 2)}, far tighter than the `1e-3` tolerance the repo's existing\nHessian FD-oracle tests use elsewhere."


def minimum(report):
    truth = next(v for v in report["variants"] if v["label"] == "truth")
    eta = truth["stationary_points"][0]["eta"]
    return eta, eta / PRIOR_SD


def verdict(report):
    eta, sd = minimum(report)
    return (
        "**The analytic Hessian is correct in this stiff regime; the true conditional-NLL surface "
        "genuinely has a single, well-behaved, PD-Hessian minimum at "
        f"`eta ~= {eta:.4f}`** (+{sd:.0f} SD from the prior mean, given `sqrt(0.04)=0.2`) — nowhere close to "
        f"`eta=0` and outside a naive `+-10` SD sweep window (+-{10 * PRIOR_SD:g} in eta)."
    )


def searches(report):
    rows = []
    stationary = report["variants"][0]["stationary_points"][0]["eta"]
    for key, label in OPTIMIZERS:
        runs = [s for s in report["search_outcomes"] if s["optimizer"] == key]
        landed = [s for s in runs if s["ok"] and s["nearest_stationary_point_distance"] < LANDING]
        converged = [s for s in runs if s["ok"] and s["converged"]]
        distances = [s["nearest_stationary_point_distance"] for s in runs if s["ok"]]
        gradients = [s["gradient_norm"] for s in runs if s["ok"] and s["gradient_norm"] is not None]
        failures = sorted({s["error_kind"] for s in runs if not s["ok"]})
        rows.append(
            [
                label,
                f"{len(landed)}/{len(runs)}",
                f"{len(converged)}/{len(runs)}",
                f"{sci(min(distances))} to {sci(max(distances))}",
                f"{sci(min(gradients))} to {sci(max(gradients))}",
                ", ".join(f"`{kind}`" for kind in failures) if failures else "none",
            ]
        )
    seeds = sorted({s["seed"] for s in report["search_outcomes"]})
    body = table(
        [
            "optimizer",
            f"seeds landing within {LANDING:g} of the minimum",
            "seeds reporting `converged`",
            "landing distance",
            "gradient norm at landing",
            "errors",
        ],
        ["---", "---:", "---:", "---:", "---:", "---"],
        rows,
    )
    return (
        f"Production search outcomes (truth variant, seeds {', '.join(f'`{s:g}`' for s in seeds)}, minimum at "
        f"`eta ~= {stationary:.4f}`; full detail in `reports/conditional_mode_hessian_spike.json`):\n\n" + body
    )


def search_reading(report):
    by = {}
    for key, _ in OPTIMIZERS:
        runs = [s for s in report["search_outcomes"] if s["optimizer"] == key]
        by[key] = (
            sum(1 for s in runs if s["ok"] and s["nearest_stationary_point_distance"] < LANDING),
            sum(1 for s in runs if s["ok"] and s["converged"]),
            len(runs),
        )
    lines = []
    if not all(landed == total for landed, _, total in by.values()):
        raise SystemExit("an optimizer no longer lands on the minimum from every seed; rewrite the Decision prose")
    lines.append("Every optimizer lands on the minimum from every seed.")
    converged = [label for key, label in OPTIMIZERS if by[key][1] == by[key][2]]
    stopped = [label for key, label in OPTIMIZERS if by[key][1] < by[key][2]]
    if converged:
        lines.append(f"{', '.join(converged)} report `converged` from every seed.")
    if stopped:
        lines.append(
            f"{' and '.join(stopped)} report `converged: false` from every seed although they land at the "
            "minimum to the distance shown: the landing distance is the evidence that they found it, the flag "
            "is the search's own tolerance verdict (its gradient test)."
        )
    return " ".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "conditional_mode_hessian"
    report = json.loads((layer / "reports" / "conditional_mode_hessian_spike.json").read_text())
    render(
        layer / "README.md",
        {
            "variants": variants(report),
            "fd-checks": fd_checks(report),
            "verdict": verdict(report),
            "searches": searches(report),
            "search-reading": search_reading(report),
        },
        args.check,
        "python3 validation/scripts/render_conditional_mode_hessian.py",
    )


if __name__ == "__main__":
    main()
