#!/usr/bin/env python3
"""Render validation/optimizer_scaling/README.md's measured numbers from
`reports/optimizer_scaling_benchmark.json` (`just optimizer-scaling`; issue #174).

Four blocks: the tier hierarchy (counts from the report's tier dimensions), the key observations
(ranges, orderings and counts read from the report; a claim the report no longer supports stops the
render instead of printing), the `rtr` against `rtr-matrix-free` table, and the `rtr` against
`rtr[trust_region=conventional]` table (issue #413). Wall time is the
machine's, so it is rendered, and read as a ratio where the page compares optimizers. `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_optimizer_scaling.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_optimizer_scaling.py"
MIB = 1024 * 1024
QUASI_NEWTON = ("bfgs", "lbfgs", "rbfgs")
PRECONDITIONED = ("natural-gradient", "fisher")


def stop(message):
    raise SystemExit(f"optimizer_scaling: {message}; restate the README's observations")


def optimizers(tier):
    return {o["optimizer"]: o for o in tier["optimizers"]}


def span(values, unit, digits=1):
    low, high = min(values), max(values)
    return f"{low:.{digits}f}-{high:.{digits}f} {unit}"


def hierarchy_block(report):
    rows = []
    for tier in report["tiers"]:
        d = tier["dimension"]
        n = d["p_fixed"] + d["r_residual"] + d["q_random"]
        rows.append([f"**Tier {tier['tier']}**", tier["description"], d["p_fixed"], d["q_random"],
                     d["dim_omega"], d["r_residual"], f"**{n}**", f"**{d['d_total']}**"])
    return table(
        ["Tier", "Structural Model", "Population Fixed Effects ($p_\\theta$)",
         "Per-Subject $\\eta_i$ Dimension ($q_\\eta$)",
         "$\\dim(\\Omega) = \\frac{q_\\eta(q_\\eta+1)}{2}$", "Residual $\\sigma$ Parameters ($r_\\sigma$)",
         "Per-Subject AD Dimension ($n=p_\\theta+r_\\sigma+q_\\eta$)",
         "Total Manifold Dimension ($D$)"],
        [":---", ":---"] + [":---:"] * 6,
        rows,
    )


def observations_block(report):
    tiers = report["tiers"]
    budget = report["config"]["max_iterations"]
    names = sorted({name for tier in tiers for name in optimizers(tier)})
    every = [o for tier in tiers for o in tier["optimizers"]]
    if min(o["delta_nll"] for o in every) <= 0:
        stop("an optimizer no longer reduces the objective on every tier")
    if any(o["iterations_count"] != budget for o in every):
        stop("an optimizer no longer runs the whole iteration budget")
    dims = ", ".join(str(t["dimension"]["d_total"]) for t in tiers)

    # 1. objective reduction
    first = [o["delta_nll"] for o in tiers[0]["optimizers"]]
    rest = [o["delta_nll"] for t in tiers[1:] for o in t["optimizers"]]
    one = (
        f"1. **Every optimizer reduces the objective on every tier ($\\Delta\\text{{NLL}} > 0$)**:\n"
        f"   - Across all {len(tiers)} dimension tiers ($D = {dims}$), all {len(names)} population "
        f"optimizer rows ({', '.join(f'`{n}`' for n in names)}) reduce the objective within a "
        f"budget of {budget} iterations, without numerical divergence, NaN failures, or "
        "line-search collapse.\n"
        f"   - Initial likelihood improvements are largest in Tier 1 ($\\Delta\\text{{NLL}} = "
        f"{min(first):.1f}$ to ${max(first):.1f}$) and smaller across Tiers 2-4 "
        f"(${min(rest):.1f}$ to ${max(rest):.1f}$)."
    )

    # 2. per-step time
    lines = []
    for tier in tiers:
        d = tier["dimension"]
        times = [o["avg_step_time_ms"] for o in tier["optimizers"]]
        n = d["p_fixed"] + d["r_residual"] + d["q_random"]
        lines.append(f"     - **Tier {tier['tier']} ($D={d['d_total']}$, $n={n}$, "
                     f"{tier['description']})**: {min(times):.1f}-{max(times):.1f} ms/step")
    two = (
        "2. **Per-step time**:\n"
        "   - Average step time is the wall clock of the whole fit over its iterations, so it "
        "contains the conditional-mode solves and the exact implicit-function-theorem gradient "
        "and Hessian evaluations across the cohort as well as the optimizer's own linear algebra. "
        "Where that time goes is attributed in `validation/execution/README.md` (section 3), "
        "not measured by this report.\n"
        "   - Per-step ranges across the optimizer rows:\n" + "\n".join(lines)
    )

    # 3. line search vs preconditioned direction
    ratios = []
    slowest = []
    fastest = []
    for tier in tiers:
        o = optimizers(tier)
        quasi = sum(o[n]["avg_step_time_ms"] for n in QUASI_NEWTON) / len(QUASI_NEWTON)
        pre = sum(o[n]["avg_step_time_ms"] for n in PRECONDITIONED) / len(PRECONDITIONED)
        ratios.append(pre / quasi)
        ordered = sorted(tier["optimizers"], key=lambda x: x["avg_step_time_ms"])
        fastest.append(f"Tier {tier['tier']} `{ordered[0]['optimizer']}` "
                       f"({ordered[0]['avg_step_time_ms']:.1f} ms)")
        slowest.append(f"Tier {tier['tier']} `{ordered[-1]['optimizer']}` "
                       f"({ordered[-1]['avg_step_time_ms']:.1f} ms)")
    euclid = ", ".join(f"{optimizers(t)['euclidean']['avg_step_time_ms']:.1f} ms at $D={t['dimension']['d_total']}$"
                       for t in tiers)
    three = (
        "3. **Line-search overhead against preconditioned direct steps**:\n"
        "   - The mean step time of natural gradient and Fisher scoring, as a fraction of the mean "
        "of the three quasi-Newton rows (BFGS, L-BFGS, RBFGS), is "
        + ", ".join(f"{r:.2f} at Tier {t['tier']}" for r, t in zip(ratios, tiers))
        + " (below 1, the preconditioned rows are cheaper per step). The quasi-Newton rows "
        "evaluate extra back-tracking points in the Armijo line search.\n"
        f"   - Fastest per step: {'; '.join(fastest)}. Slowest: {'; '.join(slowest)}.\n"
        f"   - Euclidean steepest descent takes {euclid}, and lacks curvature preconditioning."
    )

    # 4. structural state complexity
    t123 = [o["avg_step_time_ms"] for t in tiers[:-1] for o in t["optimizers"]]
    t4 = [o["avg_step_time_ms"] for o in tiers[-1]["optimizers"]]
    per_tier = ", ".join(
        f"{min(o['avg_step_time_ms'] for o in t['optimizers']):.1f}-"
        f"{max(o['avg_step_time_ms'] for o in t['optimizers']):.1f} ms" for t in tiers[:-1])
    d4 = tiers[-1]["dimension"]
    n4 = d4["p_fixed"] + d4["r_residual"] + d4["q_random"]
    dlist = " \\to ".join(str(t["dimension"]["d_total"]) for t in tiers[:-1])
    four = (
        "4. **Structural state complexity against parameter dimension**:\n"
        f"   - In Tiers 1-{len(tiers) - 1}, the structural model remains a 1-compartment analytical "
        f"kernel while parameter dimensions scale from $D={dlist}$. Per-step ranges are {per_tier}.\n"
        f"   - Tier {tiers[-1]['tier']} adds intercompartmental clearance and volume ($Q_1, V_2$), "
        f"moving to a $2 \\times 2$ mammillary spectral kernel and $n={n4}$ exact joint "
        f"derivatives; its range is {min(t4):.1f}-{max(t4):.1f} ms/step, "
        f"against {min(t123):.1f}-{max(t123):.1f} ms/step across the 1-compartment tiers. The "
        "dominant work is exact higher-order contraction and packed indexing; storage "
        "grows as $O(n^4)$, not $O(D^4)$ because Omega coordinates are handled separately by the "
        "IFT closure (see `validation/profiling/README.md`)."
    )

    # 5. recovery
    errors = [o["mean_parameter_rel_error_pct"] for o in every]
    converged = [o for o in every if o["converged"]]
    if converged:
        converged_text = (f"{len(converged)} of {len(every)} optimizer fits meet their tolerance "
                          f"within the budget ({', '.join(sorted({o['optimizer'] for o in converged}))})")
    else:
        converged_text = (f"no fit of the {len(every)} meets its gradient and objective tolerances "
                          f"within {budget} iterations, on any tier")
    five = (
        "5. **Parameter recovery across dimensions**:\n"
        f"   - Mean relative parameter estimation error against ground truth across all "
        f"identifiable parameters is between {min(errors):.1f}% and {max(errors):.1f}% across all "
        f"tiers within {budget} iterations.\n"
        f"   - The budget is a snapshot, not a convergence study: {converged_text}."
    )

    # 6. memory
    if any("memory" not in o for o in every):
        stop("an optimizer row has no memory pass")
    mem = []
    for tier in tiers:
        values = [o["memory"]["peak_incremental_bytes"] / MIB for o in tier["optimizers"]]
        mem.append(f"**{min(values):.2f}-{max(values):.2f} MiB** at $D={tier['dimension']['d_total']}$")
    last = ", ".join(f"{o['memory']['peak_incremental_bytes'] / MIB:.2f} MiB ({o['optimizer']})"
                     for o in tiers[-1]["optimizers"])
    six = (
        "6. **Measured peak Rust heap**:\n"
        "   - Memory is collected in a separate allocator-instrumented pass, so its overhead does "
        "not affect timing evidence. Incremental peak live Rust heap across all optimizer rows "
        f"was {', '.join(mem)}.\n"
        f"   - At $D={tiers[-1]['dimension']['d_total']}$, the measurements were {last}. These "
        "are whole-fit heap peaks above the loaded-fixture baseline, not just optimizer state "
        "size.\n"
        "   - The metric excludes thread stacks, native-library allocations, allocator "
        "bookkeeping, and process RSS. Raw byte counts are stored per optimizer/tier in "
        "`reports/optimizer_scaling_benchmark.json`."
    )
    return "\n\n".join([one, two, three, four, five, six])


def matrix_free_block(report):
    rows = []
    slowdowns = []
    agreement = []
    for tier in report["tiers"]:
        o = optimizers(tier)
        dense, free = o["rtr"], o["rtr-matrix-free"]
        slowdown = free["wall_clock_ms"] / dense["wall_clock_ms"]
        slowdowns.append(slowdown)
        diff = max(abs(a["objective"] - b["objective"])
                   for a, b in zip(dense["iterations"], free["iterations"]))
        for a, b in zip(dense["iterations"], free["iterations"]):
            for field in ("objective", "gradient_norm", "step"):
                scale = max(abs(a[field]), abs(b[field]))
                if scale:
                    agreement.append(abs(a[field] - b[field]) / scale)
        rows.append([tier["tier"], tier["dimension"]["d_total"], f"{dense['wall_clock_ms']:.1f} ms",
                     f"{free['wall_clock_ms']:.1f} ms", f"{slowdown:.2f}x",
                     "0.0 (exact)" if diff == 0 else f"{diff:.1e}"])
    if min(slowdowns) <= 1:
        stop("rtr-matrix-free is no longer slower than the dense rtr on a tier")
    body = table(
        ["Tier", "$D$", "`rtr` wall time", "`rtr-matrix-free` wall time", "slowdown",
         "max abs objective difference across the iterations"],
        ["---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )
    nonzero = [x for x in agreement if x > 0]
    bound = max(agreement)
    text = (
        f"Every per-iteration `gradient_norm`/`objective`/`step` value in the raw report "
        f"(`reports/optimizer_scaling_benchmark.json`) agrees between the two rows to a relative "
        f"{bound:.0e} at most ({len(nonzero)} of {len(agreement)} compared values differ at all), "
        "not just the final `ΔNLL` shown above."
    )
    return body + "\n\n" + text, (min(slowdowns), max(slowdowns))


def conventional_block(report):
    """`rtr` against `rtr[trust_region=conventional]` (issue #413): one step each, same budget."""
    rows, ratios = [], []
    for tier in report["tiers"]:
        o = optimizers(tier)
        dense, conv = o["rtr"], o["rtr-conventional-trust-region"]
        if conv.get("status") == "failed_numerical":
            stop(f"the conventional trust-region row failed on tier {tier['tier']}")
        if not conv["internal_name"].endswith("[trust_region=conventional]"):
            stop(f"the conventional row ran as {conv['internal_name']!r}")
        ratio = conv["avg_step_time_ms"] / dense["avg_step_time_ms"]
        ratios.append(ratio)
        rows.append([tier["tier"], tier["dimension"]["d_total"],
                     f"{dense['avg_step_time_ms']:.1f} ms", f"{conv['avg_step_time_ms']:.1f} ms",
                     f"{ratio:.2f}x", f"{dense['delta_nll']:.2f}", f"{conv['delta_nll']:.2f}",
                     f"{dense['mean_parameter_rel_error_pct']:.1f}%",
                     f"{conv['mean_parameter_rel_error_pct']:.1f}%"])
    body = table(
        ["Tier", "$D$", "`rtr` step", "conventional step", "ratio", "`rtr` ΔNLL",
         "conventional ΔNLL", "`rtr` mean parameter error", "conventional mean parameter error"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )
    text = (f"Per step, the conventional row takes {min(ratios):.2f}x to {max(ratios):.2f}x the "
            "dense `rtr` row's time on these tiers. Both rows stop at the same four-iteration "
            "budget, so ΔNLL is how far each got from the same start, not a converged comparison.")
    return body + "\n\n" + text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "optimizer_scaling"
    report = json.loads((layer / "reports" / "optimizer_scaling_benchmark.json").read_text())
    matrix_free, (low, high) = matrix_free_block(report)
    slowdown = f"The slowdown on these tiers is {low:.2f}x to {high:.2f}x."
    render(
        layer / "README.md",
        {"hierarchy": hierarchy_block(report), "observations": observations_block(report),
         "matrix-free": matrix_free, "matrix-free-slowdown": slowdown,
         "conventional": conventional_block(report)},
        args.check,
        COMMAND,
    )


if __name__ == "__main__":
    main()
