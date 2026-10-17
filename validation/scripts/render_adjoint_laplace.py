#!/usr/bin/env python3
"""Render the numbers of `validation/adjoint_laplace/README.md` from its reports (issue #174).

Reads `reports/analytical_benchmark.json` (the storage ratio and the unrolling grids; the benchmark
table itself is `plot_adjoint_laplace.py`'s block), `reports/oral_ebe_sensitivity_geometry.json`
(section 5) and the two fit-level studies `reports/gradient_backend_optimizer_scaling_benchmark.json`
(section 6a) and `reports/gradient_backend_optimizer_scaling_round2.json` (section 6b). `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_adjoint_laplace.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

ORDER = ["fisher", "lbfgs", "rbfgs", "bfgs", "euclidean", "natural-gradient"]
SWITCHABLE = [name for name in ORDER if name != "natural-gradient"]
FULL, ADJOINT = "full-implicit-closure", "implicit-adjoint"


def sci(value, digits=3):
    if value == 0:
        return "`0.0` at binary64 precision"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"`{mantissa}e{int(exponent)}`"


def tolerance(value):
    return f"`{value:.0e}`".replace("e-0", "e-")


def ratios(tier):
    return {
        item["optimizer"]: item["implicit_adjoint_over_full_wall_time_ratio"]
        for item in tier["implicit_adjoint_over_full_wall_time_ratio_by_optimizer"]
    }


def runs(tier, optimizer):
    return {run["backend"]: run for run in tier["optimizers"] if run["optimizer"] == optimizer}


def listing(names):
    names = [f"`{name}`" for name in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def speedup_range(values):
    return f"{1 / max(values):.1f}-{1 / min(values):.1f}x"


def tier_by_d(report, d_total):
    return next(tier for tier in report["tiers"] if tier["d_total"] == d_total)


def unroll_gradient(benchmark):
    unroll = benchmark["validation_only_full_unroll"]
    return (
        "starts at `eta_0 = 0.25`, and exactly forward-differentiates each realized Newton update. It calls\n"
        "neither MANTRA's conditional-mode optimizer nor the production adjoint. At "
        f"`theta = {unroll['theta']}`, the\nconverged implicit gradient is `{unroll['implicit_gradient']!r}`."
    )


def unroll_iterations(benchmark):
    rows = [
        [
            str(row["newton_steps"]),
            sci(row["mode_stationarity_residual"]),
            sci(row["absolute_error_vs_implicit"]),
        ]
        for row in benchmark["validation_only_full_unroll"]["iteration_grid"]
    ]
    return table(
        ["Frozen Newton steps", "Mode stationarity residual", "Absolute gradient error vs. implicit"],
        ["---:", "---:", "---:"],
        rows,
    )


def unroll_tolerance(benchmark):
    rows = [
        [
            tolerance(row["mode_tolerance"]),
            str(row["realized_newton_steps"]),
            sci(row["mode_stationarity_residual"]),
            sci(row["absolute_error_vs_implicit"]),
        ]
        for row in benchmark["validation_only_full_unroll"]["mode_tolerance_grid"]
    ]
    return table(
        ["Requested mode tolerance", "Realized steps", "Stationarity residual", "Absolute gradient error"],
        ["---:", "---:", "---:", "---:"],
        rows,
    )


def storage_ratio(benchmark):
    return (
        "For a symmetric order-`k` derivative tensor in `n` variables, canonical storage is\n"
        "`binomial(n+k-1, k)`. The reported "
        f"{benchmark['highest_derivative_storage_ratio_full_over_adjoint']:.2f} ratio therefore describes "
        "highest-order scalar storage,\nnot total process memory. The timing comparison also includes the "
        "useful distinction that the full\nAPI computes a Hessian while the adjoint API intentionally does not."
    )


def ebe_geometry(geometry):
    ebe = geometry["ebe_sensitivity"]
    rank = ebe["resolved_metric_rank"]
    rows = [
        ["Resolved metric rank", f"{rank} of {len(ebe['parameters'])}"],
        ["Exact full-gradient dual norm", f"`{ebe['full_dual_metric_norm']:.5f}`"],
        ["STOP dual norm", f"`{ebe['stop_dual_metric_norm']:.5f}`"],
        ["EBE-correction dual norm", f"`{ebe['correction_dual_metric_norm']:.5f}`"],
        ["Correction/full dual-norm ratio", f"`{ebe['correction_to_full_ratio']:.3f}`"],
        ["Full/STOP dual-metric cosine", f"`{ebe['full_stop_dual_metric_cosine']:.4f}`"],
        ["Maximum adjoint-solve relative residual", f"`{ebe['max_adjoint_solve_relative_residual']:.2e}`"],
    ]
    return table(["Geometry quantity", "Value"], ["---", "---:"], rows)


def ebe_reading(geometry):
    ebe = geometry["ebe_sensitivity"]
    angle = "an obtuse" if ebe["full_stop_dual_metric_cosine"] < 0 else "an acute"
    return (
        "On this fixture, holding the modes fixed is not a small perturbation: the omitted correction is\n"
        f"about {ebe['correction_to_full_ratio']:.1f} times the exact gradient in the declared dual metric, "
        f"and STOP forms {angle} angle with\nthe exact gradient. That is local, model- and operator-specific "
        "evidence against silently adopting\nSTOP—not a general theorem about all models or datasets."
    )


def low_tiers(round1):
    return [tier for tier in round1["tiers"] if tier["d_total"] <= 11]


def win_trend(round1, round2):
    """How the adjoint's wall-time ratio moves from the largest low tier to the top tier, per switchable optimizer
    (falling is a widening win, within 10% is flat, rising is a shrinking one): ("widens" | "shrinks", flat names).
    A mix of falling and rising is not a reading."""
    d_low = max(tier["d_total"] for tier in low_tiers(round1))
    low, top = tier_by_d(round1, d_low), round2["tiers"][-1]
    falls = [name for name in SWITCHABLE if ratios(top)[name] < 0.9 * ratios(low)[name]]
    rises = [name for name in SWITCHABLE if ratios(top)[name] > 1.1 * ratios(low)[name]]
    flat = [name for name in SWITCHABLE if name not in falls + rises]
    if falls and not rises:
        return "widens", flat
    if rises and not falls:
        return "shrinks", flat
    raise SystemExit("the adjoint's win neither widens nor shrinks with D across the switchable optimizers; rewrite §6b")


def status_fit(round1, round2):
    small = [ratios(tier)[name] for tier in low_tiers(round1) for name in SWITCHABLE]
    top = round2["tiers"][-1]
    top_ratios = [ratios(top)[name] for name in SWITCHABLE]
    largest_small = max(tier["d_total"] for tier in low_tiers(round1))
    headline = (
        "positive, and larger at higher joint dimension" if win_trend(round1, round2)[0] == "widens"
        else "positive at small joint\n  dimension, not a reason to change a default there"
    )
    return (
        f"- **Fit-level evidence on the closed-form fixtures (issue #89, §§6a-6b): {headline}.** Paired with "
        "`Fisher`, `Euclidean`, `Bfgs`,\n"
        f"  `Lbfgs` or `Rbfgs`, the adjoint is {speedup_range(small)} faster in wall time up to "
        f"`D = {largest_small}` (at equal\n"
        "  iteration counts; several of those runs stop at the iteration budget on both backends, §6a), and the\n"
        f"  ratio is {min(top_ratios):.2f}-{max(top_ratios):.2f} by `D = {top['d_total']}`. "
        "`NaturalGradient` should not be paired with it: its\n"
        "  Omega/residual curvature always calls the full closure, so the adjoint adds work."
    )


def iteration_differences(round1):
    pieces = []
    gaps = []
    for name in ORDER:
        tiers = []
        for tier in round1["tiers"]:
            backend = runs(tier, name)
            gap = abs(backend[FULL]["iterations_count"] - backend[ADJOINT]["iterations_count"])
            if gap:
                tiers.append(tier["tier"])
                gaps.append(gap)
        if tiers:
            label = f"tier {tiers[0]}" if len(tiers) == 1 else f"tiers {', '.join(map(str, tiers[:-1]))} and {tiers[-1]}"
            pieces.append(f"`{name}` at {label}")
    if not pieces:
        return "Iteration counts are identical between backends at every tier."
    spread = f"{min(gaps)}" if min(gaps) == max(gaps) else f"{min(gaps)}-{max(gaps)}"
    return (
        "`ImplicitAdjoint` / `FullImplicitClosure` wall-time ratio (lower is faster under the adjoint).\n"
        f"Iteration counts are identical between backends except {' and '.join(pieces)}, which differ by "
        f"{spread} iterations: path divergence once values differ in the last digit, not a\ncorrectness gap (§3)."
    )


def ratio_table(columns):
    header = ["Optimizer"] + [label for label, _ in columns]
    rows = [[f"`{name}`"] + [f"{ratios(tier)[name]:.2f}" for _, tier in columns] for name in ORDER]
    return table(header, ["---"] + ["---:"] * len(columns), rows)


def round1_ratios(round1):
    columns = [(f"Tier {tier['tier']} (D={tier['d_total']})", tier) for tier in round1["tiers"]]
    return ratio_table(columns)


def not_converged(tier):
    return [
        name
        for name in ORDER
        if any(not run["converged"] for run in runs(tier, name).values())
    ]


def round1_reading(round1):
    small = [ratios(tier)[name] for tier in low_tiers(round1) for name in SWITCHABLE]
    budget = round1["config"]["max_iterations"]
    capped = []
    for tier in low_tiers(round1):
        names = not_converged(tier)
        if names:
            capped.append(f"tier {tier['tier']}: {listing(names)}")
    last = round1["tiers"][-1]
    return (
        f"- **Tiers 1-3: a {speedup_range(small)} win for every switchable optimizer but `natural-gradient`**, "
        "consistent in\n  direction, at the iteration counts both backends reached. Not every one of those runs "
        f"reached\n  tolerance within {budget} iterations ({'; '.join(capped)} report\n"
        f"  `converged: false` on at least one backend), so the ratio compares equal work, not time to\n"
        f"  tolerance. At Tier 4 the same holds for {listing(not_converged(last))}, and single runs of several\n"
        "  seconds are exposed to machine-load noise. §6b removes that confound at Tier 4."
    )


def round2_limits(round1, round2):
    budget1 = round1["config"]["max_iterations"]
    budget2 = round2["config"]["max_iterations"]
    tier4_round1 = tier_by_d(round1, 13)
    tier4 = tier_by_d(round2, 13)
    capped = [
        name
        for name in ORDER
        if any(run["iterations_count"] >= budget1 and not run["converged"] for run in runs(tier4_round1, name).values())
    ]

    def counts(name):
        return "/".join(sorted({str(run["iterations_count"]) for run in runs(tier4, name).values()}))

    def reached(name):
        return all(run["converged"] for run in runs(tier4, name).values())

    def stopped_by(name, reason):
        return all(run.get("stop_reason") == reason for run in runs(tier4, name).values())

    converged = [name for name in capped if reached(name)]
    exhausted = [name for name in capped if not reached(name) and stopped_by(name, "iteration_budget_exhausted")]
    stalled = [name for name in ORDER if not reached(name) and stopped_by(name, "line_search_stalled")]
    unexplained = [name for name in capped if name not in converged + exhausted + stalled]
    if unexplained:
        raise SystemExit(f"{listing(unexplained)} stop at tier 4 in round 2 by neither the budget nor the line search; rewrite §6b")
    sentences = [
        f"**What limited §6a's tier 4.** {listing(capped)} hit the {budget1}-iteration cap there."
    ]
    if converged:
        sentences.append(f"At {budget2} {listing(converged)} converge ({' and '.join(counts(n) for n in converged)} iterations).")
    if exhausted:
        sentences.append(
            f"{listing(exhausted)} still exhaust the {budget2} iterations without converging "
            "(`stop_reason: iteration_budget_exhausted`): a larger budget than this one is what they would need, "
            "and that is not measured here."
        )
    if stalled:
        sentences.append(
            f"{listing(stalled)} stop through `run_descent`'s line-search failure path (no step-halving trial gives an "
            "acceptable step; `stop_reason: line_search_stalled`) at "
            f"{' and '.join(counts(n) for n in stalled)} iterations."
        )
    return "\n".join(sentences)


def round2_ratios(round1, round2):
    columns = [(f"D={tier['d_total']}", tier) for tier in low_tiers(round1)]
    columns.append((f"D={tier_by_d(round2, 13)['d_total']} (round 2)", tier_by_d(round2, 13)))
    columns += [(f"D={tier['d_total']} (new)", tier) for tier in round2["tiers"] if tier["d_total"] > 13]
    return ratio_table(columns)


def round2_trends(round1, round2):
    tiers = low_tiers(round1) + list(round2["tiers"])
    top = round2["tiers"][-1]
    d11 = tier_by_d(round1, 11)
    ng = [ratios(tier)["natural-gradient"] for tier in tiers]
    slower_from = next(tier["d_total"] for tier, r in zip(tiers, ng) if r > 1.0)
    need_slower = all(r > 1.0 for r in ng[[t["d_total"] for t in tiers].index(slower_from):])
    if not need_slower:
        raise SystemExit("natural-gradient is no longer slower under the adjoint at every tier from its first; rewrite §6b")
    grows = ng[-1] > 1.1 * max(ng[:-1])
    progression = " → ".join(f"{ratios(tier)['natural-gradient']:.2f}" for tier in tiers)
    rtr = runs(top, "rtr")[FULL]
    budget = round2["config"]["max_iterations"]
    rtr_line = (
        f"- At tier 5, `rtr` (the full-closure reference) exhausts its {budget} iterations without converging, so\n"
        f"  \"converged\" is itself dimension-dependent and not free to assume at {budget} iterations."
        if not rtr["converged"] and rtr["iterations_count"] >= budget
        else f"- At tier 5, `rtr` (the full-closure reference) converges in {rtr['iterations_count']} iterations."
    )
    trend, flat = win_trend(round1, round2)
    falling = [n for n in SWITCHABLE if n not in flat] if trend == "widens" else []
    if trend == "widens":
        first = (
            f"- The adjoint's wall-time ratio falls by more than 10% from `D = {d11['d_total']}` to `D = {top['d_total']}` for "
            f"{listing(falling)}"
            + (f" and stays within 10% for {listing(flat)}" if flat else "")
            + ":\n  "
            + ", ".join(f"`{n}` {ratios(d11)[n]:.2f} → {ratios(top)[n]:.2f}" for n in SWITCHABLE)
            + ".\n"
        )
    else:
        first = (
            f"- Every switchable optimizer but `natural-gradient` moves toward parity as `D` grows from "
            f"{d11['d_total']} to {top['d_total']}:\n"
            f"  `fisher`'s {1 / ratios(d11)['fisher']:.1f}x win at `D = {d11['d_total']}` is "
            f"`{ratios(top)['fisher']:.2f}` at `D = {top['d_total']}`, and `bfgs`, `lbfgs` and `euclidean` follow\n"
            f"  the same pattern; `rbfgs` is near parity from `D = {d11['d_total']}`. The hypothesis that §6a's "
            "tier 4 hid a\n  continued multi-fold win behind the budget is refuted.\n"
        )
    return (
        first +
        f"- `natural-gradient` is slower under the adjoint from `D = {slower_from}` on ({progression}), as §6a's\n"
        "  mechanism predicts (its Omega/residual curvature calls the full closure whatever the backend, so the adjoint adds work)"
        + (", and the regression grows with `D`.\n" if grows else "; in this run it does not grow with `D`.\n")
        + rtr_line
    )


def memory_rows(tier):
    rows, reductions = [], []
    for name in ORDER:
        backend = runs(tier, name)
        full = backend[FULL]["memory"]["peak_live_bytes"]
        adjoint = backend[ADJOINT]["memory"]["peak_live_bytes"]
        reduction = 100 * (1 - adjoint / full)
        if name != "natural-gradient":
            reductions.append(reduction)
        label = f"{reduction:.1f}%" if reduction > 0 else f"{reduction:.1f}% (no reduction)"
        rows.append([f"`{name}`", f"{full:,}", f"{adjoint:,}", label])
    return rows, reductions


def round2_memory(round2):
    tier = tier_by_d(round2, 13)
    rows, reductions = memory_rows(tier)
    body = table(
        ["Optimizer", "`full-implicit-closure` peak live bytes", "`implicit-adjoint` peak live bytes", "Reduction"],
        ["---", "---:", "---:", "---:"],
        rows,
    )
    return (
        body
        + "\n\nEvery switchable optimizer but `natural-gradient` holds "
        f"{min(reductions):.1f}-{max(reductions):.1f}% less peak live heap under\n"
        "`ImplicitAdjoint`: megabytes at this scale, in the direction avoiding a fourth-order tensor should\n"
        "give, across five optimizer implementations. `natural-gradient` shows no reduction, because it\n"
        "calls the full closure for its own curvature whatever the backend: the memory axis corroborates the\n"
        "wall-time mechanism through an independent signal."
    )


def round2_decision(round1, round2):
    top = round2["tiers"][-1]
    top_ratios = {name: ratios(top)[name] for name in SWITCHABLE}
    best = min(top_ratios, key=top_ratios.get)
    saving = max(
        runs(tier, name)[FULL]["wall_clock_ms"] - runs(tier, name)[ADJOINT]["wall_clock_ms"]
        for tier in low_tiers(round1)
        for name in SWITCHABLE
    )
    largest_small = max(tier["d_total"] for tier in low_tiers(round1))
    trend, flat = win_trend(round1, round2)
    falling = [n for n in SWITCHABLE if n not in flat] if trend == "widens" else []
    if trend == "widens":
        return (
            f"**Decision.** With the budget confound removed, the adjoint's advantage does not shrink with dimension: "
            f"{listing(falling)} have a lower ratio at `D = {top['d_total']}` than at `D = {largest_small}` (down to "
            f"`{best}` at {top_ratios[best]:.2f})" + (f", {listing(flat)} stays within 10%" if flat else "") + f". The absolute saving at `D <= {largest_small}` is at most {saving:.0f} ms per "
            "fit. `natural-gradient` should not be paired with it. This does not by itself change a default: the "
            "fixtures are closed-form, the ratios are wall times of one run each, and the `generic_ode` case, which "
            "these studies did not run, was measured under issue #253 and is the case `auto` selects the adjoint for."
        )
    return (
        f"**Decision.** With the budget confound removed, the `D <= {largest_small}` advantage shrinks with "
        "dimension for\nevery switchable optimizer and is gone by "
        f"`D = {top['d_total']}` but for a small residual (`{best}`, about\n"
        f"{100 * (1 - top_ratios[best]):.0f}%). The case for a default of `ImplicitAdjoint` on these closed-form "
        "fixtures is narrower than\n§6a suggested: it is bounded to small-to-moderate joint dimension, where "
        f"the absolute saving\n(at most {saving:.0f} ms per fit at `D <= {largest_small}`) is also smallest. "
        "`natural-gradient` should not be paired with it. The\n`generic_ode` fixtures, which these studies did "
        "not run, were measured under issue #253, and that\nis the case `auto` selects the adjoint for."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "adjoint_laplace"
    reports = layer / "reports"
    benchmark = json.loads((reports / "analytical_benchmark.json").read_text())
    geometry = json.loads((reports / "oral_ebe_sensitivity_geometry.json").read_text())
    round1 = json.loads((reports / "gradient_backend_optimizer_scaling_benchmark.json").read_text())
    round2 = json.loads((reports / "gradient_backend_optimizer_scaling_round2.json").read_text())
    render(
        layer / "README.md",
        {
            "status-fit": status_fit(round1, round2),
            "storage-ratio": storage_ratio(benchmark),
            "unroll-gradient": unroll_gradient(benchmark),
            "unroll-iterations": unroll_iterations(benchmark),
            "unroll-tolerance": unroll_tolerance(benchmark),
            "ebe-geometry": ebe_geometry(geometry),
            "ebe-reading": ebe_reading(geometry),
            "round1-iterations": iteration_differences(round1),
            "round1-ratios": round1_ratios(round1),
            "round1-reading": round1_reading(round1),
            "round2-limits": round2_limits(round1, round2),
            "round2-ratios": round2_ratios(round1, round2),
            "round2-trends": round2_trends(round1, round2),
            "round2-memory": round2_memory(round2),
            "round2-decision": round2_decision(round1, round2),
        },
        args.check,
        "python3 validation/scripts/render_adjoint_laplace.py .",
    )


if __name__ == "__main__":
    main()
