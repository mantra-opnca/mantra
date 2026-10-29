#!/usr/bin/env python3
"""Render the occasion log-determinant backend spike's correctness checks, cost tables and verdicts
into `validation/occasion_logdet_backend_spike/README.md` from
`reports/occasion_logdet_backend_spike.json` (`just occasion-logdet-backend-spike`) (issue #174).
`--check` writes nothing and fails when the page is out of date.

The renderer also asserts what the prose states about the numbers (candidate 1 slower than FD at
every K and its ratio rising; candidate 2 slower than FD at K = 181 with a ratio falling once past its peak),
so a rerun that contradicts the page fails here instead of leaving it describing an older run.

    python3 validation/scripts/render_occasion_logdet_backend_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def duration(seconds):
    if seconds < 0.01:
        return f"{seconds * 1000:.2f} ms"
    if seconds < 1.0:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.2f} s"


def ratio(point, key):
    return point[key] / point["fd_two_resolves_seconds_per_call"]


def exact_ratio(point):
    return ratio(point, "round1_exact_seconds_per_call")


def block_ratio(point):
    return ratio(point, "round2_block_sparse_seconds_per_call")


def times(value):
    return f"{value:.1f}×"


def validated(report):
    cost = report["cost"]
    with_exact = [p for p in cost if p["round1_exact_seconds_per_call"] is not None]
    if not with_exact or len(with_exact) == len(cost):
        raise SystemExit("occasion_logdet report: candidate 1 must be measured at every K but the last")
    ks = [p["occasion_groups"] for p in cost]
    if ks != sorted(ks) or ks[-1] != 181:
        raise SystemExit("occasion_logdet report: the sweep must end at K = 181 in increasing K")
    exact = [exact_ratio(p) for p in with_exact]
    # Slower than FD from some K on and ever more so; at the smallest K a call takes under a
    # millisecond and the directional contraction may still win.
    slower = [r > 1.0 for r in exact]
    if not slower[-1] or slower != sorted(slower) or exact != sorted(exact):
        raise SystemExit("occasion_logdet report: candidate 1 is no longer slower than FD from some K on with a widening gap")
    ratios = [block_ratio(p) for p in cost]
    after_peak = ratios[ratios.index(max(ratios)):]
    if after_peak != sorted(after_peak, reverse=True) or len(after_peak) < 3:
        raise SystemExit("occasion_logdet report: candidate 2's ratio to FD no longer shrinks with K once past its peak")
    if block_ratio(cost[-1]) <= 1.0:
        raise SystemExit("occasion_logdet report: candidate 2 now beats FD at K = 181; the decision must be revisited")
    first, second = report["correctness_round1_exact"], report["correctness_round2_block_sparse"]
    if (first["occasion_groups"], first["latent_width"]) != (second["occasion_groups"], second["latent_width"]):
        raise SystemExit("occasion_logdet report: the two correctness checks ran on different fixtures")
    return with_exact, cost


def status_block(report):
    with_exact, cost = validated(report)
    exact = [exact_ratio(p) for p in with_exact]
    largest = cost[-1]
    slower_from = next(p["occasion_groups"] for p in with_exact if exact_ratio(p) > 1.0)
    return "\n".join([
        "- **Candidate 1, exact directional contraction (issue #52): rejected, measured negative.** Correct",
        f"  ({report['correctness_round1_exact']['relative_difference_to_fd']:.1e} relative against an independent FD oracle) but "
        f"slower than FD from K = {slower_from} on ({times(min(r for r in exact if r > 1.0))} to {times(max(exact))}), with the",
        "  gap widening in K. Its functions are kept as a documented negative result and template; nothing",
        "  is wired into `LogdetGradientCandidate`, the closure or any fitter.",
        "- **Candidate 2, occasion-block-sparse contraction (issue #182, closed): opt-in, not",
        f"  recommended.** Its ratio to FD shrinks with K once past its peak but it is still {times(block_ratio(largest))} slower than FD at "
        f"K = {largest['occasion_groups']}, so",
        "  the criterion is not cleared. Wired in as the opt-in, non-default",
        "  `LogdetGradientCandidate::OccasionBlockDirectionalContraction`. `validation/iov_fitting`'s",
        "  inner-treatment sweep was not re-run to add an arm for it, per that study's decision gate (an arm",
        "  is added once a candidate clears the cost bar).",
    ])


def fixture_line(check):
    return (f"On the `one_compartment_oral_iov_formulation` fixture (K = {check['occasion_groups']}, "
            f"`n_x` = {check['latent_width']}):")


def correctness_one_block(report):
    check = report["correctness_round1_exact"]
    return "\n".join([
        fixture_line(check),
        "",
        "```",
        f"max|D_w - FD| = {check['max_abs_difference_to_fd']:.3e}, max|FD| = {check['max_abs_fd']:.3e}, "
        f"relative = {check['relative_difference_to_fd']:.3e}",
        "```",
    ])


def correctness_two_block(report):
    check = report["correctness_round2_block_sparse"]
    return "\n".join([
        "```",
        f"max|block_sparse - FD| = {check['max_abs_difference_to_fd']:.3e} "
        f"(relative {check['relative_difference_to_fd']:.3e})",
        f"max|block_sparse - exact (round 1)| = {check['max_abs_difference_to_exact']:.3e} "
        f"(relative {check['relative_difference_to_exact']:.3e})",
        "```",
    ])


def cost_one_block(report):
    with_exact, _ = validated(report)
    rows = [
        [
            str(p["occasion_groups"]),
            str(p["latent_width"]),
            duration(p["round1_exact_seconds_per_call"]),
            duration(p["fd_two_resolves_seconds_per_call"]),
            times(exact_ratio(p)),
        ]
        for p in with_exact
    ]
    last = with_exact[-1]
    return "\n".join([
        table(["K", "n_latent", "directional / call", "FD (2 re-solves) / call", "ratio (directional ÷ FD)"],
              ["---", "---", "---:", "---:", "---:"], rows),
        "",
        f"The directional contraction is slower from K = {next(p['occasion_groups'] for p in with_exact if exact_ratio(p) > 1.0)} on, **and the gap widens with K**, the",
        "opposite of what Research Question A needs (FD is already known-infeasible at K = 181; this",
        "candidate is worse). No K = 181 run of this candidate is attempted: the trend answers the",
        f"question, and a single call at K = {last['occasion_groups']} takes "
        f"{duration(last['round1_exact_seconds_per_call'])}.",
    ])


def cost_two_block(report):
    _, cost = validated(report)
    rows = []
    for p in cost:
        exact = p["round1_exact_seconds_per_call"]
        rows.append([
            str(p["occasion_groups"]),
            str(p["latent_width"]),
            "*(not measured)*" if exact is None else duration(exact),
            duration(p["round2_block_sparse_seconds_per_call"]),
            duration(p["fd_two_resolves_seconds_per_call"]),
            "*(infeasible)*" if exact is None else times(exact_ratio(p)),
            times(block_ratio(p)),
        ])
    return table(
        ["K", "n_latent", "Candidate 1 (exact) / call", "Candidate 2 (block-sparse) / call",
         "FD (2 re-solves) / call", "Candidate 1 ÷ FD", "Candidate 2 ÷ FD"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def verdict_block(report):
    with_exact, cost = validated(report)
    exact = ", ".join(times(exact_ratio(p)) for p in with_exact)
    ratios = [block_ratio(p) for p in cost]
    trend_points = cost[ratios.index(max(ratios)):]
    trend = " → ".join(times(block_ratio(p)) for p in trend_points)
    ks = "/".join(str(p["occasion_groups"]) for p in trend_points)
    largest = cost[-1]
    return "\n".join([
        f"**Measured positive but insufficient.** Candidate 1's ratio diverges ({exact});",
        f"Candidate 2's ratio to FD peaks at K = {trend_points[0]['occasion_groups']} and *shrinks* as K grows past it ({trend}), "
        "trading the",
        "`O((q+Kr)^3)` blowup for something close to linear in `K`. But at "
        f"K = {largest['occasion_groups']}, the cohort scale that",
        f"motivates the question, **it is still {times(block_ratio(largest))} slower than FD**, and the criterion "
        "is not cleared.",
        "Two caveats:",
        "",
        "- These numbers measure only the raw contraction call, one theta coordinate's worth. The candidate",
        "  as wired into `LogdetGradientCandidate::OccasionBlockDirectionalContraction` additionally needs",
        "  `trace(H_xx^-1 · D_w[H_xx])` per coordinate, an `O(n_latent^2)` `solve_cholesky` pass this",
        "  benchmark does not include and which FD's unit of work (a scalar central difference) never",
        f"  needs. The true gap at K = {largest['occasion_groups']} is therefore somewhat worse than "
        f"{times(block_ratio(largest))}, not better.",
        f"- The ratio's downward trend ({trend} across K = {ks}) suggests a",
        "  refined approach *could* cross below 1× at large enough K, but that is an extrapolation, a lead",
        "  and not a claim.",
    ])


def issue_193_block(layer):
    """The #193 section from `reports/occasion_iteration_cost_k181.json`, or that it has not run."""
    path = layer / "reports" / "occasion_iteration_cost_k181.json"
    if not path.is_file():
        return "Not measured yet (`just on-demand occasion-iteration-cost-k181`)."
    r = json.loads(path.read_text())
    if r.get("working_tree_dirty") is not False or not r.get("head"):
        raise SystemExit(f"{path} is not stamped at a clean tree")
    t = r["seconds"]
    n = r["inner_newton_iterations"]
    share = r["mode_search_share"]
    if abs(share - (t["trial"] + 2 * t["at_mode"]) / t["iteration"]) > 1e-12:
        raise SystemExit(f"{path}: the mode-search share is not the stated formula")
    rows = [
        ["cold population evaluation (every mode search from no seed)", f"{t['cold']:.1f}", str(n["cold"])],
        ["evaluation seeded at its own modes", f"{t['at_mode']:.1f}", str(n["at_mode"])],
        ["trial: 1% move, seeded at the modes", f"{t['trial']:.1f}", str(n["trial"])],
        ["closure (gradient, conditional-term Hessian, log-determinant gradient)", f"{t['closure']:.1f}", ""],
        ["metric (expected-information blocks)", f"{t['metric']:.1f}", ""],
        ["**one iteration** (trial + closure + metric)", f"**{t['iteration']:.1f}**", ""],
    ]
    held = share >= 0.5
    verdict = (
        f"**Condition 1 {'holds' if held else 'does not hold'}**: the mode searches are "
        f"{100 * share:.0f}% of an iteration (`(trial + 2 at_mode) / iteration`). "
        + ("Condition 2 is measured next." if held else
           "Issue #193 is closed: an occasion joint step would save at most that share of an iteration, "
           "and condition 2 is not measured.")
    )
    return (f"Measured at `{r['head'][:10]}` (clean tree) on the K = 181 fixture's starting point, "
            f"{r['subjects']} subjects, {r['threads']} threads "
            f"(`cargo run --release -p mantra-fit --example occasion_iteration_cost`).\n\n"
            + table(["step", "seconds", "inner Newton iterations"], ["---", "---:", "---:"], rows)
            + "\n\n" + verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "occasion_logdet_backend_spike"
    report = json.loads((layer / "reports" / "occasion_logdet_backend_spike.json").read_text())
    render(
        layer / "README.md",
        {
            "status": status_block(report),
            "correctness-exact": correctness_one_block(report),
            "cost-exact": cost_one_block(report),
            "correctness-block-sparse": correctness_two_block(report),
            "cost-sweep": cost_two_block(report),
            "cost-verdict": verdict_block(report),
            "issue-193": issue_193_block(layer),
        },
        args.check,
        "python3 validation/scripts/render_occasion_logdet_backend_spike.py",
    )


if __name__ == "__main__":
    main()
