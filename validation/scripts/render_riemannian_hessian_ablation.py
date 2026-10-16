#!/usr/bin/env python3
"""Render validation/riemannian_hessian_ablation/README.md's numbers from
`reports/intrinsic_hessian_rtr_ablation.json` (`just intrinsic-hessian-ablation`; issue #174).

The table, the observations and the decision's cost are read from the report; an observation the
report no longer supports stops the render rather than being printed. `--check` writes nothing and
fails when the page is out of date.

    python3 validation/scripts/render_riemannian_hessian_ablation.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_riemannian_hessian_ablation.py"


WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
         10: "ten", 11: "eleven", 12: "twelve"}


def word(count):
    return WORDS.get(count, str(count))


def stop(message):
    raise SystemExit(f"riemannian_hessian_ablation: {message}; restate the README's prose")


def gradient(value):
    if value < 1e-3:
        return f"{value:.1e}".replace("e-0", "e-")
    if value < 10:
        return f"{value:.4f}"
    return f"{value:.2f}"


def ablation_block(report):
    rows = []
    for fixture in report["fixtures"]:
        pull, intr = fixture["pullback"], fixture["intrinsic"]
        both_converged = pull["converged"] and intr["converged"]
        # The tied objective of a fixture both variants converge on needs more digits to show the
        # two apart.
        digits = 8 if both_converged else 4
        better_obj = "pullback" if pull["final_objective"] <= intr["final_objective"] else "intrinsic"
        better_grad = ("pullback" if pull["final_gradient_norm"] <= intr["final_gradient_norm"]
                       else "intrinsic")
        for index, (name, run) in enumerate((("pullback", pull), ("intrinsic", intr))):
            obj = f"{run['final_objective']:.{digits}f}"
            grad = gradient(run["final_gradient_norm"])
            if not both_converged and name == better_obj:
                obj = f"**{obj}**"
            if name == better_grad:
                grad = f"**{grad}**"
            converged = "yes" if run["converged"] else "no"
            if run["converged"]:
                converged = "**yes**"
            rows.append([
                f"`{fixture['fixture']}`" if index == 0 else "",
                str(fixture["dimension"]["d_total"]) if index == 0 else "",
                name,
                str(run["iterations_count"]),
                converged,
                obj,
                grad,
                f"{run['wall_clock_ms']:.0f}",
                "—" if name == "pullback" else str(fixture["intrinsic_extra_assemble_metric_calls"]),
            ])
    return table(
        ["Fixture", "D", "Variant", "Iters", "Converged", "Final NLL", "Final grad norm",
         "Wall (ms)", "Extra `assemble_metric` calls"],
        ["---", "---:", "---", "---:", ":---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def by_name(report):
    return {fixture["fixture"]: fixture for fixture in report["fixtures"]}


def overheads(report):
    return [f["intrinsic"]["wall_clock_ms"] / f["pullback"]["wall_clock_ms"]
            for f in report["fixtures"]]


def budget_block(report):
    budget = report["config"]["max_iterations"]
    seconds = sum(f[v]["wall_clock_ms"] for f in report["fixtures"]
                  for v in ("pullback", "intrinsic")) / 1000
    article = "An" if str(budget).startswith("8") or budget in (11, 18) else "A"
    return (
        f"{article} {budget}-iteration budget (not full convergence) was used deliberately: the "
        f"{word(len(report['fixtures']))}\nfixtures' {word(2 * len(report['fixtures']))} fits "
        f"take {seconds:.1f} s of wall-clock time in a release build, and the budget is exactly\n"
        "the early-iteration, away-from-stationary regime where the two Hessians are predicted "
        "to differ most."
    )


def observations_block(report):
    f = by_name(report)
    mixed = f["mixed_domain_chart"]
    if not (mixed["pullback"]["converged"] and mixed["intrinsic"]["converged"]
            and mixed["pullback"]["iterations_count"] == mixed["intrinsic"]["iterations_count"]):
        stop("mixed_domain_chart no longer converges in the same iterations under both variants")
    mixed_gap = abs(mixed["pullback"]["final_objective"] - mixed["intrinsic"]["final_objective"])
    for name in ("tier1_well_conditioned", "near_singular_omega"):
        pull, intr = f[name]["pullback"], f[name]["intrinsic"]
        if not (pull["final_objective"] < intr["final_objective"]
                and pull["final_gradient_norm"] < intr["final_gradient_norm"]):
            stop(f"pullback is no longer ahead on {name}")
    tier4 = f["tier4_moderate"]
    if not (tier4["intrinsic"]["final_gradient_norm"] < tier4["pullback"]["final_gradient_norm"]
            and tier4["intrinsic"]["final_objective"] > tier4["pullback"]["final_objective"]):
        stop("tier4_moderate's split (intrinsic lower gradient, worse objective) no longer holds")
    tier6 = f["tier6_generic_ode_nonlinear"]
    pull, intr = tier6["pullback"], tier6["intrinsic"]
    obj_ratio = intr["final_objective"] / pull["final_objective"]
    grad_ratio = intr["final_gradient_norm"] / pull["final_gradient_norm"]
    wall_ratio = intr["wall_clock_ms"] / pull["wall_clock_ms"]
    if not (obj_ratio > 1 and grad_ratio > 1 and wall_ratio > 1):
        stop("intrinsic is no longer worse on tier6_generic_ode_nonlinear")
    budget = report["config"]["max_iterations"]
    cost = overheads(report)
    if any(f_["intrinsic_extra_assemble_metric_calls"] != 2 * f_["dimension"]["d_total"]
           * f_["intrinsic"]["iterations_count"] for f_ in report["fixtures"]):
        stop("the extra assemble_metric calls are no longer 2*D per iteration")
    return (
        "- On `mixed_domain_chart`, both variants converge to the same optimum (objectives "
        f"{mixed_gap:.1e} apart) in the same number of\n"
        "  iterations — the connection term made no material difference here, consistent with a "
        "fixture\n"
        "  that already converges quickly (few away-from-stationary iterations to differ on).\n"
        "- On `tier1_well_conditioned` and `near_singular_omega`, pullback is slightly *ahead* of "
        "intrinsic\n"
        "  on both objective and gradient norm at the same iteration budget — the connection "
        "correction did\n"
        "  not help, and mildly hurt.\n"
        f"- On `tier4_moderate`, results were budget-sensitive: at this {budget}-iteration cut "
        "intrinsic's final\n"
        "  gradient norm is lower but its objective is worse than pullback's; an earlier, "
        "unbounded\n"
        "  (uncapped-cost) 15-iteration run of the same fixture instead showed intrinsic's "
        "objective ahead\n"
        "  (measured once at `334e10db`, not regenerated; producer change pending).\n"
        "  Non-monotonic ranking across iteration budgets on the same fixture points to *added "
        "variance*,\n"
        "  not a *consistent* improvement.\n"
        "- On `tier6_generic_ode_nonlinear` — the nonlinear `generic_ode` fixture issue #167 "
        "specifically\n"
        f"  asks for — intrinsic is dramatically worse: final objective {obj_ratio:.1f}x "
        f"pullback's, final gradient\n"
        f"  norm {grad_ratio:.1f}x, at {wall_ratio:.1f}x the wall-clock cost. This is the fixture "
        "where\n"
        "  `assemble_metric`'s per-subject conditional-mode search is most exposed to stiffness, "
        "and is\n"
        "  consistent with Section 1's noise-amplification concern: differentiating an already\n"
        "  noisy/conditional-mode-dependent metric to build a correction term that then gets "
        "contracted\n"
        "  into the quadratic model can inject enough noise to make the model actively misleading "
        "on a\n"
        "  sensitive nonlinear system.\n"
        "- **Cost** is substantial and grows with dimension exactly as predicted: `2*D` extra\n"
        "  `assemble_metric` calls per outer iteration (`intrinsic_extra_assemble_metric_calls` "
        "above),\n"
        f"  translating to {min(cost):.1f}x-{max(cost):.1f}x wall-clock overhead across these "
        "fixtures at equal iteration count —\n"
        "  before any benefit is realized, and here no fixture showed a robust benefit."
    )


def decision_block(report):
    cost = overheads(report)
    count = len(report["fixtures"])
    return (
        "- **(c) Opt-in intrinsic-Hessian RTR variant for production**: **not adopted.** Across "
        f"{word(count)}\n"
        "  fixtures spanning well-conditioned, mixed-chart, near-singular-Omega, and nonlinear\n"
        "  `generic_ode` cases, the intrinsic Hessian never produced a robust improvement in "
        "trajectory,\n"
        "  robustness, or convergence, materially hurt one fixture (badly, on the nonlinear case), "
        "and cost\n"
        f"  {min(cost):.1f}x-{max(cost):.1f}x more wall-clock time per iteration. `fit_rtr`'s "
        "current retraction-pullback Hessian\n"
        "  remains the sole production RTR path; `fit_rtr_intrinsic_experimental` stays an "
        "experimental,\n"
        "  `#[doc(hidden)]` research comparator, not part of "
        "`OptimizerKind`/`fit_with_optimizer`/the CLI."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "riemannian_hessian_ablation"
    report = json.loads((layer / "reports" / "intrinsic_hessian_rtr_ablation.json").read_text())
    render(
        layer / "README.md",
        {"budget": budget_block(report), "ablation": ablation_block(report),
         "observations": observations_block(report), "decision-cost": decision_block(report)},
        args.check,
        COMMAND,
    )


if __name__ == "__main__":
    main()
