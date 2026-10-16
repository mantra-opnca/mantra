#!/usr/bin/env python3
"""Render the optimizer ablation table into `validation/optimizers/README.md` from
`reports/optimizer_ablation_benchmark.json` (`just optimizer-ablation`) and the oracle table from
`reports/oracle_verification.json` (issue #174), with the observations read from the same report
and the smoke slice's size from `reports/optimizer_ablation_benchmark_smoke.json` (`just
validation`). Wall time is left out: it is a property of the machine, not of the optimizer's
result. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_optimizers.py [ROOT] [--check]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

ORDER = ["rtr", "lbfgs", "bfgs", "rbfgs", "fisher", "natural-gradient", "euclidean"]
METRIC = {
    "rtr": "Riemannian trust region (Steihaug-Toint tCG)",
    "lbfgs": "Euclidean L-BFGS (m = 10, Powell damped)",
    "bfgs": "Euclidean BFGS (Powell damped)",
    "rbfgs": "Riemannian BFGS (isometric transport)",
    "fisher": "Riemannian expected information",
    "natural-gradient": "Riemannian block-diagonal FIM",
    "euclidean": "Unconditioned steepest descent",
}
STATUS = {"converged": "Converged", "max_iterations": "Max iterations", "stalled": "Stalled"}


def scientific(value):
    if value == 0:
        return "0"
    if 1e-3 <= abs(value) < 1e3:
        return f"{value:.3g}"
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def benchmark_block(report):
    results = {item["optimizer"]: item for item in report["results"]}
    missing = set(results) - set(ORDER)
    if missing:
        raise SystemExit(f"optimizers without a row: {sorted(missing)}")
    rows = []
    for name in ORDER:
        if name not in results:
            continue
        item = results[name]
        rows.append(
            [
                f"`{name}`",
                METRIC[name],
                str(item["iterations_count"]),
                STATUS.get(item["status"], item["status"]),
                f"{item['final_objective']:.4f}",
                scientific(item["final_gradient_norm"]),
                f"{item['parameter_relative_error_pct']['CL']:.2f} %",
            ]
        )
    starts = Counter(round(item["initial_objective"], 4) for item in report["results"])
    start, _ = starts.most_common(1)[0]
    config = report["config"]
    note = (
        f"*{report['dataset']}; at most {config['max_iterations']} iterations, gradient tolerance "
        f"{config['gradient_tolerance']:g}, objective tolerance {config['objective_tolerance']:g}. "
        f"Initial NLL from the displaced start: {start:.4f}. Ground truth: CL = 4.0, V = 20.0, "
        "Ka = 1.2.*"
    )
    return (
        table(
            ["Optimizer", "Metric / preconditioner", "Iterations", "Status", "Final Laplace NLL",
             "Final gradient norm", "CL error vs. truth"],
            [":---", ":---", ":---:", ":---:", ":---:", ":---:", ":---:"],
            rows,
        )
        + "\n\n"
        + note
    )


ORACLE = {
    "nocedal_wright_theorem_6_1_exact_quadratic_inverse_hessian_recovery": [
        ("Quadratic inverse-Hessian recovery ($H_d = A^{-1}$)",
         "Nocedal & Wright Theorem 6.1 closed form", "max_inverse_hessian_error")],
    "scipy_bfgs_rosenbrock_ground_truth": [
        ("Non-convex minimization", "`scipy.optimize.minimize(method='BFGS')` on Rosenbrock",
         "max_solution_error")],
    "powell_damping_adversarial_non_convex_curvature": [
        ("Powell damping curvature ($s^T \\bar{y} \\ge 0.2 s^T B s$)",
         "Adversarial non-convex secant stress test ($s^T y \\le 0$)", "max_curvature_violation")],
    "riemannian_isometric_vector_transport": [
        ("Riemannian vector transport isometry", "Inner products before and after transport",
         "max_isometry_error"),
        ("Riemannian transport invertibility", "Transport and its inverse", "max_invertibility_error")],
    "riemannian_secant_equation_and_self_adjointness": [
        ("Riemannian secant equation ($\\mathcal{H}_{k+1} \\bar{y}_k = s_k$)",
         "Operator action on the damped gradient difference", "max_secant_error"),
        ("Riemannian self-adjointness", "$G \\mathcal{H}$ against its transpose", "max_self_adjoint_error")],
    "steihaug_toint_tcg_riemannian_trust_region_boundary": [
        ("Steihaug-Toint tCG boundary", "Truncated CG on an indefinite quadratic under a metric $G$",
         "boundary_error")],
}


def oracle_block(report):
    rows = []
    for test in report["tests"]:
        if test["test"] not in ORACLE:
            raise SystemExit(f"oracle test without a row: {test['test']}")
        for invariant, oracle, field in ORACLE[test["test"]]:
            rows.append([invariant, oracle, scientific(test[field]), scientific(test["tolerance"]),
                         "**PASS**" if test["passed"] else "**FAIL**"])
    return table(
        ["Calculation / invariant", "Independent oracle", "Max observed error", "Tolerance", "Status"],
        [":---", ":---", ":---:", ":---:", ":---:"],
        rows,
    )


QUASI_NEWTON = ["rbfgs", "bfgs", "lbfgs"]
CAPPED = ["natural-gradient", "fisher"]


def tiers_block(report, smoke):
    return (
        f"Issue #168: the {report['config']['max_iterations']}-max-iteration study below is the "
        "on-demand full study (`just\noptimizer-ablation`), not what runs every commit. `just "
        "validation` runs a reduced\n"
        f"`--max-iterations {smoke['config']['max_iterations']}` smoke slice inline instead (same "
        f"{len(smoke['results'])} optimizers, less convergence evidence per\noptimizer), written "
        "to `reports/optimizer_ablation_benchmark_smoke.json` and plotted to\n"
        "`assets/optimizer-convergence-smoke.png`/`assets/optimizer-step-profile-smoke.png` — the\n"
        "observations and images below describe the full study only."
    )


def observations_block(report):
    results = {item["optimizer"]: item for item in report["results"]}
    rtr = results["rtr"]
    quasi = [results[name] for name in QUASI_NEWTON]
    capped = [results[name] for name in CAPPED]
    euclidean = results["euclidean"]
    others = [item for name, item in results.items() if name != "rtr"]
    if any(item["final_objective"] < rtr["final_objective"] for item in others):
        raise SystemExit("rtr no longer reaches the lowest objective; restate the observations")
    if any(item["iterations_count"] < rtr["iterations_count"] for item in others):
        raise SystemExit("rtr no longer takes the fewest iterations; restate the observations")
    if not all(item["converged"] for item in quasi):
        raise SystemExit("a quasi-Newton optimizer no longer converges; restate the observations")
    if any(item["status"] != "max_iterations" for item in capped + [euclidean]):
        raise SystemExit("a capped optimizer no longer stops at the cap; restate the observations")
    if min(item["final_objective"] for item in results.values()) != rtr["final_objective"] or max(
            item["final_objective"] for item in results.values()) != euclidean["final_objective"]:
        raise SystemExit("steepest descent is no longer furthest from the optimum")
    ratios = [item["iterations_count"] / rtr["iterations_count"] for item in quasi]
    spread = max(abs(item["final_objective"] - rtr["final_objective"]) for item in quasi)
    norms = [item["final_gradient_norm"] for item in quasi]
    capped_gap = [item["final_objective"] - rtr["final_objective"] for item in capped]
    return (
        "1. **Objective trajectories**:\n"
        f"   - **RTR** reaches the lowest Laplace negative log-likelihood "
        f"({rtr['final_objective']:.4f}) in the fewest iterations ({rtr['iterations_count']}).\n"
        f"   - **R-BFGS, BFGS and L-BFGS** converge to the same optimum, within "
        f"{scientific(spread)} of RTR's objective, in {min(ratios):.1f} to {max(ratios):.1f} times\n"
        "     as many iterations.\n"
        "   - **Natural gradient and Fisher scoring** make large early progress, slow in the "
        "ill-conditioned\n"
        f"     valley, and stop at the iteration cap {min(capped_gap):.3f} to {max(capped_gap):.3f} "
        "above the optimum.\n"
        "   - **Steepest descent** is still descending at the cap, furthest from the optimum "
        f"({euclidean['final_objective'] - rtr['final_objective']:.3f} above it).\n"
        "\n"
        "2. **Gradient norm decay**:\n"
        f"   - RTR drives the gradient norm to {scientific(rtr['final_gradient_norm'])}, meeting "
        "first- and second-order optimality.\n"
        f"   - The quasi-Newton methods stop with gradient norms of {scientific(min(norms))} to "
        f"{scientific(max(norms))}, at their objective\n"
        "     tolerance."
    )


def accuracy_block(report):
    results = {item["optimizer"]: item for item in report["results"]}
    errors = [results[name]["parameter_relative_error_pct"]["CL"] for name in ["rtr"] + QUASI_NEWTON]
    return (
        "2. **Parameter Accuracy**:\n"
        f"   - RTR, R-BFGS, BFGS, and L-BFGS recover clearance within $"
        f"{min(errors):.2f}\\% - {max(errors):.2f}\\%$ of ground truth."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "optimizers"
    report = json.loads((layer / "reports" / "optimizer_ablation_benchmark.json").read_text())
    smoke = json.loads((layer / "reports" / "optimizer_ablation_benchmark_smoke.json").read_text())
    oracle = json.loads((layer / "reports" / "oracle_verification.json").read_text())
    render(
        layer / "README.md",
        {"benchmark": benchmark_block(report), "oracle": oracle_block(oracle),
         "tiers": tiers_block(report, smoke), "observations": observations_block(report),
         "accuracy": accuracy_block(report)},
        args.check,
        "python3 validation/scripts/render_optimizers.py",
    )


if __name__ == "__main__":
    main()
