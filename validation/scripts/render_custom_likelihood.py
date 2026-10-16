#!/usr/bin/env python3
"""Render the oracle-agreement table, the step-size error grid and the performance numbers of
`validation/custom_likelihood/README.md` from `reports/custom_likelihood_oracle_validation.json`,
`reports/custom_likelihood_step_size_grid.json` and `reports/custom_likelihood_benchmark.json`
(issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_custom_likelihood.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def e(value):
    return f"{value:.2e}"


def oracle_block(oracle):
    rows = [
        ["Poisson, derivatives to order 4", "closed form", e(oracle["poisson"]["max_abs_error_analytical"])],
        ["Negative binomial, derivatives", "closed form", e(oracle["negative_binomial"]["max_abs_error_analytical"])],
        ["Negative binomial, joint gradient", "central differences", e(oracle["negative_binomial"]["joint_grad_max_abs_error_cd"])],
        ["Negative binomial, joint Hessian", "central differences", e(oracle["negative_binomial"]["joint_hess_max_abs_error_cd"])],
        ["Bernoulli logit, derivatives", "closed form", e(oracle["bernoulli_logit"]["max_abs_error_analytical"])],
        ["Exponential TTE, uncensored", "closed form", e(oracle["exponential_tte"]["uncensored_max_abs_error_analytical"])],
        ["Exponential TTE, right-censored", "closed form", e(oracle["exponential_tte"]["censored_max_abs_error_analytical"])],
        ["Poisson subject, conditional-mode gradient", "central differences", e(oracle["subject_evaluation"]["grad_max_abs_diff_cd"])],
        ["Poisson subject, conditional-mode Hessian", "central differences", e(oracle["subject_evaluation"]["hess_max_abs_diff_cd"])],
    ]
    body = table(["Check", "Oracle", "Max abs error"], ["---", "---", "---:"], rows)
    closed = [
        oracle["poisson"]["max_abs_error_analytical"],
        oracle["negative_binomial"]["max_abs_error_analytical"],
        oracle["bernoulli_logit"]["max_abs_error_analytical"],
        oracle["exponential_tte"]["uncensored_max_abs_error_analytical"],
        oracle["exponential_tte"]["censored_max_abs_error_analytical"],
    ]
    prose = (
        f"Every closed-form comparison agrees to within {e(max(closed))} (status `{oracle['status']}`). The central-difference "
        "rows are limited by the finite-difference oracle, not by the derivatives under test (section 1 of the visual "
        "evidence shows the error of that oracle against its step size)."
    )
    return f"{body}\n\n{prose}"


def step_grid_block(grid):
    record = grid["record_higher_order"]
    rows = [
        [f"{r['step']:.0e}", e(r["d1_abs_error"]), e(r["d2_abs_error"]), e(r["d3_abs_error"]), e(r["d4_abs_error"])]
        for r in record["rows"]
    ]
    body = table(
        ["step h", "d1 error", "d2 error", "d3 error", "d4 error"], ["---", "---:", "---:", "---:", "---:"], rows
    )
    best = min(record["rows"], key=lambda r: r["d4_abs_error"])
    blown = [r for r in record["rows"] if r["d4_abs_error"] > 1e7]
    subject = grid["subject_conditional_mode"]["rows"]
    steps = [r["step"] for r in subject]
    g = [r["gradient_max_abs_error"] for r in subject]
    ratios = [g[i] / g[i + 1] for i in range(3)]
    hessian_best = min(subject, key=lambda r: r["hessian_max_abs_error"])
    prose = (
        f"Finite differences of a Poisson record (`{record['likelihood']}`, lambda = {record['lambda']:g}, y = {record['y']:g}) "
        f"against the exact derivatives: the fourth-derivative error is smallest at h = {best['step']:.0e} "
        f"({e(best['d4_abs_error'])}) and exceeds $10^7$ from h = {max(r['step'] for r in blown):.0e} down "
        f"({e(blown[-1]['d4_abs_error'])} at h = {blown[-1]['step']:.0e}), the roundoff explosion of higher-order finite "
        f"differences. For the subject conditional-mode gradient of `{grid['subject_conditional_mode']['fixture']}`, the "
        f"error falls by a factor of {min(ratios):.0f} to {max(ratios):.0f} per decade of h from {e(g[0])} at "
        f"h = {steps[0]:.0e} to {e(g[3])} at h = {steps[3]:.0e} (quadratic convergence), and then rises again; the Hessian "
        f"error is smallest at h = {hessian_best['step']:.0e} ({e(hessian_best['hessian_max_abs_error'])}). Production "
        "forward-mode AD has no step size; its errors against closed forms are in the oracle table above."
    )
    return f"{body}\n\n{prose}"


def performance_block(bench):
    micro, subject = bench["record_microbenchmark"], bench["subject_gradient_hessian"]
    scalar, second, higher = micro["scalar_ns_per_eval"], micro["second_order_ns_per_eval"], micro["higher_order_ns_per_eval"]
    return (
        f"- **Record Throughput**: scalar NLL evaluates at **{1e3 / scalar:.1f} million evaluations/second** ({scalar:.1f} ns/eval). "
        f"Second-order AD evaluates at **{1e3 / second:.1f} million evals/second** ({second:.1f} ns/eval). Fourth-order AD (all of "
        f"$d_1$..$d_4$) evaluates at **{1e3 / higher:.2f} million evals/second** ({higher / 1e3:.3f} µs/eval). A five-point "
        f"finite-difference record derivative costs {micro['fd_5pt_ns_per_eval']:.1f} ns/eval.\n"
        f"- **Subject Conditional-Mode Solve**: exact AD computes the conditional-mode gradient and Hessian in "
        f"**{subject['exact_ad_us_per_eval']:.2f} µs/eval**, running **{subject['speedup_ratio']:.2f}x faster** than central "
        f"finite differences ({subject['finite_difference_us_per_eval']:.2f} µs/eval) while delivering exact, noise-free "
        "derivatives."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "custom_likelihood"
    load = lambda name: json.loads((layer / "reports" / name).read_text())  # noqa: E731
    render(
        layer / "README.md",
        {
            "oracle-agreement": oracle_block(load("custom_likelihood_oracle_validation.json")),
            "step-grid": step_grid_block(load("custom_likelihood_step_size_grid.json")),
            "performance": performance_block(load("custom_likelihood_benchmark.json")),
        },
        args.check,
        "python3 validation/scripts/render_custom_likelihood.py .",
    )


if __name__ == "__main__":
    main()
