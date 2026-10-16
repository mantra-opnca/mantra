#!/usr/bin/env python3
"""Render the hand-written parts of `validation/derivatives/README.md` that state report numbers
(issue #174): the conditional-mode step-size grid (`reports/conditional_mode_step_size_grid.json`),
the one-time migration record (`reports/exact_vs_fd_fit_trajectory.json`), the Omega-inverse
external oracle (`reports/omega_derivatives_external_oracle.json`) and the tensor-contraction
benchmark (`reports/ift_tensor_contraction_benchmark.json`). The two closure grids are
`plot_derivative_diagnostics.py`'s blocks. `--check` writes nothing and fails when the page is out
of date.

    python3 validation/scripts/render_derivatives.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def sci(value, digits=3):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def latex(value, digits=2):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa} \\times 10^{{{int(exponent)}}}"


def step_label(step):
    return f"1e{int(round(math.log10(step)))}"


def step_grid(grid):
    rows = grid["rows"]
    body = table(
        ["step", "gradient max abs error", "Hessian max abs error"],
        ["---:", "---:", "---:"],
        [[step_label(r["step"]), sci(r["gradient_max_abs_error"]), sci(r["hessian_max_abs_error"])] for r in rows],
    )
    best_gradient = min(rows, key=lambda r: r["gradient_max_abs_error"])
    best_hessian = min(rows, key=lambda r: r["hessian_max_abs_error"])
    smallest = min(rows, key=lambda r: r["step"])
    for name in ("gradient_max_abs_error", "hessian_max_abs_error"):
        best = min(rows, key=lambda r: r[name])
        if best is rows[0] or best is smallest:
            raise SystemExit(f"conditional-mode grid: {name} has no interior minimum; rewrite the U-shape prose")
    return (
        body
        + "\n\nThe error curve is the classic finite-difference U-shape: truncation error falls as the step\n"
        "shrinks (roughly `O(step^2)`) until floating-point rounding takes over, below "
        f"`{step_label(best_hessian['step'])}` for the\nHessian (best error `{sci(best_hessian['hessian_max_abs_error'])}`) "
        f"and below `{step_label(best_gradient['step'])}` for the gradient (best error "
        f"`{sci(best_gradient['gradient_max_abs_error'])}`), then the FD error\ngrows again: at "
        f"`{step_label(smallest['step'])}` the Hessian estimate's largest absolute error is "
        f"`{sci(smallest['hessian_max_abs_error'])}`. The exact result\nhas no step parameter at all and sits at "
        "the U-curve's floor, which is the strongest evidence an FD\ncomparison alone can give."
    )


def migration_objective(trajectory):
    fd = trajectory["series"]["finite_difference"]
    exact = trajectory["series"]["exact"]
    last = len(fd["objective_by_iteration"]) - 1
    body = table(
        ["engine", f"objective at iteration {last}"],
        ["---", "---:"],
        [[series["label"], f"&minus;{-series['objective_by_iteration'][last]:.4f}"] for series in (fd, exact)],
    )
    behind = [
        i
        for i, (a, b) in enumerate(zip(fd["objective_by_iteration"], exact["objective_by_iteration"]))
        if b >= a
    ]
    since = (max(behind) + 1) if behind else 0
    if behind and behind != list(range(since)):
        raise SystemExit("exact trajectory is not below the finite-difference one after a prefix; rewrite")
    return (
        body
        + "\n\nThe exact engine reaches a lower (better) objective at every iteration from iteration "
        f"{since} on — not\njust a smoother path to the same place. Run both trees out to "
        f"{trajectory['extended_run_fixed_point_check']['iterations']:,}\niterations on the same fixture and they "
        "converge to the same fixed point to within\nfloating-point-level agreement:"
    )


def migration_fixed_point(trajectory):
    check = trajectory["extended_run_fixed_point_check"]
    iterations = check["iterations"]
    labels = [
        ("omega_00", "`Omega[0][0]`", 6),
        ("omega_11", "`Omega[1][1]`", 6),
        ("sigma_add", "`SIGMA_ADD`", 6),
        ("cl", "`CL`", 4),
        ("v", "`V`", 4),
    ]
    rows = []
    for key, label, digits in labels:
        fd, exact = check["finite_difference"][key], check["exact"][key]
        rows.append([label, f"{fd:.{digits}f}", f"{exact:.{digits}f}"])
    return table(
        ["quantity", f"finite-difference @ {iterations} iter", f"exact @ {iterations} iter"],
        ["---", "---:", "---:"],
        rows,
    )


def omega_oracle(oracle):
    results = oracle["results"]
    qs = [r["q"] for r in results]
    legacy = [r for r in results if r["d1_legacy_equivalence_error"] is not None]
    unchecked = [r["q"] for r in results if r["d1_legacy_equivalence_error"] is None]
    worst_legacy = max(max(r["d1_legacy_equivalence_error"], r["d2_legacy_equivalence_error"]) for r in legacy)
    worst_d1 = max(r["d1_fd_max_abs_error"] for r in results)
    worst_d2 = max(r["d2_fd_max_abs_error"] for r in results)
    symbolic = (
        "   - **Symbolic verification**: Proves exact symbolic equivalence in SymPy for 2D SpdPoint "
        "log-Cholesky coordinates, confirming that the coordinate-level chain rule and algebraic matrix "
        "formula are symbolically identical."
        if oracle["symbolic_sympy_verified"]
        else "   - **Symbolic verification**: the SymPy check did **not** verify in the committed report."
    )
    q_set = ", ".join(map(str, qs))
    legacy_set = ", ".join(str(r["q"]) for r in legacy)
    tail = (
        f" The legacy contraction is not evaluated at $q \\in \\{{{', '.join(map(str, unchecked))}\\}}$ "
        "(its entries are `null` in the report)."
        if unchecked
        else ""
    )
    return (
        "1. **External Oracle (`validation/derivatives/scripts/validate_omega_derivatives_external_oracle.py`)**:\n"
        + symbolic
        + "\n   - **Numerical finite-difference oracle**: Evaluates central finite differences "
        "$\\frac{\\Delta (\\Omega^{-1})}{\\Delta \\theta}$ and "
        "$\\frac{\\Delta^2 (\\Omega^{-1})}{\\Delta \\theta_a \\Delta \\theta_b}$ in NumPy across "
        f"$q \\in \\{{{q_set}\\}}$ (largest first-derivative error `{sci(worst_d1, 2)}`, second-derivative "
        f"`{sci(worst_d2, 2)}`), and compares the legacy contraction with the algebraic matrix formulation "
        f"at $q \\in \\{{{legacy_set}\\}}$, where they agree to machine precision "
        f"($\\le {latex(worst_legacy)}$; "
        "`validation/derivatives/reports/omega_derivatives_external_oracle.json`)." + tail
    )


def contraction_benchmark(benchmark):
    rows = benchmark["rows"]
    body = table(
        [
            "$q$",
            "$\\dim(\\Omega)$",
            "$\\theta_D$",
            "Coordinate Contraction (ms)",
            "Algebraic Matrix Calculus (ms)",
            "Contraction Speedup",
            "Full Subject Eval (ms)",
            "Max Abs Diff ($\\varepsilon$)",
        ],
        ["---:"] * 8,
        [
            [
                str(r["q"]),
                str(r["dim_omega"]),
                str(r["theta_dim"]),
                f"{r['coordinate_contraction_ms']:.3f}",
                f"{r['matrix_calculus_contraction_ms']:.3f}",
                f"**{r['contraction_speedup_ratio']:.1f}x**",
                f"{r['full_subject_ms']:.2f}",
                f"{r['max_difference']:.2e}",
            ]
            for r in rows
        ],
    )
    top = max(rows, key=lambda r: r["q"])
    worst = max(r["max_difference"] for r in rows)
    subjects = 100
    return (
        body
        + f"\n\nAcross all dimensions $q \\in \\{{{min(r['q'] for r in rows)}, \\dots, {top['q']}\\}}$, "
        "coordinate-free algebraic matrix calculus matches coordinate-level tensor contraction to\n"
        f"floating-point machine precision ($\\max |\\Delta| \\le {latex(worst)}$), while accelerating the "
        f"contraction kernel by **{top['contraction_speedup_ratio']:.1f}x** at $q={top['q']}$.\n"
        f"For a population of $N={subjects}$ subjects at $q={top['q']}$, the isolated contraction timings "
        f"correspond to **{subjects * top['coordinate_contraction_ms'] / 1000:.1f} seconds** for coordinate "
        f"contraction versus **{subjects * top['matrix_calculus_contraction_ms'] / 1000:.2f} seconds** for "
        "matrix calculus. Packed third-/fourth-order storage greatly reduces the full closure's memory and "
        "total evaluation cost, but tuple canonicalization changes the constant factors of this older "
        "microbenchmark; both results are retained rather than presenting the storage optimization as a "
        "universal speedup for every isolated kernel."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "derivatives"
    reports = layer / "reports"

    def load(name):
        return json.loads((reports / name).read_text())

    trajectory = load("exact_vs_fd_fit_trajectory.json")
    render(
        layer / "README.md",
        {
            "conditional-mode-grid": step_grid(load("conditional_mode_step_size_grid.json")),
            "migration-objective": migration_objective(trajectory),
            "migration-fixed-point": migration_fixed_point(trajectory),
            "omega-oracle": omega_oracle(load("omega_derivatives_external_oracle.json")),
            "contraction-benchmark": contraction_benchmark(load("ift_tensor_contraction_benchmark.json")),
        },
        args.check,
        "python3 validation/scripts/render_derivatives.py .",
    )


if __name__ == "__main__":
    main()
