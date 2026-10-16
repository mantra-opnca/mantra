#!/usr/bin/env python3
"""Render the fixed-effect Laplace Hessian-vector product's benchmark tables and the findings read
from them into `validation/laplace_hessian_vector_spike/README.md` from
`reports/laplace_hessian_vector_benchmark.json`, `reports/laplace_hessian_vector_benchmark_memory.json`
(`just laplace-hessian-vector-spike`) and `reports/laplace_hessian_vector_uncertainty_boundary.json`
(`just laplace-hessian-vector-uncertainty-spike`) (issue #174). `--check` writes nothing and fails
when the page is out of date.

    python3 validation/scripts/render_laplace_hessian_vector_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def ms(us, places=1, separator=True):
    value = us / 1000.0
    return f"{value:,.{places}f}" if separator else f"{value:.{places}f}"


def seconds_or_ms(us):
    return f"{us / 1e6:.1f} **seconds**" if us >= 1e6 else f"{us / 1000.0:.1f} ms"


def megabytes(count):
    return f"{count / 1e6:.2f} MB"


def kilobytes(count):
    return f"{count / 1e3:.1f} KB"


def monotone(values, increasing):
    pairs = list(zip(values, values[1:]))
    return all(b > a for a, b in pairs) if increasing else all(b < a for a, b in pairs)


def wall_time_block(points):
    rows = [
        [
            str(p["n_fixed"]),
            ms(p["dense_closure_wall_time_us"]),
            ms(p["adjoint_gradient_wall_time_us"]),
            ms(p["operator_construction_wall_time_us"]),
            ms(p["operator_apply_wall_time_us"]),
            f"{p['crossover_directions']:.2f}",
        ]
        for p in points
    ]
    return table(
        ["`n_fixed`", "dense (ms)", "adjoint grad (ms)", "operator `new` (ms)", "operator `apply` (ms)",
         "crossover directions"],
        ["---:"] * 6,
        rows,
    )


def findings_block(points):
    first, last = points[0], points[-1]
    ratios = [p["operator_construction_vs_adjoint_gradient_ratio"] for p in points]
    span = last["n_fixed"] / first["n_fixed"]
    growth = {
        key: last[key] / first[key]
        for key in ("dense_closure_wall_time_us", "operator_apply_wall_time_us", "adjoint_gradient_wall_time_us")
    }
    crossovers = [p["crossover_directions"] for p in points]
    grows = monotone(crossovers, increasing=True)
    low = first["crossover_directions"]
    lines = [
        "1. **`operator new` tracks the plain adjoint gradient at every dimension** (`new` / adjoint "
        f"gradient between {min(ratios):.2f} and {max(ratios):.2f}; "
        f"{ms(last['operator_construction_wall_time_us'])} ms vs. "
        f"{ms(last['adjoint_gradient_wall_time_us'])} ms at `n_fixed={last['n_fixed']}`), as expected,",
        "   since both call the *same* `conditional_nll_joint_third_order_derivatives(.., "
        "GradingPolicy::Gradient, ..)` jet: the",
        "   operator's construction cost is no worse than the shipped adjoint-gradient backend.",
        "2. **The dense closure's cost grows far more steeply than either.** From "
        f"`n_fixed={first['n_fixed']}` to `{last['n_fixed']}` ({span:.0f}x),",
        f"   the dense closure grows ~{growth['dense_closure_wall_time_us']:.0f}x "
        f"({ms(first['dense_closure_wall_time_us'])} ms → {seconds_or_ms(last['dense_closure_wall_time_us'])}), "
        f"`operator apply` ~{growth['operator_apply_wall_time_us']:.0f}x",
        f"   ({ms(first['operator_apply_wall_time_us'])} ms → {ms(last['operator_apply_wall_time_us'], 0)} ms) "
        f"and the adjoint gradient ~{growth['adjoint_gradient_wall_time_us']:.1f}x: the \"quartic-ish "
        "blowup vs. a much shallower",
        "   one\" pattern every #128/#129 study measures for this theta-degree-≤2-vs-≤1 distinction.",
        "3. **`crossover_directions` "
        + ("grows with `n_fixed`" if grows else "does not grow monotonically with `n_fixed`")
        + ", which favors the operator at practical scale.**",
        "   It answers \"how many directions can I afford before the dense closure's flat cost wins\": at",
        f"   `n_fixed={last['n_fixed']}`, ~{last['crossover_directions']:.0f} directions, inside a typical "
        "Steihaug-Toint tCG iteration budget",
        "   for a well-conditioned trust-region subproblem, at a dimension where the dense closure alone",
        f"   costs {seconds_or_ms(last['dense_closure_wall_time_us']).replace(' **seconds**', ' seconds')} "
        "*per subject per outer iterate*. At "
        f"`n_fixed={first['n_fixed']}` the crossover is "
        + (
            f"below 1 direction ({low:.2f}): the dense closure is cheap enough to reuse there, where the "
            "operator's cost profile matters least."
            if low < 1
            else f"{low:.2f} directions."
        ),
    ]
    return "\n".join(lines)


def memory_block(points):
    rows = [
        [
            str(p["n_fixed"]),
            megabytes(p["dense_closure_peak_bytes"]["peak_incremental_bytes"]),
            kilobytes(p["operator_construction_peak_bytes"]["peak_incremental_bytes"]),
            kilobytes(p["operator_apply_peak_bytes"]["peak_incremental_bytes"]),
        ]
        for p in points
    ]
    return table(
        ["`n_fixed`", "dense peak incremental", "operator `new` peak incremental",
         "operator `apply` peak incremental"],
        ["---:"] * 4,
        rows,
    )


def memory_ratio_block(points):
    combined, alone = [], []
    for p in points:
        dense = p["dense_closure_peak_bytes"]["peak_incremental_bytes"]
        new = p["operator_construction_peak_bytes"]["peak_incremental_bytes"]
        apply = p["operator_apply_peak_bytes"]["peak_incremental_bytes"]
        combined.append(dense / (new + apply))
        alone.append(dense / new)
    at = ", ".join(f"{c:.1f}x at `n_fixed={p['n_fixed']}`" for c, p in zip(combined, points))
    return (
        "The dense closure's peak allocation is "
        f"{min(combined):.1f}-{max(combined):.1f}x the operator's `new`+`apply` combined ({at}) and "
        f"{min(alone):.1f}-{max(alone):.1f}x `new` alone, corroborating the theta-degree-≤2-vs-≤1 "
        "tensor-size story directly (not just via wall time)."
    )


def uncertainty_block(points):
    rows = [
        [
            str(p["n_fixed"]),
            ms(p["dense_closure_wall_time_us"], separator=False),
            ms(p["operator_construction_wall_time_us"], separator=False),
            ms(p["schur_setup_wall_time_us"], 4, separator=False),
            ms(p["schur_apply_wall_time_us"], separator=False),
            f"{p['extra_cost_fraction_of_dense']:.3f}",
        ]
        for p in points
    ]
    return table(
        ["`n_fixed`", "dense closure (ms)", "operator `new` (ms)", "schur setup (ms)", "schur `apply` (ms)",
         "extra / dense"],
        ["---"] * 6,
        rows,
    )


def uncertainty_prose_block(points):
    first, last = points[0], points[-1]
    fractions = [p["extra_cost_fraction_of_dense"] for p in points]
    setup_share = max(p["schur_setup_wall_time_us"] / p["dense_closure_wall_time_us"] for p in points)
    verb = "falls" if monotone(fractions, increasing=False) else "goes"
    return "\n".join(
        [
            "`schur setup` is negligible at every scale (at most "
            f"{setup_share:.0e} of the dense closure; it reads the dense closure's small nuisance rows:",
            "`O(p·m)` dense arithmetic plus one `m×m` Cholesky factorization, `m` fixed at 2 throughout).",
            "`extra / dense`, `(schur setup + one schur apply) / dense closure`, is the fraction the *first* CG",
            f"iteration adds on top of the mandatory dense closure; it {verb} from "
            f"~{100 * first['extra_cost_fraction_of_dense']:.0f}% at `n_fixed={first['n_fixed']}` to "
            f"~{100 * last['extra_cost_fraction_of_dense']:.0f}% at",
            f"`n_fixed={last['n_fixed']}`, mirroring RQ3's finding that this operator's per-direction cost "
            "grows far more slowly",
            "than the dense closure's.",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "laplace_hessian_vector_spike"
    reports = layer / "reports"
    wall = json.loads((reports / "laplace_hessian_vector_benchmark.json").read_text())
    memory = json.loads((reports / "laplace_hessian_vector_benchmark_memory.json").read_text())
    boundary = json.loads((reports / "laplace_hessian_vector_uncertainty_boundary.json").read_text())
    if wall["memory_instrumented"] or not memory["memory_instrumented"]:
        raise SystemExit("laplace_hessian_vector reports: wall-time and memory runs are swapped")
    points = wall["dimension_axis_fixed_n_states"]
    memory_points = memory["dimension_axis_fixed_n_states"]
    boundary_points = boundary["dimension_axis_fixed_n_states"]
    render(
        layer / "README.md",
        {
            "rq3-wall-time": wall_time_block(points),
            "rq3-findings": findings_block(points),
            "rq3-memory": memory_block(memory_points),
            "rq3-memory-ratio": memory_ratio_block(memory_points),
            "rq5-wall-time": uncertainty_block(boundary_points),
            "rq5-extra-cost": uncertainty_prose_block(boundary_points),
        },
        args.check,
        "python3 validation/scripts/render_laplace_hessian_vector_spike.py",
    )


if __name__ == "__main__":
    main()
