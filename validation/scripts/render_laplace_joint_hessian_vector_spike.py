#!/usr/bin/env python3
"""Render the joint Laplace Hessian-vector product's benchmark tables, cost analysis and decision-gate
crossovers into `validation/laplace_joint_hessian_vector_spike/README.md` from
`reports/laplace_joint_hessian_vector_benchmark.json` and
`reports/laplace_joint_hessian_vector_benchmark_memory.json` (`just laplace-joint-hessian-vector-spike`)
(issue #174). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_laplace_joint_hessian_vector_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

AXES = ("fixed_axis", "eta_axis", "residual_axis", "corner")
HEADER = ["`p`", "`q` (`m`)", "`r`", "`d`", "dense (ms)", "`new` (ms)", "`apply` fixed (ms)",
          "`apply_joint` mixed (ms)", "Ω-only (ms)", "resid-only (ms)", "crossover k", "joint/fixed",
          "MF Schur / dense"]
ALIGN = ["---:", "---", "---:", "---:"] + ["---:"] * 9


def ms(us):
    return f"{us / 1000.0:,.1f}"


def joint_over_fixed(point):
    return point["apply_joint_mixed_wall_time_us"] / point["apply_fixed_block_wall_time_us"]


def schur_over_dense(point):
    nuisance = point["n_residual"] + point["omega_coordinates"]
    return (point["operator_construction_wall_time_us"]
            + nuisance * point["apply_joint_mixed_wall_time_us"]) / point["dense_closure_wall_time_us"]


def pure_over_mixed(point):
    mixed = point["apply_joint_mixed_wall_time_us"]
    return [point["apply_joint_omega_only_wall_time_us"] / mixed,
            point["apply_joint_residual_only_wall_time_us"] / mixed]


def axis_table(points):
    rows = [
        [
            str(p["n_fixed"]),
            f"{p['n_eta']} ({p['omega_coordinates']})",
            str(p["n_residual"]),
            str(p["joint_dimension"]),
            ms(p["dense_closure_wall_time_us"]),
            ms(p["operator_construction_wall_time_us"]),
            ms(p["apply_fixed_block_wall_time_us"]),
            ms(p["apply_joint_mixed_wall_time_us"]),
            ms(p["apply_joint_omega_only_wall_time_us"]),
            ms(p["apply_joint_residual_only_wall_time_us"]),
            f"{p['crossover_directions']:.2f}",
            f"{joint_over_fixed(p):.2f}",
            f"{schur_over_dense(p):.2f}",
        ]
        for p in points
    ]
    return table(HEADER, ALIGN, rows)


def all_points(report):
    return [p for axis in AXES for p in report[axis]]


def header_block(report):
    ratios = [joint_over_fixed(p) for p in all_points(report)]
    return "\n".join([
        "**Header finding: yes, exactly, at no extra ODE cost.** One joint Hessian-vector product over the",
        "full `d = p + r + m` coordinate (`m = q(q+1)/2` Omega log-Cholesky coordinates) costs the same as",
        f"research question 3's fixed-block product: measured `apply_joint / apply` = {min(ratios):.2f}–"
        f"{max(ratios):.2f} at every point of every sweep. No derivative assembly on the joint-coordinate",
        "optimization path needs the dense closure anymore. The fixed-effect count `p` is the only dimension",
        "that moves the crossover against dense assembly; `q` and `r` leave it flat.",
    ])


def pure_direction_block(report):
    ratios = [r for p in all_points(report) for r in pure_over_mixed(p)]
    return "\n".join([
        "**What is not free.** A pure-Omega or pure-residual direction still pays a jet solve: the η-only and",
        "theta-degree-1 slots come from the same jet. Measured cost is "
        f"{min(ratios):.2f}–{max(ratios):.2f}x of a mixed direction,",
        "because the direction column is zero, not skipped. Caching those slots once per subject would need",
        "an extra zero-direction `HessianVector` jet at construction. That costs roughly one apply, and",
        "Krylov directions are generically mixed, so it would not pay back. It was not built.",
    ])


def setup_block(report):
    subjects = {p["n_states"] for p in all_points(report)}
    if len(subjects) != 1:
        raise SystemExit("joint benchmark: n_states varies across points")
    return "\n".join([
        "Setup: `cargo run --release -p mantra-fit --example laplace_joint_hessian_vector_benchmark`, single",
        f"subject, `n_states={subjects.pop()}`, {report['repeats_per_measurement']} repeats. Each axis is "
        "swept independently. Full data:",
        "`reports/laplace_joint_hessian_vector_benchmark.json`.",
    ])


def memory_block(memory):
    labels = {"fixed_axis": "`p`", "eta_axis": "`q`", "residual_axis": "`r`"}
    rows = []
    for axis in ("fixed_axis", "eta_axis", "residual_axis"):
        for p in memory[axis]:
            rows.append([
                labels[axis],
                f"{p['n_fixed']}, {p['n_eta']}, {p['n_residual']}",
                f"`{p['residual_family']}`",
                f"{p['dense_closure_peak_bytes']['peak_incremental_bytes'] / 1e6:.2f} MB",
                f"{p['operator_construction_peak_bytes']['peak_incremental_bytes'] / 1e3:.1f} KB",
                f"{p['apply_joint_mixed_peak_bytes']['peak_incremental_bytes'] / 1e3:.1f} KB",
            ])
    return table(
        ["axis", "point (`p`, `q`, `r`)", "residual", "dense peak incremental", "`new` peak incremental",
         "`apply_joint` peak incremental"],
        ["---", "---", "---", "---:", "---:", "---:"],
        rows,
    )


def memory_note_block(memory):
    point = next(p for p in memory["fixed_axis"] if p["n_fixed"] == 8)
    applied = point["apply_joint_mixed_peak_bytes"]["peak_incremental_bytes"] / 1e3
    return "\n".join([
        f"At `p=8` the joint apply peaks at {applied:.1f} KB incremental; compare RQ3's fixed-block apply at",
        "the same point ([RQ3 peak memory](../laplace_hessian_vector_spike/README.md#benchmark-wall-time-and-peak-memory)).",
    ])


def cost_analysis_block(report):
    ratios = [joint_over_fixed(p) for p in all_points(report)]
    widest_m = max(p["omega_coordinates"] for p in report["eta_axis"])
    widest_r = max(p["n_residual"] for p in report["residual_axis"])
    flat = [p["crossover_directions"] for p in report["eta_axis"] + report["residual_axis"]]
    fixed = report["fixed_axis"]
    corner = report["corner"][0]
    q_range = (min(p["n_eta"] for p in report["eta_axis"]), max(p["n_eta"] for p in report["eta_axis"]))
    r_range = (min(p["n_residual"] for p in report["residual_axis"]),
               max(p["n_residual"] for p in report["residual_axis"]))
    eta_p = report["eta_axis_n_fixed"]
    below = [p for p in fixed if schur_over_dense(p) < 1]
    first_below = below[0] if below else None
    last = fixed[-1]
    above_q = all(schur_over_dense(p) > 1 for p in report["eta_axis"])
    above_r = all(schur_over_dense(p) > 1 for p in report["residual_axis"])
    if first_below is not None and any(schur_over_dense(p) >= 1 for p in fixed if p["n_fixed"] > first_below["n_fixed"]):
        raise SystemExit("joint benchmark: MF Schur / dense is not below 1 from its first crossing on the p axis")
    lines = [
        "1. **Omega and residual rows and directions are free at the margin.** `joint/fixed` stays within",
        f"   {min(ratios):.2f}–{max(ratios):.2f} everywhere, including `m={widest_m}` and `r={widest_r}`. "
        "The added closed-form algebra is invisible next",
        "   to the jet solve.",
        f"2. **`p` is the only dimension that moves the crossover.** Along `q` ({q_range[0]}→{q_range[1]}) and "
        f"`r` ({r_range[0]}→{r_range[1]}) at `p={eta_p}`,",
        f"   the crossover stays pinned at {min(flat):.2f}–{max(flat):.2f}. The dense closure and the "
        "directional jet both grow with",
        f"   the eta width and the residual seeding in lockstep. Along `p` it climbs from "
        f"{fixed[0]['crossover_directions']:.2f} to {fixed[-1]['crossover_directions']:.2f}, the",
        "   same theta-degree-≤2-vs-≤1 separation RQ3 measured. The corner "
        f"(`p={corner['n_fixed']}` with `q={corner['n_eta']}, r={corner['n_residual']}`) keeps a",
        f"   {corner['crossover_directions']:.2f} crossover, so the `p`-driven advantage survives realistic "
        "nuisance dimensions but is diluted",
        "   by `q`.",
        "3. **Unlike RQ5's uncertainty case, this path never needs the dense closure.** RQ5 found the",
        "   Schur-complement composition \"always at least as expensive as the dense closure alone\", because",
        "   its nuisance blocks came *from* that closure. With `new_matrix_free`, that no longer transfers:",
    ]
    if first_below is None:
        lines.append("   - The last column of the `p` axis stays above 1 at every measured `p`.")
    else:
        lines += [
            f"   - The last column of the `p` axis falls below 1 from `p={first_below['n_fixed']}` "
            f"({schur_over_dense(first_below):.2f}) and reaches {schur_over_dense(last):.2f} at `p={last['n_fixed']}`.",
            f"     There, matrix-free fixed-effect Schur setup is {1 / schur_over_dense(last):.1f}x cheaper than "
            "the dense closure.",
        ]
    where = []
    if above_q and above_r:
        where.append(f"the whole `q` and `r` axes at `p={eta_p}`")
    if schur_over_dense(corner) > 1:
        where.append(f"the corner at {schur_over_dense(corner):.2f}")
    lines += [
        "   - It stays above 1 whenever `m + r` is large relative to the `p`-driven dense cost"
        + (": " + ", and ".join(where) + "." if where else "."),
        "   - For uncertainty, the matrix-free path therefore wins in the high-`p`, small-nuisance regime and",
        "     loses otherwise. The CG conditioning caveats from RQ5 still apply to the subsequent solves.",
    ]
    return "\n".join(lines)


def verdict(iterations):
    if iterations < 0:
        return "never (crossover below 2): dense"
    if iterations < 1:
        return "only a sub-1-iteration tCG: effectively dense"
    return f"up to ~{iterations:.1f} tCG iterations" if iterations < 5 else f"up to ~{iterations:.0f} tCG iterations"


def gate_block(report):
    rows = []
    for p in report["fixed_axis"] + report["corner"]:
        point = f"`p={p['n_fixed']}`" + ("" if p in report["fixed_axis"] else
                                         f", `q={p['n_eta']}`, `r={p['n_residual']}`")
        rows.append([point, f"{p['crossover_directions']:.2f}",
                     f"{p['rtr_tcg_iterations_before_dense_wins']:.2f}",
                     verdict(p["rtr_tcg_iterations_before_dense_wins"])])
    never = [p["n_fixed"] for p in report["fixed_axis"] if p["rtr_tcg_iterations_before_dense_wins"] < 0]
    summary = (
        f"On the `p` axis the matrix-free action never wins up to `p={max(never)}`, so "
        "`DenseHessianAction` should stay the default there."
        if never and never == [p["n_fixed"] for p in report["fixed_axis"]][: len(never)]
        else "The matrix-free action's winning range on the `p` axis is not a prefix cut; read the table."
    )
    return (
        table(["point", "crossover k", "tCG iterations before dense wins (`crossover k − 2`)", "matrix-free wins for"],
              ["---", "---:", "---:", "---"], rows)
        + "\n\n" + summary
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "laplace_joint_hessian_vector_spike"
    reports = layer / "reports"
    report = json.loads((reports / "laplace_joint_hessian_vector_benchmark.json").read_text())
    memory = json.loads((reports / "laplace_joint_hessian_vector_benchmark_memory.json").read_text())
    if report["memory_instrumented"] or not memory["memory_instrumented"]:
        raise SystemExit("laplace_joint_hessian_vector reports: wall-time and memory runs are swapped")
    for p in all_points(report):
        expected = (p["dense_closure_wall_time_us"] - p["operator_construction_wall_time_us"]) / p[
            "apply_joint_mixed_wall_time_us"]
        if abs(expected - p["crossover_directions"]) > 1e-9 * max(1.0, abs(expected)):
            raise SystemExit("joint benchmark: crossover_directions is not (dense - new) / apply_joint")
    render(
        layer / "README.md",
        {
            "header-finding": header_block(report),
            "pure-direction-cost": pure_direction_block(report),
            "setup": setup_block(report),
            "p-axis": axis_table(report["fixed_axis"]),
            "q-axis": axis_table(report["eta_axis"]),
            "r-axis": axis_table(report["residual_axis"]),
            "corner": axis_table(report["corner"]),
            "memory": memory_block(memory),
            "memory-note": memory_note_block(memory),
            "cost-analysis": cost_analysis_block(report),
            "gate-crossovers": gate_block(report),
        },
        args.check,
        "python3 validation/scripts/render_laplace_joint_hessian_vector_spike.py",
    )


if __name__ == "__main__":
    main()
