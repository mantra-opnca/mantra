#!/usr/bin/env python3
"""Regenerates every measured number in validation/parallel/README.md and
validation/large_scale/README.md from the checked-in reports (issue #17, stage 0).

Both READMEs used to carry hand-pasted tables, and drifted: they quoted a 24.72 s single-thread
closure long after the report measured 1.76 s. Each measured table or sentence now lives between
`<!-- generated:NAME:begin -->` and `<!-- generated:NAME:end -->` markers and is rewritten here, so
prose outside the markers states method and meaning only. A marker missing from a README is an
error, not a silent skip.

Reads validation/parallel/reports/parallel_scaling_report.json,
validation/parallel/reports/parallel_verification_summary.json and, for the large-scale cohort
summary, validation/large_scale/reports/sparse_multidose_study.binding-report.json (issue #174).
Usage: render_parallel_readmes.py [ROOT] [--check]
`--check` writes nothing and fails if either README is not what the reports render to.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_parallel_scaling as verifier  # noqa: E402

MIB = 1024 * 1024

OPTIMIZER_METRIC = {
    "natural-gradient": "Block-diagonal Fisher FIM and observed curvature",
    "fisher": "Dense REML expected FIM across all blocks",
    "bfgs": "Dense quasi-Newton (Powell damped)",
    "lbfgs": "Limited-memory BFGS (m = 10, Powell damped)",
    "rbfgs": "Riemannian BFGS (isometric vector transport)",
    "rtr": "Riemannian trust region (Steihaug-Toint tCG), dense `HessianAction`",
    "rtr-matrix-free": "Riemannian trust region, matrix-free `ImplicitAdjoint` `RtrHessianAction` (issue #152)",
    "rtr-conditional-gauss-newton": "Riemannian trust region with the opt-in conditional Gauss-Newton fixed-effect metric block (issue #190)",
    "euclidean": "Unconditioned steepest descent",
    "joint-simultaneous": "Simultaneous joint `(theta, eta_1..N)` Newton step in a block-Jacobi metric (issue #21, opt-in)",
    "joint-simultaneous-non-centered": "The same step with the random effects carried as `w`, `eta = B(theta) w` (issue #282, `--latent-coordinates non-centered`)",
    "rtr-saddle-audit": "One saddle audit of the cohort at the start, declared converged (issue #286, `--saddle-policy audit --saddle-metric unit-reference`): the observed Hessian and its stationary reference, cold evaluations",
    "rtr-conventional-trust-region": "One `rtr` iteration under the declared conventional (Coleman-Li) trust-region step (issue #413, `--trust-region-step conventional`), every coordinate in a box of one chart unit about the start: the dense Hessian and the two-dimensional subproblem",
    "gage-generation": "One generation of the `gage` population search (issue #306, 28 candidates in a box of one chart unit about the start, unpolished): cold marginal evaluations over `Axis::Candidate`",
    "cma-es-generation": "One generation of the `cma-es` population search (issue #306, 28 candidates in the same box, unpolished): cold marginal evaluations over `Axis::Candidate`",
    "multistart-starts": "Sobol' multistart (issue #306): the package start and 27 Sobol' points in the same box scored cold over `Axis::Candidate`, then one `rtr` iteration from the best",
}


def cell(text):
    """A table cell: a literal pipe would end the cell."""
    return str(text).replace("|", "\\|")


def table(header, alignment, rows):
    lines = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "|".join(alignment) + "|"]
    for row in rows:
        if len(row) != len(header):
            raise SystemExit(f"table row has {len(row)} cells for {len(header)} columns: {row}")
        lines.append("| " + " | ".join(cell(c) for c in row) + " |")
    return "\n".join(lines)


def replace_block(text, name, body, path):
    begin, end = f"<!-- generated:{name}:begin -->", f"<!-- generated:{name}:end -->"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise SystemExit(f"{path}: expected exactly one `{name}` generated block")
    head, rest = text.split(begin, 1)
    return f"{head}{begin}\n{body}\n{end}{rest.split(end, 1)[1]}"


def parallel_blocks(report, verification):
    sweep = report["scaling_sweep"]
    optimizers = report["optimizer_scaling"]
    amdahl = verification["amdahl_fit"]
    report_fit = verification["closure_report_amdahl_fit"]
    bound = verification["amdahl_serial_time_bound_s"]
    first, last = sweep[0], sweep[-1]
    widest = last["threads"]
    speedups = [o["parallel_speedup"] for o in optimizers]
    all_bitwise = all(row["closure_bitwise_agreement"] and row["objective_diff_from_single_thread"] == 0.0
                      for row in sweep) and all(o["bitwise_agreement"] for o in optimizers)

    headline = "\n".join([
        f"- **Strong scaling.** A least-squares fit of the measured median closure times to Amdahl's "
        f"model gives a serial time of {amdahl['serial_time_s']:.3f} s (bound {bound:.3f} s) and a "
        f"parallel fraction $p = {amdahl['parallel_fraction']:.4f}$ (reported, not gated). "
        f"The exact closure runs {last['closure_speedup']:.2f}x faster on "
        f"{widest} threads than on one ({last['closure_efficiency_pct']:.1f}% efficiency) and the "
        f"population evaluation {last['evaluation_speedup']:.2f}x.",
        f"- **Optimizers.** One outer step of each of the {len(optimizers)} population optimizer "
        f"configurations is {min(speedups):.2f}x to {max(speedups):.2f}x faster on {widest} threads "
        f"than on one, and the serial time those two timings imply is within its bound in every "
        f"row.",
        f"- **Bitwise agreement.** Objective, gradient, observed Hessian and every optimizer's "
        f"objective are {'identical' if all_bitwise else 'NOT identical'} to the one-thread result "
        f"at every thread count.",
    ])

    sweep_table = table(
        ["Threads", "Evaluation (s)", "Speed-up", "Efficiency", "Closure (s)", "Speed-up",
         "Efficiency", "Closure with its report (s)", "Objective difference from one thread",
         "Closure bitwise"],
        [":---:"] * 10,
        [[row["threads"], f"{row['evaluation_time_s']:.3f}", f"{row['evaluation_speedup']:.2f}x",
          f"{row['evaluation_efficiency_pct']:.1f}%", f"{row['closure_time_s']:.3f}",
          f"{row['closure_speedup']:.2f}x", f"{row['closure_efficiency_pct']:.1f}%",
          f"{row['closure_report_time_s']:.3f}",
          f"{row['objective_diff_from_single_thread']:.1e}",
          "yes" if row["closure_bitwise_agreement"] else "NO"] for row in sweep])
    sweep_block = "\n".join([
        sweep_table,
        "",
        f"Each time is the median of {report['method']['timing_repetitions']} runs; the raw samples "
        f"are in the report. The fit $T(n) = T_{{serial}} + T_{{parallel}}/n$ to the closure medians "
        f"gives $T_{{serial}} = {amdahl['serial_time_s']:.3f}$ s, "
        f"$T_{{parallel}} = {amdahl['parallel_time_s']:.3f}$ s, "
        f"$p = {amdahl['parallel_fraction']:.4f}$ and $R^2 = {amdahl['r_squared']:.4f}$. "
        f"The same fit to the closure with its report gives "
        f"$T_{{serial}} = {report_fit['serial_time_s']:.3f}$ s and "
        f"$p = {report_fit['parallel_fraction']:.4f}$: its "
        f"{first['closure_report_record_entries']:,} record entries are built on the calling thread.",
    ])

    memory = "\n".join([
        f"The allocator-instrumented one-thread pass measured "
        f"**{first['evaluation_memory']['peak_incremental_bytes'] / MIB:.2f} MiB** incremental peak "
        f"live Rust heap for the population evaluation and "
        f"**{first['closure_memory']['peak_incremental_bytes'] / MIB:.2f} MiB** for the exact closure "
        f"(**{first['closure_report_memory']['peak_incremental_bytes'] / MIB:.2f} MiB** with its report).",
    ]) if "evaluation_memory" in first else "No memory pass is recorded in this report."

    def optimizer_row(o):
        check = verifier.optimizer_check(o)
        bound = check["maximum_serial_time_s"]
        return [f"`{o['optimizer']}`", OPTIMIZER_METRIC.get(o["optimizer"], ""),
                f"{o['parallel_wall_clock_s']:.3f}", f"{o['single_core_wall_clock_s']:.3f}",
                f"{o['parallel_speedup']:.2f}x", f"{check['implied_serial_time_s']:.3f}",
                "none recorded" if bound is None else f"{bound:.3f}",
                "bitwise identical" if o["bitwise_agreement"] else "DIFFERS"]

    optimizer_table = table(
        ["Optimizer", "Metric or preconditioner", f"{widest} threads (s)", "One thread (s)",
         "Speed-up", "Serial time implied (s)", "Its bound (s)", "Objective vs one thread"],
        [":---", ":---", ":---:", ":---:", ":---:", ":---:", ":---:", ":---:"],
        [optimizer_row(o) for o in optimizers])

    agreement = table(
        ["Quantity", "Largest absolute difference from one thread, over every thread count"],
        [":---", ":---:"],
        [["Population objective",
          f"{max(row['objective_diff_from_single_thread'] for row in sweep):.1e}"],
         ["Closure gradient",
          f"{max(row['closure_gradient_max_abs_diff_from_single_thread'] for row in sweep):.1e}"],
         ["Closure observed Hessian",
          f"{max(row['closure_hessian_max_abs_diff_from_single_thread'] for row in sweep):.1e}"],
         ["Objective after one optimizer step, all optimizers",
          f"{max(o['objective_absolute_diff'] for o in optimizers):.1e}"]])

    cohort = report["cohort"]
    hardware = report["hardware"]
    designs = ", ".join(
        f"{d['subjects']} {d['name']} ({d['protocol'][0].lower() + d['protocol'][1:]})"
        for d in cohort["designs"])
    cohort_block = "\n".join([
        f"- **Cohort**: {cohort['total_subjects']} subjects, {cohort['duration_days']} days "
        f"({cohort['duration_hours']:,} h) of daily dosing ({cohort['dosing']}), "
        f"{cohort['total_records']:,} total events.",
        f"- **Pooled Designs**: {designs}.",
        f"- **Random Effects**: Correlated clearance and volume IIV "
        f"($\\rho_{{\\text{{Pearson}}}} = {cohort['correlation_cl_v_pearson_r']}$, "
        f"$\\text{{Cov}}(\\eta_{{CL}}, \\eta_V) = {cohort['covariance_cl_v']}$).",
        f"- **Hardware**: {hardware['available_cores']} logical cores "
        f"({hardware['architecture']}, {hardware['os']}); the benchmark ran on "
        f"{hardware['benchmark_threads']} threads.",
    ])

    return {"headline": headline, "cohort": cohort_block, "sweep": sweep_block, "memory": memory,
            "optimizers": optimizer_table, "agreement": agreement}


STUDY_DESCRIPTION = {
    "Study 1": "Rich Phase 1/2a pharmacokinetic characterization",
    "Study 2": "Moderate clinical Phase 2b outpatient monitoring",
    "Study 3": "Real-world / Phase 3 sparse observational sampling",
}
# The truth the cohort was simulated from (a design input; the report holds only their covariance
# and correlation, which are checked against it).
OMEGA_CL, OMEGA_V = 0.30, 0.20


def large_scale_blocks(report, binding):
    regimes = report["robustness_regimes"]
    first = report["scaling_sweep"][0]
    cohort = report["cohort"]
    state = binding["state_counts"]
    total = cohort["total_subjects"]
    if abs(cohort["covariance_cl_v"] / (OMEGA_CL * OMEGA_V) - cohort["correlation_cl_v_pearson_r"]) > 1e-12:
        raise SystemExit("the cohort's covariance and correlation no longer agree with its omegas")
    if (binding["source_record_count"] != binding["canonical_record_count"]
            or binding["canonical_record_count"] != cohort["total_records"]
            or state["dose"] + state["observed"] != cohort["total_records"]):
        raise SystemExit("the binding report no longer maps every source row to one canonical record")
    design = table(
        ["Study", "Subjects", "Dose Levels", "Sampling Protocol", "Description"],
        [":---", ":---:", ":---:", ":---", ":---"],
        [[f"**{d['name']}**", d["subjects"], ", ".join(f"{x:g}" for x in d["dose_levels"]) + " mg",
          d["protocol"], STUDY_DESCRIPTION[d["name"]]] for d in cohort["designs"]])
    cohort_block = "\n".join([
        f"- **Total Subjects**: {total}",
        f"- **Total Dosing Events**: {state['dose']:,} ({cohort['dosing']} over "
        f"{cohort['duration_hours']:,} h)",
        f"- **Total Observation Events**: {state['observed']:,} (rich + trough + opportunistic)",
        f"- **Total Canonical Event Records**: **{binding['canonical_record_count']:,}**",
        f"- **Binding Fidelity**: "
        f"{100 * binding['canonical_record_count'] / binding['source_record_count']:.0f}% "
        f"({binding['source_record_count']:,} CSV rows map 1:1 to canonical event records, binding "
        f"status `{binding['status']}`, validated via `mantra bind-data`)",
    ])
    pearson = "\n".join([
        "- **Pearson Correlation**:",
        "  $$r = \\frac{\\operatorname{Cov}(\\eta_{CL}, \\eta_V)}{\\omega_{CL} \\omega_V} = "
        f"\\frac{{{cohort['covariance_cl_v']}}}{{{OMEGA_CL:.2f} \\times {OMEGA_V:.2f}}} = "
        f"\\mathbf{{{cohort['correlation_cl_v_pearson_r']:.3f}}}$$",
    ])
    failure_rows = []
    diagnostics = []
    for r in regimes:
        notes = r["boundary_diagnostics"]
        counts = r.get("population_evaluation_counts")
        if counts is None:
            raise SystemExit(
                f"regime {r['regime']} has no population_evaluation_counts; rerun "
                "`just validation-large-scale` (large_scale_sparse_multidose_validation example)")
        if counts["total_subjects"] != total:
            raise SystemExit(f"regime {r['regime']} evaluated {counts['total_subjects']} of {total} subjects")
        failure_rows.append([f"**`{r['regime']}`**", counts["total_subjects"], counts["evaluated_subjects"],
                             counts["failed_subjects"], counts["unconverged_modes"],
                             f"{r['objective_reduction']:,.2f}", len(notes)])
        for note in notes:
            diagnostics.append(f"`{r['regime']}`: {note.split(' (')[0]}")
    failures = "\n".join([
        table(["Regime", "Subjects in the objective's denominator", "Evaluated subjects",
               "Failed subjects", "Unconverged conditional modes", "Raw $\\Delta \\text{NLL}$",
               "Boundary diagnostics at the fitted point"],
              [":---"] + [":---:"] * 6, failure_rows),
        "",
        "#### Key Observations:",
        f"1. **All {total} subjects stay in every regime's objective denominator**, so the "
        "documented NLL reduction is on the complete population; the evaluated, failed and "
        "unconverged counts are the fitted point's own population evaluation. What the fitted "
        "points' reports name is the boundary diagnostics column: "
        + ("; ".join(diagnostics) if diagnostics else "none") + ". None of these is silently "
        "converted into an exclusion.",
        "2. Each regime runs the same two-iteration budget, so the final objectives are trajectory "
        "snapshots, not optima.",
    ])
    cohort_blocks = {"design": design, "cohort": cohort_block, "pearson": pearson,
                     "failures": failures}
    trajectories = table(
        ["Regime", "Initial NLL", "Final NLL", "Reduction", "Iterations", "CL (truth 1.0)",
         "V (truth 10.0)", "Ka (truth 0.8)", f"Wall clock at {report['hardware']['benchmark_threads']} threads (s)"],
        [":---"] + [":---:"] * 8,
        [[f"`{r['regime']}`", f"{r['initial_objective']:.2f}", f"{r['final_objective']:.2f}",
          f"{r['objective_reduction']:.2f}", r["iterations_count"],
          f"{r['final_parameters']['CL']:.3f}", f"{r['final_parameters']['V']:.2f}",
          f"{r['final_parameters']['Ka']:.3f}", f"{r['wall_clock_s']:.2f}"] for r in regimes])
    memory = (
        f"A separate allocator-instrumented single-thread pass measured incremental peak live Rust "
        f"heap of **{first['evaluation_memory']['peak_incremental_bytes'] / MIB:.2f} MiB** for "
        f"population evaluation and "
        f"**{first['closure_memory']['peak_incremental_bytes'] / MIB:.2f} MiB** for the exact full "
        f"`LaplaceContinuous` gradient/observed-Hessian closure "
        f"(**{first['closure_report_memory']['peak_incremental_bytes'] / MIB:.2f} MiB** when its "
        f"report, with one entry per source record, is asked for)."
    ) if "evaluation_memory" in first else "No memory pass is recorded in this report."
    return {"trajectories": trajectories, "memory": memory, **cohort_blocks}


def main():
    arguments = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv[1:]
    root = Path(arguments[0] if arguments else ".").resolve()
    report = json.loads((root / "validation/parallel/reports/parallel_scaling_report.json").read_text())
    verification = json.loads(
        (root / "validation/parallel/reports/parallel_verification_summary.json").read_text())

    binding = json.loads(
        (root / "validation/large_scale/reports/sparse_multidose_study.binding-report.json").read_text())

    stale = []
    for relative, blocks in (
        ("validation/parallel/README.md", parallel_blocks(report, verification)),
        ("validation/large_scale/README.md", large_scale_blocks(report, binding)),
    ):
        path = root / relative
        text = original = path.read_text()
        for name, body in blocks.items():
            text = replace_block(text, name, body, relative)
        if text != original:
            if check:
                stale.append(relative)
            else:
                path.write_bytes(text.encode())
                print(f"rendered {relative}")
    if stale:
        raise SystemExit("stale against the reports (run render_parallel_readmes.py): " + ", ".join(stale))


if __name__ == "__main__":
    main()
