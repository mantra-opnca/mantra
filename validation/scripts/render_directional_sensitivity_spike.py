#!/usr/bin/env python3
"""Render the measured numbers in `validation/directional_sensitivity_spike/README.md` from its
reports (issue #174): the oracle and finite-difference errors, the synthetic-chain oracle, the
single-direction benchmark (`just directional-sensitivity-spike`), and the dimension sweep, the
batched-k benchmark with its Newton-iteration decomposition and the stiffness/event-density grid
(`just directional-sensitivity-spike-round2`). `--check` writes nothing and fails when the page is
out of date.

    python3 validation/scripts/render_directional_sensitivity_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

LINEAR = "two_compartment_iv_bolus"
NONLINEAR = "one_compartment_iv_bolus_michaelis_menten"
FIXTURE_LABEL = {
    "two_compartment_iv_bolus": "`two_compartment_iv_bolus`",
    "one_compartment_iv_bolus_michaelis_menten": "`one_compartment_iv_bolus_michaelis_menten`",
    "tier6_mm_oral_sparse (calibration ladder)": "`tier6_mm_oral_sparse` (calibration ladder)",
}
CASE_LABEL = {
    "A (floor)": "A (structural floor, no decoys)",
    "B (n_fixed>n_states)": "B (`n_fixed > n_states`, 3 decoy fixed + 2 decoy eta)",
    "stiff": "stiff (FD cross-check)",
}
DECOMPOSITION_K = [1, 5, 8]


def sci(value, digits=1):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def is_basis(direction):
    return sorted(direction) == [0.0] * (len(direction) - 1) + [1.0]


def direction_counts(directions):
    basis = sum(1 for d in directions if is_basis(d))
    return basis, len(directions) - basis


def load(reports, name):
    return json.loads((reports / name).read_text())


def scaling_bullet(sweep):
    dims = sweep["dimension_axis_fixed_n_states"]
    first, last = dims[0], dims[-1]
    shrinks = last["wall_time_ratio"] < first["wall_time_ratio"]
    verb = "shrinks" if shrinks else "does not shrink"
    return "\n".join(
        [
            f"- **Scaling**: {'confirmed' if shrinks else 'not confirmed'} by an independent state-count × parameter-count sweep: the",
            f"  directional/dense wall-time ratio {verb} from {first['wall_time_ratio']:.2f} to "
            f"{last['wall_time_ratio']:.3f} as dimension grows from {first['dimension']} to {last['dimension']}.",
        ]
    )


def open_bullet(batched):
    decomposition = batched["decomposition"]
    return "\n".join(
        [
            "- **Open, out of scope for this spike, and not tracked by an open issue:** whether the plain-`bdf`",
            "  + block-diagonal-preconditioner construction the directional path uses is worth porting into the",
            f"  dense sensitivity path. About {decomposition['iteration_ratio']:.0f}x of the "
            f"{decomposition['batched_vs_dense_speedup']:.0f}x batched-vs-dense gap at matched width is",
            "  Newton-iteration count, a property of how the corrector is preconditioned, not of the directional",
            "  primitive's math.",
        ]
    )


def correctness_block(linear, nonlinear, fd, residual):
    lb, lm = direction_counts(linear["directions"])
    nb, nm = direction_counts(nonlinear["directions"])
    mm = {f["fixture"]: f for f in residual["fixtures"]}
    p, r = mm[NONLINEAR]["p"], mm[NONLINEAR]["r"]

    def pure_residual(direction):
        return any(direction[p : p + r]) and not any(direction[:p]) and not any(direction[p + r :])

    pure = [row for row in fd["rows"] if pure_residual(row["direction"])]
    other = [row for row in fd["rows"] if not pure_residual(row["direction"])]
    ob, om = direction_counts([row["direction"] for row in other])
    _, residual_mixed = direction_counts([row["direction"] for row in mm[NONLINEAR]["rows"]])
    rows = [
        [
            "`ode_directional_independent_oracle_validation`",
            f"`{LINEAR}` (linear, bolus dose)",
            "`mantra_reference::ode`'s closed-form matrix-exponential sensitivity, projected onto each direction",
            f"{lb} standard-basis + {lm} mixed",
            f"{sci(linear['directional_max_abs_error'])} abs (gate: 1e-5)",
        ],
        [
            "`ode_nonlinear_directional_independent_oracle_validation`",
            f"`{NONLINEAR}` (nonlinear RHS, bolus dose)",
            "`mantra_reference::nonlinear_ode`'s closed-form Lambert-W sensitivity, projected onto each direction",
            f"{nb} standard-basis + {nm} mixed",
            f"{sci(nonlinear['directional_max_abs_error'])} abs (gate: 1e-5)",
        ],
        [
            "`ode_directional_finite_difference_cross_check`",
            f"`{NONLINEAR}`",
            "central-FD re-solve of the plain value-only path at `theta +/- h*v` (no dual numbers, no diffsol "
            "`_sens`/`jac` at all), also perturbing `SIGMA_ADD` via `with_residual_log_coordinates`"
            f" (`h = {fd['step_h']:g}`)",
            f"{ob} standard-basis fixed/eta + {om} mixed + {len(pure)} pure-residual",
            f"prediction: {sci(fd['prediction_max_rel_error'])} rel (gate: 1e-4); likelihood (nll): "
            f"{sci(fd['nll_max_rel_error'])} rel (gate: 3e-3, see below); pure-residual direction: "
            + ", ".join(f"{sci(row['nll_rel_error'])} rel" for row in pure),
        ],
        [
            "`ode_directional_residual_coordinate_oracle_validation`",
            f"`{NONLINEAR}`, `{LINEAR}`",
            "`conditional_nll_joint_gradient_hessian`'s dense gradient dotted with the same direction",
            f"standard basis (isolating every residual slot) + {residual_mixed} mixed",
            f"{sci(mm[NONLINEAR]['max_rel_error'])} rel (MM fixture), {sci(mm[LINEAR]['max_rel_error'])} rel "
            "(two-compartment); gate 1e-4",
        ],
    ]
    return table(["Check", "Fixture", "Oracle", "Directions", "Max error"], ["---"] * 5, rows)


def fd_calibration_block(fd):
    eta = [row for row in fd["rows"] if row["eta_cross_check_rel_error"] is not None]
    if len(eta) != 1:
        raise SystemExit("one_compartment_michaelis_menten_directional_fd.json: expected one eta cross-check row")
    eta = eta[0]
    return "\n".join(
        [
            "**Calibration of the likelihood-level FD gate.** The FD cross-check's nll-level comparison",
            f"plateaus at a fixture-specific {sci(fd['nll_max_rel_error'])} relative gap against raw central FD "
            f"(`h = {fd['step_h']:g}`); the table below holds the gap at each step. This is **not**",
            f"specific to the new code: the pure-eta direction shows a {sci(eta['nll_rel_error'])} gap against the "
            "same raw FD while agreeing with the",
            "separately validated `conditional_nll_gradient_hessian` to "
            f"{sci(eta['eta_cross_check_rel_error'])} relative (asserted in the harness), so the",
            "validated path carries the same plateau. It is a property of this fixture/likelihood's curvature",
            "interacting with plain central differencing. The apples-to-apples cross-check against",
            "`conditional_nll_gradient_hessian` is the real correctness gate for the likelihood chain; the",
            "raw-FD bound is a looser sanity check on top of it.",
        ]
    )


def fd_step_sweep_block(fd):
    sweep = fd.get("nll_step_sweep")
    if not sweep:
        raise SystemExit(
            "one_compartment_michaelis_menten_directional_fd.json has no nll_step_sweep; rerun "
            "`cargo run --release -p mantra-engine --example ode_directional_finite_difference_cross_check`"
        )
    rows = [[f"{row['step_h']:g}", sci(row["nll_max_rel_error"])] for row in sweep]
    return table(["Step `h`", "Largest nll-level relative gap against raw central FD"], ["---:", "---:"], rows)


def synthetic_block(synthetic):
    rows = [
        [
            CASE_LABEL.get(case["label"], case["label"]),
            str(case["n_states"]),
            str(case["n_fixed"]),
            str(case["n_eta"]),
            sci(case["max_rel_error"]),
        ]
        for case in synthetic["cases"]
    ]
    return table(["Case", "n_states", "n_fixed", "n_eta", "Max rel. error"], ["---", "---:", "---:", "---:", "---:"], rows)


def single_direction_block(bench):
    results = bench["results"]
    intro = "\n".join(
        [
            f"`directional_sensitivity_benchmark`: wall time (mean over {bench['repeats_per_measurement']} repeated calls) and",
            "`mantra_engine::telemetry` counters for the dense sensitivity path",
            "(`simulate_subject_with_sensitivities`, diffsol-native `bdf_sens`) against a single (`k=1`)",
            "directional JVP, at three existing `generic_ode` fixtures' own joint dimensions:",
        ]
    )
    rows = [
        [
            FIXTURE_LABEL.get(item["fixture"], f"`{item['fixture']}`"),
            str(item["n_states"]),
            str(item["dimension"]),
            f"{item['dense']['mean_wall_time_us']:.1f}",
            f"{item['directional_k1']['mean_wall_time_us']:.1f}",
            f"**{item['wall_time_ratio']:.3f}**",
            f"{item['dense']['mean_augmented_state_width']:.0f}",
            f"{item['directional_k1']['mean_augmented_state_width']:.0f}",
            f"{item['dense']['mean_steps_per_solve']:.0f}",
            f"{item['directional_k1']['mean_steps_per_solve']:.0f}",
        ]
        for item in results
    ]
    header = [
        "Fixture",
        "n states",
        "dimension",
        "dense mean time (µs)",
        "directional (k=1) mean time (µs)",
        "ratio",
        "dense augmented width",
        "directional augmented width",
        "dense mean steps",
        "directional mean steps",
    ]
    speedups = [1 / item["wall_time_ratio"] for item in results]
    dims = [item["dimension"] for item in results]
    fewer = all(item["directional_k1"]["mean_steps_per_solve"] < item["dense"]["mean_steps_per_solve"] for item in results)
    faster = min(speedups) > 1
    after = "\n".join(
        [
            "A single direction is "
            + (f"**{min(speedups):.1f}-{max(speedups):.1f}x faster**" if faster else f"between {min(speedups):.1f}x and {max(speedups):.1f}x as fast")
            + " than materializing the full dense sensitivity matrix, even",
            f"at modest joint dimensions ({min(dims)}-{max(dims)}). The augmented state width shrinks as the architecture predicts",
            "(`n*(1+dimension)` for dense vs. `n*2` for `k=1`), and the smaller augmented Newton system also",
            ("converges in fewer steps at every fixture." if fewer else "converges in fewer steps at some fixtures, not all.")
            + " Each of these fixtures ties `n_states` and `dimension`",
            "together; the sweep below separates them. Plot: `assets/wall_time_ratio.svg`.",
        ]
    )
    return intro + "\n\n" + table(header, ["---"] + ["---:"] * 9, rows) + "\n\n" + after


def sweep_block(sweep):
    states = sweep["states_axis_fixed_dimension"]
    dims = sweep["dimension_axis_fixed_n_states"]
    ratios = [p["wall_time_ratio"] for p in states]
    first, last = dims[0], dims[-1]
    shrinks = last["wall_time_ratio"] < first["wall_time_ratio"]
    return "\n".join(
        [
            f"- **`n_states` {states[0]['n_states']}→{states[-1]['n_states']} at dimension fixed ({states[0]['dimension']})**: "
            f"the wall-time ratio stays within {min(ratios):.2f}-{max(ratios):.2f};",
            "  both paths' cost scales the same way with state count.",
            f"- **dimension {first['dimension']}→{last['dimension']} (`n_fixed` {first['n_fixed']}→{last['n_fixed']}) "
            f"at `n_states` fixed ({first['n_states']})**: the wall-time ratio "
            + ("**shrinks**" if shrinks else "does **not** shrink")
            + f" from {first['wall_time_ratio']:.2f}",
            f"  to {last['wall_time_ratio']:.3f} as dimension grows"
            + (
                ": directional cost scales with direction count, not parameter count,\n"
                "  while the dense path's `n*(1+dimension)` augmented width keeps growing."
                if shrinks
                else "."
            ),
        ]
    )


def batched_block(batched):
    points = batched["points"]
    ks = [p["k"] for p in points]
    decomposition = batched["decomposition"]
    return "\n".join(
        [
            f"`directional_sensitivity_batched_k_benchmark` sweeps every `k` in `{min(ks)}..={max(ks)}` (standard-basis",
            f"directions) at one `(n_states={batched['n_states']}, n_fixed={batched['n_fixed']}, n_eta={batched['n_eta']})` "
            "point, comparing one batched solve against",
            "`k` separate `k=1` solves, with the dense path as the `k = dimension` anchor. Batching's advantage",
            f"widens with `k` (speedup {points[0]['speedup']:.2f}x at `k={points[0]['k']}`, {points[-1]['speedup']:.2f}x at "
            f"`k={points[-1]['k']}`), as the augmented-state architecture predicts (one solve's cost grows slowly with",
            "augmented width; `k` separate solves pay the full per-solve fixed cost `k` times). At",
            f"`k = dimension`, batched directional also beats the dense path by {decomposition['batched_vs_dense_speedup']:.1f}x "
            "at the same augmented width.",
            "Plot: `assets/batched_k_scaling.svg`; full data:",
            "`reports/directional_sensitivity_batched_k_benchmark.json`.",
            "`verify_directional_sensitivity_batched_k_scaling.py` compares linear-fit slopes (the check that",
            "would fail if batching secretly re-solved the ODE `k` times internally instead of once).",
        ]
    )


def dip_block(batched):
    points = batched["points"]
    dips = [(prev, cur) for prev, cur in zip(points, points[1:]) if cur["speedup"] < prev["speedup"]]
    if not dips:
        return (
            "The speedup is non-decreasing in `k` across the sweep; the verification script's non-decreasing-"
            "speedup check carries a small tolerance for local dips, documented in the script."
        )
    described = ", ".join(
        f"`k={cur['k']}` ({cur['speedup']:.2f}x after {prev['speedup']:.2f}x; {cur['mean_steps_per_solve']:.0f} vs. "
        f"{prev['mean_steps_per_solve']:.0f} steps/solve)"
        for prev, cur in dips
    )
    return "\n".join(
        [
            f"The sweep shows small local dips in speedup at {len(dips)} `k` values, each with a step-count change",
            f"in the same report: {described}.",
            "That is a solver-adaptivity effect, not the \"batching secretly re-solves `k` times\" failure",
            "mode. The verification script's non-decreasing-speedup check carries a small tolerance for it,",
            "documented in the script.",
        ]
    )


def decomposition_block(batched, stiffness):
    points = {p["k"]: p for p in batched["points"]}
    dimension = batched["dimension"]
    anchor = batched["dense_anchor"]
    decomposition = batched["decomposition"]
    rows = []
    for k in DECOMPOSITION_K + [dimension]:
        p = points[k]
        rows.append(
            [
                f"{k} (= dimension)" if k == dimension else str(k),
                f"{p['mean_newton_iterations_per_step']:.3f}",
                f"{p['mean_steps_per_solve']:.0f}",
                f"{p['mean_directional_jac_closure_calls_per_solve']:.0f}",
            ]
        )
    rows.append(
        [
            "dense anchor",
            f"{anchor['mean_newton_iterations_per_step']:.3f}",
            f"{anchor['mean_steps_per_solve']:.0f}",
            f"{anchor['mean_native_sens_closure_calls_per_solve']:.0f} (native `sens` calls)",
        ]
    )
    iters = [p["mean_newton_iterations_per_step"] for p in batched["points"]]
    k1 = [p["directional_newton_iterations"] / p["directional_steps"] for p in stiffness["points"]]
    speedup = decomposition["batched_vs_dense_speedup"]
    iteration = decomposition["iteration_ratio"]
    overhead = decomposition["overhead_ratio"]
    prose = "\n".join(
        [
            f"The directional path's Newton iteration count is flat across every swept `k` ({min(iters):.2f}-{max(iters):.2f}",
            f"iter/step), consistent with the `k=1` stiffness/dosing measurement below ({min(k1):.2f}-{max(k1):.2f}) and with",
            "issues #112/#116's finding for the hand-rolled augmented solves generally. The dense path's native",
            f"`bdf_sens` corrector needs {anchor['mean_newton_iterations_per_step']:.1f} iter/step at the same dimension, an "
            f"**iteration_ratio of {iteration:.2f}x**. Decomposing the `k=dimension` batched-vs-dense wall-time speedup:",
            "",
            "```",
            f"batched_vs_dense_speedup = {speedup:.2f}x = iteration_ratio ({iteration:.2f}x) x overhead_ratio ({overhead:.2f}x)",
            "```",
            "",
            "**The gap is almost entirely Newton iteration count**, not a separate per-call closure-rebuild",
            f"overhead: the closure_call_ratio (dense's native `sens` closure called {decomposition['closure_call_ratio']:.1f}x more often per solve",
            "than directional's `jac` closure) does not become an independent multiplicative surcharge once the",
            f"iteration-count factor is removed. The residual overhead_ratio is small ({overhead:.2f}x), mostly",
            "attributable to more Newton iterations invoking each closure more often, not to the closures being",
            "individually more expensive per call. This is a measurement, not a correctness gate; it changes no",
            "production logic.",
        ]
    )
    table_text = table(
        ["k", "directional Newton iter/step", "directional steps/solve", "directional jac closure calls/solve"],
        ["---:"] * 4,
        rows,
    )
    return table_text + "\n\n" + prose


def stiffness_block(stiffness):
    points = stiffness["points"]
    dose_label = {"sparse": "sparse (1 dose)", "dense": "dense (20 doses)"}
    rows = [
        [
            "true" if p["stiff"] else "false",
            dose_label.get(p["dosing"], p["dosing"]),
            f"{p['dense_wall_time_us']:.0f}",
            f"{p['directional_k1_wall_time_us']:.0f}",
            f"{p['wall_time_ratio']:.3f}",
            str(p["dense_steps"]),
            str(p["directional_steps"]),
        ]
        for p in points
    ]
    ratios = [p["wall_time_ratio"] for p in points]
    holds = max(ratios) < 1
    return (
        table(
            ["stiff", "dosing", "dense (µs)", "directional k=1 (µs)", "ratio", "dense steps", "directional steps"],
            ["---", "---", "---:", "---:", "---:", "---:", "---:"],
            rows,
        )
        + "\n\n"
        + (
            f"The directional primitive's advantage holds across all {len(points)} cells ({min(ratios):.2f}-{max(ratios):.2f}): neither stiffness\n"
            "nor heavier dosing erodes it."
            if holds
            else f"The directional primitive's advantage does not hold in every cell ({min(ratios):.2f}-{max(ratios):.2f})."
        )
        + " Plot: `assets/stiffness_event_density_ratio.svg`."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "directional_sensitivity_spike"
    reports = layer / "reports"
    linear = load(reports, "two_compartment_iv_bolus_directional.json")
    nonlinear = load(reports, "one_compartment_michaelis_menten_directional.json")
    fd = load(reports, "one_compartment_michaelis_menten_directional_fd.json")
    residual = load(reports, "directional_sensitivity_residual_coordinate_oracle.json")
    synthetic = load(reports, "synthetic_chain_independent_oracle_validation.json")
    bench = load(reports, "directional_sensitivity_benchmark.json")
    sweep = load(reports, "directional_sensitivity_dimension_sweep.json")
    batched = load(reports, "directional_sensitivity_batched_k_benchmark.json")
    stiffness = load(reports, "directional_sensitivity_stiffness_event_density.json")
    render(
        layer / "README.md",
        {
            "decision-scaling": scaling_bullet(sweep),
            "decision-open": open_bullet(batched),
            "correctness": correctness_block(linear, nonlinear, fd, residual),
            "fd-calibration": fd_calibration_block(fd),
            "fd-step-sweep": fd_step_sweep_block(fd),
            "synthetic": synthetic_block(synthetic),
            "single-direction": single_direction_block(bench),
            "sweep": sweep_block(sweep),
            "batched": batched_block(batched),
            "dip": dip_block(batched),
            "decomposition": decomposition_block(batched, stiffness),
            "stiffness": stiffness_block(stiffness),
        },
        args.check,
        "python3 validation/scripts/render_directional_sensitivity_spike.py",
    )


if __name__ == "__main__":
    main()
