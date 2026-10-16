#!/usr/bin/env python3
"""Render the measured numbers in `validation/checkpointed_adjoint_spike/README.md` from its reports
(`just checkpointed-adjoint-spike`; issue #174): the oracle, finite-difference and composability
errors (`adjoint_gradient_oracle.json`, `adjoint_gradient_finite_difference.json`), the
multi-segment table (`adjoint_gradient_multisegment_oracle.json`) and the wall-time comparisons
(`checkpointed_adjoint_benchmark.json`). `--check` writes nothing and fails when the page is out of
date.

    python3 validation/scripts/render_checkpointed_adjoint_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

LINEAR = "two_compartment_iv_bolus"
NONLINEAR = "one_compartment_iv_bolus_michaelis_menten"
SHAPES = {
    "synthetic_chain_multibolus": "3 boluses, interleaved observations",
    "synthetic_chain_infusion": "`InfusionStart`/`InfusionStop` pair at `t=0`/`t=2`, observations during and after",
}


def sci(value, digits=1):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def ratio(value):
    return f"{value:.1f}x"


def by_fixture(report):
    return {item["fixture"]: item for item in report["fixtures"]}


def ms(us):
    return f"{us / 1000:.1f}ms"


def monotone_decreasing(values):
    return all(b < a for a, b in zip(values, values[1:]))


def decision_block(oracle, bench):
    states = bench["states_axis_fixed_dimension"]
    dims = bench["dimension_axis_fixed_n_states"]
    directional = [p["adjoint_vs_directional_ratio"] for p in states + dims]
    top = dims[-1]
    dense_win = top["dense_joint_wall_time_us"] / top["adjoint_wall_time_us"]
    shrinking = monotone_decreasing([p["adjoint_vs_directional_ratio"] for p in states]) and monotone_decreasing(
        [p["adjoint_vs_directional_ratio"] for p in dims]
    )
    loses_everywhere = min(directional) > 1
    fixtures = by_fixture(oracle)
    jvp = (
        f"- **Against #128's batched forward JVP**: the adjoint "
        + ("still loses in absolute wall time at every measured point" if loses_everywhere else "loses in absolute wall time at some measured points")
        + f",\n  {min(directional):.1f}-{max(directional):.1f}x"
        + (", with the gap shrinking as dimension grows." if shrinking else ".")
    )
    return "\n".join(
        [
            "- **Against the dense joint gradient/Hessian path** (the path production calls for a per-subject Newton step): the",
            f"  adjoint wins decisively as dimension grows, {dense_win:.0f}x at `n_fixed={top['n_fixed']}`.",
            jvp,
            "- **Composability with #128**: the adjoint gradient dotted with `v` agrees with",
            f"  `conditional_nll_directional_derivative` to {sci(fixtures[NONLINEAR]['max_composability_rel_error'])} / "
            f"{sci(fixtures[LINEAR]['max_composability_rel_error'])} rel.",
        ]
    )


def open_block(bench):
    directional = [
        p["adjoint_vs_directional_ratio"]
        for p in bench["states_axis_fixed_dimension"] + bench["dimension_axis_fixed_n_states"]
    ]
    return "\n".join(
        [
            f"- **Open, not tracked by an open issue:** whether the remaining {min(directional):.1f}-{max(directional):.1f}x gap against the batched JVP",
            "  is implementation overhead or intrinsic to a full backward diffsol solve; and whether",
            "  `rtol=1e-10`/`atol=1e-12` is necessary for a production adjoint path or a cheaper intermediate",
            "  tolerance suffices.",
        ]
    )


def correctness_block(oracle, fd):
    fixtures = by_fixture(oracle)
    rows = [
        [
            "`ode_adjoint_gradient_oracle_validation`",
            f"`{LINEAR}` (linear), `{NONLINEAR}` (nonlinear MM)",
            "`conditional_nll_joint_gradient_hessian`'s already-validated dense gradient, component by component (not just a dot product: the adjoint recovers the *whole* gradient in one solve)",
            f"{sci(fixtures[LINEAR]['max_rel_error'])} / {sci(fixtures[NONLINEAR]['max_rel_error'])} rel. (gate: 1e-4)",
        ],
        [
            "`ode_adjoint_finite_difference_cross_check`",
            f"`{NONLINEAR}`",
            "independent central-FD re-solve of the plain value-only `conditional_nll` path at `theta +/- h*e_k` for every standard-basis coordinate"
            f" (`h = {fd['step_h']:g}`)",
            f"{sci(fd['max_rel_error'])} rel. (gate: 3e-3, this fixture/likelihood's own measured FD plateau; see `ode_directional_finite_difference_cross_check.rs`'s module doc)",
        ],
    ]
    return table(["Check", "Fixtures", "Reference", "Max error"], ["---"] * 4, rows)


def composability_block(oracle):
    fixtures = by_fixture(oracle)
    return "\n".join(
        [
            "**Composability with #128**, folded into `ode_adjoint_gradient_oracle_validation`: for a battery",
            "of directions `v` (standard basis plus two mixed directions, in the joint",
            "`[fixed_log; residual_log; eta]` coordinate), the adjoint gradient dotted with `v` must agree with",
            "`conditional_nll_directional_derivative(.., &[v], ..)[0]`, the same directional derivative",
            "computed by opposite AD sweeps (forward JVP vs. reverse VJP). Measured "
            f"{sci(fixtures[NONLINEAR]['max_composability_rel_error'])} rel. (MM fixture)",
            f"and {sci(fixtures[LINEAR]['max_composability_rel_error'])} rel. (linear fixture), "
            + (
                "inside the 1e-4 gate."
                if oracle["overall_max_composability_rel_error"] < 1e-4
                else "**outside** the 1e-4 gate."
            ),
        ]
    )


def multisegment_block(multi):
    rows = [
        [
            f"`{item['fixture']}`",
            SHAPES.get(item["fixture"], ""),
            sci(item["max_rel_error"]),
            sci(item["max_composability_rel_error"]),
        ]
        for item in multi["fixtures"]
    ]
    inside = max(multi["overall_max_rel_error"], multi["overall_max_composability_rel_error"]) < 1e-4
    return (
        table(["Fixture", "Shape", "Max rel. error", "Max composability rel. error"], ["---"] * 4, rows)
        + "\n\n"
        + ("Both are inside the 1e-4 gate" if inside else "Not every fixture is inside the 1e-4 gate")
        + ", comparable to the single-segment fixtures."
    )


def axes_block(bench):
    states = bench["states_axis_fixed_dimension"]
    dims = bench["dimension_axis_fixed_n_states"]
    if len({p["n_fixed"] for p in states}) != 1 or len({p["n_states"] for p in dims}) != 1:
        raise SystemExit("checkpointed_adjoint_benchmark.json: an axis does not hold its other coordinate fixed")
    return "\n".join(
        [
            "Two independent axes, following #128's sweep shape: `n_states` "
            f"{states[0]['n_states']}-{states[-1]['n_states']} at fixed dimension",
            f"(`n_fixed={states[0]['n_fixed']}`, `n_eta=1`), and `n_fixed` {dims[0]['n_fixed']}-{dims[-1]['n_fixed']} "
            f"at fixed `n_states={dims[0]['n_states']}` (`REPEATS={bench['repeats_per_measurement']}`, lower than #128's",
            "benchmarks because the dense comparator's cost at the top of this range makes a larger repeat count",
            "prohibitively slow). Full numbers: `reports/checkpointed_adjoint_benchmark.json`.",
        ]
    )


def benchmark_block(bench):
    states = bench["states_axis_fixed_dimension"]
    dims = bench["dimension_axis_fixed_n_states"]
    directional = [p["adjoint_vs_directional_ratio"] for p in states + dims]
    loses_everywhere = min(directional) > 1
    shrinking = monotone_decreasing([p["adjoint_vs_directional_ratio"] for p in states]) and monotone_decreasing(
        [p["adjoint_vs_directional_ratio"] for p in dims]
    )
    first, top = dims[0], dims[-1]
    crossover = next((p for p in dims if p["adjoint_vs_dense_ratio"] < 1), None)
    jvp = (
        "- **Against the batched forward JVP, the adjoint "
        + ("loses in absolute wall time at every point**" if loses_everywhere else "loses in absolute wall time at some points**")
        + ", by\n  a factor that "
        + ("*shrinks*" if shrinking else "does not shrink monotonically")
        + f" as dimension grows (`n_fixed={states[0]['n_fixed']}`, `n_states={states[0]['n_states']}..{states[-1]['n_states']}`: "
        f"{ratio(states[0]['adjoint_vs_directional_ratio'])} down to {ratio(states[-1]['adjoint_vs_directional_ratio'])};\n"
        f"  `n_fixed={first['n_fixed']}..{top['n_fixed']}` at `n_states={first['n_states']}`: "
        f"{ratio(first['adjoint_vs_directional_ratio'])} down to {ratio(top['adjoint_vs_directional_ratio'])}). The remaining gap is consistent with real\n"
        "  structural cost: the adjoint pays for a full backward diffsol solve (its own Newton iterations,\n"
        "  its own checkpointed forward pass) on top of the O(n) probe cost per callback, where the batched\n"
        "  JVP is exactly one augmented forward solve."
    )
    dense = (
        "- **Against the dense joint gradient/Hessian path, the adjoint wins decisively** as dimension\n"
        f"  grows: at `n_fixed={first['n_fixed']}` (`n={first['n']}`) it is {first['adjoint_vs_dense_ratio']:.1f}x slower "
        f"({ms(first['adjoint_wall_time_us'])} vs. {ms(first['dense_joint_wall_time_us'])}); "
        + (
            f"by `n_fixed={crossover['n_fixed']}` (`n={crossover['n']}`) it is\n  faster ({crossover['adjoint_vs_dense_ratio']:.2f}x); "
            if crossover
            else "it is never faster on this axis; "
        )
        + f"at `n_fixed={top['n_fixed']}` (`n={top['n']}`) the dense path costs **{top['dense_joint_wall_time_us'] / 1e6:.1f} seconds** per call against\n"
        f"  the adjoint's **{ms(top['adjoint_wall_time_us'])}**, a {top['dense_joint_wall_time_us'] / top['adjoint_wall_time_us']:.0f}x win."
    )
    return jvp + "\n" + dense


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "checkpointed_adjoint_spike"
    reports = layer / "reports"
    oracle = json.loads((reports / "adjoint_gradient_oracle.json").read_text())
    fd = json.loads((reports / "adjoint_gradient_finite_difference.json").read_text())
    multi = json.loads((reports / "adjoint_gradient_multisegment_oracle.json").read_text())
    bench = json.loads((reports / "checkpointed_adjoint_benchmark.json").read_text())
    render(
        layer / "README.md",
        {
            "decision": decision_block(oracle, bench),
            "open": open_block(bench),
            "correctness": correctness_block(oracle, fd),
            "composability": composability_block(oracle),
            "multisegment": multisegment_block(multi),
            "axes": axes_block(bench),
            "benchmark": benchmark_block(bench),
        },
        args.check,
        "python3 validation/scripts/render_checkpointed_adjoint_spike.py",
    )


if __name__ == "__main__":
    main()
