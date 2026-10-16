#!/usr/bin/env python3
"""Render Study 1's tensor table and correctness check and Study 2's correctness gate, solve-cost
table and findings into `validation/logdet_chart_curvature_spike/README.md` from
`reports/logdet_chart_curvature_spike.json` and `reports/logdet_chart_seeded_solve_benchmark.json`,
with the rerun comparison read from the kept first run
`reports/logdet_chart_seeded_solve_benchmark_8527d5c3.json` (issue #174). `--check` writes nothing
and fails when the page is out of date.

    python3 validation/scripts/render_logdet_chart_curvature_spike.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

METHODS = ["bdf", "tsit45", "esdirk34", "rodas4"]
FIXTURES = ["wide_carrier", "mm_stiff"]
POINTS = ["truth", "perturbed"]
TENSORS = [
    ("order3_theta_degree1", "order-3 (theta-degree-1)"),
    ("order4_theta_degree2", "order-4 (theta-degree-2)"),
]
MINUS = "−"


def sci(value, digits=2):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def percent(value):
    text = f"{abs(value):.1f}%"
    if text == "0.0%":
        return "0.0%"
    return (MINUS if value < 0 else "+") + text


def span(values, digits=1, suffix=""):
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return f"{low}{suffix}" if low == high else f"{low}-{high}{suffix}"


def change(native, charted):
    return 100.0 * (charted - native) / native


# Study 1 ---------------------------------------------------------------------------------------


def ratios(spike, prefix, field="frobenius_norm"):
    return [
        point[f"{prefix}_baseline"][field] / point[f"{prefix}_affine"][field] for point in spike["points"]
    ]


def study1_table(spike):
    rows = []
    for point in spike["points"]:
        for prefix, label in TENSORS:
            base, affine = point[f"{prefix}_baseline"], point[f"{prefix}_affine"]
            rows.append(
                [
                    point["label"],
                    label,
                    f"{base['frobenius_norm']:.2f}",
                    f"{affine['frobenius_norm']:.2f}",
                    f"{base['frobenius_norm'] / affine['frobenius_norm']:.2f}x",
                    f"{base['max_abs']:.2f}",
                    f"{affine['max_abs']:.2f}",
                    f"{base['max_abs'] / affine['max_abs']:.2f}x",
                ]
            )
    return table(
        [
            "point",
            "tensor",
            "baseline Frobenius",
            "affine Frobenius",
            "ratio",
            "baseline max-abs",
            "affine max-abs",
            "ratio",
        ],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def study1_agreement(spike):
    points = {p["label"]: p for p in spike["points"]}
    return (
        f"Both points agree qualitatively (order-3 shrinks {span(ratios(spike, 'order3_theta_degree1'), suffix='x')}, "
        f"order-4 shrinks {span(ratios(spike, 'order4_theta_degree2'), suffix='x')} in Frobenius norm), "
        "although the perturbed point's `eta_hat` and curvature differ meaningfully from truth's "
        f"(`eta_hat` {points['perturbed']['eta_hat'][0]:.2f} at the perturbed point vs. "
        f"{points['truth']['eta_hat'][0]:.2f} at truth): not an artifact of one evaluation point."
    )


def study1_check(spike):
    check = spike["correctness_check"]
    return (
        f"**Correctness check:** central-FD value `{check['finite_difference_value']:.8f}`, pushforward "
        f"value `{check['pushforward_value']:.8f}`, absolute difference "
        f"`{sci(check['absolute_difference'])}` at `h={sci(check['finite_difference_step'], 0)}`, "
        "consistent with `O(h^2)` FD truncation error, not a transform bug."
    )


def negative_curvature(spike):
    points = {p["label"]: p for p in spike["points"]}
    indices = sorted({i for p in spike["points"] for i in p["negative_curvature_coordinates"]})
    if len(indices) != 1:
        raise SystemExit(f"expected one negative-curvature coordinate, report has {indices}")
    index = indices[0]
    every = all(p["negative_curvature_coordinates"] == [index] for p in spike["points"])
    where = "at both points" if every else "at one point"
    return (
        f"**Negative curvature (a finding, not a bug):** `SIGMA_ADD`'s diagonal curvature (index "
        f"{index}) is **negative** {where} (`{points['truth']['raw_diagonal_curvature'][index]:.2f}` at "
        f"truth, `{points['perturbed']['raw_diagonal_curvature'][index]:.2f}` at the perturbed point): "
        "the 0.5*logdet correction locally overwhelms `conditional_nll`'s own convexity in that "
        "direction. Rather than silently taking `1/sqrt(|curvature|)` (an arbitrary sign convention; "
        "AGENTS.md invariant 5's \"no silent ridge or pseudoinverse convention\" is applied here even "
        "though this is a spike), that coordinate is left unscaled (`scale_c = 1.0`) and flagged in "
        "the report's `negative_curvature_coordinates`. A diagonal-only construction cannot resolve "
        "it, and #146's text anticipates exactly this kind of gap needing a real decision."
    )


# Study 2 ---------------------------------------------------------------------------------------


def runs_by_key(bench):
    return {(r["fixture"], r["point"], r["chart"], r["method"]): r for r in bench["runs"]}


def error_kind(run):
    error = run["error"] or ""
    if "(" in error and ")" in error:
        return error.split("(", 1)[1].split(")", 1)[0]
    return "error"


def comparisons(bench):
    """One entry per (fixture, point, method), in the report's order."""
    runs = runs_by_key(bench)
    seen = []
    for run in bench["runs"]:
        key = (run["fixture"], run["point"], run["method"])
        if key not in seen:
            seen.append(key)
    out = []
    for fixture, point, method in seen:
        native = runs[(fixture, point, "native", method)]
        charted = runs[(fixture, point, "charted", method)]
        entry = {"fixture": fixture, "point": point, "method": method, "native": native, "charted": charted}
        if native["ok"] and charted["ok"]:
            entry["steps"] = (native["telemetry"]["steps"], charted["telemetry"]["steps"])
            entry["newton"] = (
                native["telemetry"]["newton_iterations"],
                charted["telemetry"]["newton_iterations"],
            )
            entry["wall"] = (native["wall_time_ms_median"], charted["wall_time_ms_median"])
            entry["dsteps"] = change(*entry["steps"])
            entry["dwall"] = change(*entry["wall"])
        out.append(entry)
    return out


def study2_table(bench):
    rows = []
    for c in comparisons(bench):
        if "steps" in c:
            rows.append(
                [
                    c["fixture"],
                    c["point"],
                    c["method"],
                    str(c["steps"][0]),
                    str(c["steps"][1]),
                    percent(c["dsteps"]),
                    f"{c['wall'][0]:.1f}",
                    f"{c['wall'][1]:.1f}",
                    percent(c["dwall"]),
                ]
            )
        else:
            failed = [chart for chart in ("native", "charted") if not c[chart]["ok"]]
            charts = "both charts" if len(failed) == 2 else f"the {failed[0]} chart"
            kinds = sorted({error_kind(c[chart]) for chart in failed})
            rows.append(
                [
                    c["fixture"],
                    c["point"],
                    c["method"],
                    "—",
                    "—",
                    "—",
                    f"**fails on {charts}** (`{'`, `'.join(kinds)}`)",
                    "—",
                    "—",
                ]
            )
    return table(
        [
            "fixture",
            "point",
            "method",
            "native steps",
            "charted steps",
            "Δsteps",
            "native ms",
            "charted ms",
            "Δwall",
        ],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def rerun_sensitivity(bench, first):
    now, then = runs_by_key(bench), runs_by_key(first)
    key = ("mm_stiff", "perturbed", "native", "bdf")
    rodas = ("mm_stiff", "perturbed", "native", "rodas4")
    bdf_then, bdf_now = then[key]["telemetry"]["steps"], now[key]["telemetry"]["steps"]
    rodas_then, rodas_now = then[rodas]["telemetry"]["steps"], now[rodas]["telemetry"]["steps"]
    rodas_text = (
        f"while `rodas4` stayed `{rodas_then}→{rodas_now}`, ruling out a wholesale build difference"
        if rodas_then == rodas_now
        else f"and `rodas4` moved `{rodas_then}→{rodas_now}` too"
    )
    wide = [
        (k, then[k]["telemetry"]["steps"], now[k]["telemetry"]["steps"])
        for k in then
        if k[0] == "wide_carrier" and then[k]["ok"] and k in now and now[k]["ok"]
    ]
    moved = [(k, a, b) for k, a, b in wide if a != b]
    if moved:
        largest = max(abs(change(a, b)) for _, a, b in moved)
        listed = ", ".join(f"{k[1]} {k[2]} `{k[3]}` `{a}→{b}`" for k, a, b in moved)
        wide_text = (
            f"`wide_carrier`'s random effect's conditional mode is far less sensitive: {len(wide) - len(moved)} "
            f"of its {len(wide)} step counts are the same in both runs, and the {len(moved)} that moved "
            f"({listed}) moved by at most {largest:.1f}%."
        )
        reproducible = f"`wide_carrier`'s as reproducible to about {math.ceil(largest)}%"
    else:
        wide_text = (
            f"`wide_carrier`'s random effect's conditional mode is insensitive to which valid `eta_hat` "
            f"the search finds: all {len(wide)} of its step counts are the same in both runs."
        )
        reproducible = "`wide_carrier`'s as reproducible"
    mm_then = change(
        then[key]["telemetry"]["steps"], then[("mm_stiff", "perturbed", "charted", "bdf")]["telemetry"]["steps"]
    )
    mm_now = change(bdf_now, now[("mm_stiff", "perturbed", "charted", "bdf")]["telemetry"]["steps"])
    return (
        "Every row above is the checked-in report's run (`27a0bafd`, after #150's search fix and "
        "#151's tolerance fix). `mm_stiff`'s exact step deltas depend on which valid `eta_hat` the "
        "`DampedNewton` search lands on: #150 changed that search's iteration trajectory "
        "(persistent Levenberg-Marquardt damping and a step-length trust radius, replacing "
        "per-call-fresh damping and a bare decrease-only line search), and the pre- and post-fix "
        "searches converge to scientifically equivalent `eta_hat` (matching "
        "`FisherScoring`/`TrustRegion` to search tolerance) but not to the same floating-point value. "
        "On a fixture with \"genuine local timescale separation\" (`generic_ode_solver_comparison.rs`'s "
        "description of `mm_stiff`), a tiny `eta_hat` difference shifts an adaptive integrator's step "
        f"count noticeably: `mm_stiff` perturbed `bdf` native steps moved `{bdf_then}→{bdf_now}` from "
        f"the first run (`8527d5c3`, before #150) to the checked-in one, {rodas_text}, and the chart's "
        f"`bdf` step change there went from {percent(mm_then)} to {percent(mm_now)}. {wide_text} Read "
        f"`mm_stiff`'s percentages as fixture-sensitive and {reproducible}."
    )


def gate_table(bench):
    rows = []
    for c in bench["correctness_checks"]:
        check = c["check"]
        rows.append(
            [
                c["fixture"],
                c["point"],
                sci(check["seeded_vs_post_hoc_rel_diff"]),
                sci(check["seeded_vs_finite_difference_abs_diff"]),
                sci(check["seeded_vs_finite_difference_rel_diff"]),
                "yes" if check["passed"] else "**no**",
            ]
        )
    passed = all(c["check"]["passed"] for c in bench["correctness_checks"])
    count = len(bench["correctness_checks"])
    lead = (
        f"All {count} `(fixture, point)` combinations pass both layers:"
        if passed
        else f"Not every one of the {count} `(fixture, point)` combinations passes:"
    )
    return lead + "\n\n" + table(
        [
            "fixture",
            "point",
            "seeded vs. post-hoc rel. diff",
            "seeded vs. FD abs. diff",
            "seeded vs. FD rel. diff",
            "passed",
        ],
        ["---", "---", "---:", "---:", "---:", "---"],
        rows,
    )


def gate_notes(bench):
    checks = bench["correctness_checks"]
    worst = max(checks, key=lambda c: c["check"]["seeded_vs_finite_difference_abs_diff"])
    others = [c for c in checks if c["fixture"] != worst["fixture"]]
    entry = worst["check"]["seeded_entry"]
    other_entries = [abs(c["check"]["seeded_entry"]) for c in others]
    orders = math.log10(abs(entry) / max(other_entries))
    other_rel = [c["check"]["seeded_vs_finite_difference_rel_diff"] for c in others]
    rel = worst["check"]["seeded_vs_finite_difference_rel_diff"]
    tighter = (
        f"is tighter than at every `{others[0]['fixture']}` point"
        if rel < min(other_rel)
        else f"is not tighter than at every `{others[0]['fixture']}` point"
    )
    return (
        f"`{worst['fixture']}` {worst['point']}'s raw entry is `{entry:.0f}`, about {orders:.0f} orders of "
        f"magnitude larger than `{others[0]['fixture']}`'s (`{span(other_entries, 0)}` in absolute value), "
        "which is why its absolute FD difference is the largest. Two facts show this is not a "
        "derivative defect: seeded and post-hoc (independently implemented: direct dual-number ODE "
        "seeding vs. post-hoc linear-algebra rescaling) agree to "
        f"`rel_diff={sci(worst['check']['seeded_vs_post_hoc_rel_diff'])}`, and the FD oracle's relative "
        f"accuracy there (`{sci(rel)}`) {tighter} "
        f"(`{'`, `'.join(sci(v) for v in other_rel)}`)."
    )


def bdf_steps(comps, fixture=None, point=None):
    return [
        c["dsteps"]
        for c in comps
        if c["method"] == "bdf" and "steps" in c and (fixture is None or c["fixture"] == fixture)
        and (point is None or c["point"] == point)
    ]


def reductions(comps, methods):
    return [
        -c["dsteps"] for c in comps if c["method"] in methods and "steps" in c and c["steps"][0] != c["steps"][1]
    ]


def decision_studies(spike, bench):
    comps = comparisons(bench)
    cut = reductions(comps, {"bdf", "esdirk34", "tsit45"})
    rodas = [c for c in comps if c["method"] == "rodas4" and "steps" in c]
    rodas_same = all(c["steps"][0] == c["steps"][1] for c in rodas)
    rodas_text = "leaves `rodas4`'s exactly unchanged" if rodas_same else "changes `rodas4`'s too"
    return (
        "- **Study 1 (tensor magnitude): positive.** A curvature-informed diagonal affine "
        "reparametrization shrinks the raw 3rd-order tensor "
        f"{span(ratios(spike, 'order3_theta_degree1'), suffix='x')} and the raw 4th-order tensor "
        f"{span(ratios(spike, 'order4_theta_degree2'), suffix='x')} (Frobenius norm) on `wide_carrier`, "
        "at two different evaluation points, verified against an independent finite-difference "
        "oracle. This clears #146's \"measurably smaller in some chart\" bar.\n"
        "- **Study 2 (solve cost): positive but modest and solver-dependent; no production "
        "chart-selection capability.** Seeding the chart into the augmented ODE cuts "
        f"`bdf`/`esdirk34`/`tsit45` step counts by {span(cut, suffix='%')} where it changes them and "
        f"{rodas_text}. Per #123's precedent (a complexity-reduction idea needs a clear benchmark "
        "payoff before promotion), this does not clear the bar."
    )


def findings(spike, bench):
    comps = comparisons(bench)
    wide_bdf = [-v for v in bdf_steps(comps, "wide_carrier")]
    mm_truth = [-v for v in bdf_steps(comps, "mm_stiff", "truth")]
    mm_pert = [-v for v in bdf_steps(comps, "mm_stiff", "perturbed")]
    bdf_all = [-v for v in bdf_steps(comps)]
    bdf_wall_same = all(
        math.copysign(1, c["dwall"]) == math.copysign(1, c["dsteps"])
        for c in comps
        if c["method"] == "bdf" and "steps" in c and c["dsteps"] != 0
    )
    any_effect = reductions(comps, set(METHODS))
    implicit = [
        100.0 * (c["newton"][0] - c["newton"][1]) / c["newton"][0]
        for c in comps
        if c["method"] in ("bdf", "esdirk34") and "newton" in c and c["newton"][0]
    ]
    one_direction = all(c["dsteps"] <= 0 for c in comps if "steps" in c)
    direction = (
        "Step counts (integers, not timings) never rise under the chart at any `(fixture, point)`: a "
        "genuine mechanism, not noise."
        if one_direction
        else "Step counts do not move in one direction at every `(fixture, point)`."
    )
    wall = "with wall time moving in the same direction" if bdf_wall_same else "though wall time does not always follow"
    rodas_parts = {}
    for c in comps:
        if c["method"] == "rodas4" and "steps" in c:
            rodas_parts.setdefault(c["fixture"], []).append(f"{c['steps'][0]}/{c['steps'][1]}")
    rodas_same = all(
        c["steps"][0] == c["steps"][1] for c in comps if c["method"] == "rodas4" and "steps" in c
    )
    wide_rodas = sorted(set(rodas_parts.get("wide_carrier", [])))
    rodas_text = (
        (f"{wide_rodas[0]} at both `wide_carrier` points" if len(wide_rodas) == 1 else " and ".join(wide_rodas) + " on `wide_carrier`")
        + ", "
        + " and ".join(rodas_parts.get("mm_stiff", []))
        + " on `mm_stiff`"
    )
    tsit_mm = [c for c in comps if c["method"] == "tsit45" and c["fixture"] == "mm_stiff"]
    tsit_fails = all(not c["native"]["ok"] and not c["charted"]["ok"] for c in tsit_mm)
    largest = max((c for c in comps if "steps" in c), key=lambda c: -c["dsteps"])
    neg = {(c["fixture"], c["point"]): c for c in bench["correctness_checks"]}
    mm_indices = sorted({i for (f, _), c in neg.items() if f == "mm_stiff" for i in c["negative_curvature_coordinates"]})
    mm_both = all(neg[("mm_stiff", p)]["negative_curvature_coordinates"] for p in POINTS)
    gate_passed = all(c["check"]["passed"] for c in bench["correctness_checks"])
    count = len(bench["correctness_checks"])
    lines = [
        f"1. **`bdf` (the production default) shows a real, consistent reduction**: "
        f"{span(wide_bdf, suffix='%')} fewer steps on `wide_carrier` at both points, "
        f"{span(mm_truth, suffix='%')} on `mm_stiff` truth and {span(mm_pert, suffix='%')} on `mm_stiff` "
        f"perturbed, {wall}. Across all methods, step-count reductions range "
        f"{span(any_effect, suffix='%')} wherever the chart has any effect. Newton iteration counts "
        f"drop by {span(implicit, suffix='%')} wherever BDF/ESDIRK34's implicit solves apply. {direction}",
        "2. **The effect is solver-dependent**: "
        + (
            f"`rodas4`'s step count is *exactly* unchanged ({rodas_text}): its step-size control "
            "appears insensitive to the augmented sensitivity block's magnitude, so a diagonal chart "
            "cannot help it."
            if rodas_same
            else f"`rodas4`'s step count changes ({rodas_text})."
        )
        + (
            " `tsit45` fails identically on `mm_stiff` regardless of chart (a pre-existing "
            "limitation, not a chart regression)."
            if tsit_fails
            else ""
        )
        + f" The largest reduction is `{largest['method']}`'s on `{largest['fixture']}` {largest['point']} "
        f"({percent(largest['dsteps'])}).",
        "3. **The effect is far smaller than the raw-tensor finding suggests**: Study 1 finds "
        f"{span(ratios(spike, 'order3_theta_degree1'), suffix='x')}/"
        f"{span(ratios(spike, 'order4_theta_degree2'), suffix='x')} raw tensor-norm shrinkage; the "
        f"solve-cost payoff for `bdf` is {span(bdf_all, suffix='%')} fewer steps, not a multiplicative "
        "win. Tensor-magnitude reduction is only loosely coupled to adaptive-step-size solver cost, "
        "plausibly because error control weighs the augmented state against absolute/relative "
        "tolerances, not raw magnitude alone.",
        "4. **The mechanism generalizes to genuine ODE stiffness** at the same modest, "
        "solver-dependent magnitude: both `mm_stiff` points show the same qualitative pattern as "
        "`wide_carrier` (`SIGMA_ADD`'s diagonal curvature again negative"
        + ("" if mm_both else " at one point")
        + f" and left unscaled, index {', '.join(str(i) for i in mm_indices)}, the sole residual "
        "coordinate).",
        (
            f"5. **The `chart_scale` seeding mechanism is validated** by both correctness layers at "
            f"all {count} combinations, independent of the benchmark's outcome."
            if gate_passed
            else "5. **The `chart_scale` seeding mechanism is not validated at every combination** "
            "(see the correctness gate)."
        ),
        f"6. **No production chart-selection capability.** `bdf` step reductions of "
        f"{span(bdf_all, suffix='%')}, with "
        + ("zero effect" if rodas_same else "an effect")
        + " on `rodas4`, do not clear #123's bar on their own. Whether the per-solve reduction "
        "compounds over a full population fit's outer/inner iterations is the question that could "
        "change this; a single-subject, single-solve benchmark cannot show it.",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "logdet_chart_curvature_spike"
    reports = layer / "reports"
    spike = json.loads((reports / "logdet_chart_curvature_spike.json").read_text())
    bench = json.loads((reports / "logdet_chart_seeded_solve_benchmark.json").read_text())
    first = json.loads((reports / "logdet_chart_seeded_solve_benchmark_8527d5c3.json").read_text())
    if bench["failures"]:
        raise SystemExit(f"{reports}: the benchmark report records failures {bench['failures']}")
    render(
        layer / "README.md",
        {
            "decision-studies": decision_studies(spike, bench),
            "negative-curvature": negative_curvature(spike),
            "study1-table": study1_table(spike),
            "study1-agreement": study1_agreement(spike),
            "study1-check": study1_check(spike),
            "gate-table": gate_table(bench),
            "gate-notes": gate_notes(bench),
            "study2-table": study2_table(bench),
            "rerun-sensitivity": rerun_sensitivity(bench, first),
            "findings": findings(spike, bench),
        },
        args.check,
        "python3 validation/scripts/render_logdet_chart_curvature_spike.py",
    )


if __name__ == "__main__":
    main()
