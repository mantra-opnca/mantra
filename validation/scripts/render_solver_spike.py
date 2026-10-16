#!/usr/bin/env python3
"""Render the measured results of `validation/solver-spike/README.md` from its checked-in reports
(`reports/diffsol_*.json`, `reports/pharmsol_*.json`, `reports/diffsol_summary.json`; issue #174):
the fixture count, the per-fixture tolerance-sweep tables and what they say about convergence, the
failure probes, the bolus capability demonstrations and the pharmsol comparison. `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_solver_spike.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

ANALYTICAL = [
    ("one_compartment_iv_bolus", ""),
    ("one_compartment_infusion_with_stop", ""),
    ("one_compartment_oral", ""),
    ("one_compartment_oral_singular", " (Ka≈k)"),
    ("repeated_dosing_steady_state", " (8 doses)"),
    ("two_compartment_iv_bolus", ""),
    ("two_compartment_oral", ""),
    ("two_compartment_mass_conservation", ""),
    ("state_reset", ""),
    ("simultaneous_inputs", ""),
]
STRESS = [
    ("stiff_linear_turnover", " (1e5 eigenvalue ratio)"),
    ("two_compartment_scale_small", " (CL×1e-3)"),
    ("two_compartment_scale_nominal", ""),
    ("two_compartment_scale_large", " (CL×1e3)"),
    ("short_infusion_closely_spaced_events", " (1e-3h infusion + 1e-6h-later dose)"),
    ("long_followup_near_zero", " (300h, ~30 half-lives)"),
    ("observation_adjacent_to_dose", " (t_dose ± 1e-9h)"),
    ("time_varying_covariate_discontinuity", ""),
]
PROBES = ["failure_probe_impossible_tolerance", "failure_probe_degenerate_parameter"]
PHARMSOL = ["one_compartment_iv_bolus", "one_compartment_oral", "two_compartment_iv_bolus",
            "one_compartment_infusion_with_stop", "stiff_linear_turnover"]


def sci(value, digits=2):
    if value == 0:
        return "0"
    if abs(value) >= 1:
        return f"{value:.1f}"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def tol(value):
    return f"1e{int(round(math.log10(value)))}"


class Reports:
    def __init__(self, layer):
        self.dir = layer / "reports"
        self.summary = json.loads((self.dir / "diffsol_summary.json").read_text())

    def diffsol(self, fixture):
        return json.loads((self.dir / f"diffsol_{fixture}.json").read_text())

    def pharmsol(self, fixture):
        return json.loads((self.dir / f"pharmsol_{fixture}.json").read_text())


def errors(report):
    return [g["state_max_abs_error"] for g in report["tolerance_grid"]]


def count_block(reports):
    fixtures = [entry["fixture"] for entry in reports.summary]
    probes = sum(1 for f in fixtures if f.startswith("failure_probe"))
    return (f"{len(fixtures)} concrete fixture instances ({probes} of them failure probes; "
            "`reports/diffsol_summary.json`) cover the spec's 14 §7.5 bullets:")


def sweep_table(reports, fixtures):
    rows = []
    for fixture, note in fixtures:
        errs = errors(reports.diffsol(fixture))
        rows.append([f"`{fixture}`{note}", sci(errs[0]), sci(errs[-1])])
    return rows


def convergence_reading(reports, fixtures):
    """What the sweep says over these fixtures: the range of the loosest and tightest errors, and
    where the error rose as the tolerance tightened."""
    loose, tight, rises = [], [], []
    for fixture, _ in fixtures:
        errs = errors(reports.diffsol(fixture))
        loose.append(errs[0])
        tight.append(errs[-1])
        worst = max((b / a for a, b in zip(errs, errs[1:]) if b > a), default=None)
        if worst is not None:
            rises.append((fixture, worst))
    text = (f"The loosest tolerance's errors run from {sci(min(loose))} to {sci(max(loose))} and the tightest's from "
            f"{sci(min(tight))} to {sci(max(tight))}; every fixture's tightest error is "
            f"{math.floor(min(math.log10(a / b) for a, b in zip(loose, tight)))} or more orders of magnitude below its "
            "loosest. ")
    if rises:
        worst_fixture, worst_rise = max(rises, key=lambda r: r[1])
        text += (f"The error is not monotone in the tolerance on {len(rises)} of the {len(fixtures)}: it rises at one or "
                 f"more steps of the sweep, by at most {worst_rise:.1f}x (`{worst_fixture}`), before falling again.")
    else:
        text += "On every fixture the error falls monotonically as the tolerance tightens."
    return text


def analytical_block(reports):
    grid = reports.diffsol(ANALYTICAL[0][0])["tolerance_grid"]
    head = (f"All values are **max-abs-error vs. the independent oracle**, at the loosest (`rtol=atol={tol(grid[0]['rtol'])}`) "
            f"and tightest (`{tol(grid[-1]['rtol'])}`) points of the {len(grid)}-point tolerance sweep.")
    body = table(["fixture", f"worst (rtol={tol(grid[0]['rtol'])})", f"best (rtol={tol(grid[-1]['rtol'])})"],
                 ["---", "---:", "---:"], sweep_table(reports, ANALYTICAL))
    return f"{head}\n\n{body}\n\n{convergence_reading(reports, ANALYTICAL)}"


def stress_block(reports):
    body = table(["fixture", "worst", "best"], ["---", "---:", "---:"], sweep_table(reports, STRESS))
    return f"{body}\n\n{convergence_reading(reports, STRESS)}"


def probes_block(reports):
    rows = []
    for fixture in PROBES:
        probe = reports.diffsol(fixture)["failure_probe"]
        rows.append([f"`{fixture}`", f"`{probe['signal']}`", probe["detail"]])
    return table(["probe", "signal", "detail"], ["---", "---", "---"], rows)


def capability_block(reports):
    bolus = reports.diffsol("one_compartment_iv_bolus")
    root = bolus["native_root_finding"]
    adjoint = bolus["adjoint_vs_forward_vs_finite_difference"]
    reformat = bolus["reformat_invariance"]
    a, f, d = (adjoint[k]["CL"] for k in ("adjoint_gradient", "forward_chain_rule_gradient", "finite_difference_gradient"))
    worst = max(abs(adjoint["adjoint_gradient"][p] - adjoint[k][p]) / abs(adjoint[k][p])
                for p in adjoint["adjoint_gradient"] for k in ("forward_chain_rule_gradient", "finite_difference_gradient"))
    figures = math.floor(-math.log10(worst))
    return "\n".join([
        "- **Native event/root-finding**: `diffsol::OdeBuilder::root(...)` detected",
        "  the central-compartment amount crossing 50% of the dose at",
        f"  `t = {root['diffsol_root_time']!r}` vs. the oracle's exact",
        f"  `t* = ln(Dose/threshold)/k = {root['oracle_root_time']!r}` — abs. error `{sci(root['abs_error'], 1)}`.",
        "- **Adjoint vs. forward-chain-rule vs. finite difference**: for",
        "  `J = Σ(pred_i - target_i)²` against a fixed synthetic target, the adjoint",
        f"  agrees with the other two to {figures} significant figures over every parameter (largest",
        f"  relative difference {sci(worst, 1)}; see `assets/bolus-adjoint-vs-forward-vs-fd.png` and",
        "  `reports/diffsol_one_compartment_iv_bolus.json`'s",
        "  `adjoint_vs_forward_vs_finite_difference` field, e.g. `dJ/dCL`:",
        f"  adjoint `{a:.3f}`, forward-chain-rule `{f:.3f}`, finite-difference",
        f"  `{d:.3f}`).",
        "- **Reformat invariance**: splitting the single bolus segment at its midpoint into two",
        f"  abutting segments with a no-op boundary changes the prediction by `{sci(reformat['max_abs_diff'], 1)}`.",
    ])


def pharmsol_block(reports):
    rows, matched = [], []
    for fixture in PHARMSOL:
        report = reports.pharmsol(fixture)
        method = report["method"].split(" ")[0]
        if report.get("tolerance_sweep_applicable"):
            grid = report["tolerance_grid"]
            cell = f"{sci(grid[0]['state_max_abs_error'], 1)} → {sci(grid[-1]['state_max_abs_error'], 1)} across tolerance sweep"
            diffsol = {g["rtol"]: g["state_max_abs_error"] for g in reports.diffsol(fixture)["tolerance_grid"]}
            for g in grid:
                if g["rtol"] in diffsol:
                    matched.append((fixture, g["rtol"], g["state_max_abs_error"], diffsol[g["rtol"]]))
            method = f"`{method}` (diffsol-backed)"
        else:
            rel = report["state_max_rel_error"]
            cell = f"{sci(report['state_max_abs_error'], 1)} (relative {sci(rel, 1) if rel < 1 else f'{rel:.1f}'})"
            method = f"`{method}` (closed-form, no ODE solve)"
        rows.append([f"`{fixture}`", method, cell])
    body = table(["fixture", "method", "state max-abs-error"], ["---", "---", "---:"], rows)
    closed = [(f, reports.pharmsol(f)) for f in PHARMSOL if not reports.pharmsol(f).get("tolerance_sweep_applicable")]
    exact = [f for f, r in closed if r["state_max_rel_error"] < 1e-14]
    off = [(f, r) for f, r in closed if r["state_max_rel_error"] >= 1e-14]
    text = []
    if exact:
        text.append(f"pharmsol's `analytical!`-macro runs on {' and '.join(f'`{f}`' for f in exact)} match the oracle to machine "
                    "precision, as expected — they evaluate the *same closed forms* the oracle does, not an ODE solve.")
    for fixture, report in off:
        ratio = 1 + report["state_max_rel_error"]
        volume = report["parameters"].get("V")
        why = (f" — a prediction {ratio:.0f} times the oracle's, the fixture's `V`, so the deleted harness most likely "
               "compared an amount with a concentration" if volume and abs(ratio - volume) < 1e-6 * volume else "")
        text.append(f"On `{fixture}` the checked-in pharmsol report is **not** at machine precision: its largest relative "
                    f"error is {report['state_max_rel_error']:.1f}{why}. That row is not evidence of pharmsol's "
                    "accuracy, and the harness that wrote it no longer exists to rerun.")
    better = all(p <= d for _, _, p, d in matched)
    text.append(f"At the {len(matched)} tolerances both candidates swept on the `ode!` fixtures, pharmsol's error is "
                + ("at or below diffsol's raw output at every one" if better else
                   f"below diffsol's at {sum(p <= d for _, _, p, d in matched)} of them")
                + " (see `assets/diffsol-vs-pharmsol-convergence.png`).")
    return body + "\n\n" + "\n\n".join(text)


def versions_block(reports):
    diffsol = reports.diffsol("one_compartment_iv_bolus")["candidate_version"]
    pharmsol = reports.pharmsol("one_compartment_iv_bolus")["candidate_version"]
    return (f"`diffsol` {diffsol} is **MIT** licensed. `pharmsol` {pharmsol} is **GPL-3.0**\n"
            "(confirmed via its own `Cargo.toml`'s `license = \"GPL-3.0\"` and its\n"
            "`LICENSE` file). MANTRA is Apache-2.0 (`Cargo.toml`, `LICENSE`).")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "solver-spike"
    reports = Reports(layer)
    render(
        layer / "README.md",
        {
            "fixture-count": count_block(reports),
            "versions": versions_block(reports),
            "analytical": analytical_block(reports),
            "stress": stress_block(reports),
            "failure-probes": probes_block(reports),
            "capabilities": capability_block(reports),
            "pharmsol": pharmsol_block(reports),
        },
        args.check,
        "python3 validation/scripts/render_solver_spike.py",
    )


if __name__ == "__main__":
    main()
