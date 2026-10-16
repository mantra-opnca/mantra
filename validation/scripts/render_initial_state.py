#!/usr/bin/env python3
"""Render the per-occasion baseline numbers of `validation/initial_state/README.md` from
`reports/iov_baseline_trajectory.json` and `reports/iov_baseline_oracle_comparison.json` (issue #174).
The error tables and the population-recovery block are owned by `verify_initial_state_error_tables.py`
and `verify_initial_state_fit_recovery.py`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_initial_state.py [ROOT] [--check]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def sci(value):
    return f"{value:.0e}".replace("e-0", "e-")


def baselines(trajectory):
    p, latent = trajectory["parameters"], trajectory["latent"]
    # latent layout: [eta_cl; (kappa_cl, kappa_a) for occasion 0, 1, 2]; the baseline is A0 exp(eta + kappa_A)
    return [p["A0"] * math.exp(latent[0] + latent[2 + 2 * occasion]) for occasion in range(3)]


def at(trajectory, time):
    index = trajectory["times"].index(time)
    return trajectory["amounts"]["analytical"][index]


def around(trajectory, event):
    before = max(t for t in trajectory["times"] if t < event)
    after = min(t for t in trajectory["times"] if t > event)
    return before, after


def intro_block(comparison):
    kernels = comparison["kernels"]
    return (
        "`just validation` runs `cargo run --example initial_state_occasion_baseline_evidence`, which\n"
        "simulates a subject with three dose-triggered occasions and a reset in each of the later two on a\n"
        "dense grid, on both kernels, and `validation/scripts/verify_initial_state_occasion_baseline.py`,\n"
        "which recomputes the trajectory from a closed form that shares no code with MANTRA and fails on\n"
        f"disagreement (analytical kernel to {sci(kernels['analytical']['tolerance_rel'])} relative, `generic_ode` to solver "
        f"tolerance, {sci(kernels['ode']['tolerance_rel'])}; measured {kernels['analytical']['max_rel_error_vs_oracle']:.1e} "
        f"and {kernels['ode']['max_rel_error_vs_oracle']:.1e}).\n"
        "The same script confirms the plausible wrong alternative (re-using the first occasion's baseline at\n"
        f"each reset) differs from the oracle by up to {100 * comparison['max_relative_separation_of_stale_baseline_alternative']:.0f}% "
        "after the first reset, so agreement is\n"
        "discriminating. Output: `reports/iov_baseline_trajectory.json`,\n"
        "`reports/iov_baseline_oracle_comparison.json`, `assets/iov-baseline-trajectory.{png,svg}`."
    )


def figure_block(trajectory):
    low, mid, high = baselines(trajectory)
    doses, resets = trajectory["dose_times"], trajectory["reset_times"]
    return (
        f"How to read the figure. Doses (at {', '.join(f'{d:g}' for d in doses[:-1])} and {doses[-1]:g} h) open the three "
        f"occasions and *add* {trajectory['parameters']['dose']:g} mg; resets (at {resets[0]:g} and {resets[1]:g} h) *set* the amount "
        "to the baseline of the occasion they fall in. The baseline is\n"
        "`A0 · exp(η + κ_A)` with a different κ_A per occasion, so the three baselines differ "
        f"({low:.0f}, {mid:.0f} and {high:.0f} mg for the latent vector in the report). Amounts in the table below are the "
        "report's own grid samples (the grid omits the event times themselves)."
    )


def events_block(trajectory):
    dose = trajectory["parameters"]["dose"]
    b0, b1, b2 = baselines(trajectory)
    d0, d1, d2 = trajectory["dose_times"]
    r1, r2 = trajectory["reset_times"]
    first = trajectory["times"][0]
    after_d1 = min(t for t in trajectory["times"] if t > d1)
    after_d2 = min(t for t in trajectory["times"] if t > d2)
    p1, q1 = around(trajectory, r1)
    p2, q2 = around(trajectory, r2)
    rows = [
        [f"{d0:g} h", f"dose of {dose:g} mg on top of occasion 0's baseline",
         f"starts at {b0 + dose:.1f} mg ({at(trajectory, first):.1f} mg at the first sample, t = {first:g} h)"],
        [f"{d1:g} h", f"dose of {dose:g} mg into an almost empty compartment",
         f"{at(trajectory, after_d1):.1f} mg at the first sample after it (t = {after_d1:g} h)"],
        [f"{r1:g} h", "**reset** to occasion 1's baseline",
         f"*upward* step from {at(trajectory, p1):.1f} mg (t = {p1:g} h) to {at(trajectory, q1):.1f} mg (t = {q1:g} h): it looks "
         f"like a dose but replaces the amount (occasion 1's baseline is {b1:.1f} mg)"],
        [f"{d2:g} h", f"dose of {dose:g} mg", f"{at(trajectory, after_d2):.1f} mg at the first sample after it (t = {after_d2:g} h)"],
        [f"{r2:g} h", "**reset** to occasion 2's baseline",
         f"*downward* step from {at(trajectory, p2):.1f} mg (t = {p2:g} h) to {at(trajectory, q2):.1f} mg (t = {q2:g} h), because "
         f"that occasion's baseline ({b2:.1f} mg) is lower"],
    ]
    return table(["Time", "Event", "Effect on the curve"], ["---", "---", "---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "initial_state"
    trajectory = json.loads((layer / "reports" / "iov_baseline_trajectory.json").read_text())
    comparison = json.loads((layer / "reports" / "iov_baseline_oracle_comparison.json").read_text())
    render(
        layer / "README.md",
        {
            "occasion-baseline-intro": intro_block(comparison),
            "occasion-baseline-figure": figure_block(trajectory),
            "occasion-baseline-events": events_block(trajectory),
        },
        args.check,
        "python3 validation/scripts/render_initial_state.py .",
    )


if __name__ == "__main__":
    main()
