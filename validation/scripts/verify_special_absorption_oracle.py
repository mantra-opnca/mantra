#!/usr/bin/env python3
"""Validate K0KA/K0KA* predictions against an independent SciPy ODE solve."""

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


def oracle(times, linked, doses=None):
    """Independent SciPy ODE reference for K0KA / K0KA*.

    Parameters
    ----------
    times:
        Observation times to evaluate.
    linked:
        True for K0KA* (Ka derived from FK0 and TK0), False for K0KA
        (Ka fitted independently).
    doses:
        List of (dose_time, amount) pairs.  Defaults to the two-dose
        regression scenario [(0.0, 100.0), (10.0, 60.0)].
    """
    if doses is None:
        doses = [(0.0, 100.0), (10.0, 60.0)]
    cl, volume, fraction, duration, lag, bio = 1.4, 12.0, 0.65, 2.5, 0.6, 0.8
    elimination = cl / volume
    ka = fraction / ((1.0 - fraction) * duration) if linked else 0.45
    transitions = {dose_time + lag + duration: amount * bio * (1.0 - fraction)
                   for dose_time, amount in doses}
    boundaries = sorted(set([0.0, *times, *transitions.keys(),
                             *(dose_time + lag for dose_time, _ in doses)]))
    state = np.array([0.0, 0.0])  # central amount, combined first-order depot amount
    values = {}

    def rhs(time, y):
        zero_input = sum(
            amount * bio * fraction / duration
            for dose_time, amount in doses
            if dose_time + lag <= time < dose_time + lag + duration
        )
        return [-elimination * y[0] + ka * y[1] + zero_input, -ka * y[1]]

    previous = boundaries[0]
    if previous in transitions:
        state[1] += transitions[previous]
    if previous in times:
        values[previous] = state[0] / volume
    for boundary in boundaries[1:]:
        solution = solve_ivp(
            rhs,
            (previous, boundary),
            state,
            method="DOP853",
            rtol=2e-13,
            atol=2e-14,
            t_eval=[boundary],
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        state = solution.y[:, -1]
        if boundary in transitions:
            state[1] += transitions[boundary]
        if boundary in times:
            values[boundary] = state[0] / volume
        previous = boundary
    return [values[time] for time in times]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    report_dir = root / "validation" / "analytical" / "reports"
    asset_dir = root / "validation" / "analytical" / "assets"
    report_dir.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)

    # --- multi-dose regression (two doses: 100 mg t=0, 60 mg t=10) ---
    rows = []
    summaries = {}
    for name, linked in (("k0ka", False), ("k0ka_linked", True)):
        production_path = report_dir / f"{name}_predictions.json"
        production = json.loads(production_path.read_text())
        times = [row["time"] for row in production]
        reference = oracle(times, linked)
        errors = []
        for item, expected in zip(production, reference):
            error = abs(item["prediction"] - expected)
            errors.append(error)
            rows.append({
                "model": name,
                "time_h": item["time"],
                "production_mg_per_l": item["prediction"],
                "scipy_ode_mg_per_l": expected,
                "absolute_error": error,
            })
        maximum = float(max(errors))
        summaries[name] = {
            "observations": len(errors),
            "max_absolute_error": maximum,
            "tolerance": 5e-10,
            "passed": bool(maximum < 5e-10),
        }

    csv_path = report_dir / "special_absorption_oracle.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=rows[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    # --- single-dose Holford-profile validation (100 mg, t=0) ---
    single_dose = [(0.0, 100.0)]
    single_rows = []
    single_summaries = {}
    for name, linked in (("k0ka_single", False), ("k0ka_star_single", True)):
        production_path = report_dir / f"{name}_predictions.json"
        production = json.loads(production_path.read_text())
        times = [row["time"] for row in production]
        reference = oracle(times, linked, doses=single_dose)
        errors = []
        for item, expected in zip(production, reference):
            error = abs(item["prediction"] - expected)
            errors.append(error)
            single_rows.append({
                "model": name,
                "time_h": item["time"],
                "production_mg_per_l": item["prediction"],
                "scipy_ode_mg_per_l": expected,
                "absolute_error": error,
            })
        maximum = float(max(errors))
        single_summaries[name] = {
            "observations": len(errors),
            "max_absolute_error": maximum,
            "tolerance": 5e-10,
            "passed": bool(maximum < 5e-10),
        }

    all_summaries = {**summaries, **single_summaries}
    summary = {
        "schema_version": "mantra.validation.special-absorption/v1alpha1",
        "oracle": "scipy.integrate.solve_ivp/DOP853",
        "production_algorithm": "closed-form mammillary spectral convolution",
        "models": all_summaries,
        "passed": all(item["passed"] for item in all_summaries.values()),
    }
    (report_dir / "special_absorption_oracle.json").write_bytes(
        (json.dumps(summary, indent=2) + "\n").encode()
    )

    # --- figure 1: multi-dose regression (unchanged) ---
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for axis, (name, title) in zip(axes, (("k0ka", "K0KA"), ("k0ka_linked", "K0KA*"))):
        selected = [row for row in rows if row["model"] == name]
        axis.plot([row["time_h"] for row in selected],
                  [row["production_mg_per_l"] for row in selected], "o-", label="MANTRA")
        axis.plot([row["time_h"] for row in selected],
                  [row["scipy_ode_mg_per_l"] for row in selected], "x--", label="SciPy ODE")
        axis.set(title=f"{title} (two-dose regression)", xlabel="time (h)", ylabel="concentration (mg/L)")
        axis.grid(alpha=0.25)
    axes[0].legend()
    for suffix in ("svg", "png"):
        fig.savefig(asset_dir / f"special-absorption-oracle.{suffix}", dpi=180)
    svg_path = asset_dir / "special-absorption-oracle.svg"
    svg_path.write_bytes(
        ("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n").encode()
    )
    plt.close(fig)

    # --- figure 2: single-dose Holford profile (issue #102) ---
    # Shows the smooth single-peak shape: an analytical approximation to
    # Michaelis-Menten absorption from a depot.  Vertical markers indicate
    # the phase boundaries Tlag and Tlag+TK0.
    lag, tk0 = 0.6, 2.5
    fig2, ax2 = plt.subplots(figsize=(6, 4), constrained_layout=True)
    colors = {"k0ka_single": "tab:blue", "k0ka_star_single": "tab:red"}
    labels = {"k0ka_single": "K0KA (Ka = 0.45 h⁻¹)", "k0ka_star_single": "K0KA* (Ka* ≈ 0.743 h⁻¹)"}
    for name in ("k0ka_single", "k0ka_star_single"):
        selected = [row for row in single_rows if row["model"] == name]
        color = colors[name]
        ax2.plot([row["time_h"] for row in selected],
                 [row["production_mg_per_l"] for row in selected],
                 "o-", color=color, label=f"{labels[name]} — MANTRA")
        ax2.plot([row["time_h"] for row in selected],
                 [row["scipy_ode_mg_per_l"] for row in selected],
                 "x--", color=color, alpha=0.55, label=f"{labels[name]} — SciPy ODE")
    ax2.axvline(lag, color="gray", linestyle=":", linewidth=1.0, label=f"Tlag = {lag} h")
    ax2.axvline(lag + tk0, color="gray", linestyle="--", linewidth=1.0,
                label=f"Tlag + TK0 = {lag + tk0} h")
    ax2.set(title="K0KA single dose — Holford profile (issue #102)",
            xlabel="time (h)", ylabel="concentration (mg/L)")
    ax2.legend(fontsize=7.5)
    ax2.grid(alpha=0.25)
    for suffix in ("svg", "png"):
        fig2.savefig(asset_dir / f"special-absorption-holford.{suffix}", dpi=180)
    svg2_path = asset_dir / "special-absorption-holford.svg"
    svg2_path.write_bytes(
        ("\n".join(line.rstrip() for line in svg2_path.read_text().splitlines()) + "\n").encode()
    )
    plt.close(fig2)

    if not summary["passed"]:
        raise SystemExit("special absorption oracle tolerance exceeded")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

