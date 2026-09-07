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


def oracle(times, linked):
    cl, volume, fraction, duration, lag, bio = 1.4, 12.0, 0.65, 2.5, 0.6, 0.8
    elimination = cl / volume
    ka = fraction / ((1.0 - fraction) * duration) if linked else 0.45
    doses = [(0.0, 100.0), (10.0, 60.0)]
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
    summary = {
        "schema_version": "mantra.validation.special-absorption/v1alpha1",
        "oracle": "scipy.integrate.solve_ivp/DOP853",
        "production_algorithm": "closed-form mammillary spectral convolution",
        "models": summaries,
        "passed": all(item["passed"] for item in summaries.values()),
    }
    (report_dir / "special_absorption_oracle.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for axis, (name, title) in zip(axes, (("k0ka", "K0KA"), ("k0ka_linked", "K0KA*"))):
        selected = [row for row in rows if row["model"] == name]
        axis.plot([row["time_h"] for row in selected],
                  [row["production_mg_per_l"] for row in selected], "o-", label="MANTRA")
        axis.plot([row["time_h"] for row in selected],
                  [row["scipy_ode_mg_per_l"] for row in selected], "x--", label="SciPy ODE")
        axis.set(title=title, xlabel="time (h)", ylabel="concentration (mg/L)")
        axis.grid(alpha=0.25)
    axes[0].legend()
    for suffix in ("svg", "png"):
        fig.savefig(asset_dir / f"special-absorption-oracle.{suffix}", dpi=180)
    svg_path = asset_dir / "special-absorption-oracle.svg"
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n"
    )
    if not summary["passed"]:
        raise SystemExit("special absorption oracle tolerance exceeded")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
