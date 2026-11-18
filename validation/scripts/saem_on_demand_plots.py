#!/usr/bin/env python3
"""The figures of issue #54's on-demand studies, each drawn from its committed report.

    uv run python3 validation/scripts/saem_on_demand_plots.py . schedules   # assets/saem-schedules.png
    uv run python3 validation/scripts/saem_on_demand_plots.py . nlmixr2     # assets/saem-nlmixr2.png
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402


def short(name):
    return name.replace("omega_log_cholesky", "omega")


def schedules(layer):
    study = json.loads((layer / "reports" / "schedules.json").read_text())["study"]
    style.use()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    # Every seed's distance from the quadrature fit, by schedule and step exponent.
    labels = []
    for position, cell in enumerate(study["cells"]):
        distances = sorted(run["rms_from_agq_in_standard_errors"] for run in cell["runs"])
        colour = style.SERIES[[1.0, 0.7, 0.55].index(cell["step_exponent"])]
        offsets = [position + 0.5 * (k / (len(distances) - 1) - 0.5) for k in range(len(distances))]
        left.plot(offsets, distances, "o", color=colour, markersize=3.5, alpha=0.85)
        left.plot([position - 0.3, position + 0.3], [sum(distances) / len(distances)] * 2, color=colour, linewidth=1.6)
        labels.append("\n".join([f"{cell['chains']} chains",
                                 f"{cell['burn_in_iterations']}+{cell['accumulation_iterations']}",
                                 f"$k^{{-{cell['step_exponent']:g}}}$"]))
    left.set_xticks(range(len(labels)))
    left.set_xticklabels(labels, fontsize=7)
    left.set_ylabel("distance from the AGQ fit (rms, standard errors)")
    left.set_title(f"every seed ({len(study['seeds'])} per schedule); bar: mean", fontsize=10)
    left.set_ylim(bottom=0.0)
    # The burn-in's iterates of one coordinate, about the quadrature fit's value.
    target = study["agq_estimate"][0]
    error = study["laplace_standard_errors"][0]
    for k, wander in enumerate(study["burn_in_wander"]):
        values = wander["trace"]["values"]
        right.plot(range(len(values)), [(value - target) / error for value in values], color=style.SERIES[k],
                   linewidth=0.9, label=f"{wander['chains']} chains per subject")
    right.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    right.set_xlabel("burn-in iteration (step size one)")
    right.set_ylabel(f"{short(study['burn_in_wander'][0]['trace']['parameter'])} minus the AGQ fit (standard errors)")
    right.set_title("the burn-in wanders about the estimate", fontsize=10)
    right.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(layer / "assets" / "saem-schedules.png", dpi=130)
    plt.close(fig)


def nlmixr2(layer):
    report = json.loads((layer / "reports" / "nlmixr2.json").read_text())
    style.use()
    names = [short(name) for name in report["parameters"]]
    errors = report["laplace_standard_errors"]
    reference = report["mantra"]["agq_7"]
    fig, axis = plt.subplots(1, 1, figsize=(7.5, 4.0))
    ys = list(range(len(names)))
    axis.axvspan(-1, 1, color=style.GRID_COLOR, alpha=0.6, label="one standard error")
    axis.axvline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    for k, fit in enumerate(report["nlmixr2"]["fits"]):
        axis.plot(fit["minus_agq_in_standard_errors"], [y + 0.18 for y in ys], "^", color=style.SERIES[2],
                  markersize=4.5, alpha=0.9, label="nlmixr2 SAEM (five seeds)" if k == 0 else None)

    def scaled(chart):
        return [(value - target) / error for value, target, error in zip(chart, reference, errors)]
    axis.plot(scaled(report["mantra"]["laplace"]), [y - 0.18 for y in ys], "s", color=style.SERIES[1], markersize=5,
              label="MANTRA LaplaceContinuous fit")
    axis.plot(scaled(report["mantra"]["saem"]), ys, "o", color=style.SERIES[0], markersize=5, label="MANTRA SAEM (one seed)")
    axis.set_yticks(ys)
    axis.set_yticklabels(names, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("estimate minus MANTRA's AGQ fit (Laplace standard errors)")
    axis.set_title("the same rows, the same start", fontsize=10)
    axis.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(layer / "assets" / "saem-nlmixr2.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    layer = root / "validation" / "saem"
    (layer / "assets").mkdir(parents=True, exist_ok=True)
    {"schedules": schedules, "nlmixr2": nlmixr2}[sys.argv[2]](layer)
