#!/usr/bin/env python3
"""Evidence for the SAEM reference stage and the Louis information (issue #54).

`python3 validation/scripts/saem_evidence.py .` runs the release example `saem_evidence` (the
conditional sampler against exact Gaussian posteriors, the stage against the exact
maximum-likelihood estimate and against Laplace and adaptive Gauss-Hermite fits, the Louis
information against the exact observed information and against the Laplace and adaptive
Gauss-Hermite observed Hessians, the importance-sampling evaluation against the exact and
quadrature marginal likelihoods), which writes `validation/saem/reports/evidence.json`, then draws
the figure. The README's tables are rendered from the report by `render_saem.py`.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/saem"
REP, ASSETS = DIR / "reports", DIR / "assets"


def short(name):
    return name.replace("omega_log_cholesky", "omega")


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ROOT / "target/release/examples/saem_evidence")], cwd=ROOT, check=True)
    report = json.loads((REP / "evidence.json").read_text())
    style.use()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    (sampler, trace_axis, nonlinear), (centering, skewed_axis, importance) = axes

    # 1. The sampler: one subject's draws against its exact conditional density.
    histogram = report["sampler"]["histogram"]
    counts = histogram["counts"]
    width = (histogram["high"] - histogram["low"]) / len(counts)
    centres = [histogram["low"] + (k + 0.5) * width for k in range(len(counts))]
    density = [count / (histogram["draws"] * width) for count in counts]
    sampler.bar(centres, density, width=width, color=style.SERIES[0], alpha=0.55, label="chain draws")
    mean, spread = histogram["exact_mean"], histogram["exact_standard_deviation"]
    xs = [histogram["low"] + (histogram["high"] - histogram["low"]) * k / 200 for k in range(201)]
    sampler.plot(xs, [math.exp(-0.5 * ((x - mean) / spread) ** 2) / (spread * math.sqrt(2 * math.pi)) for x in xs],
                 color=style.SERIES[1], linewidth=1.4, label="exact conditional density")
    sampler.set_xlabel(f"{histogram['effect']} of subject {histogram['subject']}")
    sampler.set_ylabel("density")
    sampler.set_title("sampler against the exact posterior", fontsize=10)
    sampler.legend(frameon=False, fontsize=7, loc="upper left")

    # 2. The stage's trace on the linear-Gaussian model: each coordinate's distance from the exact
    # estimate, by iteration.
    trace = report["saem_linear_gaussian"]["trace"]
    exact = trace["exact"]
    for k, name in enumerate(trace["parameters"]):
        ys = [max(abs(row[k] - exact[k]), 1e-6) for row in trace["coordinates"]]
        trace_axis.plot(range(len(ys)), ys, color=style.SERIES[k % len(style.SERIES)], linewidth=1.0,
                        linestyle="-" if k < len(style.SERIES) else "--", label=short(name))
    trace_axis.axvline(trace["burn_in_iterations"], color=style.TEXT_MUTED, linewidth=0.8, linestyle=":")
    trace_axis.set_yscale("log")
    trace_axis.set_xlabel("iteration (dotted: averaging begins)")
    trace_axis.set_ylabel("distance from the exact estimate (chart units)")
    trace_axis.set_title("SAEM trace, linear-Gaussian model", fontsize=10)
    trace_axis.legend(frameon=False, fontsize=6, ncol=3, loc="lower left")

    # 3. The nonlinear model: the stage and the Laplace fit against the quadrature fit, coordinate
    # by coordinate, in the Laplace fit's standard errors.
    shown = report["saem_nonlinear"][0]["shown"]
    rows = shown["parameters"]
    ys = range(len(rows))
    nonlinear.axvspan(-1, 1, color=style.GRID_COLOR, alpha=0.6, label="one standard error")
    nonlinear.axvline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    nonlinear.plot([-row["agq_minus_laplace_in_standard_errors"] for row in rows], list(ys), "s",
                   color=style.SERIES[1], markersize=5, label="Laplace fit")
    nonlinear.plot([row["saem_minus_agq_in_standard_errors"] for row in rows], list(ys), "o",
                   color=style.SERIES[0], markersize=5, label=f"SAEM (seed {shown['seed']})")
    nonlinear.set_yticks(list(ys))
    nonlinear.set_yticklabels([short(row["parameter"]) for row in rows], fontsize=7)
    nonlinear.invert_yaxis()
    nonlinear.set_xlim(-1.6, 1.6)
    nonlinear.set_xlabel("estimate minus the AGQ fit (standard errors)")
    nonlinear.set_title("nonlinear model: estimates", fontsize=10)
    nonlinear.legend(frameon=False, fontsize=7, loc="lower right")

    # 4. What the latent centering buys, on the centred coordinates (the others are the same
    # estimate either way).
    louis = report["louis"]["linear_gaussian"]
    kept = [index for index, row in enumerate(louis["with_centering"]) if row["parameter"] in louis["centered"]]
    names = [louis["with_centering"][index]["parameter"] for index in kept]
    xs = range(len(names))
    for offset, key, colour, label in ((-0.12, "with_centering", style.SERIES[0], "individual parameter held"),
                                       (0.12, "without_centering", style.SERIES[1], "random effect held")):
        rows = [louis[key][index] for index in kept]
        centering.errorbar([x + offset for x in xs], [row["information"] / row["exact"] for row in rows],
                           yerr=[2 * row["standard_error"] / abs(row["exact"]) for row in rows], fmt="o",
                           color=colour, markersize=4, capsize=3, label=label)
    centering.axhline(1.0, color=style.TEXT_MUTED, linewidth=0.8)
    centering.set_xticks(list(xs))
    centering.set_xticklabels(names, fontsize=8)
    centering.set_xlim(-0.6, len(names) - 0.4)
    centering.set_ylabel("Louis / exact, diagonal (bars: 2 standard errors)")
    centering.set_title("Louis information: the latent variable", fontsize=10)
    centering.legend(frameon=False, fontsize=8)

    # 5. Where the conditional distributions are skewed: each informed diagonal entry against the
    # quadrature Hessian's.
    skewed = report["louis"]["nonlinear"][-1]
    rows = [row for row in skewed["diagonal"] if row["parameter"] not in skewed["uninformed"]]
    xs = range(len(rows))
    skewed_axis.plot([x - 0.15 for x in xs], [row["laplace"] / row["agq_15"] for row in rows], "s",
                     color=style.SERIES[1], markersize=5, label="Laplace observed Hessian")
    skewed_axis.errorbar([x + 0.15 for x in xs], [row["louis"] / row["agq_15"] for row in rows],
                         yerr=[2 * row["louis_standard_error"] / row["agq_15"] for row in rows], fmt="o",
                         color=style.SERIES[0], markersize=4, capsize=3, label="Louis (bars: 2 standard errors)")
    skewed_axis.axhline(1.0, color=style.TEXT_MUTED, linewidth=0.8)
    skewed_axis.set_yscale("log")
    skewed_axis.set_xticks(list(xs))
    skewed_axis.set_xticklabels([short(row["parameter"]) for row in rows], rotation=30, ha="right", fontsize=7)
    skewed_axis.set_ylabel("diagonal entry / AGQ (15 nodes)")
    skewed_axis.set_title("skewed data: information", fontsize=10)
    skewed_axis.legend(frameon=False, fontsize=8)

    # 6. The nonlinear model: each subject's marginal term against the quadrature's.
    case = report["importance"]["nonlinear"][0]
    subjects = case["by_subject"]
    xs = range(len(subjects))
    importance.plot([x - 0.15 for x in xs], [row["laplace_minus_agq"] for row in subjects], "s",
                    color=style.SERIES[1], markersize=5, label="Laplace term")
    importance.errorbar([x + 0.15 for x in xs], [row["importance_minus_agq"] for row in subjects],
                        yerr=[2 * row["standard_error"] for row in subjects], fmt="o", color=style.SERIES[0],
                        markersize=4, capsize=3, label="importance sampling (2 standard errors)")
    importance.axhline(0.0, color=style.TEXT_MUTED, linewidth=0.8)
    importance.set_xticks(list(xs)[::4])
    importance.set_xticklabels([row["subject"] for row in subjects][::4], fontsize=7)
    importance.set_xlabel("subject")
    importance.set_ylabel("subject term minus AGQ (15 nodes), nats")
    importance.set_title("nonlinear model: marginal likelihood", fontsize=10)
    importance.legend(frameon=False, fontsize=7, loc="upper right")

    fig.tight_layout()
    fig.savefig(ASSETS / "saem.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
