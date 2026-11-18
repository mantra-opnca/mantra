#!/usr/bin/env python3
"""Evidence for the SAEM reference stage and the Louis information (issue #54).

`python3 validation/scripts/saem_evidence.py .` runs the release example `saem_evidence` (the
conditional sampler against exact Gaussian posteriors, the stage against the exact
maximum-likelihood estimate and against Laplace and adaptive Gauss-Hermite fits, the Louis
information against the exact observed information and against the Laplace and adaptive
Gauss-Hermite observed Hessians), which writes `validation/saem/reports/evidence.json`, then draws
the figure. The README's tables are rendered from the report by `render_saem.py`.
"""
import json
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


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ROOT / "target/release/examples/saem_evidence")], cwd=ROOT, check=True)
    report = json.loads((REP / "evidence.json").read_text())
    style.use()
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(13.5, 3.9))

    # The stage's trace on the linear-Gaussian model: each coordinate's distance from the exact
    # estimate, by iteration.
    trace = report["saem_linear_gaussian"]["trace"]
    exact = trace["exact"]
    for k, name in enumerate(trace["parameters"]):
        ys = [max(abs(row[k] - exact[k]), 1e-6) for row in trace["coordinates"]]
        left.plot(range(len(ys)), ys, color=style.SERIES[k % len(style.SERIES)], linewidth=1.0,
                  linestyle="-" if k < len(style.SERIES) else "--",
                  label=name.replace("omega_log_cholesky", "omega"))
    left.axvline(trace["burn_in_iterations"], color=style.TEXT_MUTED, linewidth=0.8, linestyle=":")
    left.set_yscale("log")
    left.set_xlabel("iteration (dotted: averaging begins)")
    left.set_ylabel("distance from the exact estimate (chart units)")
    left.set_title("SAEM trace, linear-Gaussian model", fontsize=10)
    left.legend(frameon=False, fontsize=6, ncol=3, loc="lower left")

    # What the latent centering buys: each diagonal entry's standard error relative to the exact
    # entry, with the individual parameter and with the random effect as the latent variable.
    louis = report["louis"]["linear_gaussian"]
    # Only the centred coordinates differ between the two; the others are the same estimate.
    shown = [index for index, row in enumerate(louis["with_centering"]) if row["parameter"] in louis["centered"]]
    names = [louis["with_centering"][index]["parameter"] for index in shown]
    xs = range(len(names))
    for offset, key, colour, label in ((-0.12, "with_centering", style.SERIES[0], "individual parameter held"),
                                       (0.12, "without_centering", style.SERIES[1], "random effect held")):
        rows = [louis[key][index] for index in shown]
        ratio = [row["information"] / row["exact"] for row in rows]
        error = [2 * row["standard_error"] / abs(row["exact"]) for row in rows]
        middle.errorbar([x + offset for x in xs], ratio, yerr=error, fmt="o", color=colour, markersize=4,
                        capsize=3, label=label)
    middle.axhline(1.0, color=style.TEXT_MUTED, linewidth=0.8)
    middle.set_xticks(list(xs))
    middle.set_xticklabels(names, fontsize=8)
    middle.set_xlim(-0.6, len(names) - 0.4)
    middle.set_ylabel("Louis / exact, diagonal (bars: 2 standard errors)")
    middle.set_title("Louis information against the exact", fontsize=10)
    middle.legend(frameon=False, fontsize=8)

    # Where the conditional distributions are skewed: each informed diagonal entry against the
    # quadrature Hessian's, from the Laplace observed Hessian and from the Louis information.
    skewed = report["louis"]["nonlinear"][-1]
    rows = [row for row in skewed["diagonal"] if row["parameter"] not in skewed["uninformed"]]
    names = [row["parameter"].replace("omega_log_cholesky", "omega") for row in rows]
    xs = range(len(rows))
    right.plot([x - 0.15 for x in xs], [row["laplace"] / row["agq_15"] for row in rows], "s",
               color=style.SERIES[1], markersize=5, label="Laplace observed Hessian")
    right.errorbar([x + 0.15 for x in xs], [row["louis"] / row["agq_15"] for row in rows],
                   yerr=[2 * row["louis_standard_error"] / row["agq_15"] for row in rows], fmt="o",
                   color=style.SERIES[0], markersize=4, capsize=3, label="Louis (bars: 2 standard errors)")
    right.axhline(1.0, color=style.TEXT_MUTED, linewidth=0.8)
    right.set_yscale("log")
    right.set_xticks(list(xs))
    right.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    right.set_ylabel("diagonal entry / AGQ (15 nodes)")
    right.set_title("skewed conditional distributions", fontsize=10)
    right.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(ASSETS / "saem.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
