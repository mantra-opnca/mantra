#!/usr/bin/env python3
"""Evidence for population priors (issue #202).

`python3 validation/scripts/population_prior_evidence.py .` runs the release example
`population_prior_evidence`, which writes `validation/population_prior/reports/evidence.json`,
checks it against SciPy (`verify_population_prior.py`), then draws the figure. The README's tables
are rendered from the report by `render_population_prior.py`.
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
DIR = ROOT / "validation/population_prior"
REP, ASSETS = DIR / "reports", DIR / "assets"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ROOT / "target/release/examples/population_prior_evidence")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(HERE / "verify_population_prior.py"), str(ROOT)], check=True)
    report = json.loads((REP / "evidence.json").read_text())
    update = report["gaussian_update"]
    style.use()
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    path = update["path"]
    ws = [p["precision_multiplier"] for p in path]
    left.plot(ws, [p["a_update"] for p in path], color=style.SERIES[0], label="Gaussian update (analytic)")
    left.plot(ws, [p["a"] for p in path], linestyle="none", marker="o", color=style.SERIES[1],
              label="MAP fit (rtr)")
    left.axhline(path[0]["a_data"], color=style.SERIES[2], linestyle="--", linewidth=1, label="data's estimate")
    left.axhline(update["prior_mean"][0], color=style.SERIES[3], linestyle=":", linewidth=1, label="prior mean")
    left.set_xscale("log")
    left.set_xlabel("precision multiplier w (prior covariance C / w)")
    left.set_ylabel("A at the posterior mode")
    left.set_title("from the data to the prior", fontsize=10)
    left.legend(frameon=False, fontsize=7)
    rows = update["estimators"]
    names = [r["estimator"].replace(" (FirstOrderGaussianContinuous)", " (FO)") for r in rows]
    errors = [max(r["largest_relative_error"], 1e-16) for r in rows]
    right.barh(range(len(rows)), errors, color=style.SERIES[0])
    right.set_yticks(range(len(rows)))
    right.set_yticklabels(names, fontsize=7)
    right.set_xscale("log")
    right.axvline(2e-4, color=style.SERIES[3], linestyle=":", linewidth=1)
    right.set_xlabel("largest relative distance from the update")
    right.set_title("every estimator on the Gaussian update", fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / "population_prior.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
