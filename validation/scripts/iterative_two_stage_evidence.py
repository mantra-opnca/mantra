#!/usr/bin/env python3
"""Evidence for the iterative two-stage recovery stage (issue #307).

`python3 validation/scripts/iterative_two_stage_evidence.py .` runs the release example
`iterative_two_stage_evidence` (the stage against mantra-reference's linear-Gaussian EM and ECM
oracles, and its hand-over into a Laplace stage on two nonlinear fixtures), which writes
`validation/iterative_two_stage/reports/evidence.json`, then draws the figure. The README's tables
are rendered from the report by `render_iterative_two_stage.py`.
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
DIR = ROOT / "validation/iterative_two_stage"
REP, ASSETS = DIR / "reports", DIR / "assets"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ROOT / "target/release/examples/iterative_two_stage_evidence")], cwd=ROOT, check=True)
    report = json.loads((REP / "evidence.json").read_text())
    style.use()
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    floor = 1e-17
    for k, case in enumerate(report["oracles"]):
        xs = [s["iteration"] for s in case["sequence"]]
        ys = [max(s["largest_relative_difference"], floor) for s in case["sequence"]]
        left.plot(xs, ys, marker="o", color=style.SERIES[k], label=case["case"].replace("_", " "))
    left.set_yscale("log")
    left.set_xlabel("EM iteration")
    left.set_ylabel("largest relative difference")
    left.set_title("against the reference EM / ECM", fontsize=10)
    left.legend(frameon=False, fontsize=8)
    for k, case in enumerate(report["handover"]):
        optimum = case["laplace_from_seed"]["objective"]
        trace = case["iterative_two_stage"]["laplace_trace"]
        right.plot(range(len(trace)), [max(v - optimum, 1e-8) for v in trace], marker=".",
                   color=style.SERIES[k + 2], label=case["case"])
    right.set_yscale("log")
    right.set_xlabel("stage iteration")
    right.set_ylabel("Laplace value above the Laplace fit (nats)")
    right.set_title("the stage's LaplaceContinuous trace", fontsize=10)
    right.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "iterative_two_stage.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
