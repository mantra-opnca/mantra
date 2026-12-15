#!/usr/bin/env python3
"""Categorical FREM exactness (issue #302), every commit: runs `mantra-frem`'s
`frem_categorical_exactness` example, which writes
`validation/frem/categorical/exactness/reports/exactness.json` (see its documentation), and draws
how far each plausible wrong objective lands from the exact one beside the production objective's
distance, and the Laplace term's gap to the exact density as an ordinal subject's records grow.

    python3 validation/scripts/frem_categorical_exactness_evidence.py [ROOT]
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/frem/categorical/exactness"
REPORT = DIR / "reports/exactness.json"
(DIR / "assets").mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(
    [sys.executable, str(ROOT / "validation/scripts/release.py"), "run", "-p", "mantra-frem", "--example",
     "frem_categorical_exactness", "--", str(REPORT)],
    cwd=ROOT, check=True,
)
report = json.loads(REPORT.read_text())
style.use()
mutants = report["mutants"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
ax = axes[0]
names = [m["mutant"] for m in mutants] + ["production"]
values = [m["distance_from_exact"] for m in mutants] + [max(mutants[0]["production_distance"], 1e-16)]
ax.barh(range(len(names)), values, color=[style.ORANGE] * len(mutants) + [style.TEAL])
ax.set_xscale("log")
ax.set_yticks(range(len(names)), names, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("|objective - exact joint objective| (nats)")
ax.set_title("A wrong categorical FREM objective")
ax.grid(True, axis="x")
ax = axes[1]
gap = report["ordinal"]["laplace_gap"]
ax.loglog([g["records_per_endpoint"] for g in gap], [abs(g["gap"]) for g in gap], "o-", color=style.TEAL)
ax.set_xlabel("response records per endpoint")
ax.set_ylabel("|Laplace - exact| (nats)")
ax.set_title("Ordinal covariates: the Laplace gap")
ax.grid(True)
fig.tight_layout()
fig.savefig(DIR / "assets/exactness.png", dpi=110)
plt.close(fig)
