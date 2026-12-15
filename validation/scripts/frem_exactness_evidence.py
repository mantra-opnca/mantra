#!/usr/bin/env python3
"""FREM exactness (issue #212), every commit: runs `mantra-frem`'s `frem_exactness` example, which
writes `validation/frem/exactness/reports/exactness.json` (see its documentation), and draws how
far each plausible wrong objective lands from the exact one beside the production objective's
distance.

    python3 validation/scripts/frem_exactness_evidence.py [ROOT]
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
DIR = ROOT / "validation/frem/exactness"
REPORT = DIR / "reports/exactness.json"
(DIR / "assets").mkdir(parents=True, exist_ok=True)
subprocess.run(
    [sys.executable, str(ROOT / "validation/scripts/release.py"), "run", "-p", "mantra-frem", "--example",
     "frem_exactness", "--", str(REPORT)],
    cwd=ROOT, check=True,
)
report = json.loads(REPORT.read_text())
style.use()
mutants = report["mutants"]
fig, ax = plt.subplots(figsize=(8, 3.2))
names = [m["mutant"] for m in mutants] + ["production"]
values = [m["distance_from_exact"] for m in mutants] + [max(mutants[0]["production_distance"], 1e-16)]
colors = [style.ORANGE] * len(mutants) + [style.TEAL]
ax.barh(range(len(names)), values, color=colors)
ax.set_xscale("log")
ax.set_yticks(range(len(names)), names, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("|objective - exact joint objective| (nats)")
ax.set_title("A wrong FREM objective against the exact one")
ax.grid(True, axis="x")
fig.tight_layout()
fig.savefig(DIR / "assets/mutants.png", dpi=110)
plt.close(fig)
