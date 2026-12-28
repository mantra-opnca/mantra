#!/usr/bin/env python3
"""Hold `validation/neural_inference/reports/parallax.json` to its plan (issue #488) and the page to the report.

    python3 validation/scripts/verify_neural_parallax.py [ROOT]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural_parallax_page as page

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
layer = root / "validation/neural_inference"
plan = json.loads((layer / "predeclared_parallax.json").read_text())
report = page.load(layer, "full")


def check(condition, message):
    if not condition:
        raise SystemExit(f"neural parallax: {message}")


check(plan["status"] == "frozen" and report["mode"] == "full", "the full report needs a frozen plan")
check(report["plan"] == plan["full"] and report["rule"] == plan["rule"], "the report was made under another plan")
check(report["working_tree_dirty"] is False, "the report was made on a changed tree")
for cell in plan["full"]["cells"]:
    rows = [r for r in report["cells"] if r["cell"] == cell]
    check(len(rows) == plan["full"]["replicates"], f"{cell}: a data set is missing")
    wanted = {"laplace", *plan["inputs"], *(plan["ablations"] if cell in plan["ablation_cells"] else ())}
    for row in rows:
        check(set(row["arms"]) == wanted, f"{cell} {row['number']}: an arm is missing")
        for name, arm in row["arms"].items():
            for cohort in arm.get("cohorts", {}).values():
                check(cohort["status"] != "ok" or len(cohort["subjects"]) == plan["full"]["test_subjects"],
                      f"{cell} {name}: a new subject is missing")
check(len(report["theophylline"]) == len(plan["full"]["theophylline_splits"]), "a theophylline split is missing")
text, chosen = (layer / "README.md").read_text(), page.judged(report)["recommended"]
said = ", ".join(f"`{a}`" for a in chosen) if chosen else "none; `typical_difference` stays the documented choice"
check(f"Recommended for a frozen read by the plan's rule: {said}." in text, "the page states another recommendation")
print("neural parallax: verified, recommended:", chosen or "none")
