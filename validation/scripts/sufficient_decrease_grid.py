#!/usr/bin/env python3
"""Issue #278: the line-search optimizers on the four declared-transform fixtures, by their Armijo
sufficient-decrease constant.

Fits each perturbed start of validation/random_effect_transforms with every line-search optimizer
through `mantra fit --armijo-c1` and writes
validation/random_effect_transforms/metric_degeneracy/reports/sufficient_decrease_grid.json, the
source of section 6.4 of that directory's README. On demand (a few minutes); needs the release
binary.

    python3 validation/scripts/sufficient_decrease_grid.py .
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
TRANSFORMS = ROOT / "validation" / "random_effect_transforms"
OUT = TRANSFORMS / "metric_degeneracy" / "reports" / "sufficient_decrease_grid.json"
FIXTURES = [("shash", "shash_skew_and_kurtosis"), ("tukey_g_h", "shash_skew_and_kurtosis"),
            ("heavy_tail_t_dist", "shash_kurtosis_only"), ("box_cox", "shash_skew_only")]
OPTIMIZERS = ["rbfgs", "fisher", "natural-gradient", "bfgs", "lbfgs", "euclidean"]
CONSTANTS = ["0.0001", "0.001", "0.01", "0.1"]
MAX_ITERATIONS = 150

rows = []
with tempfile.TemporaryDirectory() as scratch:
    fitted = Path(scratch) / "fit.json"
    for kind, scenario in FIXTURES:
        model = TRANSFORMS / "reports" / f"{scenario}.declared_{kind}.perturbed_start.model.json"
        events = TRANSFORMS / "fixtures" / f"{scenario}.events.json"
        for optimizer in OPTIMIZERS:
            for constant in CONSTANTS:
                fitted.unlink(missing_ok=True)
                run = subprocess.run(
                    [str(ROOT / "target" / "release" / "mantra"), "fit", str(model), str(events),
                     "--optimizer", optimizer, "--capture-failures",
                     "--max-iterations", str(MAX_ITERATIONS), "--armijo-c1", constant,
                     "--output", str(fitted)],
                    capture_output=True, text=True, cwd=ROOT)
                row = {"kind": kind, "optimizer": optimizer, "armijo_c1": float(constant)}
                if fitted.exists():
                    fit = json.loads(fitted.read_text())
                    row.update(objective=fit["objective"], converged=fit["converged"],
                               iterations=len(fit["iterations"]))
                else:
                    row["failure"] = run.stderr.strip()[-300:]
                rows.append(row)
                print(row, flush=True)

OUT.write_bytes((json.dumps({
    "issue": 278,
    "max_iterations": MAX_ITERATIONS,
    "fixed_effect_metric": "auto",
    "rows": rows,
}, indent=1) + "\n").encode())
print(f"wrote {OUT}")
