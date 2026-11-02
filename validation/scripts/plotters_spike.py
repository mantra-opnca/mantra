#!/usr/bin/env python3
"""The plotters comparison of issue #87: runs `validation/plotting/plotters_spike` (a package
outside the workspace) and writes its findings, stamped with the revision, to
`validation/plotting/reports/plotters_spike.json`. On demand: `just plotting-plotters-spike`.

    python3 validation/scripts/plotters_spike.py [ROOT]
"""

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    target = root / "target" / "plotters-spike"
    out = target / "out"
    env = {**os.environ, "CARGO_TARGET_DIR": str(target)}
    completed = subprocess.run(
        ["cargo", "run", "-q", "--release", "--", str(out), str(root / "crates/mantra-plot-render/fonts/DejaVuSans.ttf")],
        cwd=root / "validation/plotting/plotters_spike", env=env, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise SystemExit(completed.stderr)
    report = json.loads(completed.stdout)
    evidence_provenance.stamp(report, root)
    path = root / "validation/plotting/reports/plotters_spike.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
