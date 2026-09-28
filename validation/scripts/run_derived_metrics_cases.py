#!/usr/bin/env python3
"""Runs every derived-metrics validation case through the real `mantra metrics` CLI (issue #64).

`python3 validation/scripts/run_derived_metrics_cases.py .` (binary: $MANTRA_BIN or
./target/release/mantra). Reports land in validation/derived_metrics/reports/.
"""
import json
import os
import subprocess
import sys
from pathlib import Path


def main(root):
    root = Path(root)
    binary = os.environ.get("MANTRA_BIN", str(root / "target" / "release" / "mantra"))
    manifest = json.loads((root / "validation/derived_metrics/fixtures/cases.json").read_text())
    for case in manifest["cases"]:
        output = root / case["report_path"]
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [binary, "metrics", case["model"], case["events"], case["request_path"],
             *case.get("cli_args", []), "--output", str(output)],
            check=True,
            cwd=root,
        )
    print(f"ran {len(manifest['cases'])} derived-metric cases")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
