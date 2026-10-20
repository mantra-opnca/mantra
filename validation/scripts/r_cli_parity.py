#!/usr/bin/env python3
"""Run the R/CLI parity matrix (issue #43) and write its stamped report.

Runs `validation/r_cli_parity/parity.R` against the installed R package and the `mantra` binary.
It then writes `validation/r_cli_parity/reports/r_cli_parity.json`, stamped with the revision it
ran at. The R package is its own repository (`bindings/r`), so its revision is stamped beside
this one's.

    python3 validation/scripts/r_cli_parity.py [ROOT] [--cli target/release/mantra]

On demand (`just r-cli-parity`): it needs R and the installed package, which `just validation`
does not. Commit the code in both repositories, run it on the clean trees, then commit the report.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import _git, stamp  # noqa: E402


def binding_provenance(root):
    binding = Path(root) / "bindings" / "r"
    head = _git(binding, "rev-parse", "HEAD")
    status = _git(binding, "status", "--porcelain")
    return {
        "head": head.strip() if head else None,
        "working_tree_dirty": None if status is None else bool(status.strip()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--cli", default="target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    with tempfile.TemporaryDirectory() as scratch:
        raw = Path(scratch) / "parity.json"
        subprocess.run(
            ["Rscript", str(root / "validation" / "r_cli_parity" / "parity.R"), str(root),
             str((root / args.cli).resolve()), str(raw)],
            check=True,
        )
        report = json.loads(raw.read_text())
    stamp(report, root)
    report["bindings_r"] = binding_provenance(root)
    path = root / "validation" / "r_cli_parity" / "reports" / "r_cli_parity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {path.relative_to(root)}")


if __name__ == "__main__":
    main()
