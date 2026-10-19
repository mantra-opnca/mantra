#!/usr/bin/env python3
"""Render the R/CLI parity tables (issue #43) into `validation/r_cli_parity/README.md`.

The tables come from `reports/r_cli_parity.json`. `--check` writes nothing, and fails when the
page differs from what the report renders; `just validation` runs it, so a rerun of the study
cannot leave the page describing an older run.

    python3 validation/scripts/render_r_cli_parity.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import readme_path, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "R and CLI produce the same reports and run bundles (issue #43)"


def summary_block(report):
    cases = report["cases"]
    passed = sum(1 for case in cases if case["passed"])
    bundles = [case for case in cases if case.get("bundle")]
    masked = [case["id"] for case in cases if case["volatile_keys_removed"]]
    rows = [
        ["Cases identical", f"{passed} / {len(cases)}"],
        ["CLI subcommands covered (all but `schema`)",
         f"{len(report['commands']) - len(report['uncovered_commands'])} / {len(report['commands'])}"],
        ["Run bundles compared", str(len(bundles))],
        ["Cases with wall-clock keys masked", ", ".join(f"`{case}`" for case in masked) or "none"],
        ["`mantra` CLI version", report["cli_version"]],
        ["R package version", report["r_package_version"]],
        ["R", report["r_version"]],
        ["MANTRA revision", f"`{report['head']}`" + (" (dirty)" if report["working_tree_dirty"] else "")],
        ["`bindings/r` revision", f"`{report['bindings_r']['head']}`"
         + (" (dirty)" if report["bindings_r"]["working_tree_dirty"] else "")],
    ]
    return table(["", ""], ["---", "---"], rows)


def mark(value):
    return "identical" if value else "**differs**"


def cases_block(report):
    rows = []
    for case in report["cases"]:
        if case.get("error"):
            rows.append([case["id"], f"`{case['command']}`", f"**error**: {case['error']}", "—", "—", "—"])
            continue
        files = case["files"]
        other = (f"{sum(1 for f in files if f['identical'])} / {len(files)} identical" if files else "—")
        bundle = case.get("bundle")
        bundle_text = "—"
        if bundle:
            bundle_text = (
                f"{bundle['files_identical']} / {bundle['files']} files; manifest "
                f"{mark(bundle['manifest_identical'])}; verifies: {'yes' if bundle['r_bundle_valid'] else '**no**'}"
            )
        masked = ", ".join(f"`{key}`" for key in case["volatile_keys_removed"]) or "—"
        rows.append([case["id"], f"`{case['command']}`", mark(case["report_identical"]), other, bundle_text, masked])
    return table(
        ["Case", "Command", "Report", "Other files written", "Run bundle", "Masked (wall-clock)"],
        ["---", "---", "---", "---", "---", "---"],
        rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "r_cli_parity"
    report = json.loads((layer / "reports" / "r_cli_parity.json").read_text())
    blocks = {"summary": summary_block(report), "cases": cases_block(report)}
    path = readme_path(layer, "full")
    before = path.read_text()
    splice_readme_blocks(layer, "full", blocks, TITLE, "r-cli-parity")
    if args.check:
        after = path.read_text()
        path.write_bytes(before.encode())
        if after != before:
            raise SystemExit(f"{path} is out of date; run python3 validation/scripts/render_r_cli_parity.py")


if __name__ == "__main__":
    main()
