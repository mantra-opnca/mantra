#!/usr/bin/env python3
"""Render the end-to-end project example's tables and command walkthrough into
`validation/project_example/README.md` from `reports/project_example.json` (issue #274).
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_project_example.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def claims_block(report):
    rows = []
    for workflow in report["workflows"]:
        label = "whole" if workflow["number"] == 0 else str(workflow["number"])
        for claim in workflow["claims"]:
            rows.append([label, claim["claim"], "holds" if claim["holds"] else "**fails**"])
    return table(["Workflow", "Claim", "Result"], ["---:", "---", "---"], rows)


def runs_block(report):
    rows = []
    for row in report["run_table"]:
        objective = "" if row["objective"] is None else f"{row['objective']:.4f} ({row['objective_name']})"
        converged = "" if row["converged"] is None else ("yes" if row["converged"] else "no")
        rows.append([row["attempt"], row["command"], row["revision"], row["view"], row["execution_state"], objective, converged])
    return table(
        ["Attempt", "Command", "Revision", "View", "Execution", "Objective", "Converged"],
        ["---", "---", "---", "---", "---", "---:", "---"],
        rows,
    )


def revisions_block(report):
    rows = []
    for revision in report["revisions"]:
        sources = ", ".join(f"{s['source']} ({s['relation'].replace('_', ' ')})" for s in revision["sources"]) or "none"
        rows.append([revision["revision"], revision["derivation"], revision["capture"], sources])
    return table(["Revision", "Derivation", "Capture", "Derived from"], ["---", "---", "---", "---"], rows)


def commands_block(report):
    parts = []
    for workflow in report["workflows"]:
        heading = "The whole project" if workflow["number"] == 0 else f"Workflow {workflow['number']}"
        parts.append(f"**{heading}.** {workflow['title']}.\n\n```sh\n" + "\n".join(workflow["commands"]) + "\n```")
    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "project_example"
    report = json.loads((layer / "reports" / "project_example.json").read_text())
    render(
        layer / "README.md",
        {
            "claims": claims_block(report),
            "runs": runs_block(report),
            "revisions": revisions_block(report),
            "commands": commands_block(report),
        },
        args.check,
        "python3 validation/scripts/render_project_example.py",
    )


if __name__ == "__main__":
    main()
