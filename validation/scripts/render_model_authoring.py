#!/usr/bin/env python3
"""Render the `mantra model` study's claims and transcripts into
`validation/model_authoring/README.md` from `reports/model_authoring.json` (issue #59).
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_model_authoring.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def claims_block(report):
    rows = []
    for fixture in report["fixtures"]:
        for claim in fixture["claims"]:
            rows.append([f"`{fixture['fixture']}`", claim["claim"], "holds" if claim["holds"] else "**fails**"])
    return table(["Fixture", "Claim", "Result"], ["---", "---", "---"], rows)


def summary_block(report):
    rows = [
        [f"`{f['fixture']}`", str(f["commands_count"]), f"`{f['semantic_hash'][:16]}…`"] for f in report["fixtures"]
    ]
    return table(["Fixture", "Commands", "Semantic hash (rebuilt = committed)"], ["---", "---:", "---"], rows)


def transcripts_block(report):
    parts = []
    for fixture in report["fixtures"]:
        parts.append(f"#### `{fixture['fixture']}`\n")
        parts.append("```text")
        parts.extend(fixture["commands"])
        parts.append("```\n")
        parts.append("`mantra model show` of the rebuilt model (identical to the fixture's):\n")
        parts.append("```text")
        parts.append(fixture["show"])
        parts.append("```\n")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    report = json.loads((root / "validation/model_authoring/reports/model_authoring.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "claims": claims_block(report),
        "transcripts": transcripts_block(report),
    }
    return render(root / "validation/model_authoring/README.md", blocks, args.check,
                  "python3 validation/scripts/render_model_authoring.py")


if __name__ == "__main__":
    sys.exit(main())
