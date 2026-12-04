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


def cell(text):
    return str(text).replace("|", "\\|").replace("\n", "<br>")


def ux_edits_block(report):
    rows = [[f"`{m['fixture']}`", str(m["granular_edits"]), str(m["macro_edits"]), str(m["macros_used"])]
            for m in report["ux"]["macros"]]
    return table(["Fixture", "Edits, granular leaves", "Edits, with macros", "Macros used"],
                 ["---", "---:", "---:", "---:"], rows)


def ux_claims_block(report):
    ux = report["ux"]
    rows = []
    for m in ux["macros"]:
        for claim in m["claims"]:
            rows.append([f"macros, `{m['fixture']}`", claim["claim"], "holds" if claim["holds"] else "**fails**"])
    for part, label in (("contract", "exit contract"), ("batch", "batch and preview"), ("review", "intent review")):
        for claim in ux[part]["claims"]:
            rows.append([label, claim["claim"], "holds" if claim["holds"] else "**fails**"])
    e = ux["explain"]
    rows.append(["explain", f"each of the {e['component_kinds']} component and {e['likelihood_kinds']} likelihood "
                 "kinds has an example whose operations compile under `--require compiles`",
                 "holds" if e["holds"] else "**fails**"])
    s = ux["spread"]
    rows.append(["variance or SD", f"`--sd 0.3` stores variance {s['sd_0.3']['stored_variance']}, `--variance 0.3` "
                 f"stores {s['variance_0.3']['stored_variance']}, and the review of the latter reads sd "
                 f"{s['review_of_variance_0.3']['sd']:.6f}", "holds" if s["holds"] else "**fails**"])
    return table(["Part", "Claim", "Result"], ["---", "---", "---"], [[cell(c) for c in row] for row in rows])


def ux_mistakes_block(report):
    rows = [[cell(m["mistake"]), cell(m["outcome"]), cell(m["says"]), "holds" if m["holds"] else "**fails**"]
            for m in report["ux"]["mistakes"]]
    return table(["Mistake", "Outcome", "What the tool says", "Result"], ["---", "---", "---", "---"], rows)


def ux_transcript_block(report):
    oral = report["ux"]["macros"][0]
    return "\n".join(["```text", *oral["commands"], "```"])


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
        "ux-edits": ux_edits_block(report),
        "ux-claims": ux_claims_block(report),
        "ux-mistakes": ux_mistakes_block(report),
        "ux-transcript": ux_transcript_block(report),
    }
    return render(root / "validation/model_authoring/README.md", blocks, args.check,
                  "python3 validation/scripts/render_model_authoring.py")


if __name__ == "__main__":
    sys.exit(main())
