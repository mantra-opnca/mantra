#!/usr/bin/env python3
"""Render the `mantra document` study (issue #384) into `validation/document_authoring/README.md`
from `reports/document_authoring.json`. `--check` writes nothing and fails when the page is out of
date.

    python3 validation/scripts/render_document_authoring.py [ROOT] [--check]
"""

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

REPORT = "validation/document_authoring/reports/document_authoring.json"
README = "validation/document_authoring/README.md"


def result(holds):
    return "holds" if holds else "**fails**"


def command_words(line):
    """`mantra plot render SPEC ...` -> `plot render`: the words before the first argument."""
    words = []
    for word in line.split(" ")[1:]:
        if word.startswith(("-", "'", "$")) or "/" in word or "." in word:
            break
        words.append(word)
    return " ".join(words)


def summary_block(report):
    r_rows = {row["name"]: row["identical"] for row in (report["r"] or {}).get("workflows", [])}
    rows = []
    for w in report["workflows"]:
        rows.append([w["name"], f"`{w['key']}`", f"`{w['target']}`", str(w["edits"]),
                     str(len(w["widened"])), "yes" if r_rows.get(w["name"]) else "no",
                     f"`{command_words(w['consumer'])}`"])
    return table(["Workflow", "Contract", "Committed target", "Typed edits", "Integers widened",
                  "R export identical", "Consumer"],
                 ["---", "---", "---", "---:", "---:", "---", "---"], rows)


def claims_block(report):
    rows = [[w["name"], c["claim"], result(c["holds"])] for w in report["workflows"] for c in w["claims"]]
    rows += [["guided", c["claim"], result(c["holds"])] for c in report["guided"]["claims"]]
    return table(["Workflow", "Claim", "Result"], ["---", "---", "---"], rows)


def consumers_block(report):
    lines = ["```text"] + [w["consumer"] for w in report["workflows"]] + ["```"]
    return "\n".join(lines)


def widened_block(report):
    rows = [[w["name"], ", ".join(f"`{p}`" for p in w["widened"])] for w in report["workflows"] if w["widened"]]
    if not rows:
        return "No committed target writes a whole double as an integer."
    return table(["Workflow", "Pointers"], ["---", "---"], rows)


def refusals_block(report):
    rows = [[r["refusal"], ", ".join(f"`{n}`" for n in r["names"]), "yes" if r["wrote_nothing"] else "no",
             result(r["holds"])] for r in report["refusals"]]
    return table(["Refused", "Named in the message", "Wrote nothing", "Result"],
                 ["---", "---", "---", "---"], rows)


def refusal_messages_block(report):
    parts = []
    for r in report["refusals"]:
        parts += [f"- {r['refusal']}:", "", "  ```text", f"  {r['command']}"]
        parts += [f"  {line}" for line in r["message"].splitlines()] + ["  ```", ""]
    return "\n".join(parts)


def coverage_summary_block(report):
    entries = report["coverage"]["entries"]
    kinds = ["generic", "specialized", "read_only", "refused"]
    by_role = collections.defaultdict(collections.Counter)
    for e in entries:
        by_role[e["role"]][e["authoring"]] += 1
    rows = [[role] + [str(by_role[role][k]) for k in kinds] + [str(sum(by_role[role].values()))]
            for role in sorted(by_role)]
    total = collections.Counter(e["authoring"] for e in entries)
    rows.append(["all"] + [str(total[k]) for k in kinds] + [str(len(entries))])
    return table(["Role", "Built here", "Built by another command", "Read only", "Refused", "Entries"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def coverage_authorable_block(report):
    rows = []
    for e in report["coverage"]["entries"]:
        if e["authoring"] not in ("generic", "specialized", "refused"):
            continue
        rows.append([f"`{e['key']}`", e["role"], e["authoring"] if e["authoring"] != "specialized"
                     else f"by `{e['reason']}`", ", ".join(e["layers"]) or "schema only",
                     ", ".join(e["context"]) or "none", "; ".join(f"`{c}`" for c in e["consumers"]) or "none",
                     f"{e['described_fields']} of {e['fields']}"])
    return table(["Contract", "Role", "Built", "Owner layers", "Context", "Read by", "Described fields"],
                 ["---", "---", "---", "---", "---", "---", "---:"], rows)


def coverage_rest_block(report):
    rows = []
    for e in report["coverage"]["entries"]:
        if e["authoring"] in ("generic", "specialized", "refused"):
            continue
        rows.append([f"`{e['key']}`", e["role"], e["reason"] or "", ", ".join(e["layers"]) or "schema only",
                     f"{e['described_fields']} of {e['fields']}"])
    body = table(["Contract", "Role", "Why it is not built here", "Owner layers", "Described fields"],
                 ["---", "---", "---", "---", "---:"], rows)
    return f"<details><summary>The {len(rows)} read-only contracts</summary>\n\n{body}\n\n</details>"


def description_block(report):
    entries = report["coverage"]["entries"]
    built = [e for e in entries if e["authoring"] == "generic"]
    full = [e for e in built if e["described_fields"] == e["fields"]]
    fields = sum(e["fields"] for e in entries)
    described = sum(e["described_fields"] for e in entries)
    return (f"Of the {len(built)} contracts built here, {len(full)} describe every field. Over all "
            f"{len(entries)} contracts, {described} of {fields} fields carry a description.")


def vocabulary_block(report):
    rows = [[f"`{k['keyword']}`", "yes" if k["supported"] else "**no**", str(k["nodes"]), str(k["entries"])]
            for k in report["coverage"]["vocabulary"]]
    return table(["Keyword", "Supported", "Schema nodes", "Contracts"], ["---", "---", "---:", "---:"], rows)


def transcripts_block(report):
    parts = []
    for w in report["workflows"]:
        parts += [f"<details><summary>{w['name']}: <code>{w['key']}</code>, {len(w['commands'])} commands"
                  "</summary>", "", "```text"] + w["commands"] + ["```", "", "</details>", ""]
    return "\n".join(parts)


def guided_block(report):
    rows = [[q["state"], f"`{q['pointer']}`" if q["pointer"] else "", q["kind"] or "", f"`{q['answer']}`"]
            for q in report["guided"]["questions"]]
    return table(["State", "Asked", "Kind", "Answer typed"], ["---", "---", "---", "---"], rows)


def r_block(report):
    if not report["r"]:
        return "The R part was not run."
    return "\n".join(["<details><summary>The R script</summary>", "", "```r"] + report["r"]["script"]
                     + ["```", "", "</details>"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    report = json.loads((root / REPORT).read_text())
    blocks = {
        "summary": summary_block(report),
        "claims": claims_block(report),
        "consumers": consumers_block(report),
        "widened": widened_block(report),
        "refusals": refusals_block(report),
        "refusal-messages": refusal_messages_block(report),
        "guided": guided_block(report),
        "r": r_block(report),
        "coverage-summary": coverage_summary_block(report),
        "coverage-authorable": coverage_authorable_block(report),
        "coverage-rest": coverage_rest_block(report),
        "descriptions": description_block(report),
        "vocabulary": vocabulary_block(report),
        "transcripts": transcripts_block(report),
    }
    return render(root / README, blocks, args.check, "python3 validation/scripts/render_document_authoring.py")


if __name__ == "__main__":
    sys.exit(main())
