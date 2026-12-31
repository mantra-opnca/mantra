#!/usr/bin/env python3
"""Render the matrix, the unavailable sections and the refusals of
`validation/diagnostics_capabilities/README.md` from `reports/matrix.json` (issue #512). `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_diagnostics_capabilities.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

KIND = "information --kind "


def group_of(command):
    if command.startswith(("evaluate-population", "diagnostics")):
        return "Objective and diagnostics"
    if command.startswith("information"):
        return "Information"
    return "Uncertainty, simulation and checks"


def commands_of(report):
    """The invocations in the order of the test, each once, by group."""
    groups = {}
    for feature in report["features"]:
        for command in report["cells"][feature["name"]]:
            commands = groups.setdefault(group_of(command), [])
            if command not in commands:
                commands.append(command)
    return groups


def word(cell):
    if cell is None:
        return "n/a"
    if cell == "runs":
        return "runs"
    return "in part" if isinstance(cell, dict) else "refused"


def clean(text):
    return text.replace("|", "\\|").replace("\n", " ")


def matrix_block(report):
    names = [feature["name"] for feature in report["features"]]
    parts, total, given = [], 0, 0
    for title, commands in commands_of(report).items():
        rows = []
        for command in commands:
            for name in names:
                cell = report["cells"][name].get(command)
                total += cell is not None
                given += cell == "runs" or isinstance(cell, dict)
        if title == "Information":
            # The kinds a model has no value of are many: a row lists the ones it has.
            kinds = [c.removeprefix(KIND) for c in commands if c.startswith(KIND)]
            for name in names:
                cells = report["cells"][name]
                runs = [f"`{k}`" for k in kinds if cells[KIND + k] == "runs"]
                rows.append([name, word(cells["information"]), ", ".join(runs) or "none"])
            head = ["Model", "`information`", "Kinds that run with `--kind`"]
        else:
            head = ["Model"] + [f"`{command}`" if "`" not in command else command for command in commands]
            rows = [[name] + [word(report["cells"][name].get(command)) for command in commands] for name in names]
        parts.append(f"**{title}**\n\n" + table(head, ["---"] * len(head), rows))
    parts.append(f"{given} of {total} invocations give a result; {total - given} are refused by name.")
    return "\n\n".join(parts)


def grouped(entries):
    """`(text, feature)` pairs as one row per text with its features, in the order met."""
    by_text = {}
    for text, feature in entries:
        features = by_text.setdefault(text, [])
        if feature not in features:
            features.append(feature)
    return by_text


def unavailable_block(report):
    entries = []
    for feature in report["features"]:
        for cell in report["cells"][feature["name"]].values():
            if isinstance(cell, dict):
                for text in cell["runs_without"]:
                    section, reason = text.split(": ", 1)
                    entries.append(((section.split(" of ")[0], reason), feature["name"]))
    rows = {}
    for (section, reason), features in grouped(entries).items():
        rows.setdefault((reason, tuple(features)), []).append(f"`{section}`")
    return table(
        ["Sections", "Models", "Reason in the report"],
        ["---"] * 3,
        [[", ".join(sections), ", ".join(features), clean(reason)] for (reason, features), sections in rows.items()],
    )


def refusal_block(report):
    rows = {}
    for feature in report["features"]:
        for command, cell in report["cells"][feature["name"]].items():
            if isinstance(cell, str) and cell != "runs":
                models, commands = rows.setdefault(cell, ([], []))
                if feature["name"] not in models:
                    models.append(feature["name"])
                if command not in commands:
                    commands.append(command)
    return table(
        ["Invocations", "Models", "What the refusal says"],
        ["---"] * 3,
        [
            [", ".join(c if "`" in c else f"`{c}`" for c in commands), ", ".join(models), clean(text)]
            for text, (models, commands) in rows.items()
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = Path(args.root) / "validation/diagnostics_capabilities"
    report = json.loads((folder / "reports/matrix.json").read_text())
    render(
        folder / "README.md",
        {
            "matrix": matrix_block(report),
            "unavailable": unavailable_block(report),
            "refusals": refusal_block(report),
        },
        args.check,
        "python3 validation/scripts/render_diagnostics_capabilities.py .",
    )


if __name__ == "__main__":
    main()
