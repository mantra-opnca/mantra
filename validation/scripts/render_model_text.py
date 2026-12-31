"""Render the tables of `validation/model_text/README.md` (issue #503) from
`reports/model_text.json`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_model_text.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "model_text"
    report = json.loads((layer / "reports" / "model_text.json").read_text())
    if report["failures"]:
        raise SystemExit(f"the report holds failures: {report['failures']}")
    cases = report["cases"]
    groups = {}
    for case in cases:
        groups.setdefault(case["group"], []).append(case)

    def held(own):
        return sum(all(case["checks"].values()) for case in own)

    rows = [[name, str(len(own)), str(held(own)), str(sum(c["json_lines"] for c in own)),
             str(sum(c["text_lines"] for c in own))] for name, own in [*groups.items(), ("All", cases)]]
    packages = table(["group", "packages", "every check holds", "lines of JSON", "lines of text"],
                     ["---", *["---:"] * 4], rows)
    checks = table(["check", "holds for"], ["---", "---:"],
                   [[name, f"{sum(c['checks'][name] for c in cases)} of {len(cases)}"] for name in cases[0]["checks"]])
    controls = table(
        ["what a faulty translator would do", "model", "caught", "places that differ", "first of them",
         "semantic hash moved"], ["---", "---", "---", "---:", "---", "---"],
        [[c["control"], f"`{Path(c['package']).parent.name}`", "yes" if c["caught"] else "**no**",
          str(c["differences"]), f"`{c['first_difference']}`", "yes" if c["semantic_hash_moved"] else "no"]
         for c in report["controls"]])
    render(layer / "README.md", {"packages": packages, "checks": checks, "controls": controls}, args.check,
           "python3 validation/scripts/render_model_text.py")


if __name__ == "__main__":
    main()
