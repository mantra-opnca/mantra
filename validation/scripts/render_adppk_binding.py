"""Render the tables of `validation/adppk_binding/README.md` (issue #428) from
`reports/adppk_binding.json`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_adppk_binding.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def yes(value):
    return "yes" if value else "**no**"


def words(name):
    return name.replace("_", " ")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "adppk_binding"
    r = json.loads((layer / "reports" / "adppk_binding.json").read_text())
    states, cohorts = r["states"], r["cohorts"]
    if r["failures"]:
        raise SystemExit(f"the report holds failures: {r['failures']}")

    agreement = table(
        ["cohort", "source rows", "records", "one fingerprint", "equals the hand-written document",
         "bytes equal the ordinary binding's", "bytes equal the replay's", "every row reconciled"],
        ["---", "---:", "---:", "---", "---", "---", "---", "---"],
        [[name, str(e["reconciliation"]["source_rows"]), str(e["reconciliation"]["canonical_records"]),
          yes(len(set(e["fingerprints"].values())) == 1), yes(e["whole_document_equals_by_hand"]),
          yes(e["bytes_equal_generic"]), yes(e["bytes_equal_replay"]), yes(e["reconciliation"]["complete"])]
         for name, e in cohorts.items()])
    numbers = table(
        ["cohort", "document", "threads", "largest difference, predictions",
         "largest difference, value, gradient and Hessian"],
        ["---", "---", "---:", "---:", "---:"],
        [[name, {"import": "import", "by_hand": "hand-written", "generic": "ordinary binding"}[c["document"]],
          str(c["threads"]), f"{c['predictions']:g}", f"{c['point']:g}"]
         for name, e in cohorts.items() for c in e["comparisons"]])
    controls = table(
        ["cohort", "wrong reading", "records changed", "`LaplaceContinuous`", "change"],
        ["---", "---", "---:", "---:", "---:"],
        [row for name, e in cohorts.items() for row in
         [[name, "none (the import)", "0", f"{e['objective']:.6f}", ""]]
         + [[name, c["control"], str(c["changed_records"]), f"{c['objective']:.6f}",
             f"{c['objective'] - e['objective']:+.6f}"] for c in e["controls"]]])
    rows = table(
        ["cohort", *map(words, e_states := sorted({s for e in cohorts.values()
                                                   for s in e["reconciliation"]["rows_by_state"]}))],
        ["---", *["---:"] * len(e_states)],
        [[name, *(str(e["reconciliation"]["rows_by_state"].get(s, 0)) for s in e_states)]
         for name, e in cohorts.items()])
    refused = table(
        ["edited table or request", "cohort", "cells changed", "row refused", "rule"], ["---", "---", "---", "---:", "---"],
        [[c["case"], c["cohort"],
          ", ".join(f"`{k} = {v}`" if v else f"`{k}` blank" for k, v in c["edited_cells"].items()) or "the request only",
          str(c["row"]), f"`{c['rule']}`"] for c in r["refusals"]])
    summary = (f"{states['cells']:,} combinations of facts and policy, {states['disagreements']} disagreements. "
               + ", ".join(f"{n:,} {words(s)}" for s, n in states["cells_by_state"].items()) + ".")
    render(layer / "README.md",
           {"agreement": agreement, "numbers": numbers, "controls": controls, "rows": rows, "refusals": refused,
            "states": summary}, args.check, "python3 validation/scripts/render_adppk_binding.py")


if __name__ == "__main__":
    main()
