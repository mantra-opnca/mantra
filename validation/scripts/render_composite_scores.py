"""Render the tables of `validation/composite_scores/README.md` (issue #422) from
`reports/composite_scores.json`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_composite_scores.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def g(x, digits=6):
    return f"{x:.{digits}g}"


def fenced(message):
    return "```text\n" + message.removeprefix("Error: ") + "\n```"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "composite_scores"
    r = json.loads((layer / "reports" / "composite_scores.json").read_text())
    total, nonlinear, sim, scale = r["total"], r["nonlinear"], r["simulation"], r["scale"]
    total_rows = [[g(x["time"]), g(x["mantra"], 10), g(x["oracle"], 10), g(x["change"], 10), g(x["plug_in"], 10)]
                  for x in total["rows"]]
    tails = table(
        ["quantity at year 3", "MANTRA", "oracle", "plug-in reading"], ["---", "---:", "---:", "---:"],
        [["P(change from baseline >= 3)", g(total["worse_by_3"], 10), g(total["worse_by_3_oracle"], 10),
          f"1[E[change] >= 3] = {g(total['plug_in_worse_by_3'])}"],
         ["P(total >= 6)", g(total["at_least_6"], 10), g(total["at_least_6_oracle"], 10),
          f"1[E[total] >= 6] = {g(total['plug_in_at_least_6'])}"]])
    nl = table(["time (years)", "E[g], MANTRA", "E[g], oracle", "g(E[items])", "Monte Carlo", "z"],
               ["---:", "---:", "---:", "---:", "---:", "---:"],
               [[g(x["time"]), g(x["mantra"], 10), g(x["oracle"], 10), g(x["plug_in"], 6), g(x["monte_carlo"], 6),
                 f"{x['z']:.2f}"] for x in nonlinear["rows"]])
    cases = table(["record", "outcome", "holds"], ["---", "---", "---"],
                  [[c["case"], c["outcome"] + (f": {c['message'].removeprefix('Error: ')}" if c.get("message") else ""),
                    "yes" if c["holds"] else "**no**"] for c in r["adversarial"]])
    inv = r["invariance"]
    invariance = table(["result", "1 thread", "2 threads", "8 threads"], ["---", "---", "---", "---"],
                       [[k, *(inv["digests"][str(t)][k][:16] for t in inv["threads"])]
                        for k in inv["digests"][str(inv["threads"][0])]])
    scale_table = table(["", "MANTRA", "oracle"], ["---", "---:", "---:"],
                        [["E[total] at year 3", g(scale["mean"], 12), g(scale["mean_oracle"], 12)],
                         [f"P(total >= {scale['tail_threshold']})", g(scale["tail"], 12), g(scale["tail_oracle"], 12)]])
    render(
        layer / "README.md",
        {
            "total": table(["time (years)", "E[total], MANTRA", "E[total], oracle", "E[change], MANTRA",
                            "sum of E[item score]"], ["---:", "---:", "---:", "---:", "---:"], total_rows),
            "tails": tails,
            "nonlinear": nl,
            "nonlinear-refusal": fenced(nonlinear["refused_without_estimator"]),
            "simulation": (f"{sim['assessments']} assessments ({sim['replicates']} replicates, seed {sim['seed']}): "
                           f"{sim['mismatch_count']} differ from the oracle's total or expected total."),
            "adversarial": cases,
            "invariance": invariance + f"\n\nIdentical: {'yes' if inv['identical'] else '**no**'}.",
            "scale": (f"{scale['items']} items, support 0 to {scale['support_upper']}, about "
                      f"10^{scale['joint_outcomes_log10']:.1f} joint outcomes.\n\n" + scale_table
                      + "\n\nThe same total, squared:\n\n" + fenced(scale["nonlinear_refused"])),
        },
        args.check,
        "python3 validation/scripts/render_composite_scores.py",
    )


if __name__ == "__main__":
    main()
