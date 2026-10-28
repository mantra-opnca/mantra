#!/usr/bin/env python3
"""Render `validation/prior_moment_gaussian/README.md` from `reports/prior_moment_pilot.json` (issue #222,
the PriorMomentGaussianContinuous research pilot), and draw its figure.

The page states the preregistered outcome, so this fails when the report no longer supports it:

- the report is stamped at a clean tree;
- the decision is the one the preregistered rule gives from the report's own gate rows;
- every scenario named in the preregistration is present, with its reference resolution stated.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_prior_moment_gaussian.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

METHODS = ["FO", "CFO", "PM3", "PM5", "LAP"]
NAMES = {
    "FO": "FO law",
    "CFO": "conditional FO law",
    "PM3": "prior-moment, 3 points",
    "PM5": "prior-moment, 5 points",
    "LAP": "Laplace",
}


def fail(message):
    raise SystemExit(f"prior_moment_gaussian: {message}")


def num(value, digits=3):
    if value is None:
        return "n/a"
    if value == 0:
        return "0"
    if abs(value) >= 1e-2 and abs(value) < 1e4:
        return f"{value:.{digits}g}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def pct(value):
    return "n/a" if value is None else f"{100 * value:+.1f}%"


def decision(gates):
    accuracy = all(gates[k]["pass"] for k in ["A1", "A2", "A3", "A4"])
    if accuracy and gates["C1"]["pass"]:
        return "promote"
    return "research_only" if gates["A1"]["pass"] else "no_use"


def draw(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    scenarios = list(report["scenarios"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    width = 0.16
    for i, m in enumerate(METHODS):
        xs = [k + (i - 2) * width for k in range(len(scenarios))]
        m1 = [report["scenarios"][s]["methods"][m]["M1_median"] or 0 for s in scenarios]
        axes[0].bar(xs, m1, width, label=NAMES[m], color=dashboard_style.SERIES[i % 5])
        rec = []
        for s in scenarios:
            r = report["scenarios"][s]["methods"][m]["M2_median_relative_error"]
            vals = [abs(v) for k, v in r.items() if v is not None and not k.startswith("SIGMA")]
            rec.append(sorted(vals)[len(vals) // 2] if vals else 0)
        axes[1].bar(xs, rec, width, label=NAMES[m], color=dashboard_style.SERIES[i % 5])
    for ax, title in zip(axes, ["median |own term - reference| per subject at the truth (nats)",
                                "median |relative error| over fixed effects and Omega variances"]):
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(scenarios, rotation=25, ha="right")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(METHODS), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path.with_suffix(".svg"))
    fig.savefig(path.with_suffix(".png"), dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "prior_moment_gaussian"
    report = json.loads((layer / "reports" / "prior_moment_pilot.json").read_text())
    prereg = json.loads((layer / "preregistration.json").read_text())
    if report.get("working_tree_dirty") is not False or not report.get("head"):
        fail("the report is not stamped at a clean tree")
    gates = report["gates"]
    if decision(gates) != gates["decision"]:
        fail(f"the report's decision {gates['decision']} is not the rule's {decision(gates)}")
    names = [s["id"] for s in prereg["scenarios"]]
    if list(report["scenarios"]) != names:
        fail(f"the report's scenarios {list(report['scenarios'])} are not the preregistered {names}")

    sc = report["scenarios"]
    reference = table(
        ["scenario", "replicates", "reference vs two more points (worst subject, nats)", "resolved",
         "reference vs the generator's own integral (worst, nats)"],
        ["---", "---:", "---:", "---", "---:"],
        [[f"`{s}`", str(v["replicates"]), num(v["reference_resolution_max"]), "yes" if v["reference_resolved"] else "**no**",
          num(v["reference_vs_generator_max"])] for s, v in sc.items()])
    m1 = table(["scenario", *[NAMES[m] for m in METHODS]], ["---", *[":---:"] * len(METHODS)],
               [[f"`{s}`" + ("" if v["reference_resolved"] else " (unresolved)"),
                 *[f"{num(v['methods'][m]['M1_median'])} / {num(v['methods'][m]['M1_p90'])}" for m in METHODS]]
                for s, v in sc.items()])
    m3 = table(["scenario", *[NAMES[m] for m in METHODS if m != "LAP"]], ["---", *["---:"] * 4],
               [[f"`{s}`" + ("" if v["reference_resolved"] else " (unresolved)"),
                 *[(lambda d: "n/a" if d["mean"] is None else f"{d['mean']:+.2f} ± {d['se']:.2f}")(v["methods"][m]["M3_held_out_vs_LAP_per_100"])
                   for m in METHODS if m != "LAP"]] for s, v in sc.items()])
    recovery_rows = []
    for s, v in sc.items():
        for k in v["methods"]["LAP"]["M2_median_relative_error"]:
            recovery_rows.append([f"`{s}`", f"`{k}`", *[pct(v["methods"][m]["M2_median_relative_error"][k]) for m in METHODS]])
    recovery = table(["scenario", "parameter", *[NAMES[m] for m in METHODS]], ["---", "---", *["---:"] * len(METHODS)],
                     recovery_rows)
    coverage_rows = []
    for s, v in sc.items():
        for k in v["methods"]["LAP"]["M4_coverage_90"]:
            coverage_rows.append([f"`{s}`", f"`{k}`", *[num(v["methods"][m]["M4_coverage_90"][k], 2) for m in METHODS]])
    coverage = table(["scenario", "parameter", *[NAMES[m] for m in METHODS]], ["---", "---", *["---:"] * len(METHODS)],
                     coverage_rows)
    cost = table(["scenario", *[NAMES[m] for m in METHODS]], ["---", *["---:"] * len(METHODS)],
                 [[f"`{s}`", *[f"{num(v['methods'][m]['M6_median_wall_seconds'])} s ({v['methods'][m]['failed']} failed, "
                               f"{v['methods'][m]['unconverged']} unconverged of {v['methods'][m]['fits']})" for m in METHODS]]
                  for s, v in sc.items()])
    gate_rows = [
        ["A1 moment improvement over FO", "pass" if gates["A1"]["pass"] else "**fail**",
         "; ".join(f"`{r['scenario']}` PM3 {num(r['PM3'])} vs FO {num(r['FO'])}" for r in gates["A1"]["rows"])],
        ["A2 held-out within 1 nat/100 of Laplace", "pass" if gates["A2"]["pass"] else "**fail**",
         "; ".join(f"`{r['scenario']}` {r['PM3_minus_LAP']:+.2f}" for r in gates["A2"]["rows"])],
        ["A3 calibration in [0.80, 0.97]", "pass" if gates["A3"]["pass"] else "**fail**",
         f"{gates['A3']['scenarios_in_range']} of {gates['A3']['of']} scenarios"],
        ["A4 failures at most FO's + 5 points", "pass" if gates["A4"]["pass"] else "**fail**",
         "; ".join(f"`{r['scenario']}` {r['PM3']:.2f} vs {r['FO']:.2f}" for r in gates["A4"]["rows"])],
        ["C1 time at most Laplace's", "pass" if gates["C1"]["pass"] else "**fail**",
         "; ".join(f"`{r['scenario']}` {num(r['PM3'])} s vs {num(r['LAP'])} s" for r in gates["C1"]["rows"])],
    ]
    gate_table = table(["gate", "outcome", "rows"], ["---", "---", "---"], gate_rows)
    g3 = gates["G3"]
    outcome = (f"**Decision: `{gates['decision']}`** under the preregistered rule. The G3 trigger "
               f"{'recommends' if g3['recommend_issue'] else 'does **not** recommend'} opening the geometry-adapted-integral issue: "
               f"the curvature diagnostic's Spearman correlation with PM3's per-subject log-density error is "
               f"{num(g3['spearman_pooled'], 2)} pooled "
               f"({', '.join(f'`{k}` {num(v, 2)}' for k, v in g3['spearman_by_scenario'].items())}), so it "
               f"{'does' if g3['curvature_predicts'] else 'does not'} predict where the error occurs, but the trigger "
               f"also requires A1 to pass.")
    stamp = f"Computed at `{report['head'][:10]}` (clean tree), {sum(v['replicates'] for v in sc.values())} replicates."
    path = layer / "README.md"
    if not args.check:
        (layer / "assets").mkdir(exist_ok=True)
        draw(report, layer / "assets" / "prior_moment_pilot")
    render(path, {"stamp": stamp, "outcome": outcome, "gates": gate_table, "reference": reference, "m1": m1, "m3": m3,
                  "recovery": recovery, "coverage": coverage, "cost": cost}, args.check,
           "python3 validation/scripts/render_prior_moment_gaussian.py")


if __name__ == "__main__":
    main()
