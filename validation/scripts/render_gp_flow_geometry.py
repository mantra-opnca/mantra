#!/usr/bin/env python3
"""Render `validation/gp_flow_geometry/`'s pages and figures (issue #337) from its reports: the smoke
page, and the generated blocks of README.md. `--check` writes nothing and fails when a page is out of
date.

    python3 validation/scripts/render_gp_flow_geometry.py [ROOT] [--check] [--mode smoke|full]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import STAMP, asset_name, asset_path, readme_path, report_path, smoke_notice  # noqa: E402
from readme_blocks import render, table  # noqa: E402

COMMAND = "render_gp_flow_geometry.py"
LEFT, RIGHT = "---", "---:"
ARMS = {"gp": "Gaussian process", "gp_held": "Gaussian process, others held", "mean_field": "Mean field",
        "mean_field_held": "Mean field, others held", "gp_unanchored": "Process, no anchor", "spline": "Cubic spline",
        "network": "Network", "linear": "No correction", "mechanism": "True mechanism"}
SCENARIOS = {"prior_draw": "Draws of the prior", "zero": "Nothing omitted", "saturable": "Saturable elimination",
             "smooth": "Fixed smooth curve", "outside": "Steep drop, outside the basis",
             "sparse": "Saturable, one dose and 4 samples"}
CHECKS = {"numerics": "Largest prediction difference, residual SDs, below",
          "coverage": "Lowest coverage of the 90% intervals, at least",
          "zero_loss": "Log density per record against no correction, nothing omitted, at least",
          "identifiability": "Share of data sets flagged: sparse above, rich not above",
          "predictive_gain": "Gain per record over no correction under a saturable truth, interval above",
          "natural_saving": "Evaluations saved by natural steps, at least"}


def n(v, digits=3):
    return "none" if v is None or not math.isfinite(v) else f"{v:.{digits}g}"


def pct(v):
    return "none" if v is None else f"{100 * v:.1f}%"


def gain(g):
    if g["mean"] is None:
        return "none"
    return f"{g['mean']:+.3f}" + (f" ({g['interval'][0]:+.3f} to {g['interval'][1]:+.3f})" if g["interval"] else "")


def value_of(name, check):
    v = check["value"]
    if name == "coverage":
        return ", ".join(f"{k} {pct(x)}" for k, x in v.items())
    if name in ("zero_loss", "predictive_gain"):
        return gain(v)
    if name == "identifiability":
        return f"sparse {pct(v['sparse'])}, rich {pct(v['saturable'])}"
    return pct(v) if name == "natural_saving" else n(v, 3)


def decision(report):
    d = report["decision"]
    rows = [[CHECKS[k], n(c["margin"], 3), value_of(k, c), "yes" if c["met"] else "no"] for k, c in d["checks"].items()]
    specific = "; ".join(f"{SCENARIOS[k].lower()} {gain(g)}" for k, g in d["process_specific"]["value"].items())
    return "\n\n".join([
        f"**Decision by the protocol's rule: {'go' if d['decision'] == 'go' else 'no-go'}.**",
        table(["Check", "Margin", "Found", "Met"], [LEFT, RIGHT, RIGHT, LEFT], rows),
        f"The process against the spline, log density per held-out record: {specific}. By the "
        f"rule a claim for the kernel itself is {'supported' if d['process_specific']['met'] else 'not supported'}."])


def scenario_table(report):
    rows = []
    for name, s in report["summary"]["scenarios"].items():
        for arm, a in s["arms"].items():
            held = a.get("heldout", {})
            cover = a.get("coverage", {})
            b = a.get("bias_percent", {})
            rows.append([SCENARIOS[name], ARMS[arm], f"{a['attempted'] - a['failed']} of {a['attempted']}",
                         str(a["converged"]), *(n(held.get(g), 3) for g in ("single_100", "single_300", "repeated_200", "single_600")),
                         *(pct(cover[q]["of_all"]) if cover else "" for q in ("field", "log_rate", "auc", "trough")),
                         f"{b['KREF']:+.0f}" if b else "", f"{b['omega_k']:+.0f}" if b else "",
                         n(a.get("median_seconds"), 2)])
    return table(["Truth", "Arm", "Fitted", "Converged", "100 mg", "300 mg", "200 mg repeated", "600 mg", "Correction",
                  "Log rate", "AUC", "Trough", "KREF bias, %", "SD of k bias, %", "Median s"],
                 [LEFT, LEFT] + [RIGHT] * 13, rows)


def gain_table(report):
    rows = []
    for name, s in report["summary"]["scenarios"].items():
        for pair, g in s["gains"].items():
            a, b = pair.split(" over ")
            rows.append([SCENARIOS[name], f"{ARMS[a]} over {ARMS[b][0].lower() + ARMS[b][1:] if not ARMS[b].startswith('Gauss') else ARMS[b]}", str(g["trained"]["n"]), gain(g["trained"]),
                         gain(g["extrapolated"])])
    return table(["Truth", "Pair", "Data sets", "Trained range", "600 mg"], [LEFT, LEFT, RIGHT, RIGHT, RIGHT], rows)


def plug_in_table(report):
    rows = [[SCENARIOS[name], ARMS[arm], str(g["n"]), gain(g)] for name, s in report["summary"]["scenarios"].items()
            for arm, g in s["plug_in_gain"].items()]
    return table(["Truth", "Arm", "Data sets", "Gain per record of averaging over the posterior"],
                 [LEFT, LEFT, RIGHT, RIGHT], rows)


def reference_table(report):
    r = report["summary"].get("reference")
    if not r or not r["quantities"]:
        return "No data set had a usable reference posterior."
    names = {"field": "Correction", "auc": "Typical AUC", "trough": "Typical trough"}
    rows = [[names[q], pct(v["reference_coverage"]), *(x for arm in ("gp_held", "mean_field_held") for x in (
        (pct(v[arm]["coverage"]), n(v[arm]["median_sd_ratio"], 3)) if arm in v else ("none", "none")))]
            for q, v in r["quantities"].items()]
    return f"{r['usable']} of {r['attempted']} data sets have a reference of enough effective draws.\n\n" + table(
        ["Quantity", "Exact posterior holds", "Structured holds", "Its SD over the exact", "Mean field holds",
         "Its SD over the exact "], [LEFT] + [RIGHT] * 5, rows)


def geometry_table(report):
    rows = []
    for name, s in report["summary"]["scenarios"].items():
        a = s["arms"].get("gp", {})
        if "median_spectrum" not in a:
            continue
        i = a["informed_directions"]
        top = lambda k: ", ".join(n(v, 2) for v in a["median_spectrum"][k][:4])
        rows.append([SCENARIOS[name], top("unadjusted"), top("adjusted"), n(float(np.median(i["unadjusted"])), 2),
                     n(float(np.median(i["adjusted"])), 2), pct(float(np.mean([v < 2 for v in i["adjusted"]])))])
    return table(["Truth", "Four largest, unadjusted", "Four largest, adjusted", "Informed, unadjusted",
                  "Informed, adjusted", "Flagged"], [LEFT] + [RIGHT] * 5, rows)


def evidence_table(report):
    rows = report["summary"].get("evidence", [])
    if not rows:
        return "None was estimated."
    out = []
    for arm in ("gp", "spline", "network"):
        own = [r for r in rows if arm in r]
        usable = [r for r in own if r[arm]["negative_log_evidence"] is not None]
        diff = [r[arm]["negative_log_evidence"] - r["gp"]["negative_log_evidence"] for r in usable
                if r.get("gp", {}).get("negative_log_evidence") is not None]
        if usable:
            out.append([ARMS[arm], f"{len(usable)} of {len(own)}",
                        n(float(np.median([r[arm]["effective_sample_size"] for r in usable])), 3),
                        n(float(np.median([r[arm]["bound"] - r[arm]["negative_log_evidence"] for r in usable])), 2),
                        "reference" if arm == "gp" else f"{np.median(diff):+.2f}"])
    return table(["Arm", "Data sets", "Median effective draws", "Bound less evidence, nats", "-ln evidence less the process's"],
                 [LEFT] + [RIGHT] * 4, out)


def update_text(report):
    u = report["summary"].get("updates")
    if not u:
        return "Not run."
    m = u["median"]
    return (f"A search that never came within the gap counts every evaluation it used. {u['attempted'] - u['failed']} of {u['attempted']} data sets: natural steps came within the gap of the better "
            f"end in a median of {n(m['natural'], 3)} evaluations, L-BFGS in {n(m['ordinary'], 3)}; not reached in "
            f"{u['never']['natural']} and {u['never']['ordinary']}.")


def scaling_table(report):
    rows = [[str(s["features"]), str(s["subjects"]), str(s["records"]), str(s["draws"]),
             *((n(s["seconds"], 3), str(s["evaluations"]), n(s["seconds"] / s["evaluations"], 2)) if s["status"] == "ok"
               else ("refused", "", ""))]
            for s in sorted(report["summary"]["scaling"], key=lambda s: (s["records"], s["features"]))]
    return table(["Features", "Subjects", "Records", "Draws", "Seconds, one thread", "Evaluations", "Seconds each"],
                 [RIGHT] * 7, rows) + "".join(
        f"\n\n{s['features']} features: {s['reason']}." for s in sorted(
            report["summary"]["scaling"], key=lambda s: s["features"]) if s["status"] != "ok")


def tail_table(found):
    """The post hoc second scoring beside the recorded gains."""
    rows = [[SCENARIOS[s], " over ".join(ARMS[a] for a in pair.split(" over ")), str(g["recorded"]["n"]), gain(g["recorded"]),
             *map(gain, g["again"]), " and ".join(f"{v:+.3f}" for v in g["median"])]
            for s, x in found["gains"].items() for pair, g in x.items()]
    return table(["Truth", "Pair", "Data sets", "Recorded", "Again, first draws", "Again, second draws", "Medians"],
                 [LEFT, LEFT] + [RIGHT] * 5, rows)


def failure_text(report):
    rows = [f"- {SCENARIOS[s]}, {ARMS[a]}: {v['failed']}; {'; '.join(v['reasons'])}"
            for s, x in report["summary"]["scenarios"].items() for a, v in x["arms"].items() if v["failed"]]
    return "Failed fits, each a miss in every coverage:\n\n" + "\n".join(rows) if rows else "No fit failed."


def pictures(mode):
    return "\n\n".join([
        f"![The correction recovered from one data set, by arm](assets/{asset_name('recovered', 'png', mode)})",
        f"![Gains by data set, coverage by quantity, and what the data say of the correction](assets/{asset_name('study', 'png', mode)})"])


def blocks(report, mode):
    return {
        "decision": f"Computed at {describe(report)}.\n\n" + decision(report), "figures": pictures(mode),
        "scenarios": scenario_table(report) + "\n\n" + failure_text(report), "gains": gain_table(report),
        "plug-in": plug_in_table(report), "reference": reference_table(report), "geometry": geometry_table(report),
        "evidence": evidence_table(report), "updates": update_text(report) + "\n\n" + scaling_table(report)}


TITLES = {"decision": "Decision", "figures": "Figures", "scenarios": "Every arm", "gains": "Paired gains",
          "plug-in": "Averaging over the posterior", "reference": "Against the exact posterior",
          "geometry": "What the data determine", "evidence": "Evidence", "updates": "Natural steps and cost"}


def smoke_page(report):
    found = blocks(report, "smoke")
    return "\n\n".join([STAMP.format(mode="smoke"), "# Shared-field variational study: smoke run (issue #337)",
                        smoke_notice("gp-flow-geometry").strip(),
                        "Two data sets a scenario, to show that every arm and figure works. The numbers are no result.",
                        *(part for k, body in found.items() for part in (f"## {TITLES[k]}", body))]) + "\n"


# ------------------------------------------------------------------------------------------------


def figures(report, assets, mode):
    import dashboard_style as style
    import gp_flow_geometry_reference as ref
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.use()
    assets.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((Path(__file__).resolve().parents[1] / "gp_flow_geometry/protocol.json").read_text())
    colours = {"gp": style.TEAL, "spline": style.ORANGE, "network": style.PURPLE, "gp_held": style.TEAL,
               "mean_field_held": style.PINK, "mean_field": style.PINK, "gp_unanchored": style.BLUE,
               "linear": style.TEXT_MUTED, "mechanism": style.BLUE}
    note = "SMOKE RUN: two data sets a scenario, not a result"

    # One data set: the log rate each basis recovers, with its interval, and the typical exposures.
    example = report["example"]["arms"]
    drawn, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    points = np.array(protocol["field_points"]) * ref.CREF
    grid = np.linspace(0, 13, 100)
    truth = np.log(protocol["model"]["KREF"]) - np.log1p(grid / 6)
    for axis, arm in zip(axes, ("gp", "spline", "network")):
        axis.plot(grid, truth, color=style.TEXT_LIGHT, lw=2, ls="--")
        a = example.get(arm, {})
        if a.get("status") == "ok":
            i = a["intervals"]["log_rate"]
            axis.fill_between(points, i["low"], i["high"], color=colours[arm], alpha=0.25)
            axis.plot(points, i["median"], "o-", color=colours[arm], lw=2)
        if example["linear"]["status"] == "ok":
            axis.axhline(math.log(example["linear"]["psi"]["KREF"]), color=style.TEXT_MUTED, lw=1.6, ls=":")
        axis.set(title=ARMS[arm], xlabel="Concentration, mg/L")
        axis.grid(True)
    axes[0].set_ylabel("Log elimination rate, ln(1/h)")
    drawn.legend(handles=[
        Line2D([], [], color=style.TEXT_LIGHT, lw=2, ls="--", label="Truth: saturable elimination"),
        Line2D([], [], color=style.TEXT_LIGHT, marker="o", lw=2, label="Posterior median (panel's colour)"),
        plt.Rectangle((0, 0), 1, 1, color=style.TEXT_LIGHT, alpha=0.25, label="90% interval, other parameters fixed"),
        Line2D([], [], color=style.TEXT_MUTED, lw=1.6, ls=":", label="Fit without a correction")],
        loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4)
    if mode == "smoke":
        drawn.text(0.5, 1.0, note, ha="center", va="bottom", fontsize=13, color=style.ORANGE)
    drawn.tight_layout()
    drawn.savefig(asset_path(assets, "recovered", "png", mode), dpi=130, bbox_inches="tight")
    plt.close(drawn)

    summary = report["summary"]
    drawn, (left, middle, right) = plt.subplots(1, 3, figsize=(23, 7.5), width_ratios=(1.25, 1, 1))
    rows = [(s, pair, g) for s, x in summary["scenarios"].items() for pair, g in x["gains"].items()
            if pair in ("gp over linear", "spline over linear", "network over linear", "mechanism over linear")]
    for k, (s, pair, g) in enumerate(rows):
        arm = pair.split(" over ")[0]
        for part, filled, shift in (("trained", True, -0.14), ("extrapolated", False, 0.14)):
            if g[part]["mean"] is None:
                continue
            if g[part]["interval"]:
                left.plot(g[part]["interval"], [k + shift] * 2, color=colours[arm], lw=2)
            left.plot(g[part]["mean"], k + shift, "o", ms=8, mew=2, color=colours[arm], mfc=colours[arm] if filled else "none")
    left.axvline(0, color=style.TEXT_MUTED, lw=1.2)
    left.set_xscale("symlog", linthresh=0.1)
    ticks = [-100, -10, -1, -0.1, 0, 0.1, 1, 10, 100]
    low, high = left.get_xlim()
    left.set_xticks([t for t in ticks if low <= t <= high], [f"{t:g}" for t in ticks if low <= t <= high])
    left.set_xticks([], minor=True)
    left.set_yticks(range(len(rows)), [SCENARIOS[s] for s, _, _ in rows])
    left.invert_yaxis()
    left.set(xlabel="Log predictive density per held-out record,\nless the fit without a correction",
             title="What a correction gains")
    left.grid(True, axis="x")
    left.legend(handles=[
        *(Line2D([], [], ls="", marker="o", ms=8, color=colours[a], label=ARMS[a]) for a in ("gp", "spline", "network", "mechanism")),
        Line2D([], [], ls="", marker="o", ms=8, color=style.TEXT_LIGHT, label="Trained range"),
        Line2D([], [], ls="", marker="o", ms=8, mew=2, mfc="none", color=style.TEXT_LIGHT, label="600 mg, outside it")],
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    quantity = {"field": "o", "log_rate": "D", "auc": "s", "trough": "^"}
    names = {"field": "Correction", "log_rate": "Log rate", "auc": "Typical AUC", "trough": "Typical trough"}
    rows = [(s, arm, a["coverage"]) for s, x in summary["scenarios"].items() for arm, a in x["arms"].items() if "coverage" in a]
    for k, (_, arm, cover) in enumerate(rows):
        for q, mark in quantity.items():
            middle.plot(100 * cover[q]["of_all"], k, mark, ms=8, color=colours[arm], alpha=0.9)
    middle.axvspan(85, 95, color=style.GRID_COLOR, zorder=0)
    middle.axvline(90, color=style.TEXT_MUTED, lw=1.2)
    middle.set_yticks(range(len(rows)), [f"{SCENARIOS[s]}: {ARMS[a]}" for s, a, _ in rows], fontsize=9.5)
    middle.invert_yaxis()
    middle.set(xlabel="Truth inside the 90% interval, % of data sets", title="Coverage, failures as misses")
    middle.grid(True, axis="x")
    middle.legend(handles=[*(Line2D([], [], ls="", marker=m, ms=8, color=style.TEXT_LIGHT, label=names[q])
                             for q, m in quantity.items()),
                           plt.Rectangle((0, 0), 1, 1, color=style.GRID_COLOR, label="Within 5 points of 90%")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

    shades = dict(zip(SCENARIOS, (style.TEAL, style.TEXT_MUTED, style.ORANGE, style.BLUE, style.PURPLE, style.PINK)))
    for s, x in summary["scenarios"].items():
        spectrum = x["arms"].get("gp", {}).get("median_spectrum")
        if spectrum:
            for k, ls in (("adjusted", "-"), ("unadjusted", ":")):
                v = np.maximum(spectrum[k], 1e-4)
                right.plot(range(1, len(v) + 1), v, ls, marker="o", ms=5, color=shades[s], lw=2)
    right.axhline(1, color=style.TEXT_LIGHT, ls="--", lw=1.2)
    right.set(yscale="log", xlabel="Direction of the correction", ylabel="First-order marginal information, prior precisions",
              title="What the data say of the correction")
    right.grid(True)
    right.legend(handles=[
        *(Line2D([], [], color=shades[s], lw=2, label=SCENARIOS[s]) for s, x in summary["scenarios"].items() if "gp" in x["arms"]),
        Line2D([], [], color=style.TEXT_LIGHT, lw=2, label="KREF, V and KA adjusted for"),
        Line2D([], [], color=style.TEXT_LIGHT, lw=2, ls=":", label="Not adjusted"),
        Line2D([], [], color=style.TEXT_LIGHT, ls="--", label="As much as the prior")],
        loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    if mode == "smoke":
        drawn.text(0.5, 1.0, note, ha="center", va="bottom", fontsize=13, color=style.ORANGE)
    drawn.tight_layout()
    drawn.savefig(asset_path(assets, "study", "png", mode), dpi=130, bbox_inches="tight")
    plt.close(drawn)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "full"), help="one page alone; both by default")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/gp_flow_geometry"
    for mode in ("smoke", "full"):
        source = report_path(layer / "reports", "study", mode)
        if args.mode not in (None, mode) or not source.exists():
            continue
        report = json.loads(source.read_text())
        if not args.check:
            figures(report, layer / "assets", mode)
        target = readme_path(layer, mode)
        if mode == "full":
            tail = json.loads((layer / "reports/tail_check.json").read_text())
            render(target, blocks(report, mode) | {"tail-check": tail_table(tail)}, args.check, COMMAND)
        elif not args.check:
            target.write_bytes(smoke_page(report).encode())
        elif not target.exists() or target.read_text() != smoke_page(report):
            raise SystemExit(f"{target} is out of date; run {COMMAND}")


if __name__ == "__main__":
    main()
