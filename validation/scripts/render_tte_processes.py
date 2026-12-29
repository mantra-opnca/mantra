#!/usr/bin/env python3
"""Render `validation/tte_processes` (issue #401) from its reports: `README.md` and its figure from
the full study, `README.smoke.md` from the smoke slice.

    python3 validation/scripts/render_tte_processes.py [ROOT] [--check] [--mode smoke|full]

Fails when a criterion the report recorded no longer holds.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tte_process_evidence as study  # noqa: E402
import tte_process_oracle as oracle  # noqa: E402
from evidence_tier import check_readme_blocks, report_path, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

LAYER = study.LAYER
RECIPE = "on-demand tte-processes"
TITLE = "Event processes: delayed entry, recurrence, assessments, competing causes"
LABEL = {
    "entrant": "delayed entry, entrant population",
    "origin": "delayed entry, origin population",
    "recurrent_total": "recurrent, total time",
    "recurrent_gap": "recurrent, gap time",
    "assessed": "assessed (interval-censored)",
    "causes": "competing causes",
}
WRONG = {
    "ignored_entry": "entry ignored",
    "unselected_frailty": "frailty of the unselected population",
    "summed_first_event_terms": "a first-event term per event",
    "total_clock": "total-time clock",
    "event_at_the_upper_visit": "event imputed at the later visit",
    "cumulative_shares": "cause by cumulative hazard share",
}


def signed(value, digits=3):
    return f"{value:+.{digits}f}"


def blocks(report):
    arms = report["arms"]
    objective = table(
        ["arm", "largest relative difference", "wrong likelihood", "its difference at the truth"],
        ["---", "---:", "---", "---:"],
        [[LABEL[a], f"{max(p['relative'] for p in r['objective']):.1e}",
          WRONG[r["wrong_implementation"]],
          f"{r['objective'][0]['wrong'] - r['objective'][0]['reference']:+.1f} nats"]
         for a, r in arms.items()])
    recovery = table(
        ["arm", "planned", "fitted", "converged", "largest difference from the reference estimate",
         "parameter", "mean log error", "SE", "RMSE (log)", "shift under the wrong likelihood"],
        ["---", "---:", "---:", "---:", "---:", "---", "---:", "---:", "---:", "---:"],
        [[LABEL[a] if i == 0 else "", *([r["fits"][k] for k in ("planned", "fitted", "converged")]
          + [f"{r['fits']['against_reference']:.1e}"] if i == 0 else [""] * 4), f"`{name}`",
          signed(b["mean_log_error"]), f"{b['standard_error']:.3f}" if "standard_error" in b else "-",
          f"{b['rmse_log']:.3f}", signed(r["fits"]["wrong_shift"][name]["mean_log_shift"])]
         for a, r in arms.items() for i, (name, b) in enumerate(r["fits"]["bias"].items())])
    rows = []
    for a, r in arms.items():
        s = r["simulation"]
        tests = ([f"times: KS p = {s['ks_p']:.2f}"] if "ks_p" in s else
                 [f"events found at the first visit: z = {s['first_visit_z']:+.2f}"])
        control = "-"
        if "count_p" in s:
            tests.append(f"events per subject: p = {s['count_p']:.2f}")
            control = f"frailty redrawn at each event: p = {s['redrawn_frailty_p']:.0e}"
        if "cause_z" in s:
            tests.append(f"causes: z = {s['cause_z']:+.2f}")
            control = f"cumulative shares: z = {s['cumulative_share_z']:+.1f}"
        rows.append([LABEL[a], s["replicates"], s["failures"], "; ".join(tests), control])
    simulation = table(["arm", "replicates", "failures", "against the exact law", "control"],
                       ["---", "---:", "---:", "---", "---"], rows)
    r_side = report.get("r_survival")
    curves = []
    for a, r in arms.items():
        worst = max(
            max(abs(x - y) for x, y in zip(p["observed_bounds"], p["reference_bounds"]))
            if "reference_bounds" in p else abs(p["observed"] - p["reference"])
            for p in r["vpc"]["points"])
        curves.append([LABEL[a], f"`{r['vpc']['quantity']}`", f"`{r['vpc']['estimator']}`",
                       f"{worst:.0e}",
                       f"{r_side['largest_difference'][a]:.0e}" if r_side else "not run"])
    vpc = table(["arm", "quantity", "estimator", "largest difference from the reference",
                 "from R `survival`"], ["---", "---", "---", "---:", "---:"], curves)
    if r_side:
        vpc += f"\n\nR's side: {r_side['r']}, `survival` {r_side['survival']}."
    return {"objective": objective, "recovery": recovery, "simulation": simulation, "curves": vpc}


def figure(root, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as ds

    ds.use()
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
    for ax, (arm, r) in zip(axes.flat, report["arms"].items()):
        names = oracle.names(arm)
        for i, name in enumerate(names):
            for key, offset, color, label in (("estimate", 0.16, ds.TEAL, "MANTRA `fit`"),
                                              ("wrong", -0.16, ds.ORANGE, "wrong likelihood")):
                values = [math.log2(x[key][name] / oracle.TRUTH[name]) for x in r["fits"]["rows"]
                          if key in x]
                shown = [max(-4.0, min(4.0, v)) for v in values]
                ax.scatter(shown, [i + offset] * len(shown), s=14, alpha=0.45, color=color,
                           linewidth=0, label=label if i == 0 else None)
        ax.axvline(0.0, color=ds.TEXT_MUTED, linewidth=1)
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_xlim(-4.2, 4.2)
        wrong = WRONG[r["wrong_implementation"]]
        ax.set_title(f"{LABEL[arm]}\nwrong: {wrong}", fontsize=9)
        ax.grid(True, axis="x")
    for ax in axes[1]:
        ax.set_xlabel("log2(estimate / truth), held to ±4")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    (root / LAYER / "assets").mkdir(exist_ok=True)
    fig.savefig(root / LAYER / "assets/recovery.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads(report_path(root / LAYER / "reports", "processes", args.mode).read_text())
    found = study.problems(report)
    if found:
        raise SystemExit("tte processes: " + "; ".join(found))
    arguments = (root / LAYER, args.mode, blocks(report), TITLE, RECIPE)
    if args.check:
        check_readme_blocks(*arguments, Path(__file__).name)
        return
    splice_readme_blocks(*arguments)
    if args.mode == "full":
        figure(root, report)


if __name__ == "__main__":
    main()
