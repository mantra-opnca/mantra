"""Post hoc: assign the Huang pilot's near-dose samples to a side of the dose and rescore (#448).

A digitized marker a few hundredths of a day from a bolus can sit on the wrong side of it. The
side of each sample within 0.1 day of a dose comes from the article's sampling schedule and from
the samples of its own cluster, never from a model. Nothing is refitted.
"""
import json
from pathlib import Path

import huang_pk as pk
import neural_published_huang as h
import numpy as np

# Takahashi et al. (2020), Materials and methods, "Assessments", in the article's words.
SCHEDULE_TEXT = (
    "Pharmacokinetic samples were collected on Cycle 1 Day 1 predose, end of infusion (EOI), 30 min "
    "post-EOI, and 2, 4, 24 (Day 2), 48 (Day 3), and 72 (Day 4) hours postdose. On Cycle 1 Day 8, PK "
    "samples were collected predose and at the EOI. On Cycle 1 Day 15, PK samples were collected "
    "predose, EOI, 30 min post-EOI, and 2, 4, 24 (Day 16), 48 (Day 17), 72 (Day 18), and 168 (Day 22) "
    "hours postdose.")
TEXT_SOURCE = dict(url="https://pmc-oa-opendata.s3.amazonaws.com/PMC7340645.1/PMC7340645.1.txt",
                   sha256="351bf64bda83219031fcfebe4076bc935490442324e31534cd6d0dbb2df970bf",
                   holds="the article's text; read, not committed")
# Same-day samples of each dose, in the schedule's order. The day 1 predose sample precedes any
# drug: it has no place on the figure's logarithmic axis and no marker.
SAME_DAY = {0.: ["EOI", "EOI + 30 min", "2 h", "4 h"],
            7.: ["predose", "EOI"],
            14.: ["predose", "EOI", "EOI + 30 min", "2 h", "4 h"]}
LATER = {0.: 3, 7.: 0, 14.: 4}  # 24, 48, 72 and (day 15 only) 168 h
INFUSION = .5 / 24.
# Days after the start of a 30-minute infusion. The article does not say whether "2 h" and "4 h"
# count from the start or the end of the infusion, so those samples keep their digitized times.
NOMINAL = {"EOI": INFUSION, "EOI + 30 min": 2 * INFUSION}
CLUSTER, BAND, LEFT = .25, .1, 1e-6
TROUGH_RATIO = .5
KEYS = ["TAb/A", "TAb/B", "ADC/A", "ADC/B", "fMMAE/A", "fMMAE/B"]
LABELS = {"fixed": "PK, fixed", "relative": "PK, combined",
          "fixed-central": "Central only, fixed", "relative-central": "Central only, combined",
          "joint-cli": "Joint neural, CLI", "joint-custom": "Joint neural, Rust Eq. 7",
          "joint-numpy": "Joint neural, NumPy", "separate-cli": "Separate neural, CLI",
          "separate-custom": "Separate neural, Rust Eq. 7", "separate-numpy": "Separate neural, NumPy"}
VARIANTS = ("original", "side_only", "assigned")


def assign(data):
    """One row per digitized sample. Raises when the schedule and the markers do not settle a side."""
    rows = []
    for key in KEYS:
        s, arm = key.split("/")
        points = h.observed_nm(data, s, arm, h.START, 99.)
        if len(points) > 18:
            raise ValueError(f"{key}: more markers than the schedule has samples")
        used = np.zeros(len(points), bool)
        for dose, slots in SAME_DAY.items():
            ix = np.flatnonzero(np.abs(points[:, 0] - dose) < CLUSTER)
            used[ix] = True
            later = np.sum((points[:, 0] >= dose + CLUSTER) & (points[:, 0] < (dose + 7 - CLUSTER if dose < 14 else 99.)))
            if len(ix) > len(slots) or later != LATER[dose]:
                raise ValueError(f"{key} day {dose:g}: markers do not fit the schedule")
            complete = len(ix) == len(slots)
            pre = None
            if "predose" in slots:
                if s == "fMMAE":
                    # Released payload does not jump at a dose: only the order in time is used.
                    pre = ix[0]
                    if not (points[pre, 0] < dose <= points[ix[1], 0]):
                        raise ValueError(f"{key} day {dose:g}: predose sample not settled by time order")
                    reason = "released analyte: the earliest of the cluster, and the only one before the dose"
                else:
                    # A dosed analyte is at its trough before the infusion and well above it after.
                    order = ix[np.argsort(points[ix, 1])]
                    pre = order[0]
                    if points[pre, 1] > TROUGH_RATIO * points[order[1], 1]:
                        raise ValueError(f"{key} day {dose:g}: no sample stands out as the trough")
                    reason = (f"dosed analyte: the cluster's lowest concentration, "
                              f"{points[pre, 1] / points[order[1], 1]:.2f} of the next lowest")
            post = [i for i in ix if i != pre]
            names = [x for x in slots if x != "predose"]
            for i in ix:
                t, y = points[i]
                row = dict(curve=key, index=int(i), dose_day=dose, time=float(t), nM=float(y), cluster_complete=bool(complete),
                           within_band=bool(abs(t - dose) <= BAND), digitized_side="pre" if t < dose else "post")
                if i == pre:
                    row.update(side="pre", slot="predose", slot_established=True, scored_time=dose - LEFT,
                               reason=reason)
                else:
                    rank = post.index(i)
                    # With every scheduled sample present, order in time names the slot. With one
                    # missing, the earliest post-dose marker is taken as EOI and flagged.
                    slot = names[rank] if complete else ("EOI" if rank == 0 else None)
                    row.update(side="post", slot=slot, slot_established=bool(complete),
                               scored_time=dose + NOMINAL[slot] if slot in NOMINAL else float(t),
                               reason=f"the schedule has one predose sample here: the {points[pre, 1]:.2f} nM "
                                      f"marker at day {points[pre, 0]:.4f}" if pre is not None
                               else "day 1 has no predose marker: every marker is after the first dose")
                row["reassigned"] = row["side"] != row["digitized_side"]
                if not row["within_band"]:
                    row["scored_time"] = float(t)
                rows.append(row)
        if any(abs(t - d) <= BAND for t in points[~used, 0] for d in SAME_DAY):
            raise ValueError(f"{key}: unassigned sample near a dose")
    return rows


def times_for(data, key, rows, variant, alternative=False):
    """Held-out records of one curve: digitized time, value, and the time the variant scores at."""
    s, arm = key.split("/")
    t, y = h.observed_nm(data, s, arm, h.START, 99.).T
    scored = t.copy()
    for row in rows:
        if row["curve"] != key or row["time"] < 7. or not row["within_band"] or variant == "original":
            continue
        if variant == "side_only" and not row["reassigned"]:
            continue
        i = row["index"]
        scored[i] = row["scored_time"]
        if alternative and row["side"] == "post" and not row["slot_established"] and row["slot"] == "EOI":
            scored[i] = row["dose_day"] + NOMINAL["EOI + 30 min"]
    held = t >= 7.
    return t[held], y[held], scored[held]


def lookup(grid, values, at):
    """Stored curves: exact at a stored time (the left limit is one), linear between post-dose nodes."""
    grid, values = np.asarray(grid), np.asarray(values)
    out, widest = np.empty(len(at)), 0.
    for n, t in enumerate(at):
        i = np.searchsorted(grid, t)
        if i < len(grid) and grid[i] == t:
            out[n] = values[i]
            continue
        lo, hi = grid[i-1], grid[i]
        if any(lo < d <= hi for d in h.DOSE_DAYS):
            raise ValueError("interpolation across a dose")
        widest = max(widest, hi - lo)
        out[n] = values[i-1] + (values[i] - values[i-1]) * (t - lo) / (hi - lo)
    return out, widest


def score(t, y, predicted):
    near = np.abs(t - 14.) <= .05
    error = np.abs(predicted - y)
    return dict(records=len(y), nonpositive=int(np.sum(predicted <= 0)), abs_error=float(error.sum()),
                absolute_error_percent=float(100 * error.sum() / y.sum()),
                near_day14=int(near.sum()), near_day14_abs_error=float(error[near].sum()))


def resimulate(data, neural, rows, binary, work):
    """Check the interpolated stored curves against `mantra simulate` on the saved packages."""
    import tempfile
    import neural_huang_comparison as comparison
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        for arch, fit in neural["fits"].items():
            spec = h.ARCHITECTURES[arch]
            stored = np.array(fit["curves"][0]["time"])
            wanted = {key: times_for(data, key, rows, "assigned") for key in KEYS
                      if key.split("/")[0] in spec["scored"]}
            grid = np.unique(np.r_[stored, *[x[2] for x in wanted.values()]])
            path = Path(tmp) / "prediction.json"
            path.write_bytes(json.dumps(comparison.events(data, arch, grid)).encode())
            count = len(grid) * len(spec["scored"]) * len(data["design"]["arms"])
            for method, package in (("custom", "fitted.json"), ("cli", "cli_fitted.json")):
                out = comparison.simulate(binary, work / arch / package, path, count)
                for curve in fit["curves"]:
                    key = curve["analyte"] + "/" + curve["arm"]
                    single = len(spec["scored"]) == 1
                    values = np.array([r["prediction"] for r in out if r["subject"] == curve["arm"] and
                                       r.get("endpoint", curve["analyte"] if single else None) == curve["analyte"]])
                    np.testing.assert_allclose(values[np.searchsorted(grid, stored)], curve[method],
                                               rtol=1e-9, atol=1e-9, err_msg="saved package is not the reported fit")
                    t, y, at = wanted[key]
                    exact = values[np.searchsorted(grid, at)]
                    approx, _ = lookup(stored, curve[method], at)
                    check = checks.setdefault(arch.split("/")[0] + "-" + method, dict(
                        max_abs_prediction_difference_nM=0., max_curve_error_difference_percent=0.))
                    check["max_abs_prediction_difference_nM"] = max(
                        check["max_abs_prediction_difference_nM"], float(np.max(np.abs(exact - approx))))
                    check["max_curve_error_difference_percent"] = max(
                        check["max_curve_error_difference_percent"],
                        abs(score(t, y, exact)["absolute_error_percent"] - score(t, y, approx)["absolute_error_percent"]))
    return checks


def run(data, pk_report, neural, mode, binary=None, work=None):
    rows = assign(data)
    doses = {arm: info["dose_mg_per_kg"] for arm, info in data["design"]["arms"].items()}
    series = {}
    for architecture in ("joint", "separate"):
        for method in ("cli", "custom", "numpy"):
            series[architecture + "-" + method] = {
                row["analyte"] + "/" + row["arm"]: (row["time"], row[method])
                for a, f in neural["fits"].items() if a.startswith(architecture) for row in f["curves"]}
    report = dict(schema="mantra.huang-sample-times/v1", mode=mode, exploratory=True, post_hoc=True,
                  data_sha256=pk_report["data_sha256"],
                  schedule=dict(text=SCHEDULE_TEXT, source=TEXT_SOURCE, same_day={f"{d:g}": v for d, v in SAME_DAY.items()},
                                nominal_days_after_infusion_start=NOMINAL, infusion_days=INFUSION,
                                not_established="whether 2 h and 4 h count from the start or the end of the "
                                                "infusion; where the figure's time axis places each sample"),
                  rule=dict(cluster_days=CLUSTER, band_days=BAND, trough_ratio=TROUGH_RATIO, left_limit_days=LEFT,
                            pre="scored at the left limit of the dose", post="EOI and EOI + 30 min at their "
                            "nominal times after a bolus at the start of the infusion; 2 h and 4 h at the digitized time"),
                  samples=rows, scores={}, alternative={}, widest_interpolation_days=0.)
    for name in LABELS:
        entry = {v: {} for v in VARIANTS}
        for key in KEYS:
            arm = key.split("/")[1]
            for variant in (*VARIANTS, "alternative"):
                t, y, at = times_for(data, key, rows, "assigned" if variant == "alternative" else variant,
                                     variant == "alternative")
                if name in pk_report["fits"]:
                    # The driver's independent DOP853 solve, at the reported parameters.
                    order = np.argsort(at, kind="stable")
                    predicted = np.empty(len(at))
                    predicted[order] = pk.reference(pk_report["fits"][name]["parameters"], doses[arm],
                                                    at[order])[key.split("/")[0]]
                    stored, _ = lookup(pk_report["time"], pk_report["fits"][name]["curves"][key], t)
                    if variant == "original":
                        np.testing.assert_allclose(predicted, stored, rtol=1e-6, atol=1e-8)
                else:
                    predicted, width = lookup(*series[name][key], at)
                    report["widest_interpolation_days"] = max(report["widest_interpolation_days"], width)
                result = score(t, y, predicted)
                if variant == "alternative":
                    if not np.array_equal(at, times_for(data, key, rows, "assigned")[2]):
                        report["alternative"].setdefault(name, {})[key] = result["absolute_error_percent"]
                    continue
                entry[variant][key] = result
            # The page's numbers must be the ones this script starts from.
            recorded = pk_report["scores"][name][key]["later"]
            np.testing.assert_allclose(entry["original"][key]["absolute_error_percent"],
                                       recorded["absolute_error_percent"], rtol=1e-6)
            if entry["original"][key]["nonpositive"] != recorded["nonpositive"]:
                raise ValueError("original scores do not reproduce the recorded ones")
        for variant in VARIANTS:
            curves = entry[variant]
            adc = [curves[k] for k in ("ADC/A", "ADC/B")]
            entry[variant] = dict(
                curves=curves, mean=float(np.mean([curves[k]["absolute_error_percent"] for k in KEYS])),
                nonpositive=sum(c["nonpositive"] for c in curves.values()),
                records=sum(c["records"] for c in curves.values()),
                adc_near_day14=sum(c["near_day14"] for c in adc),
                adc_near_day14_share=sum(c["near_day14_abs_error"] for c in adc) / sum(c["abs_error"] for c in adc))
            if entry[variant]["records"] != 59:
                raise ValueError("incomplete comparison")
        report["scores"][name] = entry
    report["training_window"] = dict(
        refitted=False,
        markers_before_day_0=[dict(curve=r["curve"], time=r["time"]) for r in rows if r["dose_day"] == 0 and r["reassigned"]],
        note="The fits clip a time before day 0 to day 0 and read it after the bolus, so each of these "
             "was already fitted as a post-dose sample. No sample with 0 < t < 7 changes side.",
        changed=[r for r in rows if 0. <= r["time"] < 7. and r["reassigned"]])
    report["resimulation"] = resimulate(data, neural, rows, binary, work) if work else None
    return report


def plot(data, report, pk_report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import dashboard_style as ds

    ds.use()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True)
    left = np.linspace(13.82, 14. - LEFT, 40)
    right = np.linspace(14., 14.27, 80)
    for i, (arm, info) in enumerate(data["design"]["arms"].items()):
        for j, s in enumerate(("ADC", "TAb", "fMMAE")):
            ax, key = axes[i, j], s + "/" + arm
            ax.axvline(14., color=ds.TEXT_MUTED, ls=":", lw=.9)
            ax.axvspan(14. - BAND, 14. + BAND, color=ds.BLUE, alpha=.07)
            for name, color, style in (("fixed", ds.ORANGE, "--"), ("relative", ds.TEAL, "-")):
                curve = pk.reference(pk_report["fits"][name]["parameters"], info["dose_mg_per_kg"],
                                     np.r_[left, right])[s]
                for part in (slice(len(left)), slice(len(left), None)):
                    ax.plot(np.r_[left, right][part], curve[part], color=color, ls=style, lw=1.8)
            for row in report["samples"]:
                if row["curve"] != key or row["dose_day"] != 14.:
                    continue
                moved = row["reassigned"]
                ax.scatter(row["time"], row["nM"], s=34, facecolor=ds.BG_CARD, zorder=4,
                           edgecolor=ds.PINK if moved else ds.TEXT_LIGHT, linewidth=1.6 if moved else 1.)
                if row["scored_time"] != row["time"]:
                    ax.scatter(row["scored_time"], row["nM"], s=34 if moved else 13, zorder=5,
                               color=ds.PINK if moved else ds.TEXT_LIGHT)
                if moved:
                    ax.annotate("", (row["scored_time"], row["nM"]), (row["time"], row["nM"]), zorder=3,
                                arrowprops=dict(arrowstyle="-", color=ds.PINK, lw=1.4))
            ax.set_yscale("log")
            ax.set_xlim(13.82, 14.27)
            ax.set_xticks([13.9, 14., 14.1, 14.2])
            ax.grid(axis="y")
            if not j:
                ax.set_ylabel(f"Arm {arm}  ·  {info['dose_mg_per_kg']:g} mg/kg\nConcentration (nM)")
            if not i:
                ax.set_title(s, weight="bold")
            else:
                ax.set_xlabel("Days since first dose")
    handles = [Line2D([], [], color=ds.ORANGE, ls="--", label="PK · fixed SD"),
               Line2D([], [], color=ds.TEAL, label="PK · combined SD"),
               Line2D([], [], color=ds.TEXT_LIGHT, ls="", marker="o", markerfacecolor=ds.BG_CARD,
                      label="Digitized time"),
               Line2D([], [], color=ds.TEXT_LIGHT, ls="", marker="o", markersize=3.5,
                      label="Scored time · same side"),
               Line2D([], [], color=ds.PINK, ls="-", marker="o", markevery=[1], markerfacecolor=ds.PINK,
                      label="Moved across the dose"),
               Line2D([], [], color=ds.BLUE, alpha=.35, lw=7, label="Within 0.1 day of the dose")]
    fig.suptitle("Enfortumab vedotin  |  Samples around the third dose" +
                 ("  ·  smoke" if report["mode"] == "smoke" else ""), y=.98, fontsize=17)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .945), ncol=6, frameon=False,
               fontsize=9, columnspacing=1.3)
    fig.text(.5, .018, "Takahashi et al. (2020), Fig. 1   •   Bolus at day 14 for a 30-minute infusion"
             "   •   Post hoc: sides from the sampling schedule, no refit", ha="center", color=ds.TEXT_MUTED)
    fig.tight_layout(rect=(0., .05, 1., .90))
    fig.savefig(path, dpi=125)
    plt.close(fig)


def render(report, check):
    from readme_blocks import render as render_blocks
    summary = ["| Model | Mean, digitized times | Mean, three moved | Mean, assigned | Nonpositive, digitized | Nonpositive, assigned |",
               "| --- | ---: | ---: | ---: | ---: | ---: |"]
    curves = ["| Model | " + " | ".join(KEYS) + " |", "| --- |" + " ---: |" * 6]
    for name, label in LABELS.items():
        e = report["scores"][name]
        summary.append(f"| {label} | {e['original']['mean']:.1f} | {e['side_only']['mean']:.1f} | "
                       f"{e['assigned']['mean']:.1f} | {e['original']['nonpositive']} of {e['original']['records']} | "
                       f"{e['assigned']['nonpositive']} of {e['assigned']['records']} |")
        curves.append("| " + " | ".join([label] + [
            f"{e['original']['curves'][k]['absolute_error_percent']:.1f} → "
            f"{e['assigned']['curves'][k]['absolute_error_percent']:.1f}" for k in KEYS]) + " |")
    samples = ["| Curve | Digitized day | nM | Assigned side | Scheduled sample | Scored at day | Reason |",
               "| --- | ---: | ---: | --- | --- | ---: | --- |"]
    counts = ["| Dose day | Samples within 0.1 day | Before the dose | After the dose | Moved across |",
              "| ---: | ---: | ---: | ---: | ---: |"]
    banded = [r for r in report["samples"] if r["within_band"]]
    for dose in SAME_DAY:
        rows = [r for r in banded if r["dose_day"] == dose]
        counts.append(f"| {dose:g} | {len(rows)} | {sum(r['side'] == 'pre' for r in rows)} | "
                      f"{sum(r['side'] == 'post' for r in rows)} | {sum(r['reassigned'] for r in rows)} |")
    for r in banded:
        if r["reassigned"]:
            slot = r["slot"] + ("" if r["slot_established"] else " (taken; one marker missing)")
            at = "0, as fitted" if r["dose_day"] == 0 else f"{r['scored_time']:.4f}"
            samples.append(f"| {r['curve']} | {r['time']:.4f} | {r['nM']:.2f} | {r['side']}-dose | {slot} | "
                           f"{at} | {r['reason']} |")
    fixed = report["scores"]["fixed"]
    share = (f"The {fixed['original']['adc_near_day14']} ADC observations within 0.05 days of day 14 carried "
             f"{100 * fixed['original']['adc_near_day14_share']:.0f}% of the fixed-SD PK model's absolute ADC error "
             f"at the digitized times and {100 * fixed['assigned']['adc_near_day14_share']:.0f}% with the assigned sides.")
    other = report["alternative"]
    if any(list(v) != ["ADC/A"] for v in other.values()):
        raise ValueError("the page describes one curve with a slot that is not established")
    low, high = [f([other[n]["ADC/A"] - report["scores"][n]["assigned"]["curves"]["ADC/A"]["absolute_error_percent"]
                    for n in LABELS if n != "joint-cli"]) for f in (min, max)]
    alternative = (f"Scoring it at 30 minutes after the end of infusion instead changes the ADC/A error by "
                   f"{low:+.1f} to {high:+.1f} points in every model except the joint CLI network "
                   f"({other['joint-cli']['ADC/A'] - report['scores']['joint-cli']['assigned']['curves']['ADC/A']['absolute_error_percent']:+.1f}).")
    blocks = {"summary": "\n".join(summary), "curves": "\n".join(curves), "moved": "\n".join(samples),
              "counts": "\n".join(counts), "share": share, "alternative": alternative}
    if report["resimulation"]:
        worst = max(report["resimulation"].items(), key=lambda x: x[1]["max_curve_error_difference_percent"])
        rest = max(v["max_curve_error_difference_percent"] for k, v in report["resimulation"].items() if k != worst[0])
        blocks["check"] = (
            f"Against `mantra simulate` on the saved packages, the interpolated values moved a curve's error by at "
            f"most {worst[1]['max_curve_error_difference_percent']:.2f} points ({LABELS[worst[0]]}) and by at most "
            f"{rest:.2f} points for the other CLI and Rust fits. The widest interpolation interval was "
            f"{report['widest_interpolation_days']:.3f} days.")
    render_blocks(h.LAYER / "huang-sample-times.md", blocks, check,
                  "python3 validation/scripts/huang_sample_times.py --mode full")


def main():
    import argparse
    from evidence_tier import add_mode_argument, asset_path, report_path
    parser = argparse.ArgumentParser(description=__doc__)
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true", help="Verify the recorded tables without rescoring")
    parser.add_argument("--mantra", type=Path, default=h.ROOT / "target/release/mantra")
    parser.add_argument("--work", type=Path, help="The neural driver's --work folder: check the stored "
                        "curves' interpolation against mantra simulate on its saved packages")
    args = parser.parse_args()
    source = h.LAYER / "data/huang_takahashi2020_fig1.json"
    data = json.loads(source.read_text())
    inputs = {stem: report_path(h.LAYER / "reports", stem, args.mode) for stem in ("huang_pk", "huang_training")}
    pk_report, neural = [json.loads(p.read_text()) for p in inputs.values()]
    digests = {stem: h.sha256(p) for stem, p in inputs.items()}
    if (pk_report["data_sha256"] != h.sha256(source) or neural["data_sha256"] != h.sha256(source)
            or pk_report["neural_report_sha256"] != digests["huang_training"]):
        raise ValueError("reports and data differ")
    target = report_path(h.LAYER / "reports", "huang_sample_times", args.mode)
    if args.check:
        recorded = json.loads(target.read_text())
        if recorded["mode"] != args.mode or recorded["inputs_sha256"] != digests:
            raise ValueError("stale sample-time inputs")
        if recorded["samples"] != assign(data):
            raise ValueError("recorded assignment differs from the rule")
        if args.mode == "full":
            render(recorded, True)
        return
    report = run(data, pk_report, neural, args.mode, args.mantra, args.work / args.mode if args.work else None)
    report["inputs_sha256"] = digests
    pk.write(target, report)
    plot(data, report, pk_report, asset_path(h.LAYER / "assets", "huang_sample_times", "png", args.mode))
    if args.mode == "full":
        render(report, False)
    for name, e in report["scores"].items():
        print(f"{name:18s} {e['original']['mean']:8.1f} {e['side_only']['mean']:8.1f} {e['assigned']['mean']:8.1f} "
              f"{e['original']['nonpositive']:3d} {e['assigned']['nonpositive']:3d}")


if __name__ == "__main__":
    main()
