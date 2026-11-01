#!/usr/bin/env python3
"""Figures and README for the derived-events validation (issue #255).

`python3 validation/scripts/plot_derived_events.py .` reads the reports `mantra` wrote and the
oracle comparison, draws the figures and regenerates validation/derived_events/README.md, tables
included, so the page can never describe other numbers than the reports hold.
"""
import importlib.util
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

spec = importlib.util.spec_from_file_location("oracle", HERE / "derived_events_oracle.py")
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)

STUDY = "validation/derived_events"


def md(value):
    return str(value).replace("|", "\\|")


def table(header, rows):
    lines = ["| " + " | ".join(md(h) for h in header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(md(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def fmt(value):
    if isinstance(value, bool) or value is None or isinstance(value, (str, list, dict)):
        return json.dumps(value) if not isinstance(value, str) else value
    return f"{value:.6g}"


def load(root):
    manifest = json.loads((root / STUDY / "fixtures/cases.json").read_text())
    reports = {c["id"]: json.loads((root / c["report_path"]).read_text()) for c in manifest["cases"]}
    rows = json.loads((root / STUDY / "reports/oracle_comparison.json").read_text())["rows"]
    return manifest, reports, rows


def metrics(report, realisation=0):
    return {m["id"]: m for m in report["results"][realisation]["metrics"]}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def figure_averages(reports, path):
    m = metrics(reports["averages_continuous"])
    t = np.linspace(0, 24, 2401)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(t, oracle.oral(t), color=style.TEAL, lw=2, label="concentration (doses at 0 and 8 h)")
    moving = [oracle.oral_area(x - 4, x) / 4 if x >= 4 else np.nan for x in t]
    cumulative = [oracle.oral_area(0, x) / x if x > 0 else np.nan for x in t]
    ax.plot(t, moving, color=style.ORANGE, lw=1.6, label="trailing 4 h average (closed form)")
    ax.plot(t, cumulative, color=style.PURPLE, lw=1.6, label="cumulative average from 0 (closed form)")
    for series, colour in [("avg4_values", style.ORANGE), ("cum_values", style.PURPLE)]:
        points = [p for p in m[series]["output"]["points"] if p["status"] == "ok"]
        ax.scatter([p["time"] for p in points], [p["value"] for p in points], color=colour,
                   edgecolor=style.TEXT_LIGHT, zorder=5, s=36)
    ax.axvspan(0, 4, color=style.TEXT_MUTED, alpha=0.12,
               label="moving window incomplete (non_evaluable)")
    ax.axhline(m["twa"]["value"], color=style.BLUE, ls=":", lw=1.2,
               label=f"time-weighted average 0-24 h = {m['twa']['value']:.4f}")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("mg/L")
    ax.set_title("Interval and running averages: MANTRA (points) on the closed forms (lines)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True)
    save(fig, path)


def figure_baseline(reports, path):
    m = metrics(reports["baseline_response"])
    base = float(oracle.oral(4.0))
    t = np.linspace(4, 24, 2001)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(t, 100 * (base - oracle.oral(t)) / base, color=style.TEAL, lw=2,
            label="decrease from the 4 h baseline (%)")
    ax.axhline(50, color=style.TEXT_MUTED, ls=":", lw=1, label="responder threshold 50%")
    event = 4.0 + m["time_to_response"]["output"]["observation"]["time"]
    ax.axvline(event, color=style.ORANGE, ls="--", lw=1.2, label=f"time to response {event - 4:.3f} h")
    for time, key in [(7.0, "responder_7"), (24.0, "responder_24")]:
        state = m[key]["output"]["state"]
        ax.scatter([time], [100 * (base - float(oracle.oral(time))) / base], s=60, zorder=5,
                   color=style.BLUE if state == "true" else style.PINK, edgecolor=style.TEXT_LIGHT,
                   label=f"assessment {time:g} h: {state}")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("% decrease")
    ax.set_title("A PASI50-like responder from a declared baseline")
    ax.legend(fontsize=7.5)
    ax.grid(True)
    ax = axes[1]
    ax.plot(t, oracle.oral(t), color=style.PURPLE, lw=2, label="the same trajectory, identity series")
    ax.axhline(50, color=style.PINK, ls=":", lw=1, label="threshold 50 on the identity series")
    ax.set_ylim(0, 60)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("mg/L")
    ax.set_title("Identity vs percent change: a different question")
    ax.legend(fontsize=7.5)
    ax.grid(True)
    save(fig, path)


def figure_events(reports, path):
    t = np.linspace(0, 24, 2401)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    m = metrics(reports["event_times_continuous"])
    ax.plot(t, oracle.oral(t), color=style.TEAL, lw=2, label="concentration")
    ax.axhline(2.0, color=style.TEXT_MUTED, ls=":", lw=1)
    first = m["first"]["output"]["observation"]["time"]
    after = 6.0 + m["after_6"]["output"]["observation"]["time"]
    ax.axvline(first, color=style.ORANGE, ls="--", lw=1.2, label=f"first attainment of > 2 at {first:.3f} h")
    ax.axvline(after, color=style.BLUE, ls="--", lw=1.2, label=f"first after 6 h at {after:.3f} h")
    ax.axvspan(16, 24, color=style.PINK, alpha=0.12,
               label="sustained 8 h: no start after 16 h can be confirmed (right-censored at 16)")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("mg/L")
    ax.set_title("Exact continuous event times")
    ax.legend(fontsize=7)
    ax.grid(True)
    ax = axes[1]
    ax.plot(t, oracle.oral(t), color=style.TEAL, lw=1.2, alpha=0.6)
    values = oracle.oral(np.array(oracle.SCHEDULE))
    ax.scatter(oracle.SCHEDULE, values, color=style.TEXT_LIGHT, zorder=5, s=20, label="visits")
    ax.axhline(1.0, color=style.TEXT_MUTED, ls=":", lw=1)
    exact = oracle.level_set(oracle.oral, 10.0, 24.0, "less_than", 1.0, jumps=[16.0])[0][0]
    ax.axvline(exact, color=style.TEAL, lw=1.2, label=f"true crossing below 1 at {exact:.3f} h")
    colours = {"visit_time": style.ORANGE, "interval": style.PURPLE, "linear_interpolation": style.BLUE}
    for k, (detection, colour) in enumerate(colours.items()):
        obs = metrics(reports[f"event_times_sampled_{detection}"])["below_1"]["output"]["observation"]
        y = 3.4 - 0.35 * k
        if obs["state"] == "interval_censored":
            ax.plot([10 + obs["lower"], 10 + obs["upper"]], [y, y], color=colour, lw=4,
                    label=f"interval: ({10 + obs['lower']:g}, {10 + obs['upper']:g}]")
        else:
            ax.scatter([10 + obs["time"]], [y], color=colour, s=50, zorder=6,
                       label=f"{obs['state']}: {10 + obs['time']:.3f} h")
    ax.set_xlabel("time (h)")
    ax.set_title("Sampled detection: nothing is invented between visits")
    ax.legend(fontsize=7)
    ax.grid(True)
    save(fig, path)


def figure_recurrent(reports, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    t = np.linspace(0, 40, 4001)
    ax.plot(t, oracle.oscillator(t), color=style.TEAL, lw=2, label="x(t) = 2 sin(0.5 t)")
    m = metrics(reports["recurrent_oscillator"])
    for e in m["episodes_1"]["output"]["episodes"]:
        ax.axvspan(e["start"], e["end"], color=style.ORANGE, alpha=0.18)
    ax.axhline(1.0, color=style.ORANGE, ls=":", lw=1,
               label=f"> 1: {m['count_1']['output']['count']} crossings, "
                     f"{m['episodes_1']['output']['count']} episodes")
    ax.axhline(2.0, color=style.PINK, ls=":", lw=1,
               label=f"amplitude 2: {m['touch_2']['output']['count']} crossings "
                     f"({m['touch_2']['certificate']['detection']['tangential_contacts']} tangential contacts)")
    ax.set_ylim(-3.6, 2.4)
    ax.set_xlabel("time (h)")
    ax.set_title("Recurrent crossings, episodes and a tangential touch")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    ax.grid(True)
    ax = axes[1]
    t = np.linspace(0, 24, 2401)
    xs, ys = [], []
    for lo, hi in zip([0, 8, 16], [8, 16, 24]):
        seg = np.linspace(lo, hi, 800)[:-1]
        xs += list(seg) + [np.nan]
        ys += list(oracle.iv(seg)) + [np.nan]
    ax.plot(xs, ys, color=style.BLUE, lw=2, label="IV bolus, doses at 0, 8, 16 h")
    mi = metrics(reports["recurrent_iv_jumps"])
    for e in mi["episodes_3"]["output"]["episodes"]:
        ax.axvspan(e["start"], e["end"], color=style.PURPLE, alpha=0.2 if e["counted"] else 0.07)
    ax.axhline(3.0, color=style.PURPLE, ls=":", lw=1,
               label=f"> 3: {mi['count_3']['output']['count']} crossings "
                     f"({mi['rising_3']['output']['count']} rising, at the jumps)")
    ax.set_xlabel("time (h)")
    ax.set_title("Jump crossings never root-found across a dose")
    ax.legend(fontsize=7)
    ax.grid(True)
    save(fig, path)


def figure_noisy(reports, path):
    counts = {k: [] for k in ["raw", "hysteresis", "hysteresis_dwell"]}
    for result in reports["recurrent_noisy_visits"]["results"]:
        for m in result["metrics"]:
            counts[m["id"]].append(m["output"]["count"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.arange(0, max(max(v) for v in counts.values()) + 2) - 0.5
    for (name, values), colour in zip(counts.items(), [style.PINK, style.TEAL, style.ORANGE]):
        ax.hist(values, bins=bins, histtype="step", lw=2, color=colour,
                label=f"{name}: mean {np.mean(values):.2f}")
    times = np.arange(0, 41)
    clean = oracle.oscillator(times) > 1.0
    true_count = int(clean[0]) + int(np.sum(clean[1:] & ~clean[:-1]))
    ax.axvline(true_count, color=style.TEXT_LIGHT, ls="--", lw=1, label=f"noise-free visits: {true_count}")
    ax.set_xlabel("episodes of x > 1 at hourly visits (300 noisy realisations)")
    ax.set_ylabel("realisations")
    ax.set_title("Hysteresis and dwell are part of the event definition")
    ax.legend(fontsize=8)
    ax.grid(True)
    save(fig, path)


def figure_tails(reports, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, name in zip(axes, ["binomial", "beta_binomial"]):
        m = metrics(reports[f"exact_tail_{name}"])
        labels, values = [], []
        for metric in m.values():
            if metric["id"].endswith("_at_6"):
                labels.append(metric["id"].replace("p_", "").replace("_at_6", "")
                              .replace("greater_than_or_equal", ">=").replace("greater_than", ">")
                              .replace("less_than_or_equal", "<=").replace("less_than", "<")
                              .replace("_", " "))
                values.append(metric["value"])
        ax.bar(labels, values, color=style.TEAL, label="exact tail (MANTRA)")
        summary = {s["metric_id"]: s for s in reports[f"monte_carlo_{name}"]["population_summaries"]}
        rate = summary["ge7_at_6"]["indicator"]["rate"]
        se = summary["ge7_at_6"]["indicator"]["monte_carlo_standard_error"]
        ax.errorbar([0], [rate], yerr=[4 * se], fmt="o", color=style.ORANGE,
                    label="simulated observations, >= 7 (4 SE)")
        ax.set_ylim(0, 1)
        ax.set_title(f"{name.replace('_', '-')} count out of 10 at 6 h")
        ax.legend(fontsize=7.5)
        ax.grid(True, axis="y")
    save(fig, path)


def figure_population(reports, path):
    report = reports["responder_population"]
    summary = next(s for s in report["population_summaries"] if s["metric_id"] == "ttc")
    event = summary["event_time"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    times = [p["time"] for p in event["event_probability"]]
    ax.plot(times, [p["upper"] for p in event["event_probability"]], "o", color=style.TEAL,
            markersize=8, zorder=5, label="P[T <= t] at the declared points (MANTRA summary)")
    cl, v, ka = oracle.monte_carlo_oral()
    grid = np.linspace(2.0, 24.0, 4401)
    below = oracle.bateman(grid[None, :], cl[:, None], v[:, None], ka[:, None]) < 0.8
    first = np.where(below.any(axis=1), grid[np.argmax(below, axis=1)] - 2.0, np.inf)
    xs = np.linspace(0, 22, 200)
    ax.plot(xs, [np.mean(first <= x) for x in xs], color=style.ORANGE, lw=1.2,
            label="independent Monte Carlo (200,000)")
    ax.set_xlabel("time since 2 h")
    ax.set_title("Time below 0.8 mg/L: non-events stay in the denominator")
    ax.legend(fontsize=7.5)
    ax.grid(True)
    ax = axes[1]
    indicator = next(s for s in report["population_summaries"] if s["metric_id"] == "above_0_8")["indicator"]
    typical = metrics(reports["responder_typical"])["above_0_8"]["output"]["state"]
    ax.bar(["population rate", "typical curve"], [indicator["rate"], 1.0 if typical == "true" else 0.0],
           color=[style.TEAL, style.PURPLE])
    ax.errorbar([0], [indicator["rate"]],
                yerr=[[indicator["rate"] - indicator["interval"]["lower"]],
                      [indicator["interval"]["upper"] - indicator["rate"]]],
                fmt="none", color=style.TEXT_LIGHT, capsize=6)
    ax.set_ylim(0, 1.05)
    ax.set_title("C(10 h) > 0.8: a rate is not the typical curve's status")
    ax.grid(True, axis="y")
    save(fig, path)


def figure_decision(reports, path):
    report = reports["decision_enumerate"]
    doses = [c["assignment"]["d"][0] for c in report["candidates"]]
    value = lambda c, i: next(x for x in c["criteria"] if x["id"] == i)["value"]  # noqa: E731
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(doses, [value(c, "responders") for c in report["candidates"]], "o-", color=style.TEAL,
            label="responder rate at 6 h (objective, maximise)")
    ax.plot(doses, [value(c, "event_by_6") for c in report["candidates"]], "s-", color=style.BLUE,
            label="P[below 2 mg/L within 4 h of 2 h] (report)")
    ax2 = ax.twinx()
    ax2.plot(doses, [value(c, "excess_cap") for c in report["candidates"]], "^--", color=style.ORANGE,
             label="mean excess over 3 mg/L (hard cap 30)")
    ax2.axhline(30, color=style.ORANGE, ls=":", lw=1)
    selected = report["candidates"][report["selection"]["selected"]]["assignment"]["d"][0]
    ax.axvline(selected, color=style.PINK, lw=1.2, label=f"selected {selected:g} mg")
    ax.set_xlabel("dose (mg)")
    ax.set_ylabel("fraction")
    ax2.set_ylabel("mg/L h", color=style.ORANGE)
    ax.set_title("Non-smooth criteria searched by enumeration")
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=7, loc="center right")
    ax.grid(True)
    save(fig, path)


GROUPS = OrderedDict([
    ("averages", "Interval and running averages"),
    ("baseline", "Baseline-relative response and responder rates"),
    ("event_time", "Event time and censoring"),
    ("recurrent", "Recurrent crossings and episodes"),
    ("distribution", "Observation-distribution estimands"),
    ("variability", "Variability, EBE sources and threads"),
    ("decision", "Decision integration (#66)"),
])


def readme(manifest, reports, rows):
    agree = sum(r["agrees"] for r in rows)
    by_group = Counter(r["group"] for r in rows)
    agree_group = Counter(r["group"] for r in rows if r["agrees"])
    summary = table(["group", "checks", "agree"],
                    [[GROUPS[g], by_group[g], agree_group[g]] for g in GROUPS])
    gradient = [r for r in rows if r["case"] == "decision_gradient" and "central" in r["quantity"]]
    gradient_rows = [[r["metric"], fmt(r["mantra"]), fmt(r["oracle"]), fmt(r["difference"])]
                     for r in gradient]
    refusals = [[c["id"], reports[c["id"]]["message"][7:130]] for c in manifest["cases"]
                if c["expect_error"]]
    detail = "\n\n".join(
        f"### {GROUPS[g]}\n\n" + table(
            ["case", "metric", "quantity", "MANTRA", "reference", "tolerance", "agrees"],
            [[r["case"], r["metric"], r["quantity"], fmt(r["mantra"]), fmt(r["oracle"]),
              fmt(r["tolerance"]), "yes" if r["agrees"] else "**no**"]
             for r in rows if r["group"] == g])
        for g in GROUPS)
    return f"""# Derived events: responders, censored event times, recurrent counts, running windows

Issue #255 extends the derived-metric layer of issue #64
(`mantra.derived-metric-request/v1alpha2`; `v1alpha1` is still read, unchanged): declared series
(a change from an explicit baseline, cumulative and trailing moving time averages), conditions and
responders as typed indicators, censoring-aware times to a condition, crossing and episode counts
under a declared event definition (hysteresis, minimum dwell, refractory), burden integrals,
slopes, exact tail probabilities from the endpoint's own observation law, type-specific population
summaries, empirical Bayes estimates read from an artifact, and decision criteria that reduce the
new outputs (`docs/derived-metrics.md`).

Every case runs through the real `mantra metrics` and `mantra design` commands
(`validation/scripts/run_derived_events_cases.py`). Each checked quantity is compared with an
independent reference (`validation/scripts/derived_events_oracle.py`): closed-form trajectories
(a two-dose oral Bateman curve, a three-dose IV bolus with jumps, the undamped oscillator
`x = 2 sin(0.5 t)` as a two-state linear `generic_ode`), scipy `brentq` on dense grids, `quad`,
`scipy.stats.binom`/`betabinom`, and plain Monte Carlo. No algorithm is shared with the engine.

**{agree}/{len(rows)} checks agree.**

{summary}

## Interval and running averages

`time_weighted_average` is the fixed-window average `integral_a^b y dt / (b - a)` of the
trajectory itself, not a mean of grid points. A cumulative or trailing moving average is a
declared series. It is read off prefix sums of one adaptive integral over every window edge,
the same integral, and it agrees with the closed form to 1e-7 at windows that cross the second
dose. Where a moving window is not fully inside the trajectory window, `non_evaluable` reports
`incomplete_window` and `shorten_and_report` averages the available part, marking each such point
as shortened. The sampled schedule's trapezoid is a different estimand, and it is reported as one.

![Averages](assets/averages.png)

## Baseline-relative response

A responder is a typed indicator at a declared assessment, with its margin `value - threshold`.
The baseline, direction, threshold, equality convention (`greater_than_or_equal`) and unit (`%`)
are all in the request. The same trajectory compared with 50 on the identity series asks a
different question, and it gets a different answer. A zero reference is `reference_zero`, a
declared covariate in its explicit missing state is `reference_missing`, and a declared event
series is a step reference that changes at its records.

![Baseline](assets/baseline.png)

![Population](assets/population.png)

## Event time and censoring

A time to a condition is a tagged observation, never an overloaded number:

- `exact_event`: a bracketed root or a jump on a continuous trajectory.
- `detected_at_visit`, `interval_censored` or `interpolated`: the declared detection rule on a
  schedule.
- `right_censored`: at the horizon. A sustained condition is right-censored at
  `horizon - sustained_for`, the last start a confirmation could still be seen for.
- `already_met_at_start`: the default prevalence convention.

A sample removed at a reporting limit is known to lie beyond it. With an LLOQ of 0.3 the condition
`< 0.5` is still decided at every visit, so every realisation is interval-censored. The condition
`< 0.2` is not decided, so follow-up for the event ends at the last visit known not to qualify.
Both censorings stay visible.

![Event times](assets/events.png)

## Recurrent crossings and episodes

Crossings are enumerated segment by segment, and a jump across a dose is a crossing at the dose
time. A tangential touch (the oscillator at its amplitude) is contact: it is counted in the
detection certificate, never as a crossing or an episode. Episodes are delimited by the declared
rules, applied in this order: hysteresis, then the minimum dwell, then refractory merging. On
noisy hourly visits, hysteresis never raises a realisation's count and the dwell never raises it
further. Both move the mean toward the noise-free count.

![Recurrent](assets/recurrent.png)

![Noisy visits](assets/noisy_counts.png)

## Observation-distribution estimands

`probability_of_condition` is the exact tail of the endpoint's compiled law at the prediction,
with inclusive and exclusive bounds kept apart (`P[Y >= 7]` is not `P[Y > 7]`). Simulated
observations through the same sampler `mantra simulate` uses agree with it within 4 Monte Carlo
standard errors. A likelihood whose draw needs record history is refused by name:

{table(["case", "refusal"], refusals)}

![Tails](assets/tails.png)

## Variability and empirical Bayes sources

An `ebe` source reads a subject's conditional mode from a population evaluation or a diagnostics
report. It checks the artifact's model hash, the effects' labels, order and dimension, and that
the mode converged. The metrics run on that subject only, and they are identical to the same
vector given explicitly. A population run at one and at four threads is bitwise identical.

## Decision integration (#66)

Criteria reduce the new outputs explicitly: `indicator_rate`, `expected_count`,
`zero_event_probability`, `count_quantile`, `event_probability` and
`restricted_mean_event_time`. A mean or a loss of event times is refused by name. Gradients are
certified only where they exist. At 120 mg, the exact decision gradients agree with central
differences of the same command at plus or minus 0.05 mg:

{table(["criterion", "MANTRA gradient", "central difference", "difference"], gradient_rows)}

A responder rate, a count reduction and an event probability by a time are reported as
`non_differentiable`, with a reason. Enumeration still searches them, and each candidate's
values match the closed form.

![Decision](assets/decision.png)

## Every check

{detail}

Regenerate with `just derived-events` (run by `just validation`).
"""


def main(root):
    root = Path(root)
    manifest, reports, rows = load(root)
    style.use()
    assets = root / STUDY / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    figure_averages(reports, assets / "averages.png")
    figure_baseline(reports, assets / "baseline.png")
    figure_events(reports, assets / "events.png")
    figure_recurrent(reports, assets / "recurrent.png")
    figure_noisy(reports, assets / "noisy_counts.png")
    figure_tails(reports, assets / "tails.png")
    figure_population(reports, assets / "population.png")
    figure_decision(reports, assets / "decision.png")
    (root / STUDY / "README.md").write_bytes(readme(manifest, reports, rows).encode())
    print(f"wrote figures and README ({sum(r['agrees'] for r in rows)}/{len(rows)} agree)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
