#!/usr/bin/env python3
"""Plots and README for the derived-metrics validation (issue #64).

`python3 validation/scripts/plot_derived_metrics.py .` — reads the reports the `mantra metrics`
CLI wrote and the oracle comparison, draws the figures, and regenerates
`validation/derived_metrics/README.md` (tables included) so the evidence can never drift from the
numbers.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

spec = importlib.util.spec_from_file_location("oracle", HERE / "derived_metrics_oracle.py")
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)


def load(root):
    root = Path(root)
    manifest = json.loads((root / "validation/derived_metrics/fixtures/cases.json").read_text())
    cases = {}
    for case in manifest["cases"]:
        request = json.loads((root / case["request_path"]).read_text())
        report = json.loads((root / case["report_path"]).read_text())
        p = oracle.params(root / case["model"])
        records = oracle.subject_records(root / case["events"])
        first = report["results"][0]
        traj = None if case.get("layer") else oracle.build_trajectory(
            case, first["subject"], records[first["subject"]], p, request)
        cases[case["id"]] = {
            "case": case, "request": request, "report": report, "traj": traj,
            "metrics": {m["id"]: m for m in first["metrics"]},
        }
    rows = json.loads((root / "validation/derived_metrics/reports/oracle_comparison.json").read_text())
    distributions = json.loads((root / "validation/derived_metrics/reports/distribution_comparison.json").read_text())
    steady = json.loads((root / "validation/derived_metrics/reports/steady_state_comparison.json").read_text())
    return manifest, cases, rows, distributions, steady


def curve(traj, lo, hi, scale=1.0, n=2000):
    ts = np.linspace(lo, hi, n)
    cuts = [t for t in traj.jumps if lo < t < hi]
    xs, ys = [], []
    edges = [lo] + cuts + [hi]
    for a, b in zip(edges, edges[1:]):
        seg = ts[(ts >= a) & (ts <= b)]
        xs.extend(seg)
        ys.extend(scale * traj.value(t, "after") for t in seg[:-1])
        ys.append(scale * traj.value(seg[-1], "before"))
        xs.append(np.nan)
        ys.append(np.nan)
    return np.array(xs), np.array(ys)


def marker(ax, t, y, label, color, dy=0.0):
    ax.scatter([t], [y], s=55, color=color, zorder=5, label=label, edgecolor=style.TEXT_LIGHT, linewidth=0.6)


def figure_trajectories(cases, path):
    style.use()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # (a) oral: continuous vs sampled
    ax = axes[0, 0]
    c = cases["oral_continuous"]
    xs, ys = curve(c["traj"], 0.0, 24.0)
    ax.plot(xs, ys, color=style.TEAL, lw=2, label="trajectory (typical)")
    ax.fill_between(xs, 0, ys, color=style.TEAL, alpha=0.12, label=f"AUC 0-24 = {c['metrics']['auc_0_24']['value']:.2f}")
    m = c["metrics"]
    marker(ax, m["tmax"]["time"], m["cmax"]["value"], f"continuous Cmax {m['cmax']['value']:.3f} @ Tmax {m['tmax']['time']:.2f} h", style.ORANGE)
    s = cases["oral_sampled"]
    sm = s["metrics"]
    times = s["request"]["trajectory"]["times"]
    ax.scatter(times, [s["traj"].value(t) for t in times], s=28, color=style.PURPLE, zorder=4, label="sampling schedule")
    marker(ax, sm["tmax_sampled"]["time"], sm["cmax_sampled"]["value"], f"sample Cmax {sm['cmax_sampled']['value']:.3f} @ {sm['tmax_sampled']['time']:.1f} h (different estimand)", style.PINK)
    ax.axhline(2.0, color=style.TEXT_MUTED, ls=":", lw=1)
    for key, col in (("rise_through_2", style.BLUE), ("fall_through_2", style.BLUE)):
        ax.axvline(m[key]["time"], color=col, ls="--", lw=1)
    ax.set_title(f"A. Oral: continuous vs sampled extrema (time above 2 = {m['time_above_2']['value']:.2f} h)")
    ax.set_xlabel("time (h)"); ax.set_ylabel("concentration (mg/L)")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(True)

    # (b) zero-order revival
    ax = axes[0, 1]
    c = cases["zero_order_revival"]
    xs, ys = curve(c["traj"], 0.0, 20.0)
    ax.plot(xs, ys, color=style.ORANGE, lw=2, label="zero-order trajectory")
    m = c["metrics"]
    ax.axhline(0.5, color=style.TEXT_MUTED, ls=":", lw=1)
    for key in ("fall_through_0_5", "rise_through_0_5"):
        ax.axvline(m[key]["time"], color=style.BLUE, ls="--", lw=1)
    ax.axvspan(5.0, 10.0, color=style.PURPLE, alpha=0.15, label="depleted plateau (typed flat_plateau)")
    ax.axvline(10.0, color=style.PINK, lw=1.2, label="dose boundary: jump crossing at t = 10")
    ax.set_title(f"B. Zero-order: revival after depletion (time above 0.5 = {m['time_above_0_5']['value']:.2f} h)")
    ax.set_xlabel("time (h)"); ax.set_ylabel("concentration (mg/L)")
    ax.legend(fontsize=8); ax.grid(True)

    # (c) step covariate
    ax = axes[1, 0]
    c = cases["step_covariate"]
    xs, ys = curve(c["traj"], 0.0, 24.0)
    ax.plot(xs, ys, color=style.BLUE, lw=2, label="trajectory")
    for t, _ in c["traj"].series[1:]:
        ax.axvline(t, color=style.PINK, ls="--", lw=1, label=f"covariate change t = {t}")
    ax.fill_between(xs, 0, ys, color=style.BLUE, alpha=0.12, label=f"AUC = {c['metrics']['auc_0_24']['value']:.3f}")
    ax.axhline(2.0, color=style.TEXT_MUTED, ls=":", lw=1)
    ax.axvline(c["metrics"]["fall_through_2"]["time"], color=style.TEAL, ls="--", lw=1)
    ax.set_title("C. Series covariate changes clearance inside the window")
    ax.set_xlabel("time (h)"); ax.set_ylabel("concentration (mg/L)")
    ax.legend(fontsize=8); ax.grid(True)

    # (d) PD response
    ax = axes[1, 1]
    c = cases["pd_response"]
    xs, ys = curve(c["traj"], 0.0, 48.0)
    ax.plot(xs, ys, color=style.PURPLE, lw=2, label="response (indirect response)")
    m = c["metrics"]
    marker(ax, m["time_of_nadir"]["time"], m["nadir"]["value"], f"nadir {m['nadir']['value']:.3f} @ {m['time_of_nadir']['time']:.2f} h", style.ORANGE)
    ax.axhline(15.0, color=style.TEXT_MUTED, ls=":", lw=1)
    ax.axvspan(m["fall_through_15"]["time"], m["recover_through_15"]["time"], color=style.TEAL, alpha=0.14,
               label=f"below 15 for {m['time_below_15']['value']:.2f} h")
    ax.set_title("D. PD endpoint declared as a model endpoint: nadir, crossings, duration")
    ax.set_xlabel("time (h)"); ax.set_ylabel("response (U)")
    ax.legend(fontsize=8); ax.grid(True)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_agreement(rows, path):
    style.use()
    rows = sorted(rows, key=lambda r: (r["case"], r["subject"], r["metric"]))
    labels = [f"{r['case']} / {r['metric']}" for r in rows if r["subject"] == rows[0]["subject"] or True]
    errors = [max(r["error"], 1e-17) for r in rows]
    colors = [style.TEAL if r["passed"] else style.PINK for r in rows]
    fig, ax = plt.subplots(figsize=(11, max(5, 0.16 * len(rows))))
    ax.barh(range(len(rows)), errors, color=colors)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1e-17, 1e-2)
    for tol, col in ((1e-6, style.ORANGE), (1e-4, style.PURPLE)):
        ax.axvline(tol, color=col, ls="--", lw=1, label=f"tolerance {tol:g}")
    ax.set_xlabel("relative difference from the independent numpy/scipy reference (0 shown as 1e-17)")
    ax.set_title("Every derived-metric result vs the reference (all subjects, all cases)")
    ax.legend(); ax.grid(True, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_populations(root, cases, distributions, path):
    style.use()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    controls = {c["case"]: c for c in distributions["mean_curve_controls"]}

    # per-realisation Cmax histograms against the independent reference sample
    for ax, cid, colour in ((axes[0], "oral_population", style.TEAL),
                            (axes[1], "oral_parameter_uncertainty", style.ORANGE)):
        case = cases[cid]
        report = case["report"]
        cmax = [next(m for m in r["metrics"] if m["id"] == "cmax")["value"]
                for r in report["results"] if r["subject"] == "subject-1"]
        ax.hist(cmax, bins=50, density=True, color=colour, alpha=0.55, label=f"MANTRA ({len(cmax)} realisations)")
        model = case["case"]
        records = oracle.subject_records(root / model["events"])
        dose = next(r["amount"] for r in records["subject-1"] if r["kind"] == "dose")
        samples = (oracle.population_sample(model, root) if cid == "oral_population"
                   else oracle.uncertainty_samples(model, root, per_draw=4000))
        reference = np.concatenate([oracle.bateman_metrics(c, v, k, dose)["cmax"] for c, v, k in samples])
        ax.hist(reference, bins=50, density=True, histtype="step", color=style.TEXT_LIGHT, lw=1.4,
                label="independent reference")
        control = controls[cid]
        ax.axvline(control["mean_of_per_draw_cmax_mantra"], color=style.PINK, lw=2,
                   label=f"mean of per-draw Cmax {control['mean_of_per_draw_cmax_mantra']:.3f}")
        ax.axvline(control["cmax_of_mean_curve"], color=style.PURPLE, lw=2, ls="--",
                   label=f"Cmax of the mean curve {control['cmax_of_mean_curve']:.3f}")
        title = ("Population variability" if cid == "oral_population"
                 else "Parameter uncertainty x variability")
        ax.set_title(f"{title}: Cmax, subject-1")
        ax.set_xlabel("Cmax (mg/L)"); ax.set_ylabel("density")
        ax.legend(fontsize=7); ax.grid(True)

    # agreement of every summary statistic, in standard errors of a MANTRA-sized sample
    ax = axes[2]
    rows = distributions["rows"]
    for cid, colour in (("oral_population", style.TEAL), ("oral_parameter_uncertainty", style.ORANGE)):
        z = [r["z"] for r in rows if r["case"] == cid]
        jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(z))
        ax.scatter(np.full(len(z), 0 if cid == "oral_population" else 1) + jitter, z,
                   color=colour, s=22, label=f"{cid} ({len(z)} statistics)")
    ax.axhspan(-4.5, 4.5, color=style.TEAL, alpha=0.08)
    ax.axhline(4.5, color=style.PINK, ls="--", lw=1); ax.axhline(-4.5, color=style.PINK, ls="--", lw=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["population", "parameter uncertainty"])
    ax.set_ylabel("(MANTRA - reference) / bootstrap standard error")
    ax.set_title("Every statistic vs reference (|z| <= 4.5)")
    ax.set_ylim(-6, 6); ax.legend(fontsize=7); ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def distribution_table(distributions, case_id):
    lines = ["| metric | statistic | MANTRA | reference | s.e. | z |", "|---|---|---:|---:|---:|---:|"]
    for r in distributions["rows"]:
        if r["case"] == case_id and r["subject"] == "subject-1":
            lines.append(f"| `{r['metric']}` | {r['statistic']} | {r['mantra']:.5g} | {r['oracle']:.5g} | "
                         f"{r['standard_error']:.2g} | {r['z']:+.2f} |")
    return "\n".join(lines)


def denominators(cases, case_id):
    report = cases[case_id]["report"]
    rows = ["| subject | metric | requested | evaluated | failed | summarised | status counts |",
            "|---|---|---:|---:|---:|---:|---|"]
    for s in report["population_summaries"]:
        rows.append(f"| {s['subject']} | `{s['metric_id']}` | {s['requested']} | {s['evaluated']} | "
                    f"{s['failed']} | {s['summarised']} | {s['status_counts']} |")
    return "\n".join(rows)


def figure_steady_state(root, cases, path):
    style.use()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    palette = {"steady_state_iv_bolus": style.TEAL, "steady_state_oral_bid": style.ORANGE,
               "steady_state_two_compartment": style.PURPLE, "steady_state_pd": style.PINK}

    # residual history of the complete-state criterion
    ax = axes[0]
    for cid, colour in palette.items():
        crit = cases[cid]["report"]["results"][0]["steady_state"]["criterion"]
        history = crit["residual_history"]
        ax.plot(range(1, len(history) + 1), history, color=colour, lw=2, marker="o", ms=3,
                label=f"{cid.replace('steady_state_', '')} ({len(history)} cycles, "
                      f"state = {', '.join(crit['state_components'])})")
    ax.axhline(1.0, color=style.TEXT_LIGHT, ls="--", lw=1, label="converged when <= 1 twice in a row")
    ax.set_yscale("log"); ax.set_xlabel("cycle boundary k"); ax.set_ylabel("scaled state change")
    ax.set_title("A. Complete-state periodic-convergence residual")
    ax.legend(fontsize=6.5); ax.grid(True)

    # accumulation to steady state (IV bolus) with the analysed cycle
    ax = axes[1]
    c = cases["steady_state_iv_bolus"]
    request, report = c["request"], c["report"]
    regimen = request["regimen"]
    p = oracle.params(root / c["case"]["model"])
    traj = oracle.ODERegimen(p, "iv", regimen, 16, "DV")
    tau = regimen["period"]
    ts = np.linspace(0.0, 16 * tau - 1e-9, 4000)
    ys = [traj.value(t, "after") for t in ts]
    ax.plot(ts, ys, color=style.TEAL, lw=1.6)
    ss = report["results"][0]["steady_state"]
    t0 = ss["analysed_cycle_start"]
    ax.axvspan(t0, t0 + tau, color=style.ORANGE, alpha=0.2,
               label=f"analysed cycle (converged after {ss['cycles_simulated']} cycles)")
    m = c["metrics"]
    for level, name in ((m["cmax_ss"]["value"], "Cmax,ss"), (m["cmin_ss"]["value"], "Cmin,ss")):
        ax.axhline(level, color=style.PINK, ls=":", lw=1.2, label=f"{name} = {level:.4f}")
    ax.set_xlabel("time since first dose (h)"); ax.set_ylabel("concentration (mg/L)")
    ax.set_title(f"B. IV bolus every {tau:g} h: AUC_tau = {m['auc_tau']['value']:.4f} (= dose/CL = 25)")
    ax.legend(fontsize=7); ax.grid(True)

    # the steady-state cycle of the PD endpoint and the oral BID cycle, relative time
    ax = axes[2]
    for cid, colour, kind, endpoint in (("steady_state_oral_bid", style.ORANGE, "oral", "DV"),
                                        ("steady_state_pd", style.PINK, "pd", "RESP")):
        c = cases[cid]
        regimen = c["request"]["regimen"]
        pp = oracle.params(root / c["case"]["model"])
        traj = oracle.ODERegimen(pp, kind, regimen, 40, endpoint)
        tau = regimen["period"]
        t0 = 39 * tau
        rel = np.linspace(0.0, tau - 1e-9, 600)
        ax.plot(rel, [traj.value(t0 + t, "after") for t in rel], color=colour, lw=2,
                label=f"{cid.replace('steady_state_', '')}: relative time in the steady cycle")
    m = cases["steady_state_pd"]["metrics"]
    ax.set_xlabel("time within the cycle (h)"); ax.set_ylabel("oral: mg/L, pd: response U")
    ax.set_title(f"C. Steady cycles; PD nadir {m['nadir']['value']:.3f} at {m['time_of_nadir']['time']:.2f} h")
    ax.legend(fontsize=7); ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def steady_table(steady, cases):
    lines = ["| case | policy | converged (MANTRA / reference) | analysed cycle (MANTRA / reference) | residuals compared | max relative residual difference |",
             "|---|---|---|---|---:|---:|"]
    for r in steady:
        diff = "—" if r["max_relative_residual_difference"] is None else f"{r['max_relative_residual_difference']:.1e}"
        lines.append(f"| `{r['case']}` | {r['policy']} | {r['mantra_converged']} / {r['oracle_converged']} | "
                     f"{r['mantra_analysed_cycle']} / {r['oracle_analysed_cycle']} | {r['residuals_compared']} | {diff} |")
    return "\n".join(lines)


def fmt(value):
    if value is None:
        return "—"
    return f"{value:.10g}"


def table(rows, case_id):
    lines = ["| metric | kind | status | MANTRA | reference | rel. diff | evaluations |",
             "|---|---|---|---:|---:|---:|---:|"]
    seen = set()
    for r in rows:
        if r["case"] != case_id or r["metric"] in seen:
            continue
        seen.add(r["metric"])
        got = r["mantra_value"] if r["mantra_value"] is not None else r["mantra_time"]
        want = r["oracle_value"] if r["oracle_value"] is not None else r["oracle_time"]
        lines.append(f"| `{r['metric']}` | {r['kind']} | {r['mantra_status']} | {fmt(got)} | {fmt(want)} | "
                     f"{r['error']:.1e} | {r['evaluations']} |")
    return "\n".join(lines)


README = """# Derived metrics: exposure and response summaries (issue #64)

`mantra metrics MODEL EVENTS REQUEST` applies a typed, detachable request — target endpoint,
trajectory semantics, metric list, population layer, numerical policy — to the residual-free
endpoint trajectory of every subject's scenario. The request is a separate artifact from the model:
the report records the model hash, a scenario fingerprint and a request hash, and changing only the
request never changes the first two. Trajectory reads are runtime-only `analysis_probe` events
answered by the *same* kernel forward loop that answers an observation, so a probe can never drift
from a prediction; the subject's own observation records are dropped first (a request analyses the
scenario, not its sampling schedule).

Everything below is regenerated by `just derived-metrics` (also run by `just validation`, a few
seconds): `generate_derived_metrics_fixtures.py` authors the inputs, the real `mantra metrics` CLI
writes `reports/*.json`, `derived_metrics_oracle.py` recomputes every number with independent
numpy/scipy code (closed forms or `solve_ivp` at `rtol = 1e-13`, `quad` with declared kinks, bounded
scalar refinement and `brentq`), and `plot_derived_metrics.py` draws the figures and rewrites this
file. Nothing here was run in CI — the repository has none (issue #13).

## Status by stage

| Stage | Scope | Status |
|---|---|---|
| 1 | Contract, runtime probes, trajectory evaluator, eight finite-window primitives, `typical` and explicit `individual`, CLI + schemas | **shipped**, evidence below |
| 2 | Population draws and parameter-uncertainty composition | **shipped**, evidence below |
| 3 | Periodic regimens and steady-state certification | **shipped**, evidence below |
| 4 | diffsol output integration (`integration_method: ode_output_integral`) for `generic_ode` integrals | **shipped** behind a parity gate; dense-trace cache measured, not built |
| 4 | Residual unexplained variability: `observed_outcome`, censoring policies, `linear_up_log_down` | **shipped**, evidence below |

## Figures

![Trajectories and metrics](assets/trajectories.png)

*A.* The same scenario read two ways: the continuous trajectory has its true Cmax between samples,
the sparse schedule reports a *sample* extremum. They differ, and each report says which it is
(`provenance.trajectory_semantics`, certificate reason `sample_extremum`). *B.* Zero-order
elimination depletes, sits exactly at zero, and a second dose revives it: the maximum, a typed
`flat_plateau` (no time of maximum exists on an exactly flat stretch), a crossing *at* a dose
boundary (a jump), and the time at or below zero, which starts at the kink and not at a grid node.
*C.* A series covariate changes clearance inside the window; the window is partitioned there.
*D.* A PD endpoint (indirect response) is analysed with the same request grammar — no PK accessor.

![Agreement with the reference](assets/oracle_agreement.png)

## Results by case

{cases}

## Population and parameter-uncertainty layers (stage 2)

![Population layers](assets/populations.png)

*Left and middle:* the per-realisation Cmax that MANTRA computes for each latent draw, against an
independent reference sample (numpy draws from the model's Omega, closed-form Bateman Cmax); the
mean of per-draw Cmax and the Cmax of the mean curve are different numbers and only the first is a
population metric. *Right:* every summary statistic in standard errors of a MANTRA-sized sample of
the reference (bootstrapped, hierarchically for the parameter-uncertainty case).

{layers}

## Periodic regimens and steady state (stage 3)

![Steady state](assets/steady_state.png)

*A.* The `periodic_convergence` criterion compares the **complete component state** just before the
first dose of successive cycles (every compartment amount, not only the endpoint) under a declared
scaled norm; the residuals are drawn for four models, one of them with a hidden peripheral
compartment that keeps drifting long after the central amount has settled. *B.* An IV bolus
accumulating to steady state with the analysed cycle marked. *C.* The relative-time steady cycles of
an oral twice-daily regimen and of a PD endpoint. Convergence bookkeeping is recomputed
independently from `solve_ivp` boundary states:

{steady}

Each regimen case's metrics are in the tables above (`steady_state_*`, `fixed_cycles_iv`,
`not_converged_iv`); times in them are relative to the start of the analysed cycle.

{observed}

## Design decisions made in this stage

* **Discontinuities are segment boundaries.** The window is cut at every bolus/extravascular dose,
  infusion start/stop, reset and covariate breakpoint. Integration, extremum search and root finding
  never straddle one; the list is echoed in every certificate.
* **`event_side` is required, not defaulted**, when a window edge, `value_at_time` or a sample time
  coincides with such a boundary. It is applied conservatively (any boundary, not only value jumps).
* **Typed statuses instead of NaN:** `no_crossing`, `flat_plateau`, `empty_window`, `non_finite`,
  `not_converged`. A same-sign touch of a threshold is tangential contact, not a crossing; a jump
  across a boundary is a crossing at the boundary time.
* **A value that reaches the threshold at a kink and stays there** (depleted zero-order) is located
  by a dedicated bisection, and only the `non_strict` convention counts the flat stretch. This was
  found by comparing with the reference: a first implementation returned 11.875 h where the exact
  time at or below zero is 12 h, because it assumed the value only touched the threshold at a node.
* **Scale** multiplies the trajectory before every metric, so thresholds and integrals are in the
  requested output unit; the unit label is recorded, never inferred.
* **Population layer = a metric per draw, then a distribution.** Each subject's latent effect is
  its own keyed ChaCha8 stream (`derived_metric_variability_draw:<draw>`, keyed by seed, subject
  and the outer `replicate`), so results are thread-count invariant; a stochastic layer refuses to
  run without an explicit seed. Summaries are per subject: requested / evaluated / failed /
  summarised counts, a status histogram, type-7 quantiles and the mean and SD of the `ok` values.
* **Parameter uncertainty keeps two axes.** The outer parameter draw (each draw's plan, with its
  own fixed effects, Omega and residual point, from a supported uncertainty report) is the
  stream's `replicate` key, shared by every subject; the inner variability draw is per subject.
  A draw the provider could not evaluate stays as a failed draw in every denominator.
* **Steady state is a numerical claim.** `fixed_cycles` simulates exactly `count` cycles, analyses
  the last and is never reported as converged. `periodic_convergence` needs the residual
  `max_i |s_k,i - s_(k-1),i| / (atol + rtol * |s_k,i|) <= 1` at `consecutive_cycles` boundaries in a
  row; hitting `maximum_cycles` first labels every otherwise-`ok` metric `not_converged`
  (`steady_state_not_reached`) while keeping its value visible. `AUC_tau`, `Cmax_ss`, `Tmax_ss` and
  `Cmin_ss` are ordinary finite-window primitives over the analysed cycle.
* **A regimen replaces the scenario's dosing** (an event document that also doses is rejected, not
  merged), is lowered to ordinary `dose`/`reset` records through the canonical compiler, and all
  window/sample/`value_at_time` times and reported times are relative to the analysed cycle's
  start. `event_side` applies to the window start and `end_event_side` (default the same) to its
  end, so the usual window reads after the dose at its start and before the next dose at its end.
* **No partial certification.** A kernel whose state includes an absorption dose history that no
  amount vector captures (transit absorption, absorption-model mammillary, transit-dosed
  `generic_ode`) refuses `periodic_convergence` and still allows `fixed_cycles`; a scenario with a
  time-varying series covariate is a non-periodic driver and is refused too.
* **Not supported (explicit errors):** EBE-referenced individuals, `dose_values` models, smooth-imputed
  covariates, `iov_lumped`, occasion- and group-level random effects, and derivative-order paths.

{stage4}

## Known limits

* Features narrower than the starting grid spacing (33 nodes per segment) and invisible to it can
  be missed; the tests include a narrow peak that sits between nodes and is found, but this is a
  resolution guarantee, not a proof.
* Flat stretches at a threshold are recognised at grid nodes; a plateau that is only numerically
  flat (an ODE solution converging to it) is measured as flat only if it agrees to
  `absolute_tolerance * 1e-4`.
* Every trajectory read is one full subject execution; batching only happens within a grid. This is
  the reference path; `ode_output_integral` replaces it for `generic_ode` integrals only (see the
  stage 4 section).
"""


def stage4_section(root):
    rows = json.loads((root / "validation/derived_metrics/reports/method_comparison.json").read_text())
    passed = sum(r["passed"] for r in rows)
    lines = [
        "## Performance gate and diffsol output integration (stage 4)\n",
        "The common path integrates by adaptive Simpson refinement over batched trajectory probes, "
        "for every kernel, and stays the reference definition. `numerics.integration_method = "
        "\"ode_output_integral\"` is an opt-in replacement for `integral` and "
        "`time_weighted_average` of a **continuous** trajectory on `generic_ode`: the solver "
        "integrates the endpoint compartment itself (diffsol `integrate_out`, `out_atol` = "
        "`absolute_tolerance`, `out_rtol` = `relative_tolerance`, error-controlled with the state), "
        "one solver run per segment between dose/reset/covariate boundaries, seeded through the same "
        "vector field as the value-only path. It changes the quadrature, never the estimand: both "
        "paths read the same scenario, the same latent draws and the same scale, and the report "
        "names which one produced a value (`certificate.termination_reason`). It carries no error "
        "estimate (diffsol exposes none), so `estimated_error` is empty. Any other kernel, a "
        "`rodas4` value-only solver, a sampled or observed trajectory, and a request with no "
        "integral metric are explicit errors, never a silent fallback.\n",
        f"**{passed}/{len(rows)} case pairs agree.** Each pair is two cases identical in model, "
        f"scenario, metric list and latent draws, differing only in `integration_method`; the "
        f"largest relative difference between any pair of reported values is the second-to-last "
        f"column, against a declared tolerance of {rows[0]['tolerance']:g}. Both are also recomputed "
        f"independently by `derived_metrics_oracle.py` (`solve_ivp` at `rtol = 1e-13`), which is what "
        f"pins them to the truth rather than only to each other. Times are wall clock of the release "
        f"CLI (best of 5 runs, process start-up included), so they are indicative, not a benchmark.\n",
        "| pair | values compared | max relative difference | `adaptive_probe` | `ode_output_integral` |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        name = r["probe_case"].removesuffix("_adaptive_probe")
        lines.append(f"| `{name}` | {r['compared_values']} | {r['max_relative_difference']:.2e} | "
                     f"{r['probe_seconds']:.3f} s | {r['output_seconds']:.3f} s |")
    lines += [
        "",
        "**What the measurement says.** Single-subject requests are dominated by process start-up, so "
        "the output integral is not measurably faster there; the `pd_population_auc` pair (500 keyed "
        "draws x 2 subjects x 2 metrics) is where the per-read cost shows. Earlier measurement "
        "(single runs) found one structural hot spot instead: every probe read re-simulates its "
        "whole scenario, so a `generic_ode` steady-state request re-integrated all 401 burn-in cycles "
        "on each of a metric's hundreds of reads (5.1 s -> 0.7 s once the metrics scenario was "
        "truncated to the analysed cycle, results unchanged). The dense-trace cache is still **not "
        "built**: nothing measured needs it, and a cache would be a second, unchecked route to the "
        "same trajectory.\n",
        "Unit tests in `crates/mantra-engine/tests/derived_metrics.rs` add a Michaelis-Menten "
        "reference computed here from the implicit first integral (bisection, no ODE solver): a "
        "two-dose window and an interior window (both must split at the second bolus, which the "
        "reference is checked to be sensitive to), the declared scale, a tolerance sweep, all three "
        "diffsol-backed solvers, and every rejection path.\n",
    ]
    return "\n".join(lines)


def observed_section(root):
    report = json.loads((root / "validation/derived_metrics/reports/observed_comparison.json").read_text())
    rows, status, control, log = report["rows"], report["status"], report["controls"], report["log_down"]
    passed = sum(r["passed"] for r in rows)
    lines = [
        "## Observed outcomes: residual unexplained variability\n",
        "`trajectory.kind = observed_outcome` is a *different estimand* from `sampled_prediction` on "
        "the same schedule: each schedule point is drawn through the target endpoint's own compiled "
        "error model (the sampler `mantra simulate` uses, with subject-level residual-effect "
        "bindings resolved), then reduced by the sampled reducers. It needs an explicit `seed`; the "
        "noise stream (`derived_metric_observation_noise:<variability_draw>:<noise_draw>`, keyed by "
        "parameter draw and subject) is separate from the latent draws, so enabling it never moves "
        "them. `noise_draws` is an inner axis under any population layer, and every failed or "
        "censored draw stays in the denominators. Hidden-Markov and observed-lag endpoints and "
        "periodic regimens are explicit `Unsupported`.\n",
        "![Observed outcomes](assets/observed_outcome.png)\n",
        f"MANTRA's keyed stream cannot be reproduced in Python, so the reference "
        f"(`derived_metrics_observed.py`) draws its own combined-error noise around the closed-form "
        f"oral trajectory and compares distributions: **{passed}/{len(rows)} statistics** (mean, "
        f"five quantiles, the probability mass of each Tmax schedule point, the fraction of "
        f"realisations that summarise) are within 4.5 bootstrap standard errors of a MANTRA-sized "
        f"sample; the population case resamples whole latent-draw clusters, since 200 latent draws "
        f"(not 4,000 noise draws) limit its precision.\n",
        "**Control (subject-1).** The maximum does not commute with either averaging or noise:\n",
        "| quantity | value |", "|---|---:|",
        f"| latent Cmax at the schedule (residual-free) | {control['cmax_latent_sample']:.4f} |",
        f"| Cmax of the averaged noisy curve | {control['cmax_of_mean_noisy_curve']:.4f} |",
        f"| mean of per-draw observed Cmax, MANTRA | **{control['cmax_observed_mantra_mean']:.4f}** |",
        f"| mean of per-draw observed Cmax, independent | {control['cmax_observed_oracle_mean']:.4f} |\n",
        "**Censoring policies (LLOQ 0.06, decided gate).** A simulated value below the limit is a "
        "distinct, counted state (`certificate.censored_samples`), never silently dropped:\n",
        "| case | subject | realisations | status counts (first metric) | independent censored fraction |",
        "|---|---|---:|---|---:|",
    ]
    for s in status:
        if s["case"].startswith("oral_observed_") and s["case"] != "oral_observed_population":
            counts = ", ".join(f"{k}: {v}" for k, v in sorted(s["status_counts"].items()))
            lines.append(f"| `{s['case']}` | {s['subject']} | {s['realisations']} | {counts} | "
                         f"{s['oracle_censored_fraction']:.3f} |")
    lines += ["", "`keep_value` uses the drawn value, `fail_realisation` returns the typed "
              "`censored_realisation` status with no value, `drop_flagged` removes the point and "
              "reduces the rest (fewer than two left is a typed `empty_window`).\n",
              "**Linear-up/log-down (decided gate).** Applies to `integral` and "
              "`time_weighted_average`; a falling segment with a non-positive endpoint is the typed "
              "`non_finite` status (`non_positive_in_log_down`), never a substituted linear segment, "
              "and crossings/durations are rejected with it. Against an independent recomputation:\n",
              "| subject | metric | MANTRA | reference | linear trapezoid AUC |", "|---|---|---:|---:|---:|"]
    for r in log:
        lines.append(f"| {r['subject']} | `{r['metric']}` | {r['mantra']:.8g} | {r['oracle']:.8g} | "
                     f"{r['linear_trapezoid']:.8g} |")
    lines += ["", "Subject-1 statistics, `oral_observed` (4,000 noise draws):\n",
              "| metric | statistic | MANTRA | reference | s.e. | z |", "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        if r["case"] == "oral_observed" and r["subject"] == "subject-1" and r["statistic"] != "P(summarised)":
            lines.append(f"| `{r['metric']}` | {r['statistic']} | {r['mantra']:.5g} | {r['oracle']:.5g} | "
                         f"{r['standard_error']:.2g} | {r['z']:+.2f} |")
    return "\n".join(lines)


def main(root):
    root = Path(root)
    manifest, cases, rows, distributions, steady = load(root)
    assets = root / "validation/derived_metrics/assets"
    assets.mkdir(parents=True, exist_ok=True)
    figure_trajectories(cases, assets / "trajectories.png")
    figure_agreement(rows, assets / "oracle_agreement.png")
    figure_populations(root, cases, distributions, assets / "populations.png")
    figure_steady_state(root, cases, assets / "steady_state.png")
    sections = []
    for case in manifest["cases"]:
        cid = case["id"]
        if case.get("layer") and case.get("layer") != "regimen":
            continue
        if "method_group" in case:
            continue
        subjects = sorted({r["subject"] for r in rows if r["case"] == cid})
        passed = sum(r["passed"] for r in rows if r["case"] == cid)
        total = sum(1 for r in rows if r["case"] == cid)
        sections.append(
            f"### {case['title']} (`{cid}`)\n\n"
            f"Model `{case['model']}`, events `{case['events']}`, request "
            f"`{case['request_path']}`. {passed}/{total} results agree with the reference to "
            f"{case['tolerance']:g} across subjects {', '.join(subjects)} (first subject shown).\n\n"
            + table([r for r in rows if r["subject"] == subjects[0]], cid)
        )
    layered = []
    controls = {c["case"]: c for c in distributions["mean_curve_controls"]}
    for case in manifest["cases"]:
        cid = case["id"]
        if case.get("layer") not in ("population", "parameter_uncertainty"):
            continue
        stats = [r for r in distributions["rows"] if r["case"] == cid]
        report = cases[cid]["report"]
        control = controls[cid]
        provenance = report["provenance"]
        extra = ""
        if case["layer"] == "parameter_uncertainty":
            pu = provenance["parameter_uncertainty"]
            extra = (f" The outer axis is the {pu['parameter_draws']} draws of "
                     f"`{case['uncertainty_report']}` ({pu['source'].get('provider')}, "
                     f"{pu['source'].get('draw_construction')}, qualified="
                     f"{pu['source'].get('qualified')}); each draw supplies its own Omega.")
        layered.append(
            f"### {case['title']} (`{cid}`)\n\n"
            f"Model `{case['model']}`, events `{case['events']}`, request `{case['request_path']}`; "
            f"seed {provenance['rng_seed']}, {provenance['rng']['algorithm']} keyed streams, "
            f"quantiles by {provenance['quantile_method']}.{extra} "
            f"{sum(r['passed'] for r in stats)}/{len(stats)} summary statistics (mean and five "
            f"quantiles, both subjects) are within 4.5 bootstrap standard errors of a MANTRA-sized "
            f"sample of the independent reference. Mean of per-draw Cmax "
            f"**{control['mean_of_per_draw_cmax_mantra']:.4f}** (reference "
            f"{control['mean_of_per_draw_cmax_oracle']:.4f}) versus Cmax of the mean curve "
            f"**{control['cmax_of_mean_curve']:.4f}**: the maximum does not commute with averaging, "
            f"so the shipped population metric is the former.\n\n"
            f"Subject-1 statistics:\n\n{distribution_table(distributions, cid)}\n\n"
            f"Denominators (nothing is filtered before them):\n\n{denominators(cases, cid)}"
        )
    total = len(rows)
    ok = sum(r["passed"] for r in rows)
    dstats = distributions["rows"]
    body = (README.replace("{cases}", f"**{ok}/{total} results across "
                                      f"{sum(1 for c in manifest['cases'] if c.get('layer') in (None, 'regimen') and 'method_group' not in c)} "
                                      f"scenarios agree with the independent reference.**\n\n"
                                      + "\n\n".join(sections))
                  .replace("{steady}", steady_table(steady, cases))
                  .replace("{observed}", observed_section(root))
                  .replace("{stage4}", stage4_section(root))
                  .replace("{layers}", f"**{sum(r['passed'] for r in dstats)}/{len(dstats)} "
                                       f"distribution statistics agree.**\n\n" + "\n\n".join(layered)))
    (root / "validation/derived_metrics/README.md").write_bytes(body.encode())
    print(f"wrote figures and README ({ok}/{total} agree, "
          f"{sum(r['passed'] for r in dstats)}/{len(dstats)} distribution statistics)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
