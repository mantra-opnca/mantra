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
        traj = oracle.build_trajectory(case, first["subject"], records[first["subject"]], p, request)
        cases[case["id"]] = {
            "case": case, "request": request, "report": report, "traj": traj,
            "metrics": {m["id"]: m for m in first["metrics"]},
        }
    rows = json.loads((root / "validation/derived_metrics/reports/oracle_comparison.json").read_text())
    return manifest, cases, rows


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
| 2 | Population draws and parameter-uncertainty composition | not started: accepted by the schema, rejected as `Unsupported` |
| 3 | Periodic regimens and steady-state certification | not started: accepted by the schema, rejected as `Unsupported` |
| 4 | diffsol output integration / cached traces | deferred until measured |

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
* **Not supported (explicit errors):** population and parameter-uncertainty layers (stage 2),
  periodic regimens (stage 3), EBE-referenced individuals, `dose_values` models, smooth-imputed
  covariates, `iov_lumped`, occasion- and group-level random effects, and derivative-order paths.

## Known limits

* Features narrower than the starting grid spacing (33 nodes per segment) and invisible to it can
  be missed; the tests include a narrow peak that sits between nodes and is found, but this is a
  resolution guarantee, not a proof.
* Flat stretches at a threshold are recognised at grid nodes; a plateau that is only numerically
  flat (an ODE solution converging to it) is measured as flat only if it agrees to
  `absolute_tolerance * 1e-4`.
* Every trajectory read is one full subject execution; batching only happens within a grid. This is
  the simplest correct path (stage 4 is where caching would be measured).
"""


def main(root):
    root = Path(root)
    manifest, cases, rows = load(root)
    assets = root / "validation/derived_metrics/assets"
    assets.mkdir(parents=True, exist_ok=True)
    figure_trajectories(cases, assets / "trajectories.png")
    figure_agreement(rows, assets / "oracle_agreement.png")
    sections = []
    for case in manifest["cases"]:
        cid = case["id"]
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
    total = len(rows)
    ok = sum(r["passed"] for r in rows)
    body = README.replace("{cases}", f"**{ok}/{total} results across {len(manifest['cases'])} cases agree "
                                      f"with the independent reference.**\n\n" + "\n\n".join(sections))
    (root / "validation/derived_metrics/README.md").write_text(body)
    print(f"wrote figures and README ({ok}/{total} agree)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
