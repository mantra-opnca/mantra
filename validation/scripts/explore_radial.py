#!/usr/bin/env python3
"""Fisher-radial audit evidence, stage 4 (issue #65).

`python3 validation/scripts/explore_radial.py .` fits the simple population fixture, then audits the
`LaplaceContinuous` surface around the fitted point with `mantra explore` (design `fisher_radial`):

* the exact observed Laplace Hessian as the metric (q -> 1 at small radius is an independent check of
  the audit itself on a real model) vs the optimizer's `ExpectedBlockProduct` metric (how far its
  curvature is from the surface's),
* the same radii on the chart ray, the natural-scale ray (reparameterization ablation) and the
  geodesic of the varying metric,
* a one-axis audit of an Omega coordinate (nonlinear, with a boundary) and of `log_CL` held vs
  profiled (the held-vs-profiled gap in chart units),

re-derives q from the point table in numpy, asserts the independent checks and writes
validation/explore/radial.md and its figure. Analytical closed forms are in
`cargo test -p mantra-explore --test radial`.
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/explore"
FIX, ASSETS = DIR / "fixtures", DIR / "assets"
BIN = ROOT / "target/release/mantra"
ASSETS.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="mantra-radial-"))
MODEL, EVENTS = FIX / "simple.model.json", FIX / "simple.events.json"
SMALL = [0.05, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
LARGE = [1.0, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0, 48.0]


def mantra(*args):
    subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT, capture_output=True)


def request(name, axes, radii, curve, metric, directions="metric_eigenvectors", nuisance="held_at_anchor",
            write=False):
    body = {
        "schema_version": "mantra.surface-exploration-request/v1alpha1",
        "anchor": {"kind": "fit_report"},
        "axes": [{"coordinate": a} for a in axes],
        "nuisance_treatment": {"kind": nuisance},
        "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "fisher_radial", "radii": radii, "directions": directions, "curve": curve,
                   "metric": metric},
        "summaries": [{"kind": "fisher_radial_audit", "evaluand": "population_nll"}],
    }
    path = (FIX if write else TMP) / f"{name}.request.json"
    path.write_text(json.dumps(body, indent=2) + "\n")
    return path


def explore(path, name, fit):
    out = TMP / f"{name}.report.json"
    bundle = TMP / f"{name}.bundle"
    mantra("explore", MODEL, EVENTS, path, "--fit-report", fit, "--bundle", bundle, "--overwrite",
           "--output", out)
    mantra("verify-bundle", bundle)
    report = json.loads(out.read_text())
    points = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
    return report, points


def rederive(report, points):
    """q recomputed from the raw point table, independent of the Rust summary code."""
    audit = report["summaries"][0]
    f0 = next(p["value"] for p in points if p["radial"]["direction"] is None)
    worst = 0.0
    for d, direction in enumerate(audit["directions"]):
        for entry in direction["entries"]:
            r = entry["radius"]
            f = {s: next((p["value"] for p in points if p["radial"]["direction"] == d
                          and p["radial"]["sign"] == s and p["radial"]["radius"] == r), None)
                 for s in (1, -1)}
            for key, val in (("q_plus", None if f[1] is None else 2 * (f[1] - f0) / r**2),
                             ("q_minus", None if f[-1] is None else 2 * (f[-1] - f0) / r**2),
                             ("q_even", None if None in f.values() else (f[1] + f[-1] - 2 * f0) / r**2)):
                assert (entry[key] is None) == (val is None), (key, entry)
                if val is not None:
                    worst = max(worst, abs(entry[key] - val))
    return worst


def series(audit, key, direction):
    return [e[key] for e in audit["directions"][direction]["entries"]]


started = time.time()
fit_path = TMP / "fit.json"
mantra("fit", MODEL, EVENTS, "--output", fit_path)
fit = json.loads(fit_path.read_text())
assert fit["converged"]
FITARG = fit_path

chart = {"kind": "chart_ray"}
natural = {"kind": "natural_ray"}
geodesic = {"kind": "geodesic", "steps_per_interval": 4, "metric_step": 1e-3}
three = ["log_CL", "log_V", "log_Ka"]

runs = {}
specs = {
    "observed_chart": (three, SMALL, chart, "observed_laplace_hessian"),
    "expected_chart": (three, [0.5, 2.0, 8.0, 32.0, 64.0, 128.0], chart, "expected_block_product"),
    "observed_chart_large": (three, LARGE, chart, "observed_laplace_hessian"),
    "observed_natural_large": (three, LARGE, natural, "observed_laplace_hessian"),
    "observed_geodesic_large": (three, [1.0, 2.0, 3.0, 4.0, 8.0], geodesic, "observed_laplace_hessian"),
    "expected_geodesic": (three, [0.5, 2.0, 8.0, 32.0, 64.0, 128.0], geodesic, "expected_block_product"),
}
timings = {}
for name, (axes, radii, curve, metric) in specs.items():
    t = time.time()
    path = request(f"radial_{name}", axes, radii, curve, metric, write=name in {
        "observed_chart", "expected_chart", "observed_natural_large"})
    runs[name] = explore(path, name, FITARG)
    timings[name] = time.time() - t
t = time.time()
runs["omega"] = explore(request("radial_omega", ["omega_log_cholesky_0_0"], [1, 2, 4, 8, 16, 32, 64, 2048], chart,
                                "observed_laplace_hessian", directions="coordinate_axes"), "omega", FITARG)
timings["omega"] = time.time() - t

# Held vs profiled log_CL, compared in *chart units*: the held run's radii are the profiled run's chart
# offsets scaled by the held metric, so the two surfaces are read at identical displacements.
t = time.time()
prof_radii = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
prof, prof_pts = explore(request("radial_profile", ["log_CL"], prof_radii, chart, "observed_laplace_hessian",
                                 directions="coordinate_axes", nuisance="profiled"), "profile", FITARG)
pa = prof["summaries"][0]
v_prof = pa["directions"][0]["vector"][0]
offsets = [r * v_prof for r in prof_radii]
probe, _ = explore(request("radial_probe", ["log_CL"], [1.0], chart, "observed_laplace_hessian",
                           directions="coordinate_axes"), "probe", FITARG)
g_held = probe["summaries"][0]["metric_matrix"][0][0]
held_radii = [o * math.sqrt(g_held) for o in offsets]
held, held_pts = explore(request("radial_held", ["log_CL"], held_radii, chart, "observed_laplace_hessian",
                                 directions="coordinate_axes"), "held", FITARG)
timings["profile_vs_held"] = time.time() - t
ha = held["summaries"][0]

# ---- independent checks ---------------------------------------------------------------------
worst_rederive = max(rederive(*runs[n]) for n in runs)
worst_rederive = max(worst_rederive, rederive(prof, prof_pts), rederive(held, held_pts))
obs = runs["observed_chart"][0]["summaries"][0]
exp_ = runs["expected_chart"][0]["summaries"][0]
q_small = [series(obs, "q_even", d)[0] for d in range(3)]
assert all(abs(q - 1) < 5e-3 for q in q_small), f"observed-Hessian q at r=0.05 is {q_small}"
for name in runs:
    rep = runs[name][0]
    assert rep["summaries"][0]["center_failure"] is None, name
assert worst_rederive < 1e-12, worst_rederive
geo = runs["observed_geodesic_large"][0]["summaries"][0]
geo_exp = runs["expected_geodesic"][0]["summaries"][0]
assert geo["geodesic_max_norm_drift"] < 1e-5, geo["geodesic_max_norm_drift"]
def first_failure(name):
    radii = [p["radial"]["radius"] for p in runs[name][1] if p["status"] == "evaluation_failed"]
    return min(radii) if radii else None


assert first_failure("expected_geodesic") is None or first_failure("expected_geodesic") > 8.0
assert first_failure("observed_geodesic_large") is None or first_failure("observed_geodesic_large") >= 2.0
prof_q = series(pa, "q_even", 0)
assert abs(prof_q[0] - 1) < 0.03, prof_q
# at identical chart displacements the profile never exceeds the held slice, and the gap opens
gaps = []
for i, off in enumerate(offsets):
    fp = pa["directions"][0]["entries"][i]
    fh = ha["directions"][0]["entries"][i]
    if None in (fp["f_plus"], fh["f_plus"]):
        continue
    gaps.append((off, fh["f_plus"] - pa["center_nll"], fp["f_plus"] - pa["center_nll"]))
assert all(h >= p - 1e-6 for _, h, p in gaps), gaps
shutil.copy(fit_path, TMP / "fit.keep")

# ---- figure -------------------------------------------------------------------------------------
style.use()
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
a = ax[0, 0]
for d in range(3):
    a.plot(SMALL, series(obs, "q_even", d), "o-", color=style.SERIES[d], label=f"observed Hessian, eigen {d}")
    a.plot(exp_["directions"][d]["entries"] and [e["radius"] for e in exp_["directions"][d]["entries"]],
           series(exp_, "q_even", d), "s--", color=style.SERIES[d], alpha=0.8,
           label=f"ExpectedBlockProduct, eigen {d}")
a.axhline(1.0, color=style.TEXT_MUTED, ls=":")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel("Fisher radius r"); a.set_ylabel("q_even(r)")
a.set_title("metric calibration against the actual surface")
a.legend(fontsize=6, loc="center", bbox_to_anchor=(0.5, 0.62))

a = ax[0, 1]
om = runs["omega"][0]["summaries"][0]["directions"][0]["entries"]
rr = [e["radius"] for e in om]
a.plot(rr, [e["q_plus"] for e in om], "o-", color=style.TEAL, label="q(+r)")
a.plot(rr, [e["q_minus"] for e in om], "o-", color=style.ORANGE, label="q(-r)")
a.plot(rr, [e["q_even"] for e in om], "o--", color=style.PURPLE, label="q_even")
a.axhline(1.0, color=style.TEXT_MUTED, ls=":")
a.set_xscale("log"); a.set_xlabel("Fisher radius r"); a.set_ylabel("q")
a.set_title("Omega (0,0): nonlinear, asymmetric, ends")
a.legend(fontsize=8)

a = ax[1, 0]
curve_runs = {"chart ray": runs["observed_chart_large"][0], "natural ray": runs["observed_natural_large"][0],
              "geodesic": runs["observed_geodesic_large"][0]}
for (label, rep), color in zip(curve_runs.items(), (style.TEAL, style.ORANGE, style.PURPLE)):
    au = rep["summaries"][0]
    for sign_key, ls in (("q_plus", "-"), ("q_minus", "--")):
        y = [e[sign_key] for e in au["directions"][2]["entries"]]
        x = [e["radius"] for e in au["directions"][2]["entries"]]
        pts = [(xx, yy) for xx, yy in zip(x, y) if yy is not None]
        if pts:
            a.plot(*zip(*pts), ls, marker="o", color=color, label=f"{label} {sign_key[-4:]}" if ls == "-" else None)
a.axhline(1.0, color=style.TEXT_MUTED, ls=":")
a.set_xscale("log"); a.set_xlabel("Fisher radius r"); a.set_ylabel("q (solid +, dashed -)")
a.set_title("reparameterization ablation (stiffest direction)")
a.legend(fontsize=8)

a = ax[1, 1]
a.plot([g[0] for g in gaps], [g[1] for g in gaps], "o-", color=style.ORANGE, label="held at anchor")
a.plot([g[0] for g in gaps], [g[2] for g in gaps], "o-", color=style.TEAL, label="profiled")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel("log CL offset (chart units)"); a.set_ylabel("NLL - NLL at anchor")
a.set_title("held vs profiled at identical chart offsets")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ASSETS / "fisher_radial.png", dpi=140)

# ---- README -------------------------------------------------------------------------------------
def fmt(v, p=3):
    return "n/a" if v is None else f"{v:.{p}f}"


def qtable(au, directions=None):
    lines = ["| direction | r | q(+r) | q(-r) | q_even | odd slope | odd/even |", "|---|---|---|---|---|---|---|"]
    for d in au["directions"]:
        for e in d["entries"]:
            lines.append(f"| {d['label']} | {e['radius']:g} | {fmt(e['q_plus'])} | {fmt(e['q_minus'])} | "
                         f"{fmt(e['q_even'])} | {fmt(e['odd_slope'], 4)} | {fmt(e['odd_to_even'], 3)} |")
    return "\n".join(lines)


def eig_norms(au):
    return ", ".join(f"{d['label']}: |v|_chart = {np.linalg.norm(d['vector']):.4f}" for d in au["directions"])


den = {n: runs[n][0]["denominators"] for n in runs}
den_row = lambda n: f"{den[n]['requested']}/{den[n]['attempted']}/{den[n]['successful']}/{den[n]['failed']}"
nat = runs["observed_natural_large"][0]["summaries"][0]
nat_fail = [(d["label"], d["first_failure_radius_plus"], d["first_failure_radius_minus"]) for d in nat["directions"]]
chart_large = runs["observed_chart_large"][0]["summaries"][0]
geo_vs_chart = max(
    abs(g["q_even"] - c["q_even"])
    for gd, cd in zip(geo["directions"], chart_large["directions"])
    for g, c in zip(gd["entries"], cd["entries"])
    if g["q_even"] is not None and c["q_even"] is not None
)
geo_vs_chart_exp = max(
    abs(g["q_even"] - c["q_even"])
    for gd, cd in zip(geo_exp["directions"], exp_["directions"])
    for g, c in zip(gd["entries"], cd["entries"])
    if g["q_even"] is not None and c["q_even"] is not None
)
def at(au, d, r, key):
    return next(e[key] for e in au["directions"][d]["entries"] if e["radius"] == r)


abl = {k: (at(v, 2, 1.0, "q_plus"), at(v, 2, 1.0, "q_minus"), at(v, 2, 2.0, "q_plus"), at(v, 2, 2.0, "q_minus"))
       for k, v in (("chart ray", chart_large), ("natural ray", nat), ("geodesic", geo))}
assert abs(abl["chart ray"][2] - 1) < 0.01 and abs(abl["natural ray"][2] - 1) > 0.1, abl
abl_rows = "\n".join(f"| {k} | {a:.3f} | {b:.3f} | {c:.3f} | {d:.3f} |" for k, (a, b, c, d) in abl.items())
omega_fail = (runs["omega"][0]["summaries"][0]["directions"][0]["first_failure_radius_plus"],
              runs["omega"][0]["summaries"][0]["directions"][0]["first_failure_radius_minus"])
ratio_exp_obs = [series(exp_, "q_even", d)[0] for d in range(3)]
gap_rows = "\n".join(f"| {o:.4f} | {h:.6f} | {p:.6f} | {h / p:.3f} |" for o, h, p in gaps)

(DIR / "radial.md").write_text(f"""# Fisher-radial audit (issue #65, stage 4)

Generated by `python3 validation/scripts/explore_radial.py .` (`just explore`); do not edit by hand.

`mantra explore` with `design.kind = fisher_radial` sends rays from the anchor in directions of unit Fisher norm
and reads `q(r, v) = 2 (f(x(r)) - f(x0)) / r^2` off the actual `LaplaceContinuous` objective, with every
subject's conditional modes re-solved at every point. `q = 1` where the declared metric is the surface's own
curvature. `q_even = (f(+r) + f(-r) - 2 f0) / r^2` is the slope-free part (an anchor that is not exactly
stationary adds a linear term to `q(+-r)`), and `odd slope = (f(+r) - f(-r)) / (2r)`. Design decisions are in
[`docs/surface-exploration.md`](../../docs/surface-exploration.md); closed-form checks (a quadratic whose
Hessian is the metric has `q = 1` at every radius, `e^x - x - 1`, the exact geodesic of `g = e^(2x)`, a natural
ray leaving the positive domain at a predicted radius, failures kept in the denominators) are in
`cargo test -p mantra-explore --test radial`.

Anchor: the converged `mantra fit` of the simple population fixture (objective {fit['objective']:.6f}); axes
`log_CL`, `log_V`, `log_Ka`, other coordinates held at the anchor.

## Independent checks

* **The audit itself, on a real model.** With the exact observed Hessian of the Laplace objective (implicit
  function theorem) as the metric, `q_even` at `r = 0.05` is {', '.join(f'{q:.4f}' for q in q_small)} for the
  three eigen-directions. The metric comes from the IFT closure and `q` from objective values, so this is two
  code paths agreeing on the curvature.
* **`q` re-derived from the point table.** Recomputing every `q` from the raw NDJSON rows in numpy matches the
  report to {worst_rederive:.1e}, including which entries are absent.
* **Geodesic integrator.** Worst `|g(w, w) - 1|` along every integrated ray: {geo['geodesic_max_norm_drift']:.1e}
  (arc-length parameterization is preserved; the analytic `g = e^(2x)` geodesic is exact in the tests).

## Is the optimizer's metric calibrated to the surface?

Radii are measured in the metric, so the same `q` curve under two metrics asks how far each one is from the
surface. The optimizer metric `ExpectedBlockProduct` (eta = 0 expected information times the Laplace
random-effect block) overstates this fixture's curvature: `q_even` at the smallest radius is
{', '.join(f'{q:.3f}' for q in ratio_exp_obs)} for its three eigen-directions (1 would be calibrated; the observed Hessian
gives 1.000). Over r <= 8 `q_even` moves by less than 1% for every direction under both metrics, so the gap
is a scale mismatch, not nonlinearity; the expected-block-product `q` only departs from its plateau at r >= 32
in the stiffest direction, where the slope term appears. This is a calibration statement about *this* metric on *this*
three-subject fixture, not a statement about the model; it does not change fitting, which only uses the metric as a
preconditioner.

Expected-block-product metric, chart ray (requested/attempted/successful/failed {den_row('expected_chart')}):

{qtable(exp_)}

Observed-Hessian metric, chart ray ({den_row('observed_chart')}):

{qtable(obs)}

## Nonlinearity and boundary: an Omega coordinate

`omega_log_cholesky_0_0` is the log of the first Cholesky diagonal. Along it the surface bends and is asymmetric
(`q(+r)` and `q(-r)` separate by more than 2x by `r = 4`). The rays are walked out to a real boundary: the
minus ray stops evaluating at r = {omega_fail[1]} and the plus ray at r = {omega_fail[0]}, where the variance,
the square of that pivot, underflows to zero on one side and overflows on the other (denominators
{den_row('omega')}). The failed points stay in the table and the denominators. A variance that is merely small
is a positive definite matrix and evaluates: until issue #278 the minus ray stopped at `r = 64`, at a variance
near `1e-14`, on `mantra_model::cholesky`'s absolute pivot threshold.

{qtable(runs['omega'][0]['summaries'][0])}

## Reparameterization ablation and the geodesic arm

The same radii in the same metric, walked along three curves: straight in the chart (`log` for positive
parameters), straight in *natural* scale for the log-chart axes (`theta(r) = theta0 (1 + r v)`), and the geodesic of
the varying observed-Hessian metric (RK4, Christoffel symbols from central differences of the metric).
Natural-scale rays leave the positive domain, which is a boundary found by the curve; first failing radii
(plus, minus) per direction: {'; '.join(f'{l}: {a}, {b}' for l, a, b in nat_fail)} (denominators
{den_row('observed_natural_large')}). The geodesic arm needs a metric evaluation per finite-difference stencil per
RK4 stage ({timings['expected_geodesic']:.1f} s here for 6 rays x 6 radii) and holds the nuisance coordinates at the
anchor; it is a research arm, not the default.

Stiffest direction (`eigen_2`), observed-Hessian metric:

| curve | q(+1) | q(-1) | q(+2) | q(-2) |
|---|---|---|---|---|
{abl_rows}

On the log-chart axes the chart ray stays within 1% of `q = 1` through r = 2 and the natural-scale ray does not:
its `q(+2)` and `q(-2)` are {abl['natural ray'][2]:.2f} and {abl['natural ray'][3]:.2f}. The same surface is far
closer to its metric's quadratic in the model's log chart than in natural scale, which is the reparameterization the
audit exists to expose.

**Neither declared metric stays a metric away from the anchor.** The geodesic arm failed first at r =
{first_failure('observed_geodesic_large')} under the observed Hessian (denominators requested/attempted/successful/
failed {den_row('observed_geodesic_large')}) and at r = {first_failure('expected_geodesic')} under
`ExpectedBlockProduct` ({den_row('expected_geodesic')}); every failed row is kept with the integrator's reason,
`metric tensor is not positive definite`. The cause is not isolated here; the likely one is that the held coordinates
are no longer at their conditional optimum, so the metric in the weakly identified Omega and residual directions of
a three-subject fit loses positive definiteness within a few Fisher units (observed) or tens of units (expected). The chart-ray audit,
which needs the metric only at the anchor, is available under either; the geodesic arm is meaningful only inside
the radius where it evaluates. Over the radii where both evaluate, max |q_even(geodesic) - q_even(chart ray)| is
{geo_vs_chart:.2e} (observed) and {geo_vs_chart_exp:.2e} (expected).

![fisher radial](assets/fisher_radial.png)

## Held vs profiled `log_CL`

A profiled surface has the Schur complement as its metric: {pa['metric_matrix'][0][0]:.1f} against the held sub-block
{pa['held_block_matrix'][0][0]:.1f}. Read at identical chart offsets (the held radii are rescaled by the held
metric), the profile never exceeds the held slice and the gap opens with displacement:

| log CL offset | held NLL - anchor | profiled NLL - anchor | held / profiled |
|---|---|---|---|
{gap_rows}

`q_even` of the profile at the smallest radius is {fmt(prof_q[0], 4)} (the Schur complement as metric), falling to
{fmt(prof_q[-2], 3)} by r = {prof_radii[-2]:g}, where the nuisance coordinates move nonlinearly. The profile minimizer
is the stage 1 one (single start, finite-difference gradients).

## Scope and limits

* Denominators of every run are printed beside its table; a failed point is a row with its reason, never a
  silent omission.
* One metric family: the declared `ExpectedBlockProduct` and observed Laplace Hessian; no other metric kinds
  qualify yet (`population_mixture` plans are rejected by the metric itself).
* Geodesics hold the other coordinates at the anchor; a profiled geodesic is rejected, not approximated.
* A radius is a *Fisher* distance at the anchor; `q` curves from different metrics are comparable only through
  the chart offsets in `vector`.
* Single anchor and one fixture: this is an audit of how this metric describes this surface, not a calibration of
  any estimator's coverage.
* Wall time of the script's own explore steps: {', '.join(f'{k} {v:.1f} s' for k, v in timings.items())}
  (total {time.time() - started:.1f} s including the fit).
""")
shutil.rmtree(TMP)
print("radial evidence OK; worst rederive", worst_rederive, "q(r=0.05)", q_small)
