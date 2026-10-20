#!/usr/bin/env python3
"""Global-sensitivity evidence, stage 3 (issue #65).

`python3 validation/scripts/explore_sensitivity.py .` does three things and exits non-zero if any
fails:

1. Calibration. MANTRA's production Saltelli path (Rust, `cargo run --example
   sensitivity_calibration`) estimates first-order and total Sobol' indices of Ishigami and
   Sobol-G, which have closed forms, and is compared at equal budget with Monte Carlo, Latin
   hypercube and SciPy's scrambled Sobol', all using one independent numpy implementation of the
   estimators.
2. Real NLME surface. `mantra explore` runs a Saltelli design and a gradient-activity design on the
   simple population fixture; the indices are re-estimated in numpy from the point table (a
   different implementation of the same estimator) and the implicit-adjoint gradients are checked
   against central finite differences of the objective from held slices.
3. Writes validation/explore/sensitivity.md and two figures.
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import explore_efast  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/explore"
FIX, ASSETS = DIR / "fixtures", DIR / "assets"
BIN = ROOT / "target/release/mantra"
EXE = ROOT / "target/release/examples/sensitivity_calibration"
ASSETS.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="mantra-sensitivity-"))

SEEDS = 60
EFAST_RESAMPLES = 2
LOGS = list(range(4, 12))
rng = np.random.default_rng(7)

# ---- analytic functions and their closed-form indices ----------------------------------------
G_A = np.array([0.0, 1.0, 4.5, 9.0, 99.0, 99.0])


def ishigami(x):
    return np.sin(x[:, 0]) + 7 * np.sin(x[:, 1]) ** 2 + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0])


def sobol_g(x):
    return np.prod((np.abs(4 * x - 2) + G_A) / (1 + G_A), axis=1)


def ishigami_exact():
    a, b = 7.0, 0.1
    v = a * a / 8 + b * math.pi ** 4 / 5 + b * b * math.pi ** 8 / 18 + 0.5
    v1 = 0.5 * (1 + b * math.pi ** 4 / 5) ** 2
    v2 = a * a / 8
    v13 = 8 * b * b * math.pi ** 8 / 225
    return np.array([v1, v2, 0]) / v, np.array([v1 + v13, v2, v13]) / v


def g_exact():
    vi = 1 / (3 * (1 + G_A) ** 2)
    v = np.prod(1 + vi) - 1
    st = np.array([vi[i] * np.prod(np.delete(1 + vi, i)) for i in range(len(G_A))]) / v
    return vi / v, st


CASES = {
    "ishigami": dict(f=ishigami, d=3, lo=-math.pi, hi=math.pi, exact=ishigami_exact(), title="Ishigami"),
    "sobol_g": dict(f=sobol_g, d=6, lo=0.0, hi=1.0, exact=g_exact(), title="Sobol G (a = 0, 1, 4.5, 9, 99, 99)"),
}


def numpy_indices(fa, fb, fab):
    """Saltelli (2010) first order (output centered at the pooled mean f0, which leaves the expectation unchanged
    and removes the noise of f0 * mean(f(AB) - f(A))) and Jansen total: an independent implementation."""
    both = np.concatenate([fa, fb])
    v, f0 = both.var(ddof=1), both.mean()
    s = np.array([np.mean((fb - f0) * (c - fa)) / v for c in fab])
    st = np.array([0.5 * np.mean((fa - c) ** 2) / v for c in fab])
    return s, st


def estimate_from_unit(u, f, d, lo, hi):
    a, b = lo + (hi - lo) * u[:, :d], lo + (hi - lo) * u[:, d:]
    fa, fb = f(a), f(b)
    fab = []
    for i in range(d):
        c = a.copy()
        c[:, i] = b[:, i]
        fab.append(f(c))
    return numpy_indices(fa, fb, fab)


def rust_estimates(name, m):
    out = subprocess.run([str(EXE), name, str(m), str(SEEDS)], check=True, capture_output=True, text=True).stdout
    return [(np.array(s), np.array(t)) for s, t in json.loads(out)]


def rmse(estimates, exact):
    err = [np.concatenate([s - exact[0], t - exact[1]]) for s, t in estimates]
    return float(np.sqrt(np.mean(np.square(err))))


results = {}
for name, c in CASES.items():
    d = c["d"]
    rows = {k: [] for k in ("mantra_sobol", "scipy_sobol", "lhs", "mc", "efast")}
    for m in LOGS:
        n = 1 << m
        # eFAST at the same total evaluations N (d + 2): Ns = budget / (d Nr) per curve. Below the smallest
        # sample size with distinct complementary frequencies it is not defined (NaN), not extrapolated.
        ns = n * (d + 2) // (d * EFAST_RESAMPLES)
        rows["efast"].append(rmse([explore_efast.efast(c["f"], d, c["lo"], c["hi"], ns, EFAST_RESAMPLES, rng)
                                   for _ in range(SEEDS)], c["exact"])
                             if ns >= explore_efast.minimum_samples(d) else float("nan"))
        rows["mantra_sobol"].append(rmse(rust_estimates(name, m), c["exact"]))
        rows["scipy_sobol"].append(rmse([estimate_from_unit(
            qmc.Sobol(2 * d, scramble=True, seed=int(rng.integers(1 << 31))).random_base2(m), c["f"], d, c["lo"], c["hi"])
            for _ in range(SEEDS)], c["exact"]))
        rows["lhs"].append(rmse([estimate_from_unit(
            qmc.LatinHypercube(2 * d, seed=int(rng.integers(1 << 31))).random(n), c["f"], d, c["lo"], c["hi"])
            for _ in range(SEEDS)], c["exact"]))
        rows["mc"].append(rmse([estimate_from_unit(rng.random((n, 2 * d)), c["f"], d, c["lo"], c["hi"])
                                for _ in range(SEEDS)], c["exact"]))
    results[name] = rows

evals = lambda d: np.array([(1 << m) * (d + 2) for m in LOGS])  # noqa: E731
slopes = {}
for name, c in CASES.items():
    x = np.log(evals(c["d"]))
    slopes[name] = {}
    for k, v in results[name].items():
        v = np.array(v)
        ok = np.isfinite(v)
        slopes[name][k] = float(np.polyfit(x[ok], np.log(v[ok]), 1)[0]) if ok.sum() >= 3 else float("nan")

for name, rows in results.items():
    # The production path must be a genuine RQMC estimator: clearly better than MC at the top
    # budget, on par with SciPy's independent scrambled Sobol', and converging faster than MC.
    assert rows["mantra_sobol"][-1] < 0.5 * rows["mc"][-1], (name, rows)
    assert rows["mantra_sobol"][-1] < 2.5 * rows["scipy_sobol"][-1], (name, rows)
    assert slopes[name]["mantra_sobol"] < slopes[name]["mc"] - 0.2, (name, slopes[name])
    assert rows["mantra_sobol"][-1] < 0.03, (name, rows)
    # eFAST is a comparator only. It must reproduce the closed forms to a stated tolerance where defined (so the
    # comparison is not against a broken implementation), and it carries a bias floor: it must not beat the
    # production path at the top budget, which is why it is not the production design.
    assert np.isfinite(rows["efast"][-1]) and rows["efast"][-1] < 0.12, (name, rows)
    assert rows["mantra_sobol"][-1] < rows["efast"][-1], (name, rows)

style.use()
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
colors = {"mantra_sobol": style.TEAL, "scipy_sobol": style.ORANGE, "lhs": style.PINK, "mc": style.TEXT_MUTED,
          "efast": style.PURPLE}
labels = {"mantra_sobol": "MANTRA scrambled Sobol'", "scipy_sobol": "SciPy scrambled Sobol'",
          "lhs": "Latin hypercube", "mc": "Monte Carlo", "efast": "eFAST (comparator only)"}
for ax, (name, c) in zip(axes, CASES.items()):
    for k, v in results[name].items():
        ax.loglog(evals(c["d"]), v, "o-" if k != "efast" else "s--", color=colors[k], label=f"{labels[k]} (slope {slopes[name][k]:.2f})" if math.isfinite(slopes[name][k]) else labels[k])
    ax.set_title(c["title"])
    ax.set_xlabel("model evaluations N (d + 2)")
    ax.set_ylabel("RMSE of all S_i and ST_i")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(ASSETS / "sobol_index_convergence.png", dpi=140)
plt.close(fig)


# ---- real NLME surface ------------------------------------------------------------------------
def mantra(*args):
    subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT)


def explore(request, tag):
    bundle = TMP / f"{tag}.bundle"
    mantra("explore", FIX / "simple.model.json", FIX / "simple.events.json", FIX / request,
           "--bundle", bundle, "--overwrite", "--output", TMP / f"{tag}.report.json")
    mantra("verify-bundle", bundle)
    report = json.loads((TMP / f"{tag}.report.json").read_text())
    points = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
    return report, points


rep_s, pts_s = explore("sobol_indices.request.json", "indices")
S = rep_s["summaries"][0]
d3 = len(S["indices"])
n_per, reps = S["points_per_matrix"], S["replicates"]
block = n_per * (d3 + 2)
per_rep = []
for r in range(reps):
    seg = pts_s[r * block:(r + 1) * block]
    assert [p["role"] for p in seg[:n_per]] == ["A"] * n_per
    val = lambda k: np.array([p["value"] for p in seg[k * n_per:(k + 1) * n_per]])  # noqa: E731
    per_rep.append(numpy_indices(val(0), val(1), [val(2 + i) for i in range(d3)]))
np_first = np.mean([s for s, _ in per_rep], axis=0)
np_total = np.mean([t for _, t in per_rep], axis=0)
worst_index = max(max(abs(np_first[i] - ix["first_order"]), abs(np_total[i] - ix["total"]))
                  for i, ix in enumerate(S["indices"]))
assert worst_index < 1e-9, worst_index
assert S["rows_complete"] == S["rows_total"] and rep_s["denominators"]["failed"] == 0

rep_g, pts_g = explore("gradient_activity.request.json", "activity")
G = rep_g["summaries"][0]
assert G["points_gradient_failed"] == 0 and G["points_used"] == G["points_total"]
total_by_axis = {ix["coordinate"]: ix["total"] for ix in S["indices"]}
for entry in G["dgsm"]:
    # DGSM bound >= total index (same box). Allow replicate noise of the index estimate.
    sd = next(ix["total_replicate_sd"] for ix in S["indices"] if ix["coordinate"] == entry["coordinate"])
    assert entry["total_index_upper_bound"] >= total_by_axis[entry["coordinate"]] - 3 * sd, entry

# Adjoint gradient vs central finite differences of the objective (held slice through the point).
one_axis = json.loads((FIX / "gradient_activity.request.json").read_text())
one_axis["axes"] = one_axis["axes"][:1]
one_axis["design"] = {"kind": "scrambled_sobol", "log2_points": 3, "replicates": 1, "seed": 99}
# the gradient is only emitted for the gradient_activity summary
one_axis["summaries"] = [{"kind": "gradient_activity", "evaluand": "population_nll"}]
req1 = TMP / "one_axis.request.json"
req1.write_bytes(json.dumps(one_axis).encode())
bundle1 = TMP / "one_axis.bundle"
mantra("explore", FIX / "simple.model.json", FIX / "simple.events.json", req1, "--bundle", bundle1,
       "--overwrite", "--output", TMP / "one_axis.report.json")
pts1 = [json.loads(l) for l in (bundle1 / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
fd_rows, worst_fd = [], 0.0
H = 1e-4
for p in pts1:
    x = p["axis_values"][0]
    stencil = json.loads(json.dumps(one_axis))
    stencil["axes"][0]["range"] = {"kind": "chart_absolute", "min": x - H, "max": x + H}
    stencil["design"] = {"kind": "tensor_grid", "points_per_axis": 3}
    stencil["summaries"] = []
    rq = TMP / "stencil.request.json"
    rq.write_bytes(json.dumps(stencil).encode())
    out = TMP / "stencil.bundle"
    mantra("explore", FIX / "simple.model.json", FIX / "simple.events.json", rq, "--bundle", out,
           "--overwrite", "--output", TMP / "stencil.report.json")
    v = [json.loads(l)["value"] for l in (out / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
    fd = (v[2] - v[0]) / (2 * H)
    adj = p["axis_gradient"][0]
    rel = abs(adj - fd) / max(1.0, abs(fd))
    worst_fd = max(worst_fd, rel)
    fd_rows.append((x, adj, fd, rel))
assert worst_fd < 1e-4, f"adjoint vs finite-difference gradient mismatch {worst_fd}"

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
xs = np.arange(d3)
w = 0.27
names = [ix["coordinate"] for ix in S["indices"]]
a1.bar(xs - w, [ix["first_order"] for ix in S["indices"]], w, yerr=[ix["first_order_replicate_sd"] for ix in S["indices"]],
       color=style.TEAL, label="first order S_i")
a1.bar(xs, [ix["total"] for ix in S["indices"]], w, yerr=[ix["total_replicate_sd"] for ix in S["indices"]],
       color=style.ORANGE, label="total ST_i")
a1.bar(xs + w, [e["total_index_upper_bound"] for e in G["dgsm"]], w, color=style.PINK, label="DGSM bound on ST_i")
a1.set_xticks(xs, names)
a1.set_ylabel("index (chart box +-0.25)")
a1.set_title("Observed-data Laplace NLL: sensitivity")
a1.legend(fontsize=8)
a2.bar(range(d3), G["eigenvalues"], color=style.TEAL)
a2.set_yscale("log")
a2.set_xticks(range(d3), [f"lambda_{i + 1}" for i in range(d3)])
a2.set_title("Gradient-activity eigenvalues")
fig.tight_layout()
fig.savefig(ASSETS / "nll_sensitivity.png", dpi=140)
plt.close(fig)

# ---- report -----------------------------------------------------------------------------------
cal_rows = []
for name, c in CASES.items():
    for k in ("mantra_sobol", "scipy_sobol", "lhs", "mc", "efast"):
        v = results[name][k]
        fmt = lambda x, p: "n/a" if not math.isfinite(x) else f"{x:.{p}f}"  # noqa: E731
        cal_rows.append(f"| {c['title'].split(' (')[0]} | {labels[k]} | {fmt(v[0], 4)} | {fmt(v[len(v) // 2], 4)} | {fmt(v[-1], 5)} | {fmt(slopes[name][k], 2)} |")
idx_rows = "\n".join(
    f"| {ix['coordinate']} | {ix['first_order']:.3f} +- {ix['first_order_replicate_sd']:.3f} | "
    f"{ix['total']:.3f} +- {ix['total_replicate_sd']:.3f} | {e['nu']:.1f} | {e['total_index_upper_bound']:.3f} |"
    for ix, e in zip(S["indices"], G["dgsm"]))
fd_table = "\n".join(f"| {x:+.4f} | {a:.6f} | {f:.6f} | {r:.1e} |" for x, a, f, r in fd_rows)
eig = ", ".join(f"{v:.1f}" for v in G["eigenvalues"])
(DIR / "sensitivity.md").write_bytes(f"""# Global sensitivity (issue #65, stage 3)

Generated by `python3 validation/scripts/explore_sensitivity.py .` (`just explore`); do not edit by hand.

`mantra explore` computes Saltelli first-order and Jansen total Sobol' indices (`saltelli_sobol` design,
`sobol_indices` summary) and the gradient-activity matrix with DGSM bounds (`gradient_activity` summary) of a
named surface. Design decisions are in [`docs/surface-exploration.md`](../../docs/surface-exploration.md).

## Calibration on closed forms ({SEEDS} independent seeds, equal budget N (d + 2))

Ishigami and Sobol-G have analytical indices. Each cell is the RMSE of all first-order and total indices
against the closed form. The MANTRA row is the production path (the CLI's code); the other rows use one
independent numpy implementation of the same estimators on SciPy / Latin-hypercube / Monte Carlo points.
Assertions: the production path beats MC by more than 2x at the top budget, is within 2.5x of SciPy's
scrambled Sobol', converges at a steeper slope than MC, and its top-budget RMSE is below 0.03.

| function | sampler | RMSE at N=2^{LOGS[0]} | RMSE at N=2^{LOGS[len(LOGS) // 2]} | RMSE at N=2^{LOGS[-1]} | log-log slope |
|---|---|---|---|---|---|
{chr(10).join(cal_rows)}

![convergence](assets/sobol_index_convergence.png)

### eFAST as a comparator only

The eFAST row (`validation/scripts/explore_efast.py`, a small independent numpy implementation of Saltelli,
Tarantola and Chan 1999 with M = 4 harmonics and {EFAST_RESAMPLES} random-phase resamples; SALib is not a dependency) is held
to the same total evaluations N (d + 2): one search curve of Ns = N (d + 2) / (d {EFAST_RESAMPLES}) points per factor and resample. It is
`n/a` below the smallest Ns whose complementary frequencies are distinct (`omega_max / 2M >= d - 1`, so Ns >= 64 (d - 1) + 1).
The script asserts that it reproduces the closed forms (RMSE < 0.12 at the top budget) and that the production path is
more accurate there.

What the comparison shows: eFAST is cheap and competitive at small budgets on smooth functions, but its error
**stops decreasing** (slope near zero on Ishigami) because truncating the Fourier series at M harmonics biases the
indices, whereas the scrambled-Sobol' error keeps falling. The other reasons it is not a production design:
it needs a complete, equally spaced periodic curve per factor, so a failed evaluation cannot be kept as a
typed row with its own failure-indicator indices (the Saltelli path keeps every attempted point and reports
`rows_complete` / `rows_total`); it degrades near non-smooth features; frequency interference biases the indices;
it assumes independent inputs; and it has no replicate-SD uncertainty. Use it only on complete, failure-free runs
(for example a cheap time-course screen, where its d Nr Ns cost can be below Saltelli's N (d + 2)).

Unit tests in `cargo test -p mantra-explore` (`tests/sensitivity.rs`) assert the closed forms to 0.02,
the Ishigami DGSM values to 1%, the rank-one activity matrix of a linear function, thread-count
invariance and resume of the Saltelli design, failure-indicator indices, and request validation.

## Real NLME surface (simple population fixture, chart box +-0.25 about the anchor)

Observed-data `LaplaceContinuous` NLL, nuisance coordinates held at the anchor, conditional modes re-solved
at every point. Saltelli design 2^{int(math.log2(n_per))} x ({d3} + 2) x {reps} replicates = {rep_s['denominators']['requested']} points
(failed: {rep_s['denominators']['failed']}); gradient-activity design {rep_g['denominators']['requested']} Sobol' points
({G['points_used']} with gradients, {G['points_gradient_failed']} gradient failures). Output variance {S['variance']:.2f}.

| coordinate | S_i (mean +- replicate SD) | ST_i | nu_i = E[(df/dx_i)^2] | DGSM bound on ST_i |
|---|---|---|---|---|
{idx_rows}

Activity eigenvalues: {eig}. Eigenvectors are in `report.json`; they are in unscaled chart coordinates.

![sensitivity](assets/nll_sensitivity.png)

Independent checks run by the script: the indices re-estimated in numpy from the point table agree with the
report to {worst_index:.1e}; the DGSM bound is at least the total index for every axis; the bundle verifies.

### Adjoint gradient vs finite differences

The activity matrix uses the exact implicit-adjoint chart gradient. Eight points of a one-axis (`log_CL`)
design are compared with central differences (h = {H}) of the objective from held slices through the same
points, a different mechanism for the same derivative. Max relative error {worst_fd:.1e}.

| log_CL | adjoint | central difference | relative error |
|---|---|---|---|
{fd_table}

## Policies and limits

* **Measure.** Axes are independent and uniform on their chart box. Correlated or non-uniform input
  ensembles are not expressible in the request and are never silently assumed; an index is a statement about
  the box, not about the posterior or the data-generating population.
* **Failures.** Objective indices use only rows whose A, B and all AB points evaluated (selection-conditioned,
  with `rows_complete` / `rows_total` reported). The indicator of failure has its own indices over every row.
* **Clipping.** Raw replicate-mean estimates are reported; clipped copies and a `clipped` flag are alongside.
* **Uncertainty.** The replicate SD is the sampling-uncertainty measure (it needs at least two replicates). An opt-in
  percentile `bootstrap` gives intervals from one replicate; it resamples rows as if iid, which is conservative for a
  randomized quasi-Monte Carlo design (see `followups.md`). The first-order estimator is centered at the pooled
  mean of A and B, so the indices are invariant to a constant shift of the output (a population NLL's mean dwarfs its
  spread).
* **Dimension.** A and B are the two halves of one 2d-dimensional sequence, so at most 10 axes.
* **Activity** on a profiled surface is the envelope gradient (the axis components of the adjoint gradient at each
  point's nuisance optimum; non-converged points are excluded and counted), checked in `followups.md`.
  `population_mixture` plans are rejected by the underlying adjoint gradient.
* DGSM bound: `ST_i <= (b - a)^2 nu_i / (pi^2 V)` for a uniform factor on `[a, b]`; it is an upper bound only,
  `nu_i` and `V` are estimated from the same points, and it is not itself an index.
""".encode())
shutil.rmtree(TMP)
print("sensitivity evidence OK; numpy-vs-report index diff", worst_index, "adjoint-vs-FD", worst_fd)
