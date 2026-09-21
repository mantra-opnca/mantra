#!/usr/bin/env python3
"""Render the hidden-Markov evidence figures and README tables (issue #82, stage 7).

Reads validation/hidden_markov_likelihoods/reports/evidence.json and reports/seizure_chain_states.json
(written by the `hidden_markov_evidence` example) and regenerates, in validation/hidden_markov_likelihoods/:

  assets/hidden-markov-errors.{png,svg}       every accuracy and derivative check on a log scale
  assets/hidden-markov-sampler.{png,svg}      state and transition z-scores, and the score-mean check
  assets/hidden-markov-information.{png,svg}  Monte Carlo score information against the observed curvature
  assets/hidden-markov-recovery.{png,svg}     parameter recovery through the default Rtr
  assets/hidden-markov-model.{png,svg}        the chain as a state diagram: true and fitted probabilities and rates
  assets/hidden-markov-states.{png,svg}       simulated data: true latent states, counts and the fitted posterior, per subject
  assets/hidden-markov-seizures.{png,svg}     four subjects: counts, baseline, true state and posterior probability
  assets/hidden-markov-emissions.{png,svg}    count distributions by true state against the fitted emission mixture
  assets/hidden-markov-cost.{png,svg}         what each path costs against a plain Poisson, and forward-pass scaling
  README.md between the `evidence:start` / `evidence:end` markers: the accuracy, derivative, sampler,
  information and recovery tables.

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds

ds.use()

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/hidden_markov_likelihoods"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
evidence = json.loads((DIR / "reports/evidence.json").read_text())
states_report = json.loads((DIR / "reports/seizure_chain_states.json").read_text())
accuracy = evidence["accuracy"]
derivatives = evidence["derivatives"]
sampler = evidence["sampler"]
information = evidence["information"]
recovery = evidence["recovery"]
truth = evidence["truth"]
implementation = evidence["implementation"]
details = states_report["details"]

TOL = {"accuracy": 1e-12, "gradient": 1e-7, "hessian": 1e-5, "third": 1e-5, "fourth": 1e-4, "jet": 1e-10,
       "adjoint": 1e-4, "directional": 1e-6, "cross": 1e-6, "z": 4.5, "mismatched_z": 8.0, "control": 0.05,
       "recovery": 0.25, "indefinite": 0.5, "information_ratio": 3.0}

for a in accuracy:
    assert a["max_relative_error_vs_scipy"] < TOL["accuracy"], (a["scenario"], "vs scipy")
    assert a["max_relative_error_vs_oracle"] < TOL["accuracy"], (a["scenario"], "vs oracle")
    assert a["transposed_chain_difference"] > TOL["control"], (a["scenario"], "the transposed chain must differ")
    for p in a["pipeline"]:
        assert p["max_relative_error"] < TOL["accuracy"], (a["scenario"], p["pattern"])
for d in derivatives:
    if "gradient_error" in d and "hessian_error" in d:
        assert d["gradient_error"] < TOL["gradient"], (d["scenario"], d["quantity"], "gradient")
        assert d["hessian_error"] < TOL["hessian"], (d["scenario"], d["quantity"], "hessian")
    if "third_order_error" in d:
        assert d["third_order_error"] < TOL["third"], "third order"
        assert d["fourth_order_error"] < TOL["fourth"], "fourth order"
    if d["quantity"].startswith("Hessian-vector"):
        assert d["error"] < TOL["jet"], "jet"
    if "adjoint_error" in d:
        assert d["adjoint_error"] < TOL["adjoint"], "adjoint"
        assert d["directional_error"] < TOL["directional"], "directional"
        assert d["cross_error"] < TOL["cross"], "cross"
for s in sampler:
    if "max_abs_z_initial" in s:
        assert s["max_abs_z_initial"] < TOL["z"], (s["scenario"], "initial state")
        assert s["max_abs_z_transition"] < TOL["z"], (s["scenario"], "transitions")
    else:
        assert s["matched_worst_abs_z"] < TOL["z"], "score mean"
        assert s["mismatched_worst_abs_z"] > TOL["mismatched_z"], "the mismatched scorer must fail"
assert information["fraction_subject_hessians_indefinite"] > TOL["indefinite"], "observed curvature is not a usable metric here"
for row in information["diagonal"]:
    ratio = row["monte_carlo_outer_product"] / row["mean_observed_hessian"]
    assert 1 / TOL["information_ratio"] < ratio < TOL["information_ratio"], (row["parameter"], ratio)
for p in recovery["parameters"]:
    assert p["relative_error"] < TOL["recovery"], (p["parameter"], "median recovery")


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"{name}.{ext}", dpi=140)
    plt.close(fig)


# ---- errors -------------------------------------------------------------------------------------------------

labels, values, colors = [], [], []
for a in accuracy:
    labels.append(f"{a['scenario']}\nvs scipy grid")
    values.append(max(a["max_relative_error_vs_scipy"], 1e-17))
    colors.append(ds.TEAL)
    labels.append(f"{a['scenario']}\nvs Rust oracle")
    values.append(max(a["max_relative_error_vs_oracle"], 1e-17))
    colors.append(ds.PURPLE)
for d in derivatives:
    if "gradient_error" in d and "hessian_error" in d:
        labels.append(f"{d['scenario']}\n{d['quantity'].split(' (')[0][:22]}\nHessian")
        values.append(d["hessian_error"])
        colors.append(ds.ORANGE)
    if "third_order_error" in d:
        labels.append("two_state\norder 3")
        values.append(d["third_order_error"])
        colors.append(ds.BLUE)
        labels.append("two_state\norder 4")
        values.append(d["fourth_order_error"])
        colors.append(ds.BLUE)
    if "adjoint_error" in d:
        labels.append("seizure_chain\ntwo-phase adjoint")
        values.append(d["adjoint_error"])
        colors.append(ds.PINK)
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.bar(range(len(values)), values, color=colors)
ax.set_yscale("log")
ax.set_xticks(range(len(values)))
ax.set_xticklabels(labels, fontsize=6.5)
ax.set_ylabel("max relative error")
ax.set_title("Hidden-Markov accuracy: value, derivatives, order 3/4, adjoint")
ax.grid(axis="y")
save(fig, "hidden-markov-errors")

# ---- sampler ------------------------------------------------------------------------------------------------

chain_rows = [s for s in sampler if "max_abs_z_initial" in s]
score = [s for s in sampler if "matched_worst_abs_z" in s][0]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
ax = axes[0]
x = np.arange(len(chain_rows))
ax.bar(x - 0.18, [s["max_abs_z_initial"] for s in chain_rows], 0.36, color=ds.TEAL, label="initial state")
ax.bar(x + 0.18, [s["max_abs_z_transition"] for s in chain_rows], 0.36, color=ds.PURPLE, label="transitions")
ax.axhline(TOL["z"], color=ds.ORANGE, linestyle="--", label=f"limit {TOL['z']:g}")
ax.set_xticks(x)
ax.set_xticklabels([s["scenario"] for s in chain_rows])
ax.set_ylabel("max |z|")
ax.set_title("Drawn states vs declared probabilities")
ax.legend()
ax = axes[1]
ax.bar(["sampler = scorer", "scorer with T_QA + 0.8"], [score["matched_worst_abs_z"], score["mismatched_worst_abs_z"]],
       color=[ds.TEAL, ds.PINK])
ax.axhline(TOL["z"], color=ds.ORANGE, linestyle="--")
ax.set_yscale("log")
ax.set_ylabel("worst |z| of the residual-coordinate score mean")
ax.set_title("Sampler agrees with the likelihood")
save(fig, "hidden-markov-sampler")

# ---- information --------------------------------------------------------------------------------------------

rows = information["diagonal"]
fig, ax = plt.subplots(figsize=(9.5, 3.8))
x = np.arange(len(rows))
ax.bar(x - 0.18, [r["monte_carlo_outer_product"] for r in rows], 0.36, color=ds.TEAL, label="Monte Carlo score outer product")
ax.bar(x + 0.18, [r["mean_observed_hessian"] for r in rows], 0.36, color=ds.ORANGE, label="mean observed Laplace Hessian")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels([r["parameter"].replace("omega_log_cholesky_0_0", "log chol(omega)") for r in rows], rotation=20, fontsize=8)
ax.set_ylabel("diagonal information")
ax.set_title(f"Expected information of the chain ({information['subject_draws']} subject scores); "
             f"{100 * information['fraction_subject_hessians_indefinite']:.0f}% of subject Hessians are indefinite")
ax.legend()
save(fig, "hidden-markov-information")

# ---- recovery -----------------------------------------------------------------------------------------------

params = recovery["parameters"]
fig, axes = plt.subplots(1, len(params), figsize=(2.0 * len(params) + 1, 3.6))
for ax, p in zip(axes, params):
    est = np.array(p["estimates"])
    lo, hi = np.percentile(est, [5, 95])
    span = max(hi - lo, 0.2 * abs(p["truth"]), 0.2)
    ax.axhline(p["truth"], color=ds.ORANGE, linestyle="--", label="truth")
    ax.scatter(np.random.default_rng(1).uniform(-0.15, 0.15, len(est)), est, color=ds.PURPLE, s=26, alpha=0.85)
    ax.plot([0, 0], [p["q25"], p["q75"]], color=ds.TEAL, linewidth=6, alpha=0.5, label="IQR")
    ax.set_ylim(min(lo, p["truth"]) - 0.4 * span, max(hi, p["truth"]) + 0.4 * span)
    clipped = int(((est < ax.get_ylim()[0]) | (est > ax.get_ylim()[1])).sum())
    ax.set_title(p["parameter"] + (f"\n({clipped} off-scale)" if clipped else ""), fontsize=9)
    ax.set_xticks([])
axes[0].legend(fontsize=7)
n_fit = len([r for r in recovery["runs"] if not r.get("failed")])
fig.suptitle(f"Recovery through the default Rtr: {n_fit} of {len(recovery['runs'])} fits returned", y=0.995)
save(fig, "hidden-markov-recovery")

# ---- the worked example -------------------------------------------------------------------------------------

records = details["records"]
by_subject = {}
for r in records:
    by_subject.setdefault(r["subject"], []).append(r)
subject_names = sorted(by_subject)

# model diagram: true and fitted chain
fig, ax = plt.subplots(figsize=(9.5, 4.6))
ax.set_xlim(0, 10)
ax.set_ylim(-0.3, 4.6)
ax.axis("off")
centers = {"calm": (2.2, 2.2), "cluster": (7.8, 2.2)}
rates = {"calm": "Poisson(baseline)", "cluster": f"Poisson(baseline + {details['burst']['truth']:g})"}
for name, (x, y) in centers.items():
    color = ds.TEAL if name == "calm" else ds.PINK
    ax.add_patch(plt.Circle((x, y), 1.05, facecolor=color, alpha=0.25, edgecolor=color, linewidth=2))
    ax.text(x, y + 0.25, name, ha="center", fontsize=13, color=ds.TEXT_LIGHT)
    ax.text(x, y - 0.35, rates[name], ha="center", fontsize=8, color=ds.TEXT_MUTED)
tp, fp = details["true_transition"], details["fitted_transition"]
ep = details["empirical_transition"]
def label(a, b):
    return f"true {tp[a][b]:.2f}\nsimulated {ep[a][b]:.2f}\nfitted {fp[a][b]:.2f}"
ax.annotate("", xy=(6.65, 2.75), xytext=(3.35, 2.75), arrowprops=dict(arrowstyle="->", color=ds.ORANGE, lw=2, connectionstyle="arc3,rad=-0.25"))
ax.text(5.0, 3.7, "calm -> cluster (T_CB)\n" + label(0, 1), ha="center", fontsize=8, color=ds.TEXT_LIGHT)
ax.annotate("", xy=(3.35, 1.65), xytext=(6.65, 1.65), arrowprops=dict(arrowstyle="->", color=ds.BLUE, lw=2, connectionstyle="arc3,rad=-0.25"))
ax.text(5.0, 0.15, "cluster -> calm (T_BC)\n" + label(1, 0), ha="center", fontsize=8, color=ds.TEXT_LIGHT)
ax.text(0.15, 0.35, f"stay calm: true {tp[0][0]:.2f}, simulated {ep[0][0]:.2f}, fitted {fp[0][0]:.2f}", fontsize=8, color=ds.TEXT_MUTED)
ax.text(9.85, 0.35, f"stay in cluster: true {tp[1][1]:.2f}, simulated {ep[1][1]:.2f}, fitted {fp[1][1]:.2f}", fontsize=8, color=ds.TEXT_MUTED, ha="right")
ax.text(5.0, 2.2, f"initial cluster probability\ntrue {details['true_initial'][1]:.2f}, fitted {details['fitted_initial'][1]:.2f}", ha="center", fontsize=8, color=ds.TEXT_MUTED)
ax.set_title("The hidden chain behind the seizure counts (worked example)", pad=14)
save(fig, "hidden-markov-model")

# heat strips: true state, posterior, counts
weeks = sorted({r["week"] for r in records})
grid_state = np.full((len(subject_names), len(weeks)), np.nan)
grid_post = np.full_like(grid_state, np.nan)
grid_count = np.full_like(grid_state, np.nan)
for i, name in enumerate(subject_names):
    for r in by_subject[name]:
        j = weeks.index(r["week"])
        grid_state[i, j] = 1.0 if r["true_state"] == "cluster" else 0.0
        grid_post[i, j] = r["posterior_cluster"]
        grid_count[i, j] = r["count"]
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
fig = plt.figure(figsize=(10, 8.4))
grid = fig.add_gridspec(3, 2, width_ratios=[40, 1], hspace=0.28, wspace=0.03)
axes = [fig.add_subplot(grid[i, 0]) for i in range(3)]
cbar_axes = [fig.add_subplot(grid[i, 1]) for i in range(3)]
extent = [weeks[0] - 0.5, weeks[-1] + 0.5, len(subject_names), 0]
cm = ListedColormap([ds.TEAL, ds.PINK])
axes[0].imshow(grid_state, aspect="auto", cmap=cm, vmin=0, vmax=1, interpolation="nearest", extent=extent)
axes[0].set_title("True latent state (dark = missing week)")
cbar_axes[0].axis("off")
cbar_axes[0].legend(handles=[Patch(color=ds.TEAL, label="calm"), Patch(color=ds.PINK, label="cluster")],
                    loc="center left", fontsize=6, frameon=False, bbox_to_anchor=(-1.5, 0.5))
im1 = axes[1].imshow(grid_post, aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest", extent=extent)
axes[1].set_title("Fitted posterior P(cluster | the subject's counts), forward-backward at the fitted parameters")
fig.colorbar(im1, cax=cbar_axes[1])
im2 = axes[2].imshow(grid_count, aspect="auto", cmap="viridis", interpolation="nearest", extent=extent)
axes[2].set_title("Simulated weekly seizure counts")
fig.colorbar(im2, cax=cbar_axes[2])
for ax in axes:
    ax.set_yticks(np.arange(len(subject_names)) + 0.5)
    ax.set_yticklabels(subject_names, fontsize=6)
axes[2].set_xlabel("week")
for ax in axes[:2]:
    ax.tick_params(labelbottom=False)
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"hidden-markov-states.{ext}", dpi=140)
plt.close(fig)

# four subjects with counts, baseline, posterior
show = subject_names[:4]
fig, axes = plt.subplots(len(show), 1, figsize=(9.5, 1.9 * len(show)), sharex=True)
axes = np.atleast_1d(axes)
for ax, name in zip(axes, show):
    mine = by_subject[name]
    t = np.array([r["week"] for r in mine])
    y = np.array([r["count"] for r in mine])
    cluster = np.array([r["true_state"] == "cluster" for r in mine])
    ax.bar(t[~cluster], y[~cluster], width=0.8, color=ds.TEAL, label="calm week (true)")
    ax.bar(t[cluster], y[cluster], width=0.8, color=ds.PINK, label="cluster week (true)")
    ax.plot(t, [r["true_baseline"] for r in mine], color=ds.ORANGE, linewidth=1.6, label="true baseline")
    ax.plot(t, [r["fitted_baseline"] for r in mine], color=ds.BLUE, linewidth=1.2, linestyle="--", label="fitted baseline")
    twin = ax.twinx()
    twin.plot(t, [r["posterior_cluster"] for r in mine], color=ds.PURPLE, linewidth=1.4, marker="o", markersize=2.5, label="P(cluster)")
    twin.set_ylim(0, 1.05)
    twin.set_ylabel("P(cluster)", fontsize=7)
    ax.set_ylabel(name)
axes[0].legend(ncol=4, fontsize=6.5, loc="upper right")
axes[-1].set_xlabel("week")
fig.suptitle("Weekly seizure counts, baseline (generic_ode) and the hidden cluster state", y=0.995)
save(fig, "hidden-markov-seizures")

# emissions: counts by true state against the fitted mixture
from scipy import stats
ks = np.arange(0, 26)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, state, color, shift in ((axes[0], "calm", ds.TEAL, 0.0), (axes[1], "cluster", ds.PINK, details["burst"]["fitted"])):
    mine = [r for r in records if r["true_state"] == state]
    hist = np.array([sum(1 for r in mine if r["count"] == k) for k in ks]) / max(len(mine), 1)
    model = np.mean([stats.poisson.pmf(ks, r["fitted_baseline"] + shift) for r in mine], axis=0)
    ax.bar(ks, hist, color=color, alpha=0.7, label=f"simulated weeks ({len(mine)})")
    ax.plot(ks, model, color=ds.ORANGE, marker="o", markersize=3, label="fitted emission, averaged over weeks")
    ax.set_title(f"{state} weeks")
    ax.set_xlabel("seizures in the week")
    ax.legend(fontsize=7)
axes[0].set_ylabel("fraction of weeks")
save(fig, "hidden-markov-emissions")

# implementation cost
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
cost = implementation["path_cost"]
x = np.arange(len(cost))
axes[0].bar(x - 0.18, [c["hidden_markov_ms"] for c in cost], 0.36, color=ds.PINK, label="hidden_markov_likelihood")
axes[0].bar(x + 0.18, [c["plain_poisson_ms"] for c in cost], 0.36, color=ds.TEAL, label="plain Poisson (per-record)")
axes[0].set_yscale("log")
axes[0].set_xticks(x)
axes[0].set_xticklabels([c["path"].replace("two-phase adjoint gradient", "adjoint\ngradient").replace(" + ", "\n+ ").replace(" (dense)", "\n(dense)") for c in cost], fontsize=6.5)
axes[0].set_ylabel(f"ms per call, one {implementation['cost_subject_records']}-record generic_ode subject")
axes[0].set_title("Cost of each derivative path")
axes[0].legend(fontsize=7)
spike = json.loads((ROOT / "validation/hidden_markov_spike/reports/cost.json").read_text())
for states_, color in ((2, ds.TEAL), (3, ds.PURPLE), (5, ds.ORANGE)):
    rows = [r for r in spike if r["states"] == states_ and r["order"] == 2 and r["dimension"] == 3]
    axes[1].plot([r["records"] for r in rows], [r["seconds"] * 1e3 for r in rows], marker="o", color=color, label=f"K = {states_}")
axes[1].set_xlabel("records T")
axes[1].set_ylabel("ms per forward pass (order 2, 3 coordinates)")
axes[1].set_title("Forward recursion: linear in T, about K^2 T")
axes[1].legend(fontsize=7)
save(fig, "hidden-markov-cost")

# ---- README tables ------------------------------------------------------------------------------------------

lines = ["### Scenarios", "",
         "| scenario | states | what it is |", "|---|--:|---|"]
for a in accuracy:
    lines.append(f"| `{a['scenario']}` | {a['states']} | {a['title']}: " + "; ".join(a["description"]) + " |")
lines += ["", "### Accuracy against scipy and the independent oracle", "",
          "The production subject-level forward algorithm scores every case of a committed scipy brute-force grid "
          "(`fixtures/scipy_grid.json`, written by `validation/scripts/generate_hidden_markov_grid.py`: every state "
          "path enumerated in natural scale with `scipy.stats.poisson`, no recursion) and the same cases against an "
          "independent Rust all-paths oracle. *Pipeline* rows push a subject with missing and excluded records "
          "through prediction, record states and the objective at three random-effect values. A transposed "
          "transition matrix moves the value by the *control* amount, so agreement is not vacuous.", "",
          "| scenario | grid cases | max rel. error vs scipy | vs Rust oracle | pipeline (all observed / missing+excluded) | transposed-chain control |",
          "|---|--:|--:|--:|---|--:|"]
for a in accuracy:
    pipeline = " / ".join(f"{p['max_relative_error']:.1e}" for p in a["pipeline"]) or "n/a (generic_ode)"
    lines.append(f"| `{a['scenario']}` | {a['grid_cases']} | {a['max_relative_error_vs_scipy']:.1e} | "
                 f"{a['max_relative_error_vs_oracle']:.1e} | {pipeline} | {a['transposed_chain_difference']:.2f} |")
lines += ["", "### Derivatives", "",
          "Automatic derivatives of the forward algorithm against finite differences of the production objective "
          "(orders 3 and 4: against finite differences of the next lower automatic order, every tensor entry). The "
          "Hessian-vector jet contracts the Hessian against the direction; on `generic_ode` the two-phase adjoint "
          "(forward pass, subject-level `d nll / d prediction`, backward sweep), the forward directional derivative "
          "and the conditional-mode cross term are checked against the joint gradient and finite differences.", "",
          "| scenario | quantity | errors |", "|---|---|---|"]
for d in derivatives:
    errs = ", ".join(f"{k.replace('_error', '')} {v:.1e}" for k, v in d.items() if k.endswith("error"))
    lines.append(f"| `{d['scenario']}` | {d['quantity']} | {errs} |")
lines += ["", f"Limits: value `{TOL['accuracy']:g}`; gradient `{TOL['gradient']:g}`; Hessian `{TOL['hessian']:g}`; "
          f"order 3 `{TOL['third']:g}`; order 4 `{TOL['fourth']:g}` (finite-difference limited); adjoint "
          f"`{TOL['adjoint']:g}`.", "",
          "### Simulation", "",
          "Simulation draws the latent path (one step per scored record) and then each record from the state it "
          f"reaches. Over {chain_rows[0]['replicates']} simulated subjects the drawn first state and every "
          "transition follow the declared probabilities, and the residual-coordinate score of the objective has mean "
          "zero over simulated data. The same score with a different `T_QA` is decisively off zero.", "",
          "| scenario | states | max abs z, initial state | max abs z, transitions |", "|---|---|--:|--:|"]
for s in chain_rows:
    lines.append(f"| `{s['scenario']}` | {', '.join(s['states'])} | {s['max_abs_z_initial']:.2f} | {s['max_abs_z_transition']:.2f} |")
lines += ["", f"Score-mean check (`two_state`): worst |z| `{score['matched_worst_abs_z']:.2f}` when the scorer is the "
          f"sampler's model (limit `{TOL['z']:g}`), `{score['mismatched_worst_abs_z']:.1f}` when `T_QA` is off by 0.8 "
          f"(must exceed `{TOL['mismatched_z']:g}`).", "",
          "### Expected information: the Monte Carlo score outer product", "",
          f"On the seizure chain at its true parameters ({information['subjects']} subjects, "
          f"{information['samples']} simulated replicates, {information['subject_draws']} subject scores, "
          f"{information['seconds']:.1f} s) the per-subject score outer product `(1/S) sum s s^T` is positive "
          "semi-definite and has the same diagonal scale as the mean observed Laplace Hessian of the same replicates "
          f"(ratio within `{TOL['information_ratio']:g}`x; they differ because the Laplace approximation is not exact). "
          f"The observed curvature is not a usable metric on its own: **{100 * information['fraction_subject_hessians_indefinite']:.0f}%** "
          "of the subject Hessians are not positive definite.", "",
          "| coordinate | Monte Carlo outer product | mean observed Hessian |", "|---|--:|--:|"]
for r in information["diagonal"]:
    lines.append(f"| `{r['parameter']}` | {r['monte_carlo_outer_product']:.3g} | {r['mean_observed_hessian']:.3g} |")
lines += ["", "### Parameter recovery through the default `Rtr`", "",
          f"Each of {len(recovery['runs'])} datasets simulates {recovery['subjects']} subjects for {recovery['weeks']:g} weeks "
          "from the true chain (random effects and latent path drawn), then refits from a perturbed start "
          "(fixed effects by `exp(+/-0.25)`, residual coordinates by +0.5 / -0.4) with the default `Rtr` "
          "(the metric is the Monte Carlo score outer product, reported in every fit's diagnostics). "
          "Failed and non-converged fits stay in the denominator; each estimate is the returned model.", "",
          "| parameter | truth | median | IQR | relative error |", "|---|--:|--:|---|--:|"]
for p in params:
    lines.append(f"| `{p['parameter']}` | {p['truth']:g} | {p['median']:.3g} | {p['q25']:.3g} to {p['q75']:.3g} | {100 * p['relative_error']:.1f}% |")
om = recovery["omega_r0"]
lines.append(f"| `omega R0` (variance) | {om['truth']:g} | {om['median']:.3g} | | {100 * abs(om['median'] - om['truth']) / om['truth']:.0f}% |")
converged = [r for r in recovery["runs"] if r.get("converged")]
failed = [r for r in recovery["runs"] if r.get("failed")]
lines += ["", f"Of {len(recovery['runs'])} fits, {len(converged)} met the strict `1e-5` gradient certificate, "
          f"{len(recovery['runs']) - len(converged) - len(failed)} returned without it (all below a final gradient norm of "
          f"`{max([r['final_gradient_norm'] for r in recovery['runs'] if not r.get('failed') and not r.get('converged')] or [0]):.0e}`) "
          f"and {len(failed)} raised an error (seed(s) {', '.join(str(r['seed']) for r in failed) or 'none'}: "
          "a trial random-effect step drove the ODE baseline negative, so an identity-link Poisson rate left its support). "
          f"Median wall time per fit `{np.median([r['seconds'] for r in recovery['runs'] if 'seconds' in r]):.1f}` s. "
          f"Every median is within {int(100 * TOL['recovery'])}% of the truth (in units of `max(|truth|, 0.5)`).", "",
          ]

# ---- the worked example: simulated data and latent states -----------------------------------------------------

dataset = details["subjects"]
post = details["posterior"]
obj = details["objective"]
lines += ["", "### The worked example: simulated data and latent states", "",
          f"The data in `fixtures/seizure_chain.events.json` are recovery dataset seed {states_report['seed']}: "
          f"{len(dataset)} subjects, {sum(d['scored_weeks'] for d in dataset)} scored weeks "
          f"({sum(d['missing_weeks'] for d in dataset)} missing weeks, which the chain steps across without a transition), "
          f"simulated from the true chain. The true weekly states are in `reports/seizure_chain_states.json`; "
          "the figures below show them beside what the fitted chain implies.", "",
          "![The chain](assets/hidden-markov-model.png)", "",
          "![Simulated states, posterior and counts](assets/hidden-markov-states.png)", "",
          "![Four subjects](assets/hidden-markov-seizures.png)", "",
          "#### Per-subject summary of the simulated data", "",
          "| subject | scored weeks | missing weeks | total seizures | true cluster weeks | longest cluster run | conditional-mode eta(R0) |",
          "|---|--:|--:|--:|--:|--:|--:|"]
for d in dataset:
    lines.append(f"| {d['subject']} | {d['scored_weeks']} | {d['missing_weeks']} | {d['total_seizures']:g} | "
                 f"{d['cluster_weeks']} | {d['longest_cluster_run']} | {d['eta_r0']:+.2f} |")
occ = details["occupancy"]
mc = details["mean_count_by_true_state"]
tp, ep, fp = details["true_transition"], details["empirical_transition"], details["fitted_transition"]
tc = details["transition_counts"]
lines += ["", "#### Latent states: occupancy, transitions and emissions", "",
          "| | calm | cluster |", "|---|--:|--:|",
          f"| weeks in the state (true) | {occ['calm']} | {occ['cluster']} |",
          f"| mean seizures per week (true state) | {mc['calm']:.2f} | {mc['cluster']:.2f} |",
          f"| initial probability, true / fitted | {details['true_initial'][0]:.3f} / {details['fitted_initial'][0]:.3f} | "
          f"{details['true_initial'][1]:.3f} / {details['fitted_initial'][1]:.3f} |", "",
          "| transition | true | simulated (count) | fitted |", "|---|--:|--:|--:|",
          f"| calm -> calm | {tp[0][0]:.3f} | {ep[0][0]:.3f} ({tc[0][0]}) | {fp[0][0]:.3f} |",
          f"| calm -> cluster | {tp[0][1]:.3f} | {ep[0][1]:.3f} ({tc[0][1]}) | {fp[0][1]:.3f} |",
          f"| cluster -> calm | {tp[1][0]:.3f} | {ep[1][0]:.3f} ({tc[1][0]}) | {fp[1][0]:.3f} |",
          f"| cluster -> cluster | {tp[1][1]:.3f} | {ep[1][1]:.3f} ({tc[1][1]}) | {fp[1][1]:.3f} |", "",
          f"`BURST` (extra weekly seizures in a cluster): true {details['burst']['truth']:g}, fitted {details['burst']['fitted']:.3g}. "
          f"The fit returned objective `{obj['at_fit']:.2f}` in {obj['iterations']} iterations "
          f"(converged: {obj['converged']}) against `{obj['at_true_parameters']:.2f}` at the true parameters on the same data.", "",
          "![Counts by state](assets/hidden-markov-emissions.png)", "",
          "#### What the fitted chain implies about each week", "",
          f"Smoothed `P(cluster)` by an independent forward-backward at the fitted parameters (an illustration computed by the "
          f"evidence example; MANTRA does not decode states): mean `{post['mean_in_true_cluster_weeks']:.2f}` in true cluster weeks "
          f"against `{post['mean_in_true_calm_weeks']:.2f}` in true calm weeks, `{100 * post['accuracy_at_0_5']:.0f}%` of the "
          f"{post['scored_records']} weeks classified correctly at 0.5, mean log loss `{post['mean_log_loss']:.2f}`.", "",
          "#### The first weeks of the first subject", "",
          "| week | count | true state | true baseline | fitted baseline | fitted P(cluster) |", "|--:|--:|---|--:|--:|--:|"]
first = sorted({r["subject"] for r in details["records"]})[0]
for r in [r for r in details["records"] if r["subject"] == first][:12]:
    lines.append(f"| {r['week']:g} | {r['count']:g} | {r['true_state']} | {r['true_baseline']:.2f} | "
                 f"{r['fitted_baseline']:.2f} | {r['posterior_cluster']:.2f} |")

# ---- implementation ----------------------------------------------------------------------------------------

comp = implementation["compiled"]
theta = implementation["theta"]
mcm = theta["monte_carlo_metric"]
lines += ["", "### Implementation inside MANTRA", "",
          "#### The compiled chain", "",
          f"The wire kind compiles to a `CompiledCustomLikelihood` with family `{comp['family']}` and expected-information support "
          f"`{comp['expected_information']}`; each state keeps the stand-alone likelihood its emission would have on its own, and the "
          "initial and transition tables are relative logits indexed by declared state order. "
          f"The per-record `observed_nll` slot is a sentinel (`ln(-1)`): {comp['per_record_slot'].split(': ')[1]}.", "",
          "| state | emission family | emission's own residual parameters |", "|---|---|---|"]
for st in comp["states"]:
    lines.append(f"| `{st['id']}` | {st['family']} | {', '.join(f'`{x}`' for x in st['own_parameters']) or 'none'} |")
names = [st["id"] for st in comp["states"]]
lines += ["", "| logit table | " + " | ".join(f"to `{n}`" for n in names) + " |", "|---|" + "---|" * len(names),
          "| initial | " + " | ".join(comp["initial"]) + " |"]
for n, row in zip(names, comp["transition"]):
    lines.append(f"| from `{n}` | " + " | ".join(row) + " |")
lines += ["", "Residual coordinate layout (the chain's `parameter_ids`, emission parameters first, then the initial "
          "logits, then each transition row): " + ", ".join(f"`{x}`" for x in comp["residual_parameter_layout"]) + ".", "",
          "#### Coordinates and the fitters' metric", "",
          f"The Laplace closure's `theta` is `[fixed_log; residual; omega_log_cholesky; pi]`: {theta['fixed']} fixed, "
          f"{theta['residual']} residual and {theta['omega_log_cholesky']} Omega coordinate(s) here "
          f"({', '.join(f'`{n}`' for n in theta['names'])}). The fitters' Fisher-type metric is block-diagonal "
          f"`[fixed | omega | residual]`. With no per-record Fisher weight it is the diagonal blocks of a Monte Carlo score outer product: "
          f"{mcm['replicates']} simulated population replicates of {mcm['subjects']} subjects give {mcm['subject_scores']} subject scores "
          f"and cost `{mcm['seconds_per_assembly']:.2f}` s per assembly (once per accepted iterate, shared by the three blocks).", "",
          "#### Which paths run the chain, and their cost", "",
          "| path | `hidden_markov_likelihood` (ms) | plain Poisson (ms) | ratio |", "|---|--:|--:|--:|"]
for c in implementation["path_cost"]:
    lines.append(f"| {c['path']} | {c['hidden_markov_ms']:.3g} | {c['plain_poisson_ms']:.3g} | {c['hidden_markov_ms'] / c['plain_poisson_ms']:.1f}x |")
lines += ["", f"Timings are one call on a {implementation['cost_subject_records']}-record `generic_ode` subject on the same baseline "
          "(the chain against a plain per-record Poisson); the dense third/fourth-order tensors dominate. The forward "
          "recursion itself is linear in the record count and about `K^2` in the state count.", "",
          "![Cost](assets/hidden-markov-cost.png)", "",
          "### Figures", "",
          "![Accuracy](assets/hidden-markov-errors.png)", "",
          "![Sampler](assets/hidden-markov-sampler.png)", "",
          "![Information](assets/hidden-markov-information.png)", "",
          "![Recovery](assets/hidden-markov-recovery.png)"]

readme = DIR / "README.md"
text = readme.read_text()
block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_text(text)
print(f"wrote figures and README evidence ({len(accuracy)} scenarios, {len(params)} recovery rows)")
