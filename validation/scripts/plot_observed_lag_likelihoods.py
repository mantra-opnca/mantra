#!/usr/bin/env python3
"""Render the observed-lag evidence figures and README tables (issue #82, stage 6).

Reads validation/observed_lag_likelihoods/reports/evidence.json (written by the `observed_lag_evidence`
example) and regenerates, in validation/observed_lag_likelihoods/:

  assets/observed-lag-transitions.{png,svg}  simulated transition frequencies vs the model, with a lag-blind control
  assets/observed-lag-errors.{png,svg}       every accuracy check per scenario, on a log scale
  assets/observed-lag-fisher.{png,svg}       the Fisher weight conditional on each lag state, production vs oracle
  assets/observed-lag-recovery.{png,svg}     parameter-recovery forest plot through the default Rtr
  README.md between the `evidence:start` / `evidence:end` markers: the accuracy, sampler and recovery tables.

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
DIR = ROOT / "validation/observed_lag_likelihoods"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
evidence = json.loads((DIR / "reports/evidence.json").read_text())
scenarios = evidence["scenarios"]
transitions = evidence["transitions"]
recovery = evidence["recovery"]

TOL = {"nll": 1e-10, "norm": 1e-8, "d1": 1e-6, "d2": 1e-5, "residual": 1e-5, "fisher": 1e-6,
       "transition": 0.01, "blind": 0.05, "z": 4.0, "blind_z": 8.0, "ar": 0.03, "recovery": 0.35,
       # A fit that stops is at a stationary point: the worst final gradient norm of a recovery row.
       "recovery_gradient": 1e-3}

for s in scenarios:
    assert s["nll_vs_scipy"] < TOL["nll"], (s["name"], "nll vs scipy")
    assert s["nll_vs_oracle"] < TOL["nll"], (s["name"], "nll vs oracle")
    assert s["normalisation"] < TOL["norm"], (s["name"], "normalisation")
    assert s["d1_error"] < TOL["d1"], (s["name"], "d1")
    assert s["d2_error"] < TOL["d2"], (s["name"], "d2")
    assert s["residual_gradient_error"] < TOL["residual"], (s["name"], "residual gradient")
    for f in s["fisher"]:
        assert f["relative_error"] < TOL["fisher"], (s["name"], f["lag"], "fisher weight")
for t in transitions:
    assert t["max_abs_error"] < TOL["transition"], (t["scenario"], "transition frequencies")
    assert t["blind_max_abs_error"] > TOL["blind"], (t["scenario"], "the lag-blind control must fail")
assert all(abs(z) < TOL["z"] for z in evidence["chain_z"]["strict"]), "chain z statistic"
assert abs(evidence["chain_z"]["blind"]) > TOL["blind_z"], "the lag-blind chain control must fail"
ar = evidence["autoregression"]
assert abs(ar["estimate"] - ar["truth"]) < TOL["ar"], "autoregression"
assert abs(ar["blind_estimate"]) < TOL["ar"], "the blind chain has no autoregression to find"
for r in recovery:
    assert abs(r["median"] - r["truth"]) / abs(r["truth"]) < TOL["recovery"], (r["scenario"], r["parameter"])
    assert r["max_final_gradient_norm"] < TOL["recovery_gradient"], (
        r["scenario"], r["parameter"], "a recovery fit stopped away from a stationary point",
        r["max_final_gradient_norm"])


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"{name}.{ext}", dpi=140)
    plt.close(fig)


# ---- transitions --------------------------------------------------------------------------------------------

fig, axes = plt.subplots(1, len(transitions), figsize=(5.6 * len(transitions), 3.6), squeeze=False)
for ax, t in zip(axes[0], transitions):
    states, outcomes = t["states"], t["outcomes"]
    n = len(states) * len(outcomes)
    x = np.arange(n)
    flat = lambda m: [v for row in m for v in row]
    ax.bar(x - 0.27, flat(t["model"]), 0.27, color=ds.TEAL, label="model (production)")
    ax.bar(x, flat(t["empirical"]), 0.27, color=ds.PURPLE, label="lag-aware sampler")
    ax.bar(x + 0.27, flat(t["blind"]), 0.27, color=ds.ORANGE, label="lag-blind sampler (control)")
    ax.set_xticks(x, [f"{int(s)}->{int(o)}" for s in states for o in outcomes], fontsize=8)
    ax.set_xlabel("previous state -> outcome", fontsize=8)
    ax.set_ylabel("probability")
    ax.set_title(f"{t['scenario']}: P(y | previous), prediction {t['prediction']:g}", fontsize=9)
    ax.grid(True, axis="y")
axes[0][0].legend(fontsize=7)
fig.suptitle(f"Transition frequencies of a simulated chain of {evidence['chain_steps']:,} records", fontsize=11)
save(fig, "observed-lag-transitions")

# ---- errors -------------------------------------------------------------------------------------------------

checks = [
    ("nll vs scipy", lambda s: s["nll_vs_scipy"]),
    ("nll vs oracle", lambda s: s["nll_vs_oracle"]),
    ("|total - 1|", lambda s: s["normalisation"]),
    ("d/d pred, order 1", lambda s: s["d1_error"]),
    ("d/d pred, order 2", lambda s: s["d2_error"]),
    ("d/d residual", lambda s: s["residual_gradient_error"]),
    ("Fisher weight", lambda s: max(f["relative_error"] for f in s["fisher"])),
]
fig, ax = plt.subplots(figsize=(9.0, 4.6))
width = 0.8 / len(checks)
for k, (label, fn) in enumerate(checks):
    values = [max(fn(s), 1e-17) for s in scenarios]
    ax.bar(np.arange(len(scenarios)) + k * width, values, width, label=label, color=ds.SERIES[k % 5],
           alpha=0.9 - 0.12 * (k // 5))
ax.set_yscale("log")
ax.set_xticks(np.arange(len(scenarios)) + 0.4 - width / 2, [s["name"] for s in scenarios])
ax.set_ylabel("largest relative error (log)")
ax.set_title("Accuracy of the lagged likelihoods, derivatives and conditional Fisher weight", fontsize=10)
ax.set_ylim(top=1e-2)
ax.legend(fontsize=7, ncol=4, loc="upper left")
ax.grid(True, axis="y")
save(fig, "observed-lag-errors")

# ---- Fisher weight ------------------------------------------------------------------------------------------

fig, axes = plt.subplots(1, len(scenarios), figsize=(3.6 * len(scenarios), 3.4), squeeze=False)
for ax, s in zip(axes[0], scenarios):
    labels = [f["lag"].replace(" (dt", "\n(dt").replace("none (initial)", "initial") for f in s["fisher"]]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, [f["production"] for f in s["fisher"]], 0.4, color=ds.TEAL, label="exact (production)")
    ax.bar(x + 0.2, [f["oracle"] for f in s["fisher"]], 0.4, color=ds.ORANGE, label="oracle E[score^2]")
    ax.set_xticks(x, labels, fontsize=6)
    ax.set_title(s["name"], fontsize=9)
    ax.grid(True, axis="y")
axes[0][0].legend(fontsize=7)
fig.suptitle("Fisher weight of the prediction conditional on the realised lag, E[(d nll / d pred)^2 | lag]", fontsize=10)
save(fig, "observed-lag-fisher")

# ---- recovery -----------------------------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.2, 0.55 * len(recovery) + 1.6))
for i, r in enumerate(reversed(recovery)):
    scale = abs(r["truth"])
    ax.plot([(e - r["truth"]) / scale for e in r["estimates"]], [i] * len(r["estimates"]), "o", color=ds.PURPLE,
            alpha=0.5, ms=4, label="fits" if i == 0 else None)
    ax.plot([(r["median"] - r["truth"]) / scale], [i], "D", color=ds.TEAL, ms=7, label="median" if i == 0 else None)
    ax.plot([(r["start"] - r["truth"]) / scale], [i], "s", color=ds.ORANGE, ms=6, mfc="none",
            label="perturbed start" if i == 0 else None)
ax.axvline(0.0, color=ds.TEXT_LIGHT, lw=1, ls="--", label="truth")
ax.axvspan(-0.35, 0.35, color=ds.GRID_COLOR, zorder=0)
ax.set_yticks(range(len(recovery)), [f"{r['family'].replace('lag_', '')}: {r['parameter']}" for r in reversed(recovery)],
              fontsize=8)
ax.set_xlabel(f"(estimate - truth) / |truth| over {recovery[0]['fits']} simulated datasets (shaded: +-35%)")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Transition-parameter recovery through the default Rtr", fontsize=10)
save(fig, "observed-lag-recovery")

# ---- README evidence block ----------------------------------------------------------------------------------


def sci(v):
    return "0" if v == 0 else f"{v:.1e}"


lines = ["### Scenarios", "",
         "Every scenario is an `observed_lag_likelihood` on the one-compartment oral fixture; the branch a record "
         "scores under is chosen by the previous observed value of its subject and endpoint.", "",
         "| scenario | model | branches | Fisher information |",
         "|---|---|---|---|"]
for s in scenarios:
    lines.append(f"| `{s['name']}` | {s['title']} | {'<br>'.join(s['branches'])} | `{s['expected_information']}` |")
lines += ["", "### Accuracy against scipy and the independent oracle", "",
          f"*nll vs scipy* is the largest relative error of the production `observed_nll` against `-ln` of the "
          f"scipy probability over the committed grid ({evidence['scipy_grid_cases']} cases: every prediction x "
          "lag state x outcome, with the initial branch and each listed previous state); *nll vs oracle* is the "
          "same against the natural-scale `mantra-reference` oracle with hand-written parameter arithmetic per "
          "lag state, sharing no expression code with the kind. *|total - 1|* sums (states and counts) or "
          "integrates (Gaussian) the production probability for every lag state. Derivative columns are the "
          "largest relative error of the AD derivatives against central differences of the oracle, with respect "
          "to the prediction (orders 1 and 2) and to every residual coordinate, *including the lag-term "
          f"coefficients*. Limits: nll `{sci(TOL['nll'])}`, normalisation `{sci(TOL['norm'])}`, order 1 "
          f"`{sci(TOL['d1'])}`, order 2 `{sci(TOL['d2'])}`, residual `{sci(TOL['residual'])}`.", "",
          "| scenario | nll vs scipy | nll vs oracle | \\|total - 1\\| | d/d pred order 1 | d/d pred order 2 | d/d residual |",
          "|---|--:|--:|--:|--:|--:|--:|"]
for s in scenarios:
    lines.append(f"| `{s['name']}` | {sci(s['nll_vs_scipy'])} | {sci(s['nll_vs_oracle'])} | {sci(s['normalisation'])} | "
                 f"{sci(s['d1_error'])} | {sci(s['d2_error'])} | {sci(s['residual_gradient_error'])} |")
lines += ["", "### Expected information, conditional on the realised lag", "",
          "The Fisher weight of the prediction is `E[(d nll / d pred)^2 | pred, lag]`: the previous value is data, "
          "so it is held at its realised value rather than averaged over the chain's stationary distribution "
          "(a *conditional* expected FIM with the lag treated as ancillary). Where every branch has a closed form "
          "the likelihood declares `ClosedForm` and the weight is that branch's formula, selected by the lag; "
          "otherwise (`ordered_logistic`) it declares `Enumerated` and the exact expectation is summed at run time. "
          "Either way the default `Rtr` metric uses it. It is checked against the oracle's central-difference "
          "score summed or integrated on the natural scale, at prediction 0.45. "
          f"Limit `{sci(TOL['fisher'])}`.", "",
          "| scenario | lag state | production weight | oracle weight | relative error |",
          "|---|---|--:|--:|--:|"]
for s in scenarios:
    for f in s["fisher"]:
        lines.append(f"| `{s['name']}` | {f['lag']} | {f['production']:.6g} | {f['oracle']:.6g} | "
                     f"{sci(f['relative_error'])} |")
lines += ["", "*A Gaussian location model is the exception that proves the rule: its information about the mean is "
          "`1 / sigma^2` whatever the lag, so its weights are equal across states.*", "",
          "### Sampler", "",
          f"Chains of {evidence['chain_steps']:,} records drawn through the production sampler at a fixed prediction; "
          "each record is drawn from the branch its *simulated* predecessor selects. *max abs error* is the largest "
          "deviation of an empirical `P(y | previous state)` from the production model probability (limit "
          f"`{TOL['transition']:g}`); the *lag-blind control* draws every record without its lag and must deviate by "
          f"more than `{TOL['blind']:g}`.", "",
          "| chain | states | max abs error (lag-aware) | max abs error (lag-blind control) |",
          "|---|---|--:|--:|"]
for t in transitions:
    lines.append(f"| `{t['scenario']}` | {', '.join(f'{s:g}' for s in t['states'])} | "
                 f"{t['max_abs_error']:.4f} | {t['blind_max_abs_error']:.3f} |")
lines += ["", f"The binary chain's standardised bias `sum(y_j - P(y_j = 1 | chain)) / sqrt(sum var)` over 20,000 "
          f"records is `{', '.join(f'{z:+.2f}' for z in evidence['chain_z']['strict'])}` for three seeds (limit "
          f"`{TOL['z']:g}`, `N(0, 1)` when every draw follows its conditional distribution) against "
          f"`{evidence['chain_z']['blind']:+.1f}` for a lag-blind sampler (must exceed `{TOL['blind_z']:g}`). "
          f"The Gaussian chain's regression of `y_j` on `y_(j-1)` recovers the declared autoregression: "
          f"`{ar['estimate']:.3f}` against `{ar['truth']:g}` (a lag-blind draw finds `{ar['blind_estimate']:.3f}`).", "",
          "### Parameter recovery through the default `Rtr`", "",
          f"Each row simulates {recovery[0]['fits']} independent datasets ({recovery[0]['subjects']} subjects, "
          f"{recovery[0]['observations']} observations each, sampled as chains) at the true parameters, then refits "
          "from a perturbed start with the default `Rtr` (structural parameters start 1.3x and 0.8x off). "
          "*Converged* counts fits meeting the strict `1e-5` gradient certificate; every fit ended below a "
          f"gradient norm of `{max(r['max_final_gradient_norm'] for r in recovery):.0e}`. The median must be "
          "within 35% of the truth.", "",
          "| scenario | parameter | truth | start | median estimate | IQR | converged |",
          "|---|---|--:|--:|--:|---|:-:|"]
for r in recovery:
    lines.append(f"| {r['scenario']} | `{r['parameter']}` | {r['truth']:g} | {r['start']:.3g} | "
                 f"{r['median']:.3g} ({100 * (r['median'] - r['truth']) / abs(r['truth']):+.1f}%) | "
                 f"{r['q25']:.3g} to {r['q75']:.3g} | {r['converged']}/{r['fits']} |")
lines += ["", "### Figures", "",
          "![Transition frequencies](assets/observed-lag-transitions.png)", "",
          "![Accuracy](assets/observed-lag-errors.png)", "",
          "![Fisher weight](assets/observed-lag-fisher.png)", "",
          "![Parameter recovery](assets/observed-lag-recovery.png)"]

readme = DIR / "README.md"
text = readme.read_text()
block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())
print(f"wrote figures and README evidence ({len(scenarios)} scenarios, {len(recovery)} recovery rows)")
