#!/usr/bin/env python3
"""Render the mixture / inflation evidence figures and README tables (issue #82, stage 5).

Reads validation/mixed_likelihoods/reports/evidence.json (written by the `mixed_likelihood_evidence` example) and
regenerates, in validation/mixed_likelihoods/:

  assets/mixed-likelihoods-probabilities.{png,svg}  production probability vs the oracle, with sampler draws
  assets/mixed-likelihoods-errors.{png,svg}         every accuracy check per scenario, on a log scale
  assets/mixed-likelihoods-fisher.{png,svg}         the exact Fisher weight vs prediction, production vs oracle
  assets/mixed-likelihoods-recovery.{png,svg}       parameter-recovery forest plot through the default Rtr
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
DIR = ROOT / "validation/mixed_likelihoods"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
evidence = json.loads((DIR / "reports/evidence.json").read_text())
scenarios = evidence["scenarios"]
curves = {c["name"]: c for c in evidence["curves"]}
recovery = evidence["recovery"]

TOL = {"nll": 1e-10, "mean": 1e-10, "norm": 1e-4, "fisher": 1e-6, "recovery": 0.35}
AD_TOL = [1e-9, 1e-5, 1e-4, 2e-3, 1e-2]

for s in scenarios:
    assert s["nll_vs_scipy"] < TOL["nll"], (s["name"], "nll vs scipy")
    assert s["nll_vs_oracle"] < TOL["nll"], (s["name"], "nll vs oracle")
    assert s["mean_vs_scipy"] < TOL["mean"] and s["mean_vs_oracle"] < TOL["mean"], (s["name"], "mean")
    assert s["normalisation"] < TOL["norm"], (s["name"], "normalisation")
    assert s["fisher_relative_error"] < TOL["fisher"], (s["name"], "fisher weight")
    for label in ("ad_prediction", "ad_residual"):
        for order, (err, tol) in enumerate(zip(s[label], AD_TOL)):
            assert err < tol, (s["name"], label, order, err)
    assert s["sampler"]["value"] < s["sampler"]["limit"], (s["name"], "sampler")
    assert s["sampler"]["control_value"] > s["sampler"]["limit"], (s["name"], "negative control must fail")
for r in recovery:
    assert abs(r["median"] - r["truth"]) / abs(r["truth"]) < TOL["recovery"], (r["scenario"], r["parameter"])


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"{name}.{ext}", dpi=140)
    plt.close(fig)


def panels(n, cols=3, height=2.6):
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, height * rows + 0.6), squeeze=False)
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat


# ---- probabilities ------------------------------------------------------------------------------------------

fig, axes = panels(len(scenarios))
for ax, s in zip(axes, scenarios):
    c = curves[s["name"]]
    h = c["histogram"]
    if h["kind"] == "counts":
        ax.bar(h["y"], h["observed"], color=ds.PURPLE, alpha=0.55, label="sampler draws")
        ax.plot(c["interior"], c["production"], "o-", color=ds.TEAL, ms=4, lw=1, label="production")
        ax.plot(c["interior"], c["oracle"], "x", color=ds.ORANGE, ms=5, label="oracle")
    else:
        edges = h["lo"] + h["width"] * np.arange(len(h["density"]))
        ax.bar(edges, h["density"], width=h["width"], align="edge", color=ds.PURPLE, alpha=0.55, label="sampler draws")
        ax.plot(c["interior"], c["production"], color=ds.TEAL, lw=1.6, label="production")
        ax.plot(c["interior"], c["oracle"], "--", color=ds.ORANGE, lw=1, label="oracle")
        top = ax.get_ylim()[1]
        for a, m, f in zip(c["atoms"], c["atom_production"], h["atom_fractions"]):
            ax.vlines(a, 0, min(m, top) if m < top else top, color=ds.PINK, lw=2)
            ax.annotate(f"atom {a:g}: {m:.3f}", (a, min(m, top)), fontsize=7, color=ds.PINK,
                        xytext=(4, -10), textcoords="offset points")
    ax.set_title(s["name"].replace("_", " "), fontsize=9)
    ax.grid(True)
axes[0].legend(fontsize=7)
fig.suptitle("Mixture probabilities: production expression vs oracle vs simulated draws", fontsize=11)
save(fig, "mixed-likelihoods-probabilities")

# ---- errors -------------------------------------------------------------------------------------------------

checks = [
    ("nll vs scipy", lambda s: s["nll_vs_scipy"], TOL["nll"]),
    ("nll vs oracle", lambda s: s["nll_vs_oracle"], TOL["nll"]),
    ("mean vs scipy", lambda s: s["mean_vs_scipy"], TOL["mean"]),
    ("|total - 1|", lambda s: s["normalisation"], TOL["norm"]),
    ("AD order 2 (pred)", lambda s: s["ad_prediction"][2], AD_TOL[2]),
    ("AD order 4 (pred)", lambda s: s["ad_prediction"][4], AD_TOL[4]),
    ("AD order 4 (residual)", lambda s: s["ad_residual"][4], AD_TOL[4]),
    ("Fisher weight", lambda s: s["fisher_relative_error"], TOL["fisher"]),
]
fig, ax = plt.subplots(figsize=(9.5, 4.8))
width = 0.8 / len(checks)
for k, (label, fn, tol) in enumerate(checks):
    values = [max(fn(s), 1e-17) for s in scenarios]
    ax.bar(np.arange(len(scenarios)) + k * width, values, width, label=label, color=ds.SERIES[k % 5],
           alpha=0.9 - 0.08 * (k // 5))
ax.set_yscale("log")
ax.set_xticks(np.arange(len(scenarios)) + 0.4 - width / 2,
              [s["name"].replace("_", "\n") for s in scenarios], fontsize=6.5)
ax.set_ylabel("largest relative error (log)")
ax.set_title("Accuracy of the mixture expressions, derivatives and Fisher weight", fontsize=10)
ax.set_ylim(top=1e-1)
ax.legend(fontsize=7, ncol=4, loc="upper left")
ax.grid(True, axis="y")
save(fig, "mixed-likelihoods-errors")

# ---- Fisher weight ------------------------------------------------------------------------------------------

fig, axes = panels(len(scenarios))
for ax, s in zip(axes, scenarios):
    fc = curves[s["name"]]["fisher_curve"]
    p = [r["prediction"] for r in fc]
    ax.plot(p, [r["production"] for r in fc], "o-", color=ds.TEAL, ms=3.5, lw=1, label="exact (production)")
    ax.plot(p, [r["oracle"] for r in fc], "x", color=ds.ORANGE, ms=5, label="oracle E[score^2]")
    values = [r["production"] for r in fc]
    mean = float(np.mean(values))
    if max(values) - min(values) < 1e-6 * abs(mean):
        ax.set_ylim(0.9 * mean, 1.1 * mean)
        ax.text(0.5, 0.15, "constant in the prediction", transform=ax.transAxes, ha="center",
                fontsize=7, color=ds.TEXT_MUTED)
    ax.ticklabel_format(useOffset=False, axis="y")
    ax.set_title(s["name"].replace("_", " "), fontsize=9)
    ax.set_xlabel("prediction", fontsize=7)
    ax.grid(True)
axes[0].legend(fontsize=7)
fig.suptitle("Fisher weight of the prediction, E[(d nll / d pred)^2]", fontsize=11)
save(fig, "mixed-likelihoods-fisher")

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
ax.set_yticks(range(len(recovery)), [f"{r['family']}: {r['parameter']}" for r in reversed(recovery)], fontsize=8)
ax.set_xlabel(f"(estimate - truth) / |truth| over {recovery[0]['fits']} simulated datasets (shaded: +-35%)")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Mixture parameter recovery through the default Rtr", fontsize=10)
save(fig, "mixed-likelihoods-recovery")

# ---- README evidence block ----------------------------------------------------------------------------------


def sci(v):
    return "0" if v == 0 else f"{v:.1e}"


lines = ["### Scenarios", "",
         "Every scenario is a mixture of library distributions and point masses, evaluated at one prediction with "
         "the residual parameters shown. *Weights* are the mixing probabilities `w_k = exp(logit_k) / sum_j exp(logit_j)` "
         "in component order (the reference component has `logit = 0`).", "",
         "| scenario | components | weights | observations |",
         "|---|---|---|---|"]
for s in scenarios:
    lines.append(f"| `{s['name']}` | {'; '.join(s['components'])} | "
                 f"{', '.join(f'{w:.3f}' for w in s['weights'])} | {s['support'].lower()} |")
lines += ["", "### Accuracy against scipy and the independent oracle", "",
          f"*nll vs scipy* is the largest relative error of the production `observed_nll` against `-ln` of the "
          f"scipy mixture probability (scipy.stats components, `scipy.special.softmax` weights) over the "
          f"scenario's grid ({evidence['scipy_grid_cases']} committed scenarios); *nll vs oracle* is the same "
          "against the natural-scale `mantra-reference` oracle, a plain weighted sum that shares no code with "
          "the production log-space `logsumexp`. *mean* compares `expected_observation`. *|total - 1|* sums or "
          "integrates the production probability (atoms plus the density between them). Limits: nll and mean "
          f"`{sci(TOL['nll'])}`, normalisation `{sci(TOL['norm'])}`.", "",
          "| scenario | nll vs scipy | nll vs oracle | mean vs scipy | mean vs oracle | \\|total - 1\\| |",
          "|---|--:|--:|--:|--:|--:|"]
for s in scenarios:
    lines.append(f"| `{s['name']}` | {sci(s['nll_vs_scipy'])} | {sci(s['nll_vs_oracle'])} | "
                 f"{sci(s['mean_vs_scipy'])} | {sci(s['mean_vs_oracle'])} | {sci(s['normalisation'])} |")
lines += ["", "### Derivatives through fourth order", "",
          "Largest relative error of the AD value and derivatives (orders 0 to 4) against Richardson-extrapolated "
          "central stencils of the oracle, differentiating with respect to the prediction and to the named "
          "residual coordinate (a weight logit, a dispersion or a scale). Limits by order: "
          + ", ".join(sci(t) for t in AD_TOL) + ".", "",
          "| scenario | wrt | order 0 | order 1 | order 2 | order 3 | order 4 |",
          "|---|---|--:|--:|--:|--:|--:|"]
for s in scenarios:
    lines.append(f"| `{s['name']}` | prediction | " + " | ".join(sci(e) for e in s["ad_prediction"]) + " |")
    lines.append(f"| | `{s['ad_residual_parameter']}` | " + " | ".join(sci(e) for e in s["ad_residual"]) + " |")
lines += ["", "### Expected information and the Fisher weight", "",
          "A mixture has no closed-form Fisher weight, so the production likelihood declares "
          "`ExpectedInformationSupport::Enumerated`: `E[(d nll / d pred)^2]` is evaluated **exactly at run time**, "
          "by summing over the count support until the remaining mass is below `1e-12`, or by adaptive trapezoid "
          "quadrature (after a logistic or log change of variable, with an exponential tail correction where the "
          "density is singular at an end) plus the atoms' mass times squared score. The quadrature also integrates "
          "the probability and refuses a result whose total mass is not one. This is the weight every "
          "expected-information consumer and the default `Rtr` metric use. It is checked here against an "
          "independent evaluation: the oracle probability's central-difference score, summed or integrated on the "
          f"natural scale. Limit `{sci(TOL['fisher'])}`.", "",
          "| scenario | production weight | oracle weight | relative error |",
          "|---|--:|--:|--:|"]
for s in scenarios:
    lines.append(f"| `{s['name']}` | {s['fisher_weight']:.6g} | {s['fisher_weight_oracle']:.6g} | "
                 f"{sci(s['fisher_relative_error'])} |")
lines += ["", "### Sampler", "",
          f"{evidence['sampler_draws']:,} draws per scenario through the production simulation path (one uniform "
          "picks the component by its weight, then the component is drawn; a hurdle redraws until it leaves the "
          "excluded values). Counts use a Pearson chi-square against the oracle pmf, normalised to "
          "`chi-square / (df + 6 sqrt(2 df))` with limit 1; continuous-plus-atom mixtures use the largest "
          "standardised deviation of the atom fractions and the sample mean, limit 5. The *negative control* is "
          "the same statistic for draws from the mixture with every weight logit negated, and must exceed the "
          "limit, showing the check can see swapped weights.", "",
          "| scenario | statistic | value | limit | negative control |",
          "|---|---|--:|--:|--:|"]
for s in scenarios:
    m = s["sampler"]
    lines.append(f"| `{s['name']}` | {m['statistic']} | {m['value']:.3f} | {m['limit']:g} | {m['control_value']:.4g} |")
lines += ["", "### Parameter recovery through the default `Rtr`", "",
          f"Each row simulates {recovery[0]['fits']} independent datasets ({recovery[0]['subjects']} subjects, "
          f"{recovery[0]['observations']} observations each) from the exact sampler at the true parameters, then "
          "refits from a perturbed start with the default `Rtr` (structural parameters start 1.3x and 0.8x off). "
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
          "![Probabilities](assets/mixed-likelihoods-probabilities.png)", "",
          "![Accuracy](assets/mixed-likelihoods-errors.png)", "",
          "![Fisher weight](assets/mixed-likelihoods-fisher.png)", "",
          "![Parameter recovery](assets/mixed-likelihoods-recovery.png)"]

readme = DIR / "README.md"
text = readme.read_text()
block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())
print(f"wrote figures and README evidence ({len(scenarios)} scenarios, {len(recovery)} recovery rows)")
