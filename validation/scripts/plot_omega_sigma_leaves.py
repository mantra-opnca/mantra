#!/usr/bin/env python3
"""Figures and README for the omega/sigma expression-leaf evidence (issue #97).

`python3 validation/scripts/plot_omega_sigma_leaves.py . --mode smoke|full` reads the tier's report
`examples/omega_sigma_evidence` wrote under validation/omega_sigma_leaves/reports/ and regenerates
the tier's figures and README, so the tables can never drift from the numbers: `--mode full` writes
assets/*.png and README.md, `--mode smoke` (run by `just validation`) writes assets/*-smoke.png and
README.smoke.md and never the full study's files (`evidence_tier.py`, issue #273).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()

ROOT = Path(args.root).resolve()
OUT = ROOT / "validation" / "omega_sigma_leaves"
(OUT / "assets").mkdir(parents=True, exist_ok=True)
report = json.loads((OUT / "reports" / f"evidence_{args.mode}.json").read_text())
if report["mode"] != args.mode:
    sys.exit(f"the {args.mode} evidence report says mode {report['mode']!r}")
fixture_fits = json.loads((OUT / "reports" / "fixture_fits.json").read_text())
style.use()


def figure_path(stem):
    return evidence_tier.asset_path(OUT / "assets", stem, "png", args.mode)


COLOURS = {
    "variance_form": style.TEAL,
    "sd_form": style.BLUE,
    "naive": style.ORANGE,
    "wrong_form": style.PINK,
}
LABELS = {
    "variance_form": "leaf, variance form",
    "sd_form": "leaf, SD/correlation form",
    "naive": "naive (no leaf)",
    "wrong_form": "wrong form",
}


def strip(ax, rows, parameter, title, ylabel):
    for position, row in enumerate(rows):
        values = [100.0 * (e - row[parameter]["truth"]) / row[parameter]["truth"]
                  for e in row[parameter]["estimates"]]
        jitter = [position + 0.12 * ((i * 37) % 11 - 5) / 5 for i in range(len(values))]
        ax.scatter(jitter, values, s=22, color=COLOURS[row["model"]], alpha=0.8, zorder=3)
        ax.hlines(row[parameter]["median_bias_pct"], position - 0.3, position + 0.3,
                  color=style.TEXT_LIGHT, lw=2, zorder=4)
    ax.axhline(0.0, color=style.TEXT_MUTED, ls="--", lw=1)
    ax.set_xticks(range(len(rows)), [LABELS[r["model"]] for r in rows], fontsize=8, rotation=12)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y")


def figure_recovery():
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    strip(left, report["recovery"]["omega"], "K",
          "Mean-scale rate constant K_MEAN (omega leaf)", "estimate vs truth, %")
    strip(right, report["recovery"]["sigma"], "V",
          "Mean-scale volume V (sigma leaf)", "estimate vs truth, %")
    fig.tight_layout()
    fig.savefig(figure_path("recovery"), dpi=150)
    plt.close(fig)


def figure_equivalence():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, key, title in ((axes[0], "omega", "omega: leaf fit vs naive fit"),
                           (axes[1], "sigma", "sigma: leaf fit vs naive fit")):
        rows = report["equivalence"][key]
        seeds = [r["seed"] for r in rows]
        ax.semilogy(seeds, [max(r["reparametrization_relative_error"], 1e-16) for r in rows],
                    "o-", color=style.TEAL, label="estimate: |K_leaf - K_naive exp(Var/2)| / K"
                    if key == "omega" else "estimate: |V_leaf - V_naive exp(-sigma^2/2)| / V")
        ax.semilogy(seeds, [max(r["objective_difference"], 1e-16) for r in rows],
                    "s--", color=style.ORANGE, label="maximized objective difference")
        ax.set_xlabel("seed")
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(figure_path("equivalence"), dpi=150)
    plt.close(fig)


def figure_derivatives():
    closure = report["derivative_checks"]["closure"]
    tensors = report["derivative_checks"]["tensors"]
    labels, values, colours = [], [], []
    for row in closure:
        for quantity in ("gradient", "hessian"):
            labels.append(f"{row['model']}\n{quantity}")
            values.append(row[f"{quantity}_max_relative_error"])
            colours.append(style.TEAL if quantity == "gradient" else style.BLUE)
    for row in tensors:
        labels.append(f"{row['model']}\norder {row['order']} tensor")
        values.append(row["max_relative_error"])
        colours.append(style.PURPLE)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(range(len(values)), [max(v, 1e-12) for v in values], color=colours)
    ax.set_yscale("log")
    ax.axhline(1e-3, color=style.ORANGE, ls="--", lw=1)
    ax.text(len(values) - 0.5, 1.3e-3, "test tolerance 1e-3", color=style.ORANGE, fontsize=7, ha="right")
    ax.set_xticks(range(len(values)), labels, fontsize=7)
    ax.set_ylabel("max relative error vs finite differences")
    ax.set_title("Exact derivatives through the leaves vs central differences")
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(figure_path("derivative_checks"), dpi=150)
    plt.close(fig)


def fixture_table():
    f = fixture_fits
    def var(fit):
        return fit["omega"][0][0]
    om, sg, cv = f["omega"], f["sigma"], f["covariate"]
    ev = f["evaluate"]
    sd = math.sqrt(var(cv["leaf"]))
    lines = [
        "| fixture pair | estimated parameter | leaf model | no-leaf model | maximized objective |",
        "|---|---|---|---|---|",
        f"| omega, mean-scale rate constant | `K` (leaf: mean of k; naive: median of k) | "
        f"{om['leaf']['parameters']['K']:.4f} | {om['naive']['parameters']['K']:.4f} | "
        f"{om['leaf']['objective']:.4f} vs {om['naive']['objective']:.4f} |",
        f"| sigma, mean-scale volume | `V` (leaf: mean; naive: median) | "
        f"{sg['leaf']['parameters']['V']:.3f} | {sg['naive']['parameters']['V']:.3f} | "
        f"{sg['leaf']['objective']:.4f} vs {sg['naive']['objective']:.4f} |",
        f"| omega, standardized weight effect | leaf `B` (SDs per SD) vs naive `b` (log-CL per z) | "
        f"{cv['leaf']['parameters']['B']:.4f} | {cv['naive']['parameters']['b']:.4f} "
        f"(= B x {sd:.4f}, the fitted SD) | "
        f"{cv['leaf']['objective']:.4f} vs {cv['naive']['objective']:.4f} |",
        f"| same, `B` held at 0.6 (`--held-request`) | `B` | "
        f"{cv['held']['parameters']['B']:.4f} (held) | not expressible | {cv['held']['objective']:.4f} |",
    ]
    lines.append("")
    lines.append(
        f"`evaluate-population` at the fixtures' declared start values: variance-form objective "
        f"{ev['omega_variance_form']:.6f}, SD/correlation-form {ev['omega_sd_form']:.6f} (identical), "
        f"naive {ev['omega_naive']:.6f}. All fits converged: "
        f"{all(x['converged'] for g in (om, sg, cv) for x in g.values())}.")
    return "\n".join(lines)


def derivative_table():
    lines = ["| quantity | model | coordinates | max relative error |", "|---|---|---|---|"]
    for row in report["derivative_checks"]["closure"]:
        for quantity in ("gradient", "hessian"):
            lines.append(f"| Laplace {quantity} | `{row['model']}` | {row['coordinates']} | "
                         f"{row[f'{quantity}_max_relative_error']:.2e} |")
    for row in report["derivative_checks"]["tensors"]:
        lines.append(f"| joint order-{row['order']} tensor | `{row['model']}` | 6 | "
                     f"{row['max_relative_error']:.2e} |")
    return "\n".join(lines)


def recovery_table(rows, parameter, truth_label):
    lines = [f"| model | median {truth_label} bias | IQR | converged | max gradient norm |",
             "|---|---|---|---|---|"]
    for row in rows:
        p = row[parameter]
        lines.append(f"| {LABELS[row['model']]} | {p['median_bias_pct']:+.1f}% | "
                     f"{p['q1_bias_pct']:+.1f}% to {p['q3_bias_pct']:+.1f}% | "
                     f"{row['converged']}/{row['fits']} | {row['max_gradient_norm']:.1e} |")
    return "\n".join(lines)


def equivalence_table():
    lines = ["| leaf | seeds | max estimate relation error | max objective difference |",
             "|---|---|---|---|"]
    for key, name in (("omega", "`omega` (variance vs naive)"), ("sigma", "`sigma` (variance vs naive)")):
        rows = report["equivalence"][key]
        lines.append(f"| {name} | {len(rows)} | "
                     f"{max(r['reparametrization_relative_error'] for r in rows):.1e} | "
                     f"{max(r['objective_difference'] for r in rows):.1e} |")
    rows = report["equivalence"]["omega"]
    lines.append(f"| `omega` (variance form vs SD/correlation form) | {len(rows)} | "
                 f"{max(r['form_relative_difference'] for r in rows):.1e} | - |")
    rows = report["equivalence"]["sigma"]
    lines.append(f"| `sigma` (scale form vs `V exp(-sigma/2)`) | {len(rows)} | "
                 f"{max(r['wrong_form_reparametrization_relative_error'] for r in rows):.1e} | - |")
    return "\n".join(lines)


README = """# `omega` and `sigma` expression leaves (issue #97)

Two numeric leaves let an expression read the model's own variability: `omega` a covariance cell of
the subject-level block, `sigma` a residual parameter, each with a **mandatory** `form`
(`variance`/`sd` for `omega`, where off the diagonal that is covariance/correlation;
`scale`/`variance` for `sigma`) so the two scales are never conflated. The grammar and the
derivative contract are in [`docs/model-ir.md`](../../docs/model-ir.md); this directory is the
evidence that the leaves are *differentiated*, not merely evaluated.

This page is the `{mode}` run ({seeds} seeds). `just omega-sigma-leaves-full` (24 seeds, on demand)
writes `README.md`; `just omega-sigma-leaves` (8 seeds, part of `just validation`) writes
`README.smoke.md` and smoke-marked figures beside it, never the full study's. Every-commit tests:
`cargo test -p mantra-engine --test sigma_leaf_derivatives`, `-p mantra-information --lib omega`,
`-p mantra-reference --test omega_sigma_leaves`, `-p mantra-cli --test omega_sigma_leaf_cli`,
`-p mantra-fit --test omega_sigma_recovery` (the multi-seed ones under `just check-heavy`), and the
PharmPy adapter's `test_roundtrip.py`.

## Why a differentiable leaf, and how it is differentiated

A lognormal individual parameter `P exp(eta)` has median `P` and mean `P exp(Omega/2)`. A modeler who
wants the population **mean** as the estimated parameter has to write the variance into the
expression; with correlated etas the mean of a rate constant `k = CL / V` reads a covariance. A
lognormal residual likewise has median-scale prediction `f` and mean `f exp(sigma^2/2)`. Without the
leaves that expression cannot be written, and a plain `fixed` read of a residual parameter compiled
but was silently a constant in every gradient.

Both leaves have to be differentiable, because the fit moves the covariance and the residual scale.
The structural kernels seed `[fixed; eta]`, and the Laplace closures assume `Omega` enters only
through the eta prior. Rather than widen every kernel, a leaf read is promoted to a coordinate the
unchanged machinery already differentiates and folded back exactly:

- **`sigma`.** Each read gets a shadow `fixed` coordinate seeded through the residual coordinate's own
  chart; the engine's joint derivative functions run on that plan and fold every shadow axis onto the
  residual coordinate at orders 2, 3 and 4 (`HigherOrderDual::fold`, a sum over the local index tuples
  that land on one slot).
- **`omega`.** Each free cell becomes a fixed coordinate on the identity chart; the Laplace closures
  return the exact partial gradient `g` and Hessian `H` in `[fixed; cells; residual; omega]`, and
  `grad F = T' g`, `Hess F = T' H T + sum_k g[cell k] Hess c_k`, where `c_k` are the cell functions of
  the log-Cholesky chart. Only first and second chart derivatives are needed. `same` replicas alias
  their source through the chart's expansion; a cell in a held group is a constant.

## Fixtures: what the leaves look like and how they are used

[`fixtures/`](fixtures/) holds small, readable packages (regenerated by
`validation/scripts/generate_omega_sigma_fixtures.py`) and the 40-subject cohorts they are meant for.
Each pairs a **mean-scale** model, which reads the leaf, with the **naive** median-scale model that
does not.

| file | what it shows |
|---|---|
| `omega_mean_scale_variance_form.model.json` | `K` is the population mean of `k = CL / V`; `CL_i` carries `exp(-Var/2)` with `Var = omega[CL,CL] + omega[V,V] - 2 omega[CL,V]`, all `"form": "variance"` (variance on the diagonal, **covariance** off it) |
| `omega_mean_scale_sd_form.model.json` | the same quantity from `"form": "sd"` cells: `s_C^2 + s_V^2 - 2 rho s_C s_V` (SD on the diagonal, **correlation** off it) -- the identical model |
| `omega_median_scale_naive.model.json` | no leaf: `K` is the median-scale rate constant |
| `sigma_mean_scale_variance_form.model.json` | lognormal residual; `V_i` carries `exp(sigma^2 / 2)` via `{{"op": "sigma", "id": "SIGMA_LN", "form": "variance"}}` |
| `sigma_median_scale_naive.model.json` | no leaf: `V` is the median-scale volume |

### A case where the leaf is what you want, not just a convenience

`omega_standardized_covariate_effect.model.json` writes a weight effect on clearance in units of the
between-subject SD: `CL_i = CL exp(eta_CL) exp(B * sd(eta_CL) * z)`, `z = (WT - 70) / 20`, so `B` is
"SDs of clearance variability per SD of weight" (`{{"op": "omega", ..., "form": "sd"}}` supplies the SD).
`omega_covariate_effect_naive.model.json` writes the usual `exp(b z)`, where `b = B * sd` is in log-CL
per unit `z` and moves whenever the IIV estimate does. Both fit the data identically (same maximized
objective; `b = B * sd(eta_CL)` at the fitted covariance), but only the leaf model has `B` as a
parameter, so only it can **hold** `B` at a value from elsewhere while the IIV is estimated (the
`held-request` with `B_at_0.6`), bound it, or report its standard error directly.

```sh
mantra fit fixtures/omega_standardized_covariate_effect.model.json fixtures/omega_covariate_effect.events.json
mantra fit fixtures/omega_covariate_effect_naive.model.json fixtures/omega_covariate_effect.events.json
mantra fit fixtures/omega_standardized_covariate_effect.B_at_0.6.model.json fixtures/omega_covariate_effect.events.json \\
    --held-request fixtures/omega_standardized_covariate_effect.held-request.json
```

### Results of running these fixtures

Produced by `validation/scripts/run_omega_sigma_fixture_fits.py` through the real `mantra` CLI
(`evaluate-population` and default `Rtr` `fit`), one cohort each:

{fixture_table}

Both models in a pair reach the same maximized objective -- they are one model -- but they estimate
different quantities, and the held fit shows what only the leaf model can do.

A leaf is one JSON node, `form` always present:

```json
{{"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_V", "form": "variance"}}
{{"op": "sigma", "id": "SIGMA_LN", "form": "scale"}}
```

```sh
# the two spellings evaluate to the same objective; the naive model differs
mantra evaluate-population fixtures/omega_mean_scale_variance_form.model.json fixtures/omega_mean_scale.events.json
mantra evaluate-population fixtures/omega_mean_scale_sd_form.model.json fixtures/omega_mean_scale.events.json
# fit both: same maximized objective, K_mean = K_median * exp(Var/2)
mantra fit fixtures/omega_mean_scale_variance_form.model.json fixtures/omega_mean_scale.events.json
mantra fit fixtures/omega_median_scale_naive.model.json fixtures/omega_mean_scale.events.json
mantra fit fixtures/sigma_mean_scale_variance_form.model.json fixtures/sigma_mean_scale.events.json
```

## Derivative checks

The exact Laplace gradient and Hessian of a model that reads the leaf, against central differences of
the objective that re-optimizes every subject's conditional mode at each perturbed point, and the
engine's dense third and fourth order joint tensors through a `sigma` read against central differences
of the next-lower order. Measured at the start plans, away from any optimum.

{derivative_table}

![Derivative checks](assets/{derivative_checks_png})

The same checks run every commit on a replicated ("same") covariance, on the simultaneous optimizer's
joint blocks and log-determinant jet at a carried `eta`, and on the matrix-free Hessian-vector product
against the dense Hessian, column by column.

## Parameter recovery (primary evidence)

Cohorts of {subjects} subjects are drawn by a generator that owes nothing to the engine (its own
xorshift, closed-form truth), then fitted through the default `Rtr` from a start perturbed off the truth on every parameter. Truth:
omega scenario `K_MEAN = {k_mean}`, `Omega = {omega}` (so the median-scale rate constant is
`{k_median:.4f}`, {k_shift:+.1f}% from the mean); sigma scenario `V_mean = {v_mean}`, lognormal
`sigma = {sigma_ln}` (median-scale volume {v_median:.2f}, {v_shift:+.1f}% from the mean). Each
scenario is fitted with the leaf model, a **naive control** that omits the correction, and a
**wrong-form control** that reads the other form of the same cell/parameter.

### `omega`: mean-scale rate constant `K_MEAN`

{omega_table}

### `sigma`: mean-scale volume `V`

{sigma_table}

![Recovery](assets/{recovery_png})

The leaf recovers the mean-scale parameter; the naive control estimates the median-scale one, off by
exactly the factor the leaf supplies; and reading the wrong form of the same cell or parameter is a
different, wrong model (the reason `form` has no default). The variance form and the SD/correlation
form of the same quantity are one model and give identical fits.

## The leaf fit is the naive fit, reparametrized

Written correctly, the leaf is a reparametrization of the naive model: `K_mean = K_median exp(Var/2)`
at the fitted covariance (`Var = Omega_CC + Omega_VV - 2 Omega_CV`), `V_mean = V_median exp(-sigma^2/2)`
at the fitted residual, and the maximized Laplace objective is unchanged. A gradient that missed
`d(prediction)/d(omega, sigma)` would stop somewhere else and fail one of the two, on every seed.

{equivalence_table}

![Equivalence](assets/{equivalence_png})

## What is and is not differentiated

Differentiated: the plain single-level Laplace chain, through every optimizer built on it (dense
exact-Hessian `Rtr`, `Rtr` with the matrix-free Hessian-vector operator, the simultaneous optimizer,
BFGS/L-BFGS/RBFGS and the first-order optimizers). Rejected by name rather than treated as a constant:
every information *report*, the directional/adjoint sensitivity primitives, and a read next to an
occasion/period/group tier, `iov_lumped`, a `population_mixture` or a `hidden_markov_likelihood`
endpoint.

Two honest limits of what is differentiated. The trust-region **metric** (`Rtr`'s block-diagonal
Fisher-type norm) accepts a read but omits `d(prediction)/d(omega, sigma)`, exactly as it already omits
every cross-block term; it shapes the step, not where a fit stops, and the gradient and Hessian that
decide that are exact. Where the read couples a fixed and a residual parameter strongly the metric can
leave a fit a hair over the gradient tolerance at the right optimum, which is why the wrong-form
control's convergence count above can fall below its fit count while its objective matches the naive
model's. And the expected-information reports assume the mean is free of `omega` and `sigma`, so they
refuse a model that reads either instead of reporting an information that omits the term.
"""


def main():
    omega = report["truth"]["omega"]
    sigma = report["truth"]["sigma"]
    var = omega["rate_log_variance"]
    import math

    k_median = omega["K_MEAN"] * math.exp(-0.5 * var)
    v_median = sigma["V_mean"] * math.exp(0.5 * sigma["sigma_ln"] ** 2)
    figure_recovery()
    figure_equivalence()
    figure_derivatives()
    body = README.format(
        mode=args.mode,
        seeds=len(report["seeds"]),
        recovery_png=evidence_tier.asset_name("recovery", "png", args.mode),
        equivalence_png=evidence_tier.asset_name("equivalence", "png", args.mode),
        derivative_checks_png=evidence_tier.asset_name("derivative_checks", "png", args.mode),
        subjects=report["subjects_per_cohort"],
        k_mean=omega["K_MEAN"],
        omega=omega["omega"],
        k_median=k_median,
        k_shift=100 * (k_median - omega["K_MEAN"]) / omega["K_MEAN"],
        v_mean=sigma["V_mean"],
        sigma_ln=sigma["sigma_ln"],
        v_median=v_median,
        v_shift=100 * (v_median - sigma["V_mean"]) / sigma["V_mean"],
        derivative_table=derivative_table(),
        fixture_table=fixture_table(),
        omega_table=recovery_table(report["recovery"]["omega"], "K", "K_MEAN"),
        sigma_table=recovery_table(report["recovery"]["sigma"], "V", "V"),
        equivalence_table=equivalence_table(),
    )
    readme = evidence_tier.write_readme(OUT, args.mode, body, "omega-sigma-leaves-full")
    print(f"wrote figures and {readme.name} ({args.mode}, {len(report['seeds'])} seeds)")


main()
