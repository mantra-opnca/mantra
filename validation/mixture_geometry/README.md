# Geometry semantics for `population_mixture` plans (issue #260)

#258 let `analyze_geometry` run on `population_mixture_laplace_nll_observed_hessian` through a theta
chart (fixed ++ residual ++ Omega), reporting probe predictions once per class beside the
class-marginalized objective. #260 asked what that evidence *means*. This directory answers each of
its five questions on the freestanding two-class oral model of
[`../population_mixture`](../population_mixture) (`CL_SLOW = 2`, `CL_FAST = 8`, the 5 + 5 balanced
population), checks each answer against an independent oracle, and records what was built.

Everything below is evaluated at the **declared** values, not at a fitted optimum: the model is
over-parameterised for ten subjects, so a fit collapses Omega and the finite-difference oracles lose
their signal. Geometry status is therefore `failed`/`not_identifiable` here by design (an indefinite
observed Hessian away from an optimum, and a rank-deficient Omega block when every class overrides
it); the identities checked do not depend on being at an optimum.

## Findings

1. **A real defect, now fixed (Q2).** `bind_mixture_class` replaces the subject Omega with a class's
   `random_effect_covariance_overrides`, so the class-marginalized objective depends on the plan's
   own Omega only through classes *without* an override. The per-class closures were nevertheless
   differentiated with respect to the Omega of the bound plan (the override matrix) and summed into
   the shared base-Omega slots, so the Omega rows of the gradient, the Hessian, the matrix-free
   Hessian-vector operator and the simultaneous optimizer's blocks were derivatives of an objective
   that does not exist: on the unit-test fixture (oral one-compartment, two subjects, a covariance
   override on the FAST class) the gradient's Omega rows disagreed with central differences of the
   true objective while its fixed and residual rows agreed (see History), and the Hessian, the
   matrix-free operator and the simultaneous optimizer's blocks are built from the same per-class
   closures. Every consumer now drops an overridden class's Omega-segment
   derivatives (`mixture_class_omega_override_segment` and the `mask_theta_*` helpers in
   `mantra-information`), which are exactly zero.
2. **Chart semantics (Q2).** The theta chart's Omega segment is the plan's own subject-block
   covariance: the Omega of every class that does not override it. An overridden class is a fixed,
   declared constant — never a coordinate, never moved by an Omega probe. The geometry report says
   so (`mixture_class_omega_overridden`, naming the classes) and warns when *every* class overrides
   (`mixture_omega_coordinates_inert`: the Omega block is identically zero).
3. **Probe predictions stay per class (Q1).** No report-shape change. See the decision below.
4. **Fitted weights are coordinates (Q3).** With `MixtureWeights::Fit` the information matrix and
   chart gain a trailing additive-log-ratio coordinate (`mixture_weight_log_ratio_<class>_vs_<last>`),
   with the exact cross block and per-subject shares; with `Fixed` weights nothing is added and a
   diagnostic says the information is conditional on them.
5. **Per-class attribution exists (Q4).** `mixture_class_contributions` splits the theta block into
   per-class shares that sum to it exactly.
6. **Curvature/geodesics stay rejected (Q5).** The mixture adds nothing there.

## Q1 decision: keep the per-class conditional prediction

A mixture plan has no single prediction at latent = 0. Of the three candidate summaries:

- **per-class conditional** (shipped) is a property of the model and the probed parameters only, and
  matches the closed form;
- the **population-marginal** prediction `sum_k w_k yhat_k` is a function of the per-class values and
  the declared weights, so it adds no information a reader cannot form from the per-class entries;
- the **posterior-weighted** per-subject prediction depends on the subject's data, and its probe
  derivative splits (product rule, checked below) into a *prediction* term and a
  *class-reassignment* term. For overlapping classes the two terms nearly cancel — in the table
  below, the fast-generated subject's weighted derivative is a small number made of two large
  opposing ones, hiding the SLOW class's own sensitivity — so it would report "this probe does
  little" for a direction that moves the class-conditional predictions a great deal.

`objective_change` remains the class-marginalized objective, which is the quantity the operator is
the curvature of; the per-class predictions are what the model *says*, not what the objective
*measures*, and the report states both.

<!-- q1-product-rule:start -->
The posterior-weighted derivative is the sum of its prediction and reassignment terms to a largest absolute residual of 6.7e-08 over the 4 subject rows of the Q1 table below (`product_rule_residual`).
<!-- q1-product-rule:end -->

<!-- evidence:start -->
**Q1 — what a probe prediction means** (two clearance configurations; one slow- and one fast-generated subject; prediction at t = 4 h; probe = log `CL_SLOW`)

| Classes | Subject | P(SLOW), P(FAST) | per-class d/dδ (SLOW, FAST) | posterior-weighted d/dδ | prediction term | reassignment term |
|---|---|---|---|---|---|---|
| separated | 0 (SLOW) | 1.000, 0.000 | -1.134, 0 | -1.134 | -1.134 | -2.813e-05 |
| separated | 9 (FAST) | 0.000, 1.000 | -1.134, 0 | 0.0008124 | -2.922e-05 | 0.0008416 |
| overlapping | 0 (SLOW) | 0.891, 0.109 | -1.686, 0 | -1.819 | -1.503 | -0.3163 |
| overlapping | 9 (FAST) | 0.258, 0.742 | -1.686, 0 | -0.01536 | -0.4354 | 0.42 |

Per-class engine predictions match the closed-form oral formula to 8.9e-16 on every record; the prior-weighted population-marginal prediction `sum_k w_k * yhat_k` is a function of those same per-class values and the declared weights (separated classes: 2.532 at t = 4 h, derivative -0.5671).

![Q1 predictions](assets/mixture-geometry-q1-predictions.png)

**Q2 — class Omega overrides** (analytic gradient vs central difference of the true class-marginalized objective, per base-Omega coordinate)

| Configuration | Δ summed NLL, SLOW | Δ summed NLL, FAST | max abs Omega-block information | max abs gradient−FD (Omega rows) | geometry status | Omega diagnostics |
|---|---|---|---|---|---|---|
| no override | 2.435 | -0.01569 | 9.107 | 3.3e-06 | Failed | — |
| FAST overrides Omega | 2.435 | 0 | 5.186 | 3.3e-06 | Failed | mixture_class_omega_overridden |
| every class overrides Omega | 0 | 0 | 0 | 0.0e+00 | NotIdentifiable | mixture_omega_coordinates_inert |

![Q2 Omega overrides and Q4 attribution](assets/mixture-geometry-q2-omega.png)

**Q3 — fitted class weights as a coordinate** (`MixtureWeights::Fit`, additive-log-ratio coordinate `ln(w_SLOW / w_FAST)`)

| Operator | Dimension | Smallest eigenvalue | Weight-coordinate information | Second difference of the objective |
|---|---|---|---|---|
| `Fixed` weights (held) | 12 | -1.682 | — | — |
| `Fit` weights | 13 | -1.682 | 2.499 | 2.499 |

**Q4 — per-class attribution** (shares of the theta block; they sum to the reported information matrix)

| Class | Expected subjects | Trace share |
|---|---|---|
| SLOW | 5.000 | 0.507 |
| FAST | 5.000 | 0.493 |

Largest absolute error of the class shares' sum against the information matrix: 1.4e-14.

**Q5 — curvature** on this kind: `curvature` section reported = False; diagnostic `curvature_unsupported_for_information_kind` present.
<!-- evidence:end -->

## Reproducing

```sh
cargo run -q --release -p mantra-fit --example mixture_geometry_evidence
python3 validation/scripts/plot_mixture_geometry.py .
```

Both run inside `just validation`. Guards on every commit: `cargo test -p mantra-information --lib`
(`population_mixture_with_omega_override_matches_finite_difference_oracle`,
`..._adjoint_gradient_matches_dense_closure_with_omega_override`,
`..._class_contributions_sum_to_the_hessian`,
`mixture_hessian_with_weight_coordinates_extends_and_decomposes_exactly`, the matrix-free operator
against the dense closure under an override), `cargo test -p mantra-fit --lib`
(`evaluate_mixture_with_omega_override_matches_finite_differences_of_the_population_merit`, which
fails if the simultaneous optimizer's masking is removed) and `cargo test -p mantra-geometry --lib`
(the override, fitted-weight and attribution cases). `python3
validation/scripts/render_mixture_geometry.py .` renders the Q1 product-rule residual above from
`reports/evidence.json`.

## History

- 4ad8c05f (2026-10-04): the Omega-row gradient on the unit-test fixture before the override
  masking, six entries between -0.933 and 1.649 against central differences between -0.138 and
  0.145; superseded by the masked derivatives of 7a1dcb60, which the Q2 table checks; see git
  history at 7a1dcb60.
