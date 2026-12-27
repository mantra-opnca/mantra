# Boundary reduction of a population predictive law

Status: phase 1 of issue #446, research, built 2026-12-27. Library calls in
`crates/mantra-qsp/src/reduction/population/`; there is no command, schema or R function. The evidence is
in `validation/nlme_model_reduction/`.

[`model-reduction.md`](model-reduction.md) reduces a deterministic model. This page extends it to a
model with random effects. What a reduction must preserve is then the joint distribution of a new
subject's records under declared designs, at fixed population parameters.

**What is not here.** The path follows the first-order Gaussian law, not the marginal law of the
nonlinear model. No geodesic of the marginal law exists (phase 2 of the issue): there is no
marginal-score metric, and no claim that a path of one law is a path of the other. In the study the
marginal laws are checked at the end, by quadrature, outside the library. Every result below is a
statement about the first-order law on the declared templates.

## The law and its metric

For a template $d$ (one subject's doses, covariates and sampling times) the law of
`FirstOrderGaussianContinuous` is $N(m_d, V_d)$, with $m_d$ the prediction at $\eta = 0$ and

$$V_d = J_d \Omega J_d^\top + R_d .$$

Over the free population chart $c$ (fixed effects, log residual scales, log-Cholesky covariance
coordinates) the metric is the design's full expected information,

$$G_{ab} = \sum_d a_d \left[ (\partial_a m_d)^\top V_d^{-1} \partial_b m_d
 + \tfrac12 \operatorname{tr}\left(V_d^{-1} \partial_a V_d V_d^{-1} \partial_b V_d\right)\right],$$

with declared weights $a_d$. Its cross terms between fixed, residual and random-effect coordinates are kept.

- **As a Gram matrix.** With $V = L L^\top$, each column of $T$ holds $L^{-1} \partial_a m$ and the lower
  triangle of $L^{-1} \partial_a V L^{-\top}$, its diagonal divided by $\sqrt 2$. Then $G = T^\top T$.
  Rank and the weakest direction come from the singular values of $T$, never from $G$. The report
  gives the largest difference between this Gram matrix and the stored information.
- **Units.** A logged coordinate has unit 1. A strict-lower Cholesky entry has the standard
  deviation of its row's effect. A `real` parameter has no unit of its own: the request declares one, or
  the trace is refused by name.
- **Rank claims are of the design.** A pair that the declared templates cannot separate gives
  `rank_deficient_anchor`, and no path. That is a question for `mantra identifiability`.

## The path

The metric is not the pullback of a fixed embedding, because $L$ moves with $c$. The second derivative
of the predictions is therefore not enough. The acceleration solves the lowered equation

$$G a = -f, \qquad f_l = \left[D_v (G v)\right]_l - \tfrac12 \partial_l \lVert T v \rVert^2 ,$$

where the derivatives are central differences in chart units at a step and at half of it, combined
by Richardson's rule. The difference between the two is the error estimate, in the metric norm. A point whose
error is above `stencil_tolerance` ends the branch.

Both signs of the weakest direction are followed by #445's tracer, with its budgets, its boundary
rule and its second trace at tighter settings (here with half the stencil step too). Distances are
$\sqrt{2\,\mathrm{KL}}$ of the weighted design. A boundary also needs a logged coordinate that moved at
least `minimum_movement` toward zero or infinity, falling or rising at every point of the window.

Every branch has #445's `outcome` and a `stop`, which says what ended it:

| `stop` | what ended the branch |
|:--|:--|
| `boundary_rule` | the declared rule held |
| `affine_time_budget`, `step_budget` | a budget |
| `parameter_box`, `covariance_pivot_floor` | a declared limit of the chart |
| `sensitivity_collapse` | a singular value fell below the rank tolerance |
| `evaluation_refused` | the law could not be evaluated |
| `derivative_unresolved` | the stencil's error |
| `speed_drift` | the metric speed was not conserved |
| `step_underflow`, `non_finite_state` | the integrator |
| `anchor_rank_deficient`, `direction_unresolved` | no path started |
| `refinement_disagreed` | the tighter trace ended elsewhere |

No matrix is ridged, and no operator is exchanged for another to finish a branch.

## A limit and its child

The caller reads a branch and declares the limit. Three operations are defined:

- **Substitute** a parameter by 0, as in #445, with the zeros propagated.
- **Drop** a random effect. The retained effects keep their own covariance (marginalization). They are never
  conditioned on the dropped effect being zero. A block left empty is removed.
- **Merge** an effect of a two-effect block into the first: $\eta_2 = \lambda \eta_1$, with
  $\lambda = L_{21} / L_{11}$ a new free parameter.

A merge and a drop are easily confused. The coordinate $\ln L_{22}$ is the logarithm of the second effect's
standard deviation *given the first*. When it goes to $-\infty$ the effect does not vanish; it follows
the first one. A drop declared on such a branch is refused by name. A limit declared with no branch is
a control, and claims no boundary.

The child is compiled by the normal compiler. The parent, moved toward the limit by declared factors, must
converge to it. Everything a limit removes on a branch has to be named in that approach, so that the
branch is read for it. The child is then calibrated: `rtr_core` minimizes
$\sum_d a_d \mathrm{KL}(p_{\text{parent},d} \Vert p_{\text{child},d})$ on the discovery templates, both
laws being first-order. No child is returned unless both the approach and the calibration converge. A child is never a fit and has no convergence status of one.

`gate_population` reads the frozen child on held-out templates. Each has four gates: the divergence of its
joint law, the mean error in standard deviations, the log ratio of standard deviations, and the correlation
error. A context is accepted when all of its templates pass. A template that is missing or cannot be
evaluated is a failed row, and stays in the count.

## A false null

The linearization is at $\eta = 0$. An effect whose derivative vanishes there is not in the law at
all. For $y = b + g\eta^2 + e$ the first-order law calls the effect's variance null, and it accepts
a child without the effect at a divergence of zero. The marginal law refuses that child.

The trace therefore reports the information of `PriorMomentGaussianContinuous` at the anchor, along the
same directions, where that law's restrictions hold. It is a separately named law. `false_null` means that a
direction null under the first-order law carries information under it. Agreement of the two is no proof about the marginal law.
Before a child is used, integrate the marginal laws of both models, as the study does.

## Scope

Independent subjects, one level, Gaussian random effects, and what `FirstOrderGaussianContinuous`
evaluates. A censored record is refused by name. Reports are the same bytes at every thread
count.

Not done: a marginal-law metric or path (phase 2), more than one step, a merge in a larger block or of a
general linear map $A \Omega A^\top$, refits of parent and child to the same data, and the comparison
with straight moves and re-optimized profiles. The inputs (templates, weights, limits on random effects) are not those
of `mantra reduce trace`, which reads a protocol and its quantities of interest, so that command was not
extended.
