# Curvature and geodesic diagnostics (`mantra-geometry`, issue #48)

`GeometryRequest.curvature` (contract `mantra.geometry-request/v1alpha2`) opts in to a local
differential-geometric report of a **declared, position-dependent information metric**. It is much
more expensive than the pointwise spectrum, so it is never unconditional.

## What is differentiated

The metric is a field `theta -> G(theta)`. Every evaluation rebuilds the declared
`InformationKind` at the perturbed chart coordinates (`information_decomposition` on the model at
`theta`); the anchor matrix is never frozen (a frozen metric has zero curvature). The report's
`metric_field_provenance` names the kind, chart and ordered parameters, evaluation point,
expectation, random-effect treatment, observation/censoring/missing treatment, the information
layer's own damping, the **only** geometry-side regularization (`none` unless a ridge is requested),
Monte Carlo seed/common-random-number status, and requested/evaluated/failed metric-evaluation
counts. Never call the result "the FIM curvature".

## Eligibility

* Required: `G(theta)` symmetric positive definite over the full derivative stencil and path.
  A non-SPD anchor produces `status: failed` (`metric_not_positive_definite_at_anchor`, with the
  minimum eigenvalue) and every requested geodesic branch is counted as failed.
  Nothing is ridged, clipped, or dropped. A subject failing inside the metric field fails that
  evaluation (a partial metric is never used).
* `regularization: {policy: ridge, lambda}` explicitly changes the object to `G + lambda I`; the
  report states this.
* **Observed Hessians are rejected** (`PopulationObservedHessian` and the exact observed Laplace
  variants): away from a stationary point the score term means they do not transform as a metric
  tensor, so they are chart-local observed curvature, not Fisher-manifold curvature.
* **`MonteCarloExpectedFim` is rejected** (`status: unsupported`). A fixed-seed Monte Carlo metric
  (common random numbers) is smooth under derivative-step refinement, so the step-stability check
  passes, but its curvature does not converge with replicates or agree across seeds
  (`validation/curvature_geometry/README.md`, replicate sweep), so passing that check is not
  evidence that the value is the curvature of the expected information. A qualified Monte Carlo
  estimator would need its own derivation and evidence.
* Dimension one: intrinsic curvature is zero and there are no sectional planes, even though the
  connection (and the coordinate geodesic) is nonlinear in the chart.

## Convention (locked by analytic fixtures)

Levi-Civita `Gamma^k_ij = 1/2 g^{kl}(d_i g_lj + d_j g_li - d_l g_ij)`, and

```
R^l_{ijk} = d_i Gamma^l_{jk} - d_j Gamma^l_{ik} + Gamma^m_{jk} Gamma^l_{im} - Gamma^m_{ik} Gamma^l_{jm}
K(u,v)   = <R(u,v)v, u>_G / (<u,u><v,v> - <u,v>^2)       (unit sphere: K = +1)
Ric_ab   = R^l_{lba},   scalar = tr(G^-1 Ric)             (2K in 2-D)
```

Sectional planes (`sectional_plane_rule`): each requested weak eigendirection against the strongest
one (`weak_vs_strongest`), or all pairs among the weak directions (`all_weak_pairs`). Each entry
reports direction indices, eigenvalues, parameter loadings, the denominator, and status. Only
compact scalar/sectional summaries are emitted; the `O(p^4)` tensor is an internal/testing API.
Christoffel coefficients are chart-dependent and are never reported as curvature.

This is intrinsic curvature of the chosen information metric. It is **not** Bates-Watts
parameter-effects or intrinsic curvature of an embedded expectation surface.

## Numerical qualification

Central differences scale by `max(|x|, 1)` per coordinate and the actual steps are reported.
Curvature is computed at `h` and `h / refinement_factor`; the relative disagreement is compared to
`stability_tolerance` (with an absolute floor). Antisymmetry and first-Bianchi residuals of the
tensor are reported. Solves use the metric's Cholesky factor, not an explicit inverse.

## Geodesic probes

For each requested weak eigendirection, `v` is metric-normalized (`v^T G(theta0) v = 1`) and both
signs of `theta'' + Gamma(theta)(theta', theta') = 0` are integrated (fixed-step RK4) to the
requested metric length. Each branch reports the tangent (chart and natural scale), requested and
achieved affine time/length, endpoint, a bounded path sample, the maximum drift of
`G(theta', theta')`, the minimum metric eigenvalue met, a `2n`-step refinement delta, the
objective/prediction change at the endpoint (same semantics as the straight probes), and an
explicit termination reason (`completed`, `metric_failure` with the first failing point, or
`non_finite_state`). A branch that leaves the domain stays in the report with its counts. The
existing straight chart-radius probes remain as separate baselines.

Evidence: `validation/curvature_geometry/README.md`. Its PKPD predictive gate is **not met**: curvature
is reported, and flagged when unstable, but is not claimed to predict Laplace/profile failure better
than the condition number or the weakest eigenvalue.
