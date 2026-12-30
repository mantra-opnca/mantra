# Transforms on an occasion-level kappa (issue #191)

Issue #110 added `random_effect_transforms` for subject-level etas (`../README.md`). Until #191,
`compile()` rejected a declaration on an occasion-level effect (a *kappa*), so the occasion fitter
(`mantra fit-occasion` then, `mantra fit` on an occasion-level plan since issue #185) could not use
one. This directory documents lifting that rejection and the evidence for it.

## 1. What changed

- `compile()` accepts a declaration on a kappa. It desugars exactly like an eta's: every
  `RandomEffect { id }` leaf of the kappa is wrapped, so every occasion-aware evaluator
  (value, second- and higher-order derivatives, the `generic_ode` tape, Laplace, information, fit)
  differentiates through it with no per-transform code. `Pi` stays the covariance of the raw
  pre-transform kappa (`docs/model-ir.md`).
- `validate()` and `compile()` now agree. `validate()` runs an occasion model through a merged
  subject-block view, so a kappa declaration used to pass there and fail only in `compile()`.
- `ExecutableModelPlan::random_effect_transforms` carries a `level` (subject eta or occasion
  kappa); `effect_index` indexes `eta_ids` or `kappa_ids` accordingly. The `iov_lumped` masking and
  the eta diagnostics filter on the subject level.
- **Diagnostics.** `mantra diagnostics` and the occasion fitter report `kappa_shape`: the SHASH
  Gaussianity diagnostic on the `Estimated` raw kappa EBEs, pooled over subjects and occasions
  (pinned and marginalized coordinates are excluded), with the eta path's gate (>= 10 values) and
  `--enable-shash`/`--disable-shash` switches. Per occasion group, `transformed_kappa` gives the raw
  and transformed value. No kappa SHASH diagnostic existed before this issue.
- **Fixed-effect metric on the occasion fitter and its uncertainty.** See section 3: this was
  necessary, not optional.

## 2. Unit-level evidence (`cargo test`)

Each of these fails under the wrong implementation it names.

| Test | Wrong implementation it catches |
|---|---|
| `mantra-model` `kappa_transform_enters_the_individual_parameter_at_the_kappa_leaf_only` | transform dropped, applied to `ETA_CL`, or applied to `ETA_CL + KAPPA_CL`; checked against the independent `evaluate_random_effect_transform_value` for shash, box_cox, heavy_tail_t_dist, tukey_gh |
| `mantra-model` `kappa_transform_derivatives_flow_through_the_second_order_kappa_path` | wrong kappa gradient/Hessian through the transform |
| `mantra-model` `transform_on_an_occasion_level_effect_passes_validate_and_compile_identically` | the `validate()`/`compile()` inconsistency |
| `mantra-engine` `joint_carrier_with_a_shash_on_the_kappa_matches_finite_difference_oracle` | wrong latent block **or wrong shape-parameter rows** of the joint gradient/Hessian, analytical and `generic_ode` kernels (Hessian by differencing the analytic gradient, because differencing the value-only ODE NLL twice amplifies solver noise by `1/h^2`) |
| `mantra-engine` `a_transformed_kappa_predicts_like_the_same_transform_on_iov_lumped_group_etas` | the two representations of one model disagreeing (occasion kappa vs `iov_lumped` with the same shash, nonzero `epsilon` so `T(0) != 0`) |
| `mantra-engine` `transformed_kappa_is_reported_at_the_declared_forward_map_and_drives_the_prediction`, `kappa_shash_runs_on_estimated_raw_kappa_and_follows_the_enable_convention` | wrong reporting, wrong population of `kappa_shape`, wrong gating |
| `mantra-fit` `a_kappa_transform_shape_is_invisible_at_latent_zero_and_informed_at_the_conditional_mode`, `auto_fixed_metric_switches_only_for_a_blind_kappa_transform_and_fits_better` | metric not switching, switching on an ordinary model (bit-for-bit unchanged there), or not reporting |

The forward map `T` itself is level-agnostic; it is covered by the existing oracle grid
(`../README.md` section 2), so no kappa rows were added there.

## 3. The occasion fitter stalled without the fixed-effect metric fix

Measured before any metric change, on the first, weaker design (History; shash declared on
`KAPPA_CL`): the occasion fitter did not converge in 300 iterations. The trust region collapsed,
`Pi` never left its initial value, and the objective ended *worse than the identity model*; a
`tukey_g_h` fit was stuck at its start values. Cause: the same one issue #190 found
for etas. The occasion fitter's fixed block is evaluated at `latent = 0`, where a `T(0) = 0` shape
parameter has an exactly-zero row (`box_cox`, `tukey_g_h`, `heavy_tail_t_dist`) and a `shash` shape
is collinear with `CL`.

`--fixed-effect-metric auto` (already the default) now applies to the occasion fitter. When the
`latent = 0` block is numerically rank-deficient (`fixed_effect_metric_is_degenerate`, shared with
the eta path), the whole fixed block is replaced by conditional Gauss-Newton at each subject's joint
`[eta; kappa]` mode (`occasion_fixed_information_at_conditional_modes`). The switch count is
reported in `fit_metric_provenance` (issue #390; it was a `boundary_diagnostics` line before). On any model where the `latent = 0` block has full rank the
metric is bit-for-bit unchanged (asserted by a test). After the change the `tukey_g_h` fit converges
and the shash fit reaches within a fraction of a nat of the `iov_lumped` optimum (section 4).

The same blindness affected parameter uncertainty (the occasion fitter's default report), found by
running it on the study below: `OccasionMetricField` built its fixed block at `latent = 0`, so a
`tukey_g_h` shape parameter's metric row was the ridge alone and its coordinate variance came out as
the ridge's inverse; the declared shash's `CL` had an implausibly large natural SD. The field
now resolves the fixed block once at the fitted base point, conditional Gauss-Newton exactly when the
`latent = 0` block is rank-deficient there, and holds that choice for every `metric_at` call so the
finite-difference metric jet never mixes two sources (the eta path's `PopulationMetricField` does
the same). The report's provenance says which block was used.

## 4. Truth-recovery study

Not part of `just validation` (~2-3 minutes). Run `just validation-kappa-transforms`:

```sh
python3 validation/scripts/generate_kappa_transforms_truth_recovery.py .
python3 validation/scripts/verify_kappa_transforms_truth_recovery.py .
```

<!-- design:start -->
**Design.** One-compartment IV bolus, 200 subjects x 4 dose-triggered occasions, 6 samples each,
`CL_i = CL exp(T(KAPPA_CL))`, `V_i = V exp(ETA_V)`. Raw `KAPPA_CL ~ N(0, 0.09)`, generated in Python
(`mantra simulate --with-variability` cannot reach an occasion model, and a Python generator is
independent of the Rust path under test) through `shash` with `epsilon = 0.5`, `delta = 0.6`. The
generator's population median CL is `5 exp(sinh(0.5/0.6)) = 12.71`. Every fit starts away from truth.
<!-- design:end -->

A first, weaker design did not reject Gaussianity for the identity fit (the kappa EBEs shrink too
much), so it could not show absorption; it was strengthened rather than tuned per arm (History).

<!-- arms:start -->
| Arm | Objective | Converged | kappa-EBE SHASH score `p` | Median CL (truth 12.71) |
|---|---:|---|---|---|
| identity, `fit` (occasion fitter) | `-930.84` | yes (17 it) | **`2.62e-18`** (rejects; skew, `epsilon = 0.49`) | 14.35 (`CL`; `+12.9%`) |
| shash, `fit` (occasion fitter) | `-975.68` | yes (39 it) | `0.41` | 12.88 (`+1.3%`) |
| tukey_g_h, `fit` (occasion fitter) | `-975.57` | yes (25 it) | `0.28` | 12.95 (`+1.9%`) |
| shash on `iov_lumped` group etas, `fit --optimizer rtr` | `-975.68` | yes (28 it) | (not an occasion report) | 12.88 (`+1.3%`) |
<!-- arms:end -->

<!-- findings:start -->
- **Absorption.** The identity fit leaves skew and heavy tails in the raw kappa EBEs; both declared
  transforms return them to Gaussian, including the cross-family `tukey_g_h`. Objective improves by
  `44.8` nats (`shash`) and `44.7` nats (`tukey_g_h`) with two extra parameters.
- **Independent check.** `mantra diagnostics --enable-shash` on each fitted model gives the same
  side of the threshold (`3.03e-18`, `0.403`, `0.279`); it is a separate CLI evaluation, not the fit's
  embedded report.
- **Cross-representation.** The `iov_lumped` fit recovers `epsilon = 0.539`, `delta = 0.611`
  (truth `0.5`, `0.6`). The occasion shash fit lies within `3.4e-6` nat of it in objective and within
  `0.0%` in median CL.
<!-- findings:end -->
- **Median CL, not `CL`.** For `shash` the identifiable combination is `CL exp(sinh(epsilon/delta))`
  (`../README.md` section 3.2); `tukey_g_h` has `T(0) = 0`, so its fitted `CL` is its median.

### Parameter uncertainty (the occasion fitter's default `geometry` report)

Natural-scale standard deviations after the fix (the verifier asserts each is finite and positive,
that shape SDs are sane, and that the provenance names the block used):

<!-- uncertainty-sd:start -->
| Parameter | identity | shash (occasion) | tukey_g_h (occasion) |
|---|---:|---:|---:|
| `CL` | 0.370 | 2.504 | 0.379 |
| `V` | 0.772 | 0.772 | 0.772 |
| shape 1 (`epsilon` / `g`) |  | 0.345 | 0.092 |
| shape 2 (`delta` / `h`) |  | 0.135 | 0.052 |
| `Pi` | 0.027 | 0.004 | 0.023 |
<!-- uncertainty-sd:end -->

Read with care: (i) shash's `CL` SD is large because `CL` trades off with `epsilon`/`delta` along
the ridge, the same reason its median `CL exp(sinh(eps/delta))` is the quantity to report; the
<!-- pi-prose:start -->
`Pi` SDs are conditional on a raw-latent `Pi` that itself changes with the transform (`0.52`
identity, `0.08` shash, `0.45` tukey), so they are not comparable across arms.
<!-- pi-prose:end -->
(ii) The metric is
an expected-information *block product*, not an observed Hessian, and its fixed block is the
linearized marginal law's information `dmu^T V^-1 dmu` at each unit's joint conditional mode (issue
#330, which replaced the conditional Gauss-Newton block this section first described), which
ignores the mode's dependence on the fixed effects; no coverage study was run, so these are reported SDs, not validated intervals. (iii)
<!-- status-prose:start -->
An arm that met its gradient tolerance reports `status = ok`; `tukey_g_h` reports `warning`,
because its fit ended where a fresh evaluation of its point moved the objective by more than the next
step was predicted to gain (issue #408), which its one boundary diagnostic states.
<!-- status-prose:end -->
Until issue #390 the declared arms reported `warning`, `qualified =
false`, because `Auto`'s switch note was a `boundary_diagnostics` entry and the qualification
treats any boundary diagnostic as disqualifying; the note says how the fit's own metric was built,
not where the fit is, so it is now `fit_metric_provenance`, on the eta path as on this one.

### SHASH on a kappa under the occasion fitter

<!-- open-finding:start -->
The occasion shash fit converges in 39 iterations (gradient `6.5e-6`), within `3.4e-6` nat of the `iov_lumped` fit
of the same model, which converges in 28.
<!-- open-finding:end -->
<!-- open-tail:start -->
`tukey_g_h` (no `T(0)` shift) converges in 25 iterations.
<!-- open-tail:end -->
An earlier, unstamped run of this study (before issue #279's revision stamps) recorded this fit not
reaching the gradient tolerance in 500 iterations (gradient `0.015`, objective `-975.53`), with
steps accepted and the objective still falling: slow progress along a ridge in
`(CL, epsilon, delta, Pi)`. The rerun at `b72fdaa6` (`validation/provenance.json`) converges;
which change since then removed the slow progress was not isolated. The occasion fitter's
default metric drops every cross block, and its model carries the Laplace log-determinant curvature
only as a secant estimate (issue #246); no metric density has a fixed x `Pi` block
(`validation/occasion_metric_density/README.md`, where this fit converges in the same 39 iterations
under the block-diagonal metric). The verify script asserts the objective is within `1.0` of the
`iov_lumped` optimum, and records `converged` and the gradient norm in
`reports/truth_recovery_summary.json`. Uncertainty for a kappa-transformed fit
(`mantra fit --uncertainty-request` on an occasion-level plan) was not exercised here.

## 5. Dashboard

![Kappa transforms dashboard](assets/kappa-transforms-dashboard.png)

Regenerate with `python3 validation/scripts/plot_kappa_transforms.py .` (part of `just validation`;
it exits without plotting until the on-demand study has produced `reports/`).

<!-- plateau:start -->
Only `identity`, `shash` meet the primary `1e-5` gradient certificate; the others stop on the objective-plateau rule (`plateau_gradient_multiplier`).
<!-- plateau:end -->

## 6. Not done

- Uncertainty draws (`--uncertainty-draws`) and dOFV qualification on a kappa-transformed fit.
- A coverage study for the reported SDs.
- Occasion-level `mantra diagnostics --capture-failures` remains unsupported (unchanged).

## History

- 4d4bf2e0 (issue #191): the first, weaker design (100 subjects x 3 occasions, 5 samples) did not
  reject Gaussianity for the identity fit; superseded by the design in section 4; see git history
  at 4d4bf2e0.
- 4d4bf2e0 (issue #191): `fit-occasion` measured before the fixed-effect metric change stalled on
  that design (trust region collapsed, `Pi` unmoved, objective worse than the identity model, a
  `tukey_g_h` fit stuck at its start); superseded by the `Auto` metric of section 3; see git
  history at 4d4bf2e0.
- 4d4bf2e0 (issue #191): `OccasionMetricField` built its fixed block at `latent = 0`, giving a
  `tukey_g_h` shape coordinate the ridge's inverse as variance and the declared shash's `CL` an
  implausibly large SD; superseded by the field resolving the block once at the fitted point
  (section 3); see git history at 4d4bf2e0.
- Issue #506: the `iov_lumped` arm's block was dense and left the later occasions' covariances with
  `ETA_V` out of the tie, a larger model whose optimum lay `0.10` nat lower (`-975.78`); superseded
  by the declared block-diagonal structure, under which the two representations are one model.
- Issue #408: the `tukey_g_h` fit once ran five refused steps on to a gradient of `2.9e-6` and
  reported `status = ok`; superseded by the fresh re-evaluation that ends it at the objective's
  resolution (section 4).
