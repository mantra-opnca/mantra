# Transforms on an occasion-level kappa (issue #191)

Issue #110 added `random_effect_transforms` for subject-level etas (`../README.md`). Until #191,
`compile()` rejected a declaration on an occasion-level effect (a *kappa*), so `mantra fit-occasion`
could not use one. This directory documents lifting that rejection and the evidence for it.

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
- **Diagnostics.** `mantra diagnostics` / `fit-occasion` report `kappa_shape`: the SHASH
  Gaussianity diagnostic on the `Estimated` raw kappa EBEs, pooled over subjects and occasions
  (pinned and marginalized coordinates are excluded), with the eta path's gate (>= 10 values) and
  `--enable-shash`/`--disable-shash` switches. Per occasion group, `transformed_kappa` gives the raw
  and transformed value. No kappa SHASH diagnostic existed before this issue.
- **Fixed-effect metric on the occasion fitter.** See section 3: this was necessary, not optional.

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

The forward map `T` itself is level-agnostic; it is covered by the existing 208-row oracle grid
(`../README.md` section 2), so no kappa rows were added there.

## 3. The occasion fitter stalled without the fixed-effect metric fix

Measured before any metric change, on the first, weaker design in section 4 (100 subjects x 3
occasions; shash declared on `KAPPA_CL`): `mantra fit-occasion` did not converge in 300 iterations.
The trust region collapsed to `~0.004`, `Pi` never left its initial value (`0.0600`), and the
objective ended *worse than the identity model* (`513.4` vs `493.2`; a `tukey_g_h` fit was stuck at
its start values with objective `784.0` after 30 iterations). Cause: the same one issue #190 found
for etas. `fit-occasion`'s fixed block is evaluated at `latent = 0`, where a `T(0) = 0` shape
parameter has an exactly-zero row (`box_cox`, `tukey_g_h`, `heavy_tail_t_dist`) and a `shash` shape
is collinear with `CL`.

`--fixed-effect-metric auto` (already the default) now applies to `fit-occasion`. When the
`latent = 0` block is numerically rank-deficient (`fixed_effect_metric_is_degenerate`, shared with
the eta path), the whole fixed block is replaced by conditional Gauss-Newton at each subject's joint
`[eta; kappa]` mode (`occasion_fixed_information_at_conditional_modes`). The switch count is
reported in `boundary_diagnostics`. On any model where the `latent = 0` block has full rank the
metric is bit-for-bit unchanged (asserted by a test). After the change the `tukey_g_h` fit converges
and the shash fit reaches within `0.25` nat of the `iov_lumped` optimum (section 4).

## 4. Truth-recovery study

Not part of `just validation` (~2-3 minutes). Run `just validation-kappa-transforms`:

```sh
python3 validation/scripts/generate_kappa_transforms_truth_recovery.py .
python3 validation/scripts/verify_kappa_transforms_truth_recovery.py .
```

**Design.** One-compartment IV bolus, 200 subjects x 4 dose-triggered occasions, 6 samples each,
`CL_i = CL exp(T(KAPPA_CL))`, `V_i = V exp(ETA_V)`. Raw `KAPPA_CL ~ N(0, 0.09)`, generated in Python
(`mantra simulate --with-variability` cannot reach an occasion model, and a Python generator is
independent of the Rust path under test) through `shash` with `epsilon = 0.5`, `delta = 0.6`. The
generator's population median CL is `5 exp(sinh(0.5/0.6)) = 12.71`. Every fit starts away from
truth. A first, weaker design (100 x 3, 5 samples, `sigma = 0.3`, `epsilon = 0.4`, `delta = 0.7`)
did not reject Gaussianity for the identity fit (`p = 0.15`, kappa EBEs shrink too much), so it
could not show absorption; it was strengthened rather than tuned per arm.

| Arm | Objective | Converged | kappa-EBE SHASH score `p` | Median CL (truth 12.71) |
|---|---|---|---|---|
| identity, `fit-occasion` | `-930.84` | yes (16 it) | **`0.0`** (rejects; skew, `epsilon = 0.49`) | 14.35 (`CL`; `+12.9%`) |
| shash, `fit-occasion` | `-975.53` | **no** (500 it, gradient `0.015`) | `0.52` | 12.93 (`+1.7%`) |
| tukey_g_h, `fit-occasion` | `-975.57` | yes (42 it) | `0.28` | 12.95 (`+1.9%`) |
| shash on `iov_lumped` group etas, `fit --optimizer rtr` | `-975.78` | yes (45 it) | (not an occasion report) | 12.88 (`+1.3%`) |

- **Absorption.** The identity fit leaves skew and heavy tails in the raw kappa EBEs; both declared
  transforms return them to Gaussian, including the cross-family `tukey_g_h`. Objective improves by
  `44.7` nats with two extra parameters.
- **Independent check.** `mantra diagnostics --enable-shash` on each fitted model gives the same
  side of the threshold (`0.0`, `0.524`, `0.279`); it is a separate CLI evaluation, not the fit's
  embedded report.
- **Cross-representation.** The `iov_lumped` fit recovers `epsilon = 0.537`, `delta = 0.608`
  (truth `0.5`, `0.6`). The occasion shash fit lies within `0.25` nat of it in objective and within
  `0.4%` in median CL.
- **Median CL, not `CL`.** For `shash` the identifiable combination is `CL exp(sinh(epsilon/delta))`
  (`../README.md` section 3.2); `tukey_g_h` has `T(0) = 0`, so its fitted `CL` is its median.

### Open finding: SHASH on a kappa converges slowly under `fit-occasion`

The occasion shash fit did **not** reach the gradient tolerance in 500 iterations. It is not a stall:
steps are accepted, the trust region stays at `0.125-0.5`, and the objective keeps falling. A 1500
iteration run reached `-975.66` (gradient `0.0056`, `epsilon = 0.563`, `delta = 0.677`), still short
of the `iov_lumped` optimum `-975.78` (`epsilon = 0.537`, `delta = 0.608`). It is a slow ridge in
`(CL, epsilon, delta, Pi)`. `tukey_g_h` (no `T(0)` shift) converges in 42 iterations, and the `iov_lumped` fit of the same model
converges in 45. The occasion fitter's metric drops every
cross block and excludes the Laplace log-determinant curvature; the fixed x `Pi` cross information is
the untested suspect for this ridge. The verify script therefore asserts the objective
is within `1.0` of the `iov_lumped` optimum, not convergence, and records `converged` and the
gradient norm in `reports/truth_recovery_summary.json`. Uncertainty for a kappa-transformed fit
(`fit-occasion --uncertainty-request`) was not exercised here.

## 5. Not done

- No dashboard plot for this study (the eta study has one).
- `mantra fit-occasion --uncertainty-request` on a kappa-transformed model.
- Occasion-level `mantra diagnostics --capture-failures` remains unsupported (unchanged).
