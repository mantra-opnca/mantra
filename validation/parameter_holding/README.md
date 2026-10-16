# Held parameters during population estimation, issues #199/#210

A worked, simulate-and-fit example of holding selected population parameters at their declared
values while the rest of a population fit proceeds — "fix KA while fitting CL/V/IIV covariance/
residual error," the issue's own headline case — plus the boundary case (a held-*zero*, genuinely
deterministic Omega group), `joint-simultaneous`'s own agreement check (issue #210), the run bundle
artifact worked example, and explicit-rejection coverage for what's still out of scope.

Held declarations live in a sidecar `mantra.held-parameter-request/v1alpha1` document, never in the
model package itself (`ScientificModel` never touches a held id or the word "fix" — see
`crates/mantra-model/src/held.rs`'s own doc comment for why). `generate_fixture.py` simulates a
60-subject population from `truth.model.json` (CL, V, Ka structural; ETA_CL, ETA_V diagonal IIV;
combined additive+proportional residual error) and writes every model/request variant below.

## Comparison 1: held structural parameter (Ka), oracled against an independently reduced model

`initial_held_ka.model.json` + `held-ka-request.json` holds `Ka` at its declared (perturbed, not
generative-truth) value `1.0` while `CL`/`V`/both etas' variances/residual error fit around it.
Because a structural parameter has no distribution, holding it and removing it from the grammar
entirely are the *same operation* — `initial_reduced_ka.model.json` keeps the identical starting
point and Omega shape but drops `Ka` from `parameters` altogether (a literal constant in `Ka_i`'s
expression), so this is a genuine independently-reduced-model oracle, not just a control.
`initial_all_free.model.json` is the same starting point with nothing held, for contrast.

All three converged (`mantra fit ... --optimizer rtr --max-iterations 200`):

<!-- comparison-1:start -->
| Quantity | held (`fit_held_ka.json`) | reduced (`fit_reduced_ka.json`) | all-free (`fit_all_free.json`) |
|---|---:|---:|---:|
| objective | 44.188521 | 44.188521 | (different problem: Ka also free) |
| Ka | **1.0** (held, unchanged) | *(not a parameter)* | 1.19577 (fitted) |
| CL | 3.77360600 | **3.77360600** | 3.82032097 |
| V | 20.86951152 | **20.86951152** | 22.98944941 |
| SIGMA_ADD | 0.05013347 | **0.05013347** | 0.04649601 |
| SIGMA_PROP | 0.11307420 | **0.11307420** | 0.10330664 |
| Omega(ETA_CL) (variance) | 0.07221928 | **0.07221928** | 0.07341121 |
| Omega(ETA_V) (variance) | 0.16889628 | **0.16889628** | 0.16342601 |
<!-- comparison-1:end -->

<!-- comparison-1-reading:start -->
The held fit and the independently-reduced fit land on **bit-identical** values for every free parameter (the objectives differ by `0.00e+00`), which is the evidence that holding Ka via the sidecar request is the same estimation problem as never having declared Ka a fitted parameter. The all-free control converges to different numbers (a different Ka pulls CL, V and the residual error to compensate), showing the hold does real work.
<!-- comparison-1-reading:end -->

### Comparison 1b: the same held-Ka fixture via `joint-simultaneous` (issue #210)

`fit_joint_simultaneous_experimental` reaches its own held-parameter guard first
(`reject_held_zero_omega`, narrowed by issue #210 from the previous blanket "reject any hold" —
see "Explicit rejections" below) and, once past it, must land near the same fixed point every other
optimizer reaches for an identical held declaration — not bit-identically, since it optimizes a
different (Laplace-at-current-eta joint) merit by a different (arrow/trust-region) step, but close,
same as `crates/mantra-fit/src/joint_simultaneous.rs`'s own
`laplace_merit_converges_near_the_marginal_optimum_without_mode_searches` unheld cross-check:

```
$ mantra fit initial_held_ka.model.json population.events.json --held-request held-ka-request.json \
    --optimizer joint-simultaneous --max-iterations 200
```

<!-- comparison-1b:start -->
| Quantity | rtr (`fit_held_ka.json`) | joint-simultaneous (`fit_held_ka_joint_simultaneous.json`) |
|---|---:|---:|
| objective | 44.188521 | 44.189900 |
| Ka | **1.0** (held, unchanged) | **1.0** (held, unchanged) |
| CL | 3.77360600 | 3.77284807 |
| V | 20.86951152 | 20.87073987 |
| SIGMA_ADD | 0.05013347 | 0.04991076 |
| SIGMA_PROP | 0.11307420 | 0.11331931 |
| Omega(ETA_CL) (variance) | 0.07221928 | 0.07233596 |
| Omega(ETA_V) (variance) | 0.16889628 | 0.16891406 |

Held `Ka` stays exactly `1.0` under both optimizers; every free quantity agrees to within 0.44% between the two independently-implemented closures (the largest relative difference is SIGMA_ADD; the objectives differ by 1.38e-03).
<!-- comparison-1b:end -->

The held-nonzero Omega case (Comparison 2) has the
identical cross-optimizer agreement check, run directly in Rust rather than via the CLI, in
`crates/mantra-fit/src/joint_simultaneous.rs`'s
`held_structural_parameter_converges_near_rtr_under_exact_logdet_curvature` and
`held_nonzero_omega_group_converges_near_rtr_under_exact_logdet_curvature` — both under
`LogDetCurvature::Exact`, the only configuration that exercises `subject_half_logdet_jet_at`'s
Hessian-level free-coordinate remap (this optimizer's production default fixes
`LogDetCurvature::Secant`, which never reaches the jet).

## Comparison 2: held Omega group (ETA_CL's own variance, nonzero)

**There is deliberately no grammar-reduction oracle for this case.** Holding a *nonzero* Omega
entry does not make its eta deterministic — each subject's own `ETA_CL` still genuinely varies
around the held population variance, contributing real between-subject variability. "Drop the eta
from the grammar" is only a valid oracle for the held-*zero* boundary case (Comparison 3) — for a
held-nonzero variance it would silently change the estimation problem (an earlier version of this
script made exactly that mistake: the "reduced" fit converged to an objective far above the held
fit's, immediately visible as wrong; see History). So this comparison checks the one thing that *is* the
correctness claim: the held cell never moves, while everything else still fits normally.

`initial_held_omega.model.json` + `held-omega-request.json` holds `ETA_CL`'s variance at its
generative-truth value `0.09` (Ka itself starts at truth here, not held, isolating the Omega hold
alone); `initial_omega_all_free.model.json` is the identical starting point with nothing held.

<!-- comparison-2:start -->
| Quantity | held (`fit_held_omega.json`) | all-free (`fit_omega_all_free.json`) |
|---|---:|---:|
| Omega(ETA_CL) (variance) | **0.09** (held, unchanged) | 0.07341119 (fitted) |
| Omega(ETA_V) (variance) | 0.16344580 | 0.16342600 |
| CL | 3.81957765 | 3.82032125 |
| V | 22.99538705 | 22.98944830 |
| SIGMA_ADD | 0.04633198 | 0.04649598 |
| SIGMA_PROP | 0.10334081 | 0.10330665 |
<!-- comparison-2:end -->

<!-- comparison-2-reading:start -->
`Omega(ETA_CL)` stays exactly `0.09` throughout the held fit (an optimizer trial iterate never even carries a coordinate for it; see `ExecutableModelPlan::free_omega_matrix`), while the all-free control's own estimate of the same quantity drifts to `0.0734`, as in Comparison 1. The held fit's objective is 10.7945.
<!-- comparison-2-reading:end -->

## Uncertainty report: `HeldFixed` derivation, no fabricated standard error

`mantra uncertainty initial_held_ka.model.json population.events.json --fit-result
reports/fit_held_ka.json --request expected_block_product.uncertainty-request.json` (the non-gated
`ExpectedBlockProductInformation` metric operator) produced `uncertainty_held_ka.json`. This is the
same `FitResult` produced above — `estimate_parameter_uncertainty` re-applies the identical hold via
`FitResult.held` (reconstructed from the fitted plan's own annotations, `held_parameter_request()`),
without needing the `--held-request` flag repeated:

<!-- uncertainty:start -->
| Natural parameter | Estimate | Std. error | Derivation |
|---|---:|---:|---|
| CL | 3.773606 | 0.026000 | independent |
| V | 20.869512 | 0.154008 | independent |
| **Ka** | **1.000000** | **`null`** | **`held_fixed` (declared_value: 1.0)** |
| SIGMA_ADD | 0.050133 | 0.005203 | independent |
| SIGMA_PROP | 0.113074 | 0.005387 | independent |
| omega_variance[ETA_CL] | 0.072219 | 0.013765 | independent |
| omega_covariance[ETA_V,ETA_CL] | 0.004886 | 0.014729 | independent |
| omega_variance[ETA_V] | 0.168896 | 0.031437 | independent |
<!-- uncertainty:end -->

`Ka`'s standard error is reported `null` (not a computed `0.0`, which the delta method would
otherwise silently produce from its all-zero natural-Jacobian row) — the issue's own explicit
requirement: a held parameter's true uncertainty is *unknown* (we chose not to estimate it), never
fabricated as "no uncertainty." Every independently-estimated parameter keeps a genuine SE.

## Run bundle artifacts: `held-request.json` (issue #210)

Atomic run bundle persistence of a held-parameter request was already fully implemented before
issue #210 (`crates/mantra-cli/src/main.rs`, `crates/mantra-interop/src/bundle.rs`,
`crates/mantra-fit/src/uncertainty.rs`) — this section is the worked example that was missing.

```
$ mantra fit initial_held_ka.model.json population.events.json --held-request held-ka-request.json \
    --optimizer rtr --max-iterations 200 --bundle <dir>
```

writes `<dir>/held-request.json`, a verbatim copy of the resolved request:

```json
{
  "schema_version": "mantra.held-parameter-request/v1alpha1",
  "held": [
    { "kind": "parameter", "id": "Ka" }
  ]
}
```

tracked in `<dir>/manifest.json`'s `artifacts` list like every other artifact (no held-specific
verification code — the same generic SHA-256/byte-length check covers it):

```json
{
  "name": "held-request",
  "path": "held-request.json",
  "kind": "held_parameter_request",
  "sha256": "<sha256 of held-request.json>",
  "size_bytes": "<byte length of held-request.json>"
}
```

`mantra verify-bundle <dir>` confirms every artifact's recorded hash/size — including
`held-request.json`'s — actually matches the bytes on disk:

```
$ mantra verify-bundle <dir>
{
  "valid": true,
  "bundle_id": "<the bundle's id>",
  "verified_files": "<count of manifest artifacts>",
  "errors": []
}
```

`<dir>/estimates.json`'s own `held` field is the identical document (`FitResult.held`,
reconstructed from the fitted plan's own held annotations, not a second copy of the request that
could drift):

```json
{
  "schema_version": "mantra.held-parameter-request/v1alpha1",
  "held": [
    { "kind": "parameter", "id": "Ka" }
  ]
}
```

Because `--held-request` reads any JSON file path with no bundle-specific logic, pointing it at the
bundle's own artifact on a fresh invocation reproduces the identical held fit — an ordinary fit
replay, not a claim that hash verification itself re-runs anything:

```
$ mantra fit initial_held_ka.model.json population.events.json \
    --held-request <dir>/held-request.json --optimizer rtr --max-iterations 200 --no-uncertainty
```

<!-- replay:start -->
reproduces `Ka == 1.0` and `objective == 44.18852089`, matching Comparison 1's `fit_held_ka.json` exactly.
<!-- replay:end -->

## Comparison 3: held-*zero* Omega group, oracled against a grammar-dropped model

`truth_zero.model.json` declares `ETA_CL` with exactly-zero population variance and holds it via
`held-zero-request.json` (the request is shaped identically to Comparison 2's — `zero` is inferred
from the model's *own* declared `0.0`, not asserted by the request); `truth_zero_reduced.model.json`
drops `ETA_CL` from the grammar entirely. Here the eta really is deterministic, so the grammar-
reduction oracle is valid — via `mantra evaluate-population ... --held-request
held-zero-request.json`:

<!-- held-zero:start -->
- Every subject's `eta[0]` (ETA_CL) is exactly `0.0` in the held-zero evaluation (60 subjects).
- Predictions agree to `1.78e-15` max absolute difference; per-subject `laplace_nll` to `7.1e-14`.
<!-- held-zero:end -->

These are floating-point-noise-level agreements, not necessarily bit-for-bit: the masked-2-eta path
(`crates/mantra-engine/src/held_zero_eta.rs`) and the genuinely-1-eta path are different
computational routes to the same math (different AD graphs, different per-subject Newton search
trajectories), so exact bitwise equality isn't the right bar here the way it is for a `same`
replica's value (issues #98/#186), which really is a copy of the identical float.

**Population-level `mantra fit` of a held-zero model is explicitly out of scope** — the exact
Laplace closure that every optimizer needs has not been extended to the held-zero boundary case
(only the per-subject conditional-mode search has), so this comparison only exercises
`evaluate-population`/`simulate`/`diagnostics`, matching `held.rs`'s own documented boundary
(`reject_held_zero_omega`). See "Explicit rejections" below for what that looks like from the CLI.

## Explicit rejections, not silent misfits

Every one of these fails loudly, by name, rather than silently ignoring the request or (worse)
producing a wrong number:

```
$ mantra evaluate-population truth.model.json population.events.json --held-request <unknown id>
Error: validation error: held-parameter request names NOT_A_PARAMETER, which is not a
structural or residual parameter of this model

$ mantra evaluate-population truth.model.json population.events.json --held-request <Ka twice>
Error: validation error: held-parameter request names Ka more than once

$ mantra fit truth_zero.model.json population.events.json --held-request held-zero-request.json
Error: unsupported feature: the exact Laplace closure's Omega chart derivatives
(OmegaPrecomputedDerivatives) does not yet support a held-zero (deterministic) Omega group;
only the per-subject conditional-mode search does (issue #199)

$ mantra fit truth_zero.model.json population.events.json --held-request held-zero-request.json \
    --optimizer joint-simultaneous
Error: unsupported feature: fit_joint_simultaneous_experimental does not yet support a held-zero
(deterministic) Omega group; only the per-subject conditional-mode search does (issue #199)
```

A held-*nonzero* declaration no longer belongs in this list — issue #210 extended
`joint-simultaneous`'s own log-determinant derivative assembly to the free coordinate space, so it
now converges instead of rejecting (Comparison 1b). Only the held-zero boundary above remains out
of scope for this optimizer, the same population-fitting-wide boundary every optimizer shares.

An interior (single off-diagonal, not-whole-effect) covariance-cell hold has no case to reject at
all: the grammar simply has no way to express it (`HeldTarget::RandomEffectGroup` only accepts a
whole block or a diagonal sub-block's own effects) — see `docs/model-ir.md` and
`crates/mantra-model/src/held.rs` tests (`rejects_nonzero_cross_covariance_to_a_free_effect`,
`rejects_a_group_conflicting_with_same`) for the covariance-shape and `same`-conflict rejections
this README doesn't re-derive from the CLI. Every `OptimizerKind`, including `joint-simultaneous`
(issue #210), supports a held-nonzero declaration end to end
(`crates/mantra-fit/src/lib.rs`'s
`holding_a_nonzero_omega_group_converges_free_parameters_on_every_supported_optimizer`/
`holding_a_structural_parameter_converges_the_remaining_free_parameters`, plus
`joint_simultaneous.rs`'s own `held_structural_parameter_converges_near_rtr_under_exact_logdet_curvature`/
`held_nonzero_omega_group_converges_near_rtr_under_exact_logdet_curvature`); the `ImplicitAdjoint`
+ matrix-free Hessian backend and a plan needing the Monte Carlo information metric still reject a
held declaration outright (a different, still-open limitation from `joint-simultaneous`'s, unrelated
to this issue).

## Regenerating

```sh
python3 validation/parameter_holding/generate_fixture.py .
F=validation/parameter_holding/fixtures
R=validation/parameter_holding/reports
cargo run -q --release -p mantra-cli -- fit $F/initial_held_ka.model.json $F/population.events.json --held-request $F/held-ka-request.json --optimizer rtr --max-iterations 200 --output $R/fit_held_ka.json
cargo run -q --release -p mantra-cli -- fit $F/initial_all_free.model.json $F/population.events.json --optimizer rtr --max-iterations 200 --output $R/fit_all_free.json
cargo run -q --release -p mantra-cli -- fit $F/initial_reduced_ka.model.json $F/population.events.json --optimizer rtr --max-iterations 200 --output $R/fit_reduced_ka.json
cargo run -q --release -p mantra-cli -- fit $F/initial_held_ka.model.json $F/population.events.json --held-request $F/held-ka-request.json --optimizer joint-simultaneous --max-iterations 200 --output $R/fit_held_ka_joint_simultaneous.json
cargo run -q --release -p mantra-cli -- fit $F/initial_held_omega.model.json $F/population.events.json --held-request $F/held-omega-request.json --optimizer rtr --max-iterations 200 --output $R/fit_held_omega.json
cargo run -q --release -p mantra-cli -- fit $F/initial_omega_all_free.model.json $F/population.events.json --optimizer rtr --max-iterations 200 --output $R/fit_omega_all_free.json
cargo run -q --release -p mantra-cli -- uncertainty $F/initial_held_ka.model.json $F/population.events.json --fit-result $R/fit_held_ka.json --request $F/expected_block_product.uncertainty-request.json --output $R/uncertainty_held_ka.json
cargo run -q --release -p mantra-cli -- evaluate-population $F/truth_zero.model.json $F/population.events.json --held-request $F/held-zero-request.json --output $R/eval_truth_zero.json
cargo run -q --release -p mantra-cli -- evaluate-population $F/truth_zero_reduced.model.json $F/population.events.json --output $R/eval_truth_zero_reduced.json
```

Deliberately not wired into `just validation` (same speed discipline as `covariance_replication/`):
reproduce on demand via the commands above.

## Status

Closed: holding is usable end to end for every `OptimizerKind`, including `joint-simultaneous`
(issue #210) — grammar resolution, the fitting coordinate round-trip, the exact population closure,
`mantra fit`'s `--held-request` flag, `mantra uncertainty`'s honest `HeldFixed`/no-fabricated-SE
reporting, run bundle artifacts (worked example above), and the PharmPy adapter's companion-document
round trip. The held-zero (deterministic) boundary case is fully supported at the engine level
(per-subject conditional mode, `evaluate-population`/`diagnostics`/`simulate`) and explicitly,
cleanly rejected at population-level fitting for every optimizer — a real, separate, well-scoped
follow-up (extending the exact closure to the held-zero case) rather than a silent gap.

## History

- Before ece674aa (2026-09-23): an uncommitted draft of the held-nonzero Omega comparison reduced the grammar and its "reduced" fit converged to an objective of 217 against the held fit's 10.8; superseded by the held-versus-all-free comparison above, the only valid check for a nonzero hold; see git history at ece674aa.
- 2026-09-23: the run-bundle example above was captured once from a bundle written to a temporary directory (its manifest hash, size and id were not committed, so the page names their shape, not their values); producer change pending.
