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
| V | 20.86951152 | **20.86951152** | 22.98944943 |
| SIGMA_ADD | 0.05013347 | **0.05013347** | 0.04649601 |
| SIGMA_PROP | 0.11307420 | **0.11307420** | 0.10330664 |
| Omega(ETA_CL) (variance) | 0.07221928 | **0.07221928** | 0.07341121 |
| Omega(ETA_V) (variance) | 0.16889628 | **0.16889628** | 0.16342597 |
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
| Omega(ETA_V) (variance) | 0.16344580 | 0.16342599 |
| CL | 3.81957765 | 3.82032125 |
| V | 22.99538705 | 22.98944831 |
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
- Predictions agree to `0.00e+00` max absolute difference; per-subject `laplace_nll` to `0.0e+00`.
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

## Comparison 4: one interior covariance cell, the variances free (issue #209)

#199's hold names whole effects: a block, or a diagonal sub-block, taken out of the free covariance
together. It cannot hold `Cov(ETA_CL, ETA_V)` at a declared number while `Var(ETA_CL)` and `Var(ETA_V)`
are fit, and neither can `same` or a block-diagonal `structure`, which need a whole group's
cross-covariance to be zero. The cell is a **slice** of the covariance cone, `{Omega SPD : Omega_ij =
c}`, not a choice of coordinates to leave out. Its chart drops the one log-Cholesky coordinate of
`L_ij` and solves it,

```text
L_ij = (c - sum_{k<j} L_ik L_jk) / L_jj
```

so every other coordinate (logged diagonals, every other strict-lower entry) is free, the map from
those coordinates onto the slice is a bijection, and every point of it is positive definite:
no branch, no feasibility check. Several held cells are solved in row-major order. The request is
`{"kind": "covariance_cell", "block": "IIV", "effects": ["ETA_CL", "ETA_V"]}`
(`mantra_model::held::HeldTarget::CovarianceCell`); the held value is the model's own declared
covariance, as for every hold. A held **correlation** is its own target (Comparison 5): at an
arbitrary pair it is no global chart in these coordinates, and between an effect and the first effect of
its group it is.

The population is `generate_cell_fixture.py`'s: 60 subjects, oral one-compartment, three random effects
with `Cov(CL, V) = 0.03` and every other cell zero. `validation/scripts/parameter_holding_cell_evidence.py`
runs every fit through the `mantra` binary. No algorithm is shared between the chart under test and what
it is compared with: the all-free fit has no held cell and no dependent factor entry, so a held fit
placed at the all-free optimum must reproduce it.

<!-- interior-provenance:start -->
These tables are rendered from `reports/interior_cell.json`, run at `65cc49a3f0`.
<!-- interior-provenance:end -->

**Tolerances, declared before the first run** (`TOLERANCES` in the evidence script, held by
`verify_parameter_holding_cell.py`): a converged held fit at the all-free optimum reproduces its
objective to `5e-8` relative and each variance to `1e-3` relative (the first run declared an absolute
`1e-6`, which `rbfgs`'s own all-free control misses by `1.8e-6` inside its stopping rule; the bound was
restated relative after that run, not before); the held cell is the declared number to the
bit in every held fit; no point of the profile lies below the all-free objective by more than `1e-6`;
reversing the declaration order changes the objective by less than `1e-6`. Comparison 5 declares, before its
first run, that a held correlation is the declared one to `1e-12` absolute (the chart holds a ratio, so to
rounding and not to the bit), that a held correlation of zero and a held covariance of zero give objectives within
`1e-8` relative, and holds its optimizer rows to the same `5e-8` and `1e-3` as 4a.

### 4a. Held at the all-free estimate: every optimizer reaches the free fit

<!-- interior-at-optimum:start -->
| Optimizer | all-free control objective | held-cell objective | objective gap | held cell bit-identical |
|---|---:|---:|---:|---|
| `rtr` | 88.601068 | 88.601068 | 2.845e-07 | yes |
| `bfgs` | 88.601068 | 88.601068 | 8.768e-12 | yes |
| `lbfgs` | 88.601068 | 88.601068 | 3.168e-09 | yes |
| `rbfgs` | 88.601068 | 88.601070 | 1.397e-06 | yes |
| `fisher` | 88.601153 (not converged) | 88.601152 (not converged) | *not compared: a side did not converge* | yes |
| `natural-gradient` | 88.601153 (not converged) | 88.601151 (not converged) | *not compared: a side did not converge* | yes |
| `joint-simultaneous` | 96.219614 (not converged) | 95.261156 (not converged) | *not compared: a side did not converge* | yes |
<!-- interior-at-optimum:end -->

`fisher` and `natural-gradient` do not converge inside 300 iterations with or without the hold on this
population, and `joint-simultaneous` optimizes its own joint objective and stops at the budget on both
sides, so those three rows are reported and not compared.

### 4b. The profile along the cell

<!-- interior-profile:start -->
| Held `Cov(ETA_CL, ETA_V)` | objective | above the all-free objective | variances CL / V / KA |
|---:|---:|---:|---|
| -0.02053 | 90.864700 | 2.263632 | 0.10131 / 0.11482 / 0.18659 |
| -0.00553 | 89.215469 | 0.614401 | 0.09357 / 0.10529 / 0.18404 |
| 0.00000 | 88.848029 | 0.246962 | 0.09231 / 0.10371 / 0.18330 |
| 0.00197 | 88.755979 | 0.154911 | 0.09212 / 0.10346 / 0.18307 |
| 0.00947 (**all-free estimate**) | 88.601068 | 0.000000 | 0.09261 / 0.10400 / 0.18236 |
| 0.01697 | 88.747305 | 0.146237 | 0.09494 / 0.10677 / 0.18187 |
| 0.02447 | 89.152999 | 0.551931 | 0.09873 / 0.11133 / 0.18157 |
| 0.03000 (truth) | 89.584183 | 0.983115 | 0.10223 / 0.11554 / 0.18143 |
| 0.03947 | 90.509658 | 1.908591 | 0.10916 / 0.12390 / 0.18130 |
<!-- interior-profile:end -->

The objective has its minimum at the all-free estimate, equal to the all-free objective, and rises on
both sides: the slice lies inside the free space, so no held fit is below it.

### 4c. A held zero cell inside a dense block

<!-- interior-zero:start -->
The all-free fit estimates `Cov(ETA_KA, ETA_CL) = -0.02493`; with that cell held at `0.0` (`0.0` in the fitted model) the objective rises from 88.601068 to 89.531946, a likelihood-ratio statistic of 1.8618 on one degree of freedom.
<!-- interior-zero:end -->

### 4d. The slice does not depend on which entry is solved

<!-- interior-ordering:start -->
Declared `ETA_CL, ETA_V, ETA_KA`: objective 88.60106798; declared `ETA_KA, ETA_V, ETA_CL`: 88.60106770 (gap 2.832e-07); the held cell is `0.009468499675847567` in both.
<!-- interior-ordering:end -->

### 4e. Every population objective

<!-- interior-objectives:start -->
| Objective | all-free fit | held at that fit's cell | objective gap | held cell bit-identical |
|---|---:|---:|---:|---|
| `agq` | 87.963486 | 87.963486 | 1.552e-09 | yes |
| `expected_curvature` | 87.464737 | 87.464737 | 3.109e-09 | yes |
| `first_order` | 170.892503 | 170.892503 | 6.850e-12 | yes |
| `first_order_conditional` | 113.806192 | 113.806192 | 6.310e-12 | yes |
| `iterative_two_stage` | 88.651283 (not converged) | 88.648493 (not converged) | *not compared* | yes |
<!-- interior-objectives:end -->

`iterative_two_stage` stops at its own named `laplace_increase` before its fixed point on both sides, so
its row is reported and not compared; its M-step for a held cell is the constrained maximizer
(`expectation_maximization/held_cell.rs`, below).

### 4f. The uncertainty report

<!-- interior-uncertainty:start -->
| Natural parameter | Estimate (held) | Std. error (held) | Derivation (held) | Std. error (all-free) |
|---|---:|---:|---|---:|
| omega_variance[ETA_CL] | 0.092609 | 0.017226 | `independent` | 0.017427 |
| omega_covariance[ETA_V,ETA_CL] | 0.009468 | **`null`** | **`held_fixed` (declared_value: 0.009468499675847567)** | 0.013590 |
| omega_variance[ETA_V] | 0.104002 | 0.020891 | `independent` | 0.021121 |
| omega_covariance[ETA_KA,ETA_CL] | -0.024930 | 0.018550 | `independent` | 0.018623 |
| omega_covariance[ETA_KA,ETA_V] | 0.002399 | 0.020124 | `independent` | 0.020358 |
| omega_variance[ETA_KA] | 0.182356 | 0.039596 | `independent` | 0.039611 |
<!-- interior-uncertainty:end -->

Only the held cell is `held_fixed`, with no standard error; the variances and every other cell of the
rows keep their derivation and their standard errors.

### 4g. Refused by name

<!-- interior-rejections:start -->
```
# a variance is no interior cell (exit 1)
Error: validation error: held covariance cell names effect ETA_CL twice; its variance is not an interior cell (hold the effect's group to hold a variance)
# the same cell twice (exit 1)
Error: validation error: held-parameter request holds the covariance of ETA_V and ETA_CL more than once
# a cell and a group holding its effects (exit 1)
Error: validation error: held-parameter request holds a covariance cell of block IIV and also a held group containing one of its effects; a held group already fixes every cell of its rows (issue #209)
# an unknown effect (exit 1)
Error: validation error: held covariance cell names ETA_Q, which is not one of block IIV's own effects
# a correlation is no form of a covariance cell (exit 1)
Error: parse <tmp>/a_correlation_is_no_form_of_a_covariance_cell.json Caused by: unknown field `form`, expected `block` or `effects` at line 1 column 169
```
<!-- interior-rejections:end -->

## Comparison 5: a held correlation, a prior over the held unit, a mixture and FREM (issue #325)

**A held correlation.** `{"kind": "correlation_cell", "block": "IIV", "effects": ["ETA_V", "ETA_CL"]}`
(`HeldTarget::CorrelationCell`) holds `Corr(ETA_CL, ETA_V)` at the number the block's declared covariance has,
`Omega_ij / sqrt(Omega_ii Omega_jj)`, while both variances, and the covariance they make, are fit. The correlation
of two rows of the factor is the cosine of the angle between them. Where `j` is the first column of the group,
that cosine is `L_ij` over the length of row `i`, and the entry solves in closed form for every value of the
other coordinates,

```text
L_ij = t sqrt(sum_{l != j, l <= i} L_il^2),    t = rho / sqrt(1 - rho^2)
```

so the chart is the covariance cell's: one dropped coordinate, a dependent entry (its jets one `sqrt` more than
the covariance's), a bijection onto `{Omega SPD : Corr(i, j) = rho}`, no branch. At a later column the same
condition is the quadratic of Comparison 4's earlier note, whose discriminant is negative for some free
coordinates, and the set of rows at a fixed angle to a given row is a cone, which these coordinates do not
parametrize. It takes a permuted factor, which every consumer of this one would have to read as one, so the plan
is compiled with the pair's shared effect first instead (5e2). A correlation beside a covariance cell in
another row is held with it (5e3); in its own row it is refused by name (the correlation's entry reads the whole of
its row, which a cell of that row solves in turn). A pair whose shared effect is already first needs no
reorder, and 4d shows the slice does not depend on the order. The matrix does
not carry the correlation to the bit (it is a ratio of the matrix's own entries); the chart carries it to
rounding, and the uncertainty report's `held_correlation` derivation, on the covariance cell, keeps the standard
error the cell has as a function of the variances.

### 5a. Held at the all-free estimate

<!-- correlation-at-optimum:start -->
| Optimizer | all-free control objective | held-correlation objective | objective gap | held correlation off by |
|---|---:|---:|---:|---:|
| `rtr` | 88.601068 | 88.601068 | 3.814e-07 | 1.388e-17 |
| `bfgs` | 88.601068 | 88.601068 | 1.271e-10 | 1.388e-17 |
| `lbfgs` | 88.601068 | 88.601068 | 2.368e-09 | 1.388e-17 |
| `rbfgs` | 88.601069 | 88.601069 | 5.732e-07 | 1.388e-17 |
| `fisher` | 88.601153 (not converged) | 88.601151 (not converged) | *not compared: a side did not converge* | 1.388e-17 |
| `natural-gradient` | 88.601153 (not converged) | 88.601151 (not converged) | *not compared: a side did not converge* | 1.388e-17 |
| `joint-simultaneous` | 96.190262 (not converged) | 95.590796 (not converged) | *not compared: a side did not converge* | 0.000e+00 |
<!-- correlation-at-optimum:end -->

### 5b. The profile along the correlation

<!-- correlation-profile:start -->
| Held `Corr(ETA_CL, ETA_V)` | objective | above the all-free objective | variances CL / V / KA | `Cov(ETA_CL, ETA_V)` it makes |
|---:|---:|---:|---|---:|
| -0.20352 | 90.998198 | 2.397130 | 0.09681 / 0.10882 / 0.18599 | -0.02089 |
| -0.05352 | 89.195958 | 0.594891 | 0.09280 / 0.10428 / 0.18391 | -0.00526 |
| 0.00000 | 88.848029 | 0.246962 | 0.09231 / 0.10371 / 0.18330 | 0.00000 |
| 0.09648 (**all-free estimate**) | 88.601068 | 0.000000 | 0.09261 / 0.10400 / 0.18236 | 0.00947 |
| 0.24648 | 89.233655 | 0.632588 | 0.09630 / 0.10805 / 0.18116 | 0.02514 |
| 0.25000 (truth) | 89.264604 | 0.663536 | 0.09644 / 0.10820 / 0.18113 | 0.02554 |
| 0.39648 | 91.324812 | 2.723745 | 0.10514 / 0.11783 / 0.18022 | 0.04413 |
<!-- correlation-profile:end -->

The minimum is at the all-free estimate and equals the all-free objective; the objective rises on both sides.
The covariance each point makes moves with the variances, which a held covariance would not allow.

### 5c. Zero through two charts

<!-- correlation-zero:start -->
A held correlation of `0` and a held covariance of `0` are one slice reached through two charts: the objectives are 88.84802928 (correlation chart, the factor entry `t sqrt(sum L_il^2)`) and 88.84802928 (covariance chart, `(c - sum L_ik L_jk) / L_jj`), a gap of 0.000e+00.
<!-- correlation-zero:end -->

### 5d. The uncertainty report

<!-- correlation-uncertainty:start -->
| Natural parameter | Estimate | Std. error | Derivation |
|---|---:|---:|---|
| omega_variance[ETA_CL] | 0.092609 | 0.017362 | `independent` |
| omega_covariance[ETA_V,ETA_CL] | 0.009468 | 0.001312 | **`held_correlation` (declared_correlation: 0.09647909095020604)** |
| omega_variance[ETA_V] | 0.104002 | 0.021059 | `independent` |
| omega_covariance[ETA_KA,ETA_CL] | -0.024930 | 0.018523 | `independent` |
| omega_covariance[ETA_KA,ETA_V] | 0.002399 | 0.020081 | `independent` |
| omega_variance[ETA_KA] | 0.182356 | 0.039592 | `independent` |
<!-- correlation-uncertainty:end -->

Only the held cell carries the new derivation, `held_correlation`, and it keeps a standard error (the delta
method through the held chart): unlike `held_fixed`, the cell's value is estimated, through the two variances.

### 5e. Refused by name

<!-- correlation-rejections:start -->
```
# correlations that share no effect (exit 1)
Error: validation error: held correlations of block IIV do not share an effect: only one effect can be the first of its group, which is what a held correlation's chart needs (issue #325); hold them one effect at a time, or hold the covariances
# a correlation and a covariance cell in one row (exit 1)
Error: validation error: held-parameter request holds a correlation and a covariance cell in one row of block IIV: the correlation's factor entry reads the whole of its row, which the cell solves in turn; hold them in different rows (a different pair of effects), or hold the covariances (issue #325)
# a correlation of an effect with itself (exit 1)
Error: validation error: held covariance cell names effect ETA_CL twice; its variance is not an interior cell (hold the effect's group to hold a variance)
# a correlation beside a held group holding its effects (exit 1)
Error: validation error: held-parameter request holds a covariance cell of block IIV and also a held group containing one of its effects; a held group already fixes every cell of its rows (issue #209)
```
<!-- correlation-rejections:end -->

**A population prior over the unit that holds the cell.** The inverse-Wishart is the same function of the
unit's factor, read on the slice: the fit moves on the free coordinates, so the density is evaluated at the
matrix the held chart makes, in the chart's measure, with its exact gradient, Hessian and metric through the
same factor jets (`mantra-fit`'s `population_prior/inverse_wishart.rs`; a prior's measure is a chart's, never a
Jacobian). The iterative two-stage MAP-EM needs nothing further: its conjugate update is a moment matrix and the
held-cell M-step maximizes over it. A prior-predictive draw over such a unit is refused (the Bartlett draw is of
the whole matrix, which is not on the slice). The comparison: the all-free MAP fit has an optimum the slice
contains once the cell is held at it, so the held MAP fit must reproduce it.

### 5e2. A correlation beside a later column

Neither effect of `Corr(ETA_KA, ETA_V)` is first in its group, so the declared order has no chart for it. The plan
is compiled with `ETA_V` first (`HeldParameters::reorders`, `ExecutableModelPlan::with_held_parameters`): the
pair's shared effect goes to the first free position of its group, which is the first-column closed form above,
the same slice in a different coordinate system, and every index the hold carries is in that order. Held
correlations of one block must share an effect (the one that goes first); a mixture class that overrides the
block's covariance by position, and a FREM block, refuse a reorder by name. The fitted model lists the effects
in the order the fit ran in (its covariance and declared factor go with them; the factor is made from the
declared one by an orthogonal decomposition of its rows, never by re-factoring a product), and
`validate_fit_structure` compares it with the source in the source's order. Held at the all-free estimate, the
reordered fit must reach the all-free objective, and the same optimum as the model that declares `ETA_V` first.

<!-- correlation-later-column:start -->
| Optimizer | all-free control | held, reordered by the plan | held, declared first | gap between the two | held correlation off by |
|---|---:|---:|---:|---:|---:|
| `rtr` | 88.601068 | 88.601068 | 88.601068 | 0.000e+00 | 3.469e-18 |
| `bfgs` | 88.601068 | 88.601068 | 88.601068 | 0.000e+00 | 0.000e+00 |
| `lbfgs` | 88.601068 | 88.601068 | 88.601068 | 0.000e+00 | 0.000e+00 |
| `rbfgs` | 88.601068 | 88.601069 | 88.601069 | 0.000e+00 | 3.469e-18 |
| `fisher` | 88.601153 | 88.601154 (not converged) | 88.601154 | *not compared: a side did not converge* | 0.000e+00 |
| `natural-gradient` | 88.601153 | 88.601154 (not converged) | 88.601154 | *not compared: a side did not converge* | 3.469e-18 |
| `joint-simultaneous` | 88.607547 (control short of the free optimum) | 88.606114 | 88.606114 | 0.000e+00 | 3.469e-18 |
<!-- correlation-later-column:end -->

The reorder's own property, that the plan's order is the fit of the model that declares `ETA_V` first, is asserted on
every row that converged on both sides (the last two numeric columns; `joint-simultaneous` included, to the bit).
The comparison with the all-free control is asserted only where that control itself reached the all-free optimum:
`joint-simultaneous`'s own stopping rule leaves its control `5.4e-3` above the objective every other optimizer
reaches (`88.6075` against `88.6011`) and its held fits `5.0e-3` above, so that row says nothing about the held
fit and is not compared to the control. This rule was written after the first run showed the row, not before it;
the tolerance (`5e-8`) was not changed.

#### 5e3. A correlation beside a covariance cell in another row

The factor's entries are solved in row-major order: a correlation reads the whole of its own row, a covariance
cell the entries to its left in its row and the rows above, so the two conflict only in one row. `Corr(CL, V)`
is row 1 of the factor and `Cov(KA, V)` row 2, so both are held at once, a chart of four coordinates for the
six of the dense block. Held at the all-free estimates, the fit must reach the all-free objective with the
correlation and the cell where the estimates were. (The crate tests: the chart a bijection onto the slice for
each of three row layouts, with exact derivatives against differences, `held_correlation_cell.rs`; the plan at
200 random coordinates, `held_covariance_cell_plan.rs`; the closure's gradient and Hessian,
`held_covariance_cell_gradient.rs`.)

<!-- correlation-with-cell:start -->
| Optimizer | all-free control | both held | objective gap | correlation off by | cell off by |
|---|---:|---:|---:|---:|---:|
| `rtr` | 88.601068 | 88.601068 | 5.355e-07 | 0.000e+00 | 0.000e+00 |
| `bfgs` | 88.601068 | 88.601068 | 2.143e-10 | 0.000e+00 | 0.000e+00 |
| `lbfgs` | 88.601068 | 88.601068 | 4.837e-10 | 0.000e+00 | 0.000e+00 |
| `rbfgs` | 88.601068 | 88.601068 | 4.740e-08 | 1.388e-17 | 0.000e+00 |
| `fisher` | 88.601153 | 88.601152 (not converged) | *not compared* | 1.388e-17 | 0.000e+00 |
| `natural-gradient` | 88.601153 | 88.601152 (not converged) | *not compared* | 0.000e+00 | 0.000e+00 |
| `joint-simultaneous` | 93.328920 | 88.606061 | *not compared* | 1.388e-17 | 0.000e+00 |
<!-- correlation-with-cell:end -->

### 5f. Held at the all-free MAP optimum

<!-- prior-at-optimum:start -->
| Optimizer | free MAP control objective | held-cell MAP objective | objective gap | held cell bit-identical |
|---|---:|---:|---:|---|
| `rtr` | 75.400373 | 75.400373 | 3.905e-09 | yes |
| `bfgs` | 75.400373 | 75.400373 | 7.286e-11 | yes |
| `lbfgs` | 75.400373 | 75.400373 | 2.929e-10 | yes |
| `rbfgs` | 75.400376 | 75.400374 | 2.647e-06 | yes |
<!-- prior-at-optimum:end -->

**A held cell on a mixture and on a FREM plan** is evidenced by the crate tests that follow, since the study's
population has neither:

- `crates/mantra-fit/tests/population_mixture_held_cell.rs`: the exact class-marginalized Laplace gradient over the
  held chart against central differences of the objective, for covariance cells and correlations; a held cell
  at the all-free mixture optimum reproduces its objective on the default optimizer, the cell untouched.
- `crates/mantra-fit/tests/frem_fit.rs` (`a_held_response_cell_keeps_the_exact_joint_likelihood_and_the_free_optimum`):
  on a FREM plan the held fit's objective is `mantra-reference`'s dense elimination of the stacked `(y, z_O)`
  vector at the fitted point, and at the all-free optimum it equals that fit's objective. This test found a
  defect: the moving basis' dependent entry did not extend over the FREM covariate coordinates and panicked
  (`with_extra_coordinates`); it is fixed.
- `crates/mantra-information/tests/held_covariance_cell_gradient.rs`: the single-level Laplace gradient and Hessian
  over the held chart against differences, for covariance cells and correlations.

**The PharmPy adapter** maps a held covariance cell, a held group and their inverses to `Parameter(fix=True)` on
the matching covariance parameters (`adapters/pharmpy`, `tests/test_roundtrip.py`); a held correlation has no
PharmPy parameter, which fixes covariances.

### What is checked outside this page

- `crates/mantra-manifolds/tests/held_covariance_cell.rs`: the bijection onto the slice, the 2x2 closed
  form `L_10 = c / exp(theta_00)`, the held number to the bit, and the natural Jacobian and Hessian
  against central differences of the chart for one and two held cells.
- `crates/mantra-fit/src/expectation_maximization/held_cell.rs`: the EM M-step has no closed form for a
  held cell; it is the constrained maximizer of `ln|Omega| + tr(Omega^-1 M)`, checked against its
  Lagrange stationarity condition, `K - K M K` zero outside the held cell (`K = Omega^-1`), which the
  solver does not use.
- `crates/mantra-fit/src/tests/held.rs`: every marginal optimizer holds a cell at the free optimum.
- `crates/mantra-manifolds/tests/held_correlation_cell.rs` and `held_covariance_cell_plan.rs`: the correlation's
  bijection onto its slice, its 2x2 closed form, its natural Jacobian and Hessian against central differences, and
  every refusal; `held_cell.rs`: the correlation-constrained M-step's gradient is parallel to the constraint's own.
- The occasion fitter reads `--held-request` since issue #325 (`crates/mantra-fit/src/occasion_fit.rs` tests:
  a held structural parameter, residual scale, Pi group and Rho group, each held at the all-free estimate,
  reproduce the all-free objective with the number untouched; `crates/mantra-cli/tests/fit_structured_cli.rs`:
  the CLI, with a held parameter, covariance cell and correlation, each with its uncertainty report tagged).
  The parameter-uncertainty report of a held occasion fit (`crates/mantra-fit/src/occasion_uncertainty.rs`
  tests) is the all-free field without the held coordinate: its metric the principal sub-matrix, its natural rows
  the free field's with the held column dropped and the held row zero, a held cell's rows against central
  differences of the recompiled plan, and draws never moving a held number.
- The group, group-chain and group-with-occasion fitters read `--held-request` too (issue #325): each closure's
  gradient over the free theta against central differences of its own objective with a parameter, the first of
  two residual scales, the subject-level Omega group, a cell, a correlation and (group-with-occasion) a Pi group
  held (`group_population_closure.rs`, `group_chain_population_closure.rs`,
  `group_occasion_population_closure.rs` tests; the first-of-two-scales case fails without
  `restrict_to_free_residuals`), each held fit reaching the free optimum with the number untouched
  (`crates/mantra-fit/tests/group_held.rs`), each report the free field without the held coordinate
  (`group_uncertainty.rs`, `group_occasion_uncertainty.rs`, `tests/group_chain_uncertainty.rs`), and the CLI and
  a pipeline stage (`fit_structured_cli.rs`).
- A group tier's own `Sigma_group` is held as Pi is (issue #325): the group closure's gradient over the free theta
  against central differences with a cell, a correlation and a group of the tier held
  (`group_population_closure.rs`), a cell on one tier with a group on the other on the chain
  (`group_chain_population_closure.rs`, whose second tier's offset is read past the first's held cell) and a cell
  on the group-with-occasion closure; the tier's chart (`covariance_chart_tiers.rs`: the cell the declared number
  to the bit, a held group leaving a one-coordinate tier), the fit with the tier's whole variance held reaching
  the free optimum with the number untouched (`group_held.rs`), and the CLI on each of the group,
  group-with-occasion and group-chain fitters holding a cell, a correlation and a group with the entry tagged and
  the held cell or variance unmoved (`a_group_tier_fit_holds_a_cell_a_correlation_and_a_group_and_reports_them`).
- An occasion- or period-level (Pi, Rho) interior cell and a Pi correlation are held on the Omega cell's chart
  (issue #325): the occasion closure's gradient over the free theta against central differences with a Pi cell,
  a Rho cell and a Pi correlation held (`occasion_population_closure.rs`) and with a Pi cell and correlation on
  the group-with-occasion closure; the occasion fit with a Pi cell and a Rho cell, each held at a number off the
  free optimum, converging with the number untouched, an objective above the free optimum's and a gradient of
  the all-free closure along the slice's tangents (central differences of the chart) at the fit's tolerance
  (`occasion_fit.rs`); the report's natural Jacobian over the free coordinates against central differences, the
  cell tagged `held_fixed` (a correlation `held_correlation`) and only it (`occasion_uncertainty.rs`, and the
  period tier in `occasion_fit.rs`); an inverse-Wishart over a Pi unit holding a cell (`population_prior/tests.rs`);
  the first-order fit and the CLI (`fit_structured_cli.rs`). The unheld `for_pi`/`for_rho` chart is now on the
  factor the plan carries, where it had re-factored the block's matrix: a block of two effects or more moved on its
  chart has a declared factor that is not the Cholesky factor of its product to the bit, which the latent
  elimination refuses by name.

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

An interior (single off-diagonal) covariance-cell hold is its own target since issue #209 (Comparison 4
above), with its own rejections; `crates/mantra-model/src/held.rs` tests
(`rejects_nonzero_cross_covariance_to_a_free_effect`, `rejects_a_group_conflicting_with_same`) cover the
group covariance-shape and `same`-conflict rejections this README doesn't re-derive from the CLI. Every `OptimizerKind`, including `joint-simultaneous`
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
python3 validation/parameter_holding/generate_cell_fixture.py .
python3 validation/scripts/parameter_holding_cell_evidence.py .
python3 validation/scripts/render_parameter_holding.py .
python3 validation/scripts/verify_parameter_holding_cell.py .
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
follow-up (extending the exact closure to the held-zero case) rather than a silent gap. One interior
covariance cell (issue #209, Comparison 4) is held through the single-level fitters, both Laplace
objectives' variants, the adaptive Gauss-Hermite and expected-curvature objectives, the first-order laws, the
iterative two-stage M-step and the uncertainty report. Since issue #325 a held correlation (Comparison 5, beside
a later column by reordering the block's effects), a prior over the held unit, Pi and Rho cells and the
occasion, group, group-chain and group-with-occasion fitters read a hold too, a group tier's `Sigma_group`
included; a held correlation beside a covariance cell in its own row and held correlations that share no effect
are refused by name.

## History

- 2026-11-10 (issue #325): Pi and Rho cells and a held correlation beside a later column. The latter is held in
  the order that puts the pair's shared effect first (5e2); the first-column refusal it replaces is now "share no
  effect". Crate and CLI tests carry the Pi and Rho cells (listed above); 5e2 ran on demand on a clean tree
  (`8dc28378`). Its first run failed the control comparison on `joint-simultaneous`, whose all-free control stops
  `5.4e-3` above the objective every other optimizer reaches; the comparison with the control is now asserted
  only where the control reached the all-free optimum, and the reorder's own property (equal to the declared-first
  fit) on every converged row, the tolerance unchanged.
- 2026-11-10 (issue #325): a group tier's own `Sigma_group` is held as Pi is, a group, a cell or a correlation
  (listed above). This corrected a defect of the Pi and Rho cells above: the information an uninformed covariance
  coordinate takes (`covariance_random_effect_information`) had one entry per cell of the whole triangle, which
  lines up with the coordinates only where no cell is held; it is now read off the chart's own derivatives where a
  cell is held. Group closures now also use the factor the plan carries for the tier (as Pi's do), never a
  re-factoring of its matrix.

- 2026-11-10 (issue #209): the objective tolerance of Comparison 4 was restated from an absolute `1e-6` to `5e-8`
  relative after the first run, which `rbfgs` missed by `1e-6` on the control as well; every other optimizer
  was inside both.
- 2026-11-10 (issue #209): Comparison 4, one interior covariance cell with the variances free. The held-cell
  chart, the grammar target, the closures, the reports, the first-order laws and the EM M-step landed
  together; the study above is its evidence.
- Before ece674aa (2026-09-23): an uncommitted draft of the held-nonzero Omega comparison reduced the grammar and its "reduced" fit converged to an objective of 217 against the held fit's 10.8; superseded by the held-versus-all-free comparison above, the only valid check for a nonzero hold; see git history at ece674aa.
- 2026-09-23: the run-bundle example above was written from a bundle in a temporary directory; its manifest hash, size and id were not committed, so the page names their shape, not their values; see git history at ece674aa.
