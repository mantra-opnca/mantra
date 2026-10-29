# Random-effect transforms: SHASH, Box-Cox, heavy-tail, and Tukey g-and-h

This directory documents the validation evidence for **GitHub Issue #110**: declaring a
skew/kurtosis-shaping transform on a random effect (`ScientificModel.random_effect_transforms`)
and fitting it jointly with the rest of the model, rather than diagnosing shape only post-hoc
(issue #80).

---

## 1. Executive summary

> **Update (issue #190 RQ3): `heavy_tail` has been removed; `compile()` rejects it with an
> explanation.**
> - Its slope at `z = 0` is `0` for every `nu > 0`, which makes the prior mode a stationary point
>   of every subject's conditional-mode search, whatever the data.
> - It could not fit data generated from its own family.
>
> Evidence is in [`heavy_tail_inner/README.md`](heavy_tail_inner/README.md). The `heavy_tail` rows
> below are kept as a record of what was measured while it existed; the study now fits four kinds.

Five transform kinds were implemented (`docs/model-ir.md` has the full grammar reference):

| `kind` | Formula (`z` = raw latent, still `N(0, Omega)`) | Primary source |
|---|---|---|
| `shash` | `mu + sigma*sinh((asinh(z)+epsilon)/delta)` | Jones & Pewsey (2009) |
| `box_cox` | `(exp(lambda*z)-1)/lambda` | Petersson et al. (2009) Eq. 2, `refs/petersson2009.pdf` |
| `heavy_tail` (**removed**, #190 RQ3) | `z*abs(z)^nu` | Petersson et al. (2009) Eq. 3 ("HTT"), `refs/petersson2009.pdf` |
| `heavy_tail_t_dist` | Cornish-Fisher polynomial, `z*(1 + (z^2+1)/(4*df) + ...)` | Abramowitz & Stegun (1964/1975) identity 26.7.5, confirmed via Shaw, Luu & Brickman (2009) Eq. 36 |
| `tukey_gh` | `s*((exp(g*z)-1)/g)*exp(h*z^2/2)` | Tukey g-and-h family; Wang et al. (2021), `refs/Wang_2021_TukeyGH.pdf` |

How each kind is built:
- **`shash`** desugars into pure composition of pre-existing grammar primitives, with no new
  derivative code.
- **`box_cox`** needed a new `Expression` primitive, for numerical-stability reasons documented in
  `docs/model-ir.md` and on `Expression::BoxCox`.
- **`heavy_tail_t_dist` and `tukey_gh`** compose entirely from existing primitives; `tukey_gh`
  reuses `Expression::BoxCox` directly as a sub-expression.
- **`heavy_tail`** had its own floored primitive, which was removed along with the kind.

**Two attribution corrections happened while building this evidence, both worth recording
explicitly rather than only fixing silently:** an early draft attributed `heavy_tail_t_dist` to
Petersson et al. (2009) by inference from Pharmpy's implementation sharing that paper's
institutional lineage; the primary paper (read directly, not just cited from memory) describes
exactly three transformations and none of them is this polynomial. A second draft then
misremembered Petersson's own heavy-tail formula itself as a different (Cornish-Fisher-based)
construction before the primary paper was re-checked. Both were caught and corrected; see the
commit history and the doc comments on `RandomEffectTransform::HeavyTail`/`HeavyTailTDist` for the
corrected, verified attributions.

---

## 2. Independent oracle verification (numeric, the four supported transforms)

`cargo run --example random_effect_transforms_grid -p mantra-model` evaluates the production
`evaluate_random_effect_transform_value` across a grid of `(transform, shape parameters, z)`, chosen to include points straddling `box_cox`'s stable-switch boundary
(`BOX_COX_SWITCH = 1e-2` on `lambda*z`) from both signs.
`validation/scripts/verify_random_effect_transforms_oracle.py` independently re-derives the four
formulas in plain Python (not a translation of the Rust code) and cross-checks:

<!-- oracle-rows:start -->
Over the grid's 208 rows:

| Transform | Max \|oracle − production\| |
|---|---|
| `shash` | `1.8e-15` |
| `box_cox` | `1.1e-12` |
| `heavy_tail_t_dist` | `0.0` |
| `tukey_gh` | `1.8e-15` |
<!-- oracle-rows:end -->

All four are at or below double-precision noise.

The script also runs three further checks:
<!-- oracle-checks:start -->
- **Identity checks:** `shash` at `epsilon=0, delta=1`, `box_cox` at `lambda=0`, and `tukey_gh` at
  `g=0, h=0` each reduce to `z` to within `2.2e-16`.
- **Continuity:** `box_cox`'s derivative is continuous across its switch boundary. The
  central-difference probe's max adjacent difference is `1.0e-2` over a `10x` span in `lambda`,
  i.e. smooth, not a discontinuity.
- **Admissibility bounds (issue #190):** every bound `compile()` enforces on a shape parameter is
  tight (4 of them probed). The transform is increasing just above the bound and not
  just below it (e.g. `df` 0.26/0.24, `h` 0/-0.01).
<!-- oracle-checks:end -->

Panel 1 of the dashboard below plots one representative parameter setting per transform's forward
map across `z in [-3, 3]`; panel 2 plots this oracle comparison.

---

## 3. Truth-recovery study, three scenarios (numeric + visual)

Deliberately **not** part of `just validation` (~5-6 minute budget) — the `mantra fit` calls
dominate this study's ~1-minute runtime and are inherently more variable than the deterministic
grid/oracle checks above. Run manually:

```sh
python3 validation/scripts/generate_random_effect_transforms_truth_recovery.py .
python3 validation/scripts/verify_random_effect_transforms_truth_recovery.py .
just validation-random-effect-transforms   # equivalent, one command
```

**Design**: 150 simulated subjects, one-compartment oral PK, single dose + 8 observations each,
three scenarios — all generated through `shash` (Jones & Pewsey 2009) alone, isolating one shape
axis at a time by choice of `(epsilon, delta)` rather than switching generating families per
scenario:

| Scenario | Generator | Axis isolated | Declared-fit kinds tried (cross-family unless noted) |
|---|---|---|---|
| `shash_skew_and_kurtosis` | `epsilon=0.4, delta=0.7` | both — the exact issue #80/#110 motivating case | `shash` (matching family), `tukey_g_h` |
| `shash_kurtosis_only` | `epsilon=0.0, delta=0.2` | tail-weight only, no skew | `heavy_tail_t_dist` (`heavy_tail` until #190 RQ3 removed it) |
| `shash_skew_only` | `epsilon=0.5, delta=1.0` | skew only, no tail-weight change | `box_cox` |

Each declared-fit model starts its shape parameter(s) away from the exact Gaussian identity and is
compared against an identity variant (no transform declared) fit on the *same* simulated data —
the "what issue #80 diagnoses" baseline.

### 3.1 The core claim: does the declared transform actually absorb the shape?

<!-- gaussianity:start -->
| Scenario | Identity: rejects Gaussianity? | Declared kind(s): rejects Gaussianity? |
|---|---|---|
| `shash_skew_and_kurtosis` | **yes**, `p = 1.02e-5` | `shash`: **no**, `p = 0.63` · `tukey_g_h`: **no**, `p = 0.94` |
| `shash_kurtosis_only` | **yes**, `p = 1.25e-3` | `heavy_tail_t_dist`: **no**, `p = 0.49` |
| `shash_skew_only` | **yes**, `p = 1.34e-2` | `box_cox`: **no**, `p = 0.54` |
<!-- gaussianity:end -->

The removed `heavy_tail` kind is not in the table: its fit could not produce a diagnostics report (§3.3).

<!-- gaussianity-count:start -->
This is the decisive result, holding across every scenario and every one of the 4 declared-fit kinds that produced a report:
<!-- gaussianity-count:end -->
fitting the identity model reproduces the exact motivating problem
(skewed/heavy-tailed EBEs that fail the Gaussian assumption); fitting a declared-transform model on
the *same* data leaves raw EBEs that look ordinary-Gaussian, because the shape was captured by the
fitted shape parameter(s) instead of leaking into the reported etas — including *cross-family*
(`tukey_g_h`, `box_cox`, `heavy_tail_t_dist` fit against a `shash`-generated dataset), not just when
the declared kind matches the generator. Panel 3 of the dashboard plots every row of this table
against the `p=0.05` rejection threshold.

### 3.2 CL recovery, and the identifiability caveat that generalizes across all four kinds

Every scenario shares the same true `CL=4.0`, `V=20.0`, `Ka=1.2`; `V`/`Ka`/the tail-weight-only
shape parameter (`delta`) recover well throughout (not tabulated here — see
`reports/truth_recovery_summary.json` for the full per-scenario parameter dump). `CL` itself is a
different story:

<!-- cl-recovery:start -->
| Scenario / kind | `CL` fitted | Relative error vs `CL = 4` | Relative error vs generator median CL |
|---|---|---|---|
| `skew_and_kurtosis` / `shash` | 2.78 | -30.6% | - |
| `skew_and_kurtosis` / `shash`, **median CL** (`CL*exp(sinh(epsilon/delta))`) | 6.94 | - | **-5.1%** (truth 7.31) |
| `skew_and_kurtosis` / `tukey_g_h` | 6.84 | +70.9% | **-6.5%** (truth 7.31) |
| `kurtosis_only` / `heavy_tail_t_dist` | 3.76 | -5.9% | -5.9% (truth 4.00) |
| `skew_only` / `box_cox` | 6.85 | +71.1% | **+1.6%** (truth 6.74) |
<!-- cl-recovery:end -->

<!-- median-prose:start -->
Every generator here is `shash`, whose median shift is `sinh(epsilon/delta)`, so the population's
median CL is `4·exp(sinh(epsilon/delta))` (7.31, 4.00, 6.74 for the three scenarios), not `CL = 4`.
A fitted `shash` model reports that median through `CL*exp(sinh(epsilon/delta))` (its identifiable
combination; `CL` and `epsilon` individually trade off along a ridge, hence `CL`'s `-30.6%`). The
other three kinds satisfy `T(0) = 0` and are monotone at their fitted shapes, so the median of
`CL_i = CL·exp(T(z))` is `CL` itself: their fitted `CL` *is* their median-CL estimate and should be
compared with the generator's median, not with `4`. Read that way (last column), the large
`tukey_g_h`/`box_cox` "errors" are the cross-family fit placing the median where the
skewed generator put it (`-6.5%`, `+1.6%`).
<!-- median-prose:end -->

(The removed `heavy_tail` fit was the outlier.) This comparison was derived while resolving issue
#190 and is computed here from `reports/truth_recovery_summary.json`; the verify script asserts the
`shash` median-CL check only.

**Issue #190 (resolved for this study): the default `rtr` stall was the metric, not the
likelihood.** An earlier version of this study fit every declared model with `--optimizer lbfgs`,
because `rtr` stalled on all five kinds then declared (CL frozen, shape parameters drifting to
implausible values; the figures are in [`metric_degeneracy/README.md`](metric_degeneracy/README.md), §3). The cause: every
Fisher-metric optimizer (`rtr`, `rbfgs`, `natural-gradient`, `fisher`) built its fixed-effect metric
block from the expected FIM at eta = 0, where every declared transform's shape parameters are
invisible (an exactly zero row for `box_cox`/`heavy_tail`/`heavy_tail_t_dist`/`tukey_gh`, exact
collinearity with `CL` for `shash`). Issue #190's decision gate made `--fixed-effect-metric auto`
the default (identical to the eta=0 block on every model whose eta=0 block has full rank); the
fits above now use the default `rtr`, which converges on every kind to the same optimum `lbfgs`
reaches ([`metric_degeneracy/README.md`](metric_degeneracy/README.md), §6.3) — so `shash`'s old gap between `rtr` and `lbfgs` was `rtr`
stalling, not two optima on a ridge. The `heavy_tail` fit had a second, separate
difficulty:
- It was path-sensitive: the `real`-domain `nu` fit stopped unconverged at one objective and the
  `greater_than` fit "converged" at another.
- Subjects failed outright during intermediate evaluations.

Issue #190's RQ3 traced this to the transform itself and removed the kind (§3.3). Full evidence:
[`metric_degeneracy/README.md`](metric_degeneracy/README.md).

**Issue #190 RQ4: shape-parameter domains.** Every shape parameter's declared domain must now lie
inside the set on which its transform is monotone in `z` (`docs/model-ir.md`), so the declared
models above use `h` `nonnegative` and `df` `greater_than 0.25` (was: `h` `real`, `df`
`positive`).

<!-- rq4-df:start -->
With that domain the `heavy_tail_t_dist` fit returns `df = 4.13`.
<!-- rq4-df:end -->

`h` shows why the chart matters and not only the admissible set: on a log chart (`h` `positive`) the
coordinate of `h = 0` is at minus infinity and its gradient, `h · ∂f/∂h`, vanishes with `h`, so a fit can
report convergence short of the interior optimum.

<!-- rq4-h:start -->
On the
`nonnegative` square chart (`h = theta^2`, `h = 0` at a finite coordinate) the fit returns to
the interior optimum `h = 0.0751`, objective `-628.07`.
<!-- rq4-h:end -->

**Open question, deliberately not resolved here**: whether these ridges are driven by the
population size (`N=150`) or by the within-subject sampling richness (a single dose, 8
timepoints/subject) is not disentangled by this study — that needs a proper design/power
investigation (independently varying `N` and per-subject richness) beyond what this study attempts.
A first, partial check *was* run for the `skew_and_kurtosis` scenario: as a sanity
precondition, the post-hoc issue #80 diagnostic fit directly against the identity model's EBEs
<!-- posthoc:start -->
*also* recovers `epsilon≈0.41` (truth `0.4`)
<!-- posthoc:end --> — close to truth — confirming the shape signal is
clearly detectable in the data before the harder question of joint-fit recovery is worth
investigating further. A larger population (`N=400`) was tried but the
`mantra fit` runtime did not scale as expected and the attempt was abandoned rather than left to
run indefinitely; that is itself worth further investigation but out of this study's scope. The
`kurtosis_only` scenario's generating `delta=0.2` was also tuned empirically (milder values of `delta` were tried
first and found too mild a pure-kurtosis shift to reliably trip the #80
diagnostic at `N=150`) — a real, disclosed finding that excess kurtosis is inherently harder to
detect than skewness at a given sample size, not a bug in either the generator or the diagnostic.

Panel 4 of the dashboard plots the `CL`/median-CL rows above as relative error (comparable across
every scenario since the true `CL` is identical throughout), not raw truth-vs-fitted values.

### 3.3 A second, separate finding: `mantra diagnostics` needed `--capture-failures` too

Building this study surfaced a gap distinct from the optimizer question above: `mantra diagnostics`
had no `--capture-failures` flag at all, unlike `fit`/`simulate`/`evaluate-population`, even though
the underlying `RuntimePolicy.capture_subject_failures` already existed and `diagnostics` already
threads a `RuntimePolicy` through to `evaluate_population`. Fixed directly in
`crates/mantra-cli/src/main.rs` (occasion-level diagnostics explicitly rejects the flag for now — no
`OccasionPopulationSettings` equivalent exists yet — rather than silently ignoring it).

With the flag added, the (since removed) `heavy_tail` fit's `kurtosis_only` fitted model still
could not produce a diagnostics report:
- A **fresh** per-subject Laplace solve failed for some subjects at that fitted point (History).
  `diagnostics` performs this solve independently of `fit`'s own warm-started conditional modes.
- `compute_population_diagnostics` correctly refused to produce a report with those subjects
  silently missing.
- The truth-recovery script disclosed this as `diagnostics_unavailable` rather than skipping it.

Issue #190's RQ3 spike ([`heavy_tail_inner/README.md`](heavy_tail_inner/README.md)) resolved
what this was. There were two parts:
1. **The default damped-Newton inner optimizer.** It stalled on this dataset for every transform
   including the identity, where Fisher scoring converged every subject. The cause turned out not to be
   the raw ω² but a persistent Levenberg-Marquardt damping ratchet after an indefinite
   cold-start Hessian ([`damped_newton_high_omega_spike/README.md`](../damped_newton_high_omega_spike/README.md)); it was fixed in #190 and the
   fresh-solve failures at these fitted points are now 0 under the default optimizer
   ([`heavy_tail_inner/README.md`](heavy_tail_inner/README.md), §8). The
   regenerated study reports carry the change (the per-fit unconverged-mode warnings are gone).
2. **`heavy_tail` itself.** Its slope vanishes at `z = 0` for every `nu > 0`, which makes the
   prior mode a stationary point of every subject's mode search. For `nu >= 1` that point is
   accepted silently.

The second part led to `heavy_tail`'s removal. The script's `diagnostics_unavailable` handling
remains for any declared kind that hits the first.

<!-- identity-stop:start -->
The `shash_kurtosis_only` identity fit now stops unconverged at gradient norm `3.1e-5` (objective `-208.24`).
<!-- identity-stop:end -->

---

## 4. Dashboard

![Random-Effect Transforms Dashboard](assets/random-effect-transforms-dashboard.png)

Regenerate with `python3 validation/scripts/plot_random_effect_transforms.py .` (part of `just
validation`; panels 3-4 render a placeholder until `just validation-random-effect-transforms` has
been run at least once to produce `reports/truth_recovery_summary.json`). Panels 3-4 span all
three scenarios and every declared-fit kind (§3.1-3.2).

---

## 5. Execution status

- **Grammar substrate, desugaring, masking generalization** (`shash`, transform-masked-to-zero
  for `iov_lumped`): landed, `crates/mantra-model/src/lib.rs`, with unit tests.
- **`box_cox` primitive, `heavy_tail_t_dist`/`tukey_gh` composition**: landed (the `heavy_tail`
  primitive landed too and was removed by issue #190 RQ3), same
  file, closed-form unit tests plus the cross-check test comparing the
  `Expression`-graph desugaring against the independent `evaluate_random_effect_transform_value`
  reporting path.
- **Diagnostics/CLI surfacing** (`SubjectDiagnostic.transformed_etas`, `mantra inspect-model`):
  landed, `crates/mantra-engine/src/diagnostics.rs`, `crates/mantra-cli/src/main.rs`.
- **Independent oracle verification** (this document, §2): landed, part of `just validation`.
- **Truth-recovery study, all three scenarios / four declared-fit kinds** (this document, §3):
  landed as a separate, on-demand `just validation-random-effect-transforms` (not part of `just
  validation`'s time budget).
- **`mantra diagnostics --capture-failures`** (this document, §3.3): landed,
  `crates/mantra-cli/src/main.rs` — a gap found and closed while building the truth-recovery study,
  independent of issue #110's grammar/compiler scope but needed to complete this evidence.
- **Transforms on an occasion-level kappa** (issue #191): landed; `compile()` accepts them,
  the occasion fitter (`mantra fit` on an occasion-level plan) honours `--fixed-effect-metric`, and `kappa_shape`/`transformed_kappa` diagnostics
  exist. Evidence, including a truth-recovery study and one open convergence finding for `shash`,
  is in [`kappa/README.md`](kappa/README.md).
- **Not yet done**: a `mantra-reference` clean-room Rust oracle (the plan's original design
  called for one; given `evaluate_random_effect_transform_value` is already an independent
  implementation cross-checked against the `Expression`-graph desugaring in Rust, and the Python
  oracle above is a second, cross-language independent implementation, a third Rust
  reimplementation was judged not to add proportionate evidence for this issue's scope — revisit
  if a future defect suggests otherwise). An identifiable-combination correction analogous to
  `shash`'s median-CL check (§3.2) for `tukey_g_h`/`box_cox` has not been derived.
  `--capture-failures` support for occasion-level diagnostics (§3.3) remains unimplemented.

## History

- f2e41ad6 (2026-09-18, issue #110): the first truth-recovery study fit every declared model with
  `--optimizer lbfgs`, because the default `rtr` stalled on all five kinds then declared (CL frozen;
  `heavy_tail`'s `nu` drifting to `3.02`, `heavy_tail_t_dist`'s `df` to `0.28`); the `heavy_tail`
  fit's median-CL error was `+13.8%`, the outlier. Superseded by 6264ff64, which made the fixed-effect
  metric `auto` and refit the study with the default `rtr`; see git history at 6264ff64.
- f2e41ad6 (2026-09-18, issue #110): with `--capture-failures` added to `mantra diagnostics`, the
  `heavy_tail` fit's `kurtosis_only` fitted model still could not produce a diagnostics report: a
  fresh per-subject Laplace solve failed for 14 of 150 subjects at that fitted point, and for 9 and
  10 at two earlier fitted points (the `real`-domain `rtr` point and the `lbfgs` point). Superseded by
  a9dbb1ca, which removed `heavy_tail`, and by the damped-Newton fix of 52a0b20b (section 3.3); see git
  history at a9dbb1ca.
- a9dbb1ca (2026-09-18, issue #190): the `heavy_tail` fit was path-sensitive (the `real`-domain `nu` fit
  stopped unconverged at `-224.37`, the `greater_than` fit "converged" at `-218.81`); superseded by the
  removal of the kind (section 3.3).
- 01920a24 (2026-09-18, issue #190): with `h` `positive` (a log chart), `rtr` reported convergence with `h`
  at the vanishing end of the coordinate while the objective was still decreasing toward the interior;
  superseded by the `nonnegative` square chart; see git history at 01920a24.
