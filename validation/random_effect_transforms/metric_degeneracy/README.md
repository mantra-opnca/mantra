# Issue #190: the eta=0 fixed-effect metric is blind to random-effect transform shape parameters

On-demand research spike (not part of `just validation`):

```sh
just transform-metric-spike
```

runs `crates/mantra-fit/examples/transform_metric_degeneracy_spike.rs` and writes the current
tree's grid to `reports/transform_metric_degeneracy_spike_issue278.json`. The report the spike was
decided on is `reports/transform_metric_degeneracy_spike_6264ff64.json` (the run of 2026-09-18, at
the revision in its name); it is history and is not regenerated. Every measured number below is
rendered from those two reports and `reports/sufficient_decrease_grid.json` by
`validation/scripts/render_random_effect_transforms.py`.

Sections 1 to 5 are the record of the spike as it was run on 2026-09-18, and of the decisions taken
on it. The tree has moved since: `heavy_tail` was removed, the shape-parameter domains changed
(§5, RQ3 and RQ4), and issue #278 put the metric ridge in chart units and refuses an `eta-zero`
block that is exactly blind to a `real`-domain parameter. **§6 is the same grid on the current
tree** (`reports/transform_metric_degeneracy_spike_issue278.json`), and is where to read what a
fit does today.

---

## 1. Mechanism (diagnosed before any fit was run)

Every Fisher-metric optimizer — `rtr`, `rbfgs` (`crate::rbfgs::assemble_metric`), and
`natural-gradient`/`fisher` (`run_descent` closures in `crates/mantra-fit/src/lib.rs`) — builds its
fixed-effect metric block from `expected_fim_eta_zero`: `Jᵀ W J` of the predictions with respect to
the fixed coordinates, evaluated at **eta = 0**. A declared `random_effect_transforms` entry acts
only on the random effect, and at `z = 0`:

| kind | `T(0)` | consequence for the eta=0 FIM |
|---|---|---|
| `box_cox`, `heavy_tail`, `heavy_tail_t_dist`, `tukey_gh` | `0` for every shape value | shape rows/columns are **exactly zero** |
| `shash` | `mu + sigma*sinh(epsilon/delta)` | shape parameters only shift the eta=0 typical value, **exactly collinear with `log_CL`** |

`assemble_metric` then ridge-regularizes with `metric_ridge * max(|G_ii|, 1)` = `1e-6` (as it did
when this was written; the floor is in chart units since issue #278, see §6), so `G⁻¹` is
~`1e6` along each shape direction. The Riemannian gradient `G⁻¹∇f` is therefore dominated by the
shape coordinates, a trust-region step of `G`-norm `Δ` is ~`1e3·Δ` in coordinate units along them,
and RTR's curvature-disagreement ratio `χ = ⟨g, H g⟩ / ⟨g, G g⟩` sits at or above
`CURVATURE_DISAGREEMENT_CEILING = 1e6` — so the Cauchy-point fallback fires every iteration, CL
barely moves, and shape parameters drift. This is exactly the signature issue #190 reported.

This is a property of the *metric*, not of RTR's tCG/curvature machinery: it predicts the same
pathology for every optimizer that uses this block, and none for optimizers that do not.

## 2. Pre-registered predictions (written before the spike was run)

1. **Metric spectra.** At the start point, the eta=0 FIM has a zero shape row for the four
   `T(0)=0` kinds and a numerically singular (rank-deficient) fixed block for `shash`; the identity
   controls are full rank. Conditional-mode Gauss–Newton (`Jᵀ W J` at each subject's conditional
   mode) is full rank for all five.
2. **Optimizer split.** From an identical start, budget, and `capture_subject_failures`:
   - the Fisher-metric group (`rtr`, `rbfgs`, `natural-gradient`, `fisher`) stalls or ends at a
     materially worse objective than the Euclidean group on the declared-transform fixtures, and
     `rtr` uses the curvature fallback on (nearly) every iteration there;
   - the Euclidean group (`bfgs`, `lbfgs`, `euclidean`) does not show that specific stall;
   - `joint-simultaneous`, whose theta metric is the sum of per-subject theta Hessians at the
     *current* etas (initialized at the conditional modes), does not share the blind spot;
   - on the identity controls, all groups behave as they do on ordinary fixtures.
3. **Candidate fix.** Replacing the fixed-effect block with conditional-mode Gauss–Newton
   (`FitConfig::fixed_effect_metric = ConditionalGaussNewton` or `Auto`) removes the fallback
   storm and lets `rtr` reach objectives comparable to the best Euclidean optimizer on
   `shash`/`box_cox`/`tukey_gh`/`heavy_tail_t_dist`. `Auto` is bitwise identical to the default on
   the non-transform regression fixtures.
4. **heavy_tail is a second, separate mechanism.** `z·|z|^nu` is not twice differentiable at
   `z=0` for `0 < nu < 1`, so per-subject Laplace eta-Hessians can fail to be positive definite
   independent of the outer metric (subject `...-028` already fails at the start point). The
   metric fix is *not* expected to cure heavy_tail's failed-subject count.

Results, and which predictions held, follow in §3.

---

## 3. Results (`reports/transform_metric_degeneracy_spike_6264ff64.json`, 150-iteration budget)

### 3.1 Metric rank at the start point — prediction 1 **held**

`min pivot` is `fixed_effect_metric_rank_diagnostic`'s smallest correlation-matrix Cholesky pivot
(`1 - R²` of a coordinate against the preceding ones; `FixedEffectMetric::Auto` switches below
`1e-10`). `shape share` is the fraction of the fixed-block natural-gradient direction
`(G + ridge)⁻¹ ∇f`'s squared norm that lands on the shape coordinates.

<!-- rank-table:start -->
| fixture | eta=0 FIM: min pivot / shape share | conditional GN at modes: min pivot / shape share |
|---|---|---|
| `declared_shash` | **0** / 0.98 | 5.9e-2 / 0.41 |
| `declared_tukey_g_h` | **0** (zero diagonal) / 1.00 | 3.7e-2 / 0.92 |
| `declared_heavy_tail` | **0** (zero diagonal) / 1.00 | 0.37 / 0.53 |
| `declared_heavy_tail_t_dist` | **0** (zero diagonal) / 1.00 | 0.37 / 1.00 † |
| `declared_box_cox` | **0** (zero diagonal) / 1.00 | 0.18 / 0.68 |
| 3 identity controls | 0.26 | 0.18–0.37 |
| regression: `optimizer_scaling` tiers 1–5, `simple_population`, `mixed_domain_chart` | 2.1e-3 (tier 5) – 0.39 | 1.0e-2 – 0.39 |
<!-- rank-table:end -->

† `df` (real-domain, start `30`) is on a very different scale from the log-chart structural
parameters, so the direction is still dominated by it in raw coordinates even with an informative
metric — see RQ4 below.

<!-- rank-prose:start -->
The smallest regression-set pivot (tier 5's 3-compartment mammillary block, `2.1e-3`) sits 7 orders of magnitude above `Auto`'s floor (`1e-10`), and `Auto` does not switch on any identity control or regression fixture.
<!-- rank-prose:end -->

### 3.2 Cross-optimizer grid — prediction 2 **mostly held, two exceptions**

<!-- grid-lead:start -->
Objectives (lower is better) from the identical perturbed start; **bold** = converged. Start objectives (the ‡ cells' value, available where an optimizer took no step): tukey_g_h `-110.02`, heavy_tail `2326.92`, heavy_tail_t_dist `3722.25`, box_cox `-334.71`.
<!-- grid-lead:end -->

<!-- grid-table:start -->
| optimizer / fixed block | `shash` | `tukey_g_h` | `heavy_tail` | `heavy_tail_t_dist` | `box_cox` |
|---|---|---|---|---|---|
| `rtr` / eta-zero (default) | -627.97 | -417.98 | 316.50 | 129.60 | -488.69 |
| `rtr` fallback fraction, default | 0.00 | 1.00 | 0.71 | 0.92 | 0.99 |
| `rbfgs` / eta-zero | -628.07 | -110.02 ‡ | 2326.92 ‡ | 3722.25 ‡ | **-695.42** |
| `natural-gradient` / eta-zero | -507.08 | -110.02 ‡ | 2326.92 ‡ | 3722.25 ‡ | -334.71 ‡ |
| `fisher` / eta-zero | -507.27 | -110.02 ‡ | 2326.92 ‡ | 3722.25 ‡ | -334.71 ‡ |
| `bfgs` | -628.19 | **-628.07** | -188.56 | -218.55 | **-695.42** |
| `lbfgs` | **-628.19** | -628.07 | -219.00 | -218.55 | **-695.42** |
| `euclidean` | -627.91 | -627.93 | -213.42 | -215.10 | -695.41 |
| `joint-simultaneous` | -445.49 | -563.58 | 2405.32 | 2529.69 | **-695.39** |
| **`rtr` / conditional GN** | **-628.19** | **-628.07** | -224.37 | **-218.55** | **-695.42** |
| **`rbfgs` / conditional GN** | **-628.19** | **-628.07** | -155.37 | **-218.55** | **-695.42** |
| `natural-gradient` / conditional GN | -621.80 | -603.90 | -173.83 | -182.96 | -654.13 |
| `fisher` / conditional GN | -621.81 | -603.60 | 1655.71 | -214.57 | -653.47 |
<!-- grid-table:end -->

‡ zero accepted steps: the objective is exactly the start objective. `Auto` reproduced the
`conditional GN` row for every optimizer and fixture bit for bit (it switched at every assembly,
as §3.1 predicts), so it is not tabulated separately.

<!-- grid-bullets:start -->
- **The Fisher-metric group fails on these models under the default block**, and the failure is worse than #190 recorded: `rbfgs`/`natural-gradient`/`fisher` take *zero* accepted steps on `tukey_g_h`, `heavy_tail`, and `heavy_tail_t_dist` (and `natural-gradient`/`fisher` on `box_cox` too) — a ~`1e6` shape-dominated direction fails every backtracking trial.
- **`rtr` + conditional GN reaches the best Euclidean objective to ~4e-6 at the same parameter values, converged, on shash/tukey_g_h/heavy_tail_t_dist/box_cox** — in 14-23 iterations (2-4 s) against `lbfgs`'s 47-100 (6-16 s). `rbfgs` + conditional GN does the same in 36-54.
- **The shash "ridge" reading in #190 was the optimizer, not the likelihood**: `rtr`'s `-627.97` vs `lbfgs`'s `-628.19` was `rtr` stalling (18 of 90 steps accepted, trust region collapsing); with an informative metric `rtr`, `rbfgs`, and `lbfgs` all reach `-628.19` at the same `CL = 2.778, epsilon = 0.600, delta = 0.732`. (`CL`'s own truth-recovery error in `../README.md` §3.2 is a separate question about the *data*, unaffected by this.)
- **Exception 1 — shash does not trip the fallback** (fraction `0.00`, contrary to #190's "fallback throughout" for every kind): `shash`'s eta=0 block is rank-deficient through *collinearity*, not a zero diagonal, so `assemble_metric`'s relative ridge (`1e-6·|G_ii|`) leaves the null direction far above `1e-6` and `χ` stays below the `1e6` ceiling. `rtr` still stalls, through ordinary trust-region collapse on a badly shaped ball.
- **Exception 2 — `rbfgs` with the default block converges on `box_cox`**: its secant update learns the missing curvature from the gradient differences. It does not do so on the other four.
- `natural-gradient`/`fisher` improve dramatically with conditional GN but remain first-order line-search methods that do not converge in 150 iterations; `natural-gradient` + conditional GN drove `heavy_tail_t_dist`'s real-domain `df` to `4.9e34` (RQ4).
<!-- grid-bullets:end -->

### 3.3 `joint-simultaneous` — not blind, but does not fit these models either

Its theta metric is built at the current (conditional-mode) etas, so it is not affected by the
eta=0 blind spot, and it converges on `box_cox`.

<!-- joint:start -->
On the other four it stops early or runs out its budget: on `tukey_g_h` only 36 of 86 iterations are accepted, with 57 of 150 subjects' conditional modes unconverged at its final point. The kurtosis-only identity model's cold start already has 20 failed or unconverged mode searches.
<!-- joint:end -->

The pattern points at these heavy-tailed datasets' extreme etas interacting with the per-subject safeguard, not a
metric defect. That reading is a hypothesis: no committed report holds the safeguard's rejection count or the
etas of the unconverged subjects. It is recorded here, not pursued further in this spike.

### 3.4 heavy_tail — prediction 4 **held**: a second mechanism the metric fix does not remove

<!-- heavy:start -->
At `heavy_tail`'s start (`nu = 0.3`) a cold population evaluation has 103 of 150 subjects failed or unconverged. With conditional GN, `rtr` reaches `-224.37` — *better* than every Euclidean optimizer (`lbfgs` `-219.00`) — but still does not converge in 150 iterations (40 of 102 steps accepted). The metric fix removes the `316.50` pathology; the non-C² inner problem (`z·|z|^nu` has unbounded second derivative at `z = 0` for `0 < nu < 1`) remains.
<!-- heavy:end -->

### 3.5 `Auto` bitwise invariance — prediction 3 **held**

<!-- bitwise:start -->
`rtr` default vs `rtr` + `Auto` on `tier1_1cmt_add`, `simple_population`, and `mixed_domain_chart`: identical objectives (to the bit), models, and iteration traces, no switch. The three identity-control `rtr` fits in §3.2 are likewise identical.
<!-- bitwise:end -->

The 300-subject cohort of [`validation/large_scale`](../../large_scale/README.md) was checked when `Auto` became the default,
and its benchmark rows are unaffected too. Unit-test coverage:
`auto_fixed_effect_metric_is_bitwise_identical_to_eta_zero_on_a_full_rank_model`.

## 4. What shipped

- `FitConfig::fixed_effect_metric: FixedEffectMetric { Auto (default), EtaZeroExpected, ConditionalGaussNewton }`
  for `rtr`/`rbfgs`/`natural-gradient`/`fisher`; a non-default value is rejected, not ignored, by
  every other optimizer. CLI: `mantra fit --fixed-effect-metric auto|eta-zero|conditional-gauss-newton`.
  `Auto` was first shipped opt-in and made the default by the §5 decision gate (RQ1).
- Since issue #278 an explicitly requested `eta-zero` block that carries exactly no information
  on a `real`-domain parameter is refused by name, with the remedy (§6). `Auto` and
  `conditional-gauss-newton` are unaffected.
- `mantra_information::conditional_gauss_newton_at_modes_decomposition` — conditional GN at
  caller-supplied modes (the optimizer's accepted-iterate modes), never substituting eta=0 for a
  missing one.
- `FitResult.metric` names the block whenever a non-eta-zero block was actually used (the
  historical string is unchanged otherwise); an `Auto` switch is counted in
  `boundary_diagnostics`.
- The opt-in `expected_block_product` uncertainty metric (`PopulationMetricField`) resolves its
  fixed block the same way, once at construction so its finite-difference metric jet never mixes
  sources, and states which block it used in its provenance (RQ2).
- `validation/parallel` / `validation/large_scale` gained an `rtr-conditional-gauss-newton` row
  (single- vs multi-thread bitwise agreement and speedup; see `validation/parallel/README.md`).
- `../README.md`'s truth-recovery study fits every declared model with the default `rtr` again
  (it had fallen back to `--optimizer lbfgs` because of this issue).

## 5. Decision gate (2026-09-18)

- **RQ1 — default fixed block: decided, `auto` is the default.** Bitwise-invariant on every
  non-degenerate fixture measured (§3.5), and it rescues every transform kind except heavy_tail's
  separate problem (§3.4). Conditional GN everywhere was not chosen (it would change every
  trajectory and require re-baselining optimizer validation).
- **RQ2 — uncertainty: done** (§4). `mantra fit`'s default uncertainty uses the full observed
  Laplace Hessian, which was never blind; only the opt-in `expected_block_product` metric was.
- **RQ3: heavy_tail's inner problem (§3.4). Decided 2026-09-18: `heavy_tail` removed.**
  - The research spike ([`../heavy_tail_inner/README.md`](../heavy_tail_inner/README.md)) found
    that `T'(0) = 0` for every `nu > 0`. That makes the prior mode a stationary point of every
    subject's conditional-mode search.
  - For `0 < nu < 1` the search is unstable there; for `nu >= 1` it is silently accepted.
    Restricting to `nu >= 1` would therefore have hidden the failure, not fixed it.
  - `heavy_tail` could not fit data generated from its own family.
  - `compile()` now rejects the kind with that explanation.
  - A separate finding, tracked here in #190: the default damped-Newton inner optimizer stalls on the
    `shash_kurtosis_only` base point for every transform, while Fisher scoring converges (the trigger
    was a damping ratchet, not the size of Ω; see
    [`../../damped_newton_high_omega_spike/README.md`](../../damped_newton_high_omega_spike/README.md)).
<!-- rq4:start -->
- **RQ4 — shape-parameter domains: resolved (2026-09-18).** This spike's fixtures declared `nu`
  and `h` `real` and `df` `positive`. `df` reached `0.28` (default-metric `rtr`, just above the
  Cornish-Fisher polynomial's monotonicity threshold `df = 1/4`) and `4.9e34`
  (`natural-gradient` + conditional GN), and `tukey_g_h`'s `h` went negative (`-0.14`, non-monotone for
  any `h < 0`). `compile()` now requires every shape parameter's domain to lie inside the set on
  which its transform is monotone in `z`: `h >= 0`, `df > 1/4` (and `nu > -1`, moot since RQ3 removed `heavy_tail`). Two new grammar
  pieces support this. `greater_than {lower}` is a shifted-log domain. Structural `nonnegative`
  is now allowed, on a square chart, so the legitimate `h = 0` sits at a finite coordinate. See `../README.md` §3.2 and
  `docs/model-ir.md`. `df -> inf` is the Gaussian limit and stays reachable; it is an
  identifiability boundary, not a validity violation. This report is left as recorded, with the
  old domains.
<!-- rq4:end -->

## 6. The same grid on the current tree (issue #278, 2026-10-12)

`just transform-metric-spike` again, written to
`reports/transform_metric_degeneracy_spike_issue278.json`. What differs from the run recorded
above:

- **Four declared kinds, not five.** `heavy_tail` no longer compiles (RQ3).
- **The domains RQ4 decided.** `tukey_g_h`'s `h` is `nonnegative` (a square chart) and
  `heavy_tail_t_dist`'s `df` is `greater_than 1/4` (a shifted-log chart), so the starts and
  objectives of those two fixtures are not the recorded ones.
- **The metric ridge is in chart units** (issue #278, `crates/mantra-fit/src/chart_units.rs`). A
  coordinate on a log, logit, shifted-log or square chart is in units of one and its ridge floor
  is still `1e-6`. A `real`-domain parameter on the identity chart has no unit a fitter can know,
  so its ridge is a fraction of its own metric entry, and where that entry is exactly zero the
  metric is refused by name: `the fixed-effect metric carries no information on ETA_CL_LAMBDA
  (its entry is 0e0) ... Hold the parameter, or choose a metric that informs it
  (fixed_effect_metric = conditional-gauss-newton or auto)`.

### 6.1 Metric rank at the start point

<!-- current-rank:start -->
Unchanged in kind: the eta=0 block's smallest correlation pivot is `0` for all 4 declared kinds and `Auto` switches on each; conditional Gauss-Newton at the modes has pivots `5.9e-2` (`shash`), `3.7e-2` (`tukey_g_h`), `3.7e-1` (`heavy_tail_t_dist`) and `1.8e-1` (`box_cox`). The identity controls (`0.26`) and the regression set (`2.1e-3` for tier 5, up to `0.39`) do not switch.
<!-- current-rank:end -->

### 6.2 What an explicit `eta-zero` request does now

| kind | the blind coordinate | its chart | an `eta-zero` fit |
|---|---|---|---|
| `box_cox` | `lambda`, a zero row | identity (`real`) | **refused by name** |
| `tukey_g_h` | `g`, a zero row (`h` is on a square chart) | identity (`real`) | **refused by name** |
| `heavy_tail_t_dist` | `df`, a zero row | shifted log (`greater_than`) | runs, lifted by the ridge as before, and stalls as before |
| `shash` | `epsilon` and `delta`, collinear with `log_CL`, no zero entry | identity and log | runs |

The refusal is the two kinds whose stall §3.2 recorded as `rtr` falling back on every iteration
and the line-search optimizers accepting no step. `heavy_tail_t_dist` keeps that behaviour,
because a logged coordinate has a unit and its ridge is unchanged. Nothing here touches the
default: `Auto` never uses the blind block.

### 6.3 Cross-optimizer grid

Objective and (iterations) from the identical perturbed start, 150-iteration budget; **bold** =
converged; ‡ = zero accepted steps (the start objective).

<!-- current-table:start -->
| optimizer / fixed block | `shash` | `tukey_g_h` | `heavy_tail_t_dist` | `box_cox` |
|---|---|---|---|---|
| `rtr` / eta-zero | **-628.19** (52) | refused | 91.14 (150) | refused |
| `rtr` fallback fraction, eta-zero | 0.00 | refused | 0.92 | refused |
| `rbfgs` / eta-zero | -628.19 (103) | refused | 3651.20 (1) ‡ | refused |
| `natural-gradient` / eta-zero | -510.52 (150) | refused | 3651.20 (1) ‡ | refused |
| `fisher` / eta-zero | -507.48 (150) | refused | 3651.20 (1) ‡ | refused |
| `bfgs` | **-628.19** (48) | **-628.07** (53) | -218.55 (82) | **-695.42** (29) |
| `lbfgs` | -628.19 (96) | **-628.07** (70) | -218.55 (83) | **-695.42** (59) |
| `euclidean` | -627.94 (150) | -628.01 (150) | -215.52 (150) | -695.41 (150) |
| `joint-simultaneous` | -587.84 (140) | -418.95 (140) | 2995.82 (150) | **-695.39** (63) |
| **`rtr` / conditional GN** | **-628.19** (20) | **-628.07** (21) | **-218.55** (14) | **-695.42** (16) |
| `rbfgs` / conditional GN | **-628.19** (53) | **-628.07** (56) | **-218.55** (52) | **-695.42** (36) |
| `natural-gradient` / conditional GN | -621.80 (150) | -603.55 (150) | 73.94 (29) | -654.13 (150) |
| `fisher` / conditional GN | -621.81 (150) | -603.63 (150) | -214.52 (150) | -653.47 (150) |
<!-- current-table:end -->

<!-- current-after:start -->
`Auto` reproduces the `conditional GN` row for every optimizer and fixture, objective and iteration count, as it did when recorded. On the three identity controls `rtr` under `eta-zero` and under `Auto` are the same fit (`-208.24` in 36 iterations, `-618.42` in 17 iterations, `-692.78` in 15 iterations), and on `tier1_1cmt_add`, `simple_population` and `mixed_domain_chart` they agree bit for bit in objective, model and trace, with no switch.
<!-- current-after:end -->

<!-- current-bullets:start -->
- **The decision of §5 stands on the current tree.** The default (`rtr` with `Auto`) converges on all four kinds in 14 to 21 iterations, at the best objective any optimizer reaches, and `rbfgs` with an informative metric converges on all four as well.
- **`shash` under `eta-zero` now runs to the optimum** for `rtr` and `rbfgs` (`-628.19`, where the record has `rtr` stalled at `-627.97`); `rbfgs` gets there in 103 iterations and its line search then finds no further step, so it does not report convergence. Its block is collinear, not zero, so it was never the fallback storm; which of the changes since the record did this was not isolated.
- `natural-gradient` and `fisher` remain first-order line-search methods that do not converge in 150 iterations on any kind, at about the objectives the record has. On `heavy_tail_t_dist` `natural-gradient` stops after 29 iterations at `73.94` with `df` on its bound of `1/4`; it stopped on that bound before issue #278 as well (History).
<!-- current-bullets:end -->

### 6.4 The sufficient-decrease constant (issue #278)

<!-- decrease-lead:start -->
The `heavy_tail_t_dist` column above is with the default Armijo constant at `1e-2`. With the textbook `1e-4` that every line-search optimizer ran until this issue, the same grid has `rbfgs` / conditional GN stopped after 10 iterations at `2758.14` and `fisher` / conditional GN after 3 at `3493.70`, where the record (with `df` on a plain log chart) has them at `-218.55` and `-214.57`.
<!-- decrease-lead:end -->

The cause is the first step. At this start the data have heavy tails and the model has an Omega
of `0.06` on `ETA_CL` with `df = 30`: the gradient on that effect's logged standard deviation is
large against its information entry, so the natural-gradient direction asks for a very long step in
that coordinate, a variance multiplied by many orders of magnitude. The objective at the resulting
variance is lower than at the start, but by a sliver of the decrease the gradient predicts. Armijo at
`1e-4` asks for less than that sliver, takes the step, and the fit is left where its information
matrix is numerically singular and no later step recovers. The test
`a_step_that_delivers_a_sliver_of_the_predicted_decrease_is_refused` (`just check`) holds the
first step: at `1e-4` one `Rbfgs` iteration leaves the variance of `ETA_CL` above `1e15`, at the
default it leaves it below `1e6`, and the default's objective is the lower. The quantities inside the line
search (gradient, information entry, predicted and delivered decrease) are not part of any fit result,
so no report holds them.

It had not always done this. A bisect over the 600 commits since the domains of RQ4 lands on
`9b2ea40d`, "Relax damped-Newton damping on every well-predicted step": before it the per-subject
mode searches did not converge at such an Omega, the trial failed to evaluate, and the line search
backtracked to a sane step. That commit fixed the mode search and is right; the failed trial had
been acting as a step limiter nobody declared.

Sufficient decrease is the test that is meant to refuse a step that is too long. The
`heavy_tail_t_dist` fixture with every line-search optimizer, by its constant
(`python3 validation/scripts/sufficient_decrease_grid.py .`, on demand, writes
`reports/sufficient_decrease_grid.json`; objective and iterations; `*` = converged):

<!-- decrease-table:start -->
| `heavy_tail_t_dist` | `1e-4` | `1e-3` | `1e-2` (default) | `0.1` |
|---|---|---|---|---|
| `rbfgs` | 2758.14 (10) | *-218.55 (52) | *-218.55 (52) | *-218.55 (45) |
| `fisher` | 3493.70 (3) | -214.52 (150) | -214.52 (150) | -214.50 (150) |
| `natural-gradient` | 73.94 (29) | 73.94 (29) | 73.94 (29) | 89.75 (27) |
| `bfgs` | -218.55 (82) | -218.55 (82) | -218.55 (82) | -218.55 (43) |
| `lbfgs` | -218.55 (83) | -218.55 (83) | -218.55 (83) | -218.55 (150) |
| `euclidean` | -215.06 (150) | -215.06 (150) | -215.52 (150) | -215.50 (150) |
<!-- decrease-table:end -->

<!-- decrease-others:start -->
On the other three fixtures `1e-3` changes only the Euclidean descent on `box_cox`, in its last digits, and `1e-2` changes only `bfgs` on `tukey_g_h` (53 iterations for 49, the same optimum) and the first-order descents (`natural-gradient`, `euclidean`) in their last digits. `0.1` is too strict for the quasi-Newton optimizers: `bfgs` on `tukey_g_h` stops after 13 iterations at `-518.05` where it converged at `-628.07`, `bfgs` loses its convergence flag on `shash`, and `lbfgs` loses it on `tukey_g_h` and reaches the 150-iteration cap on `heavy_tail_t_dist`.
<!-- decrease-others:end -->

The overshooting step delivered a sliver of its predicted decrease, so a larger constant refuses it;
the default is `1e-2` (`DEFAULT_ARMIJO_C1`), and `--armijo-c1 1e-4` is the old rule exactly. Gated by
`crates/mantra-fit/tests/line_search_sufficient_decrease.rs`.

## History

- 3b0cc80a (2026-09-18, issue #190): the spike and its report, `transform_metric_degeneracy_spike.json`,
  decided RQ1 to RQ4 (sections 3 to 5).
- 6264ff64 (2026-09-18, issue #190): `Auto` became the default and the report gained its `Auto`
  rows; this is the run sections 3 to 5 render from. It includes a kind that no longer compiles, is
  not regenerated, and is kept as `reports/transform_metric_degeneracy_spike_6264ff64.json` (it was
  committed under the name the example still writes by default, `transform_metric_degeneracy_spike.json`).
- 1ec198b1 (2026-10-12, issue #278): the grid rerun on the current tree
  (`transform_metric_degeneracy_spike_issue278.json`, section 6). The earlier tree had
  `natural-gradient` on `heavy_tail_t_dist` stopped on the `df = 1/4` bound after 47 iterations at a
  different objective; superseded by the section 6.3 row; see git history at 1ec198b1.
- 15a04921 (2026-10-12, issue #278): the sufficient-decrease grid. A bound on the step length in chart
  units was built first and withdrawn: it fixed the same fixture at every bound from 1 to 8, but its
  value was a judgement with nothing to anchor it, and it moved 51 of the 349 cases of the
  execution-invariance suite; superseded by the Armijo constant of section 6.4; see git history at
  15a04921.
- 15a04921 (2026-10-12, issue #278): the choice of `1e-2` was weighed against how many cases of the
  execution-invariance suite each constant moves; that comparison ran once against a baseline build and has no
  committed report; see git history at 15a04921.
- 01920a24 (2026-09-18, issue #190): RQ4's domains landed; on a log chart `rtr` had reported convergence with
  `h` at the vanishing end of its coordinate (`../README.md` History); see git history at 01920a24.
