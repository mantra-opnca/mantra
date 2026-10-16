# Hidden-Markov eta-search concavity and short-design chain-logit recovery (issue #203)

Status: research spike for issue #203 (closed), on demand only (`just hidden-markov-eta-search-spike`).
The predictions (§4) were registered before any run of the spike's tooling; results and scorecard
are §5–§6; §8–§9 test the two strongest objections to the recommendation in §7; §10 records the
decision. No production default changed.

<!-- summary:start -->
**Header finding: RQ1's premise does not hold, in an informative way.** Every certificate miss
under `DampedNewton` and `TrustRegion` ends at an already **positive-definite** Hessian with
**normal-magnitude** curvature, through the search's step-length floor (`radius_floor`, or
`damping_ceiling` for some `DampedNewton` misses on the analytical scenarios), never at an
indefinite or flat one: 12,000 subjects, each searched under both optimizers. `TrustRegion`,
expected to help because it handles indefinite curvature natively, does measurably *worse* than
the default `DampedNewton` on the one scenario with a real `generic_ode` component
(51.6%–72.4% certificate-pass rate against 99.6%–100%), and neither a
mismatched initial radius nor flat curvature explains why (§8; both tested and refuted). RQ2's
short-design chain-logit recovery improves partially and unevenly with scale (the `PI` estimates
tighten; `T_CB`/`T_BC` show no consistent trend) and is **not** an iteration-budget artifact:
raising the occasion fitter's `max_iterations` 3.75x (40 to 150)
changes no certificate count (§9). Both gates land on "no chain-specific engineering warranted,
document as a known limitation".
<!-- summary:end -->

## 1. Question

Issue #203, deferred from #82's close-out, took up two open statistical questions the stage-7
evidence ([`hidden_markov_likelihoods`](../hidden_markov_likelihoods/README.md)) reports:

**RQ1 (Laplace shakiness).** Most hidden-Markov subject Hessians are indefinite
([`hidden_markov_spike` RQ4](../hidden_markov_spike/README.md#rq4-expected-information),
[`hidden_markov_likelihoods`, expected information](../hidden_markov_likelihoods/README.md#expected-information-the-monte-carlo-score-outer-product)),
and some fits miss the strict `1e-5` gradient certificate although the estimates look fine
([recovery through the default `Rtr`](../hidden_markov_likelihoods/README.md#parameter-recovery-through-the-default-rtr)).
Is the conditional log-posterior for a hidden-Markov chain structurally non-log-concave (an
ambiguous subject's data explained by several state paths), or is the default `DampedNewton` eta
search just mistuned for this curvature shape the way it was for high-Omega `random_effect_transforms`
models (issue #190)? Does `TrustRegion`, which handles indefinite curvature natively via the
Steihaug-Toint negative-curvature boundary rule instead of `DampedNewton`'s Cholesky-damped
surrogate, do measurably better?

**RQ2 (short-design chain-logit recovery).** The occasion-IOV chain's own `PI`/`T_CB`/`T_BC` logits
recover poorly on a design with 2 occasions and about 5 transitions per subject, while `CL`/`V`
recover tightly
([`hidden_markov_likelihoods` generality](../hidden_markov_likelihoods/README.md#generality-the-monte-carlo-metric-is-not-hidden-markov-only)).
Does more data (more subjects, more occasions per subject) fix this, or is it a fundamental
identifiability limit of a thin per-subject design?

## 2. What is already known (so it is not counted as a prediction)

- From [`hidden_markov_spike` RQ4](../hidden_markov_spike/README.md#rq4-expected-information): the
  *observed* Laplace Hessian is not usable as a metric on its own (not positive definite in most of
  a census at the spike's scale), which is why the Monte Carlo score outer product backs the
  Fisher-type metric instead. That decision is not reopened here; RQ1 is about the *eta search*,
  not the fitters' metric.
- From [`hidden_markov_likelihoods`, expected information](../hidden_markov_likelihoods/README.md#expected-information-the-monte-carlo-score-outer-product):
  most subject Hessians are not positive definite on the seizure-chain fixture at production scale.
- From [`hidden_markov_likelihoods`, parameter recovery](../hidden_markov_likelihoods/README.md#parameter-recovery-through-the-default-rtr):
  some `Rtr` fits miss the strict `1e-5` gradient certificate by a small margin, none raises an
  error.
- From the same page's [generality table](../hidden_markov_likelihoods/README.md#generality-the-monte-carlo-metric-is-not-hidden-markov-only):
  the occasion-chain seeds at 30 subjects / 2 occasions each miss the strict certificate; `CL`/`V`
  medians are close to truth, `PI`/`T_CB`/`T_BC` medians are far off.
- `FisherScoring` is an explicit error for any hidden-Markov endpoint
  (`crates/mantra-model/src/lib.rs`, `require_expected_information`/`ResidualError::fisher_weight`
  returning `NaN` for a chain) — it is not a candidate in this spike's optimizer comparison, by
  design, not because it was untried.
- `DampedNewton` and `TrustRegion` both use the *exact* observed Hessian; they differ only in the
  step mechanism (Cholesky-damped Newton with a persistent damping ratchet, vs. Steihaug-Toint
  truncated CG that follows non-positive-curvature directions straight to the trust-region
  boundary). This is exactly the comparison issue #190's spike used to separate "the surface is bad"
  from "the search is mistuned", applied here to a different non-log-concave surface.

## 3. Design

Everything is read-only against production code except where noted. All instrumentation reuses
public APIs already exercised by `validation/hidden_markov_likelihoods/`'s own evidence binary
(`crates/mantra-fit/examples/hidden_markov_evidence.rs`) and mirrors
`crates/mantra-fit/examples/damped_newton_high_omega_spike.rs`'s method exactly (a local,
production-validated replica of the two per-subject searches, instrumented with
`mantra_manifolds::symmetric_eigenvalues` at every iterate).

- **Replica (§3.1).** Local re-implementations of `damped_newton_eta_search` and
  `trust_region_eta_search` in `crates/mantra-fit/examples/hidden_markov_eta_search_spike.rs`, built
  from the public `conditional_nll`/`conditional_nll_gradient_hessian` (which already dispatch
  through `hidden_markov::eta_second_order` for a chain endpoint, exactly as production does) and
  the same constants/bookkeeping as the two production searches. Validated against
  `evaluate_subject_detailed` under each `EtaOptimizerMode` before any conclusion is drawn from it:
  converged flag, iteration count and final eta must agree for every traced subject.
- **Scenario sweep (§3.2).** `two_state`, `three_state_mixed` (well-separated states) and
  `seizure_chain` (the worked example) from `hidden_markov_scenarios.rs`/`hidden_markov_evidence.rs`,
  plus an ambiguous-states variant of `two_state` with the transition logits scaled toward 0 (states
  harder to tell apart from data alone) to probe whether instability tracks state ambiguity.
- **Occasion-chain scale sweep (§3.3).** `support::occasion`'s model, refit through
  `fit_trust_region_occasion_experimental` exactly as `generality_evidence()` does, at a grid of
  (subjects, occasions/subject) points, each with more seeds than the generality table uses, using a new
  parameterized subject/document generator (occasions x records-per-occasion) added alongside the
  existing fixed `support::occasion::subject()` rather than editing it.

## 4. Pre-registered predictions

Each has a refutation criterion, written before running the sweep in §3.

**P1 — `TrustRegion` clears the certificate more often than `DampedNewton` on the same subjects.**
Motivated by `TrustRegion`'s native handling of indefinite curvature (no damping ratchet needed).
*Refuted if* `TrustRegion`'s certificate-pass rate is not measurably higher (within 2 percentage
points) than `DampedNewton`'s, pooled across every scenario in §3.2.

**P2 — meeting the certificate does not imply a usable Hessian.** A non-trivial fraction (>10%) of
subjects that *meet* the strict gradient certificate still have an indefinite observed Hessian at
the converged point — i.e. the certificate checks stationarity, not the curvature the Laplace
log-determinant actually needs.
*Refuted if* fewer than 10% of certificate-meeting subjects have an indefinite final Hessian
(effectively: convergence implies a well-posed Hessian here).

**P3 — indefiniteness at the final iterate, not just somewhere on the path, is what actually blocks
`DampedNewton`.** Subjects that miss the certificate under `DampedNewton` have a higher rate of
final-iterate indefiniteness than subjects that meet it.
*Refuted if* final-iterate indefiniteness rates are statistically indistinguishable between
certificate-missing and certificate-meeting subjects (would instead point to a path/damping
mistuning explanation, independent of the final curvature).

**P4 — instability tracks state ambiguity.** As the swept scenario's transition logits move toward
0 (states harder to separate from data alone), both the fraction of indefinite Hessians and the
certificate-miss rate rise.
*Refuted if* these rates are flat or non-monotonic across the swept regime.

**P5 — chain-logit recovery is a data-scaling artifact.** `PI`/`T_CB`/`T_BC` median relative error
falls materially (not just within seed-to-seed noise) as occasions/subject increases at fixed
subjects, and separately as subjects increases at fixed occasions/subject.
*Refuted if* error does not trend down on either scaling axis within the grid tested.

**P6 — the strict certificate becomes reachable at scale.** The occasion-aware fit's certificate-pass
rate rises materially above the shipped short-design baseline (none of its seeds meets the
certificate) as the design scales up.
*Refuted if* it stays at or near 0 across every scale point tested (pointing to a structural limit —
plausibly the same log-determinant/curvature issue RQ1 investigates — rather than a pure
data-quantity problem).

## 5. Results

<!-- replica:start -->
Full numbers: `reports/evidence.json` (`concavity` section for RQ1, `scaling` for RQ2). The replica
is validated against `evaluate_subject_detailed` on a 30-subject sample of every cell before any
number below is trusted: **0 mismatches** (converged flag or iteration count) in every cell, for
both `DampedNewton` and `TrustRegion`.
<!-- replica:end -->

### 5.1 RQ1 — certificate rate, `DampedNewton` vs `TrustRegion`

<!-- certificate-rates:start -->
| scenario | subjects | `DampedNewton` certificate rate | `TrustRegion` certificate rate |
|---|--:|--:|--:|
| `two_state` | 1000 | 99.8% | 99.7% |
| `two_state` (perturbed theta) | 1000 | 100% | 99.7% |
| `three_state_mixed` | 1000 | 99.8% | 99.7% |
| `three_state_mixed` (perturbed theta) | 1000 | 99.4% | 99.4% |
| `seizure_chain` (the worked example's `generic_ode` model) | 500 | **99.6%** | **72.4%** |
| `seizure_chain` (perturbed theta) | 500 | **100%** | **51.6%** |

On the two analytical (no-ODE) scenarios `DampedNewton` and `TrustRegion` are statistically
indistinguishable, at or near 100% either way. On `seizure_chain` (the one scenario with a
nonlinear `generic_ode` structural component, the worked example the hidden-Markov recovery and
generality evidence uses) `TrustRegion` is markedly *worse*, and worse still at a perturbed theta
(a stand-in for a point partway through a real fit rather than the exact simulating truth):
51.6% certificate-pass rate against `DampedNewton`'s 100%.
<!-- certificate-rates:end -->

### 5.2 RQ1 — why: exit reasons and eigenvalue spectra, not indefiniteness

<!-- exit-reasons:start -->
Across **every** concavity cell (20: the six scenarios above and both 7-point ambiguity
sweeps, 12,000 subjects, each searched under both optimizers) the observed Hessian at the
point either search reports is positive definite **every time**: `final_indefinite_rate` is `0.0`
overall, in every certificate-meeting group and in every certificate-missing group, for both
optimizers. Indefiniteness is common earlier in the search (`two_state`: 55% of subjects
have an indefinite Hessian at `eta = 0`, 72% at some iterate under `DampedNewton`, the same "common at the
start, resolved by convergence" pattern the
[high-Omega `DampedNewton` spike](../damped_newton_high_omega_spike/README.md) found for
`random_effect_transforms` models) but it is never present where a search stops.

Certificate misses and how each search exited (subjects: exit reasons):

| scenario | `DampedNewton` misses | `TrustRegion` misses |
|---|---|---|
| `two_state` | 2: `damping_ceiling` 1, `radius_floor` 1 | 3: `radius_floor` 3 |
| `two_state` (perturbed theta) | 0: none | 3: `radius_floor` 3 |
| `three_state_mixed` | 2: `damping_ceiling` 2 | 3: `radius_floor` 3 |
| `three_state_mixed` (perturbed theta) | 6: `damping_ceiling` 4, `radius_floor` 2 | 6: `radius_floor` 6 |
| `seizure_chain` (the worked example's `generic_ode` model) | 2: `radius_floor` 2 | 138: `radius_floor` 138 |
| `seizure_chain` (perturbed theta) | 0: none | 242: `radius_floor` 242 |

Every one of `TrustRegion`'s misses exits through `radius_floor`; on `seizure_chain` that is 138/138
unperturbed and 242/242 perturbed, at a median final gradient norm of `2.2e-4`/`3.8e-4`, close
to, not wildly off from, the `1e-5` tolerance, with the Hessian at the exit point still positive
definite. `DampedNewton`'s misses on the same model (2/500, 0.4%) are the same mechanism: `radius_floor`
exit, median gradient norm `8.8e-5`, positive-definite Hessian. Neither optimizer fails because of
curvature; both stop because their step-length bookkeeping shrinks to its floor before the
gradient norm formally clears `1e-5` at an already near-converged, well-posed point.
`TrustRegion`'s Steihaug-Toint CG steps need many more of these radius-shrink cycles than
`DampedNewton`'s Cholesky-damped Newton steps on this `generic_ode` curvature.
<!-- exit-reasons:end -->

### 5.3 RQ1 — the ambiguity sweep

<!-- ambiguity:start -->
| `DELTA` (state separation) | `DampedNewton` certificate rate | `TrustRegion` certificate rate | eta=0 indefinite rate |
|--:|--:|--:|--:|
| 2.5 (well separated) | 99.0% | 98.0% | 50.4% |
| 1.5 | 100% | 99.2% | 52.4% |
| 1 (`two_state`'s own default) | 99.8% | 99.4% | 55.6% |
| 0.6 | 100% | 100% | 57.0% |
| 0.35 | 100% | 99.8% | 49.2% |
| 0.2 | 100% | 100% | 49.8% |
| 0.1 (nearly indistinguishable) | 100% | 100% | 51.8% |

Certificate rates are flat within noise across a 25x range of state separation:
`DampedNewton` 99.0–100.0% and `TrustRegion` 98.0–100.0% at the true theta,
99.4–100.0% and 99.2–99.8% at the perturbed theta (`reports/evidence.json`'s `ambiguity_sweep_perturbed`).
Indefiniteness at `eta = 0` does not track separation either: 49.2–57.0% at the true theta and
58.0–70.0% at the perturbed one, with no monotone trend in `DELTA`.
<!-- ambiguity:end -->

### 5.4 RQ2 — the occasion-chain data-scaling grid

<!-- scaling:start -->
6 grid points (subjects x occasions/subject: 30x2, 30x4, 30x8, 60x2, 60x4, 60x8), 4 independently
simulated-and-refit seeds each (`fit_trust_region_occasion_experimental`, `max_iterations: 40`), median of
the seeds' estimates per parameter:

| subjects | occ./subj. | certificate hits | `CL` rel. err | `V` rel. err | `SHIFT` rel. err | `PI` median (truth `-0.4`) | `T_CB` rel. err | `T_BC` rel. err |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 30 | 2 | 0/4 | 21.7% | 41.0% | 30.9% | 15.78 | 15.1% | 5.8% |
| 30 | 4 | 1/4 | 3.9% | 7.1% | 27.9% | 1.66 | 1.0% | 81.0% |
| 30 | 8 | 1/4 | 1.1% | 3.9% | 20.3% | 1.59 | 29.4% | 81.6% |
| 60 | 2 | 0/4 | 5.9% | 17.4% | 8.8% | 1.64 | 60.3% | 100.3% |
| 60 | 4 | 0/4 | 1.9% | 3.1% | 3.5% | 1.33 | 52.4% | 134.0% |
| 60 | 8 | 2/4 | 1.6% | 2.0% | 6.3% | 0.10 | 3.5% | 35.1% |
<!-- scaling:end -->

<!-- scaling-prose:start -->
`CL`/`V`/`SHIFT`, driven directly by the observed concentrations rather than the latent chain,
recover better with more occasions/subject at both subject counts (`CL`: 21.7% to 1.1% at 30 subjects, 5.9% to 1.6% at 60 subjects), so the harness reproduces the expected qualitative pattern
before its answer on the harder question is read. The certificate-pass count reaches
2/4 at 60x8 and is 0/4 at 30x2, 60x2, 60x4: it rises with scale, unevenly, and stays well short of routine
(the baseline at the shipped short design is in
[`hidden_markov_likelihoods`' generality table](../hidden_markov_likelihoods/README.md#generality-the-monte-carlo-metric-is-not-hidden-markov-only)).
<!-- scaling-prose:end -->

The chain's own logits do not show the same clean improvement. Individual per-seed estimates
(`reports/evidence.json`) tell the story better than the medians above, because a handful of seeds
is a small enough sample that a median can be dominated by one outlier:

<!-- chain-logits:start -->
- **`PI`** (truth `-0.4`): the median estimate is positive, on the wrong side of zero, at every
  grid point; 6 of the 24 individual estimates are negative (1 at 30x4, 1 at 60x2, 2 at 60x4, 2 at 60x8).
  The spread narrows sharply with scale: `{15.78, 1.17, 1.59, 19.58}` at 30
  subjects/2 occasions against `{-0.20, 0.10, 0.29, -0.61}` at 60/8. A sign bias in
  the median that shrinks in magnitude with more data looks like a real, if slow, identifiability
  improvement rather than pure noise; `PI` is set by essentially one initial-state observation per
  subject, so it is the thinnest-informed of the three chain parameters by construction.
- **`T_CB`/`T_BC`**: no consistent improvement. `T_BC`'s spread is `{-0.95, -0.86, -0.74, 0.12}` at
  30 subjects/2 occasions and `{-0.95, -2.67, -0.67, -2.35}` at 60/8, not tighter. Going
  from 30 to 60 subjects moves the median relative error `T_CB` 15.1% to 60.3% (worse) at 2 occasions; 1.0% to 52.4% (worse) at 4 occasions; 29.4% to 3.5% (better) at 8 occasions; and
  `T_BC` 5.8% to 100.3% (worse) at 2 occasions; 81.0% to 134.0% (worse) at 4 occasions; 81.6% to 35.1% (better) at 8 occasions. With 4 seeds per point no trend is
  established on either axis. A parameter whose information comes from *transitions* is not
  expected to improve with more subjects at a fixed short design, and this grid did not scale the
  transition count per subject with subject count.
<!-- chain-logits:end -->

One confound this grid does not separate out: `OccasionFitConfig.max_iterations` was left at the
shipped default (chosen for the original 2-occasion design) at every scale point. RQ1 (§5.2) found
that the per-subject search's rare misses are an iteration/radius-floor phenomenon, not a curvature
one; the occasion-aware fitter could plausibly be hitting the same kind of terminal cap at the
*outer* fit level for these harder cells, which would look identical to an identifiability limit in
a certificate count. §9 resolves it.

## 6. Prediction scorecard

<!-- scorecard:start -->
**P1 — refuted, and in the wrong direction.** `TrustRegion` does not clear the certificate more
often than `DampedNewton`; on the two analytical scenarios the two are statistically
indistinguishable, and on `seizure_chain`, the worked example the hidden-Markov recovery and
generality evidence uses, `TrustRegion` is markedly worse (51.6%–72.4% against `DampedNewton`'s
99.6%–100%). "Handles indefinite curvature natively" is not the relevant property here: neither
optimizer ever stops at indefinite curvature (§5.2).

**P2 — refuted (in the reassuring direction).** Meeting the certificate implies a positive-definite
final Hessian **every time**, not merely more than 90% of the time, in every cell and under both
optimizers. The strict gradient certificate does correspond to a well-posed Laplace
log-determinant here.

**P3 — refuted on its own terms, but the underlying mechanism is confirmed by a different route.**
The certificate-missing group is too small under `DampedNewton` (0–6 subjects per scenario cell) to
compare indefiniteness rates against the certificate-meeting group directly. `TrustRegion`'s much
larger missing group on `seizure_chain` (138–242 subjects) answers the question the prediction was
after: **none** of those subjects has an indefinite final Hessian either, and every miss is
`radius_floor`. Indefiniteness does not distinguish missing from meeting subjects under *either*
optimizer; the mechanism is step-length bookkeeping, not the curvature the prediction targeted.

**P4 — refuted.** Certificate-pass rate and eta=0 indefiniteness are flat across a 25x range of
state separation (§5.3), with or without a perturbed theta. Instability does not track how easily
the states are told apart from data.

**P5 — mixed; not the clean "pure data-scaling artifact" the prediction asked for.** `PI`'s estimates
tighten toward truth with scale (§5.4), though its median stays on the wrong side of zero at every
grid point. `T_CB`/`T_BC` show no consistent trend on either scaling axis. The prediction was too
coarse: it treated the three chain logits as one thing. `PI` (initial-state, thinly informed by one
observation per subject) moves toward identifiable; `T_CB`/`T_BC` (transition rates, whose
information scales with transition *count*, which this grid did not hold fixed relative to
subject count) do not, within the grid tested.

**P6 — partially held.** The certificate-pass count rises above the shipped short-design baseline
(to 2/4 at the largest point), so it is not stuck at 0 the way a hard structural limit would
predict, but it does not approach routine either. The occasion fitter's `max_iterations: 40` cap
was the open confound; §9 shows it is not the binding constraint.
<!-- scorecard:end -->

## 7. Recommendation, and the objections tested before deciding

Evidence-backed recommendation for the two decision gates #203 named:

- **Gate 1 (chain-specific eta-mode search variant vs. accept the generic search as-is, with
  possibly-loosened certificate expectations documented).** §5.1–§5.3 found no curvature pathology
  for a chain-specific search to fix: every certificate miss, under both optimizers, ends at a
  positive-definite Hessian through the search's step-length floor, the generic, non-HMM-specific
  mechanism `RuntimePolicy::eta_max_iterations`'s doc comment already describes. Recommendation:
  **no chain-specific search variant is warranted**; keep `DampedNewton` as the default (it handles
  this curvature better than `TrustRegion` does, decisively so on the `generic_ode` worked example);
  document the rare miss as an expected, cosmetic terminal-precision artifact rather than building
  engine machinery for a curvature problem this evidence says is not there.
- **Gate 2 (design-time warning vs. documented fit-time limitation for short/thin occasion
  designs).** §5.4 found real, if incomplete and confounded, improvement with scale: not a flat
  wall, but not a resolved problem within the range tested, with an untested confound
  (`max_iterations`) that could itself be the binding constraint. Recommendation: **document as a
  fit-time limitation**.

Two follow-ups were run before deciding: for Gate 1, *why* `TrustRegion` specifically struggles on
`generic_ode`-backed chains (§8); for Gate 2, the scaling grid's end points at a higher
`OccasionFitConfig.max_iterations` (§9).

## 8. Gate 1 follow-up: why does `TrustRegion` struggle on `seizure_chain`?

Two concrete, falsifiable mechanisms were tested and **both refuted**, which rules out the two
cheapest, most obvious fixes and locates the underlying cause more precisely.

**Hypothesis A — the fixed initial trust radius (`RADIUS_INITIAL = 1.0`) is mismatched to the
`generic_ode` curvature scale.** `DampedNewton`'s damping is scaled to the actual curvature at the
first sign of trouble (`cholesky_with_damping_floor`'s Gershgorin bound); `TrustRegion`'s radius
always starts at the same fixed constant regardless of how nonlinear the objective is over that
range in eta-space. If true, a smaller starting radius should close most of the gap.

<!-- radius:start -->
*Test*: `TrustRegion`'s certificate rate on all 500 `seizure_chain` replicate subjects, sweeping the
initial radius (`crates/mantra-fit/examples/hidden_markov_eta_search_spike.rs`'s
`trust_region_radius_sensitivity`, `reports/evidence.json`'s `trust_region_radius_sensitivity`):

| initial radius | certificate rate (truth) | certificate rate (perturbed) | mean iterations (truth) |
|--:|--:|--:|--:|
| 0.001 | 70.6% | 54.8% | 14.7 |
| 0.01 | 68.6% | 52.2% | 12.1 |
| 0.03 | 73.2% | 54.2% | 10.1 |
| 0.1 | 69.6% | 54.4% | 9.9 |
| 0.3 | 72.0% | 49.8% | 9.3 |
| 1 (shipped) | 72.4% | 51.6% | 9.3 |
| 3 | 72.6% | 51.0% | 9.6 |

**Refuted.** Certificate rate is flat within noise (69–73% / 50–55%) across a 3,000x range of
starting radius. A *smaller* starting radius costs more mean iterations (14.7 at 0.001
against 9.3 at 1.0), the opposite of what "the radius starts too large" would predict. The initial
radius is not the mechanism.
<!-- radius:end -->

**Hypothesis B — `TrustRegion`'s failures cluster where the curvature is nearly flat.** A small
`|Hessian|` near the mode would make the ratio test `rho` (whose denominator is the predicted
reduction built from that Hessian) numerically fragile — small errors in the actual-vs-predicted
comparison would swing `rho` wildly.

*Test*: median `|final eigenvalue|` (for this single-eta model, the Hessian itself) compared between
`TrustRegion`'s own certificate-missing and certificate-meeting subjects, and against
`DampedNewton`'s meeting group, on the same `seizure_chain` data:

<!-- curvature:start -->
| group | median `abs(H)` |
|---|--:|
| `TrustRegion` certificate-missing (n=138) | 21.6 |
| `TrustRegion` certificate-meeting (n=362) | 20.9 |
| `DampedNewton` certificate-meeting (n=498) | 21.2 |
<!-- curvature:end -->

**Refuted.** All three are statistically indistinguishable. `TrustRegion`'s failing subjects do not
have flatter curvature than its succeeding ones or than `DampedNewton`'s; the curvature magnitude
plays no role either.

<!-- remaining:start -->
**What remains, consistent with every measurement here (not independently confirmed; see "what
was not done" below):** `TrustRegion`'s missing group has a normal final curvature
(median `abs(H)` 21.6) and a final gradient norm close to the `1e-5` tolerance (median `2.2e-4`/`3.8e-4`,
§5.2): the search gets *close* to the mode and then cannot close the last small gap, ending at
median radius `3.6e-12`, at the numerical floor.
<!-- remaining:end -->

This pattern (normal
curvature, near-tolerance gradient, radius-independent, and specific to the one scenario with a
numerically-integrated (`generic_ode`) rather than closed-form prediction) is what one would expect
if `TrustRegion`'s ratio-test acceptance rule (which requires the *actual* objective change to
track the *predicted* quadratic change) becomes unreliable once both quantities are small enough for
the ODE solver's own tolerance-level evaluation noise to dominate them, causing spurious `rho < 0.25`
rejections that keep shrinking the radius with no floor to catch them. `DampedNewton`'s Armijo
accept rule needs only "some" sufficient decrease relative to a *linear* model — a much less
noise-sensitive test — which is consistent with why it does not show the same failure mode.

**What was not done**: this hypothesis (ODE-evaluation noise interacting with the ratio test) was not
independently confirmed — e.g. by varying `generic_ode_solver` tolerance/method
(`GenericOdeSolverPolicy`, `Rodas4Jet` vs `Bdf`) and checking whether `TrustRegion`'s certificate
rate moves with solver precision. That is the natural next falsification test if this is pursued
further, but both of the two cheap, obvious mechanisms have already been ruled out, and the answer
that matters for Gate 1 does not depend on nailing the last mile: no version of "just pick a better
radius" or "the curvature is bad" fixes this, so there is no cheap `TrustRegion`-side fix waiting to
be found either way.

## 9. Gate 2 follow-up: does raising `max_iterations` change the picture?

<!-- budget:start -->
The worst (30 subjects/2 occasions) and best (60 subjects/8 occasions) grid points were rerun at
`max_iterations: 150` (3.75x), same 4 seeds, everything else unchanged
(`reports/evidence.json`'s `scaling_max_iterations_followup`):

| subjects | occ./subj. | `max_iterations` | certificate hits | iteration counts per seed | wall seconds |
|--:|--:|--:|--:|---|--:|
| 30 | 2 | 40 (original) | 0/4 | `[40, 40, 40, 40]` | 36 |
| 30 | 2 | 150 | 0/4 | `[150, 150, 150, 150]` | 134 |
| 60 | 8 | 40 (original) | 2/4 | `[34, 40, 39, 40]` | 373 |
| 60 | 8 | 150 | 2/4 | `[34, 150, 39, 150]` | 935 |

**The confound is resolved, against "needs more outer iterations".** The certificate count is
*identical* at 3.75x the iteration budget, at both the worst and the best design point tested.
The two 60/8 seeds that converge do so in 34–39 iterations, under the original cap, so they were
never budget-constrained; the others make no further progress up to the raised cap. The parameter
medians move by less than the original run's seed-to-seed spread (max minus min of the seed
estimates) for every parameter at both points:

| design | parameter | median at 40 | median at 150 | seed spread at the original cap |
|---|---|--:|--:|--:|
| 30x2 | `CL` | 3.131 | 2.730 | 2.872 |
| 30x2 | `V` | 28.203 | 32.305 | 18.272 |
| 30x2 | `SHIFT` | 2.619 | 2.642 | 0.747 |
| 30x2 | `PI` | 15.785 | 17.175 | 18.404 |
| 30x2 | `T_CB` | -1.267 | -1.386 | 1.804 |
| 30x2 | `T_BC` | -0.741 | -0.586 | 1.070 |
| 60x8 | `CL` | 4.063 | 4.061 | 0.236 |
| 60x8 | `V` | 19.593 | 19.590 | 1.863 |
| 60x8 | `SHIFT` | 2.126 | 2.126 | 0.588 |
| 60x8 | `PI` | 0.103 | 0.055 | 0.903 |
| 60x8 | `T_CB` | -1.138 | -1.138 | 1.421 |
| 60x8 | `T_BC` | -0.946 | -0.946 | 2.001 |
<!-- budget:end -->

This is the outer-fit-level echo of §8's per-subject finding: a plateau the search reaches and then
cannot move past, not a race against a clock. It also sharpens §5.4's chain-logit finding: since
more outer iterations do not help, whatever narrows `PI`'s dispersion between the smallest and
largest design comes from the extra *data* (more occasions, more subjects), not from giving the
same data more time to fit.

## 10. Decision

Both follow-ups narrow the evidence without reversing the recommendation; they close off the two
most obvious objections to it. Issue #203 closed on these recommendations.

- **Gate 1.** Two concrete alternative explanations for `TrustRegion`'s `seizure_chain` weakness
  (initial radius mismatch; flat curvature) were tested and refuted (§8); the honest remaining
  explanation (ODE-evaluation noise interacting with `TrustRegion`'s ratio-test accept rule in the
  terminal fine-convergence regime) was not independently confirmed, but no version of "just
  retune `TrustRegion`" survived testing. **No chain-specific eta-mode search variant is
  warranted.** Keep `DampedNewton` as the default; document the rare certificate
  miss as an expected, cosmetic terminal-precision artifact, not a curvature problem.
<!-- decision-gate-2:start -->
- **Gate 2.** The `max_iterations` confound is resolved (§9): raising it 3.75x changes no
  certificate count, at either the worst or the best design point. **Document as a
  fit-time/design limitation** (the hidden-Markov generality table does), not a design-time
  warning rule: the three chain logits behave too differently under scaling (§5.4) for a single
  simple threshold (subjects, occasions or iterations) to capture, and waiting longer does not
  fix it.
<!-- decision-gate-2:end -->

## Reproducing

```sh
cargo run --release -p mantra-fit --example hidden_markov_eta_search_spike
```

On-demand only; not part of `just validation` (see `justfile`'s
`hidden-markov-eta-search-spike` recipe). `--section trust_region_radius` reruns just §8's sweep;
`--section scaling_max_iterations_followup` reruns just §9's rerun.
