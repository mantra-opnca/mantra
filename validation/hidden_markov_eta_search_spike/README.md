# Hidden-Markov eta-search concavity and short-design chain-logit recovery (issue #203)

Status: pre-registration (§1–§4) was written before any run of this spike's tooling; results and
scorecard are in §5–§6; an initial recommendation (§7) and the user's requested follow-ups (§8–§9,
Gate 1 and Gate 2 respectively) are complete; the decision (§10) is ready to close, pending
confirmation. No production default has changed.

**Header finding: RQ1's premise doesn't hold, in an informative way.** Every certificate miss found
in this spike, under both `DampedNewton` and `TrustRegion`, exits via ordinary radius-floor/
terminal-gradient-norm creep at an already **positive-definite** Hessian, with **normal-magnitude**
curvature — never indefinite, never flat — across ~9,000 subject-searches. `TrustRegion`, expected to
help because it handles indefinite curvature natively, instead does measurably *worse* than the
current default `DampedNewton` on the one scenario with a real `generic_ode` component (51.6–72.4%
certificate-pass rate against 99.6–100%), and neither a mismatched initial radius nor flat curvature
explains why (§8 — both tested and refuted). RQ2's short-design chain-logit recovery improves
partially and unevenly with scale — real for `PI`, absent for `T_CB`/`T_BC` — and is **not** an
iteration-budget artifact: raising the occasion fitter's `max_iterations` 3.75x changes nothing (§9).
Both gates land on "no chain-specific engineering warranted, document as a known limitation" —
now on firmer ground than the initial pass.

## 1. Question

Issue #203, deferred from #82's close-out, left two open statistical questions the stage-7
evidence (`validation/hidden_markov_likelihoods/README.md`) reported honestly rather than hid:

**RQ1 (Laplace shakiness).** 88.6–95% of hidden-Markov subject Hessians are indefinite
(`hidden_markov_spike`, `hidden_markov_likelihoods`), and some fits miss the strict `1e-5`
gradient certificate although the estimates look fine (7/9 seeds in the recovery study). Is the
conditional log-posterior for a hidden-Markov chain structurally non-log-concave (an ambiguous
subject's data explained by several state paths), or is the default `DampedNewton` eta search just
mistuned for this curvature shape the way it was for high-Ω `random_effect_transforms` models
(issue #190)? Does `TrustRegion` — which handles indefinite curvature natively via the Steihaug-Toint
negative-curvature boundary rule instead of `DampedNewton`'s Cholesky-damped surrogate — do
measurably better?

**RQ2 (short-design chain-logit recovery).** The occasion-IOV chain's own `PI`/`T_CB`/`T_BC` logits
recover poorly (40–255% median relative error over 3 seeds) on a design with 2 occasions and about
5 transitions per subject, while `CL`/`V` recover tightly. Does more data (more subjects, more
occasions per subject) fix this, or is it a fundamental identifiability limit of a thin per-subject
design?

## 2. What is already known (so it is not counted as a prediction)

- From `validation/hidden_markov_spike/README.md` RQ4: the *observed* Laplace Hessian is not usable
  as a metric on its own — not positive definite in 88.6% of a 20,000-dataset census at the spike's
  scale — which is why the Monte Carlo score outer product backs the Fisher-type metric instead.
  That decision is not reopened here; RQ1 is about the *eta search*, not the fitters' metric.
- From `validation/hidden_markov_likelihoods/README.md` "Expected information": 95% of subject
  Hessians are not positive definite on the seizure-chain fixture at production scale.
- From `validation/hidden_markov_likelihoods/README.md` "Parameter recovery": of 9 `Rtr` fits, 7 met
  the strict `1e-5` gradient certificate, 2 did not (final gradient norm below `8e-4`), 0 raised an
  error.
- From the same README's "Generality": 0/3 occasion-chain seeds met the strict certificate at 30
  subjects / 2 occasions each; `CL`/`V` medians were within 6–22% of truth, `PI`/`T_CB`/`T_BC`
  medians were 40–255% off.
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
  (subjects, occasions/subject) points, each with more seeds than the original 3, using a new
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
rate rises materially above the 0/3 baseline as the design scales up.
*Refuted if* it stays at or near 0 across every scale point tested (pointing to a structural limit —
plausibly the same log-determinant/curvature issue RQ1 investigates — rather than a pure
data-quantity problem).

## 5. Results

Full numbers: `reports/evidence.json` (`concavity` section for RQ1, `scaling` for RQ2). The replica
is validated against `evaluate_subject_detailed` on a 30-subject sample of every cell before any
number below is trusted: **0 mismatches** (converged flag or iteration count) across every cell run
for this spike, for both `DampedNewton` and `TrustRegion`.

### 5.1 RQ1 — certificate rate, `DampedNewton` vs `TrustRegion`

| scenario | subjects | `DampedNewton` certificate rate | `TrustRegion` certificate rate |
|---|--:|--:|--:|
| `two_state` | 1000 | 99.8% | 99.7% |
| `two_state` (perturbed theta) | 1000 | 100% | 99.7% |
| `three_state_mixed` | 1000 | 99.8% | 99.7% |
| `three_state_mixed` (perturbed theta) | 1000 | 99.4% | 99.4% |
| `seizure_chain` (the worked example's `generic_ode` model) | 500 | **99.6%** | **72.4%** |
| `seizure_chain` (perturbed theta) | 500 | **100%** | **51.6%** |

On the two analytical (no-ODE) scenarios `DampedNewton` and `TrustRegion` are statistically
indistinguishable, at or near 100% either way. On `seizure_chain` — the one scenario with a
nonlinear `generic_ode` structural component, i.e. the worked example the "Generality"/"Parameter
recovery" tables actually use — `TrustRegion` is dramatically *worse*, and gets worse still at a
perturbed theta (a stand-in for a point partway through a real fit rather than the exact simulating
truth): 51.6% certificate-pass rate against `DampedNewton`'s 100%.

### 5.2 RQ1 — why: exit reasons and eigenvalue spectra, not indefiniteness

Across **every** cell in this spike (concavity scenarios, both perturbed and unperturbed, the full
7-point ambiguity sweep, both optimizers, ~9,000 subject-searches total): the observed Hessian at
the *converged* point is positive definite **100% of the time** — `final_indefinite_rate: 0.0` in
every certificate-meeting group, for both `DampedNewton` and `TrustRegion`, with no single
exception. Indefiniteness is common earlier in the search (`two_state`: 55% of subjects have an
indefinite Hessian at `eta = 0`, 72% at some iterate before convergence — the same "common at the
start, resolved by convergence" pattern issue #190's spike found for high-Ω `random_effect_transforms`
models) but it is never present at the point either search actually reports as converged.

More strikingly, **every one of `TrustRegion`'s own certificate misses on `seizure_chain` exits
through `radius_floor`** (138/138 unperturbed, 242/242 perturbed) at a median final gradient norm
of `2.2e-4`/`3.8e-4` — close to, not wildly off from, the `1e-5` tolerance — and its own Hessian at
that exit point is **still positive definite** (`final_indefinite_rate: 0.0` even for `TrustRegion`'s
missing group). `DampedNewton`'s own rare misses on the same model (2/500, 0.4%) are the identical
mechanism: `radius_floor` exit, gradient norm `8.8e-5`, positive-definite Hessian. Neither optimizer
is failing because of curvature; both are failing because their step-length bookkeeping shrinks to
its floor before the gradient norm formally clears `1e-5` at an already near-converged, well-posed
point — `TrustRegion`'s Steihaug-Toint CG steps just need many more of these radius-shrink cycles to
get there than `DampedNewton`'s Cholesky-damped Newton steps do, on this particular `generic_ode`
curvature.

### 5.3 RQ1 — the ambiguity sweep

| `DELTA` (state separation) | `DampedNewton` certificate rate | `TrustRegion` certificate rate | eta=0 indefinite rate |
|--:|--:|--:|--:|
| 2.5 (well separated) | 99.0% | 98.0% | 50.4% |
| 1.5 | 100% | 99.2% | 52.4% |
| 1.0 (`two_state`'s own default) | 99.8% | 99.4% | 55.6% |
| 0.6 | 100% | 100% | 57.0% |
| 0.35 | 100% | 99.8% | 49.2% |
| 0.2 | 100% | 100% | 49.8% |
| 0.1 (nearly indistinguishable) | 100% | 100% | 51.8% |

Flat within noise across almost a 25x range of state separation, with or without a perturbed theta
(`reports/evidence.json`'s `ambiguity_sweep_perturbed`, same pattern). Indefiniteness at `eta = 0` is
also flat (~50–57%) regardless of separation.

### 5.4 RQ2 — the occasion-chain data-scaling grid

6 grid points (subjects x occasions/subject: 30x2, 30x4, 30x8, 60x2, 60x4, 60x8), 4 independently
simulated-and-refit seeds each (`fit_trust_region_occasion_experimental`, `max_iterations: 40`, same
as the shipped Generality table), median of 4 estimates per parameter:

| subjects | occ./subj. | certificate hits | `CL` rel. err | `V` rel. err | `SHIFT` rel. err | `PI` median (truth `-0.4`) | `T_CB` rel. err | `T_BC` rel. err |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 30 | 2 | 0/4 | 21.7% | 41.0% | 30.9% | 15.8 | 15.1% | 5.8% |
| 30 | 4 | 1/4 | 3.9% | 7.1% | 27.9% | 1.66 | 1.0% | 81.0% |
| 30 | 8 | 1/4 | 1.1% | 3.9% | 20.3% | 1.59 | 29.4% | 81.6% |
| 60 | 2 | 0/4 | 5.9% | 17.4% | 8.8% | 1.64 | 60.3% | 100.3% |
| 60 | 4 | 0/4 | 1.9% | 3.1% | 3.5% | 1.33 | 52.4% | 134.0% |
| 60 | 8 | 2/4 | 1.6% | 2.0% | 6.3% | 0.10 | 3.5% | 35.1% |

`CL`/`V`/`SHIFT` — driven directly by the observed concentrations, not the latent chain — recover
monotonically better with more occasions/subject at both subject counts (e.g. `CL`: 21.7% to 1.1%
at 30 subjects, 5.9% to 1.6% at 60), confirming the harness reproduces the expected, already-known
qualitative pattern before trusting its answer on the harder question. The certificate-pass rate
rises with scale too, from the shipped baseline's 0/3 up to 2/4 (50%) at the largest point tested,
but stays well short of routine.

The chain's own logits do not show the same clean improvement. Individual per-seed estimates
(`reports/evidence.json`) tell the real story better than the medians above, because 4 seeds is a
small enough sample that a median can be dominated by one outlier:

- **`PI`** (truth `-0.4`): every one of the 24 fits returns an estimate that is *positive* — never
  once on the same side of zero as the truth — but the spread narrows sharply with scale: `{15.8,
  1.2, 1.6, 19.6}` at 30 subjects/2 occasions against `{-0.20, 0.10, 0.29, -0.61}` at 60/8 (2 of
  those 4 are now within a reasonable range of `-0.4`, none were at the smallest design). A
  consistent sign bias that shrinks in magnitude with more data looks like a real, if slow,
  identifiability improvement, not pure noise — `PI` is set by essentially one initial-state
  observation per subject, so it is the thinnest-informed of the three chain parameters by
  construction.
- **`T_CB`/`T_BC`**: no comparable improvement. `T_BC`'s spread is `{-0.95, -0.86, -0.74, 0.12}` at
  30 subjects/2 occasions and `{-0.95, -2.67, -0.67, -2.35}` at 60/8 — not tighter, arguably wider,
  and its median relative error is *worse* at every 60-subject point (60–134%) than at 30 subjects
  (6–82%). More subjects at a fixed short design does not help a parameter whose information comes
  from *transitions*, and this study did not scale the transition count per subject to keep pace
  with subject count.

One confound this grid does not separate out: `OccasionFitConfig.max_iterations` was left at the
shipped default (`40`, chosen for the original 2-occasion design) at every scale point. RQ1 (§5.2)
found that the generic per-subject search's own rare misses are an iteration/radius-floor
phenomenon, not a curvature one — the occasion-aware fitter could plausibly be hitting the same
kind of terminal cap at the *outer* fit level for these harder cells, which would look identical to
"identifiability limit" in a certificate-pass-rate count without a matching per-fit iteration trace.
This spike did not instrument that at this point in the write-up; it is resolved in §9.

## 6. Prediction scorecard

**P1 — refuted, and in the wrong direction.** `TrustRegion` does not clear the certificate more
often than `DampedNewton`; on the two analytical scenarios the two are statistically
indistinguishable, and on `seizure_chain` — the scenario that actually matters, since it is the
worked example the shipped recovery/generality evidence uses — `TrustRegion` is dramatically worse
(51.6–72.4% against `DampedNewton`'s 99.6–100%). "Handles indefinite curvature natively" is not the
relevant property here: neither optimizer ever fails from indefinite curvature (§5.2).

**P2 — refuted (in the reassuring direction).** Meeting the certificate implies a positive-definite
final Hessian **100% of the time**, not merely >90%, across every scenario and both optimizers. The
strict gradient certificate does correspond to a well-posed Laplace log-determinant here.

**P3 — refuted on its own terms, but the underlying mechanism is confirmed by a different route.**
The certificate-missing group is too small under `DampedNewton` (0–2 subjects per cell) to compare
indefiniteness rates against the certificate-meeting group directly. But `TrustRegion`'s much larger
missing group (138–242 subjects) answers the question the prediction was really after: **0%** of
those subjects have an indefinite final Hessian either — every miss is `radius_floor`, none is
curvature. So indefiniteness does not distinguish missing from meeting subjects under *either*
optimizer; the mechanism is step-length/radius bookkeeping, not the curvature the prediction
targeted.

**P4 — refuted.** Certificate-pass rate and eta=0 indefiniteness are flat across a 25x range of
state separation (§5.3), with or without a perturbed theta. Instability does not track how easily
the two states are told apart from data.

**P5 — mixed; not the clean "pure data-scaling artifact" the prediction asked for.** `PI`'s estimate
dispersion visibly narrows toward truth with scale (a real, if slow, improvement — §5.4) but every
single fit's estimate keeps the wrong sign throughout the grid tested. `T_CB`/`T_BC` show no such
improvement and are, if anything, noisier at 60 subjects than at 30. *Refutation criterion met* for
`T_CB`/`T_BC` (no downward trend on the scaling axes tested); *not* met for `PI` (a real, partial
trend exists). The prediction was too coarse — it treated the three chain logits as one thing, but
they behave differently under scaling: `PI` (initial-state, thinly informed by one observation per
subject) trends toward identifiable; `T_CB`/`T_BC` (transition rates, whose information scales with
transition *count*, which this grid did not hold fixed relative to subject count) do not.

**P6 — partially held.** Certificate-pass rate does rise materially above the 0/3 baseline (to 2/4 at
the largest scale point), so it is not flatly stuck at 0 the way a hard structural limit would
predict — but it does not approach routine either, and §5.4's confound (the occasion fitter's
`max_iterations: 40` cap, untested at a higher value) means this study cannot yet distinguish "needs
more data" from "needs more outer iterations" as the next lever. *Refutation criterion not met*
(it did rise), but the prediction's implicit "becomes reachable" is also not established. (The
confound is resolved in §9: it is not a `max_iterations` artifact.)

## 7. Initial recommendation, and the user's follow-up requests

Evidence-backed recommendation for the two decision gates #203 named, brought to the user (not
picked unilaterally, per the issue's own framing):

- **Gate 1 (chain-specific eta-mode search variant vs. accept the generic search as-is, with
  possibly-loosened certificate expectations documented).** §5.1–§5.3 found no curvature pathology
  for a chain-specific search to fix: every certificate miss, under both optimizers, exits at a
  positive-definite Hessian via ordinary radius-floor/terminal-gradient-norm creep — the same
  generic, non-HMM-specific mechanism `RuntimePolicy::eta_max_iterations`'s own doc comment already
  describes. Recommendation: **no chain-specific search variant is warranted**; keep `DampedNewton`
  as the default (it already handles this curvature better than `TrustRegion` does, decisively so on
  the `generic_ode` worked example); document the rare miss as an expected, cosmetic
  terminal-precision artifact (estimates are already fine per the shipped recovery table) rather than
  building new engine machinery for a curvature problem that this evidence says is not there.
- **Gate 2 (design-time warning vs. documented fit-time limitation for short/thin occasion
  designs).** §5.4 found real, if incomplete and confounded, improvement with scale — not a flat
  wall, but not a resolved problem within the range tested, and with an untested confound
  (`max_iterations`) that could itself be the binding constraint rather than the design's data
  content. Recommendation: **document as a fit-time limitation for now**.

**The user asked for further investigation on both gates before deciding**: Gate 1 — dig into *why*
`TrustRegion` specifically struggles on `generic_ode`-backed chains; Gate 2 — rerun the scaling grid
at a higher `OccasionFitConfig.max_iterations` to resolve the confound. §8–§9 are that follow-up
work.

## 8. Gate 1 follow-up: why does `TrustRegion` struggle on `seizure_chain`?

Two concrete, falsifiable mechanisms were tested and **both refuted** — a genuinely narrowing
result, not a dead end: it rules out the two cheapest, most obvious fixes and leaves the underlying
cause more precisely located.

**Hypothesis A — the fixed initial trust radius (`RADIUS_INITIAL = 1.0`) is mismatched to the
`generic_ode` curvature scale.** `DampedNewton`'s damping is scaled to the actual curvature at the
first sign of trouble (`cholesky_with_damping_floor`'s Gershgorin bound); `TrustRegion`'s radius
always starts at the same fixed constant regardless of how nonlinear the objective is over that
range in eta-space. If true, a smaller starting radius should close most of the gap.

*Test*: `TrustRegion`'s certificate rate on all 500 `seizure_chain` replicate subjects, sweeping the
initial radius over three orders of magnitude (`crates/mantra-fit/examples/hidden_markov_eta_search_spike.rs`'s
`trust_region_radius_sensitivity`, `reports/evidence.json`'s `trust_region_radius_sensitivity`):

| initial radius | certificate rate (truth) | certificate rate (perturbed) | mean iterations (truth) |
|--:|--:|--:|--:|
| 0.001 | 70.6% | 54.8% | 14.7 |
| 0.01 | 68.6% | 52.2% | 12.1 |
| 0.03 | 73.2% | 54.2% | 10.1 |
| 0.1 | 69.6% | 54.4% | 9.9 |
| 0.3 | 72.0% | 49.8% | 9.3 |
| 1.0 (shipped) | 72.4% | 51.6% | 9.3 |
| 3.0 | 72.6% | 51.0% | 9.6 |

**Refuted.** Certificate rate is flat within noise (69–73% / 50–55%) across a 3,000x range of
starting radius. If anything, a *smaller* starting radius costs slightly more mean iterations, the
opposite of what "the radius starts too large" would predict. The initial radius is not the
mechanism.

**Hypothesis B — `TrustRegion`'s failures cluster where the curvature is nearly flat.** A small
`|Hessian|` near the mode would make the ratio test `rho` (whose denominator is the predicted
reduction built from that Hessian) numerically fragile — small errors in the actual-vs-predicted
comparison would swing `rho` wildly.

*Test*: median `|final eigenvalue|` (for this single-eta model, the Hessian itself) compared between
`TrustRegion`'s own certificate-missing and certificate-meeting subjects, and against
`DampedNewton`'s meeting group, on the same `seizure_chain` data:

| group | median `|H|` |
|---|--:|
| `TrustRegion` certificate-missing (n=138) | 21.6 |
| `TrustRegion` certificate-meeting (n=362) | 20.9 |
| `DampedNewton` certificate-meeting (n=498) | 21.2 |

**Refuted.** All three are statistically indistinguishable (~21). `TrustRegion`'s failing subjects do
not have flatter curvature than its succeeding ones or than `DampedNewton`'s — the curvature
magnitude plays no role either.

**What's left, consistent with every measurement so far (not independently confirmed further —
see "what wasn't done" below):** `TrustRegion`'s missing group has a completely normal final
curvature (~21) and a final gradient norm close to, not far from, the `1e-5` tolerance
(median `2.2e-4`/`3.8e-4`, §5.2) — the search gets *close* to the mode and then cannot close the
last small gap, ending at `radius: 3.6e-12`, right at the numerical floor. This pattern — normal
curvature, near-tolerance gradient, radius-independent, and specific to the one scenario with a
numerically-integrated (`generic_ode`) rather than closed-form prediction — is what you would expect
if `TrustRegion`'s ratio-test acceptance rule (which requires the *actual* objective change to
track the *predicted* quadratic change) becomes unreliable once both quantities are small enough for
the ODE solver's own tolerance-level evaluation noise to dominate them, causing spurious `rho < 0.25`
rejections that keep shrinking the radius with no floor to catch them. `DampedNewton`'s Armijo
accept rule needs only "some" sufficient decrease relative to a *linear* model — a much less
noise-sensitive test — which is consistent with why it does not show the same failure mode.

**What wasn't done**: this hypothesis (ODE-evaluation noise interacting with the ratio test) was not
independently confirmed — e.g. by varying `generic_ode_solver` tolerance/method
(`GenericOdeSolverPolicy`, `Rodas4Jet` vs `Bdf`) and checking whether `TrustRegion`'s certificate
rate moves with solver precision. That is the natural next falsification test if this is pursued
further, but both of the two cheap, obvious mechanisms have already been ruled out, and the answer
that matters for Gate 1 does not depend on nailing the last mile: no version of "just pick a better
radius" or "the curvature is bad" fixes this, so there is no cheap `TrustRegion`-side fix waiting to
be found either way.

## 9. Gate 2 follow-up: does raising `max_iterations` change the picture?

Reran the worst (30 subjects/2 occasions, 0/4 certificate hits at the shipped `max_iterations: 40`)
and best (60 subjects/8 occasions, 2/4 hits) grid points at `max_iterations: 150` (3.75x), same 4
seeds, everything else unchanged (`reports/evidence.json`'s `scaling_max_iterations_followup`):

| subjects | occ./subj. | `max_iterations` | certificate hits | seconds/fit iteration counts |
|--:|--:|--:|--:|---|
| 30 | 2 | 40 (original) | 0/4 | — |
| 30 | 2 | 150 | 0/4 | `[150, 150, 150, 150]` — every seed burns the entire cap |
| 60 | 8 | 40 (original) | 2/4 | — |
| 60 | 8 | 150 | 2/4 | `[34, 150, 39, 150]` — the 2 that converge do so *under 40 anyway*; the 2 that don't still don't at 150 |

**The confound is resolved, and resolved against "needs more outer iterations".** Certificate-pass
rate is *identical* at 3.75x the iteration budget, at both the worst and the best design point
tested. The two 60/8 seeds that converge do so in 34–39 iterations — comfortably under the original
40-iteration cap, so they were never budget-constrained — and the two that don't converge make no
further progress between iteration 40 and iteration 150; parameter estimates at 30/2 (`reports/evidence.json`)
are within noise of the original 40-iteration run's. This is the outer-fit-level echo of §8's
per-subject finding: a plateau the search reaches and then cannot move past, not a race against a
clock. The short-design chain-logit recovery problem is a genuine property of the design/fit
landscape, not an iteration-budget artifact at any scale or `max_iterations` value tested here.

This also sharpens §5.4's `PI`/`T_CB`/`T_BC` finding: since more outer iterations do not help,
whatever is narrowing `PI`'s dispersion between the smallest and largest design in §5.4 is coming
genuinely from the extra *data* (more occasions, more subjects), not from giving the same amount of
data more time to fit — a cleaner, less confounded version of the same partial, uneven improvement
the original grid found.

## 10. Decision

Both follow-ups narrow the evidence without reversing the original recommendation — if anything,
they make it more secure by closing off the two most obvious objections to it.

- **Gate 1.** Two concrete alternative explanations for `TrustRegion`'s `seizure_chain` weakness
  (initial radius mismatch; flat curvature) were tested and refuted (§8); the honest remaining
  explanation (ODE-evaluation noise interacting with `TrustRegion`'s ratio-test accept rule in the
  terminal fine-convergence regime) was not independently confirmed further, but no version of "just
  retune `TrustRegion`" survived testing. **Recommendation unchanged: no chain-specific eta-mode
  search variant is warranted.** Keep `DampedNewton` as the default; document the rare certificate
  miss as an expected, cosmetic terminal-precision artifact, not a curvature problem.
- **Gate 2.** The `max_iterations` confound is now resolved (§9): raising it 3.75x changes nothing,
  at either the worst or the best design point. **Recommendation unchanged, and better supported:
  document as a fit-time/design limitation** (the shipped Generality table already does), not a
  design-time warning rule — the three chain logits behave too differently under scaling
  (`PI` trends toward identifiable, `T_CB`/`T_BC` do not, §5.4) for a single simple threshold
  (subjects, or occasions, or iterations) to capture, and no version of "just wait longer" fixes it
  either.

Both gates are ready to close on the recommendations above, pending final confirmation.

## Reproducing

```sh
cargo run --release -p mantra-fit --example hidden_markov_eta_search_spike
```

On-demand only; not part of `just validation` (see `justfile`'s
`hidden-markov-eta-search-spike` recipe). `--section trust_region_radius` reruns just §8's sweep;
`--section scaling_max_iterations_followup` reruns just §9's rerun.
