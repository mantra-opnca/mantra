# Segmented IOV with inferred breakpoints (issue #293)

Status: **stages 1 and 2 and the engine IMM implemented (issue #293, 2026-12-03). Stage 3 is a research evaluator only: gate G3 (2026-12-03) declined to ship it after RQ5 found its Laplace term over the cut times not qualified.**
Gate G0 (2026-12-02) froze the grammar of section 2 and the declared `inadmissible_count` rule of
section 3, and chose to build the sequential IMM as an engine analysis as well as the independent
comparator (section 10). Gate G1 made the exact occasion closure opt-in for ordinary occasion fits
(`validation/occasion_exact_closure`). The owner reviewed gate G2's core calibration evidence on
2026-12-03 (section 8, `validation/segmented_iov`).

## Using it

```sh
mantra inspect-segmentation MODEL EVENTS --segmentation-request REQUEST [--top N]
mantra fit MODEL EVENTS --segmentation-request REQUEST
```

`inspect-segmentation` evaluates the analysis at the model's parameters
(`mantra.segmentation-report/v1alpha1`). For each subject it reports:

- the candidates, with `boundary_support = compiled_record_cuts`;
- the configurations by count;
- the prior and posterior of `K`;
- cut inclusion probabilities;
- the top segmentations with cumulative mass;
- the entropy;
- the best segmentation, with its ties and its gap to the mixture;
- each declared series event's cut mass (descriptive).

`mantra fit` routes a model with an `inferred_occasion` block to the segmented fit (`rtr` only, an
exact-Hessian trust region scored on the objective itself). The result carries:

- the same report at the estimate;
- under the mixture, the uncertainty: the inverse of the objective's observed Hessian
  (`mantra.segmented-uncertainty-report/v1alpha1`), qualified only where that Hessian is positive
  definite with full numerical rank. A fitted count law is an estimate like Omega: the report takes
  the model with the law the fit wrote, inside the simplex or on a face, and refuses one whose
  kind, length or `max_breakpoints` differs from the source's (issue #458);
- a boundary diagnostic naming each Omega, Pi or residual coordinate that the data do not inform
  (issue #278's rule in chart units). The objective has no expected information, so the rule reads
  its empirical information at the estimate, the outer product of the subjects' own scores of the
  objective. A log-variance score is `2v` times the variance's, so a collapsing variance's entry
  falls as `v^2`, as the expected information's does. The observed Hessian's falls only as `v`, and
  a fit stopped on its gradient leaves it above the floor.

Refused by name:

- the fit without a request;
- a request beside any other plan;
- every other optimizer;
- draws, the dOFV check, SIR, an uncertainty ensemble, the covariate score test and
  `fit-pipeline`.

An observed occasion rule (`RandomEffectLevel::Occasion(OccasionRule)`, [`model-ir.md`](model-ir.md))
re-draws the occasion effect `kappa` at boundaries read from the events: a dose, a series value, a
tag. This page adds an **inferred occasion process**: within a subject the occasion effect is
piecewise constant, switching at up to `Kmax` boundaries that are not observed. The number and the
positions of the boundaries are latent, carry a declared prior, and are integrated out. Selecting one
segmentation per subject and treating it as known is a different analysis, with a different name
(section 6).

The capability is for an abrupt, unobserved change of a kinetic parameter (critical illness,
transplantation, immunogenicity). A smooth time trend and a time-varying covariate model answer
other questions, and nothing selects among the three automatically.

## 1. Decision record: retrospective segmented mixture versus sequential IMM

The closest pharmacometric precedent is Bayard and Jelliffe's (2004) sequential interacting
multiple-model (IMM) Bayesian method, evaluated by Macdonald et al. (2008) on gentamicin and
vancomycin in cardiothoracic surgery. The two estimands differ, and the record compares them before
the grammar is frozen.

| | Retrospective segmented mixture (`SegmentedIovMixtureLaplace`) | Sequential IMM |
|---|---|---|
| Latent state | Per subject: the segmentation `S = (K, cuts)`, the subject effect `eta`, and one occasion effect `kappa_s` per segment. `eta`, `kappa` continuous Gaussian (`Omega`, `Pi`). | Per subject and update: the index `j` of the active support point of a discrete population distribution (a full individual parameter vector). No continuous random effect. |
| Update index | None: the whole analysis record of the subject at once. | The declared update grid (each observation, or each dosing interval). |
| Law of change | `p(K)` declared (fixed or fitted), cut sets uniform given `K` over the admissible set (section 3). At most `Kmax` changes. | A transition matrix `pi_jl` between support points per update (Bayard–Jelliffe: stay with `1 - p_jump`, jump otherwise). No bound on the number of changes. |
| Information set | Every record of the subject (smoothing). | The records up to the update (filtering); prediction of the next record. |
| Objective | Population marginal likelihood: `sum_i log sum_S p(S) int p(y_i, x | S) dx`, each integral by the occasion Laplace approximation, the outer sum exact. | None for the population; per subject a recursive filter. The PK state is mixed across models at every update (IMM's approximation of the full history tree). |
| Population parameters | Fitted: fixed effects, `Omega`, `Pi`, residual error, and `p(K)` when declared `truncated_categorical`. | Frozen: the support (from an NPAG fit) and the transition matrix are inputs. |
| Posterior objects | `P(K \| y_i)`, cut inclusion probabilities, top configurations, segment-conditional modes, a parameter covariance that includes segmentation uncertainty. | Filtered `P(j_t | y_1..t)`, the filtered parameter trajectory, one-step-ahead predictive densities. |

**Decision (G0, 2026-12-02).** Both estimands are built, each under its own name; neither stands
in for the other.
- `SegmentedIovMixtureLaplace` is the population objective. It answers the issue's question (how
  many bounded abrupt changes, and where, in a population fit) on MANTRA's population-analysis
  surface.
- The sequential IMM is an engine analysis, `mantra imm` (section 10). It filters each subject over
  a frozen discrete population support with a declared update grid and transition law, fits no
  population parameter, and is never an objective of `mantra fit`.
- An **independent comparator** of the IMM, `validation/segmented_iov/scripts/imm_reference.py`
  (Python), checks the engine analysis and enters RQ4. It shares serialized types and fixtures only.

**When the online estimand is the right one.** IMM answers "what are this patient's parameters
now, given what has been seen so far", which is the question of a dose adjusted during therapy. It
needs no bound on the number of changes and uses no future record. The retrospective mixture
answers "did this subject's clearance change, how often, and where, and what are the population
parameters given that it may have": a question asked of a finished study. A comparison of the two
states each one's information set: a smoothed posterior is never scored against a filter as if both
had seen the same records (section 8).

## 2. Model declaration

The model package names the segmented block, its bound and its laws. A new level of a
random-effect block, distinct from `occasion` (an `OccasionRule` means a boundary observed from an
event rule and keeps that meaning):

```json
{
  "id": "iov_cl",
  "effects": ["KAPPA_CL"],
  "covariance": [[0.04]],
  "level": {
    "inferred_occasion": {
      "max_breakpoints": 2,
      "count_law": {"kind": "fixed", "probabilities": [0.6, 0.3, 0.1]},
      "location_law": {"kind": "uniform_over_admissible_cut_sets"},
      "inadmissible_count": "renormalize"
    }
  }
}
```

- `max_breakpoints` is a bound, not a complexity penalty.
- `count_law` is required. It is either:
  - `fixed`: `Kmax + 1` probabilities summing to one;
  - `truncated_categorical`: an `initial` probability vector, then fitted on the additive-log-ratio
    simplex chart (the population mixture's) of the counts of positive probability, the last of
    them the reference. A zero holds a count on a face of the simplex (see "The count law on a
    face" below).

  No uniform, AIC, BIC or per-break default exists.
- `location_law` is required. Its one kind in the first stage is
  `uniform_over_admissible_cut_sets`.
- `inadmissible_count` is required (section 3).

The block's effects are read by ordinary `random_effect` leaves. The compiled expressions decide
which individual parameters they drive; no evaluator recognizes `CL` or another id. Compiled, the
block is the plan's occasion block with `boundaries: Inferred(..)` in place of an observed rule, so
the kernels' occasion loops run it unchanged, and every entry point that rebuilds schedules from an
observed rule refuses it by name.

**Refused alongside an inferred block, by name:**
- an observed occasion block;
- a period block;
- `iov_lumped`;
- `population_mixture`, and so a FREM cell table;
- a group tier;
- a `hidden_markov_likelihood`;
- model events and moving switches (until section 7's engine work lands).

## 3. The prior over segmentations

The analysis request (section 4) gives each subject `i` a finite set of candidate cuts and the
admissibility controls. `A_i` is the set of counts `k <= Kmax` with at least one admissible cut set,
and `N_{k,i}` is how many admissible cut sets have `k` cuts. Under `inadmissible_count: renormalize`:

```text
log p(S | psi) = log p_K - log N_{K,i} - log sum_{k in A_i} p_k
```

- **Renormalizing.** A count with no admissible cut set has zero mass by construction (its segments
  could not meet the declared minimum support), and the law is renormalized over the counts that
  remain. That keeps the prior proper.
- **The trade-off, stated:** the effective prior on `K` depends on the subject's design. A subject
  with three samples cannot have two changes, so its `p(K)` is the declared law conditioned on
  `K <= 1`. Simulation draws from the same conditional law, so the generative model and the
  likelihood agree.
- **The alternative:** `inadmissible_count: error` refuses, by subject and count, any subject for
  whom a count of positive declared mass has no admissible cut set.
- **No admissible state:** a subject with no admissible state of positive mass is an error under
  either choice.
- **Numerical failure:** a segmentation that fails numerically (no mode, a conditional Hessian with
  no Cholesky factor at the mode) fails the subject by name. It is never dropped and the rest
  renormalized.

## 4. The analysis request: `mantra.segmentation-request/v1alpha1`

Candidate cuts are not observations and do not masquerade as series changes. They are declared in a
request beside the model and events, with two separately hashed sections.

**`support`.** It holds the candidate rule and the admissibility controls.

The candidate rule is one of:
- the positions between adjacent compiled records of declared kinds;
- explicit per-subject positions.

A cut is a position in the subject's compiled record order `(time, order, source_row)`: the first
record of the new segment.

The admissibility controls are:
- minimum records per segment;
- minimum included observations per segment;
- an optional minimum elapsed time between cuts;
- an allowed start/end window;
- whether a segment with no included observation (carry-over only) is admissible;
- the cap on `sum_{k=0..Kmax} C(M_i, k)` configurations per subject.

Exceeding the cap refuses the analysis, naming the subject, its candidate count `M_i`, `Kmax` and
the required count. The cap is never met by truncating to the first states.

**`analysis`.** Either `mixture` (the objective of section 5) or `profile_map` (section 6).

The report echoes every candidate with its provenance and states
`boundary_support = compiled_record_cuts`: this stage cannot place a change inside an event-free
interval, and it does not invent a midpoint.

## 5. The objective `SegmentedIovMixtureLaplace`

For an admissible segmentation `S` with `K` cuts, the latent vector is
`x_S = [eta; kappa_0; ...; kappa_K]`, with prior `Omega ⊕ (I_{K+1} ⊗ Pi)`. A schedule is built
from the cuts (`SubjectOccasionSchedule::from_cuts`), and the occasion-aware kernel runs it with the
compartment state carried across every cut.

```text
L_i(theta, psi) = sum_{S in S_i} p(S | psi) * Laplace_S(theta)
-log L_i        = -log_sum_exp_S [ log p(S | psi) - nll_S(theta) ]
```

Each `nll_S` is the occasion Laplace term at its own conditional mode, of its own dimension. The
outer sum is exact over the declared finite support, so the objective is a mixture of
dimension-specific Laplace approximations, and it is never called `LaplaceContinuous`.

**Segment semantics.**
- A cut switches the active occasion effect. It resets no compartment state, dose history,
  covariate, residual state or subject effect.
- Propagation to the cut uses the outgoing segment's parameters; the cut record and every later
  record use the incoming segment's.
- The first segment has an ordinary occasion draw.
- Record states (missing, censored, excluded, aggregate, dose, observed) are unchanged.

**Derivatives.**
- Each configuration's term uses the exact occasion closure: the gradient and Hessian of the
  conditional term and of `0.5 log det H`, in the basis that moves with `Omega`'s and `Pi`'s charts.
- The mixture is combined by the exact log-sum-exp chain rule. `P_S` is the posterior configuration
  probability and `g_S`, `H_S` are the derivatives of `-log [p(S) Laplace_S]`:

  ```text
  g = sum_S P_S g_S
  H = sum_S P_S H_S - sum_S P_S (g_S - g)(g_S - g)^T
  ```

  The dispersion term is part of the Hessian, and leaving it out is a tested mutation. The count
  law's coordinates enter through `log p(S | psi)`, including the renormalization of section 3.

**Order and parallelism.** Configurations are enumerated canonically (`K` ascending, then cut sets
lexicographically) and folded in that order inside each subject's task. Subjects are mapped through
`mantra_exec` and reduced by the policy's `Accumulator`. Thread and lane counts change no bit in
`strict` mode.

**The count law on a face.** A fitted count law's minimum can put zero mass on a count: a
`Kmax` above what the data support, or a truth with no change. The additive-log-ratio chart has no
point there. A fit in it moves the probability towards zero for its whole budget and ends
unconverged; this happened to 67 of 100 base-scenario fits at `Kmax = 3` in
`validation/segmented_iov` before the rule below.

At fixed `theta` the law only reweights each subject's per-count terms
`m_iK = ln[(1/N_iK) sum_{|S| = K} exp(-nll_S)]`:

```text
f(p) = sum_i [ -ln sum_K p_K exp(m_iK) + ln sum_{K in A_i} p_K ]
```

This is convex in `p` under `inadmissible_count: error`. The fitter (`mantra-fit`'s
`segmented_count_face.rs`) handles the face in five steps:

1. **Find the law's minimum at each accepted point.** At every accepted point it finds that
   minimum over the current support by its support: Newton's method in each subset's own chart.
   It keeps the smallest value whose interior minimum converged and whose KKT condition holds:
   `df/dp_j >= 0` for every count it leaves at zero.
2. **Switch to the face.** Where that minimum drops a count, the episode ends
   (`support_changed`). The next episode continues from that minimum in the chart of the face, with
   the dropped count's probability held at zero. Episodes share the one iteration budget.
3. **Check the held counts at convergence.** At a converged point on a face, every held count's
   segmentations are evaluated once; the Laplace terms do not depend on the law. Each held count's
   KKT derivative is recorded. A negative one, beyond rounding (`1e-8` per subject), puts the
   count back. Each episode starts from the law's own minimum at the point the last one
   reached, so the objective only falls from one episode to the next. A support that comes back is
   legitimate: a count dropped at a poor early point is put back by its derivative at the face's
   optimum. A support that comes back with no decrease since it was last left is a cycle, and it
   ends the fit unconverged, by name. Four episodes per count are the backstop.
4. **Name the face in the result.** The result's `count_law_face` lists the support, every held
   count's derivative and the episodes. A boundary diagnostic says that the estimate, its report
   and its uncertainty are conditional on the face. The uncertainty report's coordinates are the
   support's log ratios.
5. **Write the face into the model.** The fitted model writes the zero into
   `truncated_categorical.initial`, which accepts it.

## 6. The profile analysis `SegmentedIovProfileMap`

```text
max_{S in S_i} [ log p(S | psi) + log Laplace_S(theta) ]
```

This is a comparator and an initializer, never the marginal objective:
- At a fixed `theta`, `inspect-segmentation --analysis profile_map` enumerates every configuration
  (so search coverage is complete or refused by the cap). It reports each subject's argmax, the ties
  within the evaluation error, and the gap to the log-sum-exp.
- Its fit alternates a bounded number of times: select, fit with each subject's support reduced to
  its selection, reselect, and report cycles.
- The result is tagged `segmentation_treatment: selected_at_estimate`.
- Every uncertainty, information, SIR, exploration and geometry entry point refuses it by name. A
  covariance conditional on selected segmentations is never a qualified marginal report.

## 7. Continuous ordered breakpoint times (Stage 3), `SegmentedIovOrderedTimeLaplace`

For a fixed `K`, the cut times are continuous latent coordinates. To keep every Laplace block's
prior Gaussian, they are a declared pushforward of Gaussian latents `u ~ N(0, I_K)`:

```text
window [a, b], minimum separation delta, L' = (b - a) - (K + 1) delta > 0
v_k   = Phi(u_k)
y_1   = L' (1 - (1 - v_1)^(1/K))
y_k   = y_{k-1} + (L' - y_{k-1}) (1 - (1 - v_k)^(1/(K-k+1)))
tau_k = a + k delta + y_k
```

- **Prior on the times.** This maps `N(0, I_K)` exactly onto the uniform order statistics on the
  restricted window, the continuous limit of Stage 1's uniform location law. The density of `tau`
  given `K` is `K! / L'^K` on the domain `tau_k - tau_{k-1} >= delta` (with `tau_0 = a`,
  `tau_{K+1} = b`), and it is reported. The integral is taken in `u`, so the Jacobian is that of the
  map.
- **Separation and window.** `delta` is a declared domain restriction, not an optimizer epsilon. A
  count with `L' <= 0` is inadmissible under section 3's rule.
- **The window.** It is declared in the request from an anchor (the state start or the first dose)
  to the last record.
- **Engine.** Each `tau_k` is a moving switch of the occasion loops: the active `kappa` changes at
  `tau_k` while the state flows on. For `generic_ode` the derivative through `tau_k` is carried
  exactly at every order by flow composition (`switch_jumps::flow`); the closed-form kernels re-seed
  at the moving instant (`Elapsed::Dual`).
- **Collisions.** A trial `tau_k` on a source record is refused unless the request declares the
  side.
- **Kinks.** The density is continuous but kinked in `tau` where a cut crosses a sample time. A mode
  at a kink reports both one-sided curvatures and is not qualified.
- **Summing over K.** `K = 0..Kmax` are summed by the same log-sum-exp core, each at its own latent
  width; no inactive dummy breakpoint sits in a fixed-width Hessian.
- **Timing modes.** Searches are seeded from Stage 1's top configurations. Separated timing modes are
  named. Laplace around one of several important modes is not qualified; the reference is adaptive
  Gauss-Hermite in `u` and, for `K <= 2`, an independent numerical integral over `tau`.
- **Separate result.** Stage 3 never overwrites a Stage 1 result under Stage 1's name.

**As built (2026-12-03; gate G3 pending).** The owner chose to **desugar** each count rather than
add a moving switch to every occasion kernel loop. `crates/mantra-engine/src/ordered_time.rs`:

- lowers the component to the `generic_ode` it solves;
- builds one subject-level block: the original effects, the occasion block repeated `K + 1` times as
  `same` replicas of its first copy, and the `u_k` at unit variance, held;
- rewrites every read of an occasion effect as the nested `select` on the time clock;
- builds the cut times from the bijection over per-subject window covariates.

The moving switch's exact derivatives and its collision refusal are then issue #303's. With no cut,
the desugared model is Stage 1's no-cut model to `1e-8` (`crates/mantra-information/tests/
ordered_time.rs`). `mantra inspect-segmentation --ordered-time` evaluates it from seeded searches
and reports, per count:

- the best mode's Laplace term and cut times;
- the failed seeds;
- the separated timing modes;
- whether the mode sits on a record.

There is no fitter. **Gate G3 (2026-12-03): not shipped.** `--ordered-time` stays a research
evaluator, unqualified, with no fitter; Stage 1 is the production objective. Where continuous change
times matter, declare every record a candidate: with dense sampling Stage 1's exact enumeration over
the record grid approximates the continuous law (below). **RQ5** (`validation/segmented_iov`
section 7) found the Laplace term in the cut times **not qualified**. Against the exact integral over
them on a linear-Gaussian fixture, it errs by up to 1.28 nats in a count and 0.34 in a subject's
mixture, at sparse and dense sampling alike. Three-node adaptive Gauss-Hermite does no better. The
timing posterior is broad and kinked at the records, and counts of two have separated modes. Where
sampling is dense, Stage 1's enumeration over the record grid is within 0.07 nats of the exact
continuous mixture.

## 8. Research questions and gates

- **RQ1 (gate G1).** The exact occasion closure against the finite-difference log-determinant
  gradient and the SR1 curvature: accuracy against finite-difference oracles to small `Pi` pivots,
  fit trajectories, and cost by `K`. **Answered** (`validation/occasion_exact_closure`):
  - the exact gradient is good to about `1e-10` where the finite difference is good to `1e-7`;
  - the exact Hessian holds to a `Pi` pivot of `1e-9`, where the held-factor conditional Hessian
    fails from `1e-5`;
  - the exact pass is cheaper up to about seven occasions.

  **Gate G1 (closed 2026-12-02):** opt-in (`mantra fit --occasion-logdet exact`); the ordinary
  occasion default is unchanged.
- **RQ2.** How many configurations realistic designs admit, and the cost by `K`: what cap a user
  should expect to declare.
- **RQ3 (gate G2).** Calibration by simulation and estimation:
  - false positive and negative rates for `K > 0`;
  - coverage of cut inclusion probabilities;
  - recovery of `p(K)` and of the kinetic parameters, with interval coverage.

  The grid varies cohort size, samples per segment, effect size, `Pi`, residual error, irregular
  sampling and censored records. A generating process beyond `Kmax` must show as mass at the cap and
  lack of fit.
- **RQ4 (gate G2).** The retrospective mixture against the independent IMM. Both are scored by
  one-step-ahead predictive log score, trajectory error, detection delay and false switching, each
  under its own information set. The IMM runs under varied support construction and jump
  probabilities, on a variable-renal-function analogue motivated by the published
  gentamicin/vancomycin study, with no claim of reproducing its patient-level results.
- **RQ5 (gate G3).** When the Laplace approximation over continuous cut times is qualified against
  the finite grid and a higher-fidelity integral (kinks, multimodality), and therefore for which
  designs Stage 3 ships.

## 9. What is not claimed

- No automatic replacement of an observed occasion rule.
- No unbounded change count.
- No PELT or other pruning: the objective is not a sum of segment costs (carried state, the shared
  `eta`, the joint log-determinant). A future pruned or approximate search gets its own name and
  reports the mass it discarded.
- No clinical dose recommendation from an inferred change.
- No NONMEM or FOCEI compatibility.

## 10. The sequential IMM analysis (`mantra imm`)

`mantra imm MODEL EVENTS --imm-request R` filters each subject independently. It is an analysis of
a frozen population, not a fit.

**Request: `mantra.imm-request/v1alpha1`.**
- `support`: a `mantra.support-distribution/v1alpha1` artifact, named by digest. Its `effects` must
  equal the plan's subject effects. Each support point is a complete individual parameter vector
  through the plan's own expressions and the subject's covariates.
- `update_grid`: `each_observation` or `each_dose_interval`, declared, never defaulted.
- `transition`: `stay_or_jump {p_jump}` (stay with `1 - p_jump`, otherwise jump uniformly to another
  point, Bayard–Jelliffe's form) or an explicit row-stochastic matrix. `p_jump = 0` is the
  sequential multiple-model filter without interaction.
- The residual error is the package's.

**The filter.** At update `t`, for each support point `j`:
1. **Mixing.** The mixing probabilities are
   `mu_{l|j} ∝ pi_{lj} mu_l(t-1)`, and the initial compartment amounts are mixed:
   `x0_j = sum_l mu_{l|j} x_l(t-1)`. This is IMM's approximation of the history tree, and it is named.
2. **Propagation.** `x0_j` is propagated under point `j`'s parameters through the events of the
   interval.
3. **Scoring.** The interval's records are scored, giving `Lambda_j`.
4. **Update.** `mu_j(t) ∝ Lambda_j sum_l pi_{lj} mu_l(t-1)`.

**Reports.** The report (`mantra.imm-report/v1alpha1`) holds, per subject and update:
- the filtered probabilities over the support;
- the filtered mean and quantiles of each individual parameter;
- the one-step-ahead predictive log density of the next interval's records, before they are seen.

A record state other than observed is handled as the likelihood library handles it: censored records
by their tail, excluded and missing ones not scored. A failed propagation fails the subject by name;
it is never dropped.

**Engine (`mantra-engine`'s `imm.rs`).** The propagation from supplied amounts is built from the
kernels' own value loops rather than written again. Each interval after the first is a subject of
its own:

- it starts at the previous update (`StateStart`), with the mixed amounts as the plan's declared
  initial state (literal `initial_state` values on a working copy of the plan);
- the series in force at the update are restated there;
- an infusion still running is re-expressed from the update with its remaining amount and length;
- a recorded lag still pending is carried over.

Its records are scored by the plan's own observation term
(`zero_variance::observation_nll_at_eta_or_zero_density`). The amounts at its end are read by a
probe (`TrajectoryPoint::state`), so a dose, an infusion and a record mean in the filter what they
mean everywhere else.

Refused by name:

- occasion, period and group levels;
- a population mixture;
- model-triggered events;
- model-sourced dose quantities;
- clocks, whose anchors before an update would be lost;
- `iov_lumped`;
- a kernel whose state includes an absorption dose history.

Subjects run on the subject axis and each subject's points in order, so the report is bitwise
thread-invariant. With one support point and no jump, the summed predictive log densities equal the
subject's whole-record log-likelihood to rounding: the restart is exact. That holds for boluses, an
infusion across an update, a pending lag and an oral depot (`crates/mantra-engine/tests/imm.rs`).
`validation/segmented_iov` section 6 holds it against the independent `imm_reference.py` and
compares it with the segmented mixture (RQ4).

## References

- Bayard DS, Jelliffe RW. A Bayesian approach to tracking patients having changing pharmacokinetic
  parameters. J Pharmacokinet Pharmacodyn. 2004;31:75–107.
- Macdonald I, Staatz CE, Jelliffe RW, Thomson AH. Evaluation and comparison of simple multiple
  model, richer data multiple model and sequential interacting multiple model (IMM) Bayesian analyses
  of gentamicin and vancomycin data collected from patients undergoing cardiothoracic surgery. Ther
  Drug Monit. 2008;30:67–74.
- Tatarinova T et al. Two general methods for population pharmacokinetic modeling: non-parametric
  adaptive grid and non-parametric Bayesian. J Pharmacokinet Pharmacodyn. 2013;40:189–199.
- Muggeo VMR, Atkins DC, Gallop RJ, Dimidjian S. Segmented mixed models with random changepoints.
  Statistical Modelling. 2014;14:293–313.
- Fearnhead P. Exact and efficient Bayesian inference for multiple changepoint problems. Stat
  Comput. 2006;16:203–213.
- Killick R, Fearnhead P, Eckley IA. Optimal detection of changepoints with a linear computational
  cost. JASA. 2012;107:1590–1598.
