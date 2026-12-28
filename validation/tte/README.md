# Time-to-event families and censoring direction

Issue #82, stage 4. A time-to-event (TTE) endpoint scores each subject's event time under a survival
distribution, and a subject with no event by the end of follow-up contributes `-ln S(c)` as a
**right-censored** record. This directory is the evidence that the TTE families, the right- and
interval-censored contributions and the direction-aware simulator are coded correctly.

## What is covered

- **Families** (all `distribution` library families, see
  [`docs/likelihood-library.md`](../../docs/likelihood-library.md)): `exponential`, `weibull`
  (accelerated failure time), `weibull_ph` (proportional hazards, `h(t) = lambda k t^(k-1)`),
  `gompertz` (`h(t) = lambda exp(gamma t)`), `log_logistic` and `lognormal`. `gompertz`, `log_logistic`
  and `weibull_ph` are MANTRA additions; the others are Stan-named. The convenience kind
  `exponential_tte` is unchanged apart from its censoring, which now sits on the `uloq` limit.
- **Censoring direction.** A censored record is `left` (`y < lloq`), `right` (`y > uloq`) or `interval`
  (`lloq < y < uloq`); see [`docs/data-binding.md`](../../docs/data-binding.md). Before this stage
  `exponential_tte` stored its right-censor time in the `lloq` slot, and the simulator treated every
  censored record as left-censored, which for a right-censored event time relabelled a draw as censored
  when it was *earlier* than the censor time: the reverse of the truth.
- **A hazard driven by the trajectory** (issue #387): the `time_to_event` likelihood, whose hazard
  is the endpoint's prediction at every time along the solve; see its section below.
- **Elsewhere** (issue #401): delayed entry, risk gaps, recurrent events, assessed (left- and
  interval-censored) events and competing causes belong to the `time_to_event` likelihood
  ([`docs/model-ir.md`](../../docs/model-ir.md)); the library families here still take none of them.
- **Out of scope** (documented, not silently approximated): CDF-based censoring for families without a closed-form CDF (gamma, beta, Student-t, discrete).

## How the evidence is built

Each scenario is a population with one event-time record per subject, evaluated at `t = 0` right after
an IV bolus so the structural prediction `dose / V` is a constant the survival family reads as its rate
or scale (the executable subset needs one subject-level random-effect block; it sits on the clearance,
which cannot affect a prediction at `t = 0`, so the model has no between-subject variability and the
simulator draws no random effects). Event times come from the production simulator: the exact family
sampler, then direction-aware administrative censoring at a limit `uloq`.

One seed drives every family, and `exponential`, `weibull`, `weibull_ph` and `gompertz` are inverse-CDF
transforms of the same exponential draws, so their Kaplan-Meier gaps coincide; that is expected, not a
copy of one result.

Three independent references, so no comparison is a family checked against itself:

1. **A closed-form hazard** written on the natural scale in the test support (with the quadrature
   normal CDF of `mantra-reference` for the lognormal), compared with the hazard `f/S` recovered from
   the *production expressions* as `exp(-observed_nll + right_censored_nll)`.
2. **The natural-scale survival function and CDF difference of `mantra-reference`**
   (`reference_log_sf`), compared with the production right-censored and interval-censored
   contributions.
3. **A Kaplan-Meier estimator**, implemented twice (in Rust for the assertions, and separately in
   `validation/scripts/plot_tte.py` from the raw stored data) and required to agree, compared with the
   model survival within the Dvoretzky-Kiefer-Wolfowitz bound.

`cargo test -p mantra-fit --test tte_validation` runs these on every commit; `just validation`
regenerates the tables and figures below from `reports/evidence.json` and fails if a tolerance is
violated. What each check would catch:

| check | fails under |
|---|---|
| production hazard vs closed form, and hazard shape | a rate-vs-scale or AFT-vs-proportional-hazards parametrisation slip; a decreasing hazard reported as increasing |
| production survival vs the oracle | a right-censored contribution that is not `-ln S` (for instance the lower tail) |
| interval contribution vs `ln(S(l) - S(u))` | an interval mass that is not the survival difference |
| Kaplan-Meier of simulated data vs model survival (DKW bound) | a simulator that draws from the wrong distribution or censors in the wrong direction |
| inverted-direction negative control exceeds twice the bound | a metric too weak to see the original bug |
| censored fraction vs `S(c)` | a censoring rule that does not follow the survival function |
| Rust vs Python Kaplan-Meier | an error in either estimator |
| recovery fits | a hazard or derivative wrong in a way that only shows through an optimizer |

## A hazard driven by the trajectory (issue #387)

The families above read one prediction per record. A `time_to_event` endpoint instead reads its
prediction as the hazard `h(t)` at every time: the compiler adds the cumulative hazard
`H(t) = int_0^t h` as a state of the subject's ODE, an event at `T` scores `H(T) - ln h(T)` and a
record right-censored at `F` scores `H(F)`, both through the state-reading custom likelihood
(`docs/likelihood-library.md`). The simulator draws `U` on the subject's keyed stream
`time_to_event/<endpoint>` and places the record where `H` reaches `-ln U` on the solver's dense
output, or right-censored at the end of follow-up. What each check would catch:

| check | fails under |
|---|---|
| event or censoring against the oracle, subject by subject | a crossing found on the wrong step, a target of `ln U` or `1 - U`, a follow-up read from the wrong record |
| event time against the oracle | a root left at a step boundary instead of located on the dense output |
| Kaplan-Meier against the marginal survival (DKW) | a simulator drawing from the wrong law, or a random effect not applied to the hazard |
| constant-hazard negative control | a metric too weak to see a simulator that ignored the trajectory |
| recovery, and the control's objective | a likelihood or Monte Carlo metric that cannot see `B`, or replicates that move no event time |

`cargo test -p mantra-engine --test time_to_event` checks the scored contributions against the
closed form `H(t) = H0 t + B A0 (1 - exp(-k t)) / k`, the typed endpoint against the hand-written
state-reading likelihood (bit for bit), the refusals, and thread invariance at 1, 2 and 8 threads;
`cargo test -p mantra-fit --test time_to_event_recovery -- --ignored` is the recovery test.
`just validation` runs the `tte_trajectory_evidence` example and
`validation/scripts/render_tte_trajectory.py`, which fails when a criterion below is not met.

<!-- trajectory:start -->
### Event times against an independent oracle

One replicate of 2000 subjects is simulated by the production simulator: a 100 mg bolus eliminating at `K exp(eta)` (`omega` = 0.1), the hazard `H0 + B A(t)`, follow-up to 48 h. The oracle solves each subject's event time again from the uniform the simulator drew, by quadrature of the hazard and a bracketing root (SciPy), and averages the survival over the random effect by a 60-node Gauss-Hermite rule. Censoring is administrative at one time, so before it the Kaplan-Meier estimate is the empirical survival and the DKW bound (confidence `1 - 0.001`) applies.

| check | value | criterion |
|---|--:|---|
| subjects simulated (seed 20261210) | 2000 | — |
| events / censored at follow-up | 1817 / 183 | — |
| subjects whose event or censoring the oracle reproduces | 2000/2000 | all |
| largest relative event-time error against the oracle | 8.1e-08 | at most 1e-06 |
| Kaplan-Meier gap to the marginal survival | 0.0222 | below the DKW bound 0.0436 |
| the same gap to a constant hazard `H0` (negative control) | 0.613 | above twice the bound, 0.0872 |
| censored fraction / marginal S(48 h) | 0.0915 / 0.1032 | — |
| binomial z of the censored fraction | -1.71 | within ±4 |

### Recovery through the default optimizer

5 data sets of 300 subjects (amounts at 0.5 to 8 h with a proportional error, and the event endpoint), each fitted with the default `rtr` from the start shown, on the Monte Carlo score metric, whose replicates draw event times through the same simulator. The control fits the same data with the hazard held at `H0` (no `B`).

| parameter | truth | start | median estimate | range | criterion |
|---|--:|--:|--:|---|--:|
| `K` | 0.3 | 0.405 | 0.298 (-0.7%) | 0.293 to 0.304 | ±10% |
| `H0` | 0.02 | 0.0156 | 0.02 (+0.1%) | 0.0172 to 0.0208 | ±25% |
| `B` | 0.004 | 0.0054 | 0.00403 (+0.7%) | 0.00389 to 0.00423 | ±25% |
| `PROP` | 0.1 | 0.149 | 0.0991 (-0.9%) | 0.0986 to 0.102 | ±10% |

| seed | events | converged | objective minus objective at the truth | constant-hazard control minus fit (nats) |
|--:|--:|:-:|--:|--:|
| 1 | 267 | yes | -1.32 | 169.0 |
| 2 | 272 | yes | -0.83 | 174.5 |
| 3 | 270 | yes | -1.26 | 172.8 |
| 4 | 268 | yes | -0.27 | 170.2 |
| 5 | 266 | yes | -2.11 | 168.2 |

![Kaplan-Meier against the marginal survival, and recovery](assets/tte-trajectory.png)
<!-- trajectory:end -->

## Why `Rtr` stalled here and what fixed it (issue #200)

The default `Rtr` used to fail to converge for `weibull_ph` and `gompertz` while `Lbfgs` converged for all six
families. It was **not** a candidate-evaluation loop (a rejected candidate already shrinks the radius by 4x)
and not the unidentified clearance direction (`Rtr` converged tightly on the other four families under the
same model). The traces show:

1. The residual block of the trust-region metric is the derivative of `1 / fisher_weight(prediction)` in the
   residual log-coordinate. For `weibull_ph` and `gompertz` the closed-form weight is `1 / lambda^2`, which
   does not depend on the shape parameter (`k`, `gamma`), so that coordinate's entry was exactly zero and only
   the metric ridge (`1e-6`) remained. The other four families' weights depend on their residual parameter,
   so their entry is nonzero.
2. A `1e-6` metric entry makes the Riemannian gradient enormous and a unit radius a huge step in the log
   shape coordinate, so the first candidates overflowed (`exp` of that step fails validation or gives
   non-finite individual parameters) and were rejected (see History for the sizes seen).
3. Once the radius had shrunk, every step was spent along the shape coordinate, whose metric norm is tiny:
   the structural coordinate `V` (metric entry `N`) never moved, and the fit ended at a worse objective than
   `Lbfgs` with a gradient norm that could never reach the certificate. Overriding the entry with any `O(N)`
   value made `Rtr` converge on every fit and reach the `Lbfgs` objective (see History).

The fix: when the residual expected-information block is numerically degenerate
(`residual_metric_is_degenerate`, an entry `<= 1e-10` of the block's largest or of 1, or non-finite), the whole
block is replaced by the **empirical** information `sum_i s_i s_i^T`, with `s_i` the central
finite-difference score of subject `i`'s Laplace NLL in the residual log-coordinates. It is an observed-data
quantity, not an expectation; every switch is counted and reported in `FitResult::boundary_diagnostics`, and
a non-degenerate block is left bit-identical (the four families that already converged reproduce their
previous estimates exactly). `cargo test -p mantra-fit --test tte_validation` requires every `Rtr` fit to
converge and to agree with `Lbfgs`.

Not addressed: the same expected-information block is a variance-component heuristic for every non-Gaussian
family, so where it is nonzero (`weibull`, `log_logistic`, `lognormal`) it is not the family's true Fisher
information for the shape parameter. A closed-form block per family, and the exact expectation under
censoring, remain open under issue #82.

## Limits

- Interval-censored contributions are formed as `ln F(u) + ln(1 - F(l)/F(u))`; far in the upper tail
  (`F(l)` within rounding of 1) they lose relative precision.
- `gompertz` requires `gamma > 0` (a proper distribution); its mean needs the exponential integral and
  is not provided, so `IPRED`/`PRED` diagnostics for it fall back to the prediction itself.
- `log_logistic` has no closed-form mean for `beta <= 1`, so none is offered.
- Expected (Fisher) information is closed-form only for the prediction-bound scale parameter
  (`lambda` of `weibull_ph`/`gompertz`, `alpha` of `log_logistic`); other bindings are `Unsupported` and
  the expected-information consumers reject them.

<!-- evidence:start -->
### Families and hazard shapes

Each row is a survival family driven by the structural prediction `dose / V` (evaluated at `t = 0` after an IV bolus, so it is a constant per dataset). *Shape* is the hazard's behaviour as read off the production expressions, and must equal the expected shape.

| family | true parameters | prediction drives | expected shape | observed shape | administrative censor time |
|---|---|---|---|---|--:|
| `exponential` | beta = 0.25 | `beta` | constant | constant | 6 |
| `weibull` | alpha = 0.75, sigma = 5 | `sigma` | decreasing | decreasing | 8 |
| `weibull_ph` | lambda = 0.06, k = 1.6 | `lambda` | increasing | increasing | 8 |
| `gompertz` | lambda = 0.08, gamma = 0.35 | `lambda` | increasing | increasing | 6 |
| `log_logistic` | alpha = 4, beta = 2.8 | `alpha` | rises then falls | rises then falls | 7 |
| `lognormal` | mu = 1.4, sigma = 0.8 | `mu` | rises then falls | rises then falls | 9 |

### Accuracy and Kaplan-Meier agreement

*Hazard* is the largest relative error of `f/S` from the production observed and right-censored expressions against the closed-form hazard; *S(t)* the largest absolute error of the production survival against the independent oracle; *interval* the error of `-ln P(l < T < u)` against `ln(S(l) - S(u))`. *KM gap* is the largest distance between the Kaplan-Meier estimate of 4,000 event times drawn by the production simulator (seed 20260921) and the model survival; a correct simulator stays below the DKW bound at confidence `1 - 0.001`. *Inverted* re-analyses the same draws with the censoring direction inverted (the former left-only rule applied to a right limit) and must exceed twice the bound, showing the metric can see the bug. *Censored* compares the censored fraction with `S(c)` (binomial z-score, |z| < 4). The Kaplan-Meier curve is recomputed from the raw data by a separate implementation in the plot script and agrees with the Rust curve to the last column.

| family | hazard | S(t) | interval | KM gap | DKW bound | inverted | censored (observed / S(c)) | z | KM Rust vs Python |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `exponential` | 2.2e-16 | 5.6e-17 | 4.4e-16 | 0.0078 | 0.0308 | 0.777 | 0.225 / 0.223 | +0.32 | 1.1e-16 |
| `weibull` | 7.5e-16 | 5.6e-17 | 4.4e-16 | 0.0078 | 0.0308 | 0.759 | 0.241 / 0.241 | -0.01 | 0 |
| `weibull_ph` | 6.5e-16 | 0 | 2.2e-16 | 0.0078 | 0.0308 | 0.812 | 0.194 / 0.188 | +0.89 | 0 |
| `gompertz` | 6.1e-16 | 1.7e-16 | 4.4e-16 | 0.0078 | 0.0308 | 0.806 | 0.199 / 0.194 | +0.70 | 0 |
| `log_logistic` | 1.2e-15 | 2.2e-16 | 1.3e-15 | 0.0100 | 0.0308 | 0.827 | 0.179 / 0.173 | +1.02 | 0 |
| `lognormal` | 1.5e-15 | 3.3e-16 | 4.4e-16 | 0.0082 | 0.0308 | 0.841 | 0.162 / 0.159 | +0.48 | 1.1e-16 |

### Parameter recovery through the production optimizer

Each row simulates 9 independent right-censored datasets (400 subjects each) from the exact family sampler at the true parameters, then refits from a perturbed start with the default `Rtr` (the structural prediction starts 1.5x off, the shape parameter about 2x off). *Converged* counts fits meeting the strict `1e-5` gradient certificate; every fit ended below a gradient norm of `1e-05`.

| family | parameter | truth | start | median estimate | IQR | converged |
|---|---|--:|--:|--:|---|:-:|
| `exponential` | `beta` | 0.25 | 0.167 | 0.251 (+0.5%) | 0.248 to 0.264 | 9/9 |
| `weibull` | `sigma` | 5 | 3.33 | 4.95 (-0.9%) | 4.69 to 5.03 | 9/9 |
| `weibull` | `alpha` | 0.75 | 1.6 | 0.772 (+2.9%) | 0.751 to 0.79 | 9/9 |
| `weibull_ph` | `lambda` | 0.06 | 0.04 | 0.0575 (-4.2%) | 0.0506 to 0.061 | 9/9 |
| `weibull_ph` | `k` | 1.6 | 0.9 | 1.66 (+4.0%) | 1.59 to 1.68 | 9/9 |
| `gompertz` | `lambda` | 0.08 | 0.0533 | 0.076 (-5.0%) | 0.0717 to 0.0799 | 9/9 |
| `gompertz` | `gamma` | 0.35 | 0.7 | 0.377 (+7.8%) | 0.342 to 0.394 | 9/9 |
| `log_logistic` | `alpha` | 4 | 2.67 | 3.98 (-0.5%) | 3.96 to 4.07 | 9/9 |
| `log_logistic` | `beta` | 2.8 | 1.6 | 2.94 (+5.1%) | 2.79 to 3.01 | 9/9 |
| `lognormal` | `mu` | 1.4 | 0.933 | 1.41 (+0.8%) | 1.38 to 1.43 | 9/9 |
| `lognormal` | `sigma` | 0.8 | 1.5 | 0.805 (+0.6%) | 0.785 to 0.815 | 9/9 |

### Optimizer cross-check: `Rtr` against `Lbfgs`

The recovery fits above use the default `Rtr`. `Lbfgs`, which shares no step logic with it, was run on the *same* datasets and starts (nine each). *converged* counts fits meeting the strict `1e-5` gradient certificate, *worst gradient* is the largest final gradient norm, and *median prediction-bound estimate* is compared with the truth and the perturbed start (an optimizer that never moved sits at the start).

| family | truth | start | `Rtr` converged | `Rtr` median | `Rtr` worst gradient | `Lbfgs` converged | `Lbfgs` median | `Lbfgs` worst gradient |
|---|--:|--:|:-:|--:|--:|:-:|--:|--:|
| `exponential` | 0.25 | 0.167 | 9/9 | 0.251 | 9.5e-06 | 9/9 | 0.251 | 2.9e-04 |
| `weibull` | 5 | 3.33 | 9/9 | 4.95 | 2.2e-06 | 9/9 | 4.95 | 5.8e-04 |
| `weibull_ph` | 0.06 | 0.04 | 9/9 | 0.0575 | 6.6e-06 | 9/9 | 0.0575 | 9.0e-04 |
| `gompertz` | 0.08 | 0.0533 | 9/9 | 0.076 | 4.3e-06 | 9/9 | 0.076 | 7.5e-04 |
| `log_logistic` | 4 | 2.67 | 9/9 | 3.98 | 2.0e-07 | 9/9 | 3.98 | 6.9e-04 |
| `lognormal` | 1.4 | 0.933 | 9/9 | 1.41 | 1.0e-07 | 9/9 | 1.41 | 9.5e-04 |

Families where `Rtr` did not converge: none. Before issue #200 was resolved this was `weibull_ph` and `gompertz` (see *Why `Rtr` stalled here and what fixed it* above).


### Figures

![Hazards](assets/tte-hazards.png)

![Survival against Kaplan-Meier](assets/tte-survival.png)

![Parameter recovery](assets/tte-recovery.png)
<!-- evidence:end -->

## History

- 2026-09-21 (4ccd6d5f, issue #200): the stall of `Rtr` on `weibull_ph` and `gompertz` was diagnosed from traces that were never written to a report: a `1e-6` metric entry made the Riemannian gradient `1e5` to `1e6` and a unit radius a step of about `1e3` in the log shape coordinate, so the first four candidates overflowed; overriding the entry with `10` or `400` made `Rtr` converge in 8 to 14 iterations on all 18 fits; superseded by the empirical residual metric described above and the recovery table in the evidence block; see git history at 4ccd6d5f.

<!-- evidence-tier: full -->
