# Covariate screening by a score test at a fitted null (issue #85)

`mantra screen-covariates` decides which candidate covariate–parameter terms are worth fitting
before any candidate is fitted. Each candidate is the fitted null package with one
`add_covariate_term` whose coefficients are zero, so its model is the null; it is scored there by
`mantra-information`'s score test: the efficient score `u = s_psi - I_psi,lambda I_lambda,lambda^-1
s_lambda` of its coefficients and their efficient information (the Schur complement against every
free null coordinate), `T = u' I_eff^-1 u` on as many degrees of freedom as coefficients, against a
declared information, with the robust statistic `u' V^-1 u` (`V` the subjects' efficient scores'
outer products) beside it. The reference distribution is the first-order asymptotic chi-square;
whether it is accurate at a given design is issue #195's question. Nothing is fitted unless the
request's `confirm` asks, and then only after the gate, labelled post-selection.

This page is the study that informs the screen's defaults. It simulates populations with numpy (a
closed-form one-compartment IV bolus; nothing of the engine generates data), fits the null with the
default `Rtr`, and screens ten candidates four ways: against the exact observed `LaplaceContinuous`
Hessian (the command's default) with the robust statistic beside it, against the first-order
Fisher-Rao information in its full and block-diagonal variants, and once with every candidate
fitted (`confirm`) for the conventional control, a likelihood-ratio test of each candidate at its
own fit (one forward step of stepwise covariate modelling). Two further candidates are refused by
name in every replicate (a covariate whose declaration admits missing states, and a constant
covariate), so the denominators carry refusals too.

Truth: `CL = 4 L/h`, `V = 20 L`, `omega^2 = 0.09, 0.04`, combined error `0.05 mg/L + 10%`, a 100 mg
bolus. Covariates: weight (log-normal around 70 kg), age (uniform 20–80), body surface area (a
noisy function of weight: the correlated decoy), sex (half and half) and a three-level genotype
whose third level is carried by one subject in ten. Candidates on `CL`: weight as a power (linear on
the log chart), a fractional polynomial `p = 0.5` and a three-knot restricted cubic spline on the
log chart; age linear and spline; body surface area linear; sex and genotype contrasts; and weight
on `V`. The scenarios put on `CL` nothing (rich and sparse sampling), a weight power `0.25`, `0.5` or
`0.75`, a step of `0.4` on the log scale above 85 kg, a sex effect of `0.3` or a rare-genotype effect
of `0.6`.

Produced by `just covariate-score-screening` (on demand, `validation/scripts/covariate_score_evidence.py`,
rendered by `validation/scripts/render_covariate_score.py`); the smoke tier (`README.smoke.md`)
runs in `just validation`. The unit and integration tests that hold the score test to its
independent oracle run every commit (`cargo test -p mantra-information --test score_test`, `-p
mantra-screening --test covariate_score`).

## Findings

The renderer fails if any statement below stops holding for the report it renders.

1. **The information a score test is read against decides whether its size is right.** Under the
   null scenarios the exact Laplace expected information (Monte Carlo over virtual subjects
   simulated at the null) rejects at the nominal rate, rich and sparse. The exact observed Hessian,
   the command's current default, rejects above it, more so on the sparse design. So does the robust
   statistic, which estimates the variance of the efficient score from as many subject scores as
   there are subjects. The block-diagonal first-order information sits at or slightly under
   nominal, and the full first-order information almost never rejects at all.
2. **The full first-order information over-informs a covariate coefficient.** Its statistic is a
   fifth of `2 dNLL`. The first-order law lets the coefficient move the marginal variance through
   `J Omega J'`, and that term carries information the data do not. This is why the reduced
   (block-diagonal) FIM exists in PopED and PFIM. The test
   `the_first_order_form_is_the_exact_expected_information_of_a_linear_gaussian_marginal` shows the
   full variant is still the exact expected information of the first-order law: what fails here is
   the law, not the code.
3. **The observed statistic grows faster than `2 dNLL` as the effect grows.** Its median ratio to
   the likelihood ratio rises from about one at a small weight effect to about two at the large one.
   At a null that misfits a strong effect, the observed Hessian's cross terms carry the residuals'
   pattern. On a small subgroup (the rare genotype) the observed efficient information can even be
   indefinite: those candidates are unqualified and counted, never ridged. The expected forms stay
   between 0.8 and 1.05 of `2 dNLL` in every scenario.
4. **The robust statistic is not robust where few subjects carry the signal.** For the rare
   genotype it falls well short of `2 dNLL`: about six subjects carry the effect, and their scores
   dominate `V`.
5. **The spline's residual finds a non-power shape without fitting it.** Under the step truth the
   spline's residual against the power term rejects in most replicates, about as often as AIC over
   the three fitted forms picks the spline. Under the null it rejects somewhat above nominal,
   because it is read against the observed information (finding 1), and it rises with the size of a
   true power effect for the same reason.
6. **Cost.** On this cheap one-compartment model, the observed screen of ten candidates costs a
   small fraction of fitting them. The Laplace expected screen costs several times the observed one,
   because it simulates and evaluates twenty virtual subjects per subject. The ratio to fitting
   grows with a model's fit cost, which the screen does not pay.

## Decision gates (owner)

- **G1, the default information.** The default is still the exact observed Hessian, as decided
  before this evidence. Findings 1 and 3 favour the exact Laplace expected information, at its
  Monte Carlo cost and with its draws declared. The block-diagonal first-order information is the
  cheap alternative with nearly the same behaviour, but it is first-order.
- **G2, the default gate.** The gate's statistic, alpha and multiplicity are still declared, with
  no default.
- **G3, the attribution's information.** Attribution reads the request's information. Under an
  expected information it inherits that information's calibration (finding 5).

## Research questions recorded here

- The score's Laplace bias at the true null, and the reference distribution and critical values
  beyond the first-order chi-square, belong to issue #195. A score test against the expected
  information is the natural input there.
- Size inflation from picking the best fractional-polynomial power (only `p = 0.5` was screened
  here).
- A null that misfits for another reason (an omitted correlated covariate) changes what
  "unassociated" means. The decoy rows show how often body surface area rides on weight.
- The minimum number of subjects per categorical level for the robust statistic (finding 4).

## Denominators

Every replicate and candidate is counted: null fits that failed or did not converge, refused
candidates, candidates whose evaluation failed, candidates evaluated but not qualified (the null or
the candidate's information not a regular point), and confirmation fits that did not converge.

<!-- denominators:start -->
<!-- denominators:end -->

## Rejection at 0.05

Per scenario and candidate class: the fraction of evaluated candidates each statistic rejects at
0.05, unadjusted, with its Monte Carlo standard error. Under the null scenarios every candidate is
unassociated, so the row is the size; under an effect it is the power for the true candidate, the
rate the correlated decoy is picked up, and the size over the unassociated ones.

<!-- rejection:start -->
<!-- rejection:end -->

<!-- figures:start -->
<!-- figures:end -->

## Agreement with the likelihood-ratio gate

Each score gate against the fitted LRT gate, candidate by candidate, at 0.05.

<!-- agreement:start -->
<!-- agreement:end -->

## The score statistic against `2 dNLL` for the true effect

The median ratio of each score statistic to the candidate's own `2 dNLL` where the latter exceeds
one.

<!-- ratio:start -->
<!-- ratio:end -->

## Form attribution

For weight on `CL`: how often the spline's residual against the power term (on one degree of
freedom) rejects at 0.05, a statement made with no fit, against how often AIC over the three fitted
forms picks the spline.

<!-- attribution:start -->
<!-- attribution:end -->

## Cost

Per replicate and one thread per process, the wall time of the observed screen and of the Laplace
expected screen, against the observed screen with every candidate fitted.

<!-- cost:start -->
<!-- cost:end -->
