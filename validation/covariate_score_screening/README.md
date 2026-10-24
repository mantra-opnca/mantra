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

The wall time of the screen against the screen with every candidate fitted, per replicate, one
thread per process.

<!-- cost:start -->
<!-- cost:end -->
