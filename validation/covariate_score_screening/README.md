# Covariate screening by a score test at a fitted null (issue #85)

`mantra screen-covariates` decides which candidate covariate-parameter terms are worth fitting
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
default `Rtr`, and screens ten candidates five ways: against the exact observed `LaplaceContinuous`
Hessian with the robust statistic beside it; against the Laplace expected information's score outer
product over twenty virtual subjects per subject (the command's default since G1 below); against the
first-order Fisher-Rao information in its full and block-diagonal variants; and once with every candidate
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
   small fraction of fitting them. The Laplace expected screen, with twenty virtual subjects per
   subject, costs about as much as fitting all ten. It reads each virtual subject's score from the
   implicit adjoint gradient alone (`laplace_expected_score_information`: one adjoint solve per
   subject, no observed Hessian), which more than halved it against the full closure. Its cost
   scales with draws times subjects times candidates, not with a fit's iterations, so it gains on
   models whose fits are dearer. Writing every candidate into one package (`evaluation: envelope`)
   gives the same statistics. It simulates and audits the virtual population once instead of once
   per candidate, which makes it the faster evaluation for this form. Per-candidate evaluation
   stays the default because it keeps one candidate's failure from touching the others.

## Decision gates (owner)

- **G1, the default information: decided (2026-10-24).** The owner chose the Laplace expected
  information's score outer product (findings 1 and 3) as the screen's default: twenty virtual
  subjects per subject, seed 85, issue #271's audit at 0.3, each written into the report. The
  owner also asked for the score-only path (finding 6). The observed Hessian, the robust statistic
  and both first-order forms stay available, each declared.
- **G2, the gate.** The gate's statistic, alpha and multiplicity stay declared, with no default.
- **G3, the attribution's information.** Attribution reads the request's information, so under
  the default it is read against the expected information (finding 5's observed-information
  inflation does not apply to it).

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
| scenario | subjects | samples | effect on CL (log scale) | null fits converged | evaluated | unqualified | refused | evaluation failed | confirm fits not converged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `null` | 60 | 7 | none | 100/100 | 900 | 0 | 200 | 0 | 0 |
| `null_sparse` | 30 | 3 | none | 100/100 | 900 | 45 | 200 | 0 | 0 |
| `power_025` | 60 | 7 | wt_power 0.25 | 100/100 | 900 | 0 | 200 | 0 | 0 |
| `power_050` | 60 | 7 | wt_power 0.5 | 100/100 | 900 | 0 | 200 | 0 | 0 |
| `power_075` | 60 | 7 | wt_power 0.75 | 100/100 | 900 | 0 | 200 | 0 | 0 |
| `step` | 60 | 7 | wt_step 0.4 | 100/100 | 900 | 0 | 200 | 0 | 0 |
| `sex` | 60 | 7 | sex 0.3 | 100/100 | 900 | 0 | 200 | 0 | 0 |
| `rare_genotype` | 60 | 7 | geno_pm 0.6 | 100/100 | 900 | 3 | 200 | 0 | 0 |
<!-- denominators:end -->

## Rejection at 0.05

Per scenario and candidate class: the fraction of evaluated candidates each statistic rejects at
0.05, unadjusted, with its Monte Carlo standard error. Under the null scenarios every candidate is
unassociated, so the row is the size; under an effect it is the power for the true candidate, the
rate the correlated decoy is picked up, and the size over the unassociated ones.

<!-- rejection:start -->
| scenario | candidates | score, observed | score, robust | score, Laplace expected | score, FO full | score, FO block-diagonal | LRT (fitted) |
|---|---|---:|---:|---:|---:|---:|---:|
| `null` | unassociated | 0.073 ± 0.009 (n=900) | 0.084 ± 0.009 (n=900) | 0.048 ± 0.007 (n=900) | 0.000 ± 0.000 (n=900) | 0.047 ± 0.007 (n=900) | 0.057 ± 0.008 (n=900) |
| `null_sparse` | unassociated | 0.101 ± 0.010 (n=900) | 0.076 ± 0.009 (n=900) | 0.050 ± 0.007 (n=900) | 0.001 ± 0.001 (n=900) | 0.038 ± 0.006 (n=900) | 0.055 ± 0.008 (n=855) |
| `power_025` | true effect | 0.393 ± 0.028 (n=300) | 0.360 ± 0.028 (n=300) | 0.330 ± 0.027 (n=300) | 0.010 ± 0.006 (n=300) | 0.340 ± 0.027 (n=300) | 0.360 ± 0.028 (n=300) |
| `power_025` | correlated decoy | 0.420 ± 0.049 (n=100) | 0.390 ± 0.049 (n=100) | 0.320 ± 0.047 (n=100) | 0.020 ± 0.014 (n=100) | 0.340 ± 0.047 (n=100) | 0.370 ± 0.048 (n=100) |
| `power_025` | unassociated | 0.080 ± 0.012 (n=500) | 0.070 ± 0.011 (n=500) | 0.058 ± 0.010 (n=500) | 0.000 ± 0.000 (n=500) | 0.052 ± 0.010 (n=500) | 0.066 ± 0.011 (n=500) |
| `power_050` | true effect | 0.920 ± 0.016 (n=300) | 0.903 ± 0.017 (n=300) | 0.890 ± 0.018 (n=300) | 0.093 ± 0.017 (n=300) | 0.883 ± 0.019 (n=300) | 0.910 ± 0.017 (n=300) |
| `power_050` | correlated decoy | 0.900 ± 0.030 (n=100) | 0.890 ± 0.031 (n=100) | 0.860 ± 0.035 (n=100) | 0.130 ± 0.034 (n=100) | 0.850 ± 0.036 (n=100) | 0.880 ± 0.032 (n=100) |
| `power_050` | unassociated | 0.068 ± 0.011 (n=500) | 0.058 ± 0.010 (n=500) | 0.044 ± 0.009 (n=500) | 0.002 ± 0.002 (n=500) | 0.038 ± 0.009 (n=500) | 0.046 ± 0.009 (n=500) |
| `power_075` | true effect | 0.987 ± 0.007 (n=300) | 0.980 ± 0.008 (n=300) | 0.987 ± 0.007 (n=300) | 0.427 ± 0.029 (n=300) | 0.987 ± 0.007 (n=300) | 0.987 ± 0.007 (n=300) |
| `power_075` | correlated decoy | 0.980 ± 0.014 (n=100) | 0.970 ± 0.017 (n=100) | 0.980 ± 0.014 (n=100) | 0.480 ± 0.050 (n=100) | 0.980 ± 0.014 (n=100) | 0.980 ± 0.014 (n=100) |
| `power_075` | unassociated | 0.078 ± 0.012 (n=500) | 0.074 ± 0.012 (n=500) | 0.046 ± 0.009 (n=500) | 0.000 ± 0.000 (n=500) | 0.038 ± 0.009 (n=500) | 0.056 ± 0.010 (n=500) |
| `step` | true effect | 0.890 ± 0.018 (n=300) | 0.890 ± 0.018 (n=300) | 0.863 ± 0.020 (n=300) | 0.040 ± 0.011 (n=300) | 0.857 ± 0.020 (n=300) | 0.863 ± 0.020 (n=300) |
| `step` | correlated decoy | 0.860 ± 0.035 (n=100) | 0.860 ± 0.035 (n=100) | 0.830 ± 0.038 (n=100) | 0.040 ± 0.020 (n=100) | 0.830 ± 0.038 (n=100) | 0.840 ± 0.037 (n=100) |
| `step` | unassociated | 0.074 ± 0.012 (n=500) | 0.074 ± 0.012 (n=500) | 0.052 ± 0.010 (n=500) | 0.002 ± 0.002 (n=500) | 0.044 ± 0.009 (n=500) | 0.060 ± 0.011 (n=500) |
| `sex` | true effect | 0.970 ± 0.017 (n=100) | 0.970 ± 0.017 (n=100) | 0.970 ± 0.017 (n=100) | 0.140 ± 0.035 (n=100) | 0.970 ± 0.017 (n=100) | 0.970 ± 0.017 (n=100) |
| `sex` | unassociated | 0.083 ± 0.010 (n=800) | 0.064 ± 0.009 (n=800) | 0.059 ± 0.008 (n=800) | 0.000 ± 0.000 (n=800) | 0.054 ± 0.008 (n=800) | 0.061 ± 0.008 (n=800) |
| `rare_genotype` | true effect | 0.959 ± 0.020 (n=97) | 0.860 ± 0.035 (n=100) | 0.950 ± 0.022 (n=100) | 0.070 ± 0.026 (n=100) | 0.930 ± 0.026 (n=100) | 0.938 ± 0.024 (n=97) |
| `rare_genotype` | unassociated | 0.092 ± 0.010 (n=800) | 0.091 ± 0.010 (n=800) | 0.060 ± 0.008 (n=800) | 0.001 ± 0.001 (n=800) | 0.058 ± 0.008 (n=800) | 0.070 ± 0.009 (n=800) |
<!-- rejection:end -->

<!-- figures:start -->
![Rejection rates](assets/rejection.png)

![Score statistic against 2 dNLL](assets/score_vs_lrt.png)
<!-- figures:end -->

## Agreement with the likelihood-ratio gate

Each score gate against the fitted LRT gate, candidate by candidate, at 0.05.

<!-- agreement:start -->
| scenario | score statistic | both reject | score only | LRT only | neither |
|---|---|---:|---:|---:|---:|
| `null` | score, observed | 51 | 15 | 0 | 834 |
| `null` | score, robust | 46 | 30 | 5 | 819 |
| `null` | score, Laplace expected | 42 | 1 | 9 | 848 |
| `null` | score, FO full | 0 | 0 | 51 | 849 |
| `null` | score, FO block-diagonal | 42 | 0 | 9 | 849 |
| `null_sparse` | score, observed | 47 | 38 | 0 | 770 |
| `null_sparse` | score, robust | 38 | 24 | 9 | 784 |
| `null_sparse` | score, Laplace expected | 36 | 4 | 11 | 804 |
| `null_sparse` | score, FO full | 1 | 0 | 46 | 808 |
| `null_sparse` | score, FO block-diagonal | 30 | 0 | 17 | 808 |
| `power_025` | score, observed | 178 | 22 | 0 | 700 |
| `power_025` | score, robust | 159 | 23 | 19 | 699 |
| `power_025` | score, Laplace expected | 159 | 1 | 19 | 721 |
| `power_025` | score, FO full | 5 | 0 | 173 | 722 |
| `power_025` | score, FO block-diagonal | 162 | 0 | 16 | 722 |
| `power_050` | score, observed | 384 | 16 | 0 | 500 |
| `power_050` | score, robust | 371 | 18 | 13 | 498 |
| `power_050` | score, Laplace expected | 373 | 2 | 11 | 514 |
| `power_050` | score, FO full | 42 | 0 | 342 | 516 |
| `power_050` | score, FO block-diagonal | 369 | 0 | 15 | 516 |
| `power_075` | score, observed | 422 | 11 | 0 | 467 |
| `power_075` | score, robust | 415 | 13 | 7 | 465 |
| `power_075` | score, Laplace expected | 416 | 1 | 6 | 477 |
| `power_075` | score, FO full | 176 | 0 | 246 | 478 |
| `power_075` | score, FO block-diagonal | 413 | 0 | 9 | 478 |
| `step` | score, observed | 373 | 17 | 0 | 510 |
| `step` | score, robust | 364 | 26 | 9 | 501 |
| `step` | score, Laplace expected | 367 | 1 | 6 | 526 |
| `step` | score, FO full | 17 | 0 | 356 | 527 |
| `step` | score, FO block-diagonal | 362 | 0 | 11 | 527 |
| `sex` | score, observed | 146 | 17 | 0 | 737 |
| `sex` | score, robust | 137 | 11 | 9 | 743 |
| `sex` | score, Laplace expected | 140 | 4 | 6 | 750 |
| `sex` | score, FO full | 14 | 0 | 132 | 754 |
| `sex` | score, FO block-diagonal | 140 | 0 | 6 | 754 |
| `rare_genotype` | score, observed | 147 | 20 | 0 | 730 |
| `rare_genotype` | score, robust | 134 | 22 | 13 | 728 |
| `rare_genotype` | score, Laplace expected | 138 | 2 | 9 | 748 |
| `rare_genotype` | score, FO full | 7 | 0 | 140 | 750 |
| `rare_genotype` | score, FO block-diagonal | 136 | 0 | 11 | 750 |
<!-- agreement:end -->

## The score statistic against `2 dNLL` for the true effect

The median ratio of each score statistic to the candidate's own `2 dNLL` where the latter exceeds
one.

<!-- ratio:start -->
| scenario | score, observed | score, robust | score, Laplace expected | score, FO full | score, FO block-diagonal |
|---|---:|---:|---:|---:|---:|
| `power_025` | 1.12 (n=230) | 0.98 (n=230) | 0.95 (n=230) | 0.29 (n=230) | 0.95 (n=230) |
| `power_050` | 1.36 (n=298) | 0.97 (n=298) | 0.93 (n=298) | 0.25 (n=298) | 0.90 (n=298) |
| `power_075` | 1.99 (n=300) | 0.87 (n=300) | 0.86 (n=300) | 0.21 (n=300) | 0.83 (n=300) |
| `step` | 1.36 (n=296) | 0.98 (n=296) | 0.92 (n=296) | 0.20 (n=296) | 0.90 (n=296) |
| `sex` | 1.49 (n=99) | 1.18 (n=99) | 0.90 (n=99) | 0.19 (n=99) | 0.88 (n=99) |
| `rare_genotype` | 1.96 (n=97) | 0.56 (n=97) | 0.85 (n=97) | 0.19 (n=97) | 0.83 (n=97) |
<!-- ratio:end -->

## Form attribution

For weight on `CL`: how often the spline's residual against the power term (on one degree of
freedom) rejects at 0.05, a statement made with no fit, against how often AIC over the three fitted
forms picks the spline.

<!-- attribution:start -->
| scenario | spline residual rejects linear-log | AIC picks the spline | lowest AIC |
|---|---:|---:|---:|
| `null` | 0.110 ± 0.031 (n=100) | 0.270 ± 0.044 (n=100) | `CL_i~WT:fp(0.5)` 34, `CL_i~WT:linear-log` 39, `CL_i~WT:rcs3-log` 27 |
| `null_sparse` | 0.105 ± 0.031 (n=95) | 0.189 ± 0.040 (n=95) | `CL_i~WT:fp(0.5)` 48, `CL_i~WT:linear-log` 29, `CL_i~WT:rcs3-log` 18 |
| `power_025` | 0.090 ± 0.029 (n=100) | 0.120 ± 0.032 (n=100) | `CL_i~WT:fp(0.5)` 48, `CL_i~WT:linear-log` 40, `CL_i~WT:rcs3-log` 12 |
| `power_050` | 0.220 ± 0.041 (n=100) | 0.120 ± 0.032 (n=100) | `CL_i~WT:fp(0.5)` 40, `CL_i~WT:linear-log` 48, `CL_i~WT:rcs3-log` 12 |
| `power_075` | 0.310 ± 0.046 (n=100) | 0.100 ± 0.030 (n=100) | `CL_i~WT:fp(0.5)` 46, `CL_i~WT:linear-log` 44, `CL_i~WT:rcs3-log` 10 |
| `step` | 0.670 ± 0.047 (n=100) | 0.590 ± 0.049 (n=100) | `CL_i~WT:fp(0.5)` 32, `CL_i~WT:linear-log` 9, `CL_i~WT:rcs3-log` 59 |
| `sex` | 0.090 ± 0.029 (n=100) | 0.160 ± 0.037 (n=100) | `CL_i~WT:fp(0.5)` 45, `CL_i~WT:linear-log` 39, `CL_i~WT:rcs3-log` 16 |
| `rare_genotype` | 0.130 ± 0.034 (n=100) | 0.220 ± 0.041 (n=100) | `CL_i~WT:fp(0.5)` 34, `CL_i~WT:linear-log` 44, `CL_i~WT:rcs3-log` 22 |
<!-- attribution:end -->

## Cost

Per replicate and one thread per process, the wall time of the observed screen and of the Laplace
expected screen, against the observed screen with every candidate fitted.

<!-- cost:start -->
| scenario | screen, observed (s) | screen, Laplace expected (s) | observed screen and fit every candidate (s) | ratio to the observed screen |
|---|---:|---:|---:|---:|
| `null` | 0.22 | 1.71 | 1.41 | 6.6 |
| `null_sparse` | 0.10 | 0.67 | 0.59 | 5.9 |
| `power_025` | 0.22 | 1.70 | 1.53 | 7.1 |
| `power_050` | 0.21 | 1.71 | 1.63 | 7.6 |
| `power_075` | 0.22 | 1.71 | 1.72 | 7.9 |
| `step` | 0.21 | 1.69 | 1.65 | 7.8 |
| `sex` | 0.26 | 3.33 | 2.96 | 9.6 |
| `rare_genotype` | 0.24 | 1.81 | 1.63 | 6.8 |
<!-- cost:end -->

<!-- evidence-tier: full -->
