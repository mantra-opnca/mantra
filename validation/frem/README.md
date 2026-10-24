# FREM recovery and the fixed-effect identity (issue #212)

A FREM model scores a subject's baseline covariates jointly with its responses through one joint
Gaussian block (`docs/frem.md`). This page is the simulation evidence for the baseline stage:
- parameter recovery through the workflow a user runs;
- the identity with a conventional fixed-effect model on complete data;
- the support matrix of the CLI;
- runtime and memory.

The exactness evidence (the joint likelihood against an independent oracle, the mutants, units,
derivatives) is [`exactness/README.md`](exactness/README.md).

`validation/scripts/frem_evidence.py` simulates every population with numpy from a known joint
model. The PK is a closed-form one-compartment oral model with combined error, and nothing of the
engine generates data. Each replicate then runs the workflow:
1. `mantra frem construct` from `fixtures/base.model.json` and `fixtures/construction.request.json`
   (weight log-transformed at 70 kg, age untransformed at 40 years, both associated with CL and V);
2. `mantra fit` (the default `Rtr`, with its default observed-Hessian uncertainty);
3. `mantra frem report`.

The truth is:
- `CL = 4`, `V = 20`, `Ka = 1.2`;
- standard deviations 0.3, 0.25 and 0.4 for the CL, V and Ka effects, 0.2 for log weight and 10
  years for age;
- correlations: CL with weight 0.6, V with weight 0.5, CL with age -0.3, weight with age 0.3,
  CL with V 0.2;
- covariate means 0.05 (log weight) and 3 years (age).

The estimands are:
- the fixed effects and the covariate means;
- the joint block's covariate cells;
- the mutually adjusted coefficients `B_all` and the remaining variances `V_all` (`B[ETA_CL,WT]`
  is per unit of log weight).

## Scenarios and tolerances

| scenario | sampling | covariate missingness | verdict |
|---|---|---|---|
| `rich_mcar` | 7 samples, 0.5 to 24 h | each covariate 20% missing completely at random | judged |
| `sparse_mcar` | 3 samples (1, 6, 24 h) | as above | judged |
| `rich_mar` | rich | age missing more often for low weights (logistic in log weight), weight always recorded: ignorable | judged |
| `rich_complete` | rich | none; the fixed-effect control is fitted too | judged |
| `stress_mnar` | rich | weight missing more often where it is high: not ignorable | reported only |
| `stress_skewed_age` | rich, 20% MCAR | age drawn from a shifted gamma with the Gaussian's mean and variance, so the joint model is misspecified | reported only |

The tolerances were declared before the run, in the script (`TOLERANCES`):
- a location estimand's relative bias within 10%, or its bias within two Monte Carlo standard
  errors;
- a variance's relative bias within 25%, or within two Monte Carlo standard errors;
- the delta-method 95% interval covering in 88% to 99% of replicates;
- at most 5% of fits failing.

A failed or unconverged fit stays in the counts. Every fit runs to at most 300 iterations. The
first full run used the CLI's default of 30, which stopped 19 of the 100 sparse fits short of
their optimum (one at a gradient norm of 8); those fits were no estimates, and that run is not
the one reported here. The stress cases show what FREM does not
promise: it protects against MNAR or a misspecified joint distribution no more than any
likelihood method does.

<!-- verdicts:start -->
<!-- verdicts:end -->

<!-- counts:start -->
<!-- counts:end -->

## Recovery

<!-- recovery:start -->
<!-- recovery:end -->

<!-- figures:start -->
<!-- figures:end -->

## The fixed-effect identity on complete data

With every covariate observed, FREM's likelihood factorizes: `p(y, c) = p(c) p(y | c)`. The
response factor is a conventional model, `CL = CL' exp(b_WT z_WT + b_AGE z_AGE + eta)` with
`eta ~ N(0, V)`, and the reparameterization between the two is one to one. Laplace is invariant to
translating the latent. So FREM's `B_all` and `V_all` must be that model's fitted `b` and IIV, and
FREM's objective must be the control's plus the covariate density at its own maximum (the sample
moments of the recorded coordinates, with the log-Jacobian of the recorded weights). The control
is fitted on the same data with the same response structure.

<!-- ffem:start -->
<!-- ffem:end -->

## Support matrix

Every command was run once on a FREM model. A command not taught the joint objective refuses the
model by name; none runs the response model alone.

<!-- support:start -->
<!-- support:end -->

## Runtime and memory

The wall time and peak resident memory of `mantra fit` are recorded on the FREM package and on
the base model, for the same data.

<!-- runtime:start -->
<!-- runtime:end -->

## What is not here

- **The Pharmpy comparison** is `just frem-pharmpy`, on demand
  ([`pharmpy/README.md`](pharmpy/README.md)).
- **No small-residual construction is used.** The issue asks for its limit to be tested only
  where a NONMEM-style construction (covariates as observations with a small fixed residual
  error) is used. MANTRA scores the covariates exactly, and the Pharmpy comparison feeds MANTRA's
  fitted joint block to Pharmpy's post-processing, so no such construction enters any number
  here.
