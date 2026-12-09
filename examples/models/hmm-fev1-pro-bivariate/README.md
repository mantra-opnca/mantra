# Bivariate hidden Markov model of FEV1 and a patient-reported outcome

**Status:** blocked on issue #386 (one hidden chain shared by several endpoints), and on issue #385
for the treatment effect on the transitions. Nothing here runs; this page keeps the intended model and
estimand so the example can be built when the capability exists.

## The question

In COPD, lung function (FEV1) and the patient's own report of symptoms (a patient-reported outcome,
PRO) both change when the disease moves from remission into an exacerbation. Brekkan et al. (2019)
modelled the two as emissions of **one** hidden two-state chain: at each weekly visit the patient is
in remission or in exacerbation, and that single state shifts both outcomes, which are also correlated
within a state. Using both outcomes to infer the one state sharpens the inference on the transitions:
in their power analysis the bivariate model needed about 25 subjects for 80% power to detect the
treatment effect (`SLP = 0.5`), the FEV1-only model about 63 and the PRO-only model more than 100.

## Intended model

For subject `i` at visit `j` with hidden state `S_ij` in {R, E}:

    (FEV1_ij, PRO_ij) | S_ij = s  ~  bivariate normal with means (FEV1_s,i, PRO_s,i),
                                      residual variances (0.015, 0.05) and correlation rho_s
    FEV1_R,i = 2.0 exp(eta_FEV1R),   FEV1_E,i = FEV1_R,i - 0.25 exp(eta_FEV1E)         (L)
    PRO_R,i  = 2.5 + eta_PROR (with a slow decline over time),  PRO_E,i = PRO_R,i + 0.5 + eta_PROE
    P(S_i1 = R) = 0.90
    logit P(R -> E) = logit(0.05) + eta_RE - SLP * TRT,     P(E -> R) = 0.15

with `rho_R = rho_E = -0.33`, the random-effect variances 0.03 (FEV1), 0.09 (PRO) and 0.06 (on the
R-to-E logit), and `TRT` the treatment indicator. (Values from the source's Table 1; the sign
convention of the treatment term is ours, a drug that lowers the exacerbation probability.)

**Estimand:** the treatment's effect `SLP` on the log-odds of moving from remission to exacerbation,
estimated from both outcomes through the shared state, with its uncertainty, and the
between-subject variability of that transition.

## What is missing

- **A shared chain (issue #386).** Each `hidden_markov_likelihood` endpoint runs its own forward
  recursion over its own records (`crates/mantra-engine/src/hidden_markov.rs`, `value_for_plan`
  filters predictions by endpoint), and each state's emission is univariate. Two endpoints therefore
  give two independent chains, which is a different model (each outcome would get its own state path),
  and putting both outcomes on one endpoint would step the chain twice per visit. The model needs a
  chain whose step is one visit, emitting the product (or a declared joint density) of its members'
  emissions.
- **Covariates and variability on transitions (issue #385).** The treatment and `eta_RE` enter the
  transition logit, which accepts only a residual parameter or a constant today.

The univariate parts that do run are [`hmm-fev1`](../hmm-fev1/README.md) (FEV1 only, treatment on the
emission mean) and [`hmm-fev1-arm-split`](../hmm-fev1-arm-split/README.md) (FEV1 only, treatment on the
transition through one endpoint per arm).

## References

- Brekkan A, Jönsson S, Karlsson MO, Plan EL. Handling underlying discrete variables with bivariate
  mixed hidden Markov models in NONMEM. J Pharmacokinet Pharmacodyn. 2019;46(6):591-604.
  [doi:10.1007/s10928-019-09658-z](https://doi.org/10.1007/s10928-019-09658-z)
