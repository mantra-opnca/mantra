# Hidden Markov FEV1 model with the treatment on the transitions, by arm-specific endpoints

Brekkan et al. (2019) let the treatment change how often a COPD patient moves from remission into an
exacerbation: a shift of the remission-to-exacerbation transition logit. Since issue #385 a transition
logit may read the treatment covariate directly ([`hmm-fev1`](../hmm-fev1/README.md) does). For a
**categorical** treatment the same model can also be written without it: each arm's records go to an
endpoint of their own, each endpoint carries its own copy of the chain, and every chain parameter the
treatment does not change is tied across the two endpoints by a `same` relation. This example does that
for two arms, and shows the two forms are one model.

**Provenance:** a reduced adaptation of the univariate FEV1 part of Brekkan et al. (2019), with their
"doubled transition rates" simulation scenario (`P(R -> E) = 0.10`, `P(E -> R) = 0.30` per week) and
their treatment effect `SLP = 1` on the R-to-E logit, written here so that the drug *lowers* it:
`logit P(R -> E | drug) = logit P(R -> E | placebo) - 1`, i.e. `P = 0.039` on drug. The source's
printed equation loses its parentheses in the versions we could read, so we state our sign
convention rather than claim theirs. Changed: no between-subject variability on the transition (an
arm's chain cannot carry one) or on the exacerbation drop, no PRO endpoint, a small design, and
`AdaptiveGaussHermiteContinuous` instead of SAEM.
**Status:** runnable. This example is a regression check, not validation; see
[`validation/hidden_markov_likelihoods/`](../../../validation/hidden_markov_likelihoods/README.md) for
the chain and [`validation/parameter_relations/`](../../../validation/parameter_relations/README.md)
for the relations.

## Model

    FEV1R_i = FEV1R * exp(ETA_FEV1R)                                   (L)
    y_ij | S_ij = remission    ~ Normal(FEV1R_i,             SIGMA)
    y_ij | S_ij = exacerbation ~ Normal(FEV1R_i + SHIFT_E,   SIGMA)
    P(S_i1 = E) = expit(PI_E)
    P(S_i,j+1 = E | S_ij = R) = expit(T_RE_PBO) on placebo, expit(T_RE_TRT) on drug
    P(S_i,j+1 = R | S_ij = E) = expit(T_ER)

Endpoints own disjoint residual parameters (issue #46), so `FEV1_PBO` reads `SHIFT_E_PBO`,
`SIGMA_PBO`, `PI_E_PBO`, `T_RE_PBO`, `T_ER_PBO` and `FEV1_TRT` reads the `_TRT` copies. Four `same`
relations (`TIE_SHIFT_E`, `TIE_SIGMA`, `TIE_PI_E`, `TIE_T_ER`) make each `_TRT` copy equal to its
`_PBO` source: a residual relation is not lowered, the dependent keeps its slot but owns no
coordinate, so the fit has seven free coordinates (FEV1R, Omega, SHIFT_E, SIGMA, PI_E, T_RE_PBO,
T_RE_TRT), exactly those of the single-chain model with a treatment shift on one logit. The treatment
effect is `T_RE_TRT - T_RE_PBO`.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| FEV1R | 2.0 | L | positive | typical remission FEV1 |
| Var(ETA_FEV1R) | 0.03 | 1 | | between-subject variance (log scale) |
| SHIFT_E_PBO (= _TRT) | -0.25 | L | real | exacerbation shift of the mean |
| SIGMA_PBO (= _TRT) | 0.1225 | L | positive | residual SD |
| PI_E_PBO (= _TRT) | -2.197 | 1 | real | logit P(exacerbation at the first record) = 0.10 |
| T_RE_PBO | -2.197 | 1 | real | logit P(R -> E) on placebo = 0.10 |
| T_RE_TRT | -3.197 | 1 | real | logit P(R -> E) on drug = 0.039 |
| T_ER_PBO (= _TRT) | -0.847 | 1 | real | logit P(E -> R) = 0.30 |

**When the arm split is equivalent, and when it is not.** Each subject's records all belong to one
arm, so each subject's likelihood is the one chain of its arm, and the model is the single-chain
model with `T_RE = T_RE_PBO + (T_RE_TRT - T_RE_PBO) * TRT`. This holds only for a time-invariant
categorical covariate with few levels. It cannot express a continuous covariate (a dose or a
concentration), a covariate that changes within a subject (a crossover would split one subject's
chain into two independent chains), or variability between subjects on a transition. Those need the
logit as an expression (issue #385), as in [`hmm-fev1`](../hmm-fev1/README.md):
`logit = T_RE - SLP * covariate(TRT)`. `crates/mantra-engine/tests/hidden_markov_expression_logits.rs`
holds the two forms equal, subject by subject and in the population objective, at matched values.

## Data

Synthetic: 20 subjects, `s01`-`s10` on placebo (records on `FEV1_PBO`), `s11`-`s20` on drug (records
on `FEV1_TRT`), FEV1 every week from week 1 to 32 (640 records, `design.py`), simulated from the
model's own values (`mantra simulate --seed 2365004`). In the simulated hidden paths, 25 of 241
remission weeks on placebo were followed by an exacerbation (0.104) and 15 of 254 on drug (0.059): a
realized log-odds contrast of -0.62 against the generating -1.

## Likelihood and objective

Each endpoint is a `hidden_markov_likelihood` (forward algorithm per subject and endpoint; see
`hmm-fev1`). It has no per-record Fisher weight (`MonteCarloScore`): `rtr` would fit on the Monte
Carlo score outer product, and `mantra diagnostics` gives the chains' decoding in place of per-record residuals.

`evaluate` reports `LaplaceContinuous`. The fit is `AdaptiveGaussHermiteContinuous` with 11 nodes:
`laplace-adequacy` at the package's values measures an 11-node gain of 7.77 nats over Laplace, 7.17 of
it from subject `s18`, where the third/fourth-order expansion predicts 0.17, the mark of a second mode
in that subject's conditional distribution. A Laplace fit is not usable here: from the same start `rtr` stopped after 30 iterations without
converging (gradient norm growing to about 700), and `lbfgs` stops unconverged (no accepted step,
gradient norm near 1e7) at -245.70. A cold evaluation at its estimates gives -233.91: subject `s18`'s
cold mode search stops at `eta = 0.293` against the fit's `0.203`, its term 12.0 nats higher. The
fit's conditional-Hessian audit says both: `s18` has two conditional modes, the warm start's kept
(joint objective -20.43 against -8.13 from the prior mean; issue #392), and `s19`'s conditional
Hessian is nearly singular there. With 11 nodes `lbfgs` converges; 7 and 11 nodes give objectives
within 0.011 of each other and estimates within 0.011. The uncertainty step reports standard errors from
the observed Hessian of that objective (`full_observed_laplace_hessian` in the report's naming), and a
cold `evaluate-population --agq-nodes 11` at the estimates reproduces the fit's objective.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/hmm-fev1-arm-split
target/release/mantra model check $D/model.json
target/release/mantra inspect-model $D/model.json                  # lists the four relations
target/release/mantra simulate $D/model.json $D/events.json --seed 13 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra laplace-adequacy $D/model.json $D/events.json --agq-nodes 11
target/release/mantra fit $D/model.json $D/events.json --agq-nodes 11 --optimizer lbfgs \
    --max-iterations 300 --threads 1 --output fit.json
target/release/mantra decode $D/model.json $D/events.json --fit-result fit.json
```

The checked fit starts from no treatment effect (`T_RE_TRT = T_RE_PBO = -2.197`) and from
`FEV1R = 1.8, SIGMA_PBO = 0.15, T_ER_PBO = -1.5` (the relations write the `_TRT` copies), and
converges in 98 iterations with a qualified uncertainty report (objective -243.889, `expected/fit.json`):

| Parameter | Generating value | Estimate (SE) |
|---|---|---|
| T_RE_PBO | -2.197 (p = 0.10; realized 0.104) | -2.10 (0.35), p = 0.109 |
| T_RE_TRT | -3.197 (p = 0.039; realized 0.059) | -2.68 (0.38), p = 0.064 |
| treatment effect T_RE_TRT - T_RE_PBO | -1.0 (realized -0.62) | -0.58 |
| T_ER | -0.847 (p = 0.30) | -0.70 (0.45) |
| SHIFT_E | -0.25 | -0.250 (0.024) |
| SIGMA | 0.1225 | 0.128 (0.005) |
| FEV1R | 2.0 | 2.03 (0.06) |
| Var(ETA_FEV1R) | 0.03 | 0.019 (0.006) |

The transition estimates follow the realized transitions closely. The report gives no standard error
for the contrast itself (it would need the covariance of the two logits); if the two logits were
uncorrelated it would be about 0.5, so this design cannot claim the effect.

## Predictive check

The `vpc-simulation`, `vpc-placebo-*` and `vpc-treated-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`: in each replicate one hidden path per subject, then the emissions), compare them with the data (`mantra vpc`, one check per arm, requests `vpc-request-placebo.json` and `vpc-request-treated.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; each is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each weekly visit; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check is uncorrected (`correction: none`): a record's typical value under the chain depends on the state it is in, so a corrected check of a hidden Markov endpoint declares its reference (`hidden_state` or `chain_marginal`, `docs/vpc.md` "Reference predictions"); none is drawn here.

Each arm holds ten subjects, and every visit reads the same ten subjects' effects, so the observed percentiles of
an arm move together across visits and a miss at one visit is not independent of a miss at the next. The arms show
this: eight of the ten placebo subjects sit below 2.0 L, and their median falls below its interval at 7 of 32 visits;
two treated subjects sit at 2.5 and 2.8 L, and the treated 95th percentile lies above its interval at 11 visits.
The pooled fit's single `FEV1R` and variance describe both arms together, and with ten subjects an arm's sample of
effects can sit this far to one side.

![Visual predictive check of the placebo arm](figures/vpc-placebo.svg)

![Visual predictive check of the treated arm](figures/vpc-treated.svg)

## Limitations

- The predictive checks compare the records, not the hidden states; a check of the decoded states
  (`mantra.state-occupancy-vpc-request/v1alpha1`, issue #405) is drawn in
  [`hmm-fev1`](../hmm-fev1/README.md), not here.
- Categorical, time-invariant treatment only (above); an expression logit for the general case.
- The objective is the 11-node adaptive quadrature, not the exact marginal: a subject with two
  conditional modes is integrated by a grid centred on the one its mode search found.
- No PRO (see [`hmm-fev1-pro-bivariate`](../hmm-fev1-pro-bivariate/README.md)), no variability on
  transitions, small design.

## References

- Brekkan A, Jönsson S, Karlsson MO, Plan EL. Handling underlying discrete variables with bivariate
  mixed hidden Markov models in NONMEM. J Pharmacokinet Pharmacodyn. 2019;46(6):591-604.
  [doi:10.1007/s10928-019-09658-z](https://doi.org/10.1007/s10928-019-09658-z)
