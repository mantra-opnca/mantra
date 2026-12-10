# Bivariate hidden Markov model of FEV1 and a patient-reported outcome

In COPD, lung function (FEV1) and the patient's own report of symptoms (a patient-reported outcome,
PRO) both change when the disease moves from remission into an exacerbation. Brekkan et al. (2019)
modelled the two as emissions of **one** hidden two-state chain: at each weekly visit the patient is
in remission or in exacerbation, and that single state shifts both outcomes, which are also correlated
within a state. Using both outcomes to infer the one state sharpens the inference on the transitions:
in their power analysis the bivariate model needed about 25 subjects for 80% power to detect the
treatment effect (`SLP = 0.5`), the FEV1-only model about 63 and the PRO-only model more than 100.

**Provenance:** an adaptation of Brekkan et al. (2019). Kept: one chain behind both outcomes, the two
states, the remission means (`FEV1R = 2.0` L with lognormal between-subject variance 0.03, `PROR =
2.5` with additive variance 0.09), the exacerbation shifts (-0.25 L, +0.5), the residual variances
(0.015, 0.05), the within-state correlation `rho = -0.33` in both states, `P(remission at start) =
0.90`, `P(E -> R) = 0.15` per week, and the treatment and between-subject variability on the
remission-to-exacerbation logit, `logit P(R -> E) = logit(0.05) + ETA_RE - SLP * TRT` with `SLP = 0.5`
and variance 0.06. Changed, each because the grammar cannot express it or to keep the example small:
- the exacerbation shifts are fixed effects: a `shifted` binding's shift is a residual parameter or a
  constant, so the source's random effects on the shifts (`eta_FEV1E`, `eta_PROE`) are left out;
- the PRO has no decline over time (the source's slow drift);
- a smaller design (40 subjects, 30 weeks against the source's 500 subjects); estimation by
  `AdaptiveGaussHermiteContinuous` (3 nodes per dimension) instead of the source's SAEM with
  importance sampling, since the Laplace surface of a random effect on a transition logit stalls the
  fit (`validation/hidden_markov_likelihoods/README.md`, issue #385).

The sign of the treatment term is ours: a drug that lowers the exacerbation probability.
**Status:** runnable. A regression check, not validation; the shared chain's evidence (an all-paths
oracle with a written-out bivariate density, every derivative path, the sampler's correlation,
decoding, recovery) is in
[`validation/hidden_markov_likelihoods/`](../../../validation/hidden_markov_likelihoods/README.md),
"One chain shared by several endpoints".

## Model

    FEV1R_i = FEV1R * exp(ETA_FEV1R)                                 (L)
    PROR_i  = PROR + ETA_PROR
    (FEV1_ij, PRO_ij) | S_ij = remission    ~ N2((FEV1R_i, PROR_i),                     SIG_F, SIG_P, RHO_R)
    (FEV1_ij, PRO_ij) | S_ij = exacerbation ~ N2((FEV1R_i + SHIFT_F, PROR_i + SHIFT_P), SIG_F, SIG_P, RHO_E)
    P(S_i1 = exacerbation) = expit(PI_E)
    logit P(S_i,j+1 = E | S_ij = R) = T_RE + ETA_RE - SLP * TRT,   P(S_i,j+1 = R | S_ij = E) = expit(T_ER)

The chain `copd` is the model's own (`scientific_model.hidden_markov_chains`, issue #386), declared
with `mantra model add-hidden-chain`; FEV1 and PRO are its members, each endpoint a
`hidden_markov_member` likelihood giving its emission in each state. A **visit** is the members'
records at one time and is one step of the chain. Its density in a state is the product of the
members' normal emissions, made their bivariate normal by the chain's declared correlation; a visit
holding one outcome (a missing record) keeps that outcome's normal margin. The transition logit is an
expression over the structural parameters `T_RE` and `SLP`, the random effect `ETA_RE` and the
covariate `TRT` (issue #385). The chain owns `PI_E`, `T_ER`, `RHO_R` and `RHO_E` (residual
parameters, the correlations on `bounded:-1,1`), each member its own shift and SD.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| FEV1R | 2.0 | L | positive | typical remission FEV1 |
| PROR | 2.5 | 1 | real | typical remission PRO |
| T_RE | -2.944 | 1 | real | logit of P(R -> E) per week on placebo = 0.05 |
| SLP | 0.5 | 1 | real | treatment's effect on that logit (lowers it) |
| Var(ETA_FEV1R), Var(ETA_PROR), Var(ETA_RE) | 0.03, 0.09, 0.06 | | | between-subject variances |
| PI_E | -2.197 | 1 | real | logit of P(exacerbation at the first visit) = 0.10 |
| T_ER | -1.735 | 1 | real | logit of P(E -> R) per week = 0.15 |
| RHO_R, RHO_E | -0.33 | 1 | bounded [-1, 1] | within-state correlation of FEV1 and the PRO |
| SHIFT_F, SIG_F | -0.25, 0.1225 | L | real, positive | FEV1's exacerbation shift and residual SD |
| SHIFT_P, SIG_P | 0.5, 0.2236 | 1 | real, positive | the PRO's exacerbation shift and residual SD |

## Data

Synthetic: 40 subjects (`s01`-`s20` placebo, `s21`-`s40` on drug, covariate `TRT`), FEV1 and the PRO
at every weekly visit from week 1 to 30 (2,400 records, `design.py`), simulated from the model's own
values (`mantra simulate --seed 2365386`): one hidden path per subject, both outcomes drawn jointly at
each visit (the PRO from its normal law given the FEV1 drawn).

## Likelihood and objective

Each subject's likelihood is the forward-algorithm marginal over the chain's state paths, one step per
visit. It has no per-record Fisher weight, so `rtr` fits on the Monte Carlo score outer product, and
per-record residual diagnostics are refused; `mantra decode` reports the chain once, every record with
its visit's state probabilities and its own forward pseudo-residual. The objective decomposition is
unavailable by name (workflow `decomposition-unavailable`): the forward marginal over the members'
visits does not factorize by endpoint, so there is no FEV1 term apart from a PRO term.

<!-- fit results: filled in from expected/fit.json -->

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/hmm-fev1-pro-bivariate
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 13 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json --output eval.json
target/release/mantra objective-decomposition eval.json      # unavailable by name
target/release/mantra decode $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --agq-nodes 3 --agq-anchor prior-floored \
  --threads 1 --output fit.json
target/release/mantra decode $D/model.json $D/events.json --fit-result fit.json
```

## Limitations

- No random effects on the exacerbation shifts, and no drift of the PRO over time (above).
- No predictive-check figure: `mantra vpc` refuses a hidden Markov endpoint by name.
- The objective's mode search is local (issue #392 names a subject whose two searches disagree).

## References

- Brekkan A, Jönsson S, Karlsson MO, Plan EL. Handling underlying discrete variables with bivariate
  mixed hidden Markov models in NONMEM. J Pharmacokinet Pharmacodyn. 2019;46(6):591-604.
  [doi:10.1007/s10928-019-09658-z](https://doi.org/10.1007/s10928-019-09658-z)
