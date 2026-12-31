# Two-state hidden Markov model of FEV1 (remission and exacerbation)

In chronic obstructive pulmonary disease a patient's lung function moves between a stable state and
exacerbations, and the state is not observed: only the weekly forced expiratory volume in one second
(FEV1) is. A hidden Markov model puts a latent two-state chain (remission, exacerbation) behind the
measurements; each state emits FEV1 from its own normal distribution, and the chain's transition
probabilities describe how often exacerbations start and how long they last. This example is the
univariate FEV1 part of Brekkan et al. (2019), with the treatment acting on the transition as
published.

**Provenance:** an adaptation of Brekkan et al. (2019), who fitted a *bivariate* mixed hidden Markov
model of FEV1 and a patient-reported outcome (PRO) emitted by one shared chain. Kept: the two states,
normal emissions with a shared residual SD, the remission mean `FEV1R = 2.0` with lognormal
between-subject variability (`omega^2 = 0.03`), the exacerbation drop of 0.25, the residual variance
0.015, the weekly design, the initial and transition probabilities (`P(exacerbation at start) = 0.10`,
`P(R -> E) = 0.05`, `P(E -> R) = 0.15` per week), and the treatment and between-subject variability on
the remission-to-exacerbation logit, `logit P(R -> E) = T_RE + ETA_RE - SLP * TRT` with `SLP = 0.5`
and variance 0.06 (issue #385: a transition logit may be an expression). Changed:
- the PRO endpoint is dropped; the bivariate model is
  [`hmm-fev1-pro-bivariate`](../hmm-fev1-pro-bivariate/README.md), one chain shared by both outcomes
  (issue #386). [`hmm-fev1-arm-split`](../hmm-fev1-arm-split/README.md) puts a categorical treatment
  on the transition with one chain per arm instead of a covariate;
- no between-subject variability on the exacerbation drop (a `shifted` binding's shift is a residual
  parameter or a constant), and the drop is additive on the remission mean (the source draws it
  lognormally with its own random effect);
- a smaller design (20 subjects, 30 weeks against 500 subjects, 60 weeks); estimation by
  `AdaptiveGaussHermiteContinuous` instead of the source's SAEM with importance sampling.

The sign of the treatment term is ours: a drug that lowers the exacerbation probability.
**Status:** runnable. This example is a regression check, not validation; the hidden Markov
likelihood's evidence (scipy brute-force grid, derivatives, sampler, recovery) is in
[`validation/hidden_markov_likelihoods/`](../../../validation/hidden_markov_likelihoods/README.md).

## Model

    FEV1R_i = FEV1R * exp(ETA_FEV1R)                                 (L)
    y_ij | S_ij = remission    ~ Normal(FEV1R_i,           SIGMA)
    y_ij | S_ij = exacerbation ~ Normal(FEV1R_i + SHIFT_E, SIGMA)
    P(S_i1 = exacerbation) = expit(PI_E)
    logit P(S_i,j+1 = E | S_ij = R) = T_RE + ETA_RE - SLP * TRT      (TRT = 1 on drug, 0 on placebo)
    P(S_i,j+1 = R | S_ij = E) = expit(T_ER)

The chain steps once per scored record (weekly). Each state's emission is a library `normal`
`distribution` whose mean is bound by the `shifted` binding, `mu = prediction + shift`, with shift 0
in remission and the residual parameter `SHIFT_E` in exacerbation; probabilities are relative logits
with the staying-put target as reference. The prediction is the output port `FEV1R` (the individual
remission mean) of a doseless `generic_ode` whose single state is an inert clock; the model reads time
nowhere else.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| FEV1R | 2.0 | L | positive | typical remission FEV1 |
| Var(ETA_FEV1R) | 0.03 | 1 | | between-subject variance (log scale) |
| T_RE | -2.944 | 1 | real | logit of P(R -> E) per week on placebo = 0.05 |
| SLP | 0.5 | 1 | real | treatment's effect on that logit (lowers it) |
| Var(ETA_RE) | 0.06 | 1 | | between-subject variance of that logit |
| SHIFT_E | -0.25 | L | real | exacerbation shift of the mean |
| SIGMA | 0.1225 | L | positive | residual SD (`sqrt(0.015)`), both states |
| PI_E | -2.197 | 1 | real | logit of P(exacerbation at the first record) = 0.10 |
| T_ER | -1.735 | 1 | real | logit of P(E -> R) per week = 0.15 |

`T_RE` and `SLP` are structural-role parameters: the logit expression reads them, its random effect
and the covariate as the model's other individual expressions do. `SHIFT_E`, `SIGMA`, `PI_E` and
`T_ER` are the likelihood's own residual-role parameters. The two random effects are independent
(a block-diagonal `IIV`).

FEV1 is in litres (the source's tables write L/s).

## Data

Synthetic: 20 subjects (`s01`-`s10` placebo, `s11`-`s20` on drug, covariate `TRT`), FEV1 every week
from week 1 to 30 (600 records, `design.py`), simulated from the model's own values (`mantra simulate
--seed 2365003`), each subject's hidden path drawn by the simulator (160 of the 600 records were
emitted from the exacerbation state). No dose, missing or censored record. The realized `ETA_RE`
arm means are +0.005 (placebo) and +0.045 (drug).

## Likelihood and objective

The endpoint is a `hidden_markov_likelihood`: each subject's likelihood is the forward-algorithm
marginal over state paths, not a sum of per-record terms. It has no per-record Fisher weight
(`ExpectedInformationSupport::MonteCarloScore`), so `rtr` (the default optimizer) fits on the Monte
Carlo score outer product, a noisy preconditioner, and every expected-information consumer that needs
a per-record weight refuses the model. A record of the chain has no residual against one prediction, so
`mantra diagnostics` gives the forward pseudo-residuals, state probabilities and occupancy in their
place and names what it leaves out; `mantra decode` adds the Viterbi path.

`evaluate` reports `LaplaceContinuous`. The fit is **`AdaptiveGaussHermiteContinuous` with 11 nodes
per dimension** (`--agq-nodes 11`, 121 nodes per subject), because the Laplace term is not adequate
here: `laplace-adequacy` at the package's values measures an 11-node gain of 9.39 nats over Laplace
where the third/fourth-order expansion predicts 0.99. The fit's standard errors are from the observed
Hessian of that objective (`full_observed_laplace_hessian` in the report's naming, evaluated under the
fit's 11-node approximation).

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/hmm-fev1
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 13 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra laplace-adequacy $D/model.json $D/events.json --agq-nodes 11
target/release/mantra decode $D/model.json $D/events.json
target/release/mantra diagnostics $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --agq-nodes 11 --threads 1 --output fit.json
target/release/mantra decode $D/model.json $D/events.json --fit-result fit.json
```

At the package's values the Viterbi path agrees with the simulated hidden state at 519 of 600 records
(computed once from the simulation, not part of the check). The checked fit starts from `FEV1R = 1.8,
SLP = 0, SIGMA = 0.2` and converges (objective -253.140, `expected/fit.json`):

| Parameter | Generating value | Estimate (SE) |
|---|---|---|
| FEV1R | 2.0 | 2.038 (0.050) |
| T_RE | -2.944 (p = 0.05) | -2.80 (0.46) |
| SLP | 0.5 | 0.38 (0.79) |
| SHIFT_E | -0.25 | -0.272 (0.024) |
| SIGMA | 0.1225 | 0.1253 (0.0055) |
| T_ER | -1.735 (p = 0.15) | -1.54 (0.94) |
| PI_E | -2.197 (p = 0.10) | -1.63 (0.75) |
| Var(ETA_FEV1R) | 0.03 | 0.012 (0.004) |
| Var(ETA_RE) | 0.06 | 1e-67 (at the boundary) |

**What the fit does not certify.** Twenty subjects cannot separate between-subject variability of the
remission-to-exacerbation logit from the chain's own randomness: `Var(ETA_RE)` goes to its boundary,
so the uncertainty report is not qualified (`status: warning`), and the treatment effect is estimated
with a standard error twice its size. Read at a variance on its boundary, the standard errors move
with how far the variance has collapsed, so they are no more than an order of magnitude. The source's power analysis needed about 63 subjects
for 80% power on `SLP` from FEV1 alone. The mode search is local: a subject's conditional can have
two modes, which the closing evaluation compares from the warm start and the prior mean (issue #392;
issue #203 studied the Laplace and multimodality questions for hidden Markov models). Treat these estimates as illustrative.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`: in each replicate one hidden path per subject, then the emissions), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each weekly visit; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check is uncorrected (`correction: none`): a record's typical value under the chain depends on the state it is in, so a corrected check of a hidden Markov endpoint needs a declared reference prediction (`hidden_state` or `chain_marginal`, `docs/vpc.md`), not used here. Two of the 90 observed percentiles fall outside their intervals, both medians just above them (weeks 1 and 28).

![Visual predictive check of FEV1](figures/vpc.svg)

The `occupancy`, `occupancy-plot` and `occupancy-figure` workflows check the hidden states (request
`occupancy-request.json`, `mantra.state-occupancy-vpc-request/v1alpha1`, issue #405). The states are never
observed: the observed side is each visit's smoothed state probabilities from the records, at the fitted
parameters and the subject's conditional mode, so its line is labelled "decoded from the data". The request
declares `comparison: decoded_replicates`, under which every replicate subject's records are decoded by the
same rule, and the two sides are the same quantity. The other comparison, `drawn_paths`, reads the
replicates' simulated paths, which are not shrunk as a decoded path is; it must be declared, and it is not
used here. Each panel is a state; a line is the share of a bin's visits in that state. Over six bins and 600 visits of 20 subjects, every decoded share of both states lies inside its replicates' 90% interval.

![State-occupancy check of the decoded states](figures/occupancy.svg)

## Limitations

- The state-occupancy check compares decoded states on both sides; it says nothing about how well the decoding recovers the true states, which only a simulation with known paths can show (above).
- No PRO (the bivariate model is its own example), no variability on the exacerbation drop.
- The objective's mode search is local: a subject with two conditional modes can give different
  objective values depending on where its search starts (above).
- A small design; the transition logits and the initial-state logit are estimated imprecisely.
- No dropout or missing visits, although a missing record is handled (the chain continues across it).

## References

- Brekkan A, Jönsson S, Karlsson MO, Plan EL. Handling underlying discrete variables with bivariate
  mixed hidden Markov models in NONMEM. J Pharmacokinet Pharmacodyn. 2019;46(6):591-604.
  [doi:10.1007/s10928-019-09658-z](https://doi.org/10.1007/s10928-019-09658-z)
