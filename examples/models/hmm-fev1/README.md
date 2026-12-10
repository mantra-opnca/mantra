# Two-state hidden Markov model of FEV1 (remission and exacerbation)

In chronic obstructive pulmonary disease a patient's lung function moves between a stable state and
exacerbations, and the state is not observed: only the weekly forced expiratory volume in one second
(FEV1) is. A hidden Markov model puts a latent two-state chain (remission, exacerbation) behind the
measurements; each state emits FEV1 from its own normal distribution, and the chain's transition
probabilities describe how often exacerbations start and how long they last. This example is a
reduced, univariate adaptation of the FEV1 part of Brekkan et al. (2019).

**Provenance:** a reduced adaptation of Brekkan et al. (2019), who fitted a *bivariate* mixed hidden
Markov model of FEV1 and a patient-reported outcome (PRO) emitted by one shared chain, with the
treatment acting on the remission-to-exacerbation transition. Kept: the two states, normal emissions
with a shared residual SD, the remission mean `FEV1R = 2.0` with lognormal between-subject
variability (`omega^2 = 0.03`), the exacerbation drop of 0.25, the residual variance 0.015, the weekly
design, and the initial and transition probabilities (`P(exacerbation at start) = 0.10`,
`P(R -> E) = 0.05`, `P(E -> R) = 0.15` per week). Changed, each because the grammar cannot express it
today:
- the treatment acts on the **FEV1 emission mean** (`E_TRT`), not on the transitions: a hidden Markov
  likelihood's transition and initial logits accept only a residual parameter or a constant, never a
  covariate, an individual parameter or a random effect (issue #385). The arm-split workaround for a
  categorical treatment is [`hmm-fev1-arm-split`](../hmm-fev1-arm-split/README.md);
- no between-subject variability on the R-to-E transition (same reason) and none on the exacerbation
  drop (a `shifted` binding's shift is a residual parameter or a constant);
- the PRO endpoint is dropped: two endpoints run two independent chains (issue #386); the bivariate
  model is [`hmm-fev1-pro-bivariate`](../hmm-fev1-pro-bivariate/README.md) (blocked);
- the exacerbation drop is additive on the remission mean (the source draws it lognormally with its
  own random effect);
- smaller design (20 subjects, 30 weeks against 500 subjects, 60 weeks); estimation by
  `AdaptiveGaussHermiteContinuous` instead of the source's SAEM with importance sampling.

`E_TRT = 0.1` is this example's own value; the source has no treatment effect on the emission.
**Status:** runnable. This example is a regression check, not validation; the hidden Markov
likelihood's evidence (scipy brute-force grid, derivatives, sampler, recovery) is in
[`validation/hidden_markov_likelihoods/`](../../../validation/hidden_markov_likelihoods/README.md).

## Model

    FEV1R_i = FEV1R * exp(ETA_FEV1R) * (1 + E_TRT * TRT)         (L; TRT = 1 on drug, 0 on placebo)
    y_ij | S_ij = remission    ~ Normal(FEV1R_i,           SIGMA)
    y_ij | S_ij = exacerbation ~ Normal(FEV1R_i + SHIFT_E, SIGMA)
    P(S_i1 = exacerbation) = expit(PI_E)
    P(S_i,j+1 = E | S_ij = R) = expit(T_RE),   P(S_i,j+1 = R | S_ij = E) = expit(T_ER)

The chain steps once per scored record (weekly). Each state's emission is a library `normal`
`distribution` whose mean is bound by the `shifted` binding, `mu = prediction + shift`, with shift 0
in remission and the residual parameter `SHIFT_E` in exacerbation; probabilities are relative logits
with the staying-put target as reference. The prediction is the output port `FEV1R` (the individual
remission mean) of a doseless `generic_ode` whose single state is an inert clock; the model reads time
nowhere else.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| FEV1R | 2.0 | L | positive | typical remission FEV1 |
| E_TRT | 0.1 | 1 | real | fractional treatment effect on the FEV1 mean |
| Var(ETA_FEV1R) | 0.03 | 1 | | between-subject variance (log scale) |
| SHIFT_E | -0.25 | L | real | exacerbation shift of the mean |
| SIGMA | 0.1225 | L | positive | residual SD (`sqrt(0.015)`), both states |
| PI_E | -2.197 | 1 | real | logit of P(exacerbation at the first record) = 0.10 |
| T_RE | -2.944 | 1 | real | logit of P(R -> E) per week = 0.05 |
| T_ER | -1.735 | 1 | real | logit of P(E -> R) per week = 0.15 |

FEV1 is in litres (the source's tables write L/s).

## Data

Synthetic: 20 subjects (`s01`-`s10` placebo, `s11`-`s20` on drug, covariate `TRT`), FEV1 every week
from week 1 to 30 (600 records, `design.py`), simulated from the model's own values (`mantra simulate
--seed 2365003`), each subject's hidden path drawn by the simulator (189 of the 600 records were
emitted from the exacerbation state). No dose, missing or censored record. The realized random
effects happen to favour placebo: their arm means are +0.091 (placebo) and -0.045 (drug), so the
realized treatment contrast on the log scale is about -0.04, not +0.10.

## Likelihood and objective

The endpoint is a `hidden_markov_likelihood`: each subject's likelihood is the forward-algorithm
marginal over state paths, not a sum of per-record terms. It has no per-record Fisher weight
(`ExpectedInformationSupport::MonteCarloScore`), so `rtr` (the default optimizer) fits on the Monte
Carlo score outer product, a noisy preconditioner, and every expected-information consumer that needs
a per-record weight refuses the model. Per-record residual diagnostics are refused by name (workflow
`diagnostics-refused`); `mantra decode` gives state probabilities, the Viterbi path and forward
pseudo-residuals instead.

`evaluate` reports `LaplaceContinuous`. The fit is **`AdaptiveGaussHermiteContinuous` with 11 nodes**
(`--agq-nodes 11`), because the Laplace term is not adequate for every subject here: the conditional
distribution of a subject's FEV1 level can have two modes (a level where most weeks are remission, and
a level about 0.25 L higher where more weeks are exacerbations). `laplace-adequacy` at the package's
values measures an 11-node gain of 2.26 nats over Laplace (1.72 from subject `s02`) where the
third/fourth-order expansion predicts 1.10. The fit's standard errors are from the observed Hessian of
that objective (`full_observed_laplace_hessian` in the report's naming, evaluated under the fit's
11-node approximation).

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/hmm-fev1
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 13 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra laplace-adequacy $D/model.json $D/events.json --agq-nodes 11
target/release/mantra decode $D/model.json $D/events.json
target/release/mantra diagnostics $D/model.json $D/events.json      # refused: use decode
target/release/mantra fit $D/model.json $D/events.json --agq-nodes 11 --threads 1 --output fit.json
target/release/mantra decode $D/model.json $D/events.json --fit-result fit.json
```

At the package's values the Viterbi path agrees with the simulated hidden state at 566 of 600 records
(computed once from the simulation, not part of the check). The checked fit starts from `FEV1R = 1.8,
E_TRT = 0, SIGMA = 0.2` and converges in 10 iterations (objective -246.747, `expected/fit.json`):

| Parameter | Generating value | Estimate (SE) |
|---|---|---|
| FEV1R | 2.0 | 2.184 (0.033) |
| E_TRT | 0.10 (realized about -0.04) | -0.039 (0.020) |
| SHIFT_E | -0.25 | -0.266 (0.008) |
| SIGMA | 0.1225 | 0.1239 (0.0034) |
| T_RE | -2.944 (p = 0.05) | -2.61 (0.16), p = 0.069 |
| T_ER | -1.735 (p = 0.15) | -1.65 (0.28), p = 0.161 |
| PI_E | -2.197 (p = 0.10) | -1.74 (0.74) |
| Var(ETA_FEV1R) | 0.03 | 0.0074 (0.0019) |

`E_TRT` follows the realized arm imbalance: ten subjects per arm cannot separate a 10% treatment effect
on the mean from a between-subject SD of 17%. The between-subject variance is underestimated.

**What the fit does not certify.** The uncertainty report is not qualified: the observed Hessian at the
fitted point is indefinite (smallest eigenvalue -0.68 along PI_E, T_ER, E_TRT, T_RE and the Omega
coordinate), so its covariance is the ridge's. And the objective depends on the path to it: a cold
`evaluate-population --agq-nodes 11` at the fitted values gives -246.358, 0.39 nats above the fit's
-246.747, because the cold mode search for subject `s01` stops at the other of its two conditional
modes (the fit's warm-started search reached the better one). The same happens under Laplace: an
`rtr` Laplace fit from the same start reports -246.120, and a cold Laplace evaluation at its estimates
-242.645 (`s01` at `eta = -0.224` in the fit, `-0.124` cold). Since issue #392 the fit's closing
evaluation searches each subject from both its warm start and the prior mean and keeps the lower
joint objective, and its conditional-Hessian audit names the subject whose two searches disagree:
`s01`, joint objective -12.36 from the warm start against -8.98 from the prior mean, the warm mode
kept (its term -9.398 against -9.009: the 0.39 nats a cold evaluation adds). That line also stands in
the fit's boundary diagnostics. The mode search is still local (issue #203 studied the Laplace and
multimodality questions for hidden Markov models). Treat these estimates as illustrative.

## Limitations

- No predictive-check figure: `mantra vpc` refuses a hidden Markov endpoint by name; such an endpoint needs a check of the decoded states, which is not built.
- Treatment on the emission mean only, no variability on transitions (issue #385); no PRO (issue #386).
- The objective's mode search is local: a subject with two conditional modes can give different
  objective values depending on where its search starts (above).
- A small design; the transition logits and the initial-state logit are estimated imprecisely.
- No dropout or missing visits, although a missing record is handled (the chain continues across it).

## References

- Brekkan A, Jönsson S, Karlsson MO, Plan EL. Handling underlying discrete variables with bivariate
  mixed hidden Markov models in NONMEM. J Pharmacokinet Pharmacodyn. 2019;46(6):591-604.
  [doi:10.1007/s10928-019-09658-z](https://doi.org/10.1007/s10928-019-09658-z)
