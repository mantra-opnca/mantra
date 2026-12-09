# A learned covariate effect: a feed-forward network on clearance

How do weight and age change clearance, when you do not want to commit to a power law or a
maturation function in advance? One answer is to let a small neural network learn the shape. In
this example clearance is the typical value times a feed-forward network of weight and age. The
network is declared in the model package itself, with its architecture, input scaling and weights
written as ordinary parameters, so the fit, its derivatives and the reports treat it like any
other model expression.

**Provenance:** inspired by Valderrama et al. (2024), who add neural-network components to existing
population PK models. The network, its seeded Glorot initialization and the data are the repository
fixture `fixtures/neural_covariate.*`, built by `validation/scripts/neural_network_examples.py`
(promoted unchanged). The "true" covariate effect is the network at its random initial weights,
not a physiological relationship. Values are illustrative; no published model is reproduced.
**Status:** runnable. This example is a regression check, not validation. Network lowering, exact
derivatives against an independent oracle, fitting and prediction are documented in
[`docs/neural-networks.md`](../../../docs/neural-networks.md) and checked in
[`validation/neural_prediction/`](../../../validation/neural_prediction/README.md); the weight
penalty is a population prior ([`validation/population_prior/`](../../../validation/population_prior/README.md)).

## Model

Oral one-compartment PK, first-order absorption, time in hours:

    CL_i = CL * f(WT, AGE) * exp(ETA_CL)
    V_i  = V * exp(ETA_V)
    Ka_i = Ka * exp(ETA_KA)

`f` is the network `EFF` with output `EFFECT`:

    x = ((WT - 70 kg) / 15 kg, (AGE - 45 a) / 15 a)
    h = tanh(W1 x + b1)                   4 hidden units (W1 is 4 x 2)
    f = log(1 + exp(W2 h + b2))           the `positive` output transform (softplus), unit 1

That is 17 weights and biases, each an ordinary real-domain, dimensionless parameter named
`EFF_L<layer>_W<unit>_<input>` or `EFF_L<layer>_B<unit>`. They were drawn by `mantra model
add-network --seed 17` (Glorot uniform; the package records the recipe and the digest of the draw).
Compilation lowers the network call into ordinary scalar definitions, so the fit's derivatives are
exact with no network-specific code (`inspect` workflow).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 4.0 | L/h | positive | clearance scale |
| V | 20.0 | L | positive | volume |
| Ka | 1.2 | 1/h | positive | absorption rate constant |
| EFF_* (17) | Glorot draw, seed 17 | 1 | real | network weights and biases |
| SIGMA_ADD | 0.05 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

Omega is a dense 3 x 3 block over `ETA_CL`, `ETA_V` and `ETA_KA`: variances 0.09, 0.09 and 0.16,
`Cov(ETA_CL, ETA_V) = 0.01`, every covariance estimated. At the generating weights the typical
clearance runs from about 1.1 L/h (50 kg, 25 years) to 6.3 L/h (50 kg, 70 years): a strong,
non-monotone age and weight effect that no single power law describes.

## Data

The fixture's data set: 24 subjects (WT 50-95 kg, AGE 22-72 years), 100 mg oral at time 0, 10
concentrations each (240 records). It was simulated by the validation script from this package's
own values with seed 56 (`generator = "none"`: the file is kept as it is).

## Likelihood and objective

Concentration uses `combined_normal`. A network with 17 free weights on 24 subjects is
over-parameterized: without a penalty, the default fit did not converge in 30 iterations, and the
first-layer weights grew past 60 in magnitude, saturating the `tanh` units. The fits here therefore
add a declared **L2 weight penalty**, `weight-prior.json`
(`mantra.population-prior/v1alpha1`): an independent `normal(0, 1)` on each weight's chart
coordinate (identity), the same form the neural evidence uses. Under it the fit minimizes
`LaplaceContinuous` plus the prior's negative log density, a MAP estimate the result names
`map(LaplaceContinuous)` and reports with the two parts apart (`population_prior`). The
`evaluate` workflow is the plain `LaplaceContinuous` objective at the package's values, with no
prior.

The parameter uncertainty of a network fit is **conditional on the weights held at their
estimates** (`network_weights: conditional`, the default): the weights have no standard error, a
parameter the network can trade off against (here `CL`) gets a conditional standard error smaller
than its marginal one, and the report is never qualified (diagnostic
`conditional_on_network_weights`). The penalty's sd of 1 is a choice of this example, not a
recommendation.

## Running it

```sh
D=examples/models/neural-covariate-effect
target/release/mantra model check $D/model.json
target/release/mantra inspect-model $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 19 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --population-prior $D/weight-prior.json \
  --optimizer lbfgs --max-iterations 150 --threads 1
target/release/mantra fit $D/model.json $D/events.json --population-prior $D/weight-prior.json \
  --max-iterations 150 --threads 1                              # rtr, full tier
```

Both fits start from `CL = 3, V = 25, Ka = 0.8` with the weights at their package values. `lbfgs`
(the optimizer the neural evidence used) converges in 104 iterations in about 2 s. The default
`rtr` converges in 102 iterations in about 15 s to the same optimum: the MAP objectives agree to
5e-8, and `CL` to 7e-5 relative. `rtr` needs more than its default 30 iterations here, hence
`--max-iterations 150`. Its fixed-effect metric replaced the eta = 0 expected information with
conditional Gauss-Newton at every assembly, because the eta = 0 block is rank-deficient in the
weights.

| Quantity | Generating | MAP estimate |
|---|---|---|
| CL (L/h) | 4.0 | 6.58 (SE 0.40, conditional) |
| V (L) | 20.0 | 22.5 (SE 2.0, conditional) |
| Ka (1/h) | 1.2 | 1.15 (SE 0.11, conditional) |
| typical CL_i at the 24 subjects' covariates, fit / generating | 1 | 0.89 to 1.21 (median 0.96) |
| omega² CL, V, KA | 0.09, 0.09, 0.16 | 0.086, 0.172, 0.163 |

`CL` alone is not comparable with its generating value: it multiplies the network's output, and
the output's bias can absorb any rescaling, so only the product `CL * f(WT, AGE)` is determined.
Inside the data's covariate range the fitted typical clearance is within about 20% of the
generating one at every subject. At the corners of that range it differs more (95 kg and 70 years:
8.6 against 5.6 L/h), where no subject was observed. The learned weights are not the generating
weights, and no individual weight means anything on its own.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Prediction-corrected, because the learned covariate effect gives each subject a different typical profile. One observed median of 21 statistics (at 12 h) falls just outside its interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The covariate effect is learned from 24 subjects: interpolation within the observed
  weight-age range only, and a different penalty sd gives a different curve.
- Uncertainty is conditional on the weights and never qualified; the marginal uncertainty of the
  learned curve is not reported.
- No held-out check is shown here; `validation/neural_prediction/` compares held-out prediction
  with conventional covariate models.

## References

- Valderrama D, Ponce-Bobadilla AV, Mensing S, Froehlich H, Stodtmann S. Integrating machine
  learning with pharmacokinetic models: benefits of scientific machine learning in adding neural
  networks components to existing PK models. CPT Pharmacometrics Syst Pharmacol. 2024;13(1):41-53.
  [doi:10.1002/psp4.13054](https://doi.org/10.1002/psp4.13054)
- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
