# Positive network rates in the PK model

**A network that cannot go negative helped under one error model and hurt under the other.**
With the combined SD, a network on all five rates of the [seven-parameter model](huang-pk.md)
had a lower repeat-dose error than that model, in four of five starting draws. With the fixed 1 nM SD, both network models
fitted dose 1 more closely and predicted doses 2 and 3 much worse. Keeping amounts positive
removes the sign failures of the [earlier networks](huang-training.md). It does not by itself
make a network extrapolate.

**Everything here is post hoc and exploratory.** We had seen doses 2 and 3 and the earlier
networks' failures before choosing this model form, its inputs and its size. The "better"
network below is chosen by its error on doses 2 and 3. No network fit converged within its
500 iterations.

![Seven-parameter model and two positive-rate network models over three doses](assets/huang_positive_network.png)

Filled points are the dose 1 means from [Takahashi et al. (2020), Fig. 1](https://doi.org/10.1007/s10637-019-00844-x)
that every model here is fitted to. Open points are doses 2 and 3. The [digitization](data/huang_takahashi2020_fig1.json)
is adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figure shows the
fits under the error model of the better network.

## Differences from the article

The pilot copies the method of [Huang et al. (2026)](https://doi.org/10.1007/s10928-026-10072-5).
We read the article's [open-access text](https://pmc-oa-opendata.s3.amazonaws.com/PMC13777853.1/PMC13777853.1.txt)
for three questions: whether it guards against negative concentrations, what it trains on, and
how else it differs from the pilot. The supplement was not read, so we could not confirm whether
this study is among the article's training or test sets.

<!-- article:start -->
| Topic | Article | This pilot | Where | Quote |
| --- | --- | --- | --- | --- |
| Positivity safeguard | None is described. The output layer is linear and gives each state's derivative with either sign. The states are concentrations, not logarithms. The only clamp is on the loss. | The same: nothing keeps a state positive in the NumPy, Rust or CLI networks. | Methods, Model structure and strategy | "which is the predicted dynamics" |
| Clamp | The loss is clamped at 1e-9 for stability of backpropagation. It is not a clamp on a state. | No clamp on the loss. The loss divisor is floored at 10% of the observation. | Methods, Model structure and strategy | "clamped at" |
| Logarithmic loss | Tried and set aside. | Not used. | Discussion | "A log-transformed loss function was also evaluated (data not shown), which can also improve the training, but was excluded" |
| Training data | First-cycle means of four analytes from many studies, at five dose levels from 0.1 to 2.4 mg/kg, split at random into training and validation. The whole single-dose set has 1557 means. | One study, two dose levels (1 and 1.25 mg/kg), 46 means of three analytes. | Methods, Data structure and process | "only the first dosing cycle was used for model training" |
| Held out | Every repeat-dose regimen, and single doses at the other levels up to 3.3 mg/kg. | Doses 2 and 3 of the same two arms. | Methods, Data structure and process | "All the multiple dose regimen PK data was assigned to test dataset" |
| Time after a dose in training | Up to 21 days after a single dose. The Discussion says this length is what supports repeat-dose prediction and advises at least five terminal half-lives. | 7 days: the second dose arrives on day 7, so no training mean is later. | Methods, Data structure and process | "is between 0 and 21 days" |
| Why that length matters | Extrapolation in time beyond the training range was "suboptimal". | Later doses add to carried-over amounts, so the states leave the region dose 1 covered. | Discussion | "the single-dose training data in this study covered a sufficiently long time after dosing to support this procedure" |
| Analytes required for training | A dose level without all four analytes is test data only. | The study has no conjugated MMAE, and the joint network is trained on it with three analytes. | Methods, Data structure and process | "any dose level that has completely missing data for any one of the four states (tmAbs, acMMAE, fMMAE, ADCs) was excluded from the training dataset and assigned to the test dataset" |
| Checkpoint | Lowest validation loss. | Last iterate: two curves leave no validation set. | Methods, Model structure and strategy | "the best model checkpoint with the lowest validation loss was saved" |
| Solver | Adaptive dopri5 in torchdiffeq. | Fixed RK4 steps of at most 0.05 day in NumPy and Rust training; the CLI's integrator in `mantra fit`. | Methods, Model structure and strategy | "to integrate through time with relative tolerance and absolute tolerance of 1e-6 and 1e-9" |
| Activation | SELU. | Exact SELU in NumPy; a smooth approximation in Rust and the CLI. | Methods, Model structure and strategy | "each hidden layer has 32 neurons with SELU activation function" |
| Loss normalization | Eq. 7 prints the divisor as the prediction; this sentence names the observation. The text does not settle which. | Eq. 7 with the prediction as divisor, floored at 10% of the observation. The CLI fit uses a Gaussian likelihood instead. | Methods, Model structure and strategy | "the loss values were normalized not only by the observation values but also by administered the dose" |
| Repeat dosing | Observed states keep their values and gain the dose; latent states restart at zero. | The same. | Methods, Model structure and strategy | "the “latent states” were reset to zero before the addition" |
| Start and epochs | Normal weights with SD 0.01, zero biases, Adam. | The same in NumPy and Rust; L-BFGS for at most 200 iterations in the CLI. | Methods, Model structure and strategy | "Training ran for 1000 epochs for the single-state NODE and 6000 epochs for the multiple-states NODE" |
<!-- article:end -->

The article describes no positivity safeguard, so its absence here is not a departure from
the method. The larger differences are in the data. The article trains on many studies across a
24-fold dose range and follows each single dose for up to 21 days. The pilot has two dose levels
25% apart and 7 days. At the second and third doses the states pass beyond anything dose 1 showed
the network, and an unconstrained derivative is free to cross zero there.

## The model

The seven-parameter model has five rates: distribution out and back, antibody elimination,
central deconjugation and free MMAE elimination. Every loss from a compartment is a rate times
that compartment's own amount, and every gain is another compartment's loss. We keep that and
let a rate depend on the state:

- **Deconjugation network.** Deconjugation alone becomes a network output; the other four rates
  stay constants. We chose deconjugation because it couples ADC and free MMAE, the two analytes
  with the largest errors in the seven-parameter model. Free MMAE elimination touches one analyte.
- **All-rate network.** One network gives all five rates.

Each network has three inputs, four `tanh` units and one `positive` output per rate, which is
the softplus of the output unit in units of 1/day. The inputs are the amounts in central ADC,
central bare antibody and free payload, in mg/kg of dose. These are the model's three
concentrations up to its two volumes, which stay parameters. The grammar accepted this form
as documented; nothing was refused.

Each network model **starts as the fitted seven-parameter model**. The output layer's weights
start at zero and each output bias at the inverse softplus of the fitted rate. The hidden layer
starts from seeded normal draws with SD 0.5. The driver asserts that the starting objective
equals the seven-parameter fit's.

## Fits

`mantra fit` with L-BFGS on the 46 dose 1 means, both arms and three analytes jointly, as in
the [PK driver](../scripts/huang_pk.py). The objective is `FixedEffectsLikelihood`. The solver
settings are the defaults: the networks make the system nonlinear, so it runs on the integrator
(`bdf`), and the gradient realization is `network_forward`. No explicit stepper was needed.

<!-- fits:start -->
| Model | Trained on | Parameters | Iterations | Converged | NLL at start | Final NLL | Seconds |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Deconjugation network, fixed | dose 1 | 27 | 500 | no | 2172.8009 | 1441.3714 | 26 |
| All-rate network, fixed | dose 1 | 43 | 500 | no | 2172.8009 | 1059.9352 | 35 |
| Deconjugation network, combined | dose 1 | 27 | 500 | no | 133.4148 | 107.3157 | 40 |
| All-rate network, combined | dose 1 | 43 | 500 | no | 133.4148 | 105.0450 | 45 |
| All-rate network, combined | doses 1 and 2 | 43 | 500 | no | 175.0413 | 132.8809 | 54 |
| Seven-parameter PK, fixed | doses 1 and 2 | 7 | 69 | yes | 2673.5721 | 2632.3455 | 1 |
| Seven-parameter PK, combined | doses 1 and 2 | 7 | 34 | yes | 175.0413 | 168.4842 | 0 |
<!-- fits:end -->

A network fit that stops at its limit is a last iterate, not an optimum.

## Repeat-dose performance

The metric is the [baseline page's](huang-pk.md), $100\sum_i |p_i-y_i|/\sum_i y_i$ over the
59 means of doses 2 and 3 per curve. Each cell gives the error at the digitized times, then
with the [assigned sides](huang-sample-times.md). The first four rows are new. The others are
the recorded fits.

<!-- errors:start -->
| Model | TAb/A | TAb/B | ADC/A | ADC/B | fMMAE/A | fMMAE/B | Mean, digitized | Mean, assigned | Nonpositive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deconjugation network, fixed | 5.5 → 5.5 | 30.3 → 23.0 | 46.1 → 30.7 | 44.8 → 33.1 | 266.8 → 267.0 | 146.0 → 146.3 | 89.9 | 84.3 | 0 of 59 |
| All-rate network, fixed | 35.0 → 35.5 | 50.1 → 38.3 | 47.2 → 31.2 | 46.6 → 31.4 | 136.7 → 136.8 | 51.3 → 51.6 | 61.1 | 54.1 | 0 of 59 |
| Deconjugation network, combined | 12.1 → 12.2 | 22.1 → 12.5 | 35.3 → 19.5 | 35.8 → 22.3 | 45.0 → 45.3 | 7.9 → 8.5 | 26.4 | 20.1 | 0 of 59 |
| All-rate network, combined | 14.4 → 14.4 | 22.8 → 9.9 | 30.5 → 15.0 | 38.1 → 25.3 | 11.0 → 11.1 | 16.5 → 16.5 | 22.2 | 15.4 | 0 of 59 |
| Seven-parameter PK, fixed | 10.4 → 10.6 | 22.8 → 13.7 | 36.2 → 20.4 | 40.8 → 29.0 | 19.1 → 19.2 | 24.2 → 24.1 | 25.6 | 19.5 | 0 of 59 |
| Seven-parameter PK, combined | 7.2 → 7.2 | 27.6 → 20.9 | 36.6 → 23.1 | 43.5 → 33.8 | 28.0 → 28.0 | 21.7 → 21.5 | 27.4 | 22.4 | 0 of 59 |
| Joint neural, CLI | 873.3 → 882.5 | 831.3 → 864.2 | 753.3 → 749.9 | 614.0 → 598.7 | 1596.9 → 1594.8 | 887.9 → 882.1 | 926.1 | 928.7 | 32 of 59 |
| Joint neural, Rust Eq. 7 | 43.7 → 43.6 | 44.5 → 30.4 | 49.1 → 31.4 | 47.9 → 32.9 | 110.6 → 111.0 | 45.1 → 45.1 | 56.8 | 49.1 | 22 of 59 |
| Joint neural, NumPy | 40.4 → 40.4 | 55.7 → 41.3 | 72.6 → 49.7 | 61.7 → 41.5 | 63.7 → 64.0 | 67.7 → 68.2 | 60.3 | 50.9 | 14 of 59 |
| Separate neural, CLI | 11.1 → 11.0 | 23.9 → 13.4 | 31.7 → 16.8 | 35.0 → 23.7 | 162.2 → 162.0 | 146.2 → 146.1 | 68.4 | 62.2 | 17 of 59 |
| Separate neural, Rust Eq. 7 | 10.4 → 10.5 | 22.9 → 13.6 | 34.4 → 20.1 | 42.1 → 31.9 | 347.4 → 348.0 | 212.7 → 213.6 | 111.7 | 106.3 | 0 of 59 |
| Separate neural, NumPy | 10.6 → 10.7 | 22.7 → 13.1 | 34.6 → 20.2 | 42.5 → 32.1 | 364.2 → 364.8 | 229.8 → 230.7 | 117.4 | 111.9 | 0 of 59 |
<!-- errors:end -->

**The nonpositive column is no test of the new models.** Their equations cannot produce a
negative amount. The comparison that matters is their error against the seven-parameter model.

- **Combined SD.** The all-rate network improved five of the six curves and was worse for TAb
  in arm A. The deconjugation network was close to the
  seven-parameter model in the mean, better for ADC and worse for free MMAE in arm A.
- **Fixed SD.** Both networks were worse than the seven-parameter model, mostly through free
  MMAE. The table of learned rates shows why: deconjugation reaches 100 per day in one model and
  free MMAE elimination falls to zero in the other.

<!-- rates:start -->
| Model | Rate | Seven-parameter value | Range over dose 1 | Range over all three doses |
| --- | --- | ---: | ---: | ---: |
| Deconjugation network, fixed | KDC | 0.617 | 0.192 to 100.865 | 0.192 to 100.865 |
| All-rate network, fixed | K12 | 0.114 | 0.000 to 0.002 | 0.000 to 0.002 |
| All-rate network, fixed | K21 | 0.789 | 1.945 to 2.356 | 1.945 to 2.540 |
| All-rate network, fixed | KE | 0.293 | 0.000 to 0.525 | 0.000 to 4.366 |
| All-rate network, fixed | KDC | 0.617 | 0.192 to 7.231 | 0.187 to 7.231 |
| All-rate network, fixed | KF | 0.210 | 0.000 to 0.000 | 0.000 to 0.000 |
| Deconjugation network, combined | KDC | 0.511 | 0.093 to 2.434 | 0.093 to 3.624 |
| All-rate network, combined | K12 | 0.471 | 0.008 to 0.400 | 0.008 to 0.436 |
| All-rate network, combined | K21 | 0.754 | 0.027 to 2.598 | 0.026 to 3.868 |
| All-rate network, combined | KE | 0.277 | 0.000 to 0.922 | 0.000 to 1.352 |
| All-rate network, combined | KDC | 0.511 | 0.317 to 2.342 | 0.317 to 2.342 |
| All-rate network, combined | KF | 0.451 | 0.126 to 7.373 | 0.091 to 7.373 |
<!-- rates:end -->

### Other draws of the hidden layer

One seed is one path through a nonconvex objective. Each model was refitted from four more
draws of the hidden layer, with the same zero output weights and the same starting objective.

<!-- draws:start -->
| Model | Draws | Final NLL | Mean, digitized | Mean, assigned | Below its seven-parameter PK, assigned | Below the fixed-SD seven-parameter PK, assigned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deconjugation network, fixed | 5 | 1348.7 to 1441.6 | 43.2 to 118.9 | 38.3 to 111.9 | 0 of 5 | 0 of 5 |
| All-rate network, fixed | 5 | 919.8 to 1059.9 | 47.1 to 105.9 | 40.6 to 108.2 | 0 of 5 | 0 of 5 |
| Deconjugation network, combined | 5 | 107.3 to 107.7 | 23.8 to 54.3 | 17.7 to 47.2 | 3 of 5 | 1 of 5 |
| All-rate network, combined | 5 | 105.0 to 105.8 | 21.6 to 29.3 | 15.3 to 22.2 | 5 of 5 | 4 of 5 |
<!-- draws:end -->

The all-rate network with the combined SD held its advantage over its own baseline in every
draw, and over the fixed-SD seven-parameter model, the best baseline, in four of five. The
deconjugation network did not. No fixed-SD draw came close to the seven-parameter model.

## Is it the model or the missing repeat-dose data?

A separate question, with a separate split. The better network and the seven-parameter model
were refitted on doses 1 and 2 and scored on the 47 means after the third dose alone. Dose 2 adds
only 12 means: the end of infusion on day 8 and the predose sample of day 15 for each curve, by
their assigned sides. Each cell gives the error with the assigned sides.

<!-- third:start -->
| Model | Trained on | TAb/A | TAb/B | ADC/A | ADC/B | fMMAE/A | fMMAE/B | Mean, digitized | Mean, assigned |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All-rate network, combined | dose 1 | 14.5 | 8.8 | 15.9 | 30.2 | 10.3 | 16.6 | 24.6 | 16.0 |
| All-rate network, combined | doses 1 and 2 | 8.9 | 13.4 | 15.6 | 28.9 | 20.7 | 8.1 | 23.6 | 15.9 |
| Seven-parameter PK, fixed | dose 1 | 10.4 | 16.1 | 21.7 | 33.8 | 19.1 | 25.2 | 28.8 | 21.1 |
| Seven-parameter PK, fixed | doses 1 and 2 | 7.9 | 18.3 | 21.2 | 33.1 | 22.0 | 22.5 | 28.5 | 20.8 |
| Seven-parameter PK, combined | dose 1 | 7.7 | 23.3 | 23.7 | 38.5 | 30.6 | 20.6 | 30.4 | 24.1 |
| Seven-parameter PK, combined | doses 1 and 2 | 7.6 | 19.5 | 18.5 | 39.1 | 45.4 | 16.2 | 31.3 | 24.4 |
<!-- third:end -->

Adding dose 2 moved no model's mean error on dose 3 by more than half a point with the assigned
sides, or by more than one point at the digitized times. Individual curves
moved in both directions. In this study the second dose's two samples per curve do not carry
enough to change the prediction of the third. The gap between the models is larger than the
effect of the extra data. The existing unconstrained networks were not retrained.

## Checks

The [driver](../scripts/huang_positive_network.py) solves every fitted model again with an
independent DOP853 solve that restarts at each dose and carries eliminated antibody and payload,
so both balances are checked. It rebuilds each Gaussian negative log likelihood from the
training means.

<!-- checks:start -->
21 of the 21 network fits stopped at the iteration limit without converging. Across the 23 fits, the largest difference between a `mantra simulate` curve and the independent solve was 9.8e-07 of the curve's largest value. 3 of them returned a negative `mantra simulate` prediction somewhere on the grid, the lowest -3.8e-09 nM, and 7 of their predictions at the scored times were nonpositive. The 23 fits took 9.0 minutes in total on two threads of a machine that was running other work.
<!-- checks:end -->

The equations keep amounts nonnegative, but an integrator at a finite tolerance does not hold
that to the last digit. In three fixed-SD draws of the all-rate network an amount decayed to
zero and the solver returned values a few billionths of a nM below it. The metric counts those
as nonpositive. A value below $-10^{-6}$ nM fails the run. None of the four models in the
main table is affected.

## What we could not verify

- Whether the article's training or test sets include this study (the supplement was not read).
- Which divisor the article's loss uses: its Eq. 7 and its text disagree.
- Any network optimum: all 21 network fits are last iterates at 500 iterations.
- That the all-rate network's advantage holds beyond this study, these two arms and five draws.

## Reproduction

```sh
python3 validation/scripts/huang_positive_network.py --mode full
python3 validation/scripts/huang_positive_network.py --mode full --check
```

Inputs and raw CLI output stay under `target/huang-positive/full`. `--reuse` keeps a finished
fit there when its inputs and options are byte-identical. The recorded fits come from two runs:
13 from a run that stopped in a check on a later fit, with their times read from its log, and
10 from the next. The [report](reports/huang_positive_network.json) holds every fit, curve and score. The
[smoke report](reports/huang_positive_network_smoke.json) and [smoke plot](assets/huang_positive_network-smoke.png)
use two iterations per fit and one extra draw.
