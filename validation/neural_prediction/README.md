# What fitted networks predict (issue #103)

**Question.** What does a fitted network predict, against the function that generated the data:
how close is the learned function to the truth over the data's range and beyond it, how smooth is
it, how much does it depend on the initialization, the weight penalty and the information in the
data, and how do its predictions of held-out subjects and doses compare with a correctly specified
mechanistic model and a misspecified simple one?

**Protocol.** [`predeclared.json`](predeclared.json) fixes the truths, designs, seeds, arms, budgets
and three expectations; it was committed before the study ran. Two scenarios:

- **A covariate network.** An oral one-compartment model whose true clearance is
  `CL (WT/70)^0.75 (0.3 + 0.7 CRCL^2 / (55^2 + CRCL^2))`, fitted with clearance
  `CL * network(EFF, [WT, AGE, CRCL, ALB], EFFECT)` (31 weights, one hidden tanh layer of 5; AGE
  and ALB have no true effect) on 200 subjects, and scored on 100 held-out subjects. Arms: five
  initialization seeds under a `normal(0, 1)` weight penalty; five independently simulated data
  sets; the penalty chosen from `{0.1, 0.3, 1, 3}` on 50 held-out training subjects, then refitted
  on all 200 with an output gain of 0.01; 1000 subjects; and the clearance variability lowered from
  30% to 10% and 3% CV. Comparators: the truth's form with its parameters estimated, and a power law
  in WT and CRCL.
- **A network in the dynamics.** A two-compartment `generic_ode` whose central balance truly loses
  a saturable, renal-function-dependent `VMAX sqrt(RENAL/60) A / (KMA + A)` besides its linear
  clearance, fitted as the linear model plus `network(FLUX, [Central, RENAL], RATE)` (33 weights,
  output gain 0.01) on 40 subjects at 30, 120 and 400 mg doses, and scored on 20 held-out subjects
  at those doses and 12 new subjects at 1000 mg, beyond any amount in training. Comparators: the
  truth's form estimated, and the linear model alone.

Every fit is `lbfgs` on the declared objective plus the weight penalty (`map(LaplaceContinuous)`),
its stop named (`converged`, `noise_floor`, `no_step`, `budget`); every fit's typical predictions
are checked against the network the figures draw (`network_eval.py`), so a plotted learned
function is the one MANTRA fitted. Run with `just on-demand neural-prediction` (about two hours, on
a clean tree). The tables are rendered from
[`reports/neural_prediction.json`](reports/neural_prediction.json) by
`validation/scripts/render_neural_prediction.py`.

## Findings

<!-- findings:start -->
- **Stops.** Of the covariate network fits, 28 stopped `no_step`, 1 stopped `budget`.
- **penalty sd 1: 4 distinct optima from five seeds**, lowest objective first: seeds 4, 5 at 480.202 (held-out NLL +19.0, RMS 19.9%); seed 3 at 483.073 (held-out NLL +19.0, RMS 13.5%); seed 1 at 486.361 (held-out NLL +10.7, RMS 15.4%); seed 2 at 487.105 (held-out NLL +17.7, RMS 15.8%). Fits sharing an optimum agree in objective to 1e-7 while their weights differ by up to 2.09.
- **penalty sd 0.3: 2 distinct optima from five seeds**, lowest objective first: seeds 1, 2, 4 at 471.434 (held-out NLL +6.9, RMS 6.7%); seeds 3, 5 at 472.794 (held-out NLL +14.8, RMS 11.1%). Fits sharing an optimum agree in objective to 1e-7 while their weights differ by up to 1.16.
- **1000 subjects: 3 distinct optima from five seeds**, lowest objective first: seeds 1, 3, 5 at 2470.604 (held-out NLL -0.3, RMS 5.3%); seed 2 at 2475.607 (held-out NLL +0.8, RMS 4.4%); seed 4 at 2477.708 (held-out NLL -0.3, RMS 4.5%). Fits sharing an optimum agree in objective to 1e-7 while their weights differ by up to 2.87.
- **The worst held-out subject under penalty sd 1** (WT 114 kg, AGE 20 a, CRCL 17 mL/min, ALB 29 g/L) has its typical CL off by +128% at worst across the five seeds; each of its covariates is inside the training design's range. There the mechanistic fit is off by -8%, the power law by -2%, the penalty sd 0.3 fits by +26% to +51% and the 1000-subject fits by -9% to -2%.
- **The learned elimination rate** is within 20% of the truth's from 5 mg to 1000 mg in central at renal function 40 and 100 mL/min, and 2.4 to 4.6 times it at 0.3 mg.
- **NLL above the truth's, held-out subjects at the training doses:** mechanistic 6.3, network 12.0 to 13.0, linear 56.4.
- **NLL above the truth's, subjects at 1000 mg:** mechanistic 0.9, network 1.9 to 3.0, linear 27.1.
<!-- findings:end -->

### Reading

- **A network learns a smooth, correct covariate effect where the data carry the signal.** At 3%
  clearance IIV the three seeds lie on the true CRCL and WT curves (E1 met), and at 1000 subjects
  the five seeds do too, with held-out NLL within about one unit of the truth's. At 200 subjects
  and 30% IIV the same network, penalty and optimizer give wavy curves and a spurious AGE effect:
  the wiggles are the subjects' clearance noise being fitted, not an optimizer failure, since the
  same fits flatten as the noise falls with nothing else changed.
- **Seeds land in a few local optima, not everywhere.** Fits from different seeds that share an
  objective to 1e-7 have different weights: they are one function with its hidden units relabelled.
  Which optimum a seed reaches is what moves the curve, and is the between-seed spread E2 measures.
- **E2 is missed for that reason.** The penalty chosen on held-out subjects (sd 0.3) removes the
  wiggles but leaves two optima, the lower-objective one also the better held out; the spread is
  between them, not a drift around one answer. Choosing the lowest training objective among several
  seeds would have picked the better optimum here. Under the weaker sd 1 penalty it would not: the
  lowest training objective is among the worst held out and the best held-out fit is third by
  objective, the over-fitting the penalty is chosen to control.
- **Held-out error concentrates in a sparsely sampled corner.** The worst-predicted held-out
  subject is heavy, young, with low renal function and albumin; each covariate is inside its
  training range, the combination is barely sampled. The vertical streaks in the sd 1 panel of the
  held-out figure are records of subjects like it. The two parametric comparators, whose shape
  carries into that corner, are within 8% there; the validated-penalty networks are not, and the
  1000-subject networks are again within 10%.
- **In the dynamics, the network learns the saturable elimination wherever the data inform it.**
  From 5 mg up the learned rate stays within 20% of the truth's at both renal functions, including
  at 1000 mg, beyond any amount in training, where the network's NLL is a few units from the
  truth's (tanh saturation matching Michaelis-Menten saturation is a favourable case, not a general
  property). Below a few milligrams the concentrations sit under the additive error and carry
  little information about the rate, and the network's rate there is several times the truth's. The
  held-out typical predictions are furthest off at the 12 h trough of the 30 mg subjects (the
  prediction figure); this page does not apportion the held-out NLL excess between amount ranges.
- **E3 is missed, and was set too tight.** The networks' held-out NLL is about 12 above the truth's;
  the correctly specified mechanistic fit is itself about 6 above it, so a bound of 5 asked the
  network to beat the right model's own estimation error. The network is about 6 worse than the
  mechanistic form and about 44 better than the linear model; the miss is reported as declared.
- **All but one covariate network fit stopped on `no_step`; the other ran out its budget.** Fits that
  reached one optimum from different seeds agree in objective to 1e-7, so those stops are at an
  optimum to about that precision; the stop is still not called convergence. The three dynamics
  networks converged, each after 1600 to 2350 L-BFGS iterations (33 to 50 minutes). Whether a
  curvature-using optimizer (RTR, BFGS, RBFGS, `joint-simultaneous`) stops more cleanly at these
  sizes is the next comparison.

## Expectations

<!-- expectations:start -->
| expectation | measured | verdict |
|:---|:---|:---|
| E1 smooth given signal | RMS error of typical CL at 3% IIV: 3.1%, 3.2%, 2.4% | met |
| E2 validated penalty | between-seed spread 2.63% | missed |
| E3 dynamics in range | held-out NLL above the truth's: 12.1, 12.0, 13.0 | missed |
<!-- expectations:end -->

## The learned covariate effect

![Typical clearance on slices through each covariate, by arm](assets/neural_learned_effect.svg)

![The same fits as the clearance variability falls](assets/neural_variability_ladder.svg)

![Held-out typical predictions against the truth's, and held-out NLL](assets/neural_held_out_covariate.svg)

The penalty chosen on held-out subjects:

<!-- validation:start -->
| penalty sd | mean validation NLL (50 subjects) | relative to the best |
|---:|---:|---:|
| 0.1 | 136.94 | +5.72 |
| 0.3 | 131.22 | +0.00 |
| 1.0 | 131.85 | +0.62 |
| 3.0 | 136.24 | +5.02 |
<!-- validation:end -->

## The network in the dynamics

![Elimination rate per amount, learned against true](assets/neural_dynamics_rate.svg)

![Typical prediction error over time, held out and beyond training](assets/neural_dynamics_prediction.svg)

## Every fit

<!-- fits:start -->
| arm | fit | stop | iterations | seconds | held-out NLL minus truth's | RMS error of typical CL | uncertainty |
|:---|---:|:---|---:|---:|---:|---:|:---|
| covariate mechanistic | 1 | converged | 30 | 0.9 | 1.3 | 2.3% | full |
| covariate power_law | 1 | converged | 38 | 1.5 | 3.4 | 4.3% | full |
| covariate seeds | 1 | no_step | 492 | 8.5 | 10.7 | 15.4% | conditional on network weights |
| covariate seeds | 2 | no_step | 719 | 23.7 | 17.7 | 15.8% | conditional on network weights |
| covariate seeds | 3 | no_step | 340 | 5.5 | 19.0 | 13.5% | conditional on network weights |
| covariate seeds | 4 | no_step | 562 | 8.2 | 19.0 | 19.9% | conditional on network weights |
| covariate seeds | 5 | no_step | 373 | 6.0 | 19.0 | 19.9% | conditional on network weights |
| covariate data_replicates | 1 | no_step | 374 | 5.4 | 19.6 | 15.4% | conditional on network weights |
| covariate data_replicates | 2 | no_step | 419 | 6.3 | 18.5 | 12.5% | conditional on network weights |
| covariate data_replicates | 3 | no_step | 342 | 5.1 | 24.1 | 21.2% | conditional on network weights |
| covariate data_replicates | 4 | no_step | 469 | 6.8 | 26.0 | 13.7% | conditional on network weights |
| covariate data_replicates | 5 | no_step | 425 | 6.1 | 22.5 | 14.0% | conditional on network weights |
| covariate validated_penalty | 1 | no_step | 296 | 4.6 | 6.9 | 6.7% | conditional on network weights |
| covariate validated_penalty | 2 | no_step | 353 | 6.4 | 6.9 | 6.7% | conditional on network weights |
| covariate validated_penalty | 3 | no_step | 267 | 4.4 | 14.8 | 11.1% | conditional on network weights |
| covariate validated_penalty | 4 | no_step | 350 | 6.0 | 6.9 | 6.7% | conditional on network weights |
| covariate validated_penalty | 5 | no_step | 340 | 5.7 | 14.8 | 11.1% | conditional on network weights |
| covariate n1000 | 1 | no_step | 864 | 32.6 | -0.3 | 5.3% | conditional on network weights |
| covariate n1000 | 2 | no_step | 470 | 20.3 | 0.8 | 4.4% | conditional on network weights |
| covariate n1000 | 3 | no_step | 657 | 27.7 | -0.3 | 5.3% | conditional on network weights |
| covariate n1000 | 4 | no_step | 588 | 21.9 | -0.3 | 4.5% | conditional on network weights |
| covariate n1000 | 5 | no_step | 536 | 18.9 | -0.3 | 5.3% | conditional on network weights |
| covariate IIV 30% | 1 | no_step | 492 | 8.2 | - | 15.4% | conditional on network weights |
| covariate IIV 30% | 2 | no_step | 719 | 23.9 | - | 15.8% | conditional on network weights |
| covariate IIV 30% | 3 | no_step | 340 | 5.6 | - | 13.5% | conditional on network weights |
| covariate IIV 10% | 1 | no_step | 991 | 13.9 | - | 6.2% | conditional on network weights |
| covariate IIV 10% | 2 | no_step | 1397 | 18.9 | - | 5.6% | conditional on network weights |
| covariate IIV 10% | 3 | no_step | 811 | 12.2 | - | 5.3% | conditional on network weights |
| covariate IIV 3% | 1 | budget | 3000 | 113.9 | - | 3.1% | conditional on network weights |
| covariate IIV 3% | 2 | no_step | 1110 | 15.1 | - | 3.2% | conditional on network weights |
| covariate IIV 3% | 3 | no_step | 2079 | 27.6 | - | 2.4% | conditional on network weights |
| dynamics mechanistic | 1 | converged | 62 | 9.1 | 6.3 | - | full |
| dynamics linear | 1 | no_step | 33 | 1.2 | 56.4 | - | full |
| dynamics network | 1 | converged | 1974 | 2376.5 | 12.1 | - | conditional on network weights |
| dynamics network | 2 | converged | 2349 | 2950.4 | 12.0 | - | conditional on network weights |
| dynamics network | 3 | converged | 1605 | 2010.4 | 13.0 | - | conditional on network weights |
<!-- fits:end -->
