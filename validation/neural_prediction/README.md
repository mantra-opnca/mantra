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

## Expectations

<!-- expectations:start -->
<!-- expectations:end -->

## The learned covariate effect

![Typical clearance on slices through each covariate, by arm](assets/neural_learned_effect.svg)

![The same fits as the clearance variability falls](assets/neural_variability_ladder.svg)

![Held-out typical predictions against the truth's, and held-out NLL](assets/neural_held_out_covariate.svg)

The penalty chosen on held-out subjects:

<!-- validation:start -->
<!-- validation:end -->

## The network in the dynamics

![Elimination rate per amount, learned against true](assets/neural_dynamics_rate.svg)

![Typical prediction error over time, held out and beyond training](assets/neural_dynamics_prediction.svg)

## Every fit

<!-- fits:start -->
<!-- fits:end -->
