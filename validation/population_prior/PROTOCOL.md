# Population-prior simulation study: protocol (issue #202)

`protocol.json` is the machine-readable protocol, and its `frozen_digest` the hash of everything
in it but that field. The runner (`validation/scripts/population_prior_study.py`) refuses the
held-out phase unless the protocol is frozen and its digest holds. Amendments are appended to
`protocol.json`'s `amendments`, never edited in place.

## Question

How does a declared population prior behave as an estimator, against the unpenalized fit and
against the control a modeller reaches for (holding the parameters at their historical values),
when the prior is consistent with the data, when it conflicts with them, when the data are sparse
or leave a parameter weakly identified, when the prior's family is wrong, at a variance near zero,
and when the prior is another study's fit? And three decisions that depend on the answer:

- **D1** whether `posterior_local`'s intervals are calibrated where the prior is the truth's
  distribution (S1);
- **D2** whether Karlsson's degrees of freedom from an earlier fit's SE (NONMEM 7.5.1 guide, I.41)
  is offered as a declared opt-in of `prior from-fit`;
- **D3** what the documentation recommends between chart and natural transport (`--transport`
  stays required).

## Data

The one-compartment oral model `fixtures/oral_study.model.json` (CL 4, V 20, Ka 1.2; log-normal
effects with variances 0.09, 0.04, 0.16; proportional error 0.15; 100 mg at time 0), generated in
closed form by NumPy (`numpy.random.default_rng([seed, replicate, scenario])`), independently of
the engine. The designs: rich (0.25 to 24 h, 9 samples), sparse (1 and 8 h), late (6 to 24 h).

## Scenarios and arms

As `protocol.json` lists them: S1 prior-calibrated, S2 conflicting, S3 sparse, S4 prior-dominated,
S5 misspecified family, S6 boundary, S7 sequential. Arms `mle`, `map`, `naive_held`; S7's `pooled`,
`mle` (study B alone) and the four converted priors.

## Metrics

Bias and RMSE of each log fixed effect, each variance and sigma; 95% Wald coverage of each log fixed
effect from the covariance the arm is qualified by (`posterior_local` under a prior), every
replicate in the denominator (a failed or unconverged fit is a miss) and among converged fits;
failures and unconverged fits per arm; S7's mean absolute difference from the pooled fit; median
wall seconds per fit.

## Phases

`smoke` (2 replicates, every commit, decides nothing), `pilot` (20 replicates on development
seeds, sets the thresholds the protocol freezes), `held_out` (200 replicates on seeds not used
before, refused until frozen).

## Thresholds and decision rule

`protocol.json`'s `thresholds` and `decision_rule`, frozen at the owner's gate G-P after the pilot.
