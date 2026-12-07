# Protocol: aggregate contributions derived from an individual model (issue #207)

[`protocol.json`](protocol.json) holds the numbers; this page says what they are for.
[`docs/aggregate-integration.md`](../../docs/aggregate-integration.md) is the decision record
(the estimand, the objective's name and its approximations, what is refused).

## What is run

Every reference is numpy alone (`validation/scripts/aggregate_integration_common.py`): the Emax
regression and the one-compartment oral model in closed form, tensor Gauss-Hermite rules of 40 to
80 nodes, trapezoid rules over shared effects, and individuals drawn one by one.

The model is [`fixtures/emax.model.json`](fixtures/emax.model.json): `E0 exp(kappa_study +
kappa_arm) + EMAX exp(eta_1) DOSE / (ED50 (WT/70)^theta exp(eta_2) + DOSE)` with an additive
residual. It has no dynamics, and is written as a unit intravenous bolus observed at its own time
into a volume of one over the effect, which every kernel evaluates in closed form.

| Part | What it measures |
| --- | --- |
| `accuracy` | Each method's integrated mean and individual variance of an arm against the reference, by budget: a base cell, a cell with four times the variances, a nearly degenerate covariate law, and two laws with the same log mean and variance (a two-component mixture and the normal law it would be summarized as). The audit's own error estimate is recorded beside the true error. |
| `hierarchy` | One study of two arms under a study and an arm effect: the nested objective against a nested reference integral, by the shared rule's kind and order. |
| `window` | An arm observed over a distributed window against the reference, and what taking the nominal visit for it costs; two records of one arm with no `repeated` declared must be refused. |
| `threads` | One evaluation under 1, 2 and 8 threads, byte for byte. |
| `estimation` | Trials simulated at the truth, fitted three ways: every individual's record (`mantra fit`, the benchmark), two studies with individual records and six with arm means (`mixed`), and arm means alone (`aggregate`). The aggregate fits run by the integrated moments (`gauss_hermite`) and by the plug-in and second-order Taylor baselines; the Taylor baseline, whose gradient is differenced, is fitted to arm means only (`mixed_methods`). |

Every individual here is observed once, at one dose, so the two subject-level variances are
separated from the residual variance only by how the spread changes with dose, and a fit creeps
along that direction without ever stopping. Every aggregate fit therefore holds the two
subject-level variances at the package's values (`held`: a population law of the effects taken
as known), and a fit of arm means alone holds the residual SD as well
(`held_without_individuals`): reported means carry the individual variance only through its
division by `n`, beside an arm effect of unknown variance, and no reported dispersion is scored
(#206's summaries past the mean are refused here). Each fit says what it held. The benchmark on
individual records is an ordinary `mantra fit` holding the same subject-level block
(`--held-request`).

Each arm's weight law is the arm's own reported log mean and SD (an `estimated` law, taken as
declared: `estimated_law: plug_in`), except in `misdeclared_law`, where the weights are drawn
from two lognormal halves and the description still declares one normal law with the reported
moments.

## Tiers

- `smoke`: every commit; one base accuracy cell, one small estimation replicate.
- `pilot`: the development seed. Read before the protocol is frozen, and used to set budgets and
  the rule orders.
- `heldout`: the held-out seed, run once under the frozen protocol. `validation/scripts/
  aggregate_integration.py --mode full` refuses a protocol whose `frozen_digest` is not the
  sha256 of the rest of the file.

## Gates and the decision

`gates` in the protocol, applied by `aggregate_integration_common.gates`:

- **accuracy**: the nine-node rule's largest relative error of the mean and of the variance; the
  five-node rule's of the mean; the largest ratio of the 4096-point randomized rule's true error
  to the standard error its audit reports.
- **hierarchy**: the centred nine-node rule's error of a study's objective, in nats.
- **window**: the windowed moments' relative errors, and the refusal.
- **threads**: identical bytes.
- **estimation**, for the integrated method on mixed data and on arm means, by scenario: the
  share of failed or unconverged fits; the bias of each structural parameter on its chart (within
  an absolute limit or two of its own standard errors); the coverage of the 95% intervals of the
  inverse observed Hessian where enough intervals exist; its RMSE against the plug-in's; and, in
  the scenario with four times the variances, a required gain over the plug-in for `EMAX` and
  `ED50`.

`go`: every gate passes on the held-out seed. `research_only`: the numerical gates pass and an
estimation gate does not. `no_go`: a numerical gate fails. Time is recorded and gates nothing.

## Not assessed here

`multinma` is an on-demand comparator of the integration alone, on its own recipe; the
Michaelis-Menten `generic_ode` kernel's covariate derivatives are held by
`crates/mantra-engine/tests/covariate_coordinates.rs`, not by a study cell.
