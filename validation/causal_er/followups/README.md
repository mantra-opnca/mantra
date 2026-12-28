# Causal exposure-response follow-ups: dynamic regimes, competing events, censoring, doubly robust estimators and the joint route (issue #338)

The five follow-ons of [issue #281](../README.md) ([`docs/causal-er.md`](../../../docs/causal-er.md)),
each checked against **interventional truth** from the independent data-generating process, with an
independent estimator on the same person-interval rows and the plausible wrong implementation beside
it. As in the parent study, four things are kept apart: the estimand (declared per arm), the identifying
functional (named in every report), the estimator (named in every report, `report.estimator`) and the
uncertainty (Monte Carlo error, influence-curve intervals and the bootstrap, each labelled).

<!-- setup:start -->
<!-- setup:end -->

## The processes

The discrete arms run the paper's dose-mediated process (`causal_er_dgp.py`) with a log-normal dose
multiplier (`dose_lsd = 0.4`, so the exposure has a continuous conditional law) and, for the
competing arm, a competing event decided first in each interval with a logistic hazard in the
biomarker (`comp_0 = -3`, `comp_b = 2`). Truth is each sampled trial's own mean counterfactual risk
under every arm, from a 25,000-subject reference simulated under the natural course and each
intervention: constant levels, the dynamic regimes (the rule applied to the process's own biomarker
after it is drawn), the shifted exposures and the binned regimes (the natural dose mechanism redrawn
until the exposure falls in the bin; a subject-interval that never does keeps its last draw and is
counted as a positivity miss of the bin).

The continuous-time arm runs a joint process (`causal_er_joint_dgp.py`): a one-compartment bolus
every interval unless the biomarker interrupts it, a biomarker integrated as an indirect response
driven by the concentration, a log-linear hazard in the concentration and the biomarker integrated
along the trajectory, and a latent baseline biomarker `B0 exp(eta)`. Truth under a constant level is
deterministic given each subject's latent baseline.

## Dynamic regimes

Two exposure rules (`e2_hold`: 2.0 unless the biomarker falls below 0.9, then 0; `e2_step`: then
1.0) and two dose rules on the assigned dose (`dose_hold`, `dose_half`), each read on the interval's
biomarker after it is drawn. The oracle re-implements the exposure rules on the same rows; its mutant
reads the rule on the previous interval's biomarker (the rule applied before the draw).

<!-- dynamic:start -->
<!-- dynamic:end -->

## Competing events

The competing event `D` with its own cause-specific hazard, the competing event first within an
interval, and both declared estimands: the total effect (the primary event's cumulative incidence with
the competing event in force) and the controlled direct effect (the competing hazard set to zero). The
blind hazard is the base request, which treats a competing event as censoring: it estimates the
controlled direct effect and, read as the total effect, is wrong by the competing incidence.

<!-- competing:start -->
<!-- competing:end -->

## Informative censoring and the tipping point

Dropout after interval `i` with log-odds `-2.5 + 1.5 (1 - B_i)`, missing at random given the
biomarker the weights model, and with `+1.5 R_{i+1}` added, not at random (a subject about to have
the event is more likely to leave). The request declares the logistic dropout model on the biomarker
and the tipping range `-2, -1, 0, 1, 2`; the oracle re-implements the stabilized weights.

<!-- censoring:start -->
<!-- censoring:end -->

## Doubly robust estimators

`LongitudinalAipw` and `LongitudinalTmle` over the binned levels `e = 1.0, 1.5` (half-width 0.6) and
the shifts `+0.1`, `-0.1`, with a normal exposure density on the biomarker and the lagged exposure,
and logit-linear outcome regressions in the interval and the biomarker (the shift's also in the
exposure). The misspecified outcome regression drops the biomarker. The oracle's sequential
regressions on the same rows include the plain plug-in (no augmentation, no targeting): under the
misspecified regression it is biased where the doubly robust estimators, with the exposure density
right, are not.

This arm runs on its own natural process, declared beside the paper's (`DR_PARAM` in
`causal_er_followups_evidence.py`): one dose arm, the dose titrated on the biomarker with a normal
multiplier in place of the binary interruption (so the exposure's conditional law given the history
is unimodal and the declared normal density is near-correct), a steady-state loading dose (so the
first interval's exposure is distributed like the later intervals' and a binned regime has support
there), little between-subject clearance variation (a latent clearance drives every interval's
natural exposure and so confounds a shift of the natural values), a dose scaled so the exposure's
median lies between the binned levels, and a shift of about a quarter of the exposure's conditional
standard deviation, because a shift regime's density ratios compound over the ten intervals. A shift
is of the realized exposure as a dose adjustment: the shifted concentration carries over, so the next
interval's natural mechanism reads the intervened history, as the modified treatment policy's
natural value does. The binned regimes stay positivity-hungry ("always within the bin" over ten
intervals): the lower bin's influence curve is wide, and the check below reads each estimate against
its own influence-curve standard error.

<!-- doubly_robust:start -->
<!-- doubly_robust:end -->

## The joint route and continuous time

Under the weak design (one concentration per subject) the two-step plug-in reads each subject's
conditional mode as its exposure and attenuates the response; the joint route fits PK, biomarker and
event as one package and simulates the fitted model under each level with the random effects drawn
from the fitted covariance. The oracle re-integrates the fitted model independently; its mutant plugs
the typical subject in (ignores the latent). Under the rich design the discrete-time g-formula is run
on grids of width 1, 1/2 and 1/4 of the biomarker's sampling, against the truth and against the joint
route's estimate on the same trial (the distance the table's last columns report). A joint trial has
200 subjects: the hazard's scale is read from its events, and a smaller trial's joint estimate carries
that fit's own sampling error (the one 60-subject smoke trial sits well off the truth for that reason).

<!-- joint:start -->
<!-- joint:end -->

## Coverage of the doubly robust intervals

<!-- coverage:start -->
<!-- coverage:end -->

## lmtp on the same rows

<!-- lmtp:start -->
<!-- lmtp:end -->

## Denominators

<!-- denominators:start -->
<!-- denominators:end -->

## Figures

<!-- figures:start -->
<!-- figures:end -->

## What is and is not shown

Each arm shows recovery of its declared estimand where the declared models hold by construction, that
its independent re-implementation agrees on the same rows, and that the named wrong implementation
does not. Nothing shows that any declared assumption holds in a real data set; the continuous-time
arm's identification rests on the request's declared assumptions, including a non-informative visit
process. The study is regenerated by `just causal-er-followups` (full) and `just
causal-er-followups-smoke` (`README.smoke.md`); the lmtp comparison by `just causal-er-lmtp`.

<!-- evidence-tier: full -->
