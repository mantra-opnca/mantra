# Decision analysis: choosing an intervention (issue #66)

`mantra design MODEL EVENTS REQUEST` chooses a dose amount, interval, lag or banded dosing
policy against declared exposure criteria. A **decision is applied to an event scenario**; it is
not a model parameter and not a random effect. The scientific model, the scenario template, the
decision request and the runtime policy stay separate artifacts: the model hash below never moves
with the request, and each candidate carries the fingerprint of its own materialised scenario.

Contracts: [`decision-request`](../../schemas/decision-request.schema.json) and
[`decision-report`](../../schemas/decision-report.schema.json) (`v1alpha1`). Everything here is
model-informed decision evidence conditional on the fitted point estimate, the declared scenario
and the declared population treatment — not a prescribing recommendation. Implemented: exact
enumeration over discrete choices, per-band separable selection, ordered-band dynamic programming.
Explicit rejections (with the reason in the error): continuous domains and `optimize`
(decision sensitivities, stages 3-4), `scan` (#65), parameter treatments other than
`conditional_point_estimate` (stage 5), infusion rate/duration decisions.

Fixture: a one-compartment oral model with allometric CL and V (`WT` covariate, 12 children,
6-70 kg) and two doses per subject. Every value below is recomputed by
`validation/scripts/decision_oracle.py` from the closed-form exposure of the typical subject,
which shares no code with MANTRA. **Oracle agreement: all cases agree.**

## Discrete enumeration never reports the relaxed optimum

Target: AUC(0-12 h) = 12 mg h/L, loss = RMSE of `log(AUC/target)` over the 12 subjects, tablet
grid 5-160 mg. The relaxed continuous optimum (24.8 mg, loss 0.6178) is not
a tablet; enumeration selects 20 mg (loss 0.6545).

![shared dose](assets/shared_auc_target.png)

| dose (mg) | MANTRA | oracle | agree |
|---|---|---|---|
| 5 | 1.717 | 1.717 | yes |
| 10 | 1.099 | 1.099 | yes |
| 20 | 0.6545 | 0.6545 | yes |
| 40 | 0.7806 | 0.7806 | yes |
| 80 | 1.323 | 1.323 | yes |
| 160 | 1.963 | 1.963 | yes |

## Multiple targets, one evaluation

Maximise mean Cmax subject to `min AUC >= 8` and `max trough <= 1` (hard constraints). Both are
computed from the *same* candidate scenario. The best feasible candidate is 80 mg; the
tightest constraint at it is `maximum_trough`. The 120 and 160 mg candidates have a larger objective but
violate the trough bound and are not chosen. Bounds that cannot hold together return a structured
infeasibility (`infeasible.decision-request.json`: status `infeasible`, least-infeasible
candidates [3, 4, 2, 1, 0]) rather than dropping a target.

![multi target](assets/multi_target.png)

| dose (mg) | mean Cmax | min AUC | AUC margin | max trough | trough margin | feasible | agree |
|---|---|---|---|---|---|---|---|
| 5 | 0.5734 | 1.114 | -6.886 | 0.04994 | 0.9501 | no | yes |
| 10 | 1.147 | 2.228 | -5.772 | 0.09988 | 0.9001 | no | yes |
| 20 | 2.294 | 4.456 | -3.544 | 0.1998 | 0.8002 | no | yes |
| 30 | 3.44 | 6.684 | -1.316 | 0.2996 | 0.7004 | no | yes |
| 40 | 4.587 | 8.911 | 0.9114 | 0.3995 | 0.6005 | yes | yes |
| 60 | 6.881 | 13.37 | 5.367 | 0.5993 | 0.4007 | yes | yes |
| 80 | 9.174 | 17.82 | 9.823 | 0.799 | 0.201 | yes | yes |
| 120 | 13.76 | 26.73 | 18.73 | 1.199 | -0.1985 | no | yes |
| 160 | 18.35 | 35.65 | 27.65 | 1.598 | -0.598 | no | yes |

## Joint versus marginal population attainment

300 variability draws per subject (`3600` realisations per candidate). Joint attainment
`P(AUC >= 12 and Cmax <= 3)` is evaluated per realisation before the fraction is taken; it lies
strictly below the smaller marginal rate wherever the two conditions fail on different draws, so
it cannot be inferred from the marginals (reported here with the `report` role).

![joint attainment](assets/attainment_joint.png)

| dose (mg) | P(AUC>=12) | P(Cmax<=3) | joint | min of marginals |
|---|---|---|---|---|
| 20 | 0.3561 | 0.7369 | 0.1003 | 0.3561 |
| 30 | 0.5242 | 0.6083 | 0.1378 | 0.5242 |
| 40 | 0.6917 | 0.5017 | 0.1964 | 0.5017 |
| 60 | 0.9256 | 0.3044 | 0.2322 | 0.3044 |
| 80 | 0.9864 | 0.145 | 0.1336 | 0.145 |
| 120 | 0.9997 | 0.01028 | 0.01 | 0.01028 |

## Group decisions, intervals, lineage and collisions

* `group_dose`: two decisions bind by dose tag (`GROUP = LIGHT`/`HEAVY`) and criteria are scoped to
  each group; the per-group losses match the closed form (see `crates/mantra-cli/tests/design_cli.rs`).
* `interval`: a `dose_interval` decision places the k-th dose at `t0 + k * interval`; the 12 h
  candidate reproduces the template scenario's fingerprint exactly.
* `collision`: a decision that puts two doses at one instant without explicit order fails each
  candidate with a structured message and selection status `no_evaluable_candidate` — nothing is
  silently reordered.

## Weight bands

`banded_separable`: four bands (cutpoints 10/30/55 kg), one tablet dose per band, selected per band
from an additive per-subject loss (the published fixed-band factorisation). `band_dp`: the
cutpoints are also fitted by exact dynamic programming over contiguous bands (minimum two children
per band) — an extension, not the published method. The DP is compared with a brute force over
every cutpoint subset and with the fixed bands.

| band (kg) | children | selected dose (MANTRA) | oracle | agree |
|---|---|---|---|---|
| <10 | 2 | 10 | 10 | yes |
| 10-30 | 4 | 20 | 20 | yes |
| 30-55 | 3 | 40 | 40 | yes |
| >=55 | 3 | 60 | 60 | yes |

Fitted cutpoints [16.0, 28.0, 42.0] kg with doses [10.0, 20.0, 30.0, 40.0] mg give RMSE 0.1790 against 0.2121 for the fixed 10/30/55 kg bands; the brute force over all cutpoint subsets finds cutpoints [16.0, 28.0, 42.0] and doses [10.0, 20.0, 30.0, 40.0] (additive cost 0.384480 vs the DP's 0.384480).

## Reproduce

`just decision` (a few seconds; needs the release binary, which `just validation` builds first).

Model hash of every report: `d8389ffee826e991cf435759c36e9e94cc5ade9aa9fe782eb4cf576283e30431`.
