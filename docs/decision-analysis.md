# Decision analysis (issue #66)

`mantra design MODEL EVENTS REQUEST` chooses an intervention — dose amount, interval, lag, or a
banded dosing policy — against declared exposure/response criteria. It is a downstream layer over
the derived-metric substrate (issue #64, `docs/` and `validation/derived_metrics/README.md`).

## The contract: choose a decision, do not refit the model

Four artifacts stay separate:

1. the scientific model (`mantra.model-package/v1alpha5`, compiled to an `ExecutableModelPlan`);
2. the **scenario template**: an ordinary canonical event document (subjects, covariates, dose
   tags, dose records);
3. the **decision request** (`mantra.decision-request/v1alpha1`): decision variables and their
   bindings, criteria, population treatment, strategy;
4. the runtime policy and the **decision report** (`mantra.decision-report/v1alpha1`).

A decision is *applied to an event scenario*. It is never inserted into the model's parameters,
`Omega` or the population likelihood, and it is not a random effect (an eta is a latent deviation
with a population distribution; a decision is chosen). The model hash in the report never depends
on the request. Each candidate is materialised into an ordinary event document, validated by the
existing `mantra-data` rules, and fingerprinted (`scenario_fingerprint`).

## What is implemented (stages 1-2 and the band-DP extension)

* Decision kinds: `event_amount`, `event_time`, `event_lag`, `dose_interval` with **discrete**
  domains. A discrete choice is never relaxed and rounded.
* Selectors by stable semantics — `dose_tag`, `subjects`, `all_doses` — never by array position;
  a selector matching nothing is an error; two decisions binding the same field of a record are an
  error. Source-row lineage is reported per candidate.
* `bands`: an `ordered_bands` policy — one value per band of a declared numeric covariate.
* Criteria: `target_loss` (absolute/relative/log-ratio error; `rmse`, mean squared, mean absolute),
  `metric_summary` (mean/median/min/max), `attainment` (the fraction of realisations for which
  *every* listed condition holds — a joint rate is evaluated per realisation, never inferred from
  marginals). Roles: `objective`, `hard_constraint`, `soft_constraint` (explicit penalty weight and
  scale), `report`. Combination: `constrained_objective`, `weighted`, `lexicographic`. Pareto
  reporting is stage 6.
* Every metric is a #64 primitive on the candidate's own scenario; criteria sharing a trajectory
  share one evaluation. Population reduction is applied to per-realisation errors — never to a
  mean curve. Failed and not-ok realisations stay in the denominators; a loss or summary that
  would silently drop them makes the candidate `failed` with the reason.
* Infeasibility is an explicit result: least-infeasible candidates and every constraint's value,
  margin and satisfaction. `tightest_constraint` names the smallest relative margin (a discrete
  grid rarely lands exactly on a bound); `active_constraints` lists margins within 1e-6.
* Strategies: `enumerate` (Cartesian product, `max_candidates` guard, never truncates);
  `enumerate` with `separable` (per-band argmin from one pass per value, valid only for a single
  additive `target_loss` objective); `ordered_band_dp` (exact dynamic programming over contiguous
  bands for cutpoints and values, minimum group size, optional monotone doses; a request that is
  not an additive per-subject loss is rejected, or — with `fallback_max_candidates` — searched by
  brute force through the full evaluator).

## Explicit rejections

Continuous domains and `optimize` (decision sensitivities and the geometry-aware optimizer are
issue #66 stages 3-4), `scan` (#65), any `parameter_treatment` but `conditional_point_estimate`
and a `parameter_uncertainty` population (stage 5), infusion rate/duration decisions and changing
the amount of a record that fixes both rate and duration (the amount/rate/duration consistency
rule is stage 3), periodic `regimen` metrics (a regimen replaces the scenario's dosing, so no
decision can bind into it).

A candidate that moves event times must not land on another dose/reset without explicit `order`:
that candidate fails, it is never silently reordered.

Evidence: `validation/decision/README.md` (enumeration, multi-target, joint attainment, bands) and
`validation/pediatric_ads/README.md` (the pediatric accurate-dose-selection workflow: an openly authored analogue
of Zou et al. 2025, six fixed weight groups, simulated-trial re-estimation and the 60-140 % accuracy rule).
