# Covariate-analysis starter plotsets (issue #380)

After a covariate analysis a modeler needs to see which effects were considered, what the selected
ones mean on a useful scale, and whether the model reproduces the observations across covariate
groups. `mantra project starter-plotset --kind covariate-frem|covariate-search` writes a plotset of
those figures from the runs a project holds (`docs/plotting.md` section 6). This page builds both
from one population and holds every figure to the reports it was drawn from.

`validation/scripts/covariate_plotset_evidence.py` simulates 80 subjects with weight and sex
(`fixtures/population.events.json`, written by `generate_covariate_plotset_fixtures.py`) and analyses
them twice:

- **FREM.** `frem construct` (weight on the log scale, sex under the general location model), `fit`,
  `uncertainty --draws`, and `frem report --bundle` with `retain_draws` and `joint_covariance`.
- **Search.** `fit` of the base model, `search-covariates` (COSSAC on `LaplaceContinuous`), the
  selected terms written by `mantra model add-covariate-term`, `fit` again, `simulate --fit` of both,
  and a PostRe full model on a draw bank of the base fit as the interval-only source.

Each run is recorded in one project; the two starters are written, recorded and rendered through
`add-plotset` and `render-plotset`. It takes about ten seconds and runs in `just validation`
(`just covariate-plotset` alone). The report holds counts and outcomes, never an id or a time.

<!-- summary:start -->
|  |  |
|---|---|
| Population | `validation/covariate_plotset/fixtures/population.events.json`: 80 subjects; CL ~ (WT/70)^0.75, 1.3 times in M; V ~ WT/70 |
| FREM | LaplaceContinuous joint p(y, c); 300 uncertainty draws, 0 failed; 87 contrast quantities retained per draw; uncertainty report qualified: no |
| Search | `cossac` on LaplaceContinuous: selected `CL_i~WT:linear + V_i~WT:linear + CL_i~SEX:contrasts` (4 structures fitted, 0 with no fit) |
| Base and refit objectives | 69.104 and 13.810; the refit is the search's selected fit: yes |
| Interval-only source | PostRe full model under ImportanceRecycledMarginalContinuous (maturity `research`) |
| Simulations | 200 replicates of each fit, seed 380 |
| Starter figures | 14 plots in two plotsets, 14 written, 0 failed |
| Exports verified | 42 exports of 21 figures drawn again to the same bytes; all figures verify: yes |
| MANTRA revision | a working tree based at `3dd1500914` with uncommitted changes to the code |
<!-- summary:end -->

## What each starter draws

A plot the inputs cannot supply is an entry of the plotset's `omitted`, with its reason; it is
reported by `validate-plotset` and `render-plotset` and is never drawn.

<!-- starters:start -->
`covariates-frem` (second rendering: 8 unchanged, 0 written; `omitted` repeated by `validate-plotset`: yes, by `render-plotset`: yes):

| Plot | Builder | Named checks | Outcome | Formats, or why not |
|---|---|---|---|---|
| `effects-forest` | `covariate-effects` |  | written | svg, png |
| `effects-ridgeline` | `covariate-effects` |  | written | svg, png |
| `effects-combined` | `covariate-effects` |  | written | svg, png |
| `effect-profile-WT` | `covariate-effects` |  | written | svg, png |
| `variability` | `frem-variability` |  | written | svg, png |
| `joint-correlation` | `covariate-correlation` |  | written | svg, png |
| `covariate-correlation` | `covariate-correlation` |  | written | svg, png |
| `vpc-stratified` | `vpc` | `check` | written | svg, png |

`covariates-search` (second rendering: 6 unchanged, 0 written; `omitted` repeated by `validate-plotset`: yes, by `render-plotset`: yes):

| Plot | Builder | Named checks | Outcome | Formats, or why not |
|---|---|---|---|---|
| `search-path` | `covariate-search` |  | written | svg, png |
| `search-candidates` | `covariate-search` |  | written | svg, png |
| `effects-forest` | `covariate-effects` |  | written | svg, png |
| `covariate-correlation` | `covariate-correlation` |  | written | svg, png |
| `estimates` | `forest` |  | written | svg, png |
| `vpc-matched` | `vpc` | `base`, `refit` | written | svg, png |
| `effects-ridgeline` | `covariate-effects` |  | omitted | insufficient inputs: a search and a full model report intervals, not draws; no distribution is implied from an interval |
<!-- starters:end -->

## A FREM analysis

A continuous contrast (weight at five values against 70 kg) and a categorical one (M against F), as
ratios of the individual parameter to its value at the reference. Effects of different estimands
are different series: `FREM marginal` conditions on the covariate alone, `FREM adjusted for WT` is
the sex contrast with weight held, and `FREM unadjusted for the categorical covariates` is the
weight effect as a mixture over the sex cells. They share a row only where covariate, value,
reference and scale are the same. `Ka_i` has no covariate reaching it and is named, not drawn. The
intervals are unqualified because the fit's uncertainty report is, and each figure says so.

![FREM effects](assets/frem-effects-forest.png)

The same rows with each contrast's distribution over the 300 retained draws beside its estimate:

![FREM effects with their distributions](assets/frem-effects-combined.png)

The weight effect as a profile over the requested values, the reference a point of each curve and
the observed range shaded:

![Effect of weight](assets/frem-effect-profile-wt.png)

What the covariates leave of each response effect's variance:

![Remaining variability](assets/frem-variability.png)

The fitted joint correlation of the response effects and the covariate coordinate, and the observed
covariates' correlations over the subjects with both values:

![Joint correlation](assets/frem-joint-correlation.png)

![Observed covariates](assets/covariate-correlation.png)

## A structure search with its base and refitted models

The path: each step's candidates against the threshold they were read against, what was chosen, and
in the notes the groups a step set aside without fitting them and the steps that fitted nothing.

![Search path](assets/search-path.png)

![Search candidates](assets/search-candidates.png)

The interval-only source. A PostRe full model reports Wald intervals and no draws, so the forest
draws them with their qualification and no distribution is implied; the starter records the
ridgeline as omitted.

![Full-model effects](assets/full-model-effects-forest.png)

The matched check. Both fits are checked by `mantra vpc` under one request (stratified by weight at
60 and 80 kg) on the same observed events, as two named checks of one plot, and drawn as a stratum by
model grid. The base model under-predicts the lightest stratum and over-predicts the heaviest; the
refit's observed medians stay inside the simulated interval in all but the bins the table below
counts. The figure is refused unless request, events, endpoint and strata agree.

![Matched stratified VPC](assets/vpc-matched.png)

## The figures against the reports

The script recomputes, from each report alone, the numbers its figure should hold, and compares them
with the tables of the recorded specification to a relative `1e-12`.

<!-- readback:start -->
| Source | Series | Rows plotted | Contrasts in the report | Estimate and interval equal | Interval qualification on the figure |
|---|---|---:|---:|---:|---|
| FREM report | FREM marginal | 12 | 12 | 12 | unqualified: the fit's uncertainty report is not qualified (status warning) |
| FREM report | FREM adjusted for WT | 4 | 4 | 4 | unqualified: the fit's uncertainty report is not qualified (status warning) |
| FREM report | FREM unadjusted for the categorical covariates | 10 | 10 | 10 | unqualified: the fit's uncertainty report is not qualified (status warning) |
| PostRe full model | full model | 6 | 6 | 6 | unqualified: a research estimate: it carries neither the held parameters' uncertainty nor the importance estimate's Monte Carlo error |

The combined figure has 3 ridge layers over 300 retained draws (0 failed); the interval-only source's figure has 0 distribution layers.

The search's candidate figure against its report:

|  |  |
|---|---|
| Marks by status | chosen: 3 |
| Chosen on the figure | `CL_i~SEX:contrasts`, `CL_i~WT:linear`, `V_i~WT:linear` |
| Chosen in the report | `CL_i~SEX:contrasts`, `CL_i~WT:linear`, `V_i~WT:linear` |
| Each mark's statistic is the report's | yes |
| Threshold line; the report's thresholds | 3.8415; 3.8415 |

The matched VPC against the two named checks' summaries (one request: yes):

| Column | Model | Strata, in order | Replicates | Values plotted | Equal to the named check's summary |
|---|---|---|---:|---:|---:|
| `base` | `728f6545ff52` | WT < 60; WT in [60, 80); WT >= 80 | 200 | 252 | 252 |
| `refit` | `97a7c8904849` | WT < 60; WT in [60, 80); WT >= 80 | 200 | 252 | 252 |

Where the observed median leaves the 90% interval of the simulated medians:

| Model | Stratum | Bins | Observed median above the simulated interval | Below it |
|---|---|---:|---:|---:|
| `base` | WT < 60 | 7 | 4 | 0 |
| `base` | WT in [60, 80) | 7 | 0 | 0 |
| `base` | WT >= 80 | 7 | 0 | 4 |
| `refit` | WT < 60 | 7 | 0 | 0 |
| `refit` | WT in [60, 80) | 7 | 0 | 0 |
| `refit` | WT >= 80 | 7 | 0 | 1 |
<!-- readback:end -->

## Insufficient inputs

<!-- insufficient:start -->
| Starter written from | Plot | Reason recorded in `omitted` | Not drawn |
|---|---|---|---|
| a FREM report with no draws and no joint covariance, and no fit | `effects-ridgeline` | insufficient inputs: the FREM report retained no contrast draws (set `retain_draws: true` in its request, with an uncertainty report that has draws) | yes |
| a FREM report with no draws and no joint covariance, and no fit | `effects-combined` | insufficient inputs: the FREM report retained no contrast draws (set `retain_draws: true` in its request, with an uncertainty report that has draws) | yes |
| a FREM report with no draws and no joint covariance, and no fit | `joint-correlation` | insufficient inputs: the FREM report holds no joint covariance (set `joint_covariance: true` in its request) | yes |
| a FREM report with no draws and no joint covariance, and no fit | `vpc-stratified` | insufficient inputs: no fit, simulation and VPC request were given (--fit, --simulation, --vpc-request) | yes |
| a search with its base fit only | `effects-forest` | insufficient inputs: no full-model run was given (--full-model): a search report holds the selected structure, not its effects' intervals | yes |
| a search with its base fit only | `effects-ridgeline` | insufficient inputs: a search and a full model report intervals, not draws; no distribution is implied from an interval | yes |
| a search with its base fit only | `estimates` | insufficient inputs: the base and the selected model's fits were not both given (--fit, --refit) | yes |
| a search with its base fit only | `vpc-matched` | insufficient inputs: a matched check needs both fits, both simulations and one request; not given: --refit, --simulation, --refit-simulation, --vpc-request | yes |

Builders asked directly for what their source cannot give:

| Request | Refused with |
|---|---|
| a ridgeline of an interval-only source | insufficient inputs: a ridgeline needs draws, and no row has any (no draws: full model WT 48.0345 vs 70 kg (CL_i), full model WT 92.226 vs 70 kg (CL_i), full model WT 48.0345 vs 70 kg (V_i), full model WT 92.226 vs 70 kg (V_i), full model SEX M vs F (CL_i), full model SEX M vs F (V_i)) |
| a ridgeline of a FREM report that retained no draws | insufficient inputs: a ridgeline needs draws, and no row has any (no draws: FREM marginal WT 50 vs 70 kg (CL_i), FREM marginal WT 60 vs 70 kg (CL_i), FREM marginal WT 80 vs 70 kg (CL_i), FREM marginal WT 90 vs 70 kg (CL_i), FREM marginal WT 100 vs 70 kg (CL_i), FREM marginal WT 50 vs 70 kg (V_i), FREM marginal WT 60 vs 70 kg (V_i), FREM marginal WT 80 vs 70 kg (V_i), FREM marginal WT 90 vs 70 kg (V_i), FREM marginal WT 100 vs 70 kg (V_i), FREM marginal SEX M vs F (CL_i), FREM marginal SEX M vs F (V_i), FREM adjusted for WT SEX M vs F (CL_i), FREM adjusted for WT SEX M vs F (CL_i), FREM adjusted for WT SEX M vs F (V_i), FREM adjusted for WT SEX M vs F (V_i), FREM unadjusted for the categorical covariates WT 50 vs 70 kg (CL_i), FREM unadjusted for the categorical covariates WT 60 vs 70 kg (CL_i), FREM unadjusted for the categorical covariates WT 80 vs 70 kg (CL_i), FREM unadjusted for the categorical covariates WT 90 vs 70 kg (CL_i), FREM unadjusted for the categorical covariates WT 100 vs 70 kg (CL_i), FREM unadjusted for the categorical covariates WT 50 vs 70 kg (V_i), FREM unadjusted for the categorical covariates WT 60 vs 70 kg (V_i), FREM unadjusted for the categorical covariates WT 80 vs 70 kg (V_i), FREM unadjusted for the categorical covariates WT 90 vs 70 kg (V_i), FREM unadjusted for the categorical covariates WT 100 vs 70 kg (V_i)) |
| the joint correlation of a FREM report without its joint covariance | insufficient inputs: <scratch>/frem-report-plain holds no joint covariance; set `joint_covariance: true` in the FREM report request |
| a matched VPC of two checks under different requests | the two summaries are not one check of two models: the requests differ (sha256:46acf47ad9f0ac68e8ef91e6be19ba32fc5a1b52ce378691c360507ccdc25173 and sha256:68df34641c68a36e386a7742d183dbf8fcbf5bc27af35d74011bc676d5c838db); the strata differ (WT < 60, WT in [60, 80), WT >= 80 and all) |
<!-- insufficient:end -->

## What this does not show

The populations are small and simulated; nothing here is evidence about a method's selection or
coverage (`validation/postre`, `validation/frem` and `validation/covariate_score_screening` hold
that). The PostRe full model is a research estimate and is drawn as one. No agreement with another
tool's covariate plots is claimed.

<!-- evidence-tier: full -->
