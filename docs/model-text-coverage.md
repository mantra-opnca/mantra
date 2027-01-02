# What a document can say

Written by `mantra dsl reference --coverage`. Every contract a person writes, every operation that
changes a model and every command that writes one has its place in a `.mantra` document
([`model-text.md`](model-text.md)), or the reason it has none. A test fails on what has neither. The
settings of a fit are in [`model-text-reference.md`](model-text-reference.md).

## Contracts

| Contract | In a document | Otherwise | Read by |
| --- | --- | --- | --- |
| `model-package` | the model's own sections |  | aggregate check, aggregate evaluate, aggregate fit, and 164 more |
| `model-composition` | `Composition` |  | compose, compose-stage, project compose |
| `composition-stage` | no | gives a composition's fit its stages, from fits that were made; `mantra compose-stage` | compose-stage |
| `events` | `Data`, by its file |  | aggregate check, aggregate evaluate, aggregate fit, and 90 more |
| `data-binding` | no | describes data or makes it; a document names the events alone | bind-data, project add-data |
| `adppk-import` | no | describes data or makes it; a document names the events alone | bind-data |
| `identifiability-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | identifiability |
| `structural-identifiability-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | structural-identifiability |
| `effect-sample-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | propose-effect sample |
| `effect-proposal-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | propose-effect propose |
| `effect-refit-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | propose-effect refit |
| `network-edit` | no | edits a package by steps; a document says the result | model apply-network |
| `transform-operations` | no | edits a package by steps; a document says the result | model apply, project transform |
| `model-source` | `Expand model`, a recipe |  | classify, design-sampling, diagnostics, and 13 more |
| `network-replay-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | propose-effect replay |
| `network-proposals` | no | edits a package by steps; a document says the result | propose-effect replay |
| `population-description` | no | describes data or makes it; a document names the events alone | aggregate check, aggregate evaluate, aggregate fit, and 3 more |
| `aggregation-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | aggregate check, aggregate evaluate, aggregate fit, and 2 more |
| `qsp-protocol` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | exchange omex-export, qsp abc, qsp cohort, and 10 more |
| `qsp-measurements` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | exchange omex-export, pbpk calibrate, qsp abc, and 6 more |
| `qsp-calibration-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | exchange omex-export, qsp compile, qsp fit, and 2 more |
| `qsp-cohort-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | qsp cohort |
| `pbpk-system` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | pbpk audit, pbpk calibrate, pbpk compile, and 3 more |
| `pbpk-compound` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | pbpk audit, pbpk calibrate, pbpk compile, and 3 more |
| `pbpk-model` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | pbpk audit, pbpk calibrate, pbpk compile, and 3 more |
| `pbpk-protocol` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | pbpk audit, pbpk calibrate, pbpk credibility, and 2 more |
| `pbpk-population` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | pbpk population |
| `pbpk-analysis-request` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | pbpk calibrate |
| `pbpk-credibility-plan` | no | describes a QSP or PBPK study, from which its own command makes a package; export that package | pbpk credibility |
| `qsp-surrogate-cohort-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | qsp surrogate-cohort |
| `qsp-abc-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | qsp abc |
| `qsp-posterior-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | qsp posterior |
| `qsp-pareto-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | qsp pareto |
| `reduction-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | reduce limit, reduce trace |
| `reduction-limit` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | reduce limit |
| `qsp-vpop-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | qsp vpop |
| `model-discrimination-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | discriminate apply, discriminate check, discriminate geometry, and 3 more |
| `causal-er-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | causal-er |
| `postre-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | postre bank, postre decide, postre export, and 10 more |
| `held-out-density-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | held-out-density |
| `conventional-trust-region` | `Trust region bounds` in `Fit settings` |  | dsl fit, fit, model coordinates |
| `evaluation-point` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | evaluate-point |
| `group-lasso-request` | `Group LASSO request` in `Fit settings` |  | dsl fit, fit |
| `mie-bioequivalence-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | mie-be |
| `model-averaging-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | average-models |
| `geometric-residual-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | geometric-residuals |
| `mmf-request` | no | belongs to a project, a figure or a site, and to no model | mmf build, mmf check |
| `mmf-evidence-plan` | no | belongs to a project, a figure or a site, and to no model | mmf build, mmf check |
| `mmf-assessment` | no | belongs to a project, a figure or a site, and to no model | mmf build, mmf check |
| `mie-bioequivalence-design-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | design-mie-be |
| `fit-benchmark-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | benchmark-fit |
| `geometry-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | geometry |
| `derived-metric-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | metrics, qsp sensitivity, qsp simulate |
| `simulation-draws` | no | describes data or makes it; a document names the events alone | simulate |
| `output-trace-request` | `Output trace request` in `Fit settings` |  | dsl fit, fit, outputs |
| `decision-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | design |
| `surface-exploration-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | explore, qsp profile, qsp sensitivity |
| `unit-definitions` | `Unit definitions`, as the package embeds them |  | bind-data, units |
| `population-prior` | `Population prior` |  | dsl export, fit, prior check, and 2 more |
| `prior-policy` | no | makes a population prior from a policy and a prior; `mantra prior policy` writes the prior | prior policy |
| `global-search-request` | `Search request` in `Fit settings` |  | dsl fit, fit, model coordinates |
| `local-sensitivity-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | explore-sensitivity |
| `experimental-design-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | design-sampling |
| `parameter-uncertainty-request` | `Uncertainty request` in `Fit settings` |  | dsl fit, fit, uncertainty |
| `sir-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | sir |
| `held-parameter-request` | `Held parameters` |  | benchmark-fit, design, diagnostics, and 16 more |
| `occasion-diagnostics-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | diagnostics |
| `group-diagnostics-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | diagnostics |
| `group-occasion-diagnostics-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | diagnostics |
| `occasion-parameter-uncertainty-request` | `Uncertainty request` in `Fit settings` |  | dsl fit, fit, uncertainty |
| `group-parameter-uncertainty-request` | `Uncertainty request` in `Fit settings` |  | dsl fit, fit, uncertainty |
| `group-occasion-parameter-uncertainty-request` | `Uncertainty request` in `Fit settings` |  | dsl fit, fit, uncertainty |
| `segmentation-request` | `Segmentation request` in `Fit settings` |  | dsl fit, fit, inspect-segmentation, and 1 more |
| `ordered-time-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | inspect-segmentation |
| `imm-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | imm |
| `screening-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | screen-models |
| `covariate-screening-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | screen-covariates |
| `covariate-search-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | search-covariates |
| `frem-construction-request` | `Construct FREM`, a recipe |  | frem construct |
| `frem-report-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | frem report |
| `frem-prediction-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | frem predict |
| `screening-catalog` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` |  |
| `execution-profile` | no | belongs to a project, a figure or a site, and to no model | job reconcile, job retrieve, job submit, and 2 more |
| `virtual-population-request` | no | describes data or makes it; a document names the events alone | generate-events, project add-data |
| `plot-spec` | a document that begins with `Plot` |  | plot frames, plot migrate, plot render, and 1 more |
| `plot-theme` | no | belongs to a project, a figure or a site, and to no model | project add-theme |
| `plotset` | no | belongs to a project, a figure or a site, and to no model | project add-plotset, project validate-plotset |
| `vpc-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | project starter-plotset, vpc |
| `categorical-vpc-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | project starter-plotset, vpc |
| `state-occupancy-vpc-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | project starter-plotset, vpc |
| `survival-vpc-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | project starter-plotset, vpc |
| `event-process-vpc-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | project starter-plotset, vpc |
| `derived-metric-vpc-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | project starter-plotset, vpc |
| `score-definition` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | score |
| `nca-check-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | nca-check |
| `fit-pipeline-request` | no | orders several fits; `mantra fit-pipeline` reads it beside the package of a build | fit-pipeline |
| `fit-stage-request` | `Stage request` in `Fit settings` |  | dsl fit, fit |
| `tuning-request` | no | belongs to a project, a figure or a site, and to no model | project tune |
| `step-analysis` | no | is a document of its own about another, kept as JSON |  |
| `ui-agent-response` | no | is a document of its own about another, kept as JSON |  |
| `louis-request` | no | asks for an analysis of a model or a fit; its own file, by `mantra document new` | information |
| `fisher-rao-request` | `Fisher Rao request` in `Fit settings` |  | dsl fit, fit |
| `iterative-two-stage-request` | `Iterative two stage request` in `Fit settings` |  | dsl fit, fit |
| `saem-request` | `SAEM request` in `Fit settings` |  | dsl fit, fit |
| `importance-sampling-request` | `Importance sampling request` in `Fit settings` |  | dsl fit, fit |
| `importance-em-request` | `Importance EM request` in `Fit settings` |  | dsl fit, fit |
| `variational-request` | `Variational request` in `Fit settings` |  | dsl fit, fit |
| `posterior-sampling-request` | `Sampling request` in `Fit settings` |  | dsl fit, fit |
| `support-distribution-request` | `Support request` in `Fit settings` |  | dsl fit, fit |
| `document-draft` | no | is a document of its own about another, kept as JSON | document apply, document build, document choose, and 11 more |

## Operations of `mantra model`

| Operation | In a document | Otherwise |
| --- | --- | --- |
| `set_initial` | `Structural parameters` and the other parameter sections |  |
| `set_covariance` | `Subject variability`, `Variability` |  |
| `add_peripheral` | `Component`, `Differential equations` |  |
| `set_residual_error` | `Observe` |  |
| `add_covariate_effect` | `Individual parameters` |  |
| `add_covariate_term` | `Individual parameters` |  |
| `json_patch` | no | changes names or JSON paths and adds nothing a section does not say |
| `add_parameter` | `Structural parameters` and the other parameter sections |  |
| `set_parameter` | `Structural parameters` and the other parameter sections |  |
| `remove_parameter` | `Structural parameters` and the other parameter sections |  |
| `add_random_effect` | `Subject variability`, `Variability` |  |
| `remove_random_effect` | `Subject variability`, `Variability` |  |
| `add_individual` | `Individual parameters` |  |
| `set_expression` | `Individual parameters` |  |
| `remove_individual` | `Individual parameters` |  |
| `set_component` | `Component`, `Differential equations` |  |
| `add_endpoint` | `Observe` |  |
| `remove_endpoint` | `Observe` |  |
| `add_output` | `Inputs`, `Outputs` |  |
| `remove_output` | `Inputs`, `Outputs` |  |
| `add_input` | `Inputs`, `Outputs` |  |
| `remove_input` | `Inputs`, `Outputs` |  |
| `add_hidden_chain` | `Hidden Markov chain` |  |
| `remove_hidden_chain` | `Hidden Markov chain` |  |
| `add_spatial_field` | `Spatial field` |  |
| `remove_spatial_field` | `Spatial field` |  |
| `add_model_event_rule` | `Model event`, `Model event register` |  |
| `remove_model_event_rule` | `Model event`, `Model event register` |  |
| `add_model_event_register` | `Model event`, `Model event register` |  |
| `remove_model_event_register` | `Model event`, `Model event register` |  |
| `set_block_structure` | `Subject variability`, `Variability` |  |
| `set_covariate_imputation` | `Covariates` |  |
| `set_block_level` | `Subject variability`, `Variability` |  |
| `add_reaction` | `Component`, `Differential equations` |  |
| `remove_reaction` | `Component`, `Differential equations` |  |
| `derive_derivatives` | `Component`, `Differential equations` |  |
| `add_assignment` | `Component`, `Differential equations` |  |
| `remove_assignment` | `Component`, `Differential equations` |  |
| `add_process_noise` | `Component`, `Differential equations` |  |
| `remove_process_noise` | `Component`, `Differential equations` |  |
| `rename` | no | changes names or JSON paths and adds nothing a section does not say |
| `set_dose_value` | `Dose values` |  |
| `add_iov_lumped` | `Add lumped occasion variability`, a recipe |  |
| `add_occasion_effect` | `Subject variability`, `Variability` |  |
| `relate_parameters` | `Parameter relation` |  |
| `remove_relation` | `Parameter relation` |  |
| `add_trajectory` | `FREM` |  |
| `add_population_mixture` | `Population mixture` |  |
| `remove_population_mixture` | `Population mixture` |  |
| `add_network` | `Create network`, a recipe |  |
| `apply_network` | `Network`, with its weights |  |

## Commands

| Command | In a document | Otherwise |
| --- | --- | --- |
| `bind-data` | no | writes events, which `Data` names by their file |
| `generate-events` | no | writes events, which `Data` names by their file |
| `compose` | `Composition` |  |
| `compose-stage` | no | writes a package from what a document has no section for; export the package |
| `compose-rebind-events` | no | writes events, which `Data` names by their file |
| `lower-model` | no | writes a package from what a document has no section for; export the package |
| `project transform` | the sections the operation's result is said in |  |
| `project compose` | `Composition` |  |
| `project transfer` | no | writes a package from what a document has no section for; export the package |
| `project extract` | no | writes a package from what a document has no section for; export the package |
| `model new` | the sections the operation's result is said in |  |
| `model expand` | `Expand model`, a recipe |  |
| `model apply` | the sections the operation's result is said in |  |
| `model patch` | the sections the operation's result is said in |  |
| `model add-parameter` | the sections the operation's result is said in |  |
| `model set-parameter` | the sections the operation's result is said in |  |
| `model relate` | the sections the operation's result is said in |  |
| `model remove-relation` | the sections the operation's result is said in |  |
| `model add-mixture` | the sections the operation's result is said in |  |
| `model add-network` | `Create network`, a recipe |  |
| `model apply-network` | the sections the operation's result is said in |  |
| `model remove-mixture` | the sections the operation's result is said in |  |
| `model remove-parameter` | the sections the operation's result is said in |  |
| `model add-effect` | the sections the operation's result is said in |  |
| `model remove-effect` | the sections the operation's result is said in |  |
| `model set-covariance` | the sections the operation's result is said in |  |
| `model add-structural` | the sections the operation's result is said in |  |
| `model set-residual-error` | the sections the operation's result is said in |  |
| `model add-covariate-effect` | the sections the operation's result is said in |  |
| `model add-covariate-term` | the sections the operation's result is said in |  |
| `model add-individual` | the sections the operation's result is said in |  |
| `model set-expression` | the sections the operation's result is said in |  |
| `model remove-individual` | the sections the operation's result is said in |  |
| `model add-component` | the sections the operation's result is said in |  |
| `model add-endpoint` | the sections the operation's result is said in |  |
| `model add-output` | the sections the operation's result is said in |  |
| `model remove-output` | the sections the operation's result is said in |  |
| `model add-input` | the sections the operation's result is said in |  |
| `model remove-input` | the sections the operation's result is said in |  |
| `model add-hidden-chain` | the sections the operation's result is said in |  |
| `model remove-hidden-chain` | the sections the operation's result is said in |  |
| `model add-reaction` | the sections the operation's result is said in |  |
| `model remove-reaction` | the sections the operation's result is said in |  |
| `model derive-derivatives` | the sections the operation's result is said in |  |
| `model add-assignment` | the sections the operation's result is said in |  |
| `model remove-assignment` | the sections the operation's result is said in |  |
| `model add-model-event` | the sections the operation's result is said in |  |
| `model remove-model-event` | the sections the operation's result is said in |  |
| `model add-model-event-register` | the sections the operation's result is said in |  |
| `model remove-model-event-register` | the sections the operation's result is said in |  |
| `model set-block-structure` | the sections the operation's result is said in |  |
| `model set-imputation` | the sections the operation's result is said in |  |
| `model set-level` | the sections the operation's result is said in |  |
| `model add-occasion-effect` | the sections the operation's result is said in |  |
| `model add-iov-lumped` | `Add lumped occasion variability`, a recipe |  |
| `model remove-endpoint` | the sections the operation's result is said in |  |
| `model set-dose-value` | the sections the operation's result is said in |  |
| `model add-trajectory` | the sections the operation's result is said in |  |
| `model rename` | the sections the operation's result is said in |  |
| `dsl check` | the document itself |  |
| `dsl build` | the document itself |  |
| `dsl fit` | the document itself |  |
| `dsl figures` | the document itself |  |
| `dsl builds` | the document itself |  |
| `dsl fmt` | the document itself |  |
| `dsl export` | the document itself |  |
| `dsl restore` | the document itself |  |
| `dsl expand` | the document itself |  |
| `dsl lock` | the document itself |  |
| `dsl extensions` | the document itself |  |
| `dsl reference` | the document itself |  |
| `frem construct` | `Construct FREM`, a recipe |  |
| `postre export` | `Population prior`, once its rows are written by `dsl export --population-prior` |  |
| `propose-effect lower` | no | writes a package from what a document has no section for; export the package |
| `propose-effect replay` | no | writes a package from what a document has no section for; export the package |
| `qsp compile` | no | writes events, which `Data` names by their file |
| `pbpk compile` | no | writes a package from what a document has no section for; export the package |
| `reduce limit` | no | writes a package from what a document has no section for; export the package |
| `exchange sbml-import` | no | writes a package from what a document has no section for; export the package |
| `exchange petab-import` | no | writes a package from what a document has no section for; export the package |
| `prior from-fit` | `Population prior`, once its rows are written by `dsl export --population-prior` |  |
| `prior policy` | `Population prior`, once its rows are written by `dsl export --population-prior` |  |

The other commands write no model and nothing a document names:

- It keeps, shows, moves or draws what other commands wrote, or is about MANTRA itself: `units`, `verify-bundle`, `optimizers`, `commands`, `references`, `update-check`, `schema`, `ui`, `status`, `project init`, `project add-model`, `project add-build`, `project add-data`, `project add-view`, `project new-step`, `project submit`, `project tune`, `project tune-resume`, `project tune-rerun`, `project tune-show`, `project tune-export`, `project record-attempt`, `project materialize`, `project verify`, `project find`, `project ls`, `project compare`, `project decide`, `project runs`, `project export`, `project import`, `project lineage`, `project stale`, `project gc`, `project set-ref`, `project remove-ref`, `project add-theme`, `project validate-plotset`, `project add-plotset`, `project render-plotset`, `project starter-kinds`, `project starter-plotset`, `project figures`, `project figure-status`, `project verify-figure`, `project resolve-figure`, `project export-figure`, `project show`, `project artifact`, `model kinds`, `model templates`, `mmf check`, `mmf build`, `mmf verify`, `document schemas`, `document show`, `document check`, `document new`, `document open`, `document set`, `document unset`, `document choose`, `document insert`, `document remove`, `document move`, `document import`, `document apply`, `document status`, `document export`, `document prompt`, `document build`, `document migrate`, `plot timeline`, `plot observations`, `plot residuals`, `plot goodness-of-fit`, `plot random-effects`, `plot shrinkage`, `plot simulation`, `plot trace`, `plot posterior-trace`, `plot residual-histogram`, `plot residual-qq`, `plot forest`, `plot exposure-forest`, `plot correlation`, `plot spectrum`, `plot comparison`, `plot slice`, `plot vectors`, `plot covariate-effects`, `plot frem-variability`, `plot covariate-search`, `plot decision`, `plot covariate-correlation`, `plot surface`, `plot frames`, `plot sensitivity`, `plot qsp-fit`, `plot trajectories`, `plot envelope`, `plot ridgeline`, `plot vpc`, `plot nca-check`, `plot model-map`, `plot render`, `plot validate`, `plot migrate`, `plot theme`, `job submit`, `job list`, `job status`, `job attach`, `job cancel`, `job reconcile`, `job sync`, `job retrieve`, `site check`.
- It reads the package of a build, and a fit of it: `validate-data`, `inspect-model`, `spatial-refinement`, `inspect-occasions`, `inspect-segmentation`, `imm`, `model-events`, `simulate`, `metrics`, `outputs`, `design`, `design-sampling`, `design-mie-be`, `explore`, `explore-sensitivity`, `evaluate-population`, `evaluate-point`, `diagnostics`, `information`, `vpc`, `nca-check`, `decode`, `score`, `classify`, `geometry`, `laplace-adequacy`, `structural-identifiability`, `identifiability`, `causal-er`, `mie-be`, `average-models`, `geometric-residuals`, `benchmark-fit`, `uncertainty`, `sir`, `fit`, `fit-pipeline`, `screen-models`, `screen-covariates`, `search-covariates`, `objective-decomposition`, `held-out-density`, `model show`, `model check`, `model status`, `model explain`, `model review`, `model coordinates`, `frem report`, `frem simulate`, `frem predict`, `postre bank`, `postre surface`, `postre select`, `postre stepwise`, `postre lasso`, `postre full-model`, `postre frem`, `postre search`, `postre projpred`, `postre library`, `postre refit`, `postre decide`, `postre check`, `propose-effect folds`, `propose-effect sample`, `propose-effect propose`, `propose-effect refit`, `aggregate check`, `aggregate moments`, `aggregate evaluate`, `aggregate fit`, `aggregate simulate`, `qsp simulate`, `qsp cohort`, `qsp surrogate-cohort`, `qsp abc`, `qsp posterior`, `qsp pareto`, `qsp sensitivity`, `qsp vpop`, `qsp fit`, `qsp profile`, `pbpk audit`, `pbpk trial`, `pbpk population`, `pbpk calibrate`, `pbpk credibility`, `reduce trace`, `exchange sbml-export`, `exchange omex-export`, `discriminate check`, `discriminate apply`, `discriminate study`, `discriminate mapped`, `discriminate parametric`, `discriminate geometry`, `prior check`, `prior predictive`.
