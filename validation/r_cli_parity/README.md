# R and CLI produce the same reports and run bundles (issue #43)

The G1 release criterion 12 (spec section 6.3) asks for "R and CLI interfaces producing the same
stable geometric run bundle". This page is the evidence that they do, for every command.

## How the two are the same program

The `mantra` binary is a few lines over the `mantra-cli` library (`crates/mantra-cli/src/lib.rs`).
That library holds the clap parser, every subcommand's arm, and the run-bundle writer. Everything
a command would print goes through a `Frontend`:
- stdout,
- `warning:` notices,
- the bundle's recorded environment.

The R package (`bindings/r`) links the same library. Each `mantra_<command>()` function turns its
R arguments into the argv of the CLI and runs it in process. It reads the report from the file
the CLI writes for `--output`.

The functions are generated from the parser's own description of itself (`command_spec()`, by
`bindings/r/tools/generate-commands.R`). A flag added to the CLI therefore reaches R without being
written down twice, and the package's tests fail when a subcommand or flag has no R argument.

Parity is by construction. This study checks that the construction holds end to end: argument
translation, in-process execution, input documents passed as R objects, and bundles written from R.

## What is compared

`parity.R` defines the matrix. It covers:
- every subcommand but `schema`, which writes the repository's JSON schemas, the interactive
  `ui`, and the `project` commands that write a store (issue #288: `init`, `add-model`,
  `add-data`, `new-step`, `submit`, `record-attempt`, `materialize`; issue #274's worked example:
  `transform`, `compose`, `transfer`; issue #503: `add-build`), each of which records an occurrence id and a time, so two
  calls never write the same bytes; their R and CLI agreement is the round trip in the package's
  `test-project.R`, a CLI-built project reopened in R and the reverse. The `project` commands that
  only read a store (`ls`, `show`, `verify`, `runs`, `lineage`, `stale`, and `extract`, which
  writes a revision's bytes to a file) are in the matrix, over the committed store
  `validation/project/fixtures/store`;
- every branch a command dispatches on: simulate's eta-zero, stochastic and
  parameter-uncertainty paths; single-level, occasion and group evaluations; single-level and
  occasion diagnostics; the plain, occasion, group, group-chain and group-occasion fitters;
  pre-fit and post-fit identifiability.

Each case runs once as an R call and once as the binary with the same arguments. It passes when
all of the following hold:
- the report is the same bytes: the `--output` file, or stdout for `units` and `optimizers`;
- every other file the command writes is the same bytes;
- a run bundle's manifest is the same apart from `bundle_id`, `created_at` and `environment`, so
  every artifact's SHA-256 is the same;
- the R bundle's environment names `mantra-r` and records the argv R ran;
- the R bundle verifies (`mantra_verify_bundle`).

The R calls pass inputs the way an R user does:
- paths;
- named vectors for `--child`;
- `mantra_solver()` for the global `--generic-ode-*` flags;
- results read with `mantra_read_result()`, passed as their exact bytes: the uncertainty report
  `simulate` consumes, the evaluation `outputs` reads, and the fit results `identifiability` and
  `uncertainty` read.

Some reports record wall-clock time: `design-sampling`'s `*_wall_seconds`, and the first-order
recovery, iterative two-stage and `fit-pipeline` cases' `wall_seconds`. Those cases differ
between two runs of the binary itself, so they declare those keys volatile. They are compared with
their values removed, and so are their bundle artifacts' hashes. A `mantra model` case (issue #59)
edits a committed fixture into each side's own directory, so the two keys of its report that name
those paths, `model` and `output`, differ by construction and are masked the same way; the edited
package itself is compared byte for byte. `mantra commands` names its build (issue #465), whose
`features` differ because the binary links the kernel compiler and the R library does not; the
commit is compared. The R library is also built without `mantra dsl` (issue #503), so those commands
and the two arguments by which `fit` keeps a document's build (`--build-record`, `--keep-source`) are
taken out of the binary's listing before the two are compared, and the case names them; `surface`,
the digest of that listing, is masked with `features`. The table names every masked key, and
`verify_r_cli_parity.py` fails if a masked key is anything but a wall-clock time, a model case's two
path keys or those two.

`validation/r_cli_parity/fixtures/` holds what no other study commits, written by
`generate_fixtures.py`:
- a two-tier group chain (SITE nested in STUDY) for `mantra fit`'s group-chain path;
- a `compose-stage` request.

`fixtures/qsp/` holds the inputs of the QSP, exchange and reduction cases (issues #329 and #445).
The requests come from the `qsp_vpop` and `qsp_sbi` studies' builders at parity's size, and the
PEtab v2 problem is `crates/mantra-exchange/tests/petab_import.rs`'s. Three are outputs of the CLI,
written once and committed as inputs:
- a cohort ledger, which the VPop request names by digest;
- a model with a declared state assignment, for `model remove-assignment`;
- a reduction trace, which the limit declaration names by digest.

## Result

<!-- summary:start -->
|  |  |
|---|---|
| Cases identical | 297 / 297 |
| CLI subcommands covered (all but `schema`) | 241 / 241 |
| Run bundles compared | 23 |
| Cases with keys masked | `document-new`, `document-open`, `document-set`, `document-set-string`, `document-unset`, `document-choose`, `document-insert`, `document-remove`, `document-move`, `document-import`, `document-apply`, `document-status`, `document-export`, `document-migrate`, `model-new`, `model-apply`, `model-apply-network`, `model-patch`, `model-add-parameter`, `model-set-parameter`, `model-remove-parameter`, `model-add-effect`, `model-remove-effect`, `model-set-covariance`, `model-add-structural`, `model-set-correlation`, `model-set-residual-error`, `model-add-covariate-effect`, `model-add-covariate-term`, `model-add-individual`, `model-set-expression`, `model-remove-individual`, `model-add-component`, `model-add-endpoint`, `model-add-hidden-chain`, `model-remove-hidden-chain`, `model-add-reaction`, `model-remove-reaction`, `model-derive-derivatives`, `model-add-model-event`, `model-remove-model-event`, `model-add-model-event-register`, `model-remove-model-event-register`, `model-add-trajectory`, `model-relate`, `model-remove-relation`, `model-add-mixture`, `model-add-network`, `model-remove-mixture`, `model-remove-endpoint`, `model-set-dose-value`, `model-add-output`, `model-remove-output`, `model-add-input`, `model-remove-input`, `model-set-block-structure`, `model-set-imputation`, `model-set-level`, `model-add-occasion-effect`, `model-add-iov-lumped`, `model-rename`, `postre-bank`, `model-add-assignment`, `model-remove-assignment`, `frem-construct`, `design-sampling`, `benchmark-fit`, `propose-effect-folds`, `fit (first-order recovery)`, `fit-pipeline`, `fit (variational)`, `fit (amortized variational)`, `fit (iterative two-stage)`, `fit-pipeline (iterative two-stage)`, `plot frames`, `plot render html`, `plot render`, `commands` |
| `mantra` CLI version | 0.1.0 |
| R package version | 0.1.0 |
| R | R version 4.6.1 (2026-06-24) |
| MANTRA revision | `f0bf96959c9da083f8095bdb54b5b290355c7f01` |
| `bindings/r` revision | `ae2305451ce4d1ba2e63bf67e506ff6e68066ff4` |
<!-- summary:end -->

![R/CLI parity matrix](assets/r-cli-parity.svg)

<!-- cases:start -->
| Case | Command | Report | Other files written | Run bundle | Masked keys |
|---|---|---|---|---|---|
| bind-data | `bind-data` | identical | 1 / 1 identical | — | — |
| bind-data-adppk | `bind-data` | identical | 4 / 4 identical | — | — |
| generate-events | `generate-events` | identical | 1 / 1 identical | — | — |
| validate-data | `validate-data` | identical | — | — | — |
| document-schemas | `document schemas` | identical | — | — | — |
| document-schemas-json | `document schemas` | identical | — | — | — |
| document-show | `document show` | identical | — | — | — |
| document-show-file | `document show` | identical | — | — | — |
| document-check | `document check` | identical | — | — | — |
| document-new | `document new` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-open | `document open` | identical | 1 / 1 identical | — | `draft`, `next` |
| document-set | `document set` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-set-string | `document set` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-unset | `document unset` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-choose | `document choose` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-insert | `document insert` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-remove | `document remove` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-move | `document move` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-import | `document import` | identical | 1 / 1 identical | — | `draft`, `next`, `repair` |
| document-apply | `document apply` | identical | 1 / 1 identical | — | `draft`, `next` |
| document-status | `document status` | identical | — | — | `next` |
| document-prompt | `document prompt` | identical | 1 / 1 identical | — | — |
| document-export | `document export` | identical | 1 / 1 identical | — | `output` |
| document-migrate | `document migrate` | identical | 1 / 1 identical | — | `output` |
| model-new | `model new` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-show | `model show` | identical | — | — | — |
| model-show-json | `model show` | identical | — | — | — |
| model-check | `model check` | identical | — | — | — |
| model-kinds | `model kinds` | identical | — | — | — |
| model-templates | `model templates` | identical | — | — | — |
| model-apply | `model apply` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-apply-network | `model apply-network` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-patch | `model patch` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-parameter | `model add-parameter` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-set-parameter | `model set-parameter` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-parameter | `model remove-parameter` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-add-effect | `model add-effect` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-effect | `model remove-effect` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-set-covariance | `model set-covariance` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-status | `model status` | identical | — | — | — |
| model-explain | `model explain` | identical | — | — | — |
| model-explain-listing | `model explain` | identical | — | — | — |
| model-review | `model review` | identical | — | — | — |
| model-coordinates | `model coordinates` | identical | — | — | — |
| model-add-structural | `model add-structural` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-set-correlation | `model set-covariance` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-set-residual-error | `model set-residual-error` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-covariate-effect | `model add-covariate-effect` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-covariate-term | `model add-covariate-term` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-individual | `model add-individual` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-set-expression | `model set-expression` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-individual | `model remove-individual` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-add-component | `model add-component` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-endpoint | `model add-endpoint` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-add-hidden-chain | `model add-hidden-chain` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-remove-hidden-chain | `model remove-hidden-chain` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-reaction | `model add-reaction` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-reaction | `model remove-reaction` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-derive-derivatives | `model derive-derivatives` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-model-event | `model add-model-event` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-model-event | `model remove-model-event` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-model-event-register | `model add-model-event-register` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-remove-model-event-register | `model remove-model-event-register` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-trajectory | `model add-trajectory` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-relate | `model relate` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-relation | `model remove-relation` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-mixture | `model add-mixture` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-network | `model add-network` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-mixture | `model remove-mixture` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-endpoint | `model remove-endpoint` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-set-dose-value | `model set-dose-value` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-add-output | `model add-output` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-output | `model remove-output` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-input | `model add-input` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-remove-input | `model remove-input` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-set-block-structure | `model set-block-structure` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-set-imputation | `model set-imputation` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-set-level | `model set-level` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-occasion-effect | `model add-occasion-effect` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-iov-lumped | `model add-iov-lumped` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-rename | `model rename` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-expand | `model expand` | identical | 1 / 1 identical | — | — |
| inspect-model | `inspect-model` | identical | — | — | — |
| compose | `compose` | identical | 1 / 1 identical | — | — |
| compose-stage | `compose-stage` | identical | 2 / 2 identical | — | — |
| compose-rebind-events | `compose-rebind-events` | identical | — | — | — |
| lower-model | `lower-model` | identical | 1 / 1 identical | — | — |
| units | `units` | identical | — | — | — |
| inspect-occasions | `inspect-occasions` | identical | — | — | — |
| inspect-segmentation | `inspect-segmentation` | identical | — | — | — |
| inspect-segmentation (ordered time) | `inspect-segmentation` | identical | — | — | — |
| imm | `imm` | identical | — | — | — |
| model-events | `model-events` | identical | — | — | — |
| simulate (eta-zero template) | `simulate` | identical | — | — | — |
| simulate (stochastic) | `simulate` | identical | — | — | — |
| simulate (FREM experiment) | `simulate` | identical | — | — | — |
| simulate (parameter uncertainty) | `simulate` | identical | — | 6 / 6 files; manifest identical; verifies: yes | — |
| screen-models (dry run) | `screen-models` | identical | — | — | — |
| screen-models | `screen-models` | identical | — | 39 / 39 files; manifest identical; verifies: yes | — |
| screen-covariates | `screen-covariates` | identical | — | 10 / 10 files; manifest identical; verifies: yes | — |
| search-covariates | `search-covariates` | identical | — | — | — |
| postre-bank | `postre bank` | identical | — | — | `wall_seconds` |
| postre-check | `postre check` | identical | — | — | — |
| postre-surface | `postre surface` | identical | — | — | — |
| postre-select | `postre select` | identical | — | — | — |
| postre-stepwise | `postre stepwise` | identical | — | — | — |
| postre-lasso | `postre lasso` | identical | — | — | — |
| postre-search | `postre search` | identical | — | — | — |
| postre-full-model | `postre full-model` | identical | — | — | — |
| postre-frem | `postre frem` | identical | — | — | — |
| postre-projpred | `postre projpred` | identical | — | — | — |
| postre-export | `postre export` | identical | 2 / 2 identical | — | — |
| postre-decide | `postre decide` | identical | — | — | — |
| held-out-density-fit | `held-out-density` | identical | — | — | — |
| held-out-density-sample | `held-out-density` | identical | — | — | — |
| postre-library | `postre library` | identical | — | — | — |
| discriminate-check | `discriminate check` | identical | — | — | — |
| discriminate-apply | `discriminate apply` | identical | — | — | — |
| discriminate-study | `discriminate study` | identical | — | — | — |
| discriminate-mapped | `discriminate mapped` | identical | — | — | — |
| discriminate-parametric | `discriminate parametric` | identical | — | — | — |
| discriminate-geometry | `discriminate geometry` | identical | — | — | — |
| aggregate-check | `aggregate check` | identical | — | — | — |
| aggregate-moments | `aggregate moments` | identical | — | — | — |
| geometric-residuals | `geometric-residuals` | identical | — | — | — |
| aggregate-evaluate | `aggregate evaluate` | identical | — | — | — |
| aggregate-fit | `aggregate fit` | identical | — | — | — |
| aggregate-simulate | `aggregate simulate` | identical | — | — | — |
| qsp-compile | `qsp compile` | identical | 1 / 1 identical | — | — |
| exchange-sbml-import | `exchange sbml-import` | identical | 2 / 2 identical | — | — |
| exchange-sbml-export | `exchange sbml-export` | identical | 2 / 2 identical | — | — |
| qsp-simulate | `qsp simulate` | identical | — | — | — |
| qsp-fit | `qsp fit` | identical | — | — | — |
| qsp-simulate-fit | `qsp simulate` | identical | — | — | — |
| plot qsp-fit | `plot qsp-fit` | identical | — | — | — |
| qsp-profile | `qsp profile` | identical | — | — | — |
| qsp-cohort | `qsp cohort` | identical | 1 / 1 identical | — | — |
| qsp-vpop | `qsp vpop` | identical | — | — | — |
| qsp-sensitivity | `qsp sensitivity` | identical | 1 / 1 identical | — | — |
| qsp-surrogate-cohort | `qsp surrogate-cohort` | identical | 1 / 1 identical | — | — |
| qsp-abc | `qsp abc` | identical | — | — | — |
| qsp-posterior | `qsp posterior` | identical | 1 / 1 identical | — | — |
| qsp-pareto | `qsp pareto` | identical | — | — | — |
| structural-identifiability | `structural-identifiability` | identical | — | — | — |
| model-add-assignment | `model add-assignment` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-assignment | `model remove-assignment` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| exchange-petab-import | `exchange petab-import` | identical | 4 / 4 identical | — | — |
| exchange-omex-export | `exchange omex-export` | identical | 2 / 2 identical | — | — |
| reduce-trace | `reduce trace` | identical | — | — | — |
| reduce-limit | `reduce limit` | identical | 1 / 1 identical | — | — |
| pbpk-compile | `pbpk compile` | identical | 1 / 1 identical | — | — |
| pbpk-audit | `pbpk audit` | identical | — | — | — |
| pbpk-trial | `pbpk trial` | identical | — | — | — |
| pbpk-population | `pbpk population` | identical | 1 / 1 identical | — | — |
| pbpk-calibrate | `pbpk calibrate` | identical | — | — | — |
| pbpk-credibility | `pbpk credibility` | identical | — | — | — |
| spatial-refinement | `spatial-refinement` | identical | — | — | — |
| postre-refit | `postre refit` | identical | — | — | — |
| frem-construct | `frem construct` | identical | 1 / 1 identical | — | `package` |
| frem-report | `frem report` | identical | — | — | — |
| prior-check | `prior check` | identical | — | — | — |
| prior-predictive | `prior predictive` | identical | — | — | — |
| prior-from-fit | `prior from-fit` | identical | — | — | — |
| prior-policy | `prior policy` | identical | 1 / 1 identical | — | — |
| fit (population prior) | `fit` | identical | — | 10 / 10 files; manifest identical; verifies: yes | — |
| frem-simulate | `frem simulate` | identical | — | — | — |
| frem-predict | `frem predict` | identical | — | — | — |
| metrics | `metrics` | identical | — | — | — |
| outputs | `outputs` | identical | — | — | — |
| outputs (conditional modes) | `outputs` | identical | — | — | — |
| design | `design` | identical | — | — | — |
| design (sensitivities) | `design` | identical | — | — | — |
| design-sampling | `design-sampling` | identical | — | 9 / 9 files; manifest identical; verifies: yes | `comparator_wall_seconds`, `search_wall_seconds`, `simulation_estimation_wall_seconds`, `total_wall_seconds` |
| explore | `explore` | identical | — | 6 / 6 files; manifest identical; verifies: yes | — |
| explore-sensitivity | `explore-sensitivity` | identical | — | — | — |
| evaluate-population (single-level) | `evaluate-population` | identical | — | — | — |
| evaluate-point | `evaluate-point` | identical | — | — | — |
| evaluate-population (occasion) | `evaluate-population` | identical | — | — | — |
| evaluate-population (group) | `evaluate-population` | identical | — | — | — |
| evaluate-population (generic_ode solver flags) | `evaluate-population` | identical | — | — | — |
| diagnostics (single-level) | `diagnostics` | identical | — | 4 / 4 files; manifest identical; verifies: yes | — |
| diagnostics (occasion) | `diagnostics` | identical | — | 6 / 6 files; manifest identical; verifies: yes | — |
| information | `information` | identical | — | — | — |
| information (Monte Carlo) | `information` | identical | — | — | — |
| decode | `decode` | identical | — | — | — |
| classify | `classify` | identical | — | 4 / 4 files; manifest identical; verifies: yes | — |
| geometry | `geometry` | identical | — | — | — |
| laplace-adequacy | `laplace-adequacy` | identical | — | — | — |
| laplace-adequacy (information) | `laplace-adequacy` | identical | — | — | — |
| identifiability (pre-fit design) | `identifiability` | identical | — | — | — |
| identifiability (post-fit) | `identifiability` | identical | — | — | — |
| benchmark-fit | `benchmark-fit` | identical | — | — | `finish_seconds`, `fit_seconds`, `max`, `median`, `median_attempt_seconds`, `min`, `parallel_efficiency`, `preparation_seconds`, `q1`, `q3`, `seconds`, `setup_seconds`, `speedup_vs_one_thread` |
| average-models | `average-models` | identical | — | — | — |
| geometric-residuals | `geometric-residuals` | identical | — | — | — |
| mmf-check | `mmf check` | identical | — | — | — |
| mmf-build | `mmf build` | identical | 4 / 4 identical | — | — |
| mmf-verify | `mmf verify` | identical | — | — | — |
| mie-be | `mie-be` | identical | — | — | — |
| design-mie-be | `design-mie-be` | identical | — | — | — |
| causal-er | `causal-er` | identical | — | — | — |
| propose-effect-folds | `propose-effect folds` | identical | — | — | `training_events` |
| propose-effect-sample | `propose-effect sample` | identical | — | — | — |
| propose-effect-propose | `propose-effect propose` | identical | — | — | — |
| propose-effect-lower | `propose-effect lower` | identical | — | — | — |
| propose-effect-refit | `propose-effect refit` | identical | — | — | — |
| propose-effect-replay | `propose-effect replay` | identical | 1 / 1 identical | — | — |
| uncertainty | `uncertainty` | identical | — | 6 / 6 files; manifest identical; verifies: yes | — |
| sir | `sir` | identical | 1 / 1 identical | — | — |
| fit | `fit` | identical | — | 9 / 9 files; manifest identical; verifies: yes | — |
| fit (uncertainty unavailable) | `fit` | identical | — | 9 / 9 files; manifest identical; verifies: yes | — |
| fit (held parameters) | `fit` | identical | — | — | — |
| fit (saddle audit) | `fit` | identical | — | — | — |
| fit (population search) | `fit` | identical | — | 9 / 9 files; manifest identical; verifies: yes | — |
| fit (multistart) | `fit` | identical | — | — | — |
| evaluate-population (first-order) | `evaluate-population` | identical | — | — | — |
| fit (first-order recovery) | `fit` | identical | — | 5 / 5 files; manifest identical; verifies: yes | `wall_seconds` |
| fit-pipeline | `fit-pipeline` | identical | — | 7 / 7 files; manifest identical; verifies: yes | `total_wall_seconds`, `wall_seconds` |
| fit (variational) | `fit` | identical | — | 5 / 5 files; manifest identical; verifies: yes | `wall_seconds` |
| fit (amortized variational) | `fit` | identical | — | 5 / 5 files; manifest identical; verifies: yes | `wall_seconds` |
| fit (alternating blocks) | `fit` | identical | — | — | — |
| fit (iterative two-stage) | `fit` | identical | — | 5 / 5 files; manifest identical; verifies: yes | `wall_seconds` |
| fit-pipeline (iterative two-stage) | `fit-pipeline` | identical | — | 7 / 7 files; manifest identical; verifies: yes | `total_wall_seconds`, `wall_seconds` |
| fit (occasion) | `fit` | identical | — | 9 / 9 files; manifest identical; verifies: yes | — |
| fit (group, single tier) | `fit` | identical | — | 8 / 8 files; manifest identical; verifies: yes | — |
| fit (group chain) | `fit` | identical | — | 8 / 8 files; manifest identical; verifies: yes | — |
| fit (group and occasion) | `fit` | identical | — | 8 / 8 files; manifest identical; verifies: yes | — |
| verify-bundle (failure report) | `verify-bundle` | identical | — | — | — |
| evaluate-population (error) | `evaluate-population` | identical | — | — | — |
| verify-bundle | `verify-bundle` | identical | — | — | — |
| objective-decomposition | `objective-decomposition` | identical | — | — | — |
| plot decision | `plot decision` | identical | — | — | — |
| plot timeline | `plot timeline` | identical | — | — | — |
| plot observations | `plot observations` | identical | — | — | — |
| plot residuals | `plot residuals` | identical | — | — | — |
| plot goodness-of-fit | `plot goodness-of-fit` | identical | — | — | — |
| plot shrinkage | `plot shrinkage` | identical | — | — | — |
| plot random-effects | `plot random-effects` | identical | — | — | — |
| plot comparison | `plot comparison` | identical | — | — | — |
| plot model-map | `plot model-map` | identical | — | — | — |
| plot slice | `plot slice` | identical | — | — | — |
| plot slice vectors | `plot slice` | identical | — | — | — |
| plot vectors | `plot vectors` | identical | — | — | — |
| plot surface | `plot surface` | identical | — | — | — |
| plot surface vectors | `plot surface` | identical | — | — | — |
| plot frames | `plot frames` | identical | 3 / 3 identical | — | `output` |
| plot render html | `plot render` | identical | 1 / 1 identical | — | `output` |
| plot sensitivity | `plot sensitivity` | identical | — | — | — |
| plot simulation | `plot simulation` | identical | — | — | — |
| plot trace | `plot trace` | identical | — | — | — |
| plot posterior-trace | `plot posterior-trace` | identical | — | — | — |
| plot residual-histogram | `plot residual-histogram` | identical | — | — | — |
| plot residual-qq | `plot residual-qq` | identical | — | — | — |
| plot forest | `plot forest` | identical | — | — | — |
| plot correlation | `plot correlation` | identical | — | — | — |
| plot spectrum | `plot spectrum` | identical | — | — | — |
| plot trajectories | `plot trajectories` | identical | — | — | — |
| plot envelope | `plot envelope` | identical | — | — | — |
| plot ridgeline | `plot ridgeline` | identical | — | — | — |
| plot exposure-forest | `plot exposure-forest` | identical | — | — | — |
| plot covariate-effects | `plot covariate-effects` | identical | — | — | — |
| plot frem-variability | `plot frem-variability` | identical | — | — | — |
| plot covariate-search | `plot covariate-search` | identical | — | — | — |
| plot covariate-correlation | `plot covariate-correlation` | identical | — | — | — |
| plot vpc | `plot vpc` | identical | — | — | — |
| vpc | `vpc` | identical | — | — | — |
| vpc categorical | `vpc` | identical | — | — | — |
| vpc state occupancy | `vpc` | identical | — | — | — |
| vpc mixture reference | `vpc` | identical | — | — | — |
| score | `score` | identical | — | — | — |
| score simulation | `score` | identical | — | — | — |
| metrics composite | `metrics` | identical | — | — | — |
| vpc composite score | `vpc` | identical | — | — | — |
| nca-check | `nca-check` | identical | — | — | — |
| plot nca-check | `plot nca-check` | identical | — | — | — |
| plot render | `plot render` | identical | 1 / 1 identical | — | `output` |
| plot validate | `plot validate` | identical | — | — | — |
| plot migrate | `plot migrate` | identical | — | — | — |
| plot theme | `plot theme` | identical | — | — | — |
| project ls | `project ls` | identical | — | — | — |
| project find | `project find` | identical | — | — | — |
| project starter-kinds | `project starter-kinds` | identical | — | — | — |
| project show | `project show` | identical | — | — | — |
| project artifact | `project artifact` | identical | — | — | — |
| project verify | `project verify` | identical | — | — | — |
| project runs | `project runs` | identical | — | — | — |
| project show comparison | `project show` | identical | — | — | — |
| project lineage | `project lineage` | identical | — | — | — |
| project stale | `project stale` | identical | — | — | — |
| project extract | `project extract` | identical | — | — | — |
| project show decision | `project show` | identical | — | — | — |
| job list | `job list` | identical | — | — | — |
| job status | `job status` | identical | — | — | — |
| optimizers | `optimizers` | identical | — | — | — |
| commands | `commands` | identical | — | — | `features`, `surface` |
| references | `references` | identical | — | — | — |
| references json | `references` | identical | — | — | — |
| update check | `update-check` | identical | — | — | — |
<!-- cases:end -->

## Reproducing

```sh
just r-cli-parity
```

The recipe builds the binary in release and installs the R package. It then runs
`validation/scripts/r_cli_parity.py`, which runs `parity.R` and stamps the report with both
repositories' revisions. Finally it draws the figure, renders the tables above, and runs
`verify_r_cli_parity.py`. The study is on demand because it needs R; `just validation` checks
that this page matches its report. The package's own tests (`just check-r`) run the same matrix
and fail on any difference.

<!-- evidence-tier: full -->
