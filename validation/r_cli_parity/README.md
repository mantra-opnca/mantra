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
  `transform`, `compose`, `transfer`), each of which records an occurrence id and a time, so two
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
package itself is compared byte for byte. The table names every masked key, and
`verify_r_cli_parity.py` fails if a masked key is anything but a wall-clock time or a model case's
two path keys.

`validation/r_cli_parity/fixtures/` holds what no other study commits, written by
`generate_fixtures.py`:
- a two-tier group chain (SITE nested in STUDY) for `mantra fit`'s group-chain path;
- a `compose-stage` request.

## Result

<!-- summary:start -->
|  |  |
|---|---|
| Cases identical | 167 / 167 |
| CLI subcommands covered (all but `schema`) | 132 / 132 |
| Run bundles compared | 21 |
| Cases with keys masked | `model-new`, `model-apply`, `model-patch`, `model-add-parameter`, `model-set-parameter`, `model-remove-parameter`, `model-add-effect`, `model-remove-effect`, `model-set-covariance`, `model-add-structural`, `model-set-correlation`, `model-set-residual-error`, `model-add-covariate-effect`, `model-add-covariate-term`, `model-add-individual`, `model-set-expression`, `model-remove-individual`, `model-add-component`, `model-add-endpoint`, `model-add-trajectory`, `model-relate`, `model-remove-relation`, `model-add-mixture`, `model-add-network`, `model-remove-mixture`, `model-remove-endpoint`, `model-set-dose-value`, `model-rename`, `postre-bank`, `frem-construct`, `design-sampling`, `benchmark-fit`, `fit (first-order recovery)`, `fit-pipeline`, `fit (iterative two-stage)`, `fit-pipeline (iterative two-stage)`, `plot frames`, `plot render html`, `plot render` |
| `mantra` CLI version | 0.1.0 |
| R package version | 0.1.0 |
| R | R version 4.6.1 (2026-06-24) |
| MANTRA revision | `07a5c79e03365987b0575e89eed7e7f400911557` |
| `bindings/r` revision | `2e15dac38872b983c821b57e07292c79445c4659` |
<!-- summary:end -->

![R/CLI parity matrix](assets/r-cli-parity.svg)

<!-- cases:start -->
| Case | Command | Report | Other files written | Run bundle | Masked keys |
|---|---|---|---|---|---|
| bind-data | `bind-data` | identical | 1 / 1 identical | — | — |
| validate-data | `validate-data` | identical | — | — | — |
| model-new | `model new` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-show | `model show` | identical | — | — | — |
| model-show-json | `model show` | identical | — | — | — |
| model-check | `model check` | identical | — | — | — |
| model-kinds | `model kinds` | identical | — | — | — |
| model-templates | `model templates` | identical | — | — | — |
| model-apply | `model apply` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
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
| model-add-trajectory | `model add-trajectory` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-relate | `model relate` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-relation | `model remove-relation` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-mixture | `model add-mixture` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-add-network | `model add-network` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-mixture | `model remove-mixture` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
| model-remove-endpoint | `model remove-endpoint` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-set-dose-value | `model set-dose-value` | identical | 1 / 1 identical | — | `model`, `next`, `output`, `repair` |
| model-rename | `model rename` | identical | 1 / 1 identical | — | `model`, `next`, `output` |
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
| simulate (parameter uncertainty) | `simulate` | identical | — | 6 / 6 files; manifest identical; verifies: yes | — |
| screen-models (dry run) | `screen-models` | identical | — | — | — |
| screen-models | `screen-models` | identical | — | 39 / 39 files; manifest identical; verifies: yes | — |
| screen-covariates | `screen-covariates` | identical | — | 10 / 10 files; manifest identical; verifies: yes | — |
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
| postre-refit | `postre refit` | identical | — | — | — |
| frem-construct | `frem construct` | identical | 1 / 1 identical | — | `package` |
| frem-report | `frem report` | identical | — | — | — |
| prior-check | `prior check` | identical | — | — | — |
| prior-predictive | `prior predictive` | identical | — | — | — |
| prior-from-fit | `prior from-fit` | identical | — | — | — |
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
| identifiability (pre-fit design) | `identifiability` | identical | — | — | — |
| identifiability (post-fit) | `identifiability` | identical | — | — | — |
| benchmark-fit | `benchmark-fit` | identical | — | — | `finish_seconds`, `fit_seconds`, `max`, `median`, `median_attempt_seconds`, `min`, `parallel_efficiency`, `preparation_seconds`, `q1`, `q3`, `seconds`, `setup_seconds`, `speedup_vs_one_thread` |
| mie-be | `mie-be` | identical | — | — | — |
| design-mie-be | `design-mie-be` | identical | — | — | — |
| causal-er | `causal-er` | identical | — | — | — |
| uncertainty | `uncertainty` | identical | — | 6 / 6 files; manifest identical; verifies: yes | — |
| sir | `sir` | identical | 1 / 1 identical | — | — |
| fit | `fit` | identical | — | 9 / 9 files; manifest identical; verifies: yes | — |
| fit (uncertainty unavailable) | `fit` | identical | — | 8 / 8 files; manifest identical; verifies: yes | — |
| fit (held parameters) | `fit` | identical | — | — | — |
| fit (saddle audit) | `fit` | identical | — | — | — |
| fit (population search) | `fit` | identical | — | 9 / 9 files; manifest identical; verifies: yes | — |
| fit (multistart) | `fit` | identical | — | — | — |
| evaluate-population (first-order) | `evaluate-population` | identical | — | — | — |
| fit (first-order recovery) | `fit` | identical | — | 5 / 5 files; manifest identical; verifies: yes | `wall_seconds` |
| fit-pipeline | `fit-pipeline` | identical | — | 7 / 7 files; manifest identical; verifies: yes | `total_wall_seconds`, `wall_seconds` |
| fit (iterative two-stage) | `fit` | identical | — | 5 / 5 files; manifest identical; verifies: yes | `wall_seconds` |
| fit-pipeline (iterative two-stage) | `fit-pipeline` | identical | — | 7 / 7 files; manifest identical; verifies: yes | `total_wall_seconds`, `wall_seconds` |
| fit (occasion) | `fit` | identical | — | 9 / 9 files; manifest identical; verifies: yes | — |
| fit (group, single tier) | `fit` | identical | — | 8 / 8 files; manifest identical; verifies: yes | — |
| fit (group chain) | `fit` | identical | — | 8 / 8 files; manifest identical; verifies: yes | — |
| fit (group and occasion) | `fit` | identical | — | 8 / 8 files; manifest identical; verifies: yes | — |
| verify-bundle | `verify-bundle` | identical | — | — | — |
| objective-decomposition | `objective-decomposition` | identical | — | — | — |
| plot timeline | `plot timeline` | identical | — | — | — |
| plot observations | `plot observations` | identical | — | — | — |
| plot residuals | `plot residuals` | identical | — | — | — |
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
| plot residual-histogram | `plot residual-histogram` | identical | — | — | — |
| plot residual-qq | `plot residual-qq` | identical | — | — | — |
| plot forest | `plot forest` | identical | — | — | — |
| plot correlation | `plot correlation` | identical | — | — | — |
| plot spectrum | `plot spectrum` | identical | — | — | — |
| plot trajectories | `plot trajectories` | identical | — | — | — |
| plot envelope | `plot envelope` | identical | — | — | — |
| plot ridgeline | `plot ridgeline` | identical | — | — | — |
| plot exposure-forest | `plot exposure-forest` | identical | — | — | — |
| plot vpc | `plot vpc` | identical | — | — | — |
| vpc | `vpc` | identical | — | — | — |
| vpc categorical | `vpc` | identical | — | — | — |
| nca-check | `nca-check` | identical | — | — | — |
| plot nca-check | `plot nca-check` | identical | — | — | — |
| plot render | `plot render` | identical | 1 / 1 identical | — | `output` |
| plot validate | `plot validate` | identical | — | — | — |
| plot migrate | `plot migrate` | identical | — | — | — |
| plot theme | `plot theme` | identical | — | — | — |
| project ls | `project ls` | identical | — | — | — |
| project show | `project show` | identical | — | — | — |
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
