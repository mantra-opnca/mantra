# The R/CLI parity matrix (issue #43, spec section 6.3 criterion 12): every `mantra` subcommand
# but `schema`, and every branch a command dispatches on (single-level, occasion, group, group
# chain and group-occasion models; simulate's three paths), run once through the R package and
# once through the `mantra` binary with the same arguments. A case passes when
#
#   - the report is the same bytes (the `--output` file, or stdout for a command with none),
#   - the R warnings are the binary's `warning:` lines, one for one,
#   - the status is the same: success, a failure the command reports (exit status 1, which R
#     also warns of), or an error, whose message R raises as a `mantra_error`,
#   - every other file the command writes is the same bytes, and
#   - a run bundle's manifest is the same apart from the three fields that name the run itself
#     (`bundle_id`, `created_at`, `environment`), so every artifact's SHA-256 is the same; the R
#     bundle's environment names `mantra-r` and records the argv R ran, and it verifies.
#
# A case whose report records wall-clock time (`design-sampling`'s `*_wall_seconds`) differs
# between two runs of the binary itself; it declares those keys `volatile`, they are compared
# with their values removed (and so are its bundle artifacts' hashes), and the report names them.
#
# The R calls pass documents the way an R user does: paths, named vectors for `--child`, R
# results read back with `mantra_read_result()` (passed as their exact bytes), solver settings
# through `mantra_solver()`.
#
#   Rscript validation/r_cli_parity/parity.R ROOT MANTRA_CLI OUTPUT.json
#
# writes the raw case results; `validation/scripts/r_cli_parity.py` runs it and stamps the
# report. The package's `tests/testthat/test-parity.R` sources this file and asserts every case.

parity_cases <- function() {
  fx <- "fixtures"
  adppk <- file.path("validation", "adppk_binding", "fixtures")
  cli_fx <- file.path("crates", "mantra-cli", "tests", "fixtures")
  basic <- "validation/basic/fixtures"
  uncertainty <- "validation/geometric_uncertainty"
  effect <- "validation/sindy_effect_functions/fixtures"
  composition <- "validation/model_composition/fixtures"
  parity <- "validation/r_cli_parity/fixtures"
  qsp <- "examples/models/qsp-ligand-receptor-signal"
  qspfx <- "validation/r_cli_parity/fixtures/qsp"
  pbpk <- "fixtures/pbpk"
  binding <- "fixtures/reactions/binding.model.json"
  reduction <- "validation/model_reduction/fixtures"
  store <- "validation/project/fixtures/store"
  plot_bundle <- "validation/plotting/fixtures/golden_bundle"
  plot_figure <- "validation/plotting/fixtures/timeline.figure.json"
  vpc_model <- file.path(plot_bundle, "model", "package.json")
  vpc_events <- file.path(plot_bundle, "events.json")
  nca_model <- file.path(fx, "one_compartment_multi_route.model.json")
  count_model <- "validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
  count_events <- "validation/vpc/fixtures/counts.events.json"
  hmm_model <- "examples/models/hmm-fev1/model.json"
  hmm_events <- "examples/models/hmm-fev1/events.json"
  mixture_model <- "examples/models/population-mixture/model.json"
  mixture_events <- "examples/models/population-mixture/events.json"
  irt <- "examples/models/irt-adas-cog-reduced"
  nca_events <- "validation/nca_check/fixtures/observed.events.json"
  oral_model <- file.path(fx, "one_compartment_oral.model.json")
  reaction_model <- file.path(fx, "reactions", "reversible.model.json")
  sbml_decay <- file.path(fx, "sbml", "decay.sbml.xml")
  macro_source <- file.path(dirname(dirname(fx)), "validation", "model_macros", "fixtures",
    "mixed_absorption.source.json")
  # `mantra document` (issue #384): a committed draft copied into a case's own directory, so each
  # side edits its own copy.
  vpc_binless <- "validation/vpc/fixtures/requests/binless_kernel.json"
  legacy_plot <- "validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json"
  document_paths <- "^(draft|output|next|repair)$"
  draft_copy <- function(out, name = "document-vpc.draft.json") {
    path <- file.path(out, "draft.json")
    if (!file.exists(path)) file.copy(file.path(parity, name), path)
    path
  }
  # The keys of a `mantra model` report that carry each side's own path: the file read and
  # written, and (issue #336) the draft status's repair commands, which name the file to edit.
  model_paths <- "^(model|output|next|repair)$"
  trajectory_pk <- "validation/frem/longitudinal/fixtures/weight_pk/pk_interpolated.model.json"
  oral_events <- file.path(fx, "one_compartment_oral.events.json")
  iov_model <- file.path(fx, "one_compartment_oral_iov_formulation.model.json")
  iov_events <- file.path(fx, "one_compartment_oral_iov.events.json")
  group_model <- file.path(fx, "one_compartment_iv_bolus_group_only.model.json")
  group_iov_model <- file.path(fx, "one_compartment_iv_bolus_group_iov.model.json")
  group_events <- file.path(fx, "one_compartment_iv_bolus_group_iov.events.json")
  simple_model <- file.path(basic, "simple_initial.model.json")
  simple_events <- file.path(basic, "simple_population.events.json")
  neural_model <- file.path("fixtures", "neural_covariate.model.json")
  neural_events <- file.path("fixtures", "neural_covariate.events.json")
  # The basic fixture with both residual scales collapsed to 1e-9, written into a case's own
  # directory: fitted with no iterations, its default uncertainty ends in a named error and the
  # fit is kept with it named (issue #323).
  collapsed_model <- function(out) {
    path <- file.path(out, "collapsed.model.json")
    text <- mantra:::read_text(simple_model)
    text <- sub('"value": 0.04,', '"value": 1e-09,', text, fixed = TRUE)
    text <- sub('"value": 0.045,', '"value": 1e-09,', text, fixed = TRUE)
    writeLines(text, path, sep = "", useBytes = TRUE)
    path
  }
  # The oral fixture with ETA_KA's variance related to ETA_CL's by a factor (issue #98), written
  # into a case's own directory as the input of the remove-relation case.
  related_model <- function(out) {
    path <- file.path(out, "related.model.json")
    mantra::mantra_model_relate(oral_model, "KA_FACTOR", "factor", dependent = "ETA_KA",
      source = "ETA_CL", block = "IIV", auxiliary = "OMEGA_KA_SCALE", form = "variance",
      output = path)
    path
  }
  # The oral fixture with an output port and with an input port (issue #396), written into a
  # case's own directory as the input of the removal cases.
  output_model <- function(out) {
    path <- file.path(out, "with-output.model.json")
    mantra::mantra_model_add_output(oral_model, "CONC", expression = "central / V_i",
      unit = "mg/L", output = path)
    path
  }
  input_model <- function(out) {
    path <- file.path(out, "with-input.model.json")
    mantra::mantra_model_add_input(oral_model, "WT_IN", covariate = "WT", unit = "kg",
      output = path)
    path
  }
  # A committed bundle with one stored file changed, one copy for both sides.
  tampered_bundle <- function(out) {
    path <- file.path(dirname(out), "tampered")
    if (!dir.exists(path)) {
      dir.create(path)
      file.copy(list.files("validation/run-bundle/golden_bundle", full.names = TRUE), path,
        recursive = TRUE)
      cat(" ", file = file.path(path, "events.json"), append = TRUE)
    }
    path
  }
  # A hidden chain with no member, a model-event rule and a rule register in their text forms
  # (issue #396), and the oral fixture with each, written into a case's own directory as the
  # input of the removal cases.
  chain_text <- "{id = DISEASE, states = [calm, flare], initial = [{state = calm}, {state = flare, logit = -2.0}], transitions = [{from = calm, to = [{state = calm}, {state = flare, logit = -3.0}]}, {from = flare, to = [{state = calm, logit = -1.0}, {state = flare}]}]}"
  rule_text <- "{id = EXTRA, trigger = state_start(), events = [{delay = 2.0, unit = {symbol = h}, action = dose(administration = extravascular, amount = 5.0)}]}"
  chain_model <- function(out) {
    path <- file.path(out, "with-chain.model.json")
    mantra::mantra_model_add_hidden_chain(oral_model, chain = chain_text, output = path)
    path
  }
  rule_model <- function(out) {
    path <- file.path(out, "with-rule.model.json")
    mantra::mantra_model_add_model_event(oral_model, rule = rule_text, output = path)
    path
  }
  register_model <- function(out) {
    path <- file.path(out, "with-register.model.json")
    mantra::mantra_model_add_model_event_register(oral_model, "DOSES", initial = 0,
      output = path)
    path
  }
  fo_model <- file.path("validation", "first_order_gaussian", "fixtures", "oral_combined.model.json")
  fo_events <- file.path("validation", "first_order_gaussian", "fixtures", "oral.events.json")
  fo_pipeline <- file.path("crates", "mantra-cli", "tests", "fixtures", "first_order_then_laplace.pipeline.json")
  its_pipeline <- file.path("crates", "mantra-cli", "tests", "fixtures", "iterative_two_stage_then_laplace.pipeline.json")
  children <- c(
    pk = file.path(composition, "pk_oral_concentration.model.json"),
    pd = file.path(composition, "pd_effect_emax.model.json")
  )
  child_flags <- c("--child", paste0("pk=", children[["pk"]]), "--child", paste0("pd=", children[["pd"]]))
  case <- function(id, command, r, cli, report = "output", files = character(), bundle = FALSE,
                   volatile = NULL, binary_only = NULL, status = "success") {
    list(id = id, command = command, r = r, cli = cli, report = report, files = files, bundle = bundle,
      volatile = volatile, binary_only = binary_only, status = status)
  }
  list(
    case("bind-data", "bind-data",
      function(out) mantra::mantra_bind_data(file.path(fx, "one_compartment_oral.csv"),
        binding = file.path(fx, "one_compartment_oral.binding.json"),
        report_output = file.path(out, "binding-report.json")),
      function(out) c("bind-data", file.path(fx, "one_compartment_oral.csv"),
        "--binding", file.path(fx, "one_compartment_oral.binding.json"),
        "--report-output", file.path(out, "binding-report.json")),
      files = "binding-report.json"),
    # The CDISC ADPPK import (issue #428): the same command, by a request instead of a profile.
    case("bind-data-adppk", "bind-data",
      function(out) mantra::mantra_bind_data(file.path(adppk, "pooled.adppk.csv"),
        adppk_request = file.path(adppk, "pooled.request.json"),
        report_output = file.path(out, "binding-report.json"),
        provenance_output = file.path(out, "import-report.json"),
        resolved_binding_output = file.path(out, "resolved.binding.json"),
        normalized_output = file.path(out, "normalized.csv")),
      function(out) c("bind-data", file.path(adppk, "pooled.adppk.csv"),
        "--adppk-request", file.path(adppk, "pooled.request.json"),
        "--report-output", file.path(out, "binding-report.json"),
        "--provenance-output", file.path(out, "import-report.json"),
        "--resolved-binding-output", file.path(out, "resolved.binding.json"),
        "--normalized-output", file.path(out, "normalized.csv")),
      files = c("binding-report.json", "import-report.json", "resolved.binding.json", "normalized.csv")),
    # The events of a virtual population from its declared request (issue #470).
    case("generate-events", "generate-events",
      function(out) mantra::mantra_generate_events(file.path(cli_fx, "virtual_population.request.json"),
        model = file.path(fx, "neural_covariate.model.json"),
        report_output = file.path(out, "population-report.json")),
      function(out) c("generate-events", file.path(cli_fx, "virtual_population.request.json"),
        "--model", file.path(fx, "neural_covariate.model.json"),
        "--report-output", file.path(out, "population-report.json")),
      files = "population-report.json"),
    case("validate-data", "validate-data",
      function(out) mantra::mantra_validate_data(file.path(fx, "one_compartment_oral.events.v1alpha1.json")),
      function(out) c("validate-data", file.path(fx, "one_compartment_oral.events.v1alpha1.json"))),
    # `mantra document` (issue #384): every leaf but the terminal-only `build`. An editing leaf
    # edits its own copy of a committed draft (`draft.json`), so the draft bytes are compared;
    # the keys that carry each side's own path (`draft`, `output`, and the repair commands in
    # `next` and `repair`) are volatile.
    case("document-schemas", "document schemas",
      function(out) mantra::mantra_document_schemas(role = "input"),
      function(out) c("document", "schemas", "--role", "input"),
      report = "stdout"),
    case("document-schemas-json", "document schemas",
      function(out) mantra::mantra_document_schemas(consumer = "vpc:request", format = "json"),
      function(out) c("document", "schemas", "--consumer", "vpc:request", "--format", "json"),
      report = "stdout"),
    case("document-show", "document show",
      function(out) mantra::mantra_document_show(schema = "vpc-request", at = "/binning"),
      function(out) c("document", "show", "--schema", "vpc-request", "--at", "/binning"),
      report = "stdout"),
    case("document-show-file", "document show",
      function(out) mantra::mantra_document_show(file = vpc_binless, format = "json"),
      function(out) c("document", "show", "--file", vpc_binless, "--format", "json"),
      report = "stdout"),
    case("document-check", "document check",
      function(out) mantra::mantra_document_check(file.path(fx, "one_compartment_oral.binding.json"),
        context = c(data = file.path(fx, "one_compartment_oral.csv"))),
      function(out) c("document", "check", "--file", file.path(fx, "one_compartment_oral.binding.json"),
        "--context", paste0("data=", file.path(fx, "one_compartment_oral.csv")))),
    case("document-new", "document new",
      function(out) mantra::mantra_document_new("vpc-request", file.path(out, "draft.json")),
      function(out) c("document", "new", "--schema", "vpc-request", "--draft", file.path(out, "draft.json")),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-open", "document open",
      function(out) mantra::mantra_document_open(vpc_binless, file.path(out, "draft.json")),
      function(out) c("document", "open", "--file", vpc_binless, "--draft", file.path(out, "draft.json")),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-set", "document set",
      function(out) mantra::mantra_document_set(draft_copy(out), "/interval", number = 0.9),
      function(out) c("document", "set", draft_copy(out), "/interval", "--number", "0.9"),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-set-string", "document set",
      function(out) mantra::mantra_document_set(draft_copy(out), "/design_assumptions", string = "007"),
      function(out) c("document", "set", draft_copy(out), "/design_assumptions", "--string", "007"),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-unset", "document unset",
      function(out) mantra::mantra_document_unset(draft_copy(out), "/simulated_lloq"),
      function(out) c("document", "unset", draft_copy(out), "/simulated_lloq"),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-choose", "document choose",
      function(out) mantra::mantra_document_choose(draft_copy(out), "/binning", "equal_count",
        discard = TRUE),
      function(out) c("document", "choose", draft_copy(out), "/binning", "equal_count", "--discard"),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-insert", "document insert",
      function(out) mantra::mantra_document_insert(draft_copy(out), "/quantiles/-", number = 0.25),
      function(out) c("document", "insert", draft_copy(out), "/quantiles/-", "--number", "0.25"),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-remove", "document remove",
      function(out) mantra::mantra_document_remove(draft_copy(out), "/quantiles/0"),
      function(out) c("document", "remove", draft_copy(out), "/quantiles/0"),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-move", "document move",
      function(out) mantra::mantra_document_move(draft_copy(out), "/quantiles/0", "/quantiles/1"),
      function(out) c("document", "move", draft_copy(out), "/quantiles/0", "/quantiles/1"),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-import", "document import",
      function(out) mantra::mantra_document_import(draft_copy(out), "/correction",
        json = file.path(parity, "document-correction.json")),
      function(out) c("document", "import", draft_copy(out), "/correction",
        "--json", file.path(parity, "document-correction.json")),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-apply", "document apply",
      function(out) mantra::mantra_document_apply(draft_copy(out, "document-vpc-complete.draft.json"),
        ops = file.path(parity, "document.ops.json")),
      function(out) c("document", "apply", draft_copy(out, "document-vpc-complete.draft.json"),
        "--ops", file.path(parity, "document.ops.json")),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-status", "document status",
      function(out) mantra::mantra_document_status(draft_copy(out, "document-vpc-complete.draft.json")),
      function(out) c("document", "status", draft_copy(out, "document-vpc-complete.draft.json")),
      report = "stdout", volatile = document_paths),
    case("document-prompt", "document prompt",
      function(out) mantra::mantra_document_prompt(draft_copy(out), answer = "kernel_quantile"),
      function(out) c("document", "prompt", draft_copy(out), "--answer", "kernel_quantile"),
      report = "stdout", files = "draft.json", volatile = document_paths),
    case("document-export", "document export",
      function(out) mantra::mantra_document_export(draft_copy(out, "document-vpc-complete.draft.json"),
        file.path(out, "request.json")),
      function(out) c("document", "export", draft_copy(out, "document-vpc-complete.draft.json"),
        "--output", file.path(out, "request.json")),
      report = "stdout", files = "request.json", volatile = document_paths),
    case("document-migrate", "document migrate",
      function(out) mantra::mantra_document_migrate(legacy_plot, file.path(out, "figure.json")),
      function(out) c("document", "migrate", "--file", legacy_plot, "--output", file.path(out, "figure.json")),
      report = "stdout", files = "figure.json", volatile = document_paths),
    # `mantra model` (issue #59): every editing leaf edits a committed fixture into `edited.json`
    # (`--output`, so the fixture stays), its report on stdout; the keys that carry each side's
    # own paths (`model`, `output`) are volatile.
    case("model-new", "model new",
      function(out) mantra::mantra_model_new(file.path(out, "new.json"), template = "one_compartment_oral"),
      function(out) c("model", "new", file.path(out, "new.json"), "--template", "one_compartment_oral"),
      report = "stdout", files = "new.json", volatile = model_paths),
    case("model-show", "model show",
      function(out) mantra::mantra_model_show(oral_model),
      function(out) c("model", "show", oral_model),
      report = "stdout"),
    case("model-show-json", "model show",
      function(out) mantra::mantra_model_show(oral_model, format = "json"),
      function(out) c("model", "show", oral_model, "--format", "json"),
      report = "stdout"),
    case("model-check", "model check",
      function(out) mantra::mantra_model_check(oral_model),
      function(out) c("model", "check", oral_model),
      report = "stdout", volatile = "^model$"),
    case("model-kinds", "model kinds",
      function(out) mantra::mantra_model_kinds(),
      function(out) c("model", "kinds"),
      report = "stdout"),
    case("model-templates", "model templates",
      function(out) mantra::mantra_model_templates(),
      function(out) c("model", "templates"),
      report = "stdout"),
    case("model-apply", "model apply",
      function(out) mantra::mantra_model_apply(oral_model,
        operations = '{"kind": "set_initial", "parameter": "CL", "value": 5.0}',
        output = file.path(out, "edited.json")),
      function(out) c("model", "apply", oral_model,
        "--op", '{"kind": "set_initial", "parameter": "CL", "value": 5.0}',
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    # Issue #447: one checked network edit, the first of the committed replay script's.
    case("model-apply-network", "model apply-network",
      function(out) mantra::mantra_model_apply_network(oral_model,
        request = "validation/r_cli_parity/fixtures/network.edit.json", output = file.path(out, "edited.json")),
      function(out) c("model", "apply-network", oral_model,
        "--request", "validation/r_cli_parity/fixtures/network.edit.json", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-patch", "model patch",
      function(out) mantra::mantra_model_patch(oral_model,
        patch = '[{"op": "replace", "path": "/scientific_model/parameters/0/value", "value": 5.0}]',
        output = file.path(out, "edited.json")),
      function(out) c("model", "patch", oral_model,
        "--patch", '[{"op": "replace", "path": "/scientific_model/parameters/0/value", "value": 5.0}]',
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-parameter", "model add-parameter",
      function(out) mantra::mantra_model_add_parameter(oral_model, "F", 0.9, unit = "1",
        domain = "bounded:0,1", output = file.path(out, "edited.json")),
      function(out) c("model", "add-parameter", oral_model, "F", "0.9", "--unit", "1",
        "--domain", "bounded:0,1", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-parameter", "model set-parameter",
      function(out) mantra::mantra_model_set_parameter(oral_model, "CL", value = 5,
        output = file.path(out, "edited.json")),
      function(out) c("model", "set-parameter", oral_model, "CL", "--value", "5",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-parameter", "model remove-parameter",
      function(out) mantra::mantra_model_remove_parameter(oral_model, "SIGMA_PROP",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-parameter", oral_model, "SIGMA_PROP",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-effect", "model add-effect",
      function(out) mantra::mantra_model_add_effect(oral_model, "ETA_F", block = "IIV",
        variance = 0.04, output = file.path(out, "edited.json")),
      function(out) c("model", "add-effect", oral_model, "ETA_F", "--block", "IIV",
        "--variance", "0.04", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-effect", "model remove-effect",
      function(out) mantra::mantra_model_remove_effect(oral_model, "ETA_KA",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-effect", oral_model, "ETA_KA",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-covariance", "model set-covariance",
      function(out) mantra::mantra_model_set_covariance(oral_model, "ETA_CL", "ETA_V", 0.02,
        output = file.path(out, "edited.json")),
      function(out) c("model", "set-covariance", oral_model, "ETA_CL", "ETA_V", "0.02",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    # Issue #336: the status, `explain`, the review, the macros and the leaves for operations
    # that had none.
    case("model-status", "model status",
      function(out) mantra::mantra_model_status(oral_model),
      function(out) c("model", "status", oral_model),
      report = "stdout", volatile = "^model$"),
    case("model-explain", "model explain",
      function(out) mantra::mantra_model_explain("likelihood", "combined_normal"),
      function(out) c("model", "explain", "likelihood", "combined_normal"),
      report = "stdout"),
    case("model-explain-listing", "model explain",
      function(out) mantra::mantra_model_explain("component"),
      function(out) c("model", "explain", "component"),
      report = "stdout"),
    case("model-review", "model review",
      function(out) mantra::mantra_model_review(oral_model),
      function(out) c("model", "review", oral_model),
      report = "stdout"),
    case("model-coordinates", "model coordinates",
      function(out) mantra::mantra_model_coordinates(oral_model),
      function(out) c("model", "coordinates", oral_model),
      report = "stdout"),
    case("model-add-structural", "model add-structural",
      function(out) mantra::mantra_model_add_structural(oral_model, "Q", 2, unit = "L/h",
        individual = "Q_i", mapping = "exponential", effect = "ETA_Q", block = "IIV", sd = 0.3,
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-structural", oral_model, "Q", "2", "--unit", "L/h",
        "--individual", "Q_i", "--mapping", "exponential", "--effect", "ETA_Q", "--block", "IIV",
        "--sd", "0.3", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-correlation", "model set-covariance",
      function(out) mantra::mantra_model_set_covariance(oral_model, "ETA_CL", "ETA_KA",
        correlation = 0.25, output = file.path(out, "edited.json")),
      function(out) c("model", "set-covariance", oral_model, "ETA_CL", "ETA_KA",
        "--correlation", "0.25", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-residual-error", "model set-residual-error",
      function(out) mantra::mantra_model_set_residual_error(oral_model, "DV",
        likelihood = "additive_normal", new_residuals = "sigma_add=S_NEW=0.2:mg/L",
        output = file.path(out, "edited.json")),
      function(out) c("model", "set-residual-error", oral_model, "DV",
        "--likelihood", "additive_normal", "--new-residual", "sigma_add=S_NEW=0.2:mg/L",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-covariate-effect", "model add-covariate-effect",
      function(out) mantra::mantra_model_add_covariate_effect(oral_model, "CL_i", "WT",
        form = "power", reference = 70, coefficient = "THETA_WT=0.75:1:real",
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-covariate-effect", oral_model, "CL_i", "WT",
        "--form", "power", "--reference", "70", "--coefficient", "THETA_WT=0.75:1:real",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-covariate-term", "model add-covariate-term",
      function(out) mantra::mantra_model_add_covariate_term(oral_model, "CL_i", "WT",
        term = "linear", entry = "multiplicative", chart = "log", reference = 70,
        coefficients = "BETA_WT=0.75:1", output = file.path(out, "edited.json")),
      function(out) c("model", "add-covariate-term", oral_model, "CL_i", "WT",
        "--term", "linear", "--entry", "multiplicative", "--chart", "log", "--reference", "70",
        "--coefficient", "BETA_WT=0.75:1", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-individual", "model add-individual",
      function(out) mantra::mantra_model_add_individual(oral_model, "K_i", unit = "1/h",
        expression = "CL_i / V_i", output = file.path(out, "edited.json")),
      function(out) c("model", "add-individual", oral_model, "K_i", "--unit", "1/h",
        "--expression", "CL_i / V_i", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-expression", "model set-expression",
      function(out) mantra::mantra_model_set_expression(oral_model, "CL_i",
        expression = "CL * exp(ETA_CL) * 2.0", output = file.path(out, "edited.json")),
      function(out) c("model", "set-expression", oral_model, "CL_i",
        "--expression", "CL * exp(ETA_CL) * 2.0", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-individual", "model remove-individual",
      function(out) mantra::mantra_model_remove_individual(oral_model, "Ka_i",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-individual", oral_model, "Ka_i",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-component", "model add-component",
      function(out) mantra::mantra_model_add_component(oral_model, "one_compartment_linear", "PK",
        settings = c(clearance = "CL_i", volume = "V_i", administration = "iv_bolus"),
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-component", oral_model, "one_compartment_linear", "PK",
        "--set", "clearance=CL_i", "--set", "volume=V_i", "--set", "administration=iv_bolus",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-endpoint", "model add-endpoint",
      function(out) mantra::mantra_model_add_endpoint(oral_model, "DV2", component = "PK",
        prediction = "central_concentration", likelihood = "additive_normal",
        residuals = c(sigma_add = "SIGMA_NEW"), output = file.path(out, "edited.json")),
      function(out) c("model", "add-endpoint", oral_model, "DV2", "--component", "PK",
        "--prediction", "central_concentration", "--likelihood", "additive_normal",
        "--residual", "sigma_add=SIGMA_NEW", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-hidden-chain", "model add-hidden-chain",
      function(out) mantra::mantra_model_add_hidden_chain(oral_model, chain = chain_text,
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-hidden-chain", oral_model, "--chain", chain_text,
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-hidden-chain", "model remove-hidden-chain",
      function(out) mantra::mantra_model_remove_hidden_chain(chain_model(out), "DISEASE",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-hidden-chain", chain_model(out), "DISEASE",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    # Declared reactions (issue #329): edits of the reversible reaction fixture.
    case("model-add-reaction", "model add-reaction",
      function(out) mantra::mantra_model_add_reaction(reaction_model,
        reaction = "{id = degradation, stoichiometry = {B = -1}, rate = mass_action(forward = KR)}",
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-reaction", reaction_model,
        "--reaction", "{id = degradation, stoichiometry = {B = -1}, rate = mass_action(forward = KR)}",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-reaction", "model remove-reaction",
      function(out) mantra::mantra_model_remove_reaction(reaction_model, "conversion",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-reaction", reaction_model, "conversion",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-derive-derivatives", "model derive-derivatives",
      function(out) mantra::mantra_model_derive_derivatives(reaction_model,
        output = file.path(out, "edited.json")),
      function(out) c("model", "derive-derivatives", reaction_model,
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-model-event", "model add-model-event",
      function(out) mantra::mantra_model_add_model_event(oral_model, rule = rule_text,
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-model-event", oral_model, "--rule", rule_text,
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-model-event", "model remove-model-event",
      function(out) mantra::mantra_model_remove_model_event(rule_model(out), "EXTRA",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-model-event", rule_model(out), "EXTRA",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-model-event-register", "model add-model-event-register",
      function(out) mantra::mantra_model_add_model_event_register(oral_model, "DOSES",
        initial = 0, output = file.path(out, "edited.json")),
      function(out) c("model", "add-model-event-register", oral_model, "DOSES",
        "--initial", "0", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-model-event-register", "model remove-model-event-register",
      function(out) mantra::mantra_model_remove_model_event_register(register_model(out), "DOSES",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-model-event-register", register_model(out), "DOSES",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-trajectory", "model add-trajectory",
      function(out) mantra::mantra_model_add_trajectory(trajectory_pk, "BW", "BW_i", unit = "kg",
        form = "emax", clock = "time(h)",
        parameters = c("BW0=3.2:kg", "BWMAX=1.2:kg", "T50=300:h", "HILL=1.5:1"),
        error = "SIGMA_BW=0.1:kg", window = "0,672", random_effects = "BW0=ETA_BW0:0.01",
        structural = "BWCL,BWV", replace_covariate_reads = TRUE,
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-trajectory", trajectory_pk, "BW", "BW_i", "--unit", "kg",
        "--form", "emax", "--clock", "time(h)", "--parameter", "BW0=3.2:kg",
        "--parameter", "BWMAX=1.2:kg", "--parameter", "T50=300:h", "--parameter", "HILL=1.5:1",
        "--error", "SIGMA_BW=0.1:kg", "--window", "0,672", "--random-effect", "BW0=ETA_BW0:0.01",
        "--structural", "BWCL,BWV", "--replace-covariate-reads",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-relate", "model relate",
      function(out) mantra::mantra_model_relate(oral_model, "KA_FACTOR", "factor",
        dependent = "ETA_KA", source = "ETA_CL", block = "IIV", auxiliary = "OMEGA_KA_SCALE",
        form = "variance", output = file.path(out, "edited.json")),
      function(out) c("model", "relate", oral_model, "KA_FACTOR", "factor",
        "--dependent", "ETA_KA", "--source", "ETA_CL", "--block", "IIV",
        "--auxiliary", "OMEGA_KA_SCALE", "--form", "variance",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-relation", "model remove-relation",
      function(out) mantra::mantra_model_remove_relation(related_model(out), "KA_FACTOR",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-relation", related_model(out), "KA_FACTOR",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-mixture", "model add-mixture",
      function(out) mantra::mantra_model_add_mixture(oral_model, "COHORT",
        classes = c("SLOW", "FAST"), weights = c(0.5, 0.5), split = "CL=2,6",
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-mixture", oral_model, "COHORT", "--class", "SLOW",
        "--class", "FAST", "--weights", "0.5,0.5", "--split", "CL=2,6",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-network", "model add-network",
      function(out) mantra::mantra_model_add_network(oral_model, "EFF",
        inputs = c("VOL:L:20:5", "ETA:1:0:1"), hidden = c("3:tanh", "2:softplus"),
        outputs = "EFFECT:1:positive", seed = 17,
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-network", oral_model, "EFF", "--input", "VOL:L:20:5",
        "--input", "ETA:1:0:1", "--hidden", "3:tanh", "--hidden", "2:softplus",
        "--network-output", "EFFECT:1:positive", "--seed", "17",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-mixture", "model remove-mixture",
      function(out) mantra::mantra_model_remove_mixture(
        "validation/population_mixture/fixtures/two_class_recovery.model.json", keep = "SLOW",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-mixture",
        "validation/population_mixture/fixtures/two_class_recovery.model.json", "--keep", "SLOW",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-endpoint", "model remove-endpoint",
      function(out) mantra::mantra_model_remove_endpoint(oral_model, "DV",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-endpoint", oral_model, "DV",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-dose-value", "model set-dose-value",
      function(out) mantra::mantra_model_set_dose_value(oral_model, "bioavailability",
        source = "individual:Ka_i", output = file.path(out, "edited.json")),
      function(out) c("model", "set-dose-value", oral_model, "bioavailability",
        "--source", "individual:Ka_i", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    # Issue #396: the declaration leaves. A removal starts from the R package's own addition,
    # written into the case's directory, as remove-relation does.
    case("model-add-output", "model add-output",
      function(out) mantra::mantra_model_add_output(oral_model, "CONC",
        expression = "central / V_i", unit = "mg/L", output = file.path(out, "edited.json")),
      function(out) c("model", "add-output", oral_model, "CONC", "--expression", "central / V_i",
        "--unit", "mg/L", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-output", "model remove-output",
      function(out) mantra::mantra_model_remove_output(output_model(out), "CONC",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-output", output_model(out), "CONC",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-input", "model add-input",
      function(out) mantra::mantra_model_add_input(oral_model, "WT_IN", covariate = "WT",
        unit = "kg", output = file.path(out, "edited.json")),
      function(out) c("model", "add-input", oral_model, "WT_IN", "--covariate", "WT",
        "--unit", "kg", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-input", "model remove-input",
      function(out) mantra::mantra_model_remove_input(input_model(out), "WT_IN",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-input", input_model(out), "WT_IN",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-block-structure", "model set-block-structure",
      function(out) mantra::mantra_model_set_block_structure(oral_model, "IIV",
        groups = c("ETA_CL,ETA_V", "ETA_KA"), output = file.path(out, "edited.json")),
      function(out) c("model", "set-block-structure", oral_model, "IIV",
        "--group", "ETA_CL,ETA_V", "--group", "ETA_KA", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-imputation", "model set-imputation",
      function(out) mantra::mantra_model_set_imputation(oral_model, "WT", "smooth:log",
        output = file.path(out, "edited.json")),
      function(out) c("model", "set-imputation", oral_model, "WT", "smooth:log",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-set-level", "model set-level",
      function(out) mantra::mantra_model_set_level(iov_model, "IOV", "occasion",
        trigger = "dose:every_nth=2", sharing = "independent",
        before_first_boundary = "own_occasion", output = file.path(out, "edited.json")),
      function(out) c("model", "set-level", iov_model, "IOV", "occasion",
        "--trigger", "dose:every_nth=2", "--sharing", "independent",
        "--before-first-boundary", "own_occasion", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-occasion-effect", "model add-occasion-effect",
      function(out) mantra::mantra_model_add_occasion_effect(oral_model, "KAPPA_CL", "CL_i",
        block = "IOV", variance = 0.04, trigger = "dose", sharing = "independent",
        before_first_boundary = "reject", output = file.path(out, "edited.json")),
      function(out) c("model", "add-occasion-effect", oral_model, "KAPPA_CL", "CL_i",
        "--block", "IOV", "--variance", "0.04", "--trigger", "dose", "--sharing", "independent",
        "--before-first-boundary", "reject", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-add-iov-lumped", "model add-iov-lumped",
      function(out) mantra::mantra_model_add_iov_lumped(oral_model, "CL_IOV", "CL_i",
        block = "IIV", variance = 0.04, max_groups = 3L, trigger = "dose",
        sharing = "independent", before_first_boundary = "reject",
        output = file.path(out, "edited.json")),
      function(out) c("model", "add-iov-lumped", oral_model, "CL_IOV", "CL_i",
        "--block", "IIV", "--variance", "0.04", "--max-groups", "3", "--trigger", "dose",
        "--sharing", "independent", "--before-first-boundary", "reject",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-rename", "model rename",
      function(out) mantra::mantra_model_rename(oral_model, "CL", "CLR", class = "parameter",
        output = file.path(out, "edited.json")),
      function(out) c("model", "rename", oral_model, "--class", "parameter", "CL", "CLR",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-expand", "model expand",
      function(out) mantra::mantra_model_expand(macro_source, output = file.path(out, "expanded.json")),
      function(out) c("model", "expand", macro_source, "--output", file.path(out, "expanded.json")),
      report = "stdout", files = "expanded.json"),
    case("inspect-model", "inspect-model",
      function(out) mantra::mantra_inspect_model(file.path(fx, "mammillary_three_compartment.model.json")),
      function(out) c("inspect-model", file.path(fx, "mammillary_three_compartment.model.json"))),
    case("compose", "compose",
      function(out) mantra::mantra_compose(file.path(composition, "pkpd_effect_emax.composition.json"),
        children = children, output = file.path(out, "flattened.json"),
        record = file.path(out, "record.json")),
      function(out) c("compose", file.path(composition, "pkpd_effect_emax.composition.json"),
        child_flags, "--output", file.path(out, "flattened.json"),
        "--record", file.path(out, "record.json")),
      report = "flattened.json", files = "record.json"),
    case("compose-stage", "compose-stage",
      function(out) mantra::mantra_compose_stage(file.path(parity, "simultaneous.stage-request.json"),
        composition = file.path(composition, "pkpd_effect_emax.composition.json"),
        children = children, events = file.path(composition, "pkpd_effect_emax.events.json"),
        out_dir = file.path(out, "stage")),
      function(out) c("compose-stage", file.path(parity, "simultaneous.stage-request.json"),
        "--composition", file.path(composition, "pkpd_effect_emax.composition.json"),
        child_flags, "--events", file.path(composition, "pkpd_effect_emax.events.json"),
        "--out-dir", file.path(out, "stage")),
      report = "stage/stage.json", files = c("stage/model.json", "stage/events.json")),
    case("compose-rebind-events", "compose-rebind-events",
      function(out) mantra::mantra_compose_rebind_events(
        file.path(composition, "pkpd_effect_emax.events.json"),
        model = "validation/model_composition/flattened/pkpd_effect_emax.model.json"),
      function(out) c("compose-rebind-events", file.path(composition, "pkpd_effect_emax.events.json"),
        "--model", "validation/model_composition/flattened/pkpd_effect_emax.model.json")),
    case("lower-model", "lower-model",
      function(out) mantra::mantra_lower_model(oral_model, record = file.path(out, "record.json")),
      function(out) c("lower-model", oral_model, "--record", file.path(out, "record.json")),
      files = "record.json"),
    case("units", "units",
      function(out) mantra::mantra_units("mg/L", to = "ug/mL"),
      function(out) c("units", "mg/L", "--to", "ug/mL"),
      report = "stdout"),
    case("inspect-occasions", "inspect-occasions",
      function(out) mantra::mantra_inspect_occasions(iov_model, iov_events),
      function(out) c("inspect-occasions", iov_model, iov_events)),
    case("inspect-segmentation", "inspect-segmentation",
      function(out) mantra::mantra_inspect_segmentation(
        "fixtures/one_compartment_oral_segmented_iov.model.json", iov_events,
        segmentation_request = "fixtures/one_compartment_oral_segmented_iov.segmentation-request.json",
        top = 3),
      function(out) c("inspect-segmentation",
        "fixtures/one_compartment_oral_segmented_iov.model.json", iov_events,
        "--segmentation-request",
        "fixtures/one_compartment_oral_segmented_iov.segmentation-request.json", "--top", "3")),
    case("inspect-segmentation (ordered time)", "inspect-segmentation",
      function(out) mantra::mantra_inspect_segmentation(
        "validation/segmented_iov/fixtures/michaelis_menten.model.json",
        "validation/segmented_iov/fixtures/michaelis_menten.events.json",
        ordered_time = "validation/segmented_iov/fixtures/michaelis_menten.ordered-time.json"),
      function(out) c("inspect-segmentation",
        "validation/segmented_iov/fixtures/michaelis_menten.model.json",
        "validation/segmented_iov/fixtures/michaelis_menten.events.json",
        "--ordered-time", "validation/segmented_iov/fixtures/michaelis_menten.ordered-time.json")),
    case("imm", "imm",
      function(out) mantra::mantra_imm(
        "validation/segmented_iov/fixtures/imm.model.json",
        "validation/segmented_iov/fixtures/imm.events.json",
        imm_request = "validation/segmented_iov/fixtures/imm.imm-request.json",
        support_distribution = "validation/segmented_iov/fixtures/imm.support-stage.json"),
      function(out) c("imm", "validation/segmented_iov/fixtures/imm.model.json",
        "validation/segmented_iov/fixtures/imm.events.json",
        "--imm-request", "validation/segmented_iov/fixtures/imm.imm-request.json",
        "--support-distribution", "validation/segmented_iov/fixtures/imm.support-stage.json")),
    case("model-events", "model-events",
      function(out) mantra::mantra_model_events(
        "validation/model_events/fixtures/rescue.model.json",
        "validation/model_events/fixtures/rescue.events.json"),
      function(out) c("model-events", "validation/model_events/fixtures/rescue.model.json",
        "validation/model_events/fixtures/rescue.events.json")),
    case("simulate (eta-zero template)", "simulate",
      function(out) mantra::mantra_simulate(oral_model, oral_events),
      function(out) c("simulate", oral_model, oral_events)),
    case("simulate (stochastic)", "simulate",
      function(out) mantra::mantra_simulate(oral_model, oral_events,
        replicates = 10, seed = 20260901, with_variability = TRUE),
      function(out) c("simulate", oral_model, oral_events,
        "--replicates", "10", "--seed", "20260901", "--with-variability")),
    case("simulate (FREM experiment)", "simulate",
      function(out) mantra::mantra_simulate("fixtures/frem/one_compartment_oral_frem.model.json",
        "fixtures/frem/one_compartment_oral_frem.events.json",
        replicates = 2, seed = 20260901, with_variability = TRUE, experiment = "joint"),
      function(out) c("simulate", "fixtures/frem/one_compartment_oral_frem.model.json",
        "fixtures/frem/one_compartment_oral_frem.events.json",
        "--replicates", "2", "--seed", "20260901", "--with-variability", "--experiment", "joint")),
    case("simulate (parameter uncertainty)", "simulate",
      function(out) mantra::mantra_simulate(file.path(uncertainty, "fixtures", "positive_initial.model.json"),
        oral_events, replicates = 20, seed = 20260901,
        parameter_uncertainty_report = mantra::mantra_read_result(
          "validation/simulation/reports/parameter_uncertainty_source.json"),
        bundle = file.path(out, "bundle")),
      function(out) c("simulate", file.path(uncertainty, "fixtures", "positive_initial.model.json"),
        oral_events, "--replicates", "20", "--seed", "20260901",
        "--parameter-uncertainty-report", "validation/simulation/reports/parameter_uncertainty_source.json",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("screen-models (dry run)", "screen-models",
      function(out) mantra::mantra_screen_models(simple_model, simple_events,
        request = "fixtures/screening/simple_small.screening-request.json", dry_run = TRUE),
      function(out) c("screen-models", simple_model, simple_events,
        "--request", "fixtures/screening/simple_small.screening-request.json", "--dry-run")),
    case("screen-models", "screen-models",
      function(out) mantra::mantra_screen_models(simple_model, simple_events,
        request = "fixtures/screening/simple_small.screening-request.json", threads = 2,
        bundle = file.path(out, "bundle")),
      function(out) c("screen-models", simple_model, simple_events,
        "--request", "fixtures/screening/simple_small.screening-request.json", "--threads", "2",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("screen-covariates", "screen-covariates",
      function(out) mantra::mantra_screen_covariates(
        "validation/covariates/fixtures/initial_naive.model.json",
        "validation/covariates/fixtures/population.events.json",
        fit_result = "validation/covariates/reports/fit_naive.json",
        request = "fixtures/screening/wt_covariates.covariate-screening-request.json",
        bundle = file.path(out, "bundle")),
      function(out) c("screen-covariates", "validation/covariates/fixtures/initial_naive.model.json",
        "validation/covariates/fixtures/population.events.json",
        "--fit-result", "validation/covariates/reports/fit_naive.json",
        "--request", "fixtures/screening/wt_covariates.covariate-screening-request.json",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    # `mantra search-covariates` (issue #365): the conventional COSSAC on exact refits.
    case("search-covariates", "search-covariates",
      function(out) mantra::mantra_search_covariates(
        "validation/covariates/fixtures/initial_naive.model.json",
        "validation/covariates/fixtures/population.events.json",
        fit_result = "validation/covariates/reports/fit_naive.json",
        request = "fixtures/screening/wt_covariates.covariate-search-request.json"),
      function(out) c("search-covariates", "validation/covariates/fixtures/initial_naive.model.json",
        "validation/covariates/fixtures/population.events.json",
        "--fit-result", "validation/covariates/reports/fit_naive.json",
        "--request", "fixtures/screening/wt_covariates.covariate-search-request.json")),
    # `mantra postre` (issue #318): each leaf on the committed fit, bank and selection; the bank's
    # wall time is a machine field.
    case("postre-bank", "postre bank",
      function(out) mantra::mantra_postre_bank("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", request = "fixtures/postre/simple.request.json"),
      function(out) c("postre", "bank", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--request", "fixtures/postre/simple.request.json"),
      volatile = "^wall_seconds$"),
    case("postre-check", "postre check",
      function(out) mantra::mantra_postre_check("fixtures/postre/simple.bank.json"),
      function(out) c("postre", "check", "fixtures/postre/simple.bank.json")),
    case("postre-surface", "postre surface",
      function(out) mantra::mantra_postre_surface("fixtures/postre/simple.bank.json", request = "fixtures/postre/simple.request.json"),
      function(out) c("postre", "surface", "fixtures/postre/simple.bank.json", "--request", "fixtures/postre/simple.request.json")),
    case("postre-select", "postre select",
      function(out) mantra::mantra_postre_select("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", bank = "fixtures/postre/simple.bank.json", request = "fixtures/postre/simple.request.json"),
      function(out) c("postre", "select", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--bank", "fixtures/postre/simple.bank.json", "--request", "fixtures/postre/simple.request.json")),
    case("postre-stepwise", "postre stepwise",
      function(out) mantra::mantra_postre_stepwise("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", bank = "fixtures/postre/simple.bank.json", request = "fixtures/postre/simple.methods.request.json"),
      function(out) c("postre", "stepwise", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--bank", "fixtures/postre/simple.bank.json", "--request", "fixtures/postre/simple.methods.request.json")),
    case("postre-lasso", "postre lasso",
      function(out) mantra::mantra_postre_lasso("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", bank = "fixtures/postre/simple.bank.json", request = "fixtures/postre/simple.methods.request.json"),
      function(out) c("postre", "lasso", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--bank", "fixtures/postre/simple.bank.json", "--request", "fixtures/postre/simple.methods.request.json")),
    # The draw bank's leaves, on the committed draw bank.
    case("postre-search", "postre search",
      function(out) mantra::mantra_postre_search("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", bank = "fixtures/postre/simple.draws.bank.json", request = "fixtures/postre/simple.draws.request.json"),
      function(out) c("postre", "search", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--bank", "fixtures/postre/simple.draws.bank.json", "--request", "fixtures/postre/simple.draws.request.json")),
    case("postre-full-model", "postre full-model",
      function(out) mantra::mantra_postre_full_model("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", bank = "fixtures/postre/simple.draws.bank.json", request = "fixtures/postre/simple.draws.request.json"),
      function(out) c("postre", "full-model", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--bank", "fixtures/postre/simple.draws.bank.json", "--request", "fixtures/postre/simple.draws.request.json")),
    case("postre-frem", "postre frem",
      function(out) mantra::mantra_postre_frem("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", bank = "fixtures/postre/simple.draws.bank.json", request = "fixtures/postre/simple.draws.request.json"),
      function(out) c("postre", "frem", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--bank", "fixtures/postre/simple.draws.bank.json", "--request", "fixtures/postre/simple.draws.request.json")),
    case("postre-projpred", "postre projpred",
      function(out) mantra::mantra_postre_projpred("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", bank = "fixtures/postre/simple.draws.bank.json", request = "fixtures/postre/simple.draws.request.json"),
      function(out) c("postre", "projpred", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--bank", "fixtures/postre/simple.draws.bank.json", "--request", "fixtures/postre/simple.draws.request.json")),
    # Issue #379: a structure exported with no bank, a declared decision from a committed sample of
    # the exported package (`fixtures/postre/export_sample`, two short Gibbs chains under the
    # exported group-LASSO prior), and the held-out density at a fit and over that sample.
    case("postre-export", "postre export",
      function(out) mantra::mantra_postre_export("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", request = "fixtures/postre/export.request.json",
        output_model = file.path(out, "export.model.json"), output_prior = file.path(out, "export.prior.json")),
      function(out) c("postre", "export", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--request", "fixtures/postre/export.request.json",
        "--output-model", file.path(out, "export.model.json"), "--output-prior", file.path(out, "export.prior.json")),
      files = c("export.model.json", "export.prior.json")),
    case("postre-decide", "postre decide",
      function(out) mantra::mantra_postre_decide("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", request = "fixtures/postre/export.request.json",
        posterior_sample = "fixtures/postre/export_sample/stage-result.json", export = "fixtures/postre/export.record.json",
        exported_model = "fixtures/postre/export.model.json"),
      function(out) c("postre", "decide", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--request", "fixtures/postre/export.request.json",
        "--posterior-sample", "fixtures/postre/export_sample/stage-result.json", "--export", "fixtures/postre/export.record.json",
        "--exported-model", "fixtures/postre/export.model.json")),
    case("held-out-density-fit", "held-out-density",
      function(out) mantra::mantra_held_out_density("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        request = "fixtures/postre/held_out.request.json", fit_result = "fixtures/postre/simple.fit.json"),
      function(out) c("held-out-density", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--request", "fixtures/postre/held_out.request.json", "--fit-result", "fixtures/postre/simple.fit.json")),
    case("held-out-density-sample", "held-out-density",
      function(out) mantra::mantra_held_out_density("fixtures/postre/export.model.json", "fixtures/postre/simple_covariates.events.json",
        request = "fixtures/postre/held_out.request.json", posterior_sample = "fixtures/postre/export_sample/stage-result.json"),
      function(out) c("held-out-density", "fixtures/postre/export.model.json", "fixtures/postre/simple_covariates.events.json",
        "--request", "fixtures/postre/held_out.request.json", "--posterior-sample", "fixtures/postre/export_sample/stage-result.json")),
    # `mantra postre library` (issue #377): the slotted simple model, its fit and draw bank.
    case("postre-library", "postre library",
      function(out) mantra::mantra_postre_library("fixtures/postre/library.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/library.fit.json", bank = "fixtures/postre/library.bank.json", request = "fixtures/postre/library.request.json"),
      function(out) c("postre", "library", "fixtures/postre/library.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/library.fit.json", "--bank", "fixtures/postre/library.bank.json", "--request", "fixtures/postre/library.request.json")),
    # `mantra discriminate` (issue #238): each leaf on the nested pair at a supplied threshold.
    case("discriminate-check", "discriminate check",
      function(out) mantra::mantra_discriminate_check("validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json"),
      function(out) c("discriminate", "check", "validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json")),
    case("discriminate-apply", "discriminate apply",
      function(out) mantra::mantra_discriminate_apply("validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json"),
      function(out) c("discriminate", "apply", "validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json")),
    case("discriminate-study", "discriminate study",
      function(out) mantra::mantra_discriminate_study("validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json"),
      function(out) c("discriminate", "study", "validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json")),
    case("discriminate-mapped", "discriminate mapped",
      function(out) mantra::mantra_discriminate_mapped("validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json"),
      function(out) c("discriminate", "mapped", "validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json")),
    case("discriminate-parametric", "discriminate parametric",
      function(out) mantra::mantra_discriminate_parametric("validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json"),
      function(out) c("discriminate", "parametric", "validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json")),
    case("discriminate-geometry", "discriminate geometry",
      function(out) mantra::mantra_discriminate_geometry("validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json"),
      function(out) c("discriminate", "geometry", "validation/model_discrimination/fixtures/nested_restricted.model.json", "validation/model_discrimination/fixtures/nested_full.model.json",
        "validation/model_discrimination/fixtures/pk_weight.events.json", "validation/model_discrimination/fixtures/nested_accelerators_smoke.request.json")),
    # `mantra aggregate` (issue #207): the Emax fixture, one study of individual records beside arm means;
    # the fit moves one coordinate for one iteration.
    case("aggregate-check", "aggregate check",
      function(out) mantra::mantra_aggregate_check("validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        population = "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", request = "validation/aggregate_integration/fixtures/emax.aggregation-request.json"),
      function(out) c("aggregate", "check", "validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        "--population", "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", "--request", "validation/aggregate_integration/fixtures/emax.aggregation-request.json")),
    case("aggregate-moments", "aggregate moments",
      function(out) mantra::mantra_aggregate_moments("validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        population = "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", request = "validation/aggregate_integration/fixtures/emax.aggregation-request.json"),
      function(out) c("aggregate", "moments", "validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        "--population", "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", "--request", "validation/aggregate_integration/fixtures/emax.aggregation-request.json")),
    case("geometric-residuals", "geometric-residuals",
      function(out) mantra::mantra_geometric_residuals("validation/geometric_residuals/fixtures/oral_distance.model.json", "validation/basic/fixtures/simple_population.events.json",
        request = "validation/geometric_residuals/fixtures/model_geometry.request.json"),
      function(out) c("geometric-residuals", "validation/geometric_residuals/fixtures/oral_distance.model.json", "validation/basic/fixtures/simple_population.events.json",
        "validation/geometric_residuals/fixtures/model_geometry.request.json")),
    case("aggregate-evaluate", "aggregate evaluate",
      function(out) mantra::mantra_aggregate_evaluate("validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        population = "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", request = "validation/aggregate_integration/fixtures/emax.aggregation-request.json"),
      function(out) c("aggregate", "evaluate", "validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        "--population", "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", "--request", "validation/aggregate_integration/fixtures/emax.aggregation-request.json")),
    case("aggregate-fit", "aggregate fit",
      function(out) mantra::mantra_aggregate_fit("validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        population = "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", request = "validation/aggregate_integration/fixtures/emax_one_iteration.aggregation-request.json"),
      function(out) c("aggregate", "fit", "validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        "--population", "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", "--request", "validation/aggregate_integration/fixtures/emax_one_iteration.aggregation-request.json")),
    case("aggregate-simulate", "aggregate simulate",
      function(out) mantra::mantra_aggregate_simulate("validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        population = "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", request = "validation/aggregate_integration/fixtures/emax.aggregation-request.json", replicate = 3),
      function(out) c("aggregate", "simulate", "validation/aggregate_integration/fixtures/emax.model.json", "validation/aggregate_integration/fixtures/emax_mixed.events.json",
        "--population", "validation/aggregate_integration/fixtures/emax_mixed.population-description.json", "--request", "validation/aggregate_integration/fixtures/emax.aggregation-request.json", "--replicate", "3")),
    # `mantra qsp` (issue #329): the ligand-receptor-signal demonstrator compiled with its
    # measurements and likelihood request; both written files are compared.
    case("qsp-compile", "qsp compile",
      function(out) mantra::mantra_qsp_compile(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        measurements = file.path(qsp, "measurements.json"), request = file.path(qsp, "request.json"),
        out_dir = file.path(out, "compiled")),
      function(out) c("qsp", "compile", file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        "--measurements", file.path(qsp, "measurements.json"), "--request", file.path(qsp, "request.json"),
        "--out-dir", file.path(out, "compiled")),
      report = "compiled/compilation.json", files = "compiled/events.json"),
    # SBML exchange (issue #329): each writes its document at `--output` and its certificate, and
    # prints the certificate.
    case("exchange-sbml-import", "exchange sbml-import",
      function(out) mantra::mantra_exchange_sbml_import(sbml_decay, output = file.path(out, "model.json"),
        certificate = file.path(out, "certificate.json"), observe = "X"),
      function(out) c("exchange", "sbml-import", sbml_decay, "--output", file.path(out, "model.json"),
        "--certificate", file.path(out, "certificate.json"), "--observe", "X"),
      report = "stdout", files = c("model.json", "certificate.json")),
    case("exchange-sbml-export", "exchange sbml-export",
      function(out) mantra::mantra_exchange_sbml_export(reaction_model, output = file.path(out, "model.xml"),
        certificate = file.path(out, "certificate.json"), allow_lossy = TRUE),
      function(out) c("exchange", "sbml-export", reaction_model, "--output", file.path(out, "model.xml"),
        "--certificate", file.path(out, "certificate.json"), "--allow-lossy"),
      report = "stdout", files = c("model.xml", "certificate.json")),
    case("qsp-simulate", "qsp simulate",
      function(out) mantra::mantra_qsp_simulate(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        grid = 5, threads = 1),
      function(out) c("qsp", "simulate", file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        "--grid", "5", "--threads", "1")),
    case("qsp-fit", "qsp fit",
      function(out) mantra::mantra_qsp_fit(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        file.path(qsp, "measurements.json"), file.path(qsp, "request.json"), threads = 1),
      function(out) c("qsp", "fit", file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        file.path(qsp, "measurements.json"), file.path(qsp, "request.json"), "--threads", "1")),
    # A fitted view: each side writes the fit with the R wrapper first, then runs the view.
    case("qsp-simulate-fit", "qsp simulate",
      function(out) {
        mantra::mantra_qsp_fit(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
          file.path(qsp, "measurements.json"), file.path(qsp, "request.json"), threads = 1,
          output = file.path(out, "fit.json"))
        mantra::mantra_qsp_simulate(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
          fit = file.path(out, "fit.json"), measurements = file.path(qsp, "measurements.json"),
          request = file.path(qsp, "request.json"), band_level = 0.9, band_draws = 100, threads = 1)
      },
      function(out) {
        mantra::mantra_qsp_fit(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
          file.path(qsp, "measurements.json"), file.path(qsp, "request.json"), threads = 1,
          output = file.path(out, "fit.json"))
        c("qsp", "simulate", file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
          "--fit", file.path(out, "fit.json"), "--measurements", file.path(qsp, "measurements.json"),
          "--request", file.path(qsp, "request.json"), "--band-level", "0.9", "--band-draws", "100",
          "--threads", "1")
      }),
    case("plot qsp-fit", "plot qsp-fit",
      function(out) {
        mantra::mantra_qsp_fit(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
          file.path(qsp, "measurements.json"), file.path(qsp, "request.json"), threads = 1,
          output = file.path(out, "fit.json"))
        mantra::mantra_qsp_simulate(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
          fit = file.path(out, "fit.json"), measurements = file.path(qsp, "measurements.json"),
          request = file.path(qsp, "request.json"), grid = 20, threads = 1,
          output = file.path(out, "view.json"))
        mantra::mantra_plot_qsp_fit(file.path(out, "view.json"))
      },
      function(out) {
        mantra::mantra_qsp_fit(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
          file.path(qsp, "measurements.json"), file.path(qsp, "request.json"), threads = 1,
          output = file.path(out, "fit.json"))
        mantra::mantra_qsp_simulate(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
          fit = file.path(out, "fit.json"), measurements = file.path(qsp, "measurements.json"),
          request = file.path(qsp, "request.json"), grid = 20, threads = 1,
          output = file.path(out, "view.json"))
        c("plot", "qsp-fit", file.path(out, "view.json"))
      }),
    case("qsp-profile", "qsp profile",
      function(out) mantra::mantra_qsp_profile(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        file.path(qsp, "measurements.json"), file.path(qsp, "request.json"), file.path(qsp, "slice-kon.json"),
        threads = 1),
      function(out) c("qsp", "profile", file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        file.path(qsp, "measurements.json"), file.path(qsp, "request.json"), file.path(qsp, "slice-kon.json"),
        "--threads", "1")),
    # Slices 3 to 5 of issue #329 and issue #445 (`validation/r_cli_parity/fixtures/qsp/`): the
    # closed binding's cohort, VPop, sensitivity, surrogate screen and ABC at parity's size, a
    # structural identifiability request, a state assignment, a PEtab v2 problem, the
    # demonstrator's COMBINE archive and the model reduction fixtures. Each written file is compared.
    case("qsp-cohort", "qsp cohort",
      function(out) mantra::mantra_qsp_cohort(binding, file.path(qspfx, "cohort.protocol.json"),
        file.path(qspfx, "cohort.request.json"), ledger = file.path(out, "ledger.ndjson"), threads = 1),
      function(out) c("qsp", "cohort", binding, file.path(qspfx, "cohort.protocol.json"),
        file.path(qspfx, "cohort.request.json"), "--ledger", file.path(out, "ledger.ndjson"), "--threads", "1"),
      files = "ledger.ndjson"),
    case("qsp-vpop", "qsp vpop",
      function(out) mantra::mantra_qsp_vpop(file.path(qspfx, "cohort.ledger.ndjson"), file.path(qspfx, "vpop.request.json")),
      function(out) c("qsp", "vpop", file.path(qspfx, "cohort.ledger.ndjson"), file.path(qspfx, "vpop.request.json"))),
    case("qsp-sensitivity", "qsp sensitivity",
      function(out) mantra::mantra_qsp_sensitivity(binding, file.path(qspfx, "cohort.protocol.json"),
        file.path(qspfx, "sensitivity.request.json"), experiment = "dosed", endpoint = "COMPLEX", time = 1.5,
        points = file.path(out, "points.ndjson"), threads = 1),
      function(out) c("qsp", "sensitivity", binding, file.path(qspfx, "cohort.protocol.json"),
        file.path(qspfx, "sensitivity.request.json"), "--experiment", "dosed", "--endpoint", "COMPLEX",
        "--time", "1.5", "--points", file.path(out, "points.ndjson"), "--threads", "1"),
      files = "points.ndjson"),
    case("qsp-surrogate-cohort", "qsp surrogate-cohort",
      function(out) mantra::mantra_qsp_surrogate_cohort(binding, file.path(qspfx, "sbi.protocol.json"),
        file.path(qspfx, "surrogate.request.json"), ledger = file.path(out, "ledger.ndjson"), threads = 1),
      function(out) c("qsp", "surrogate-cohort", binding, file.path(qspfx, "sbi.protocol.json"),
        file.path(qspfx, "surrogate.request.json"), "--ledger", file.path(out, "ledger.ndjson"), "--threads", "1"),
      files = "ledger.ndjson"),
    case("qsp-abc", "qsp abc",
      function(out) mantra::mantra_qsp_abc(binding, file.path(qspfx, "sbi.protocol.json"),
        file.path(qspfx, "abc.measurements.json"), file.path(qspfx, "abc.request.json"), threads = 1),
      function(out) c("qsp", "abc", binding, file.path(qspfx, "sbi.protocol.json"),
        file.path(qspfx, "abc.measurements.json"), file.path(qspfx, "abc.request.json"), "--threads", "1")),
    case("qsp-posterior", "qsp posterior",
      function(out) mantra::mantra_qsp_posterior(binding, file.path(qspfx, "two.protocol.json"),
        file.path(qspfx, "two.measurements.json"), file.path(qspfx, "posterior.request.json"),
        draws = file.path(out, "draws.ndjson"), threads = 1),
      function(out) c("qsp", "posterior", binding, file.path(qspfx, "two.protocol.json"),
        file.path(qspfx, "two.measurements.json"), file.path(qspfx, "posterior.request.json"),
        "--draws", file.path(out, "draws.ndjson"), "--threads", "1"),
      files = "draws.ndjson"),
    case("qsp-pareto", "qsp pareto",
      function(out) mantra::mantra_qsp_pareto(binding, file.path(qspfx, "two.protocol.json"),
        file.path(qspfx, "two.measurements.json"), file.path(qspfx, "pareto.request.json"), threads = 1),
      function(out) c("qsp", "pareto", binding, file.path(qspfx, "two.protocol.json"),
        file.path(qspfx, "two.measurements.json"), file.path(qspfx, "pareto.request.json"), "--threads", "1")),
    case("structural-identifiability", "structural-identifiability",
      function(out) mantra::mantra_structural_identifiability(binding, request = file.path(qspfx, "structural.request.json")),
      function(out) c("structural-identifiability", binding, "--request", file.path(qspfx, "structural.request.json"))),
    case("model-add-assignment", "model add-assignment",
      function(out) mantra::mantra_model_add_assignment(binding,
        assignment = "{id = wash, values = {L = literal(value = 0)}}", output = file.path(out, "edited.json")),
      function(out) c("model", "add-assignment", binding,
        "--assignment", "{id = wash, values = {L = literal(value = 0)}}", "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("model-remove-assignment", "model remove-assignment",
      function(out) mantra::mantra_model_remove_assignment(file.path(qspfx, "binding_wash.model.json"), "wash",
        output = file.path(out, "edited.json")),
      function(out) c("model", "remove-assignment", file.path(qspfx, "binding_wash.model.json"), "wash",
        "--output", file.path(out, "edited.json")),
      report = "stdout", files = "edited.json", volatile = model_paths),
    case("exchange-petab-import", "exchange petab-import",
      function(out) mantra::mantra_exchange_petab_import(file.path(qspfx, "petab", "problem.yaml"),
        output_dir = file.path(out, "imported"), allow_lossy = TRUE),
      function(out) c("exchange", "petab-import", file.path(qspfx, "petab", "problem.yaml"),
        "--output-dir", file.path(out, "imported"), "--allow-lossy"),
      report = "stdout", files = c("imported/model.json", "imported/protocol.json",
        "imported/measurements.json", "imported/request.json")),
    case("exchange-omex-export", "exchange omex-export",
      function(out) mantra::mantra_exchange_omex_export(file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        output = file.path(out, "archive.omex"), certificate = file.path(out, "certificate.json"), allow_lossy = TRUE),
      function(out) c("exchange", "omex-export", file.path(qsp, "model.json"), file.path(qsp, "protocol.json"),
        "--output", file.path(out, "archive.omex"), "--certificate", file.path(out, "certificate.json"), "--allow-lossy"),
      report = "stdout", files = c("archive.omex", "certificate.json")),
    case("reduce-trace", "reduce trace",
      function(out) mantra::mantra_reduce_trace(file.path(reduction, "sum_of_exponentials.model.json"),
        file.path(reduction, "sum_of_exponentials.protocol.json"), file.path(reduction, "sum_of_exponentials.request.json"),
        threads = 1),
      function(out) c("reduce", "trace", file.path(reduction, "sum_of_exponentials.model.json"),
        file.path(reduction, "sum_of_exponentials.protocol.json"), file.path(reduction, "sum_of_exponentials.request.json"),
        "--threads", "1")),
    # The committed trace of the same fixtures and a declaration anchored to its digest.
    case("reduce-limit", "reduce limit",
      function(out) mantra::mantra_reduce_limit(file.path(reduction, "sum_of_exponentials.model.json"),
        file.path(reduction, "sum_of_exponentials.protocol.json"), file.path(reduction, "sum_of_exponentials.request.json"),
        file.path(qspfx, "sumexp.trace.json"), file.path(qspfx, "sumexp.limit.json"),
        child = file.path(out, "child.json"), threads = 1),
      function(out) c("reduce", "limit", file.path(reduction, "sum_of_exponentials.model.json"),
        file.path(reduction, "sum_of_exponentials.protocol.json"), file.path(reduction, "sum_of_exponentials.request.json"),
        file.path(qspfx, "sumexp.trace.json"), file.path(qspfx, "sumexp.limit.json"),
        "--child", file.path(out, "child.json"), "--threads", "1"),
      files = "child.json"),
    # Issue #342 (`fixtures/pbpk/`): the PBPK compiler, audit, trial, population, calibration and
    # credibility leaves on the IV demo and the DDI demo; the population ledger and the certificate
    # are compared as files.
    case("pbpk-compile", "pbpk compile",
      function(out) mantra::mantra_pbpk_compile(file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_iv.model.json"),
        compound = file.path(pbpk, "demo_iv.compound.json"), certificate = file.path(out, "certificate.json")),
      function(out) c("pbpk", "compile", file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_iv.model.json"),
        "--compound", file.path(pbpk, "demo_iv.compound.json"), "--certificate", file.path(out, "certificate.json")),
      files = "certificate.json"),
    case("pbpk-audit", "pbpk audit",
      function(out) mantra::mantra_pbpk_audit(file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_iv.model.json"),
        compound = file.path(pbpk, "demo_iv.compound.json"), protocol = file.path(pbpk, "demo_iv.protocol.json"), threads = 1),
      function(out) c("pbpk", "audit", file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_iv.model.json"),
        "--compound", file.path(pbpk, "demo_iv.compound.json"), "--protocol", file.path(pbpk, "demo_iv.protocol.json"), "--threads", "1")),
    case("pbpk-trial", "pbpk trial",
      function(out) mantra::mantra_pbpk_trial(file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_ddi.model.json"),
        file.path(pbpk, "demo_ddi.protocol.json"),
        compound = c(file.path(pbpk, "demo_oral.compound.json"), file.path(pbpk, "demo_inhibitor.compound.json")), threads = 1),
      function(out) c("pbpk", "trial", file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_ddi.model.json"),
        file.path(pbpk, "demo_ddi.protocol.json"),
        "--compound", file.path(pbpk, "demo_oral.compound.json"), "--compound", file.path(pbpk, "demo_inhibitor.compound.json"), "--threads", "1")),
    case("pbpk-population", "pbpk population",
      function(out) mantra::mantra_pbpk_population(file.path(pbpk, "adult_whole_body.system.json"), file.path(pbpk, "demo_oral.model.json"),
        file.path(pbpk, "demo_oral.protocol.json"), file.path(pbpk, "demo.population.json"),
        compound = file.path(pbpk, "demo_oral.compound.json"), ledger = file.path(out, "ledger.ndjson"), threads = 1),
      function(out) c("pbpk", "population", file.path(pbpk, "adult_whole_body.system.json"), file.path(pbpk, "demo_oral.model.json"),
        file.path(pbpk, "demo_oral.protocol.json"), file.path(pbpk, "demo.population.json"),
        "--compound", file.path(pbpk, "demo_oral.compound.json"), "--ledger", file.path(out, "ledger.ndjson"), "--threads", "1"),
      files = "ledger.ndjson"),
    case("pbpk-calibrate", "pbpk calibrate",
      function(out) mantra::mantra_pbpk_calibrate(file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_iv.model.json"),
        file.path(pbpk, "demo_iv.protocol.json"), file.path(pbpk, "demo_iv.measurements.json"), file.path(pbpk, "demo.analysis-request.json"),
        compound = file.path(pbpk, "demo_iv.compound.json"), threads = 1),
      function(out) c("pbpk", "calibrate", file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_iv.model.json"),
        file.path(pbpk, "demo_iv.protocol.json"), file.path(pbpk, "demo_iv.measurements.json"), file.path(pbpk, "demo.analysis-request.json"),
        "--compound", file.path(pbpk, "demo_iv.compound.json"), "--threads", "1")),
    case("pbpk-credibility", "pbpk credibility",
      function(out) mantra::mantra_pbpk_credibility(file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_iv.model.json"),
        file.path(pbpk, "demo_iv.protocol.json"), file.path(pbpk, "demo.credibility-plan.json"),
        compound = file.path(pbpk, "demo_iv.compound.json"), threads = 1),
      function(out) c("pbpk", "credibility", file.path(pbpk, "adult_reduced.system.json"), file.path(pbpk, "demo_iv.model.json"),
        file.path(pbpk, "demo_iv.protocol.json"), file.path(pbpk, "demo.credibility-plan.json"),
        "--compound", file.path(pbpk, "demo_iv.compound.json"), "--threads", "1")),
    # Issue #22, PDE slice 1: the mesh refinement check of the slice's committed tissue field.
    case("spatial-refinement", "spatial-refinement",
      function(out) mantra::mantra_spatial_refinement("validation/differential_classes/slices/pde/tissue.model.json",
        "validation/differential_classes/slices/pde/tissue.events.json", sd_fraction = 0.1),
      function(out) c("spatial-refinement", "validation/differential_classes/slices/pde/tissue.model.json",
        "validation/differential_classes/slices/pde/tissue.events.json", "--sd-fraction", "0.1"),
      report = "stdout"),
    case("postre-refit", "postre refit",
      function(out) mantra::mantra_postre_refit("validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        fit_result = "fixtures/postre/simple.fit.json", bank = "fixtures/postre/simple.bank.json", request = "fixtures/postre/simple.request.json", selection = "fixtures/postre/simple.selection.json"),
      function(out) c("postre", "refit", "validation/basic/fixtures/simple_initial.model.json", "fixtures/postre/simple_covariates.events.json",
        "--fit-result", "fixtures/postre/simple.fit.json", "--bank", "fixtures/postre/simple.bank.json", "--request", "fixtures/postre/simple.request.json", "--selection", "fixtures/postre/simple.selection.json")),
    case("frem-construct", "frem construct",
      function(out) mantra::mantra_frem_construct(oral_model,
        "fixtures/frem/one_compartment_oral_frem.events.json",
        request = "fixtures/frem/one_compartment_oral_frem.construction-request.json",
        package = file.path(out, "frem.model.json"), overwrite = TRUE),
      function(out) c("frem", "construct", oral_model,
        "fixtures/frem/one_compartment_oral_frem.events.json",
        "--request", "fixtures/frem/one_compartment_oral_frem.construction-request.json",
        "--package", file.path(out, "frem.model.json"), "--overwrite"),
      files = "frem.model.json", volatile = "^package$"),
    case("frem-report", "frem report",
      function(out) mantra::mantra_frem_report("fixtures/frem/one_compartment_oral_frem.model.json",
        "fixtures/frem/one_compartment_oral_frem.events.json",
        fit_result = "fixtures/frem/one_compartment_oral_frem.fit.json",
        request = "fixtures/frem/one_compartment_oral_frem.report-request.json"),
      function(out) c("frem", "report", "fixtures/frem/one_compartment_oral_frem.model.json",
        "fixtures/frem/one_compartment_oral_frem.events.json",
        "--fit-result", "fixtures/frem/one_compartment_oral_frem.fit.json",
        "--request", "fixtures/frem/one_compartment_oral_frem.report-request.json")),
    case("prior-check", "prior check",
      function(out) mantra::mantra_prior_check(oral_model,
        request = "fixtures/population_prior/one_compartment_oral.prior.json"),
      function(out) c("prior", "check", oral_model,
        "--request", "fixtures/population_prior/one_compartment_oral.prior.json")),
    case("prior-predictive", "prior predictive",
      function(out) mantra::mantra_prior_predictive(oral_model, oral_events,
        request = "fixtures/population_prior/one_compartment_oral.prior.json", replicates = 2),
      function(out) c("prior", "predictive", oral_model, oral_events,
        "--request", "fixtures/population_prior/one_compartment_oral.prior.json", "--replicates", "2")),
    case("prior-from-fit", "prior from-fit",
      function(out) mantra::mantra_prior_from_fit("validation/run-bundle/golden_bundle",
        model = oral_model, map = c("CL=CL", "V=V"), omega = "ETA_CL,ETA_V,ETA_KA=ETA_CL,ETA_V,ETA_KA",
        omega_df = 30, transport = "chart", data_overlap = "none"),
      function(out) c("prior", "from-fit", "validation/run-bundle/golden_bundle",
        "--model", oral_model, "--map", "CL=CL", "--map", "V=V",
        "--omega", "ETA_CL,ETA_V,ETA_KA=ETA_CL,ETA_V,ETA_KA", "--omega-df", "30",
        "--transport", "chart", "--data-overlap", "none")),
    case("prior-policy", "prior policy",
      function(out) mantra::mantra_prior_policy("fixtures/population_prior/one_compartment_oral.prior.json",
        request = "validation/r_cli_parity/fixtures/oral.prior-policy.json", model = oral_model,
        held_output = file.path(out, "held.json")),
      function(out) c("prior", "policy", "fixtures/population_prior/one_compartment_oral.prior.json",
        "--request", "validation/r_cli_parity/fixtures/oral.prior-policy.json", "--model", oral_model,
        "--held-output", file.path(out, "held.json")),
      files = "held.json"),
    case("fit (population prior)", "fit",
      function(out) mantra::mantra_fit(oral_model, oral_events,
        population_prior = "fixtures/population_prior/one_compartment_oral.prior.json",
        bundle = file.path(out, "bundle")),
      function(out) c("fit", oral_model, oral_events,
        "--population-prior", "fixtures/population_prior/one_compartment_oral.prior.json",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("frem-simulate", "frem simulate",
      function(out) mantra::mantra_frem_simulate("fixtures/frem/one_compartment_oral_frem.model.json",
        "fixtures/frem/one_compartment_oral_frem.events.json", experiment = "conditional",
        replicates = 2),
      function(out) c("frem", "simulate", "fixtures/frem/one_compartment_oral_frem.model.json",
        "fixtures/frem/one_compartment_oral_frem.events.json", "--experiment", "conditional",
        "--replicates", "2")),
    case("frem-predict", "frem predict",
      function(out) mantra::mantra_frem_predict(
        "validation/frem/longitudinal/fixtures/linear_trajectory.model.json",
        "validation/frem/longitudinal/fixtures/linear_trajectory.events.json",
        request = "validation/frem/longitudinal/fixtures/linear_trajectory.prediction-request.json"),
      function(out) c("frem", "predict",
        "validation/frem/longitudinal/fixtures/linear_trajectory.model.json",
        "validation/frem/longitudinal/fixtures/linear_trajectory.events.json",
        "--request", "validation/frem/longitudinal/fixtures/linear_trajectory.prediction-request.json")),
    case("metrics", "metrics",
      function(out) mantra::mantra_metrics(oral_model, oral_events,
        "validation/derived_metrics/fixtures/oral_continuous.derived-metric-request.json"),
      function(out) c("metrics", oral_model, oral_events,
        "validation/derived_metrics/fixtures/oral_continuous.derived-metric-request.json")),
    case("outputs", "outputs",
      function(out) mantra::mantra_outputs(oral_model, oral_events,
        "validation/output_traces/fixtures/oral_typical.output-trace-request.json"),
      function(out) c("outputs", oral_model, oral_events,
        "validation/output_traces/fixtures/oral_typical.output-trace-request.json")),
    case("outputs (conditional modes)", "outputs",
      function(out) mantra::mantra_outputs(oral_model, oral_events,
        "validation/output_traces/fixtures/fit_time.output-trace-request.json",
        evaluation = mantra::mantra_read_result("validation/basic/reports/oral_laplace_objective.json")),
      function(out) c("outputs", oral_model, oral_events,
        "validation/output_traces/fixtures/fit_time.output-trace-request.json",
        "--evaluation", "validation/basic/reports/oral_laplace_objective.json")),
    case("design", "design",
      function(out) mantra::mantra_design("validation/decision/fixtures/decision_oral.model.json",
        "validation/decision/fixtures/decision_oral.events.json",
        "validation/decision/fixtures/interval.decision-request.json"),
      function(out) c("design", "validation/decision/fixtures/decision_oral.model.json",
        "validation/decision/fixtures/decision_oral.events.json",
        "validation/decision/fixtures/interval.decision-request.json")),
    case("design (sensitivities)", "design",
      function(out) mantra::mantra_design("validation/decision/fixtures/decision_oral.model.json",
        "validation/decision/fixtures/decision_oral.events.json",
        "validation/decision_sensitivity/fixtures/amount_60.decision-request.json",
        sensitivities = TRUE, point = "validation/decision_sensitivity/fixtures/amount_60.point.json"),
      function(out) c("design", "validation/decision/fixtures/decision_oral.model.json",
        "validation/decision/fixtures/decision_oral.events.json",
        "validation/decision_sensitivity/fixtures/amount_60.decision-request.json",
        "--sensitivities", "--point", "validation/decision_sensitivity/fixtures/amount_60.point.json")),
    case("design-sampling", "design-sampling",
      function(out) mantra::mantra_design_sampling("validation/design_sampling/fixtures/iv_bolus.model.json",
        "validation/design_sampling/fixtures/iv_bolus.events.json",
        "validation/design_sampling/fixtures/iv_bolus.design-request.json",
        bundle = file.path(out, "bundle")),
      function(out) c("design-sampling", "validation/design_sampling/fixtures/iv_bolus.model.json",
        "validation/design_sampling/fixtures/iv_bolus.events.json",
        "validation/design_sampling/fixtures/iv_bolus.design-request.json",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE, volatile = "_wall_seconds$"),
    case("explore", "explore",
      function(out) mantra::mantra_explore("validation/explore/fixtures/simple.model.json",
        "validation/explore/fixtures/simple.events.json",
        "validation/explore/fixtures/cl_held.request.json", bundle = file.path(out, "bundle")),
      function(out) c("explore", "validation/explore/fixtures/simple.model.json",
        "validation/explore/fixtures/simple.events.json",
        "validation/explore/fixtures/cl_held.request.json", "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("explore-sensitivity", "explore-sensitivity",
      function(out) mantra::mantra_explore_sensitivity("validation/explore/fixtures/simple.model.json",
        "validation/explore/fixtures/simple.events.json",
        "validation/explore/fixtures/sensitivity_trajectory.request.json"),
      function(out) c("explore-sensitivity", "validation/explore/fixtures/simple.model.json",
        "validation/explore/fixtures/simple.events.json",
        "validation/explore/fixtures/sensitivity_trajectory.request.json")),
    case("evaluate-population (single-level)", "evaluate-population",
      function(out) mantra::mantra_evaluate_population(oral_model, oral_events),
      function(out) c("evaluate-population", oral_model, oral_events)),
    # Issue #248: the objective, eta derivatives and population derivatives at a declared point.
    case("evaluate-point", "evaluate-point",
      function(out) mantra::mantra_evaluate_point(oral_model, oral_events,
        point = file.path(parity, "oral.evaluation-point.json"), chart = "natural"),
      function(out) c("evaluate-point", oral_model, oral_events,
        "--point", file.path(parity, "oral.evaluation-point.json"), "--chart", "natural")),
    case("evaluate-population (occasion)", "evaluate-population",
      function(out) mantra::mantra_evaluate_population(
        "validation/iov_lumped_eta/fixtures/initial_occasion.model.json",
        "validation/iov_lumped_eta/fixtures/population.events.json"),
      function(out) c("evaluate-population", "validation/iov_lumped_eta/fixtures/initial_occasion.model.json",
        "validation/iov_lumped_eta/fixtures/population.events.json")),
    case("evaluate-population (group)", "evaluate-population",
      function(out) mantra::mantra_evaluate_population(group_model, group_events),
      function(out) c("evaluate-population", group_model, group_events)),
    case("evaluate-population (generic_ode solver flags)", "evaluate-population",
      function(out) mantra::mantra_evaluate_population(
        file.path(fx, "one_compartment_iv_bolus_michaelis_menten.model.json"),
        file.path(fx, "one_compartment_iv_bolus_michaelis_menten.events.json"),
        solver = mantra::mantra_solver(generic_ode_rtol = 1e-9, generic_ode_solver_second_order = "bdf")),
      function(out) c("evaluate-population", file.path(fx, "one_compartment_iv_bolus_michaelis_menten.model.json"),
        file.path(fx, "one_compartment_iv_bolus_michaelis_menten.events.json"),
        "--generic-ode-rtol", "1e-9", "--generic-ode-solver-second-order", "bdf")),
    case("diagnostics (single-level)", "diagnostics",
      function(out) mantra::mantra_diagnostics(oral_model, oral_events,
        npde_replicates = 100, seed = 20260901, bundle = file.path(out, "bundle")),
      function(out) c("diagnostics", oral_model, oral_events, "--npde-replicates", "100",
        "--seed", "20260901", "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("diagnostics (occasion)", "diagnostics",
      function(out) mantra::mantra_diagnostics(iov_model, iov_events, bundle = file.path(out, "bundle")),
      function(out) c("diagnostics", iov_model, iov_events, "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("information", "information",
      function(out) mantra::mantra_information(oral_model, oral_events),
      function(out) c("information", oral_model, oral_events)),
    case("information (Monte Carlo)", "information",
      function(out) mantra::mantra_information(oral_model, oral_events,
        kind = "monte_carlo_expected_fim", samples = 10, seed = 42),
      function(out) c("information", oral_model, oral_events, "--kind", "monte_carlo_expected_fim",
        "--samples", "10", "--seed", "42")),
    case("decode", "decode",
      function(out) mantra::mantra_decode("validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json",
        "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json"),
      function(out) c("decode", "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json",
        "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json")),
    case("classify", "classify",
      function(out) mantra::mantra_classify("validation/population_mixture/fixtures/two_class_recovery.model.json",
        oral_events, bundle = file.path(out, "bundle")),
      function(out) c("classify", "validation/population_mixture/fixtures/two_class_recovery.model.json",
        oral_events, "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("geometry", "geometry",
      function(out) mantra::mantra_geometry(oral_model, oral_events,
        request = "validation/geometry/fixtures/oral.geometry-request.json"),
      function(out) c("geometry", oral_model, oral_events,
        "--request", "validation/geometry/fixtures/oral.geometry-request.json")),
    case("laplace-adequacy", "laplace-adequacy",
      function(out) mantra::mantra_laplace_adequacy(simple_model, simple_events, agq_nodes = 5),
      function(out) c("laplace-adequacy", simple_model, simple_events, "--agq-nodes", "5")),
    case("laplace-adequacy (information)", "laplace-adequacy",
      function(out) mantra::mantra_laplace_adequacy(simple_model, simple_events, agq_nodes = 5,
        information = TRUE),
      function(out) c("laplace-adequacy", simple_model, simple_events, "--agq-nodes", "5", "--information")),
    case("identifiability (pre-fit design)", "identifiability",
      function(out) mantra::mantra_identifiability(
        "validation/identifiability_design/fixtures/amount_one_compartment.model.json",
        "validation/identifiability_design/fixtures/amount_one_compartment.events.json",
        request = "validation/identifiability_design/fixtures/amount_one_compartment.eta_zero.request.json"),
      function(out) c("identifiability", "validation/identifiability_design/fixtures/amount_one_compartment.model.json",
        "validation/identifiability_design/fixtures/amount_one_compartment.events.json",
        "--request", "validation/identifiability_design/fixtures/amount_one_compartment.eta_zero.request.json")),
    case("identifiability (post-fit)", "identifiability",
      function(out) mantra::mantra_identifiability(
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json",
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json",
        request = "validation/identifiability_design/fixtures/parent_metabolite.post_fit.request.json",
        fit_report = mantra::mantra_read_result("validation/multi_endpoint/reports/fit.json", "fit")),
      function(out) c("identifiability", "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json",
        "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json",
        "--request", "validation/identifiability_design/fixtures/parent_metabolite.post_fit.request.json",
        "--fit-report", "validation/multi_endpoint/reports/fit.json")),
    # `benchmark-fit` (issue #86): the report records wall-clock times and what is computed from them
    # (the spread of the attempts' times, the speedup and the efficiency), which differ between two runs
    # of the binary itself; every other field (the attempts' count and outcomes, objective bits, work
    # counts, digests) is compared as it is.
    case("benchmark-fit", "benchmark-fit",
      function(out) mantra::mantra_benchmark_fit(simple_model, simple_events,
        "validation/benchmark_fit/fixtures/actual.request.json"),
      function(out) c("benchmark-fit", simple_model, simple_events,
        "validation/benchmark_fit/fixtures/actual.request.json"),
      volatile = "(seconds$|^(min|q1|median|q3|max)$|^speedup_vs_one_thread$|^parallel_efficiency$)"),
    # Issue #322: three bootstrap replicates of two models, every candidate refitted to each.
    case("average-models", "average-models",
      function(out) mantra::mantra_average_models(
        "validation/basic/fixtures/simple_population.events.json",
        "validation/model_averaging/fixtures/bootstrap.request.json"),
      function(out) c("average-models", "validation/basic/fixtures/simple_population.events.json",
        "validation/model_averaging/fixtures/bootstrap.request.json")),
    # Issue #501: every record's shortest distance and law, and a minimum-distance fit's loss.
    case("geometric-residuals", "geometric-residuals",
      function(out) mantra::mantra_geometric_residuals(
        "validation/geometric_residuals/fixtures/oral_distance.model.json",
        "validation/basic/fixtures/simple_population.events.json",
        "validation/geometric_residuals/fixtures/model_geometry.request.json"),
      function(out) c("geometric-residuals",
        "validation/geometric_residuals/fixtures/oral_distance.model.json",
        "validation/basic/fixtures/simple_population.events.json",
        "validation/geometric_residuals/fixtures/model_geometry.request.json")),
    # Issue #328: the committed example's documents and packet. Its runs are not beside the documents, so
    # the packet built here holds every one as unavailable.
    case("mmf-check", "mmf check",
      function(out) mantra::mantra_mmf_check("validation/mmf/fixtures/request.json",
        "validation/mmf/fixtures/evidence-plan.json"),
      function(out) c("mmf", "check", "validation/mmf/fixtures/request.json",
        "validation/mmf/fixtures/evidence-plan.json")),
    case("mmf-build", "mmf build",
      function(out) mantra::mantra_mmf_build("validation/mmf/fixtures/request.json",
        "validation/mmf/fixtures/evidence-plan.json", "validation/mmf/fixtures/assessment.json",
        output_dir = file.path(out, "packet")),
      function(out) c("mmf", "build", "validation/mmf/fixtures/request.json",
        "validation/mmf/fixtures/evidence-plan.json", "validation/mmf/fixtures/assessment.json",
        "--output-dir", file.path(out, "packet")),
      report = "stdout", files = c("packet/manifest.json", "packet/assessment-result.json",
        "packet/report/model-analysis-report.md", "packet/report/orientation.md")),
    case("mmf-verify", "mmf verify",
      function(out) mantra::mantra_mmf_verify("validation/mmf/packet"),
      function(out) c("mmf", "verify", "validation/mmf/packet")),
    # Issue #237: the MIE bioequivalence report of the committed crossover fit (typical target); the
    # report records the thread count it ran on.
    case("mie-be", "mie-be",
      function(out) mantra::mantra_mie_be("validation/mie_bioequivalence/fixtures/analysis.model.json",
        "validation/mie_bioequivalence/fixtures/study_n24_rich.events.json",
        "validation/mie_bioequivalence/fixtures/typical.mie-request.json",
        fit = "validation/mie_bioequivalence/fixtures/study_n24_rich.fit.json",
        scenario = "validation/mie_bioequivalence/fixtures/scenario.events.json"),
      function(out) c("mie-be", "validation/mie_bioequivalence/fixtures/analysis.model.json",
        "validation/mie_bioequivalence/fixtures/study_n24_rich.events.json",
        "validation/mie_bioequivalence/fixtures/typical.mie-request.json",
        "--fit", "validation/mie_bioequivalence/fixtures/study_n24_rich.fit.json",
        "--scenario", "validation/mie_bioequivalence/fixtures/scenario.events.json"),
      volatile = "^threads$"),
    # Issue #237: one study of the MIE design evaluator (one candidate, truth and replicate).
    case("design-mie-be", "design-mie-be",
      function(out) mantra::mantra_design_mie_be(
        "validation/mie_bioequivalence/fixtures/analysis.model.json",
        "validation/mie_bioequivalence/fixtures/design_parity.request.json"),
      function(out) c("design-mie-be", "validation/mie_bioequivalence/fixtures/analysis.model.json",
        "validation/mie_bioequivalence/fixtures/design_parity.request.json")),
    # Issue #281: the causal exposure-response report on the committed dose-mediated fixture and its
    # popPK fit; every field is compared as it is (the analysis is thread-invariant).
    case("causal-er", "causal-er",
      function(out) mantra::mantra_causal_er("validation/causal_er/fixtures/dose.model.json",
        "validation/causal_er/fixtures/dose.events.json", "validation/causal_er/fixtures/dose.request.json",
        fit = "validation/causal_er/fixtures/dose.fit.json"),
      function(out) c("causal-er", "validation/causal_er/fixtures/dose.model.json",
        "validation/causal_er/fixtures/dose.events.json", "validation/causal_er/fixtures/dose.request.json",
        "--fit", "validation/causal_er/fixtures/dose.fit.json")),
    # `mantra propose-effect` (issue #227): each leaf on the committed covariate example. The
    # folds' report names the directory it wrote into.
    case("propose-effect-folds", "propose-effect folds",
      function(out) mantra::mantra_propose_effect_folds(file.path(effect, "covariate.events.json"),
        folds = 2, seed = 7, output_dir = file.path(out, "folds")),
      function(out) c("propose-effect", "folds", file.path(effect, "covariate.events.json"),
        "--folds", "2", "--seed", "7", "--output-dir", file.path(out, "folds")),
      volatile = "^training_events$"),
    case("propose-effect-sample", "propose-effect sample",
      function(out) mantra::mantra_propose_effect_sample(file.path(effect, "covariate.teacher.model.json"),
        file.path(effect, "covariate.events.json"), file.path(effect, "covariate.parity.sample-request.json"),
        fit = file.path(effect, "covariate.teacher.fit.json")),
      function(out) c("propose-effect", "sample", file.path(effect, "covariate.teacher.model.json"),
        file.path(effect, "covariate.events.json"), file.path(effect, "covariate.parity.sample-request.json"),
        "--fit", file.path(effect, "covariate.teacher.fit.json"))),
    case("propose-effect-propose", "propose-effect propose",
      function(out) mantra::mantra_propose_effect_propose(file.path(effect, "covariate.samples.json"),
        file.path(effect, "covariate.proposal-request.json")),
      function(out) c("propose-effect", "propose", file.path(effect, "covariate.samples.json"),
        file.path(effect, "covariate.proposal-request.json"))),
    case("propose-effect-lower", "propose-effect lower",
      function(out) mantra::mantra_propose_effect_lower(file.path(effect, "covariate.teacher.model.json"),
        file.path(effect, "covariate.proposal.json"), shape = "held"),
      function(out) c("propose-effect", "lower", file.path(effect, "covariate.teacher.model.json"),
        file.path(effect, "covariate.proposal.json"), "--shape", "held")),
    case("propose-effect-refit", "propose-effect refit",
      function(out) mantra::mantra_propose_effect_refit(file.path(effect, "covariate.teacher.model.json"),
        file.path(effect, "covariate.events.json"), file.path(effect, "covariate.proposal.json"),
        file.path(effect, "covariate.parity.refit-request.json"),
        fit = file.path(effect, "covariate.teacher.fit.json")),
      function(out) c("propose-effect", "refit", file.path(effect, "covariate.teacher.model.json"),
        file.path(effect, "covariate.events.json"), file.path(effect, "covariate.proposal.json"),
        file.path(effect, "covariate.parity.refit-request.json"),
        "--fit", file.path(effect, "covariate.teacher.fit.json"))),
    # Issue #447: the committed scripted replay; its journal is compared as a written file.
    case("propose-effect-replay", "propose-effect replay",
      function(out) mantra::mantra_propose_effect_replay(oral_model,
        file.path(fx, "neural_covariate.events.json"), "validation/iwsp/fixtures/replay.request.json",
        "validation/iwsp/fixtures/replay.proposals.json", journal = file.path(out, "journal.ndjson")),
      function(out) c("propose-effect", "replay", oral_model,
        file.path(fx, "neural_covariate.events.json"), "validation/iwsp/fixtures/replay.request.json",
        "validation/iwsp/fixtures/replay.proposals.json", "--journal", file.path(out, "journal.ndjson")),
      files = "journal.ndjson"),
    case("uncertainty", "uncertainty",
      function(out) mantra::mantra_uncertainty(simple_model, simple_events,
        fit_result = mantra::mantra_read_result("validation/basic/reports/simple_population_fit.json", "fit"),
        bundle = file.path(out, "bundle")),
      function(out) c("uncertainty", simple_model, simple_events,
        "--fit-result", "validation/basic/reports/simple_population_fit.json", "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("sir", "sir",
      function(out) mantra::mantra_sir(file.path(uncertainty, "fixtures", "positive_initial.model.json"),
        file.path(uncertainty, "fixtures", "population.events.json"),
        fit_result = file.path(uncertainty, "reports", "positive_fit.json"),
        request = "validation/sir/fixtures/conventional.sir-request.json",
        uncertainty_output = file.path(out, "resample.json")),
      function(out) c("sir", file.path(uncertainty, "fixtures", "positive_initial.model.json"),
        file.path(uncertainty, "fixtures", "population.events.json"),
        "--fit-result", file.path(uncertainty, "reports", "positive_fit.json"),
        "--request", "validation/sir/fixtures/conventional.sir-request.json",
        "--uncertainty-output", file.path(out, "resample.json")),
      files = "resample.json"),
    case("fit", "fit",
      function(out) mantra::mantra_fit(simple_model, simple_events, max_iterations = 5,
        bundle = file.path(out, "bundle")),
      function(out) c("fit", simple_model, simple_events, "--max-iterations", "5",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("fit (uncertainty unavailable)", "fit",
      function(out) mantra::mantra_fit(collapsed_model(out), simple_events, max_iterations = 0,
        capture_failures = TRUE, bundle = file.path(out, "bundle")),
      function(out) c("fit", collapsed_model(out), simple_events, "--max-iterations", "0",
        "--capture-failures", "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("fit (held parameters)", "fit",
      function(out) mantra::mantra_fit(simple_model, simple_events, max_iterations = 2, no_uncertainty = TRUE,
        held_request = file.path(basic, "simple_initial.held-request.json")),
      function(out) c("fit", simple_model, simple_events, "--max-iterations", "2", "--no-uncertainty",
        "--held-request", file.path(basic, "simple_initial.held-request.json"))),
    case("fit (saddle audit)", "fit",
      function(out) mantra::mantra_fit(file.path("validation", "saddle_reset", "fixtures", "s3_tied_start.model.json"),
        file.path(uncertainty, "fixtures", "population.events.json"), max_iterations = 200, no_uncertainty = TRUE,
        saddle_policy = "escape", saddle_metric = "unit-reference"),
      function(out) c("fit", file.path("validation", "saddle_reset", "fixtures", "s3_tied_start.model.json"),
        file.path(uncertainty, "fixtures", "population.events.json"), "--max-iterations", "200", "--no-uncertainty",
        "--saddle-policy", "escape", "--saddle-metric", "unit-reference")),
    case("fit (population search)", "fit",
      function(out) mantra::mantra_fit(simple_model, simple_events, optimizer = "cma-es", no_uncertainty = TRUE,
        search_request = file.path("crates", "mantra-cli", "tests", "fixtures", "probe_search_cma_es.json"),
        bundle = file.path(out, "bundle")),
      function(out) c("fit", simple_model, simple_events, "--optimizer", "cma-es", "--no-uncertainty",
        "--search-request", file.path("crates", "mantra-cli", "tests", "fixtures", "probe_search_cma_es.json"),
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("fit (multistart)", "fit",
      function(out) mantra::mantra_fit(simple_model, simple_events, optimizer = "multistart", no_uncertainty = TRUE,
        search_request = file.path("crates", "mantra-cli", "tests", "fixtures", "probe_search_multistart.json")),
      function(out) c("fit", simple_model, simple_events, "--optimizer", "multistart", "--no-uncertainty",
        "--search-request", file.path("crates", "mantra-cli", "tests", "fixtures", "probe_search_multistart.json"))),
    # Issue #305: the first-order Gaussian objective, its recovery fit (a stage result) and a
    # first-order-then-Laplace pipeline. A stage result records its wall time.
    case("evaluate-population (first-order)", "evaluate-population",
      function(out) mantra::mantra_evaluate_population(fo_model, fo_events,
        population_objective = "first-order-gaussian-continuous"),
      function(out) c("evaluate-population", fo_model, fo_events,
        "--population-objective", "first-order-gaussian-continuous")),
    case("fit (first-order recovery)", "fit",
      function(out) mantra::mantra_fit(fo_model, fo_events, optimizer = "full-fisher-rao-trust-region",
        population_objective = "first-order-gaussian-continuous", max_iterations = 100,
        bundle = file.path(out, "bundle")),
      function(out) c("fit", fo_model, fo_events, "--optimizer", "full-fisher-rao-trust-region",
        "--population-objective", "first-order-gaussian-continuous", "--max-iterations", "100",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE, volatile = "wall_seconds$"),
    case("fit-pipeline", "fit-pipeline",
      function(out) mantra::mantra_fit_pipeline(fo_model, fo_events, fo_pipeline, no_uncertainty = TRUE,
        bundle = file.path(out, "bundle")),
      function(out) c("fit-pipeline", fo_model, fo_events, fo_pipeline, "--no-uncertainty",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE, volatile = "wall_seconds$"),
    # Issues #55 and #177: the variational stage with a posterior per subject and with an encoder,
    # and the alternating schedule of a network's weights.
    case("fit (variational)", "fit",
      function(out) mantra::mantra_fit(neural_model, neural_events, optimizer = "variational",
        population_objective = "gaussian-variational-bound", no_uncertainty = TRUE,
        variational_request = file.path(parity, "variational.request.json"),
        bundle = file.path(out, "bundle")),
      function(out) c("fit", neural_model, neural_events, "--optimizer", "variational",
        "--population-objective", "gaussian-variational-bound", "--no-uncertainty",
        "--variational-request", file.path(parity, "variational.request.json"),
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE, volatile = "wall_seconds$"),
    case("fit (amortized variational)", "fit",
      function(out) mantra::mantra_fit(neural_model, neural_events, optimizer = "variational",
        population_objective = "gaussian-variational-bound", no_uncertainty = TRUE,
        variational_request = file.path(parity, "amortized.request.json"),
        bundle = file.path(out, "bundle")),
      function(out) c("fit", neural_model, neural_events, "--optimizer", "variational",
        "--population-objective", "gaussian-variational-bound", "--no-uncertainty",
        "--variational-request", file.path(parity, "amortized.request.json"),
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE, volatile = "wall_seconds$"),
    case("fit (alternating blocks)", "fit",
      function(out) mantra::mantra_fit(neural_model, neural_events, optimizer = "lbfgs", block_schedule = "2,2",
        max_iterations = 4, no_uncertainty = TRUE),
      function(out) c("fit", neural_model, neural_events, "--optimizer", "lbfgs", "--block-schedule", "2,2",
        "--max-iterations", "4", "--no-uncertainty")),
    # Issue #307: the iterative two-stage stage (a stage result) and its pipeline into Laplace,
    # whose final stage starts from the stage's modes.
    case("fit (iterative two-stage)", "fit",
      function(out) mantra::mantra_fit(fo_model, fo_events, optimizer = "iterative-two-stage",
        population_objective = "iterative-two-stage-gaussian", max_iterations = 20,
        bundle = file.path(out, "bundle")),
      function(out) c("fit", fo_model, fo_events, "--optimizer", "iterative-two-stage",
        "--population-objective", "iterative-two-stage-gaussian", "--max-iterations", "20",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE, volatile = "wall_seconds$"),
    case("fit-pipeline (iterative two-stage)", "fit-pipeline",
      function(out) mantra::mantra_fit_pipeline(fo_model, fo_events, its_pipeline, no_uncertainty = TRUE,
        bundle = file.path(out, "bundle")),
      function(out) c("fit-pipeline", fo_model, fo_events, its_pipeline, "--no-uncertainty",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE, volatile = "wall_seconds$"),
    case("fit (occasion)", "fit",
      function(out) mantra::mantra_fit(iov_model, iov_events, max_iterations = 5,
        bundle = file.path(out, "bundle")),
      function(out) c("fit", iov_model, iov_events, "--max-iterations", "5",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("fit (group, single tier)", "fit",
      function(out) mantra::mantra_fit(group_model, group_events, max_iterations = 12,
        bundle = file.path(out, "bundle")),
      function(out) c("fit", group_model, group_events, "--max-iterations", "12",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("fit (group chain)", "fit",
      function(out) mantra::mantra_fit(file.path(parity, "group_chain.model.json"),
        file.path(parity, "group_chain.events.json"), max_iterations = 5,
        bundle = file.path(out, "bundle")),
      function(out) c("fit", file.path(parity, "group_chain.model.json"),
        file.path(parity, "group_chain.events.json"), "--max-iterations", "5",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    case("fit (group and occasion)", "fit",
      function(out) mantra::mantra_fit(group_iov_model, group_events, max_iterations = 12,
        bundle = file.path(out, "bundle")),
      function(out) c("fit", group_iov_model, group_events, "--max-iterations", "12",
        "--bundle", file.path(out, "bundle")),
      bundle = TRUE),
    # A check that does not pass is a report with exit status 1, not an error.
    case("verify-bundle (failure report)", "verify-bundle",
      function(out) mantra::mantra_verify_bundle(tampered_bundle(out)),
      function(out) c("verify-bundle", tampered_bundle(out)),
      report = "stdout", status = "failure"),
    # A hard error: the same message from both, and no report.
    case("evaluate-population (error)", "evaluate-population",
      function(out) mantra::mantra_evaluate_population(oral_model, group_model),
      function(out) c("evaluate-population", oral_model, group_model),
      status = "error"),
    case("verify-bundle", "verify-bundle",
      function(out) mantra::mantra_verify_bundle("validation/run-bundle/golden_bundle"),
      function(out) c("verify-bundle", "validation/run-bundle/golden_bundle")),
    # Issue #225: the decomposition of a committed evaluation, as JSON, and compared with another.
    case("objective-decomposition", "objective-decomposition",
      function(out) mantra::mantra_objective_decomposition(
        "validation/multi_endpoint_likelihood_contributions/reports/fit.json",
        against = "validation/multi_endpoint_likelihood_contributions/reports/truth_evaluation.json",
        format = "json", subjects = "3"),
      function(out) c("objective-decomposition",
        "validation/multi_endpoint_likelihood_contributions/reports/fit.json",
        "--against", "validation/multi_endpoint_likelihood_contributions/reports/truth_evaluation.json",
        "--format", "json", "--subjects", "3")),
    # Issue #87: every `mantra plot` builder from committed artifacts, the renderer's SVG bytes and
    # its rendering record (`output` holds each side's own path), validation, migration, a theme.
    case("plot decision", "plot decision",
      function(out) mantra::mantra_plot_decision("validation/decision_multiobjective/reports/pareto.json",
        view = "parallel"),
      function(out) c("plot", "decision", "validation/decision_multiobjective/reports/pareto.json",
        "--view", "parallel")),
    case("plot timeline", "plot timeline",
      function(out) mantra::mantra_plot_timeline(oral_events, subject = "subject-1"),
      function(out) c("plot", "timeline", oral_events, "--subject", "subject-1")),
    case("plot observations", "plot observations",
      function(out) mantra::mantra_plot_observations(plot_bundle, diagnostics = plot_bundle,
        subject = "simple-01"),
      function(out) c("plot", "observations", plot_bundle, "--diagnostics", plot_bundle,
        "--subject", "simple-01")),
    case("plot residuals", "plot residuals",
      function(out) mantra::mantra_plot_residuals(plot_bundle, kind = "cwres", against = "prediction"),
      function(out) c("plot", "residuals", plot_bundle, "--kind", "cwres", "--against", "prediction")),
    case("plot goodness-of-fit", "plot goodness-of-fit",
      function(out) mantra::mantra_plot_goodness_of_fit(plot_bundle, against = "ipred"),
      function(out) c("plot", "goodness-of-fit", plot_bundle, "--against", "ipred")),
    case("plot shrinkage", "plot shrinkage",
      function(out) mantra::mantra_plot_shrinkage(plot_bundle),
      function(out) c("plot", "shrinkage", plot_bundle)),
    case("plot random-effects", "plot random-effects",
      function(out) mantra::mantra_plot_random_effects(
        "validation/random_effect_transforms/reports/shash_skew_only.identity.diagnostics.json",
        view = "qq", layout = "overlay"),
      function(out) c("plot", "random-effects",
        "validation/random_effect_transforms/reports/shash_skew_only.identity.diagnostics.json",
        "--view", "qq", "--layout", "overlay")),
    case("plot comparison", "plot comparison",
      function(out) mantra::mantra_plot_comparison("compared",
        project = "validation/project/fixtures/store", view = "subjects"),
      function(out) c("plot", "comparison", "--project", "validation/project/fixtures/store", "compared",
        "--view", "subjects")),
    case("plot model-map", "plot model-map",
      function(out) mantra::mantra_plot_model_map(oral_model, tile_columns = 2L, tile = 1L),
      function(out) c("plot", "model-map", oral_model, "--tile-columns", "2", "--tile", "1")),
    case("plot slice", "plot slice",
      function(out) mantra::mantra_plot_slice("validation/plotting/fixtures/cl_held.bundle"),
      function(out) c("plot", "slice", "validation/plotting/fixtures/cl_held.bundle")),
    case("plot slice vectors", "plot slice",
      function(out) mantra::mantra_plot_slice("validation/vectors/fixtures/grid.bundle",
        vectors = TRUE, representation = "identity-chart-euclidean", stride = "2,2"),
      function(out) c("plot", "slice", "validation/vectors/fixtures/grid.bundle", "--vectors",
        "--representation", "identity-chart-euclidean", "--stride", "2,2")),
    case("plot vectors", "plot vectors",
      function(out) mantra::mantra_plot_vectors(
        "validation/curvature_geometry/reports/oral_curvature_report.json",
        from = "tangents", axes = "CL,V"),
      function(out) c("plot", "vectors", "validation/curvature_geometry/reports/oral_curvature_report.json",
        "--from", "tangents", "--axes", "CL,V")),
    case("plot surface", "plot surface",
      function(out) mantra::mantra_plot_surface(
        "validation/surfaces/fixtures/objective.bundle"),
      function(out) c("plot", "surface", "validation/surfaces/fixtures/objective.bundle")),
    case("plot surface vectors", "plot surface",
      function(out) mantra::mantra_plot_surface("validation/vectors/fixtures/grid.bundle",
        vectors = TRUE, representation = "identity-chart-euclidean", stride = "2,2", offset = "1,1",
        bias_px = 8),
      function(out) c("plot", "surface", "validation/vectors/fixtures/grid.bundle", "--vectors",
        "--representation", "identity-chart-euclidean", "--stride", "2,2", "--offset", "1,1",
        "--bias-px", "8")),
    case("plot frames", "plot frames",
      function(out) mantra::mantra_plot_frames("validation/surfaces/figures/frames.global.figure.json",
        format = "svg", output_dir = file.path(out, "frames")),
      function(out) c("plot", "frames", "validation/surfaces/figures/frames.global.figure.json",
        "--format", "svg", "--output-dir", file.path(out, "frames")),
      report = "stdout", files = c("frames/1.svg", "frames/2.svg", "frames/3.svg"), volatile = "^output$"),
    case("plot render html", "plot render",
      function(out) mantra::mantra_plot_render("validation/surfaces/figures/frames.global.figure.json",
        format = "html", output = file.path(out, "figure.html")),
      function(out) c("plot", "render", "validation/surfaces/figures/frames.global.figure.json",
        "--format", "html", "--output", file.path(out, "figure.html")),
      report = "stdout", files = "figure.html", volatile = "^output$"),
    case("plot sensitivity", "plot sensitivity",
      function(out) mantra::mantra_plot_sensitivity("validation/plotting/fixtures/sensitivity_metrics.json",
        view = "tornado", metric = "cmax"),
      function(out) c("plot", "sensitivity", "validation/plotting/fixtures/sensitivity_metrics.json",
        "--view", "tornado", "--metric", "cmax")),
    case("plot simulation", "plot simulation",
      function(out) mantra::mantra_plot_simulation(
        "validation/simulation/reports/oral_simulation_replicates.json", replicate = 0),
      function(out) c("plot", "simulation", "validation/simulation/reports/oral_simulation_replicates.json",
        "--replicate", "0")),
    case("plot trace", "plot trace",
      function(out) mantra::mantra_plot_trace(plot_bundle),
      function(out) c("plot", "trace", plot_bundle)),
    case("plot posterior-trace", "plot posterior-trace",
      function(out) mantra::mantra_plot_posterior_trace(
        "validation/plotting/fixtures/posterior_nuts.json", coordinate = "CL",
        transform = "exp", y_min = 3, y_max = 7),
      function(out) c("plot", "posterior-trace", "validation/plotting/fixtures/posterior_nuts.json",
        "--coordinate", "CL", "--transform", "exp", "--y-min", "3", "--y-max", "7")),
    case("plot residual-histogram", "plot residual-histogram",
      function(out) mantra::mantra_plot_residual_histogram(plot_bundle, kind = "cwres"),
      function(out) c("plot", "residual-histogram", plot_bundle, "--kind", "cwres")),
    case("plot residual-qq", "plot residual-qq",
      function(out) mantra::mantra_plot_residual_qq(plot_bundle, kind = "iwres"),
      function(out) c("plot", "residual-qq", plot_bundle, "--kind", "iwres")),
    case("plot forest", "plot forest",
      function(out) mantra::mantra_plot_forest(plot_bundle, level = 0.9, scale = "chart"),
      function(out) c("plot", "forest", plot_bundle, "--level", "0.9", "--scale", "chart")),
    case("plot correlation", "plot correlation",
      function(out) mantra::mantra_plot_correlation(plot_bundle),
      function(out) c("plot", "correlation", plot_bundle)),
    case("plot spectrum", "plot spectrum",
      function(out) mantra::mantra_plot_spectrum(plot_bundle),
      function(out) c("plot", "spectrum", plot_bundle)),
    case("plot trajectories", "plot trajectories",
      function(out) mantra::mantra_plot_trajectories(
        "validation/simulation/reports/oral_simulation_replicates.json", limit = 10),
      function(out) c("plot", "trajectories", "validation/simulation/reports/oral_simulation_replicates.json",
        "--limit", "10")),
    case("plot envelope", "plot envelope",
      function(out) mantra::mantra_plot_envelope(
        "validation/simulation/reports/oral_simulation_replicates.json", lower = 0.1, upper = 0.9),
      function(out) c("plot", "envelope", "validation/simulation/reports/oral_simulation_replicates.json",
        "--lower", "0.1", "--upper", "0.9")),
    case("plot ridgeline", "plot ridgeline",
      function(out) mantra::mantra_plot_ridgeline(
        sources = "oral=validation/simulation/reports/oral_simulation_replicates.json",
        design_records = TRUE, points = 64L),
      function(out) c("plot", "ridgeline", "--source",
        "oral=validation/simulation/reports/oral_simulation_replicates.json", "--design-records",
        "--points", "64")),
    case("plot exposure-forest", "plot exposure-forest",
      function(out) mantra::mantra_plot_exposure_forest(
        sources = c("a=validation/derived_metrics/reports/oral_population.json",
                    "b=validation/derived_metrics/reports/oral_population.json"),
        reference = "a", metrics = "cmax", half_eye = TRUE, band = "0.8:1.25"),
      function(out) c("plot", "exposure-forest",
        "--source", "a=validation/derived_metrics/reports/oral_population.json",
        "--source", "b=validation/derived_metrics/reports/oral_population.json",
        "--reference", "a", "--metric", "cmax", "--half-eye", "--band", "0.8:1.25")),
    # Issue #380: the covariate-analysis builders, from committed reports.
    case("plot covariate-effects", "plot covariate-effects",
      function(out) mantra::mantra_plot_covariate_effects(
        "fixtures/frem/one_compartment_oral_frem.report.json", view = "forest", scale = "ratio"),
      function(out) c("plot", "covariate-effects",
        "fixtures/frem/one_compartment_oral_frem.report.json", "--view", "forest",
        "--scale", "ratio")),
    case("plot frem-variability", "plot frem-variability",
      function(out) mantra::mantra_plot_frem_variability(
        "fixtures/frem/one_compartment_oral_frem.report.json", show = "remaining-variance"),
      function(out) c("plot", "frem-variability",
        "fixtures/frem/one_compartment_oral_frem.report.json", "--show", "remaining-variance")),
    case("plot covariate-search", "plot covariate-search",
      function(out) mantra::mantra_plot_covariate_search(
        "fixtures/screening/wt_covariates.covariate-screening-report.json", view = "candidates"),
      function(out) c("plot", "covariate-search",
        "fixtures/screening/wt_covariates.covariate-screening-report.json", "--view", "candidates")),
    case("plot covariate-correlation", "plot covariate-correlation",
      function(out) mantra::mantra_plot_covariate_correlation(
        "validation/covariate_plotset/fixtures/population.events.json", view = "covariates"),
      function(out) c("plot", "covariate-correlation",
        "validation/covariate_plotset/fixtures/population.events.json", "--view", "covariates")),
    case("plot vpc", "plot vpc",
      function(out) mantra::mantra_plot_vpc("validation/vpc/reports/summaries/stratified.json",
        layout = "overlay", unit = "mg/L"),
      function(out) c("plot", "vpc", "validation/vpc/reports/summaries/stratified.json", "--layout", "overlay",
        "--unit", "mg/L")),
    # Issue #87, slice 3: a VPC of the golden fit, from a simulation of the fitted model each side
    # makes with the same seed.
    case("vpc", "vpc",
      function(out) {
        mantra::mantra_simulate(vpc_model, vpc_events, fit = plot_bundle, replicates = 20L, seed = 87L,
          output = file.path(out, "simulation.json"))
        mantra::mantra_vpc(vpc_model, vpc_events, fit = plot_bundle,
          simulation = file.path(out, "simulation.json"), request = "validation/vpc/fixtures/requests/vpc.json")
      },
      function(out) {
        mantra::mantra_simulate(vpc_model, vpc_events, fit = plot_bundle, replicates = 20L, seed = 87L,
          output = file.path(out, "simulation.json"))
        c("vpc", vpc_model, vpc_events, "--fit", plot_bundle, "--simulation", file.path(out, "simulation.json"),
          "--request", "validation/vpc/fixtures/requests/vpc.json")
      }),
    # Issue #87, slice 3: a categorical VPC of the counts study, of the package as given.
    case("vpc categorical", "vpc",
      function(out) {
        mantra::mantra_simulate(count_model, count_events, replicates = 20L, seed = 87L,
          output = file.path(out, "simulation.json"))
        mantra::mantra_vpc(count_model, count_events, simulation = file.path(out, "simulation.json"),
          request = "validation/vpc/fixtures/requests/categorical_counts_stratified.json")
      },
      function(out) {
        mantra::mantra_simulate(count_model, count_events, replicates = 20L, seed = 87L,
          output = file.path(out, "simulation.json"))
        c("vpc", count_model, count_events, "--simulation", file.path(out, "simulation.json"),
          "--request", "validation/vpc/fixtures/requests/categorical_counts_stratified.json")
      }),
    # Issue #405: a hidden-Markov chain's decoded states by state occupancy, each replicate decoded
    # as the data are, and a corrected check of a population mixture by a declared reference.
    case("vpc state occupancy", "vpc",
      function(out) {
        mantra::mantra_simulate(hmm_model, hmm_events, replicates = 10L, seed = 405L,
          output = file.path(out, "simulation.json"))
        mantra::mantra_vpc(hmm_model, hmm_events, simulation = file.path(out, "simulation.json"),
          request = "validation/vpc/fixtures/requests/state_occupancy.json")
      },
      function(out) {
        mantra::mantra_simulate(hmm_model, hmm_events, replicates = 10L, seed = 405L,
          output = file.path(out, "simulation.json"))
        c("vpc", hmm_model, hmm_events, "--simulation", file.path(out, "simulation.json"),
          "--request", "validation/vpc/fixtures/requests/state_occupancy.json")
      }),
    case("vpc mixture reference", "vpc",
      function(out) {
        mantra::mantra_simulate(mixture_model, mixture_events, replicates = 20L, seed = 406L,
          output = file.path(out, "simulation.json"))
        mantra::mantra_vpc(mixture_model, mixture_events, simulation = file.path(out, "simulation.json"),
          request = "validation/vpc/fixtures/requests/mixture_expected_pcvpc.json")
      },
      function(out) {
        mantra::mantra_simulate(mixture_model, mixture_events, replicates = 20L, seed = 406L,
          output = file.path(out, "simulation.json"))
        c("vpc", mixture_model, mixture_events, "--simulation", file.path(out, "simulation.json"),
          "--request", "validation/vpc/fixtures/requests/mixture_expected_pcvpc.json")
      }),
    # Issue #422: a composite score of the item response example, its recorded assessments and
    # a simulation's (each replicate's drawn categories and its expected total), the expected
    # total by a composite target, and the total checked by the derived-metric VPC.
    case("score", "score",
      function(out) mantra::mantra_score(file.path(irt, "model.json"), file.path(irt, "events.json"),
        definition = file.path(irt, "score-definition.json")),
      function(out) c("score", file.path(irt, "model.json"), file.path(irt, "events.json"),
        "--definition", file.path(irt, "score-definition.json"))),
    case("score simulation", "score",
      function(out) {
        mantra::mantra_simulate(file.path(irt, "model.json"), file.path(irt, "events.json"),
          replicates = 3L, seed = 422L, output = file.path(out, "simulation.json"))
        mantra::mantra_score(file.path(irt, "model.json"), file.path(irt, "events.json"),
          definition = file.path(irt, "score-definition.json"),
          simulation = file.path(out, "simulation.json"))
      },
      function(out) {
        mantra::mantra_simulate(file.path(irt, "model.json"), file.path(irt, "events.json"),
          replicates = 3L, seed = 422L, output = file.path(out, "simulation.json"))
        c("score", file.path(irt, "model.json"), file.path(irt, "events.json"),
          "--definition", file.path(irt, "score-definition.json"),
          "--simulation", file.path(out, "simulation.json"))
      }),
    case("metrics composite", "metrics",
      function(out) mantra::mantra_metrics(file.path(irt, "model.json"), file.path(irt, "events.json"),
        file.path(irt, "expected-total-request.json")),
      function(out) c("metrics", file.path(irt, "model.json"), file.path(irt, "events.json"),
        file.path(irt, "expected-total-request.json"))),
    case("vpc composite score", "vpc",
      function(out) {
        mantra::mantra_simulate(file.path(irt, "model.json"), file.path(irt, "events.json"),
          replicates = 10L, seed = 422L, output = file.path(out, "simulation.json"))
        mantra::mantra_vpc(file.path(irt, "model.json"), file.path(irt, "events.json"),
          simulation = file.path(out, "simulation.json"), request = file.path(irt, "vpc-total-request.json"))
      },
      function(out) {
        mantra::mantra_simulate(file.path(irt, "model.json"), file.path(irt, "events.json"),
          replicates = 10L, seed = 422L, output = file.path(out, "simulation.json"))
        c("vpc", file.path(irt, "model.json"), file.path(irt, "events.json"),
          "--simulation", file.path(out, "simulation.json"), "--request", file.path(irt, "vpc-total-request.json"))
      }),
    # Issue #87, slice 3: an NCA check of the study's observed data, from a simulation each side
    # makes with the same seed, every metric from MANTRA's reducers.
    case("nca-check", "nca-check",
      function(out) {
        mantra::mantra_simulate(nca_model, nca_events, replicates = 20L, seed = 87L,
          output = file.path(out, "simulation.json"))
        mantra::mantra_nca_check(nca_model, nca_events, simulation = file.path(out, "simulation.json"),
          request = "validation/nca_check/fixtures/requests/each_dose_nominal.json")
      },
      function(out) {
        mantra::mantra_simulate(nca_model, nca_events, replicates = 20L, seed = 87L,
          output = file.path(out, "simulation.json"))
        c("nca-check", nca_model, nca_events, "--simulation", file.path(out, "simulation.json"),
          "--request", "validation/nca_check/fixtures/requests/each_dose_nominal.json")
      }),
    case("plot nca-check", "plot nca-check",
      function(out) mantra::mantra_plot_nca_check("validation/nca_check/reports/summaries/first_dose.json",
        view = "percentiles", bins = 5L),
      function(out) c("plot", "nca-check", "validation/nca_check/reports/summaries/first_dose.json",
        "--view", "percentiles", "--bins", "5")),
    case("plot render", "plot render",
      function(out) mantra::mantra_plot_render(plot_figure, format = "svg",
        output = file.path(out, "figure.svg"), theme = "print", status = "draft"),
      function(out) c("plot", "render", plot_figure, "--format", "svg",
        "--output", file.path(out, "figure.svg"), "--theme", "print", "--status", "draft"),
      report = "stdout", files = "figure.svg", volatile = "^output$"),
    case("plot validate", "plot validate",
      function(out) mantra::mantra_plot_validate(plot_figure),
      function(out) c("plot", "validate", plot_figure),
      report = "stdout"),
    case("plot migrate", "plot migrate",
      function(out) mantra::mantra_plot_migrate("validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json"),
      function(out) c("plot", "migrate", "validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json")),
    case("plot theme", "plot theme",
      function(out) mantra::mantra_plot_theme("dark"),
      function(out) c("plot", "theme", "dark")),
    case("project ls", "project ls",
      function(out) mantra::mantra_project_ls(project = store),
      function(out) c("project", "ls", "--project", store),
      report = "stdout"),
    case("project find", "project find",
      function(out) mantra::mantra_project_find(dir = dirname(store), max_depth = 2),
      function(out) c("project", "find", dirname(store), "--max-depth", "2"),
      report = "stdout"),
    case("project starter-kinds", "project starter-kinds",
      function(out) mantra::mantra_project_starter_kinds(),
      function(out) c("project", "starter-kinds"),
      report = "stdout"),
    case("project show", "project show",
      function(out) mantra::mantra_project_show(project = store, id = "base", payloads = TRUE),
      function(out) c("project", "show", "--project", store, "base", "--payloads"),
      report = "stdout"),
    # Issue #430: a run's artifact by kind, through a ref to its attempt.
    case("project artifact", "project artifact",
      function(out) mantra::mantra_project_artifact(project = store, id = "golden", kind = "fit_estimates"),
      function(out) c("project", "artifact", "--project", store, "golden", "--kind", "fit_estimates"),
      report = "stdout"),
    case("project verify", "project verify",
      function(out) mantra::mantra_project_verify(project = store),
      function(out) c("project", "verify", "--project", store),
      report = "stdout"),
    case("project runs", "project runs",
      function(out) mantra::mantra_project_runs(project = store),
      function(out) c("project", "runs", "--project", store),
      report = "stdout"),
    case("project show comparison", "project show",
      function(out) mantra::mantra_project_show(project = store, id = "compared"),
      function(out) c("project", "show", "--project", store, "compared"),
      report = "stdout"),
    case("project lineage", "project lineage",
      function(out) mantra::mantra_project_lineage(project = store, revision = "base"),
      function(out) c("project", "lineage", "--project", store, "base"),
      report = "stdout"),
    case("project stale", "project stale",
      function(out) mantra::mantra_project_stale(project = store),
      function(out) c("project", "stale", "--project", store),
      report = "stdout"),
    case("project extract", "project extract",
      function(out) mantra::mantra_project_extract(project = store, revision = "two-compartment",
        model_file = file.path(out, "model.json")),
      function(out) c("project", "extract", "--project", store, "two-compartment",
        "--model-file", file.path(out, "model.json")),
      report = "stdout"),
    case("project show decision", "project show",
      function(out) mantra::mantra_project_show(project = store, id = "selected-for-report"),
      function(out) c("project", "show", "--project", store, "selected-for-report"),
      report = "stdout"),
    case("job list", "job list",
      function(out) mantra::mantra_job_list(jobs_root = "validation/project/fixtures"),
      function(out) c("job", "list", "--jobs-root", "validation/project/fixtures"),
      report = "stdout"),
    case("job status", "job status",
      function(out) mantra::mantra_job_status(job = "validation/project/fixtures/jobs"),
      function(out) c("job", "status", "validation/project/fixtures/jobs"),
      report = "stdout"),
    case("optimizers", "optimizers",
      function(out) mantra::mantra_optimizers(),
      function(out) c("optimizers"),
      report = "stdout"),
    # Issue #430: the command catalog R's functions are generated from.
    case("commands", "commands",
      function(out) mantra::mantra_commands(),
      function(out) c("commands"),
      # Issue #465: the build's optional features. The binary links the kernel compiler and the R
      # library does not, so this one key of the build record differs; the commit and tree do not.
      # Issue #503: the R library is built without `mantra dsl`, so the binary lists its leaves, and the
      # two arguments by which `fit` keeps a document's build, beside what both have. They are taken out
      # of its listing and named in the result, and `surface`, the digest of the listing, differs with them.
      report = "stdout", volatile = "^(features|surface)$",
      binary_only = list(commands = "^dsl ", arguments = "^fit --(build-record|keep-source)$")),
    # Issue #427: the credited methods, one by name and the whole list as JSON.
    case("references", "references",
      function(out) mantra::mantra_references("npag"),
      function(out) c("references", "npag"),
      report = "stdout"),
    case("references json", "references",
      function(out) mantra::mantra_references(format = "json"),
      function(out) c("references", "--format", "json"),
      report = "stdout"),
    # Issue #513: the update check, answered by a file so that neither side reaches the network.
    case("update check", "update-check",
      function(out) {
        Sys.setenv(MANTRA_UPDATE_URL = paste0("file://",
          normalizePath("validation/r_cli_parity/fixtures/latest_release.json", winslash = "/")))
        mantra::mantra_update_check(format = "json")
      },
      function(out) c("update-check", "--format", "json"),
      report = "stdout")
  )
}

read_bytes <- function(path) readBin(path, "raw", file.size(path))

# Issue #294: on Windows the R package (built with Rtools' GNU toolchain) and the `mantra` binary
# (MSVC) take their math functions from different C runtimes, which differ in the last bits, and a
# last bit can tip a near-tie (a selected design, the sign of a degenerate eigenvector). There each
# case's CLI side is the same argv run through the package's own copy of the CLI (`rust_run`, the
# `mantra-cli` library the binary is built from), so the bytes are compared, as elsewhere, against
# the one command under one math library; a case says so in `cli`.
in_process_cli <- .Platform$OS.type == "windows"

# A JSON value with every value under a key matching `volatile` removed, and the keys removed.
without_volatile <- function(value, volatile, removed) {
  if (!is.list(value)) {
    return(value)
  }
  keys <- names(value)
  if (!is.null(keys)) {
    hit <- grepl(volatile, keys)
    for (key in keys[hit]) removed$keys <- union(removed$keys, key)
    value <- value[!hit]
  }
  lapply(value, without_volatile, volatile = volatile, removed = removed)
}

argument_names <- function(entry) {
  vapply(entry$arguments, function(argument) {
    paste0(entry$name, " --", if (is.null(argument$long)) argument$id else argument$long)
  }, "")
}

same_text <- function(a, b, volatile, removed, binary_only = NULL) {
  if (identical(a, b)) {
    return(TRUE)
  }
  if (is.null(volatile)) {
    return(FALSE)
  }
  parse <- function(text) tryCatch(jsonlite::fromJSON(text, simplifyVector = FALSE), error = function(e) NULL)
  left <- parse(a)
  right <- parse(b)
  if (!is.null(binary_only)) {
    right$commands <- Filter(function(entry) !grepl(binary_only$commands, entry$name), right$commands)
    right$commands <- lapply(right$commands, function(entry) {
      entry$arguments <- entry$arguments[!grepl(binary_only$arguments, argument_names(entry))]
      entry
    })
  }
  !is.null(left) && identical(without_volatile(left, volatile, removed), without_volatile(right, volatile, removed))
}

same_file <- function(a, b, volatile = NULL, removed = NULL) {
  file.exists(a) && file.exists(b) && (identical(read_bytes(a), read_bytes(b)) ||
    same_text(mantra:::read_text(a), mantra:::read_text(b), volatile, removed))
}

manifest_without_run <- function(path, volatile) {
  manifest <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  manifest <- manifest[setdiff(names(manifest), c("bundle_id", "created_at", "environment"))]
  if (!is.null(volatile)) {
    manifest$artifacts <- lapply(manifest$artifacts, function(entry) {
      entry[setdiff(names(entry), c("sha256", "size_bytes"))]
    })
  }
  manifest
}

setdiff_once <- function(values, drop) {
  at <- match(drop, values)
  if (is.na(at)) values else values[-at]
}

# Each R warning is one `warning:` line (or block of lines) of the binary's stderr, and no other
# `warning:` line is there.
same_warnings <- function(warnings, stderr) {
  text <- paste(stderr, collapse = "\n")
  sum(startsWith(stderr, "warning: ")) ==
    sum(vapply(warnings, function(w) 1L + lengths(regmatches(w, gregexpr("\nwarning: ", w))), 1L)) &&
    all(vapply(warnings, function(w) grepl(paste0("warning: ", w), text, fixed = TRUE), TRUE))
}

# A command that ends in an error on both sides: the R condition's message is what the binary
# prints after `Error: `.
run_error_case <- function(case, cli, cli_out, r_value, warnings, result) {
  if (!inherits(r_value, "mantra_error")) {
    result$error <- "R: no `mantra_error` was raised"
    return(result)
  }
  argv <- c(case$cli(cli_out), "--output", file.path(cli_out, "report.json"))
  stderr_path <- file.path(dirname(cli_out), "cli.stderr")
  if (in_process_cli) {
    run <- jsonlite::fromJSON(
      mantra:::rust_run(c("mantra", argv), mantra:::package_version(), "parity", NULL),
      simplifyVector = FALSE
    )
    result$cli <- "in process"
    result$report_identical <- identical(run$status, "error") &&
      identical(run$error, conditionMessage(r_value))
    result$warnings_identical <- identical(as.character(unlist(run$warnings)), warnings)
    return(result)
  }
  stdout <- suppressWarnings(system2(cli, shQuote(argv), stdout = TRUE, stderr = stderr_path))
  stderr <- readLines(stderr_path, warn = FALSE)
  first <- strsplit(conditionMessage(r_value), "\n", fixed = TRUE)[[1]][[1]]
  result$report_identical <- !is.null(attr(stdout, "status")) &&
    !file.exists(file.path(cli_out, "report.json")) &&
    any(grepl(first, stderr, fixed = TRUE))
  result$warnings_identical <- same_warnings(warnings, stderr)
  result
}

run_case <- function(case, cli, scratch) {
  r_out <- file.path(scratch, "r")
  cli_out <- file.path(scratch, "cli")
  dir.create(r_out, recursive = TRUE)
  dir.create(cli_out, recursive = TRUE)
  result <- list(id = case$id, command = case$command)
  status_expected <- if (is.null(case$status)) "success" else case$status
  failure_notice <- sprintf("`mantra %s` reported failure (the CLI exits with status 1)", case$command)
  warnings <- character()
  r_value <- tryCatch(
    withCallingHandlers(case$r(r_out), warning = function(condition) {
      warnings <<- c(warnings, conditionMessage(condition))
      invokeRestart("muffleWarning")
    }),
    error = function(error) error
  )
  failure_noticed <- failure_notice %in% warnings
  warnings <- setdiff_once(warnings, failure_notice)
  result$status <- status_expected
  result$warnings <- length(warnings)
  if (status_expected == "error") {
    # Neither side writes a file or a report: the messages are what is compared.
    result$files <- list()
    result$volatile_keys_removed <- list()
    return(run_error_case(case, cli, cli_out, r_value, warnings, result))
  }
  if (inherits(r_value, "error")) {
    result$error <- paste("R:", conditionMessage(r_value))
    return(result)
  }
  # A case may make an input on both sides with an earlier command run through R. The warnings the
  # CLI side's setup raises are the ones the R side's setup added to `warnings`, not the command's.
  argv <- withCallingHandlers(case$cli(cli_out), warning = function(condition) {
    warnings <<- setdiff_once(warnings, conditionMessage(condition))
    invokeRestart("muffleWarning")
  })
  result$warnings <- length(warnings)
  if (identical(case$report, "output")) argv <- c(argv, "--output", file.path(cli_out, "report.json"))
  stderr_path <- file.path(scratch, "cli.stderr")
  if (in_process_cli) {
    run <- jsonlite::fromJSON(
      mantra:::rust_run(c("mantra", argv), mantra:::package_version(), "parity", NULL),
      simplifyVector = FALSE
    )
    if (!identical(run$status, status_expected)) {
      result$error <- paste("CLI", run$status, run$error)
      return(result)
    }
    stdout <- if (length(run$stdout)) run$stdout[[length(run$stdout)]] else character()
    cli_warnings <- unlist(run$warnings)
    result$warnings_identical <- identical(as.character(cli_warnings), warnings)
    result$cli <- "in process"
  } else {
    stdout <- suppressWarnings(system2(cli, shQuote(argv), stdout = TRUE, stderr = stderr_path))
    status <- attr(stdout, "status")
    expected_exit <- if (status_expected == "failure") 1L else 0L
    if (!identical(if (is.null(status)) 0L else as.integer(status), expected_exit)) {
      result$error <- paste("CLI exited", status, paste(readLines(stderr_path), collapse = " "))
      return(result)
    }
    result$warnings_identical <- same_warnings(warnings, readLines(stderr_path, warn = FALSE))
  }
  if (status_expected == "failure" && !failure_noticed) {
    result$error <- "R: the failure status was not warned of"
    return(result)
  }
  removed <- new.env(parent = emptyenv())
  removed$keys <- character()
  r_text <- attr(r_value, "json", exact = TRUE)
  cli_text <- switch(case$report,
    output = mantra:::read_text(file.path(cli_out, "report.json")),
    stdout = paste(stdout, collapse = "\n"),
    mantra:::read_text(file.path(cli_out, case$report))
  )
  if (!is.null(case$binary_only)) {
    listed <- jsonlite::fromJSON(cli_text, simplifyVector = FALSE)$commands
    result$binary_only_commands <- as.list(grep(case$binary_only$commands,
      vapply(listed, function(entry) entry$name, ""), value = TRUE))
    result$binary_only_arguments <- as.list(grep(case$binary_only$arguments,
      unlist(lapply(listed, argument_names)), value = TRUE))
  }
  result$report_identical <- same_text(r_text, cli_text, case$volatile, removed, case$binary_only)
  result$report_bytes <- nchar(cli_text, type = "bytes")
  if (!case$report %in% c("output", "stdout")) {
    result$report_identical <- result$report_identical &&
      same_file(file.path(r_out, case$report), file.path(cli_out, case$report), case$volatile, removed)
  }
  result$files <- lapply(case$files, function(name) {
    list(name = name, identical = same_file(file.path(r_out, name), file.path(cli_out, name),
      case$volatile, removed))
  })
  if (isTRUE(case$bundle)) {
    r_bundle <- file.path(r_out, "bundle")
    cli_bundle <- file.path(cli_out, "bundle")
    r_manifest <- jsonlite::fromJSON(file.path(r_bundle, "manifest.json"), simplifyVector = FALSE)
    artifacts <- vapply(r_manifest$artifacts, function(entry) entry$path, "")
    stored <- c("model/package.json", "events.json", "runtime-policy.json", artifacts)
    environment <- r_manifest$environment
    verified <- mantra::mantra_verify_bundle(r_bundle)
    result$bundle <- list(
      command = r_manifest$command,
      status = r_manifest$status,
      manifest_identical = identical(
        manifest_without_run(file.path(r_bundle, "manifest.json"), case$volatile),
        manifest_without_run(file.path(cli_bundle, "manifest.json"), case$volatile)
      ),
      files = length(stored),
      files_identical = sum(vapply(stored, function(name) {
        same_file(file.path(r_bundle, name), file.path(cli_bundle, name), case$volatile, removed)
      }, logical(1))),
      frontend = environment$frontend$name,
      argv_recorded = identical(unlist(environment$cli_args), c("mantra", attr(r_value, "argv"))),
      r_bundle_valid = isTRUE(verified$valid)
    )
  }
  result$volatile_keys_removed <- as.list(sort(removed$keys))
  result
}

case_passed <- function(result) {
  is.null(result$error) && isTRUE(result$report_identical) && isTRUE(result$warnings_identical) &&
    all(vapply(result$files, function(file) isTRUE(file$identical), logical(1))) &&
    (is.null(result$bundle) || with(result$bundle, isTRUE(manifest_identical) &&
      files == files_identical && identical(frontend, "mantra-r") && isTRUE(argv_recorded) &&
      isTRUE(r_bundle_valid)))
}

run_parity <- function(root, cli) {
  old <- setwd(root)
  on.exit(setwd(old), add = TRUE)
  scratch <- tempfile("mantra-parity-")
  on.exit(unlink(scratch, recursive = TRUE), add = TRUE)
  cases <- parity_cases()
  results <- lapply(seq_along(cases), function(index) {
    started <- proc.time()[["elapsed"]]
    result <- run_case(cases[[index]], cli, file.path(scratch, sprintf("case-%02d", index)))
    result$seconds <- round(proc.time()[["elapsed"]] - started, 2)
    result$passed <- case_passed(result)
    result
  })
  spec <- mantra::mantra_command_spec()
  commands <- vapply(spec$commands, function(entry) entry$name, "")
  # `schema` is a build tool and an interactive command (`ui`, issue #189) takes the terminal
  # over: neither has an R function, so neither has a parity case. The project commands that
  # write a store (issue #288) record an occurrence id and a time on every call, so two calls
  # never write the same bytes; their R and CLI agreement is the round trip in the package's
  # `test-project.R` (a CLI-built project reopened in R and the reverse), and the ones that
  # only read a store are in the matrix (`extract` writes the revision's bytes to a file).
  # The job commands that write a job directory (issue
  # #289: submit starts a detached supervisor, cancel and reconcile write a file, attach waits)
  # are left out the same way; `list` and `status` read the committed fixture job. `job sync`
  # and `job retrieve` (issue #189, Stage 4) reach a job's site, and `site check` asks a site
  # its answers: a site is not a fixture, so they are held by the remote-execution contract
  # tests (`crates/mantra-cli/tests/remote_jobs.rs`) instead.
  interactive <- vapply(spec$commands, function(entry) isTRUE(entry$interactive), logical(1))
  stateful_project <- setdiff(
    commands[startsWith(commands, "project ")],
    c("project ls", "project show", "project verify", "project runs", "project lineage",
      "project stale", "project extract", "project find", "project starter-kinds")
  )
  stateful_jobs <- setdiff(commands[startsWith(commands, "job ")], c("job list", "job status"))
  # `mantra dsl` (issue #503) is in the binary alone, so R's own listing never names it.
  left_out <- c("schema", commands[interactive], stateful_project, stateful_jobs,
    commands[startsWith(commands, "site ")])
  list(
    schema_version = "mantra.r-cli-parity-report/v1alpha1",
    cli_version = mantra::mantra_command_spec()$version,
    r_package_version = as.character(utils::packageVersion("mantra")),
    r_version = R.version.string,
    commands = setdiff(commands, left_out),
    left_out = left_out,
    uncovered_commands = setdiff(setdiff(commands, left_out), vapply(results, function(r) r$command, "")),
    cases = results
  )
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  stopifnot(length(args) == 3L)
  report <- run_parity(normalizePath(args[[1]]), normalizePath(args[[2]]))
  jsonlite::write_json(report, args[[3]], auto_unbox = TRUE, pretty = TRUE, null = "null", digits = NA)
  failed <- Filter(function(result) !isTRUE(result$passed), report$cases)
  cat(sprintf("%d / %d cases identical\n", length(report$cases) - length(failed), length(report$cases)))
}
