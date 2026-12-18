# Workflow 7 of the end-to-end project example (issue #274): a fresh R process reopens the project
# the CLI built, resolves the selected model by its decision's name, writes its exact bytes, extends
# it with a recorded transformation and submits a downstream simulation of the extension on the
# corrected data cut. Nothing from the session that built the project is loaded.
#
#   Rscript validation/project_example/workflow7.R PROJECT OUT.json
#
# `validation/scripts/project_example.py` runs it and holds the CLI to what it recorded.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
project <- args[[1]]
out <- args[[2]]
suppressMessages(library(mantra))

# The decision names the selected attempt; its analysis names the revision.
decision <- mantra_project_show(project = project, id = "selected")$manifest
stopifnot(identical(decision$outcome$kind, "selected"))
attempt <- mantra_project_show(project = project, id = decision$outcome$attempt_id)$manifest
analysis <- mantra_project_show(project = project, id = attempt$analysis_id)$manifest
selected <- analysis$model
lineage <- mantra_project_lineage(project = project, revision = selected)
stopifnot(identical(lineage$revision$derivation, "initialized_from"))

# The complete model, byte for byte what the store holds under its digest.
path <- tempfile(fileext = ".json")
extracted <- mantra_project_extract(project = project, revision = selected, model_file = path)
hex <- extracted$model$digest$hex
object <- file.path(project, "objects", "sha256", substr(hex, 1, 2), hex)
same <- identical(readBin(path, "raw", file.info(path)$size), readBin(object, "raw", file.info(object)$size))

# Extend it: a proportional residual error in place of the combined one.
operation <- '{"kind": "set_residual_error", "endpoint": "DV", "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}'
extended <- mantra_project_transform(
  project = project, revision = selected, operations = operation,
  note = "the selected model with a proportional residual error, for a downstream simulation",
  name = "r-extended"
)
stopifnot(identical(extended$derivation$kind, "transformed_from"))

# A downstream simulation of the extension on the corrected cut, as a project job.
mantra_project_new_step(
  project = project, name = "r-simulate", revision = "r-extended", view = "trial-corrected",
  command = "simulate", args = c("--seed", "11")
)
simulation <- mantra_project_submit(step = file.path(project, "steps", "r-simulate"), wait = TRUE)

jsonlite::write_json(
  list(
    selected_revision = selected,
    extracted_digest_matches = same,
    extended_revision = extended$revision_id,
    simulation_attempt = simulation$attempt_id,
    simulation_state = simulation$execution$state
  ),
  out,
  auto_unbox = TRUE, pretty = TRUE
)
