//! What each registered contract's owner contributes to the document service (issue #384): the
//! owner's reader and rules, the context they check against, the command arguments that consume
//! the contract, and its presentation hints. Every function here calls an existing owner; none
//! restates a rule.

use super::*;
use mantra_api::predictive_check::{self as check, DesignRequest};
use mantra_document::catalog::{Consumer, Context, ContextRole, Declared, Entry, Role, Typed};
use mantra_document::check::{CheckReport, DOCUMENT_CHECK_SCHEMA};
use mantra_document::hints::{FieldHint, Hints, Suggest};
use mantra_document::{Diagnostic, Layer};

/// The command arguments that read each contract, by catalog key. `*` is every command with an
/// argument of that id. Every path argument of the command spec is here or in
/// [`NOT_A_DOCUMENT`] (a test holds both ways); an argument that takes a document as text is here
/// under its own command.
pub(crate) const CONSUMERS: &[(&str, &[(&str, &str)])] = &[
    (
        "document-draft",
        &[
            ("document new", "draft"),
            ("document open", "draft"),
            ("document set", "draft"),
            ("document unset", "draft"),
            ("document choose", "draft"),
            ("document insert", "draft"),
            ("document remove", "draft"),
            ("document move", "draft"),
            ("document import", "draft"),
            ("document apply", "draft"),
            ("document status", "draft"),
            ("document export", "draft"),
            ("document prompt", "draft"),
            ("document build", "draft"),
        ],
    ),
    (
        "model-package",
        &[
            ("*", "model"),
            ("*", "model_a"),
            ("*", "model_b"),
            ("frem construct", "package"),
            ("benchmark-fit", "start_package"),
            ("reduce limit", "reduced_package"),
            ("postre decide", "exported_model"),
            // The model a figure's grouping reads occasions from (#441).
            ("*", "grouping_model"),
        ],
    ),
    (
        "events",
        &[
            ("*", "events"),
            ("vpc", "reference_events"),
            ("mie-be", "scenario"),
            ("generate-events", "resample_from"),
            // The events a figure's grouping reads covariates and doses from (#441).
            ("*", "grouping_events"),
        ],
    ),
    (
        "data-binding",
        &[("bind-data", "binding"), ("project add-data", "binding")],
    ),
    ("adppk-import", &[("bind-data", "adppk_request")]),
    (
        "virtual-population-request",
        &[
            ("generate-events", "request"),
            ("project add-data", "request"),
        ],
    ),
    ("unit-definitions", &[("*", "unit_definitions")]),
    ("held-parameter-request", &[("*", "held_request")]),
    (
        "population-prior",
        &[
            ("fit", "population_prior"),
            ("dsl export", "population_prior"),
            ("prior check", "request"),
            ("prior predictive", "request"),
            ("prior policy", "base"),
        ],
    ),
    ("prior-policy", &[("prior policy", "request")]),
    ("model-composition", &[("*", "composition")]),
    ("composition-stage", &[("compose-stage", "request")]),
    ("segmentation-request", &[("*", "segmentation_request")]),
    (
        "ordered-time-request",
        &[("inspect-segmentation", "ordered_time")],
    ),
    ("imm-request", &[("imm", "imm_request")]),
    ("simulation-draws", &[("simulate", "supplied_draws")]),
    (
        "derived-metric-request",
        &[
            ("metrics", "request"),
            ("qsp simulate", "metrics"),
            ("qsp sensitivity", "metrics"),
        ],
    ),
    ("score-definition", &[("score", "definition")]),
    (
        "output-trace-request",
        &[
            ("outputs", "request"),
            ("fit", "output_trace_request"),
            ("dsl fit", "output_trace_request"),
        ],
    ),
    ("decision-request", &[("design", "request")]),
    (
        "experimental-design-request",
        &[("design-sampling", "request")],
    ),
    (
        "mie-bioequivalence-design-request",
        &[("design-mie-be", "request")],
    ),
    (
        "surface-exploration-request",
        &[
            ("explore", "request"),
            ("qsp profile", "exploration"),
            ("qsp sensitivity", "exploration"),
        ],
    ),
    (
        "local-sensitivity-request",
        &[("explore-sensitivity", "request")],
    ),
    (
        "vpc-request",
        &[
            ("vpc", "request"),
            ("project starter-plotset", "vpc_request"),
        ],
    ),
    (
        "categorical-vpc-request",
        &[
            ("vpc", "request"),
            ("project starter-plotset", "vpc_request"),
        ],
    ),
    (
        "survival-vpc-request",
        &[
            ("vpc", "request"),
            ("project starter-plotset", "vpc_request"),
        ],
    ),
    (
        "event-process-vpc-request",
        &[
            ("vpc", "request"),
            ("project starter-plotset", "vpc_request"),
        ],
    ),
    (
        "state-occupancy-vpc-request",
        &[
            ("vpc", "request"),
            ("project starter-plotset", "vpc_request"),
        ],
    ),
    (
        "derived-metric-vpc-request",
        &[
            ("vpc", "request"),
            ("project starter-plotset", "vpc_request"),
        ],
    ),
    ("nca-check-request", &[("nca-check", "request")]),
    ("geometry-request", &[("geometry", "request")]),
    ("identifiability-request", &[("identifiability", "request")]),
    (
        "structural-identifiability-request",
        &[("structural-identifiability", "request")],
    ),
    ("causal-er-request", &[("causal-er", "request")]),
    ("mie-bioequivalence-request", &[("mie-be", "request")]),
    ("model-averaging-request", &[("average-models", "request")]),
    (
        "geometric-residual-request",
        &[("geometric-residuals", "request")],
    ),
    (
        "mmf-request",
        &[("mmf check", "request"), ("mmf build", "request")],
    ),
    (
        "mmf-evidence-plan",
        &[("mmf check", "plan"), ("mmf build", "plan")],
    ),
    (
        "mmf-assessment",
        &[("mmf check", "assessment"), ("mmf build", "assessment")],
    ),
    ("fit-benchmark-request", &[("benchmark-fit", "request")]),
    (
        "parameter-uncertainty-request",
        &[
            ("uncertainty", "request"),
            ("fit", "uncertainty_request"),
            ("dsl fit", "uncertainty_request"),
        ],
    ),
    (
        "occasion-parameter-uncertainty-request",
        &[
            ("uncertainty", "request"),
            ("fit", "uncertainty_request"),
            ("dsl fit", "uncertainty_request"),
        ],
    ),
    (
        "group-parameter-uncertainty-request",
        &[
            ("uncertainty", "request"),
            ("fit", "uncertainty_request"),
            ("dsl fit", "uncertainty_request"),
        ],
    ),
    (
        "group-occasion-parameter-uncertainty-request",
        &[
            ("uncertainty", "request"),
            ("fit", "uncertainty_request"),
            ("dsl fit", "uncertainty_request"),
        ],
    ),
    ("sir-request", &[("sir", "request")]),
    (
        "global-search-request",
        &[
            ("fit", "search_request"),
            ("dsl fit", "search_request"),
            ("model coordinates", "search_request"),
        ],
    ),
    (
        "group-lasso-request",
        &[
            ("fit", "group_lasso_request"),
            ("dsl fit", "group_lasso_request"),
        ],
    ),
    (
        "conventional-trust-region",
        &[
            ("fit", "trust_region_bounds"),
            ("dsl fit", "trust_region_bounds"),
            ("model coordinates", "trust_region_bounds"),
        ],
    ),
    (
        "fit-stage-request",
        &[("fit", "stage_request"), ("dsl fit", "stage_request")],
    ),
    (
        "fisher-rao-request",
        &[
            ("fit", "fisher_rao_request"),
            ("dsl fit", "fisher_rao_request"),
        ],
    ),
    (
        "iterative-two-stage-request",
        &[("fit", "its_request"), ("dsl fit", "its_request")],
    ),
    (
        "saem-request",
        &[("fit", "saem_request"), ("dsl fit", "saem_request")],
    ),
    (
        "importance-sampling-request",
        &[
            ("fit", "importance_request"),
            ("dsl fit", "importance_request"),
        ],
    ),
    (
        "importance-em-request",
        &[
            ("fit", "importance_em_request"),
            ("dsl fit", "importance_em_request"),
        ],
    ),
    (
        "variational-request",
        &[
            ("fit", "variational_request"),
            ("dsl fit", "variational_request"),
        ],
    ),
    (
        "posterior-sampling-request",
        &[("fit", "sampling_request"), ("dsl fit", "sampling_request")],
    ),
    (
        "support-distribution-request",
        &[("fit", "support_request"), ("dsl fit", "support_request")],
    ),
    ("louis-request", &[("information", "louis_request")]),
    ("fit-pipeline-request", &[("fit-pipeline", "request")]),
    ("screening-request", &[("screen-models", "request")]),
    (
        "covariate-screening-request",
        &[("screen-covariates", "request")],
    ),
    (
        "covariate-search-request",
        &[("search-covariates", "request")],
    ),
    ("evaluation-point", &[("evaluate-point", "point")]),
    (
        "held-out-density-request",
        &[("held-out-density", "request")],
    ),
    (
        "occasion-diagnostics-request",
        &[("diagnostics", "occasion_diagnostics_request")],
    ),
    (
        "group-diagnostics-request",
        &[("diagnostics", "group_diagnostics_request")],
    ),
    (
        "group-occasion-diagnostics-request",
        &[("diagnostics", "group_occasion_diagnostics_request")],
    ),
    ("tuning-request", &[("project tune", "request")]),
    (
        "frem-construction-request",
        &[("frem construct", "request")],
    ),
    ("frem-report-request", &[("frem report", "request")]),
    ("frem-prediction-request", &[("frem predict", "request")]),
    (
        "postre-request",
        &[
            ("postre bank", "request"),
            ("postre surface", "request"),
            ("postre select", "request"),
            ("postre stepwise", "request"),
            ("postre lasso", "request"),
            ("postre full-model", "request"),
            ("postre frem", "request"),
            ("postre search", "request"),
            ("postre projpred", "request"),
            ("postre library", "request"),
            ("postre refit", "request"),
            ("postre export", "request"),
            ("postre decide", "request"),
        ],
    ),
    (
        "effect-sample-request",
        &[("propose-effect sample", "request")],
    ),
    (
        "effect-proposal-request",
        &[("propose-effect propose", "request")],
    ),
    (
        "effect-refit-request",
        &[("propose-effect refit", "request")],
    ),
    ("network-edit", &[("model apply-network", "request")]),
    (
        "model-source",
        &[("model expand", "source"), ("*", "model_source")],
    ),
    // `--op` is text, the operations themselves or `@FILE`, not a path.
    (
        "transform-operations",
        &[
            ("project transform", "operations"),
            ("model apply", "operations"),
        ],
    ),
    (
        "network-replay-request",
        &[("propose-effect replay", "request")],
    ),
    (
        "network-proposals",
        &[("propose-effect replay", "proposals")],
    ),
    ("population-description", &[("*", "population")]),
    (
        "aggregation-request",
        &[
            ("aggregate check", "request"),
            ("aggregate moments", "request"),
            ("aggregate evaluate", "request"),
            ("aggregate fit", "request"),
            ("aggregate simulate", "request"),
        ],
    ),
    (
        "qsp-protocol",
        &[
            ("qsp compile", "protocol"),
            ("qsp simulate", "protocol"),
            ("qsp fit", "protocol"),
            ("qsp profile", "protocol"),
            ("qsp cohort", "protocol"),
            ("qsp surrogate-cohort", "protocol"),
            ("qsp abc", "protocol"),
            ("qsp posterior", "protocol"),
            ("qsp pareto", "protocol"),
            ("qsp sensitivity", "protocol"),
            ("reduce trace", "protocol"),
            ("reduce limit", "protocol"),
            ("exchange omex-export", "protocol"),
        ],
    ),
    (
        "reduction-request",
        &[("reduce trace", "request"), ("reduce limit", "request")],
    ),
    ("reduction-limit", &[("reduce limit", "limit")]),
    ("qsp-cohort-request", &[("qsp cohort", "request")]),
    (
        "pbpk-system",
        &[
            ("pbpk compile", "system"),
            ("pbpk audit", "system"),
            ("pbpk trial", "system"),
            ("pbpk population", "system"),
            ("pbpk calibrate", "system"),
            ("pbpk credibility", "system"),
        ],
    ),
    (
        "pbpk-model",
        &[
            ("pbpk compile", "model"),
            ("pbpk audit", "model"),
            ("pbpk trial", "model"),
            ("pbpk population", "model"),
            ("pbpk calibrate", "model"),
            ("pbpk credibility", "model"),
        ],
    ),
    (
        "pbpk-compound",
        &[
            ("pbpk compile", "compounds"),
            ("pbpk audit", "compounds"),
            ("pbpk trial", "compounds"),
            ("pbpk population", "compounds"),
            ("pbpk calibrate", "compounds"),
            ("pbpk credibility", "compounds"),
        ],
    ),
    (
        "pbpk-protocol",
        &[
            ("pbpk audit", "protocol"),
            ("pbpk trial", "protocol"),
            ("pbpk population", "protocol"),
            ("pbpk calibrate", "protocol"),
            ("pbpk credibility", "protocol"),
        ],
    ),
    ("pbpk-population", &[("pbpk population", "population")]),
    ("pbpk-analysis-request", &[("pbpk calibrate", "request")]),
    ("pbpk-credibility-plan", &[("pbpk credibility", "plan")]),
    ("qsp-vpop-request", &[("qsp vpop", "request")]),
    (
        "qsp-surrogate-cohort-request",
        &[("qsp surrogate-cohort", "request")],
    ),
    ("qsp-abc-request", &[("qsp abc", "request")]),
    ("qsp-posterior-request", &[("qsp posterior", "request")]),
    ("qsp-pareto-request", &[("qsp pareto", "request")]),
    (
        "qsp-measurements",
        &[
            ("qsp compile", "measurements"),
            ("qsp simulate", "measurements"),
            ("qsp fit", "measurements"),
            ("qsp profile", "measurements"),
            ("qsp abc", "measurements"),
            ("qsp posterior", "measurements"),
            ("qsp pareto", "measurements"),
            ("exchange omex-export", "measurements"),
            ("pbpk calibrate", "measurements"),
        ],
    ),
    (
        "qsp-calibration-request",
        &[
            ("qsp compile", "request"),
            ("qsp simulate", "request"),
            ("qsp fit", "request"),
            ("qsp profile", "request"),
            ("exchange omex-export", "request"),
        ],
    ),
    (
        "model-discrimination-request",
        &[
            ("discriminate check", "request"),
            ("discriminate apply", "request"),
            ("discriminate study", "request"),
            ("discriminate mapped", "request"),
            ("discriminate parametric", "request"),
            ("discriminate geometry", "request"),
        ],
    ),
    ("execution-profile", &[("*", "profile")]),
    (
        "design-comparison-certificate",
        &[("design-sampling", "certificates")],
    ),
    (
        "plot-spec",
        &[
            ("plot render", "spec"),
            ("plot validate", "spec"),
            ("plot migrate", "spec"),
            ("plot frames", "spec"),
        ],
    ),
    ("plot-theme", &[("project add-theme", "theme")]),
    (
        "plotset",
        &[
            ("project validate-plotset", "plotset"),
            ("project add-plotset", "plotset"),
        ],
    ),
    (
        "vpc-summary",
        &[("plot vpc", "source"), ("plot vpc", "against")],
    ),
    ("nca-check-summary", &[("plot nca-check", "source")]),
];

/// Why a path argument names no registered contract to build, by command and argument id (`*`:
/// any command). `result` arguments read what another command wrote (a report, or the run bundle
/// holding it): read-only artifacts, never authored. `unregistered` arguments read JSON that no
/// registered schema describes yet; the coverage matrix lists them.
pub(crate) const NOT_A_DOCUMENT: &[(&str, &str, &str)] = &[
    // Written, never read.
    ("*", "output", "output"),
    ("*", "report_output", "output"),
    ("bind-data", "provenance_output", "output"),
    ("bind-data", "resolved_binding_output", "output"),
    ("bind-data", "normalized_output", "output"),
    ("*", "out_dir", "directory"),
    ("*", "output_dir", "directory"),
    ("*", "export_dir", "directory"),
    ("*", "figures_dir", "directory"),
    ("*", "draws_output", "output"),
    ("*", "bank_output", "output"),
    ("*", "held_output", "output"),
    ("*", "output_model", "output"),
    ("*", "output_prior", "output"),
    ("*", "output_held", "output"),
    ("*", "uncertainty_output", "output"),
    ("*", "record", "output"),
    ("propose-effect lower", "operations", "output"),
    ("propose-effect refit", "models", "directory"),
    ("propose-effect replay", "journal", "result"),
    ("propose-effect replay", "selected", "output"),
    ("design-mie-be", "studies", "directory"),
    ("project extract", "model_file", "output"),
    ("project export", "archive", "output"),
    ("exchange sbml-import", "certificate", "output"),
    ("exchange sbml-export", "certificate", "output"),
    ("exchange omex-export", "certificate", "output"),
    ("qsp cohort", "ledger", "output"),
    ("pbpk population", "ledger", "output"),
    ("pbpk compile", "certificate", "output"),
    ("pbpk trial", "ledger", "result"),
    ("qsp posterior", "draws", "output"),
    ("qsp surrogate-cohort", "ledger", "output"),
    ("reduce limit", "child", "output"),
    // Stores, directories, archives and executables.
    ("*", "project", "store"),
    ("*", "jobs_root", "store"),
    ("fit", "search_project", "store"),
    ("dsl fit", "search_project", "store"),
    ("*", "dir", "directory"),
    ("project import", "into", "directory"),
    ("project import", "archive", "archive"),
    ("verify-bundle", "bundle_dir", "bundle"),
    ("nca-check", "opnca", "executable"),
    // A rendered figure (SVG or PNG) whose embedded project figure id is read.
    ("project verify-figure", "file", "rendered_figure"),
    ("project resolve-figure", "file", "rendered_figure"),
    // Tables.
    ("bind-data", "source", "csv"),
    ("project add-data", "source", "csv"),
    // An SBML document (issue #329), read by the importer and never a registered contract.
    ("exchange sbml-import", "sbml", "sbml"),
    // A PEtab v2 problem file (issue #329): YAML naming its tables and model.
    ("exchange petab-import", "problem", "petab_problem"),
    // A batch of `mantra model` operations: that command's own file, never a contract here.
    ("*", "to_batch", "model_operations"),
    // A `.mantra` document (issue #503), the text a package is built from.
    ("dsl check", "file", "model_text"),
    ("dsl build", "file", "model_text"),
    ("dsl fit", "file", "model_text"),
    ("dsl builds", "file", "model_text"),
    ("dsl figures", "file", "model_text"),
    ("dsl fmt", "file", "model_text"),
    ("dsl expand", "file", "model_text"),
    // A directory of the project whose `mantra.lua` is meant.
    ("dsl lock", "directory", "directory"),
    ("dsl extensions", "directory", "directory"),
    // The document service's own subjects: any registered contract.
    ("document show", "file", "any_document"),
    ("document check", "file", "any_document"),
    ("document open", "file", "any_document"),
    ("document migrate", "file", "any_document"),
    ("document build", "file", "any_document"),
    // Any JSON value, placed whole: the expert's escape hatch.
    ("document import", "json", "any_json"),
    // A JSON array of a draft's operations (`mantra.document-draft`'s `operations`).
    ("document apply", "ops", "document_operations"),
    // What another command wrote, read back.
    ("*", "bundle", "result"),
    ("*", "build_record", "result"),
    ("*", "fit", "result"),
    ("*", "fit_result", "result"),
    ("reduce limit", "trace", "result"),
    ("*", "upstream_fit", "result"),
    ("*", "resume", "result"),
    ("*", "simulation", "result"),
    ("*", "reference_simulation", "result"),
    ("*", "checkpoint", "result"),
    ("*", "posterior_sample", "result"),
    ("*", "parameter_uncertainty_report", "result"),
    ("*", "support_distribution", "result"),
    ("*", "fit_report", "result"),
    ("*", "calibration", "result"),
    ("*", "bank", "result"),
    ("*", "parent", "result"),
    ("*", "proposal", "result"),
    ("*", "source", "result"),
    ("*", "sources", "result"),
    ("*", "uncertainty", "result"),
    ("*", "points", "result"),
    ("qsp vpop", "ledger", "result"),
    ("qsp simulate", "ledger", "result"),
    ("qsp simulate", "vpop", "result"),
    ("design", "ledger", "result"),
    ("design", "vpop", "result"),
    ("*", "metric", "result"),
    ("*", "against", "result"),
    ("*", "selection", "result"),
    ("*", "report", "result"),
    ("mie-be", "sir_report", "result"),
    ("objective-decomposition", "input", "result"),
    ("propose-effect propose", "samples", "result"),
    ("postre decide", "export", "result"),
    ("postre decide", "reference", "result"),
    ("plot observations", "diagnostics", "result"),
    ("plot observations", "trace", "result"),
    ("plot covariate-effects", "draws", "result"),
    ("project add-build", "build", "directory"),
    ("project add-model", "imported_from", "result"),
    ("project add-model", "certificate", "result"),
    ("project submit", "step", "result"),
    ("project record-attempt", "job", "result"),
    ("fit", "latent_seed", "result"),
    ("dsl fit", "latent_seed", "result"),
    ("outputs", "evaluation", "result"),
    // A flag of `mantra fit` whose document a section of the `.mantra` file writes: refused.
    ("dsl fit", "population_prior", "refused"),
    // JSON a command reads that no registered schema describes yet.
    ("*", "theme_patch", "unregistered"),
    ("project add-theme", "patches", "unregistered"),
    ("model-events", "random_effects", "unregistered"),
    ("design", "point", "unregistered"),
];

/// The category [`NOT_A_DOCUMENT`] gives a path argument, where it gives one: the command's own
/// row first, then the `*` row.
pub(crate) fn not_a_document(command: &str, argument: &str) -> Option<&'static str> {
    NOT_A_DOCUMENT
        .iter()
        .find(|(c, a, _)| *a == argument && *c == command)
        .or_else(|| {
            NOT_A_DOCUMENT
                .iter()
                .find(|(c, a, _)| *a == argument && *c == "*")
        })
        .map(|(_, _, category)| *category)
}

/// How the parser writes an argument of a command: its flag, or a positional's value name. `None`
/// for a `*` row, which is of many commands.
fn written(command: &str, argument: &str) -> Option<String> {
    use clap::CommandFactory;
    static ROOT: std::sync::OnceLock<clap::Command> = std::sync::OnceLock::new();
    let mut found = ROOT.get_or_init(crate::Cli::command);
    for word in command.split(' ') {
        found = found.find_subcommand(word)?;
    }
    let argument = found.get_arguments().find(|a| a.get_id() == argument)?;
    Some(match argument.get_long() {
        Some(long) => format!("--{long}"),
        None => format!("<{}>", argument.get_id().as_str().to_uppercase()),
    })
}

/// Adds the owner's functions, context, consumers and hints to a registered entry.
pub(crate) fn attach(entry: &mut Entry) {
    if let Some((_, consumers)) = CONSUMERS.iter().find(|(key, _)| *key == entry.key) {
        entry.consumers = consumers
            .iter()
            .map(|(command, argument)| Consumer {
                written: written(command, argument),
                ..Consumer::new(command, argument)
            })
            .collect();
    }
    match entry.key.as_str() {
        "model-package" => model_package(entry),
        "events" => events(entry),
        "data-binding" => data_binding(entry),
        "adppk-import" => adppk_import(entry),
        "virtual-population-request" => virtual_population_request(entry),
        "vpc-request" => vpc_family(entry, |v| {
            Ok(DesignOwned::Continuous(serde_json::from_value(v.clone())?))
        }),
        "categorical-vpc-request" => vpc_family(entry, |v| {
            Ok(DesignOwned::Categorical(serde_json::from_value(v.clone())?))
        }),
        "survival-vpc-request" => vpc_family(entry, |v| {
            Ok(DesignOwned::Survival(serde_json::from_value(v.clone())?))
        }),
        "event-process-vpc-request" => vpc_family(entry, |v| {
            Ok(DesignOwned::EventProcess(serde_json::from_value(
                v.clone(),
            )?))
        }),
        "state-occupancy-vpc-request" => {
            vpc_family(entry, |v| {
                Ok(DesignOwned::StateOccupancy(serde_json::from_value(
                    v.clone(),
                )?))
            });
            // It names a chain, not an endpoint.
            entry.hints = Hints::default();
        }
        "derived-metric-vpc-request" => {
            vpc_family(entry, |v| {
                Ok(DesignOwned::Derived(serde_json::from_value(v.clone())?))
            });
            // Its endpoints are named inside its series rules, not in one field.
            entry.hints = Hints::default();
        }
        "plot-spec" => plot_spec(entry),
        "plot-theme" => plot_theme(entry),
        "plotset" => plotset(entry),
        "mie-bioequivalence-request" => mie_bioequivalence(entry),
        "model-averaging-request" => model_averaging(entry),
        "geometric-residual-request" => geometric_residuals(entry),
        "fisher-rao-request" => validated::<fit::FisherRaoTrustRegionPolicy>(entry, |r| {
            r.validate().map_err(|e| e.to_string())
        }),
        "iterative-two-stage-request" => validated::<fit::IterativeTwoStagePolicy>(entry, |r| {
            r.validate().map_err(|e| e.to_string())
        }),
        "saem-request" => {
            validated::<fit::SaemPolicy>(entry, |r| r.validate().map_err(|e| e.to_string()))
        }
        "importance-sampling-request" => validated::<fit::ImportanceSamplingPolicy>(entry, |r| {
            r.validate().map_err(|e| e.to_string())
        }),
        "importance-em-request" => {
            validated::<fit::ImportanceEmPolicy>(entry, |r| r.validate().map_err(|e| e.to_string()))
        }
        "louis-request" => validated::<information::louis::LouisRequest>(entry, |r| {
            r.validate().map_err(|e| e.to_string())
        }),
        "mmf-request" => validated(entry, mantra_api::mmf::MmfRequest::validate),
        "mmf-evidence-plan" => validated(entry, mantra_api::mmf::MmfEvidencePlan::validate),
        "mmf-assessment" => validated(entry, mantra_api::mmf::MmfAssessment::validate),
        "population-prior" => population_prior(entry),
        "transform-operations" => transform_operations(entry),
        _ => {}
    }
}

// ---- helpers ---------------------------------------------------------------------------------

/// An owner's message as a diagnostic. A message that opens with a field path (`plots: ...`,
/// `layers[0].x: ...`) is placed at that field's pointer; any other stays at the root.
fn owner_message(code: &str, layer: Layer, message: &str) -> Diagnostic {
    let (pointer, text) = match message.split_once(": ") {
        Some((path, rest)) if is_field_path(path) => (dotted_pointer(path), rest),
        _ => (String::new(), message),
    };
    Diagnostic::error(code, layer, &pointer, text)
}

fn is_field_path(path: &str) -> bool {
    path.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && path
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '[' | ']'))
}

/// `layers[0].x` as `/layers/0/x`.
fn dotted_pointer(path: &str) -> String {
    let mut tokens = Vec::new();
    for part in path.split('.') {
        match part.find('[') {
            None => tokens.push(part.to_string()),
            Some(open) => {
                tokens.push(part[..open].to_string());
                let mut rest = &part[open..];
                while let Some(stripped) = rest.strip_prefix('[') {
                    let Some(close) = stripped.find(']') else {
                        break;
                    };
                    tokens.push(stripped[..close].to_string());
                    rest = &stripped[close + 1..];
                }
            }
        }
    }
    tokens
        .iter()
        .map(|t| format!("/{}", mantra_document::pointer::escape(t)))
        .collect()
}

fn supplied<'c>(context: &'c Context, name: &str) -> Option<&'c Path> {
    context.supplied.get(name).map(PathBuf::as_path)
}

fn read_supplied(path: &Path) -> std::result::Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))
}

/// A context artifact that could not be read as its role.
fn unreadable(role: &str, message: impl std::fmt::Display) -> Diagnostic {
    Diagnostic::error(
        "context_unreadable",
        Layer::Context,
        "",
        format!("--context {role}: {message}"),
    )
}

/// The model's plan for the population, as the commands compile it: the package's own
/// compilation with series-backed covariates bound to the events' declarations. A refusal is the
/// diagnostic the context layer reports, whole.
#[allow(clippy::result_large_err)]
fn plan_for(
    model_path: &Path,
    events_path: &Path,
) -> std::result::Result<(model::ExecutableModelPlan, data::SegmentedPopulation), Diagnostic> {
    let bytes = read_supplied(model_path).map_err(|e| unreadable("model", e))?;
    let package = model::load_model_package(&bytes)
        .map_err(|e| unreadable("model", e))?
        .package;
    let bytes = read_supplied(events_path).map_err(|e| unreadable("events", e))?;
    let loaded = data::load_event_document(&bytes).map_err(|e| unreadable("events", e))?;
    let population =
        data::compile_event_document(&loaded.document).map_err(|e| unreadable("events", e))?;
    let plan = package.compile().map_err(|e| unreadable("model", e))?;
    let plan = engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
        .map_err(|e| unreadable("model", e))?;
    Ok((plan, population))
}

fn hint(at: &str, label: &str, group: &str, order: i32) -> FieldHint {
    FieldHint {
        at: at.into(),
        label: Some(label.into()),
        group: Some(group.into()),
        order: Some(order),
        ..FieldHint::default()
    }
}

// ---- owners ----------------------------------------------------------------------------------

fn model_package(entry: &mut Entry) {
    entry.declared = Declared::Specialized("mantra model");
    entry.legacy_versions = vec![
        model::V1ALPHA4_MODEL_PACKAGE_SCHEMA.into(),
        model::PREVIOUS_MODEL_PACKAGE_SCHEMA.into(),
        model::LEGACY_MODEL_PACKAGE_SCHEMA.into(),
    ];
    entry.owner.typed = Some(Box::new(|value| {
        let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        let loaded = model::load_model_package(&bytes).map_err(|e| e.to_string())?;
        Ok(Typed {
            notices: loaded
                .migration
                .map(|m| {
                    vec![format!(
                        "read as {} by migrating {} in memory ({} steps)",
                        m.to_schema,
                        m.from_schema,
                        m.applied_steps.len()
                    )]
                })
                .unwrap_or_default(),
        })
    }));
}

fn events(entry: &mut Entry) {
    entry.legacy_versions = vec![
        data::V1ALPHA4_EVENTS_SCHEMA.into(),
        data::PREVIOUS_EVENTS_SCHEMA.into(),
        data::OLDER_EVENTS_SCHEMA.into(),
        data::LEGACY_EVENTS_SCHEMA.into(),
    ];
    entry.owner.typed = Some(Box::new(|value| {
        let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        let loaded = data::load_event_document(&bytes).map_err(|e| e.to_string())?;
        let mut notices = Vec::new();
        if loaded.migration.source_version != loaded.migration.target_version {
            notices.push(format!(
                "read as {} by migrating {} in memory",
                loaded.migration.target_version, loaded.migration.source_version
            ));
        }
        Ok(Typed { notices })
    }));
    entry.owner.standalone = Some(Box::new(|value| {
        let Ok(bytes) = serde_json::to_vec(value) else {
            return Vec::new();
        };
        match data::load_event_document(&bytes)
            .and_then(|loaded| data::compile_event_document(&loaded.document))
        {
            Ok(_) => Vec::new(),
            Err(e) => vec![owner_message(
                "events_invalid",
                Layer::Standalone,
                &e.to_string(),
            )],
        }
    }));
}

/// The definitions document supplied as context, or the diagnostic of one that does not read.
type SuppliedDefinitions =
    std::result::Result<Option<types::unit_definitions::UnitDefinitions>, Box<Diagnostic>>;

fn adppk_import(entry: &mut Entry) {
    entry.context = vec![
        ContextRole::new(
            "data",
            "the ADPPK-shaped CSV the request imports: imported in memory, nothing written \
             (columns, codes, every row's state and every refusal)",
        ),
        ContextRole::new(
            "unit_definitions",
            "the mantra.unit-definitions document the request names by digest",
        ),
    ];
    entry.owner.standalone = Some(Box::new(|value| {
        let Ok(request) = serde_json::from_value::<data::adppk::AdppkImportRequest>(value.clone())
        else {
            return Vec::new();
        };
        if let Some(named) = &request.unit_definitions {
            return vec![Diagnostic::notice(
                "needs_context",
                Layer::Standalone,
                "/unit_definitions",
                format!(
                    "the request names unit definitions {}; its rules are checked with \
                     --context unit_definitions=PATH",
                    named.digest
                ),
            )];
        }
        match request.validate(None) {
            Ok(()) => Vec::new(),
            Err(e) => vec![owner_message(
                "adppk_request_invalid",
                Layer::Standalone,
                &e,
            )],
        }
    }));
    entry.owner.context = Some(Box::new(|value, context| {
        let request = serde_json::from_value::<data::adppk::AdppkImportRequest>(value.clone())
            .map_err(|e| e.to_string())?;
        let definitions: SuppliedDefinitions = match supplied(context, "unit_definitions") {
            None => Ok(None),
            Some(path) => serde_json::from_slice(&read_supplied(path)?)
                .map(Some)
                .map_err(|e| Box::new(unreadable("unit_definitions", e))),
        };
        let definitions = match definitions {
            Ok(definitions) => definitions,
            Err(diagnostic) => return Ok(vec![*diagnostic]),
        };
        let Some(path) = supplied(context, "data") else {
            return Ok(match request.validate(definitions.as_ref()) {
                Ok(()) => Vec::new(),
                Err(e) => vec![owner_message("adppk_request_invalid", Layer::Context, &e)],
            });
        };
        let outcome = data::adppk::import(&request, &read_supplied(path)?, definitions.as_ref());
        Ok(outcome
            .report
            .refusals
            .iter()
            .map(|refusal| {
                let row = refusal
                    .row
                    .map_or(String::new(), |row| format!("data row {row}: "));
                owner_message(
                    refusal.rule.id(),
                    Layer::Context,
                    &format!("{row}{}", refusal.message),
                )
            })
            .collect())
    }));
}

fn virtual_population_request(entry: &mut Entry) {
    use engine::virtual_population::VirtualPopulationRequest;
    entry.context = vec![ContextRole::new(
        "model",
        "the model the events are for: it is given every covariate it reads with a compatible \
         type and unit, accepts each dose and declares each endpoint",
    )];
    entry.owner.standalone = Some(Box::new(|value| {
        let Ok(request) = serde_json::from_value::<VirtualPopulationRequest>(value.clone()) else {
            return Vec::new();
        };
        match request.validate() {
            Ok(()) => Vec::new(),
            Err(e) => vec![owner_message(
                "virtual_population_invalid",
                Layer::Standalone,
                &e.to_string(),
            )],
        }
    }));
    entry.owner.context = Some(Box::new(|value, context| {
        let request = serde_json::from_value::<VirtualPopulationRequest>(value.clone())
            .map_err(|e| e.to_string())?;
        let Some(path) = supplied(context, "model") else {
            return Ok(Vec::new());
        };
        let plan = model::load_model_package(&read_supplied(path)?)
            .and_then(|loaded| loaded.package.compile());
        let plan = match plan {
            Ok(plan) => plan,
            Err(e) => return Ok(vec![unreadable("model", e)]),
        };
        Ok(match request.validate_against(&plan) {
            Ok(()) => engine::virtual_population::covariate_units_not_compared(&plan)
                .into_iter()
                .map(|id| {
                    Diagnostic::notice(
                        "covariate_unit_not_compared",
                        Layer::Context,
                        "",
                        format!("the model reads covariate `{id}` and states no unit for it"),
                    )
                })
                .collect(),
            Err(e) => vec![owner_message(
                "virtual_population_not_for_model",
                Layer::Context,
                &e.to_string(),
            )],
        })
    }));
}

fn data_binding(entry: &mut Entry) {
    entry.legacy_versions = vec![data::PREVIOUS_DATA_BINDING_SCHEMA.into()];
    entry.context = vec![
        ContextRole::new(
            "data",
            "the CSV the profile binds: bound in memory, nothing written (headers, ambiguous \
             simultaneous events, contradictory record states)",
        ),
        ContextRole::new(
            "unit_definitions",
            "the mantra.unit-definitions document the profile names by digest",
        ),
    ];
    entry.owner.standalone = Some(Box::new(|value| {
        let Ok(profile) = serde_json::from_value::<data::DataBindingProfile>(value.clone()) else {
            return Vec::new();
        };
        if let Some(named) = &profile.unit_definitions {
            // The profile's rules include its pairing with the document it names: they are
            // checked with that document, in the context layer.
            return vec![Diagnostic::notice(
                "needs_context",
                Layer::Standalone,
                "/unit_definitions",
                format!(
                    "the profile names unit definitions {}; its rules are checked with \
                     --context unit_definitions=PATH",
                    named.digest
                ),
            )];
        }
        match profile.validate() {
            Ok(()) => Vec::new(),
            Err(e) => vec![owner_message(
                "binding_invalid",
                Layer::Standalone,
                &e.to_string(),
            )],
        }
    }));
    entry.owner.context = Some(Box::new(|value, context| {
        let profile = serde_json::from_value::<data::DataBindingProfile>(value.clone())
            .map_err(|e| e.to_string())?;
        let definitions = match supplied(context, "unit_definitions") {
            None => None,
            Some(path) => {
                let bytes = read_supplied(path)?;
                match serde_json::from_slice::<types::unit_definitions::UnitDefinitions>(&bytes) {
                    Ok(document) => Some(document),
                    Err(e) => return Ok(vec![unreadable("unit_definitions", e)]),
                }
            }
        };
        let mut out = Vec::new();
        if profile.unit_definitions.is_some() || definitions.is_some() {
            let checked = types::unit_definitions::ResolvedUnitDefinitions::from_optional(
                definitions.as_ref(),
            )
            .map_err(|e| e.to_string())
            .and_then(|resolved| profile.validate_with(&resolved).map_err(|e| e.to_string()));
            if let Err(message) = checked {
                out.push(owner_message("binding_invalid", Layer::Context, &message));
            }
        }
        if let Some(path) = supplied(context, "data") {
            let source = read_supplied(path)?;
            let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
            let outcome = data::bind_csv_profile_bytes_with_definitions(
                &bytes,
                &source,
                definitions.as_ref(),
            );
            for diagnostic in &outcome.report.diagnostics {
                if diagnostic.status == types::Status::Ok {
                    continue;
                }
                let mut message = diagnostic.message.clone();
                if !diagnostic.context.is_empty() {
                    let detail: Vec<String> = diagnostic
                        .context
                        .iter()
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect();
                    message = format!("{message} ({})", detail.join(", "));
                }
                out.push(match diagnostic.status {
                    types::Status::Warning => {
                        Diagnostic::notice(&diagnostic.code, Layer::Context, "", message)
                    }
                    _ => Diagnostic::error(&diagnostic.code, Layer::Context, "", message),
                });
            }
            if outcome.document.is_none() && !out.iter().any(Diagnostic::is_error) {
                out.push(Diagnostic::error(
                    "binding_failed",
                    Layer::Context,
                    "",
                    "the data did not bind",
                ));
            }
        }
        Ok(out)
    }));
    entry.hints = Hints::default()
        .field(hint("/schema_version", "Contract version", "identity", 0))
        .field(hint("/id", "Profile id", "identity", 1))
        .field(hint("/columns", "Columns", "columns", 10))
        .field(hint("/units", "Units", "units", 20))
        .field(hint("/timeline", "Timeline", "time", 30));
    for column in [
        "id",
        "time",
        "evid",
        "amt",
        "dv",
        "mdv",
        "cens",
        "cens_direction",
        "compartment",
        "dur",
        "rate",
        "route",
        "endpoint",
        "lloq",
        "uloq",
        "order",
        "nominal_time",
        "addl",
        "ii",
        "exclusion_reason",
    ] {
        entry.hints.fields.push(FieldHint {
            at: format!("/columns/{column}"),
            group: Some("columns".into()),
            suggest: Some(Suggest::CsvHeader),
            ..FieldHint::default()
        });
    }
}

/// A VPC request of one family, read.
enum DesignOwned {
    Continuous(check::vpc::VpcRequest),
    Categorical(check::categorical::CategoricalVpcRequest),
    Survival(check::survival::SurvivalVpcRequest),
    EventProcess(check::event_process::EventProcessVpcRequest),
    Derived(check::derived::DerivedMetricVpcRequest),
    StateOccupancy(check::state_occupancy::StateOccupancyVpcRequest),
}

impl DesignOwned {
    fn problems(&self) -> Vec<String> {
        match self {
            Self::Continuous(r) => r.problems(),
            Self::Categorical(r) => r.problems(),
            Self::Survival(r) => r.problems(),
            Self::EventProcess(r) => r.problems(),
            Self::Derived(r) => r.problems(),
            Self::StateOccupancy(r) => r.problems(),
        }
    }

    fn request(&self) -> DesignRequest<'_> {
        match self {
            Self::Continuous(r) => DesignRequest::Continuous(r),
            Self::Categorical(r) => DesignRequest::Categorical(r),
            Self::Survival(r) => DesignRequest::Survival(r),
            Self::EventProcess(r) => DesignRequest::EventProcess(r),
            Self::Derived(r) => DesignRequest::Derived(r),
            Self::StateOccupancy(r) => DesignRequest::StateOccupancy(r),
        }
    }
}

type DesignReader = fn(&Value) -> std::result::Result<DesignOwned, serde_json::Error>;

fn vpc_family(entry: &mut Entry, read: DesignReader) {
    entry.context = vec![
        ContextRole::new(
            "model",
            "the model the check is of (the fitted model's package)",
        ),
        ContextRole::new("events", "the observed events the check compares"),
    ];
    entry.owner.standalone = Some(Box::new(move |value| match read(value) {
        Ok(request) => request
            .problems()
            .iter()
            .map(|p| owner_message("request_invalid", Layer::Standalone, p))
            .collect(),
        Err(_) => Vec::new(),
    }));
    entry.owner.context = Some(Box::new(move |value, context| {
        let request = read(value).map_err(|e| e.to_string())?;
        let (Some(model_path), Some(events_path)) =
            (supplied(context, "model"), supplied(context, "events"))
        else {
            return Ok(vec![Diagnostic::error(
                "context_incomplete",
                Layer::Context,
                "",
                "a VPC request is checked against its model and its events together: give \
                 --context model=PATH and --context events=PATH",
            )]);
        };
        let (plan, population) = match plan_for(model_path, events_path) {
            Ok(both) => both,
            Err(d) => return Ok(vec![d]),
        };
        Ok(
            match check::check_design(&plan, &population, request.request()) {
                Ok(_) => Vec::new(),
                Err(message) => vec![owner_message(
                    "design_incompatible",
                    Layer::Context,
                    &message,
                )],
            },
        )
    }));
    entry.hints = Hints::default().field(FieldHint {
        at: "/endpoint".into(),
        suggest: Some(Suggest::ModelEndpoints),
        ..FieldHint::default()
    });
}

fn plot_spec(entry: &mut Entry) {
    entry.legacy_versions = vec![plot::v1alpha1::PLOT_SPEC_V1ALPHA1.into()];
    entry.owner.typed = Some(Box::new(|value| {
        let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        let migrated = value.get("schema_version").and_then(Value::as_str)
            == Some(plot::v1alpha1::PLOT_SPEC_V1ALPHA1);
        match plot::read_figure(&bytes, mantra_api::plot_render::SUPPORTED_CAPABILITIES) {
            // A figure whose content breaks the specification is read: its problems are the
            // standalone layer's.
            Ok(_) | Err(plot::ReadError::Invalid(_)) => Ok(Typed {
                notices: if migrated {
                    vec![format!(
                        "read as {} by migrating {} in memory",
                        plot::PLOT_SPEC_SCHEMA,
                        plot::v1alpha1::PLOT_SPEC_V1ALPHA1
                    )]
                } else {
                    Vec::new()
                },
            }),
            Err(e) => Err(e.to_string()),
        }
    }));
    entry.owner.standalone = Some(Box::new(|value| {
        let Ok(bytes) = serde_json::to_vec(value) else {
            return Vec::new();
        };
        match plot::read_figure(&bytes, mantra_api::plot_render::SUPPORTED_CAPABILITIES) {
            Err(plot::ReadError::Invalid(problems)) => problems
                .iter()
                .map(|p| {
                    let pointer = if is_field_path(&p.path) {
                        dotted_pointer(&p.path)
                    } else {
                        String::new()
                    };
                    let message = if pointer.is_empty() && !p.path.is_empty() {
                        format!("{}: {}", p.path, p.message)
                    } else {
                        p.message.clone()
                    };
                    Diagnostic::error("figure_invalid", Layer::Standalone, &pointer, message)
                })
                .collect(),
            _ => Vec::new(),
        }
    }));
    entry.owner.migrate = Some(Box::new(|value| {
        let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        let figure = plot::read_figure(&bytes, mantra_api::plot_render::SUPPORTED_CAPABILITIES)
            .map_err(|e| e.to_string())?;
        serde_json::to_value(figure).map_err(|e| e.to_string())
    }));
}

fn plot_theme(entry: &mut Entry) {
    entry.owner.standalone = Some(Box::new(|value| {
        match serde_json::from_value::<plot::Theme>(value.clone()) {
            Ok(theme) => theme
                .problems()
                .iter()
                .map(|p| owner_message("theme_invalid", Layer::Standalone, p))
                .collect(),
            Err(_) => Vec::new(),
        }
    }));
}

fn plotset(entry: &mut Entry) {
    entry.context = vec![ContextRole::new(
        "project",
        "the project store the plotset is recorded in: its theme, runs and attempts resolved \
         there, nothing written",
    )];
    entry.owner.standalone = Some(Box::new(|value| {
        match serde_json::from_value::<project::Plotset>(value.clone()) {
            Ok(document) => crate::figure_cli::check_plotset(&document)
                .problems
                .iter()
                .map(|p| owner_message("plotset_invalid", Layer::Standalone, p))
                .collect(),
            Err(_) => Vec::new(),
        }
    }));
    entry.owner.context = Some(Box::new(|value, context| {
        let document =
            serde_json::from_value::<project::Plotset>(value.clone()).map_err(|e| e.to_string())?;
        let Some(root) = supplied(context, "project") else {
            return Ok(Vec::new());
        };
        let store = match project::Store::open(root) {
            Ok(store) => store,
            Err(e) => return Ok(vec![unreadable("project", e)]),
        };
        // `prepare_plotset` resolves and stamps in memory; nothing is recorded.
        let recorder = project::Recorder {
            agent: project::Agent {
                frontend: "mantra".into(),
                user: None,
            },
            recorded_at: "1970-01-01T00:00:00Z".into(),
        };
        Ok(
            match project::figures::prepare_plotset(&store, document, None, &recorder) {
                Ok(_) => Vec::new(),
                Err(e) => vec![owner_message(
                    "plotset_unresolved",
                    Layer::Context,
                    &e.to_string(),
                )],
            },
        )
    }));
}

fn mie_bioequivalence(entry: &mut Entry) {
    entry.owner.standalone = Some(Box::new(|value| {
        match serde_json::from_value::<mantra_api::evidence::mie_be::MieBeRequest>(value.clone()) {
            Ok(request) => match request.validate() {
                Ok(()) => Vec::new(),
                Err(e) => vec![owner_message(
                    "request_invalid",
                    Layer::Standalone,
                    &e.to_string(),
                )],
            },
            Err(_) => Vec::new(),
        }
    }));
}

/// A contract whose own `validate` is its whole standalone layer. The pins between a request, its
/// plan and an assessment need the other files' bytes, which `mantra mmf check` reads.
fn validated<T: serde::de::DeserializeOwned + 'static>(
    entry: &mut Entry,
    validate: fn(&T) -> Result<(), String>,
) {
    entry.owner.standalone = Some(Box::new(move |value| {
        // A value that is not the contract is the schema layer's finding.
        match serde_json::from_value::<T>(value.clone()).map(|document| validate(&document)) {
            Ok(Err(message)) => vec![owner_message(
                "request_invalid",
                Layer::Standalone,
                &message,
            )],
            Ok(Ok(())) | Err(_) => Vec::new(),
        }
    }));
}

fn geometric_residuals(entry: &mut Entry) {
    use mantra_api::geometric_residuals::GeometricResidualRequest;
    entry.owner.standalone = Some(Box::new(|value| {
        // A body that does not deserialize is the schema layer's to report.
        let Ok(request) = serde_json::from_value::<GeometricResidualRequest>(value.clone()) else {
            return Vec::new();
        };
        match request.validate() {
            Ok(()) => Vec::new(),
            Err(e) => vec![owner_message(
                "request_invalid",
                Layer::Standalone,
                &e.to_string(),
            )],
        }
    }));
}

fn model_averaging(entry: &mut Entry) {
    entry.owner.standalone = Some(Box::new(|value| {
        match serde_json::from_value::<mantra_api::averaging::ModelAveragingRequest>(value.clone())
        {
            Ok(request) => match request.validate() {
                Ok(()) => Vec::new(),
                Err(e) => vec![owner_message(
                    "request_invalid",
                    Layer::Standalone,
                    &e.to_string(),
                )],
            },
            Err(_) => Vec::new(),
        }
    }));
}

fn population_prior(entry: &mut Entry) {
    entry.context = vec![ContextRole::new(
        "model",
        "the model whose parameters the prior's factors name",
    )];
    entry.owner.context = Some(Box::new(|value, context| {
        let document =
            serde_json::from_value::<fit::population_prior::PopulationPriorDocument>(value.clone())
                .map_err(|e| e.to_string())?;
        let Some(path) = supplied(context, "model") else {
            return Ok(Vec::new());
        };
        let package = match read_supplied(path)
            .and_then(|b| model::load_model_package(&b).map_err(|e| e.to_string()))
        {
            Ok(loaded) => loaded.package,
            Err(e) => return Ok(vec![unreadable("model", e)]),
        };
        let plan = match package.compile() {
            Ok(plan) => plan,
            Err(e) => return Ok(vec![unreadable("model", e)]),
        };
        Ok(
            match fit::population_prior::check_population_prior(&document, &plan) {
                Ok(_) => Vec::new(),
                Err(e) => vec![owner_message(
                    "prior_incompatible",
                    Layer::Context,
                    &e.to_string(),
                )],
            },
        )
    }));
}

fn transform_operations(entry: &mut Entry) {
    use mantra_api::authoring::{apply_operations, package_document, Gate};
    entry.context = vec![ContextRole::new(
        "model",
        "the model package the operations would apply to, in memory, held to what `project transform` holds a revision to: the result compiles and differs",
    )];
    entry.owner.standalone = Some(Box::new(|value| {
        if value.as_array().is_none_or(|list| !list.is_empty()) {
            return Vec::new();
        }
        // An empty list is refused before the package is read, in the owner's words.
        apply_operations(&[], &[], Gate::Compile)
            .err()
            .map(|e| Diagnostic::error("operations_empty", Layer::Standalone, "", e.message))
            .into_iter()
            .collect()
    }));
    entry.owner.context = Some(Box::new(|value, context| {
        let operations: Vec<mantra_api::authoring::TransformOperation> =
            serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        let Some(path) = supplied(context, "model") else {
            return Ok(Vec::new());
        };
        // An empty list is the standalone layer's finding.
        if operations.is_empty() {
            return Ok(Vec::new());
        }
        let bytes = match read_supplied(path) {
            Ok(bytes) => bytes,
            Err(e) => return Ok(vec![unreadable("model", e)]),
        };
        if let Err(e) = package_document(&bytes, Gate::Compile) {
            return Ok(vec![unreadable("model", e)]);
        }
        // The gate `project transform` records under, on a copy in memory.
        Ok(match apply_operations(&bytes, &operations, Gate::Compile) {
            Ok(_) => Vec::new(),
            Err(e) => vec![Diagnostic::error(
                "operation_refused",
                Layer::Context,
                &e.operation.map(|n| format!("/{n}")).unwrap_or_default(),
                e.message,
            )],
        })
    }));
}

/// The service's own contracts.
pub(crate) fn service_entries() -> Result<Vec<Entry>> {
    // Collected once, as `registrations` collects its own.
    [
        document_catalog_reg::<CheckReport>(
            Role::Output,
            "document-check",
            DOCUMENT_CHECK_SCHEMA,
            "MANTRA document check",
        ),
        document_catalog_reg::<mantra_document::view::View>(
            Role::Output,
            "document-view",
            mantra_document::view::DOCUMENT_VIEW_SCHEMA,
            "MANTRA document view",
        ),
        document_catalog_reg::<mantra_document::catalog::CatalogListing>(
            Role::Output,
            "document-catalog",
            mantra_document::catalog::DOCUMENT_CATALOG_SCHEMA,
            "MANTRA document catalog",
        ),
        document_catalog_reg::<mantra_document::draft::Draft>(
            Role::Both,
            "document-draft",
            mantra_document::draft::DOCUMENT_DRAFT_SCHEMA,
            "MANTRA document draft",
        )
        .map(|mut entry| {
            entry.declared = Declared::ReadOnly(
                "written by `mantra document new` or `open` and changed by its operations",
            );
            entry
        }),
        document_catalog_reg::<mantra_document::status::EditReport>(
            Role::Output,
            "document-edit",
            mantra_document::status::DOCUMENT_EDIT_SCHEMA,
            "MANTRA document edit",
        ),
        document_catalog_reg::<mantra_document::status::Status>(
            Role::Output,
            "document-status",
            mantra_document::status::DOCUMENT_STATUS_SCHEMA,
            "MANTRA document status",
        ),
        document_catalog_reg::<mantra_document::guided::Prompt>(
            Role::Output,
            "document-prompt",
            mantra_document::guided::DOCUMENT_PROMPT_SCHEMA,
            "MANTRA document guided-entry step",
        ),
        document_catalog_reg::<mantra_document::status::ExportReport>(
            Role::Output,
            "document-export",
            mantra_document::status::DOCUMENT_EXPORT_SCHEMA,
            "MANTRA document export",
        ),
    ]
    .into_iter()
    .map(|entry| {
        entry.map(|mut entry| {
            attach(&mut entry);
            entry
        })
    })
    .collect()
}

fn document_catalog_reg<T: JsonSchema + serde::de::DeserializeOwned + 'static>(
    role: Role,
    key: &str,
    id: &str,
    title: &str,
) -> Result<Entry> {
    let schema = contract_schema::<T>(id, title)?;
    let mut entry = Entry::new(key, role, std::any::type_name::<T>(), schema);
    entry.deserialize = Some(Box::new(|value| {
        serde_json::from_value::<T>(value.clone())
            .map(|_| Typed::default())
            .map_err(|error| error.to_string())
    }));
    Ok(entry)
}
