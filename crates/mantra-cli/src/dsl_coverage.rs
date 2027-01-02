//! What a `.mantra` document can say of what MANTRA reads (issue #503): `mantra dsl reference
//! --coverage`, kept as `docs/model-text-coverage.md`. Every contract a person writes, every
//! operation that changes a model and every command has its place in a document or the reason it has
//! none. What has neither fails the tests here, so a new request or a new builder needs a decision in
//! the change that adds it.

use super::document_catalog::catalog;
use mantra_document::catalog::Role;
use mantra_model_text::{Takes, SETTINGS};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// Where a document says something, or why it does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Said {
    /// The sections or rows that say it.
    Here(&'static str),
    /// A recipe runs it, in a build that names it.
    Recipe(&'static str),
    /// Nothing does, and why.
    No(&'static str),
}

const AFTER: &str =
    "asks for an analysis of a model or a fit; its own file, by `mantra document new`";
const DATA: &str = "describes data or makes it; a document names the events alone";
const OTHER_MODEL: &str = "describes a QSP or PBPK study, from which its own command makes a package; export that package";
const PROJECT: &str = "belongs to a project, a figure or a site, and to no model";
const EDITS: &str = "edits a package by steps; a document says the result";

/// The contracts a person writes that are no setting of a fit. A setting's are found by its flag.
const CONTRACTS: &[(Said, &[&str])] = &[
    (Said::Here("the model's own sections"), &["model-package"]),
    (Said::Here("`Composition`"), &["model-composition"]),
    (Said::Here("`Data`, by its file"), &["events"]),
    (Said::Here("a document that begins with `Plot`"), &["plot-spec"]),
    (Said::Here("`Held parameters`"), &["held-parameter-request"]),
    (Said::Here("`Population prior`"), &["population-prior"]),
    (Said::Recipe("`Expand model`"), &["model-source"]),
    (Said::Recipe("`Construct FREM`"), &["frem-construction-request"]),
    (Said::Here("`Unit definitions`, as the package embeds them"), &["unit-definitions"]),
    (
        Said::No("is a document of its own about another, kept as JSON"),
        &["document-draft", "step-analysis", "ui-agent-response"],
    ),
    (
        Said::No(EDITS),
        &["transform-operations", "network-edit", "network-proposals"],
    ),
    (
        Said::No("gives a composition's fit its stages, from fits that were made; `mantra compose-stage`"),
        &["composition-stage"],
    ),
    (
        Said::No("orders several fits; `mantra fit-pipeline` reads it beside the package of a build"),
        &["fit-pipeline-request"],
    ),
    (
        Said::No("makes a population prior from a policy and a prior; `mantra prior policy` writes the prior"),
        &["prior-policy"],
    ),
    (
        Said::No(DATA),
        &[
            "data-binding",
            "adppk-import",
            "virtual-population-request",
            "population-description",
            "simulation-draws",
        ],
    ),
    (
        Said::No(OTHER_MODEL),
        &[
            "qsp-protocol",
            "qsp-measurements",
            "pbpk-system",
            "pbpk-compound",
            "pbpk-model",
            "pbpk-protocol",
            "pbpk-population",
            "pbpk-analysis-request",
            "pbpk-credibility-plan",
        ],
    ),
    (
        Said::No(PROJECT),
        &[
            "tuning-request",
            "plot-theme",
            "plotset",
            "execution-profile",
            "mmf-request",
            "mmf-evidence-plan",
            "mmf-assessment",
        ],
    ),
    (
        Said::No(AFTER),
        &[
            "identifiability-request",
            "structural-identifiability-request",
            "effect-sample-request",
            "effect-proposal-request",
            "effect-refit-request",
            "network-replay-request",
            "aggregation-request",
            "qsp-calibration-request",
            "qsp-cohort-request",
            "qsp-surrogate-cohort-request",
            "qsp-abc-request",
            "qsp-posterior-request",
            "qsp-pareto-request",
            "qsp-vpop-request",
            "reduction-request",
            "reduction-limit",
            "model-discrimination-request",
            "causal-er-request",
            "postre-request",
            "held-out-density-request",
            "evaluation-point",
            "mie-bioequivalence-request",
            "mie-bioequivalence-design-request",
            "model-averaging-request",
            "geometric-residual-request",
            "fit-benchmark-request",
            "geometry-request",
            "derived-metric-request",
            "decision-request",
            "surface-exploration-request",
            "local-sensitivity-request",
            "experimental-design-request",
            "sir-request",
            "occasion-diagnostics-request",
            "group-diagnostics-request",
            "group-occasion-diagnostics-request",
            "ordered-time-request",
            "imm-request",
            "screening-request",
            "screening-catalog",
            "covariate-screening-request",
            "covariate-search-request",
            "frem-report-request",
            "frem-prediction-request",
            "vpc-request",
            "categorical-vpc-request",
            "state-occupancy-vpc-request",
            "survival-vpc-request",
            "event-process-vpc-request",
            "derived-metric-vpc-request",
            "score-definition",
            "nca-check-request",
            "louis-request",
        ],
    ),
];

/// The operations of `mantra model`, by the sections that say what each leaves in a package.
const OPERATIONS: &[(Said, &[&str])] = &[
    (
        Said::Recipe("`Add lumped occasion variability`"),
        &["add_iov_lumped"],
    ),
    (Said::Recipe("`Create network`"), &["add_network"]),
    (
        Said::Here("`Network`, with its weights"),
        &["apply_network"],
    ),
    (
        Said::Here("`Structural parameters` and the other parameter sections"),
        &[
            "add_parameter",
            "set_parameter",
            "remove_parameter",
            "set_initial",
        ],
    ),
    (
        Said::Here("`Subject variability`, `Variability`"),
        &[
            "add_random_effect",
            "remove_random_effect",
            "set_covariance",
            "set_block_structure",
            "set_block_level",
            "add_occasion_effect",
        ],
    ),
    (
        Said::Here("`Individual parameters`"),
        &[
            "add_individual",
            "set_expression",
            "remove_individual",
            "add_covariate_effect",
            "add_covariate_term",
        ],
    ),
    (
        Said::Here("`Component`, `Differential equations`"),
        &[
            "set_component",
            "add_peripheral",
            "add_reaction",
            "remove_reaction",
            "derive_derivatives",
            "add_assignment",
            "remove_assignment",
            "add_process_noise",
            "remove_process_noise",
        ],
    ),
    (
        Said::Here("`Observe`"),
        &["add_endpoint", "remove_endpoint", "set_residual_error"],
    ),
    (
        Said::Here("`Inputs`, `Outputs`"),
        &["add_output", "remove_output", "add_input", "remove_input"],
    ),
    (
        Said::Here("`Hidden Markov chain`"),
        &["add_hidden_chain", "remove_hidden_chain"],
    ),
    (
        Said::Here("`Spatial field`"),
        &["add_spatial_field", "remove_spatial_field"],
    ),
    (
        Said::Here("`Model event`, `Model event register`"),
        &[
            "add_model_event_rule",
            "remove_model_event_rule",
            "add_model_event_register",
            "remove_model_event_register",
        ],
    ),
    (Said::Here("`Covariates`"), &["set_covariate_imputation"]),
    (Said::Here("`Dose values`"), &["set_dose_value"]),
    (
        Said::Here("`Parameter relation`"),
        &["relate_parameters", "remove_relation"],
    ),
    (Said::Here("`FREM`"), &["add_trajectory"]),
    (
        Said::Here("`Population mixture`"),
        &["add_population_mixture", "remove_population_mixture"],
    ),
    (
        Said::No("changes names or JSON paths and adds nothing a section does not say"),
        &["rename", "json_patch"],
    ),
];

/// The commands that write a model, a request of a fit, or a file a document names.
const BUILDERS: &[(Said, &[&str])] = &[
    (
        Said::Here("the document itself"),
        &[
            "dsl check",
            "dsl build",
            "dsl fit",
            "dsl builds",
            "dsl figures",
            "dsl fmt",
            "dsl export",
            "dsl restore",
            "dsl expand",
            "dsl lock",
            "dsl extensions",
            "dsl reference",
        ],
    ),
    (Said::Here("`Composition`"), &["compose", "project compose"]),
    (Said::Recipe("`Expand model`"), &["model expand"]),
    (Said::Recipe("`Construct FREM`"), &["frem construct"]),
    (
        Said::Recipe("`Add lumped occasion variability`"),
        &["model add-iov-lumped"],
    ),
    (Said::Recipe("`Create network`"), &["model add-network"]),
    (
        Said::Here("the sections the operation's result is said in"),
        &[
            "model new",
            "model apply",
            "model patch",
            "model add-parameter",
            "model set-parameter",
            "model relate",
            "model remove-relation",
            "model add-mixture",
            "model apply-network",
            "model remove-mixture",
            "model remove-parameter",
            "model add-effect",
            "model remove-effect",
            "model set-covariance",
            "model add-structural",
            "model set-residual-error",
            "model add-covariate-effect",
            "model add-covariate-term",
            "model add-individual",
            "model set-expression",
            "model remove-individual",
            "model add-component",
            "model add-endpoint",
            "model add-output",
            "model remove-output",
            "model add-input",
            "model remove-input",
            "model add-hidden-chain",
            "model remove-hidden-chain",
            "model add-reaction",
            "model remove-reaction",
            "model derive-derivatives",
            "model add-assignment",
            "model remove-assignment",
            "model add-model-event",
            "model remove-model-event",
            "model add-model-event-register",
            "model remove-model-event-register",
            "model set-block-structure",
            "model set-imputation",
            "model set-level",
            "model add-occasion-effect",
            "model remove-endpoint",
            "model set-dose-value",
            "model add-trajectory",
            "model rename",
            "project transform",
        ],
    ),
    (
        Said::Here(
            "`Population prior`, once its rows are written by `dsl export --population-prior`",
        ),
        &["prior from-fit", "prior policy", "postre export"],
    ),
    (
        Said::No("writes a package from what a document has no section for; export the package"),
        &[
            "compose-stage",
            "lower-model",
            "exchange sbml-import",
            "exchange petab-import",
            "pbpk compile",
            "reduce limit",
            "propose-effect lower",
            "propose-effect replay",
            "project transfer",
            "project extract",
        ],
    ),
    (
        Said::No("writes events, which `Data` names by their file"),
        &[
            "bind-data",
            "generate-events",
            "compose-rebind-events",
            "qsp compile",
        ],
    ),
];

/// The commands that write none of these. A group is named whole only where none of its commands
/// builds a model.
const READERS: &[(&str, &[&str])] = &[
    (
        "reads the package of a build, and a fit of it",
        &[
            "validate-data",
            "inspect-model",
            "spatial-refinement",
            "inspect-occasions",
            "inspect-segmentation",
            "imm",
            "model-events",
            "simulate",
            "metrics",
            "outputs",
            "design",
            "design-sampling",
            "design-mie-be",
            "explore",
            "explore-sensitivity",
            "evaluate-population",
            "evaluate-point",
            "diagnostics",
            "information",
            "vpc",
            "nca-check",
            "decode",
            "score",
            "classify",
            "geometry",
            "laplace-adequacy",
            "structural-identifiability",
            "identifiability",
            "causal-er",
            "mie-be",
            "average-models",
            "geometric-residuals",
            "benchmark-fit",
            "uncertainty",
            "sir",
            "fit",
            "fit-pipeline",
            "screen-models",
            "screen-covariates",
            "search-covariates",
            "objective-decomposition",
            "held-out-density",
            "model show",
            "model check",
            "model status",
            "model explain",
            "model review",
            "model coordinates",
            "frem report",
            "frem simulate",
            "frem predict",
            "postre bank",
            "postre surface",
            "postre select",
            "postre stepwise",
            "postre lasso",
            "postre full-model",
            "postre frem",
            "postre search",
            "postre projpred",
            "postre library",
            "postre refit",
            "postre decide",
            "postre check",
            "propose-effect folds",
            "propose-effect sample",
            "propose-effect propose",
            "propose-effect refit",
            "qsp simulate",
            "qsp cohort",
            "qsp surrogate-cohort",
            "qsp abc",
            "qsp posterior",
            "qsp pareto",
            "qsp sensitivity",
            "qsp vpop",
            "qsp fit",
            "qsp profile",
            "pbpk audit",
            "pbpk trial",
            "pbpk population",
            "pbpk calibrate",
            "pbpk credibility",
            "reduce trace",
            "prior check",
            "prior predictive",
            "exchange sbml-export",
            "exchange omex-export",
            "aggregate *",
            "discriminate *",
        ],
    ),
    (
        "keeps, shows, moves or draws what other commands wrote, or is about MANTRA itself",
        &[
            "units",
            "verify-bundle",
            "optimizers",
            "commands",
            "references",
            "update-check",
            "schema",
            "ui",
            "status",
            "model kinds",
            "model templates",
            "project init",
            "project add-model",
            "project add-build",
            "project add-data",
            "project add-view",
            "project new-step",
            "project submit",
            "project tune",
            "project tune-resume",
            "project tune-rerun",
            "project tune-show",
            "project tune-export",
            "project record-attempt",
            "project materialize",
            "project verify",
            "project find",
            "project ls",
            "project compare",
            "project decide",
            "project runs",
            "project export",
            "project import",
            "project lineage",
            "project stale",
            "project gc",
            "project set-ref",
            "project remove-ref",
            "project add-theme",
            "project validate-plotset",
            "project add-plotset",
            "project render-plotset",
            "project starter-kinds",
            "project starter-plotset",
            "project figures",
            "project figure-status",
            "project verify-figure",
            "project resolve-figure",
            "project export-figure",
            "project show",
            "project artifact",
            "mmf *",
            "document *",
            "plot *",
            "job *",
            "site *",
        ],
    ),
];

/// The place a table gives `name`, which it must give once.
fn place(table: &[(Said, &[&str])], name: &str) -> Option<Said> {
    let mut found = table.iter().filter(|(_, names)| names.contains(&name));
    let (said, _) = found.next()?;
    found.next().is_none().then_some(*said)
}

/// The settings that take a file, by the contracts `mantra fit` reads there.
fn settings_by_contract(commands: &[Value]) -> BTreeMap<String, Vec<String>> {
    let fit = commands.iter().find(|c| c["name"] == "fit");
    let arguments = fit.and_then(|f| f["arguments"].as_array());
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for argument in arguments.into_iter().flatten() {
        let flag = argument["long"].as_str().unwrap_or_default();
        let flag = flag.trim_start_matches("--");
        let setting = SETTINGS
            .iter()
            .find(|s| s.flag == flag && matches!(s.takes, Takes::File | Takes::Files));
        let Some(setting) = setting else { continue };
        for key in argument["documents"].as_array().into_iter().flatten() {
            let rows = out
                .entry(key.as_str().unwrap_or_default().into())
                .or_default();
            rows.push(format!("`{}` in `Fit settings`", setting.name));
        }
    }
    out
}

/// The commands that read each contract, and by which argument.
fn readers(commands: &[Value]) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for command in commands {
        let name = command["name"].as_str().unwrap_or_default();
        for argument in command["arguments"].as_array().into_iter().flatten() {
            for key in argument["documents"].as_array().into_iter().flatten() {
                let key = key.as_str().unwrap_or_default().to_string();
                out.entry(key).or_default().insert(name.to_string());
            }
        }
    }
    out
}

/// Every operation of the authoring vocabulary, from its schema.
fn operations() -> Vec<String> {
    let schema = serde_json::to_value(schemars::schema_for!(
        mantra_api::authoring::TransformOperation
    ))
    .expect("a schema is JSON");
    let all = schema["oneOf"].as_array().into_iter().flatten();
    all.filter_map(|one| one["properties"]["kind"]["const"].as_str())
        .map(String::from)
        .collect()
}

fn words(said: Said) -> (String, &'static str) {
    match said {
        Said::Here(at) => (at.into(), ""),
        Said::Recipe(at) => (format!("{at}, a recipe"), ""),
        Said::No(why) => ("no".into(), why),
    }
}

/// What MANTRA has: the contracts a person writes, the operations and the commands.
struct Surface {
    contracts: Vec<String>,
    operations: Vec<String>,
    commands: Vec<Value>,
}

impl Surface {
    fn of_this_version() -> Self {
        let catalog = catalog().expect("the catalog is whole");
        let written = |entry: &&mantra_document::catalog::Entry| {
            matches!(entry.role, Role::Input | Role::Both)
        };
        let contracts = catalog.entries().iter().filter(written);
        let commands = super::command_spec()["commands"].as_array().cloned();
        Self {
            contracts: contracts.map(|entry| entry.key.clone()).collect(),
            operations: operations(),
            commands: commands.unwrap_or_default(),
        }
    }
}

/// The page, or everything that has no place.
pub(super) fn page() -> Result<String, Vec<String>> {
    page_of(&Surface::of_this_version())
}

fn page_of(surface: &Surface) -> Result<String, Vec<String>> {
    let commands = &surface.commands;
    let settings = settings_by_contract(commands);
    let readers = readers(commands);
    let mut missing = Vec::new();
    let mut out = String::from(
        "# What a document can say\n\n\
         Written by `mantra dsl reference --coverage`. Every contract a person writes, every operation that\n\
         changes a model and every command that writes one has its place in a `.mantra` document\n\
         ([`model-text.md`](model-text.md)), or the reason it has none. A test fails on what has neither. The\n\
         settings of a fit are in [`model-text-reference.md`](model-text-reference.md).\n\n\
         ## Contracts\n\n\
         | Contract | In a document | Otherwise | Read by |\n| --- | --- | --- | --- |\n",
    );
    for key in &surface.contracts {
        let key = key.as_str();
        let (at, why) = match (settings.get(key), place(CONTRACTS, key)) {
            (Some(rows), None) => (rows.join(", "), ""),
            (None, Some(said)) => words(said),
            (Some(_), Some(_)) => {
                missing.push(format!("contract {key}: a setting, and listed otherwise"));
                continue;
            }
            (None, None) => {
                missing.push(format!("contract {key}"));
                continue;
            }
        };
        let all = readers.get(key);
        let mut by: Vec<String> = all.into_iter().flatten().take(3).cloned().collect();
        let more = all.map_or(0, BTreeSet::len).saturating_sub(by.len());
        if more > 0 {
            by.push(format!("and {more} more"));
        }
        let _ = writeln!(out, "| `{key}` | {at} | {why} | {} |", by.join(", "));
    }
    out.push_str(
        "\n## Operations of `mantra model`\n\n| Operation | In a document | Otherwise |\n| --- | --- | --- |\n",
    );
    for operation in &surface.operations {
        match place(OPERATIONS, operation) {
            Some(said) => {
                let (at, why) = words(said);
                let _ = writeln!(out, "| `{operation}` | {at} | {why} |");
            }
            None => missing.push(format!("operation {operation}")),
        }
    }
    out.push_str("\n## Commands\n\n| Command | In a document | Otherwise |\n| --- | --- | --- |\n");
    let mut rest: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for command in commands {
        let name = command["name"].as_str().unwrap_or_default();
        let group = name.split_once(' ').map(|(group, _)| format!("{group} *"));
        let reader = READERS.iter().filter(|(_, names)| {
            names.contains(&name) || group.as_deref().is_some_and(|g| names.contains(&g))
        });
        let reader: Vec<&str> = reader.map(|(why, _)| *why).collect();
        match (place(BUILDERS, name), reader.as_slice()) {
            (Some(said), []) => {
                let (at, why) = words(said);
                let _ = writeln!(out, "| `{name}` | {at} | {why} |");
            }
            (None, [why]) => rest.entry(why).or_default().push(name),
            _ => missing.push(format!("command {name}")),
        }
    }
    out.push_str("\nThe other commands write no model and nothing a document names:\n\n");
    for (why, names) in rest {
        let names: Vec<String> = names.iter().map(|n| format!("`{n}`")).collect();
        let _ = writeln!(out, "- It {why}: {}.", names.join(", "));
    }
    // What a table still lists and nothing has any more.
    let keys: BTreeSet<&str> = surface.contracts.iter().map(String::as_str).collect();
    let known: BTreeSet<&str> = surface.operations.iter().map(String::as_str).collect();
    let leaves: BTreeSet<&str> = commands.iter().filter_map(|c| c["name"].as_str()).collect();
    let listed = |table: &[(Said, &[&'static str])]| -> Vec<&'static str> {
        table
            .iter()
            .flat_map(|(_, names)| names.iter().copied())
            .collect()
    };
    let gone = |kind: &str, name: &str| format!("{kind} {name} is listed and is no more");
    for key in listed(CONTRACTS) {
        if !keys.contains(key) {
            missing.push(gone("contract", key));
        }
    }
    for operation in listed(OPERATIONS) {
        if !known.contains(operation) {
            missing.push(gone("operation", operation));
        }
    }
    let readers = READERS.iter().flat_map(|(_, names)| names.iter().copied());
    for name in listed(BUILDERS).into_iter().chain(readers) {
        let there = match name.strip_suffix('*') {
            Some(group) => leaves.iter().any(|leaf| leaf.starts_with(group)),
            None => leaves.contains(name),
        };
        if !there {
            missing.push(gone("command", name));
        }
    }
    match missing.is_empty() {
        true => Ok(out),
        false => Err(missing),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_a_document_could_say_has_a_place_or_a_reason() {
        let page = page().unwrap_or_else(|missing| {
            panic!(
                "say where a document says each, or why it does not, in dsl_coverage.rs:\n{}",
                missing.join("\n")
            )
        });
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let kept = std::fs::read_to_string(root.join("docs/model-text-coverage.md"));
        assert!(
            kept.is_ok_and(|kept| kept == page),
            "write it again: mantra dsl reference --coverage > docs/model-text-coverage.md"
        );
    }

    /// A new request, operation, builder or flag is not passed over, and one that is gone is not kept.
    #[test]
    fn what_is_added_or_removed_needs_a_decision() {
        let missing = |change: &dyn Fn(&mut Surface)| {
            let mut surface = Surface::of_this_version();
            change(&mut surface);
            page_of(&surface).unwrap_err()
        };
        let added = missing(&|s| s.contracts.push("new-request".into()));
        assert_eq!(added, ["contract new-request"]);
        let added = missing(&|s| s.operations.push("add_something".into()));
        assert_eq!(added, ["operation add_something"]);
        let added = missing(&|s| {
            let command = serde_json::json!({"name": "model add-something", "arguments": []});
            s.commands.push(command);
        });
        assert_eq!(added, ["command model add-something"]);
        let gone = missing(&|s| s.operations.retain(|o| o != "relate_parameters"));
        assert_eq!(
            gone,
            ["operation relate_parameters is listed and is no more"]
        );
        // A request `mantra fit` no longer takes has lost its place.
        let gone = missing(&|s| {
            let fit = s.commands.iter_mut().find(|c| c["name"] == "fit").unwrap();
            let arguments = fit["arguments"].as_array_mut().unwrap();
            arguments.retain(|a| a["long"] != "saem-request" && a["long"] != "--saem-request");
        });
        assert_eq!(gone, ["contract saem-request"]);
    }

    #[test]
    fn a_name_listed_twice_or_not_at_all_has_no_place() {
        let table: &[(Said, &[&str])] = &[
            (Said::Here("a"), &["one", "two"]),
            (Said::No("b"), &["two"]),
        ];
        assert_eq!(place(table, "one"), Some(Said::Here("a")));
        assert_eq!(place(table, "two"), None);
        assert_eq!(place(table, "three"), None);
    }

    /// What the tables name is a heading of the language, a row of `Fit settings` or a command.
    #[test]
    fn the_tables_name_headings_of_the_language() {
        let headings: Vec<&str> = mantra_model_text::headings();
        for (said, _) in CONTRACTS.iter().chain(OPERATIONS).chain(BUILDERS) {
            let (Said::Here(at) | Said::Recipe(at)) = said else {
                continue;
            };
            for heading in at.split('`').skip(1).step_by(2) {
                let command = heading.starts_with("dsl ");
                assert!(command || headings.contains(&heading), "{heading}");
            }
        }
    }
}
