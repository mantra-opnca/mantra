//! The sparse-library effect search on a draw bank (issue #377, `mantra postre library`): a
//! library term is a column of the bank's covariate map, a support's fit on the bank is the
//! lowered slot's coefficients, and the report lowers and refits through `mantra-effect-discovery`.

mod support;

use std::sync::OnceLock;

use mantra_data::SegmentedPopulation;
use mantra_effect_discovery::{lower_of, refit_of, RefitInputs, RefitRequest, ShapeTreatment};
use mantra_engine::covariates::bind_subject_covariates;
use mantra_fit::uncertainty::{record_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_postre::individual::{build_individual_bank, IndividualBank};
use mantra_postre::library_search::{
    check_slot, library_columns, run_library_search, LibraryInputs, LibrarySearchReport,
    LibrarySearchRequest,
};
use mantra_postre::methods::{fit_structure, prepare_individual, prepare_individual_over};
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use mantra_types::{math, ReductionOrder};
use serde_json::json;

/// The simple model with a slot `EFF_i` at its log chart's null value multiplying clearance, its
/// fit on the population whose weights carry most of clearance's effect, and that population.
struct Slotted {
    package: ModelPackage,
    population: SegmentedPopulation,
    weights: Vec<f64>,
    fit: FitResult,
}

fn slotted_package(slot: serde_json::Value, clearance_reads_slot: bool) -> ModelPackage {
    let mut document = serde_json::to_value(&support::base().package).unwrap();
    let individuals = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    for individual in individuals.iter_mut() {
        let reads = match individual["id"].as_str().unwrap() {
            "CL_i" => clearance_reads_slot,
            "V_i" => !clearance_reads_slot,
            _ => false,
        };
        if reads {
            individual["expression"]["args"]
                .as_array_mut()
                .unwrap()
                .insert(1, json!({"op": "individual", "id": "EFF_i"}));
        }
    }
    individuals.push(json!({"id": "EFF_i", "unit": {"symbol": "1"}, "expression": slot}));
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

/// Weights that carry part of each subject's clearance effect at the simple model's fit, and
/// ages unrelated to it. `support::signal_population` gives weights most of the effect, which
/// leaves clearance almost no variance once weight enters: a penalized fit on eight subjects then
/// follows the collapsing variance out of the draws' coverage.
fn moderate_signal() -> (SegmentedPopulation, Vec<f64>) {
    let base = support::base();
    let mut subjects: Vec<_> = base.fit.population_evaluation.subjects.iter().collect();
    subjects.sort_by(|a, b| a.subject.cmp(&b.subject));
    let eta: Vec<f64> = subjects.iter().map(|s| s.eta[0]).collect();
    let other = [0.9, -0.6, 0.2, -1.0, 0.7, -0.3, 1.0, -0.8];
    let spread = (eta.iter().map(|e| e * e).sum::<f64>() / eta.len() as f64).sqrt();
    let weights: Vec<f64> = eta
        .iter()
        .enumerate()
        .map(|(i, e)| {
            (70.0 * math::exp(0.5 * e + SPREAD * spread * other[i % 8])).clamp(31.0, 149.0)
        })
        .collect();
    let values = weights.clone();
    let population = support::population_with(&move |i| (values[i], support::covariates(i).1));
    (population, weights)
}

/// How much of a weight's log is unrelated to the subject's clearance effect, in units of the
/// effects' spread.
const SPREAD: f64 = 1.5;

fn slotted() -> &'static Slotted {
    static SLOTTED: OnceLock<Slotted> = OnceLock::new();
    SLOTTED.get_or_init(|| {
        let package = slotted_package(json!({"op": "constant", "value": 1.0}), true);
        let (population, weights) = moderate_signal();
        let policy = RuntimePolicy::default();
        let mut fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &package.compile().unwrap(),
            &population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap();
        assert!(fit.converged);
        assert!(record_parameter_uncertainty(
            &package,
            &mut fit,
            &population,
            &policy,
            &ParameterUncertaintyRequest::default(),
        )
        .is_none());
        Slotted {
            package,
            population,
            weights,
            fit,
        }
    })
}

fn request(library: serde_json::Value) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 2000},
                 "seed": 377},
        "library": library
    }))
    .unwrap()
}

fn input(id: &str, unit: &str) -> serde_json::Value {
    json!({"id": id, "unit": unit, "domain": {"kind": "numeric", "lower": 0.0},
           "provenance": {"kind": "baseline_covariate", "covariate": id}})
}

/// Weight's log and saturating terms and age's log, selected by BIC.
fn library(complexity: serde_json::Value, resamples: usize) -> serde_json::Value {
    json!({
        "target": {"individual_parameter": "EFF_i", "scope": "continuous",
                   "chart": {"kind": "log"}, "unit": "1", "constant": "absorbed"},
        "axis": "CL",
        "inputs": [input("WT", "kg"), input("AGE", "a")],
        "library": {
            "inputs": [
                {"input": "WT", "reference": 70.0,
                 "terms": [{"kind": "log"}, {"kind": "saturating", "kappa": 1.0}]},
                {"input": "AGE", "reference": 40.0, "terms": [{"kind": "log"}]}
            ],
            "interactions": [],
            "collinearity": 0.9
        },
        "column_scale": "per_column_sd",
        "lambdas": 8,
        "min_ratio": 0.05,
        "max_iterations": 200,
        "complexity": complexity,
        "resampling": {"resamples": resamples, "seed": 11, "retain_min_frequency": 0.2,
                       "max_proposals": 3, "scope": "chosen_penalty"},
        "coefficient_prefix": "XI"
    })
}

fn settings(request: &PostreRequest) -> LibrarySearchRequest {
    request.library.clone().unwrap()
}

fn inputs_of<'a>(slotted: &'a Slotted, policy: &'a RuntimePolicy) -> BankInputs<'a> {
    BankInputs {
        package: &slotted.package,
        fit: (&slotted.fit).into(),
        population: &slotted.population,
        policy,
        parent: None,
    }
}

fn bank(request: &PostreRequest) -> IndividualBank {
    let slotted = slotted();
    let policy = RuntimePolicy::default();
    build_individual_bank(&inputs_of(slotted, &policy), request).unwrap()
}

fn search(request: &PostreRequest, threads: Option<usize>) -> LibrarySearchReport {
    let slotted = slotted();
    let policy = RuntimePolicy {
        num_threads: threads,
        ..RuntimePolicy::default()
    };
    let (report, _) = run_library_search(
        &inputs_of(slotted, &policy),
        bank(request),
        &settings(request),
        ReductionOrder::OrderedLeftFold,
        request.bank.redraw_rounds(),
        threads,
    )
    .unwrap();
    report
}

fn read<'a>(slotted: &'a Slotted) -> LibraryInputs<'a> {
    LibraryInputs {
        package: &slotted.package,
        fit: &slotted.fit,
        population: &slotted.population,
    }
}

fn refusal<T>(result: mantra_types::Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.to_string(),
    }
}

/// Each term's column is the function the library declares of each subject's own baseline value,
/// written here from the definitions.
#[test]
fn a_terms_column_is_its_function_of_each_subjects_baseline_inputs() {
    let slotted = slotted();
    let request = request(library(json!({"kind": "bic"}), 0));
    let bank = bank(&request);
    let columns = library_columns(&read(slotted), &bank, &settings(&request)).unwrap();
    assert_eq!(columns.origin, vec![0, 1, 2]);
    assert_eq!(columns.axis, 0);
    // The bank's subjects are in sorted order, as the population's weights are.
    for (i, &weight) in slotted.weights.iter().enumerate() {
        let x = weight / 70.0;
        assert!((columns.columns[0][i] - math::ln(x)).abs() < 1e-14);
        assert!((columns.columns[1][i] - (x / (1.0 + x) - 0.5)).abs() < 1e-14);
    }
    // Weight's two terms are nearly one column over 31 to 149 kg: one class at 0.9, two columns.
    assert_eq!(columns.classes, vec![0, 0, 2]);
    assert_eq!(columns.active, vec![0, 1, 2]);
}

/// One term's unpenalized fit on the bank is the fit of the screening dictionary's own log-linear
/// form: the same column reached by two routes gives the same objective.
#[test]
fn a_log_term_fits_as_the_dictionarys_log_linear_form() {
    let slotted = slotted();
    let order = ReductionOrder::OrderedLeftFold;
    let mut both = request(library(json!({"kind": "bic"}), 0));
    both.candidates = Some(
        serde_json::from_value(json!({"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
        ]}))
        .unwrap(),
    );
    let bank = bank(&both);
    let by_dictionary = prepare_individual(
        &bank,
        &slotted.fit.model,
        &slotted.population,
        &both,
        "stepwise",
        order,
    )
    .unwrap();
    let columns = library_columns(&read(slotted), &bank, &settings(&both)).unwrap();
    let by_library = prepare_individual_over(
        &bank,
        columns.dictionary(&bank, "XI"),
        bank.digest.clone().unwrap(),
        order,
    )
    .unwrap();
    let fit = |prepared: &mantra_postre::methods::Prepared, structure: &[usize]| {
        let objective = prepared.objective(structure);
        let start = prepared.start(structure, None, structure);
        fit_structure(objective.as_ref(), &start, 200, Some(prepared)).unwrap()
    };
    let (dictionary, library) = (fit(&by_dictionary, &[1]), fit(&by_library, &[1, 0, 0]));
    assert!((dictionary.value - library.value).abs() < 1e-9);
    assert!((dictionary.coefficients[0] - library.coefficients[0]).abs() < 1e-7);
    // The saturating column is another column: its fit is another objective.
    let saturating = fit(&by_library, &[0, 1, 0]);
    assert!((saturating.value - library.value).abs() > 1e-6);

    // The objective's gradient in a saturating coefficient is its finite difference.
    let objective = by_library.objective(&[0, 1, 0]);
    let mut x = by_library.start(&[0, 1, 0], None, &[0, 1, 0]);
    x[0] = 0.2;
    let gradient = objective.evaluate(&x).ok().unwrap().gradient[0];
    let step = 1e-5;
    let at = |shift: f64| {
        let mut moved = x.clone();
        moved[0] += shift;
        objective.value(&moved).ok().unwrap()
    };
    let difference = (at(step) - at(-step)) / (2.0 * step);
    assert!(
        (gradient - difference).abs() < 1e-5 * gradient.abs().max(1.0),
        "{gradient} against {difference}"
    );
}

/// The search finds the planted weight effect, its proposal lowers into the slot with the bank's
/// coefficients (the slot's value is `exp` of the coefficients times the columns), and the exact
/// refit's change in `LaplaceContinuous` is the bank's change in the recycled objective to within
/// the two objectives' distance.
#[test]
fn a_planted_effect_is_selected_lowered_with_its_coefficients_and_confirmed_by_the_refit() {
    let slotted = slotted();
    let request = request(library(json!({"kind": "bic"}), 6));
    let report = search(&request, None);
    assert_eq!(report.objective, "ImportanceRecycledMarginalContinuous");
    assert_eq!(
        report.schema_version,
        "mantra.postre-library-search/v1alpha1"
    );
    assert_eq!((report.subjects, report.search_subjects), (8, 8));
    // The constant-only support is the path's first entry and is fitted.
    assert_eq!(report.path[0].lambda, None);
    assert_eq!(report.path[0].terms.as_deref(), Some(&[][..]));
    assert_eq!(report.path.len(), 9);
    // The planted weight term enters the path first, alone, and is in the selection.
    let first = report
        .path
        .iter()
        .find_map(|entry| entry.terms.as_ref().filter(|terms| !terms.is_empty()))
        .unwrap();
    assert_eq!(first, &["WT:log".to_string()]);
    assert!(
        report.selected.contains(&"WT:log".to_string()),
        "{:?}",
        report.path
    );
    let chosen = &report.proposals[0];
    assert!(chosen.selected);
    assert_eq!(chosen.terms, report.selected);
    assert!(chosen.value_change.unwrap() < -3.0);
    assert!(chosen
        .coefficients
        .iter()
        .all(|c| c.standard_error.is_some()));
    // Frequencies are over the planned resamples, a failed one in the denominator.
    assert_eq!(report.stability.planned, 6);
    assert_eq!(
        report.stability.completed + report.stability.failed.len(),
        6
    );
    assert_eq!(
        report.stability_lambda,
        report.path[report.chosen].lambda.unwrap()
    );

    // Lowered: the slot's value at each subject is exp(sum coefficient * column).
    let view = report.view();
    assert!(!view.teacher);
    let mut base = slotted.package.clone();
    base.scientific_model = slotted.fit.model.clone();
    let bytes = serde_json::to_vec(&base).unwrap();
    let lowered = lower_of(&bytes, &view, 0, ShapeTreatment::Held).unwrap();
    assert_eq!(
        Some(&lowered.expression_text),
        chosen.expression_text.as_ref()
    );
    let package = load_model_package(&lowered.bytes).unwrap().package;
    let plan = package.compile().unwrap();
    let bank = bank(&request);
    let columns = library_columns(&read(slotted), &bank, &settings(&request)).unwrap();
    let mut subjects: Vec<_> = slotted.population.subjects.iter().collect();
    subjects.sort_by(|a, b| a.subject.cmp(&b.subject));
    for (i, subject) in subjects.iter().enumerate() {
        let bound = bind_subject_covariates(&plan, subject).unwrap().unwrap();
        let values = bound
            .evaluate_all_individual_parameters(&vec![0.0; plan.eta_ids.len()])
            .unwrap();
        let slot = values.iter().find(|(id, _)| id == "EFF_i").unwrap().1;
        let expected: f64 = chosen
            .coefficients
            .iter()
            .map(|c| {
                let term = columns
                    .library
                    .terms
                    .iter()
                    .position(|t| t.label == c.term)
                    .unwrap();
                c.value * columns.columns[term][i]
            })
            .sum();
        assert!(
            (math::ln(slot) - expected).abs() < 1e-12,
            "{slot} {expected}"
        );
    }

    // Refitted exactly, beside the null comparator; a teacher comparator is refused by name.
    let policy = RuntimePolicy::default();
    let refit_inputs = RefitInputs {
        package: &slotted.package,
        fit: &slotted.fit,
        population: &slotted.population,
        event_fingerprint: "library-search-test",
        policy: &policy,
        fold_fits: &[],
        threads: None,
    };
    let refit_request = |comparator: &str| -> RefitRequest {
        serde_json::from_value(json!({
            "schema_version": "mantra.effect-refit-request/v1alpha1",
            "proposals": [0], "shape": "held", "max_iterations": 300,
            "comparators": [{"kind": comparator}], "uncertainty": false
        }))
        .unwrap()
    };
    let (refitted, _) = refit_of(&refit_inputs, &view, &refit_request("null")).unwrap();
    let document = serde_json::to_value(&refitted).unwrap();
    let objective = |name: &str| {
        document["entries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["name"] == name)
            .unwrap()["objective"]
            .as_f64()
            .unwrap()
    };
    let exact_change = objective("proposal_0") - objective("null");
    assert!(
        (exact_change - chosen.value_change.unwrap()).abs() < 0.5,
        "exact {exact_change} against recycled {:?}",
        chosen.value_change
    );
    assert_eq!(document["proposal_digest"], json!(view.digest));
    let refused = refusal(refit_of(&refit_inputs, &view, &refit_request("teacher")));
    assert!(
        refused.contains("not made from a fitted teacher"),
        "{refused}"
    );
}

fn same_at_every_thread_count(request: &PostreRequest, others: &[usize]) -> LibrarySearchReport {
    let serial = search(request, Some(1));
    for &threads in others {
        let parallel = search(request, Some(threads));
        assert_eq!(
            serde_json::to_string(&serial).unwrap(),
            serde_json::to_string(&parallel).unwrap(),
            "{threads} threads"
        );
    }
    serial
}

/// The report does not depend on the number of threads: the resamples run on the workers.
#[test]
fn the_report_is_the_same_at_every_thread_count() {
    // A short path on few draws: one thread against eight.
    let mut library = library(json!({"kind": "bic"}), 3);
    library["lambdas"] = json!(3);
    let mut request = request(library);
    request.bank = serde_json::from_value(json!({
        "axes": ["CL", "V", "Ka"],
        "design": {"kind": "importance_draws", "draws": 300},
        "seed": 377
    }))
    .unwrap();
    let report = same_at_every_thread_count(&request, &[8]);
    assert_eq!(report.stability.planned, 3);
}

/// The same under the fold rule, each fold's path and support fits on a worker.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_fold_rules_report_is_the_same_at_every_thread_count() {
    let request = request(library(json!({"kind": "one_se", "folds": 8, "seed": 3}), 4));
    let report = same_at_every_thread_count(&request, &[2, 8]);
    assert!(report
        .path
        .iter()
        .any(|entry| entry.criterion.is_some() && entry.standard_error.is_some()));
    // The held-out criterion is a sum over every subject: an entry with a criterion has no
    // failed fold.
    assert!(report
        .path
        .iter()
        .all(|entry| entry.criterion.is_none() || entry.held_out_failures.is_empty()));
}

/// The fold rule on a short path and few draws: every entry is scored on held-out subjects, the
/// selection is the smallest support within one standard error of the best, and the constant-only
/// support is among those scored.
#[test]
fn the_fold_rule_scores_each_support_on_held_out_subjects() {
    let mut library = library(json!({"kind": "one_se", "folds": 8, "seed": 3}), 0);
    library["lambdas"] = json!(3);
    let mut request = request(library);
    request.bank = serde_json::from_value(json!({
        "axes": ["CL", "V", "Ka"],
        "design": {"kind": "importance_draws", "draws": 300},
        "seed": 377
    }))
    .unwrap();
    let report = search(&request, None);
    let scored: Vec<_> = report
        .path
        .iter()
        .filter(|entry| entry.criterion.is_some())
        .collect();
    assert!(scored.len() >= 2);
    assert!(scored
        .iter()
        .any(|entry| entry.terms.as_ref().is_some_and(|t| t.is_empty())));
    let best = scored
        .iter()
        .map(|entry| entry.criterion.unwrap())
        .fold(f64::INFINITY, f64::min);
    let chosen = &report.path[report.chosen];
    assert!(chosen.admissible);
    // No admissible entry is smaller than the chosen one.
    let size = |entry: &mantra_postre::library_search::BankPathEntry| {
        entry.terms.as_ref().map_or(usize::MAX, Vec::len)
    };
    assert!(report
        .path
        .iter()
        .filter(|entry| entry.admissible)
        .all(|entry| size(entry) >= size(chosen)));
    assert!(chosen.criterion.unwrap() >= best);
    assert_eq!(report.selected, chosen.terms.clone().unwrap());
}

/// A declared split: the search reads the discovery subjects, lists the others and labels the
/// report.
#[test]
fn a_split_reads_the_discovery_subjects_and_lists_the_rest() {
    let mut library = library(json!({"kind": "bic"}), 0);
    library["split"] = json!({"discovery_fraction": 0.75, "seed": 5});
    // Columns in their own units: the penalty is on the raw coefficients.
    library["column_scale"] = json!("none");
    let report = search(&request(library), None);
    assert_eq!((report.subjects, report.search_subjects), (8, 6));
    assert_eq!(report.confirmation_units.as_ref().unwrap().len(), 2);
    assert_eq!(
        serde_json::to_value(report.label).unwrap(),
        json!("discovery_split")
    );
    let view = report.view();
    assert_eq!(view.confirmation_units, report.confirmation_units);
}

#[test]
fn what_the_bank_cannot_carry_is_refused_by_name() {
    let slotted = slotted();
    let base = request(library(json!({"kind": "bic"}), 0));
    let bank = bank(&base);
    let changed = |edit: &dyn Fn(&mut serde_json::Value)| -> LibrarySearchRequest {
        let mut value = library(json!({"kind": "bic"}), 0);
        edit(&mut value);
        serde_json::from_value(value).unwrap()
    };
    let columns_refusal =
        |request: &LibrarySearchRequest| refusal(library_columns(&read(slotted), &bank, request));
    // An input that is not a baseline covariate, an event-scoped target, a lowered constant.
    let series = changed(&|v| {
        v["inputs"][0]["provenance"] =
            json!({"kind": "pre_event_state", "individual_parameter": "CL_i"})
    });
    assert!(columns_refusal(&series).contains("not a baseline covariate"));
    let event = changed(&|v| v["target"]["scope"] = json!("event_scoped"));
    assert!(columns_refusal(&event).contains("event-scoped"));
    let lowered = changed(&|v| v["target"]["constant"] = json!("lowered"));
    assert!(columns_refusal(&lowered).contains("must be `absorbed`"));
    // The path, the rule and the resampling have no defaults and are checked.
    let one_penalty = changed(&|v| v["lambdas"] = json!(1));
    assert!(columns_refusal(&one_penalty).contains("at least two penalties"));
    let one_fold = changed(&|v| v["complexity"] = json!({"kind": "one_se", "folds": 1, "seed": 1}));
    assert!(columns_refusal(&one_fold).contains("at least two folds"));
    let no_proposal = changed(&|v| v["resampling"]["max_proposals"] = json!(0));
    assert!(columns_refusal(&no_proposal).contains("max_proposals"));
    let prefix = changed(&|v| v["coefficient_prefix"] = json!("X I"));
    assert!(columns_refusal(&prefix).contains("identifier"));
    let no_library = changed(&|v| v["library"]["inputs"] = json!([]));
    assert!(columns_refusal(&no_library).contains("declares no input"));
    let no_iteration = changed(&|v| v["max_iterations"] = json!(0));
    assert!(columns_refusal(&no_iteration).contains("at least one iteration"));
    let whole = changed(&|v| v["split"] = json!({"discovery_fraction": 1.0, "seed": 5}));
    assert!(columns_refusal(&whole).contains("strictly between 0 and 1"));
    // An axis the bank does not have; a term outside its domain is counted and left out.
    let no_axis = changed(&|v| v["axis"] = json!("Q"));
    assert!(columns_refusal(&no_axis).contains("no location axis `Q`"));
    let bounded =
        changed(&|v| v["inputs"][0]["domain"] = json!({"kind": "numeric", "lower": 60.0}));
    assert!(columns_refusal(&bounded).contains("no value for a bank subject"));

    // The slot: on another axis than declared, and a base model whose slot is not the null.
    let on_volume = changed(&|v| v["axis"] = json!("V"));
    let columns = library_columns(&read(slotted), &bank, &on_volume).unwrap();
    let moved = refusal(check_slot(&read(slotted), &bank, &on_volume, columns.axis));
    assert!(
        moved.contains("which is not the declared axis `V`"),
        "{moved}"
    );
    // A bank of other subjects than the events'.
    let mut strangers = bank.clone();
    strangers.subjects[0].subject = "nobody".into();
    let unknown = refusal(library_columns(
        &read(slotted),
        &strangers,
        &settings(&base),
    ));
    assert!(
        unknown.contains("is not a subject of the events"),
        "{unknown}"
    );
    // A logit target has no additive bank axis.
    let logit =
        changed(&|v| v["target"]["chart"] = json!({"kind": "logit", "lower": 0.0, "upper": 2.0}));
    let on_logit = refusal(check_slot(&read(slotted), &bank, &logit, columns.axis));
    assert!(on_logit.contains("logit chart"), "{on_logit}");
    // An axis on another chart than the slot's, on which a step of the slot is no constant step,
    // and one on a chart the search does not read.
    for (chart, wording) in [
        ("identity", "does not act additively on axis `CL`"),
        (
            "logit",
            "is on the logit chart; the bank search reads an identity or log axis",
        ),
    ] {
        let mut other = bank.clone();
        other.axes[0].chart = chart.into();
        let refused = refusal(check_slot(&read(slotted), &other, &settings(&base), 0));
        assert!(refused.contains(wording), "{refused}");
    }
    // More folds than subjects, and a bank edited after it was written.
    let run = |bank: IndividualBank, request: &LibrarySearchRequest| {
        let policy = RuntimePolicy::default();
        refusal(run_library_search(
            &inputs_of(slotted, &policy),
            bank,
            request,
            ReductionOrder::OrderedLeftFold,
            0,
            None,
        ))
    };
    let folds = changed(&|v| v["complexity"] = json!({"kind": "one_se", "folds": 9, "seed": 1}));
    let too_many = run(bank.clone(), &folds);
    assert!(too_many.contains("9 folds over 8 subjects"), "{too_many}");
    let mut edited = bank.clone();
    edited.digest = Some("0".repeat(64));
    let stale_bank = run(edited, &settings(&base));
    assert!(stale_bank.contains("digest does not match"), "{stale_bank}");

    let settings = settings(&base);
    let not_null = Slotted {
        package: slotted_package(json!({"op": "constant", "value": 1.5}), true),
        population: slotted.population.clone(),
        weights: slotted.weights.clone(),
        fit: {
            let mut fit = slotted.fit.clone();
            fit.model =
                slotted_package(json!({"op": "constant", "value": 1.5}), true).scientific_model;
            fit
        },
    };
    let stale = refusal(check_slot(&read(&not_null), &bank, &settings, 0));
    assert!(
        stale.contains("does not hold its chart's null value"),
        "{stale}"
    );
    check_slot(&read(slotted), &bank, &settings, 0).unwrap();
}
