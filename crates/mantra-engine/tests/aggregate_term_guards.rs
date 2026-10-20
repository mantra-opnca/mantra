//! Issue #206: `when` guards on aggregate terms, and MBMA composites used as terms.
//!
//! A meta-analysis is rarely reported one way. Some trials publish a mean, an SD and a count below
//! the assay's limit; others publish a median and an interquartile range. Both describe the same
//! endpoint with the same residual parameters, so they cannot be split across two endpoints —
//! endpoints own disjoint residual parameters (issue #46). What makes one endpoint score both is a
//! **guard**: a data-only expression that decides which terms a record takes.
//!
//! These tests check the three things that has to be true for that to be trustworthy:
//!
//! - a guarded term contributes exactly its own density where its guard holds and exactly nothing
//!   elsewhere, so the two reporting styles do not leak into each other;
//! - a record *no* guard matches is not quietly scored as zero — a log-likelihood of zero is a
//!   probability of one, which would flatter a fit whose guards missed a reporting style;
//! - a named composite used as a term lowers into the outer list and scores its records exactly as
//!   it does standing alone, so the sugar means the same thing in both positions.
use mantra_types::math;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{observation_nll_for_plan, simulate_subject};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

const SIGMA_ADD: f64 = 0.4;

fn c(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn leaf(op: &str) -> Value {
    json!({"op": op})
}
fn summary(id: &str) -> Value {
    json!({"op": "summary", "id": id})
}
fn has_summary(id: &str) -> Value {
    json!({"op": "has_summary", "id": id})
}

/// `N(prediction, sigma^2 / n)` on whatever the term's observation is bound to, written out so the
/// expectation below and the production expression come from the same formula by different code.
fn gaussian_term(variance_denominator: Value) -> Value {
    let variance = json!({"op": "divide",
        "numerator": {"op": "multiply", "args": [
            {"op": "fixed", "id": "SIGMA_ADD"}, {"op": "fixed", "id": "SIGMA_ADD"}]},
        "denominator": variance_denominator});
    let residual =
        json!({"op": "subtract", "left": leaf("observation"), "right": leaf("prediction")});
    json!({"kind": "custom",
        "parameters": ["SIGMA_ADD"],
        "observed_nll": {"op": "multiply", "args": [c(0.5), {"op": "add", "args": [
            {"op": "log", "arg": {"op": "multiply", "args": [
                c(2.0 * std::f64::consts::PI), variance.clone()]}},
            {"op": "divide",
             "numerator": {"op": "multiply", "args": [residual.clone(), residual]},
             "denominator": variance.clone()}]}]},
        "fisher_weight": {"op": "divide", "numerator": c(1.0), "denominator": variance}})
}

fn model_document(likelihood: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "aggregate-term-guards",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": SIGMA_ADD, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "conc", "component": "PK", "prediction": "central_concentration",
                 "likelihood": likelihood}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compile(likelihood: Value) -> ExecutableModelPlan {
    load_model_package(
        serde_json::to_vec(&model_document(likelihood))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .package
    .scientific_model
    .compile()
    .unwrap()
}

fn compile_error(likelihood: Value) -> String {
    let bytes = serde_json::to_vec(&model_document(likelihood)).unwrap();
    match load_model_package(bytes.as_slice()) {
        Err(error) => error.to_string(),
        Ok(loaded) => loaded
            .package
            .scientific_model
            .compile()
            .expect_err("the model must be rejected")
            .to_string(),
    }
}

/// A statistics map naming every declared statistic: the ones this trial did not report are an
/// explicit missing state, never an absent key — a trial that did not publish an IQR *says so*.
fn reported(values: &[(&str, f64)]) -> String {
    let mut entries = Vec::new();
    for id in ["n", "sd", "q1", "q3", "lloq", "n_censored"] {
        match values.iter().find(|(name, _)| *name == id) {
            Some((_, value)) => entries.push(format!("\"{id}\":{value:?}")),
            None => entries.push(format!("\"{id}\":{{\"missing\":\"not_reported\"}}")),
        }
    }
    format!("{{{}}}", entries.join(","))
}

/// One subject with one aggregate record carrying exactly `statistics`.
fn population(value: f64, statistics: String) -> SegmentedPopulation {
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5",
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"sd","value":{{"type":"numeric","unit":"mg/L","lower":0.0}},"missingness":{{"policy":"explicit_states","states":["not_reported"]}}}},
                {{"id":"q1","value":{{"type":"numeric","unit":"mg/L"}},"missingness":{{"policy":"explicit_states","states":["not_reported"]}}}},
                {{"id":"q3","value":{{"type":"numeric","unit":"mg/L"}},"missingness":{{"policy":"explicit_states","states":["not_reported"]}}}},
                {{"id":"lloq","value":{{"type":"numeric","unit":"mg/L"}},"missingness":{{"policy":"explicit_states","states":["not_reported"]}}}},
                {{"id":"n_censored","value":{{"type":"numeric","unit":"1","lower":0.0}},"missingness":{{"policy":"explicit_states","states":["not_reported"]}}}}
            ],
            "records":[
                {{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}},
                {{"subject":"s1","time":2.0,"order":null,"source_row":1,"kind":"aggregate_observation","value":{value},"statistics":{statistics}}}
            ]}}"#
    ))
    .unwrap();
    let loaded = load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn score(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    let predictions = simulate_subject(
        plan,
        &population.subjects[0],
        &[0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    observation_nll_for_plan(&predictions, plan).unwrap()
}

fn prediction(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    simulate_subject(
        plan,
        &population.subjects[0],
        &[0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()[0]
        .prediction
}

/// Two guarded terms: a trial that reported a mean takes the `mean` term, a trial that reported
/// quartiles takes the `quartile` term, and neither sees the other's density. A guard that leaked —
/// or one evaluated against the wrong statistic — gives the *sum* of the two, which is what the
/// hand-computed expectations here rule out.
#[test]
fn a_guard_decides_which_terms_a_record_takes() {
    let plan = compile(json!({"kind": "aggregate_likelihood", "terms": [
        {"id": "mean", "when": has_summary("sd"), "observation": {"kind": "value"},
         "likelihood": gaussian_term(summary("n"))},
        {"id": "quartile", "when": has_summary("q1"),
         "observation": {"kind": "summary", "statistic": "q1"},
         "likelihood": gaussian_term(c(1.0))}
    ]}));

    let mean_trial = population(3.7, reported(&[("n", 24.0), ("sd", 2.5)]));
    let quartile_trial = population(3.2, reported(&[("n", 24.0), ("q1", 2.9)]));
    let pred = prediction(&plan, &mean_trial);
    let gaussian = |y: f64, variance: f64| {
        0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + (y - pred).powi(2) / variance)
    };

    let mean_expected = gaussian(3.7, SIGMA_ADD * SIGMA_ADD / 24.0);
    let quartile_expected = gaussian(2.9, SIGMA_ADD * SIGMA_ADD);
    assert!(
        (score(&plan, &mean_trial) - mean_expected).abs() < 1e-10,
        "the mean-reporting trial must take the mean term alone, got {} vs {mean_expected}",
        score(&plan, &mean_trial)
    );
    assert!(
        (score(&plan, &quartile_trial) - quartile_expected).abs() < 1e-10,
        "the quartile-reporting trial must take the quartile term alone, got {} vs \
{quartile_expected}",
        score(&plan, &quartile_trial)
    );
    // The two differ by much more than any tolerance, so a term list that scored both terms on
    // both records could not have matched either expectation.
    assert!((mean_expected - quartile_expected).abs() > 1.0);
}

/// A guarded term reads statistics its record may not carry. `select` takes only the branch it
/// needs, so the term never evaluates on a record that has nothing for it to read — this is what
/// makes the guard a guard rather than a weight.
#[test]
fn a_guarded_term_never_reads_a_statistic_its_record_does_not_report() {
    let plan = compile(json!({"kind": "aggregate_likelihood", "terms": [
        {"id": "mean", "when": has_summary("sd"), "observation": {"kind": "value"},
         "likelihood": gaussian_term(summary("n"))},
        // Divides by `q1`, which the mean-reporting record below does not report at all.
        {"id": "quartile", "when": has_summary("q1"),
         "observation": {"kind": "summary", "statistic": "q1"},
         "likelihood": gaussian_term(summary("q1"))}
    ]}));
    let mean_trial = population(3.7, reported(&[("n", 24.0), ("sd", 2.5)]));
    assert!(
        score(&plan, &mean_trial).is_finite(),
        "the unguarded branch must not be evaluated on a record that reports no q1"
    );
}

/// The hazard guards introduce: a record matching no guard would sum to exactly zero, and a
/// negative log-likelihood of zero is a probability of one. An author whose guards missed a
/// reporting style would get a *better* objective for the records the model cannot score, so this
/// has to fail rather than pass quietly.
#[test]
fn a_record_no_guard_matches_is_not_scored_as_certain() {
    let plan = compile(json!({"kind": "aggregate_likelihood", "terms": [
        {"id": "mean", "when": has_summary("sd"), "observation": {"kind": "value"},
         "likelihood": gaussian_term(summary("n"))},
        {"id": "quartile", "when": has_summary("q1"),
         "observation": {"kind": "summary", "statistic": "q1"},
         "likelihood": gaussian_term(c(1.0))}
    ]}));
    let uncovered = population(3.7, reported(&[("n", 24.0)]));
    let predictions = simulate_subject(
        &plan,
        &uncovered.subjects[0],
        &[0.0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    if let Ok(value) = observation_nll_for_plan(&predictions, &plan) {
        assert!(
            !value.is_finite(),
            "a record no guard matches scored {value}; zero would be a probability of one"
        );
    }
}

/// A guard decides which records a term applies to, so it must be a property of the data. A guard
/// reading a parameter would move records between terms as the optimizer moves, which is not a
/// likelihood at all.
#[test]
fn a_guard_reading_a_parameter_is_rejected_by_name() {
    let message = compile_error(json!({"kind": "aggregate_likelihood", "terms": [
        {"id": "mean", "when": {"op": "fixed", "id": "SIGMA_ADD"}, "observation": {"kind": "value"},
         "likelihood": gaussian_term(summary("n"))},
        {"id": "other", "observation": {"kind": "summary", "statistic": "sd"},
         "likelihood": gaussian_term(c(1.0))}
    ]}));
    assert!(
        message.contains("when") && message.contains("mean"),
        "the rejection must name the guard and its term: {message}"
    );
}

// ---- named composites as terms -----------------------------------------------------------------

fn truncated_composite() -> Value {
    json!({"kind": "mbma_truncated_summary",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "sample_size": "n",
        "censoring": {"count": "n_censored", "threshold": "lloq"}})
}

fn order_statistic_composite() -> Value {
    json!({"kind": "mbma_order_statistic_summary",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "sample_size": "n",
        "quantiles": [
            {"probability": 0.25, "statistic": "q1"},
            {"probability": 0.5},
            {"probability": 0.75, "statistic": "q3"}]})
}

/// The mixed meta-analysis, written the way an author would want to write it: two named composites,
/// each guarded on the reporting style it describes, on one endpoint sharing one `SIGMA_ADD`.
///
/// Each record must score exactly what the composite alone scores it. That is the whole claim of
/// "a composite is sugar over a term list" — it has to mean the same thing nested as it does at the
/// top, including its internal terms' own reads of each other's statistics.
#[test]
fn named_composites_are_terms_and_score_as_they_do_alone() {
    let mixed = compile(json!({"kind": "aggregate_likelihood", "terms": [
        {"id": "reported_mean", "when": has_summary("lloq"), "observation": {"kind": "value"},
         "likelihood": truncated_composite()},
        {"id": "reported_quartiles", "when": has_summary("q1"), "observation": {"kind": "value"},
         "likelihood": order_statistic_composite()}
    ]}));
    let truncated_alone = compile(truncated_composite());
    let order_alone = compile(order_statistic_composite());

    let mean_trial = population(
        3.7,
        reported(&[("n", 24.0), ("n_censored", 5.0), ("lloq", 2.0)]),
    );
    let quartile_trial = population(3.2, reported(&[("n", 24.0), ("q1", 2.9), ("q3", 3.6)]));

    let (mixed_mean, alone_mean) = (
        score(&mixed, &mean_trial),
        score(&truncated_alone, &mean_trial),
    );
    let (mixed_quartile, alone_quartile) = (
        score(&mixed, &quartile_trial),
        score(&order_alone, &quartile_trial),
    );
    assert!(
        (mixed_mean - alone_mean).abs() < 1e-12,
        "the guarded truncated composite scored {mixed_mean}, standing alone {alone_mean}"
    );
    assert!(
        (mixed_quartile - alone_quartile).abs() < 1e-12,
        "the guarded order-statistic composite scored {mixed_quartile}, standing alone \
{alone_quartile}"
    );
    // Both composites are genuinely doing work: they disagree with each other by far more than the
    // tolerance above, so an implementation that ran one composite for both records would fail.
    assert!((alone_mean - alone_quartile).abs() > 1.0);
}

/// A composite binds every quantity it scores itself — a reported mean, a censored count, a
/// threshold — so there is no single quantity for the outer term to rebind its `observation` to.
/// Silently ignoring the field would let an author believe they had redirected it.
#[test]
fn a_composite_term_must_bind_the_records_own_value() {
    let message = compile_error(json!({"kind": "aggregate_likelihood", "terms": [
        {"id": "reported_mean", "observation": {"kind": "summary", "statistic": "sd"},
         "likelihood": truncated_composite()}
    ]}));
    assert!(
        message.contains("reported_mean") && message.contains("composite"),
        "the rejection must name the term and why: {message}"
    );
}

// ---- the committed worked example ---------------------------------------------------------------

/// The biomarker meta-analysis fixture (`validation/mbma/`) is the worked example of all of this:
/// one endpoint, one `SIGMA_ADD`, and trials that published different summaries. Its recovery
/// evidence is regenerated by `just validation`, which is a slower tier — so this keeps the fixture
/// itself on the every-commit gate, where a grammar change that silently stopped one reporting
/// style from being scored would otherwise go unnoticed until a validation run.
#[test]
fn the_committed_biomarker_meta_analysis_scores_both_reporting_styles() {
    let directory =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/mbma/fixtures");
    let plan = load_model_package(
        std::fs::read(directory.join("biomarker_meta_analysis.model.json"))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .package
    .scientific_model
    .compile()
    .expect("the worked example compiles");
    let events: Value = serde_json::from_slice(
        &std::fs::read(directory.join("biomarker_meta_analysis.events.json")).unwrap(),
    )
    .unwrap();

    // Scores every arm of the population, optionally after scaling one statistic of every record
    // that reports it — the mutation each reporting style's own terms must react to.
    let score_all = |statistic: Option<&str>, factor: f64| -> f64 {
        let mut document = events.clone();
        if let Some(statistic) = statistic {
            for record in document["records"].as_array_mut().unwrap() {
                let reported = record
                    .get("statistics")
                    .and_then(|statistics| statistics.get(statistic))
                    .and_then(Value::as_f64);
                if let Some(value) = reported {
                    record["statistics"][statistic] = json!(value * factor);
                }
            }
        }
        let loaded =
            load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
        let population = compile_event_document(&loaded.document).unwrap();
        population
            .subjects
            .iter()
            .map(|subject| {
                let predictions =
                    simulate_subject(&plan, subject, &[0.0], GenericOdeSolverPolicy::default())
                        .unwrap();
                observation_nll_for_plan(&predictions, &plan).unwrap()
            })
            .sum()
    };

    let baseline = score_all(None, 1.0);
    assert!(
        baseline.is_finite(),
        "every published summary must score finitely, got {baseline}"
    );
    // `q3` is read only by the quartile-reporting term, `sd` only by the guard that selects the
    // mean-reporting one. Both must change the objective, which they cannot if one reporting
    // style's terms have stopped applying.
    let widened_iqr = score_all(Some("q3"), 1.05);
    assert!(
        (widened_iqr - baseline).abs() > 1.0,
        "widening every reported interquartile range moved the objective by only {}",
        widened_iqr - baseline
    );
    // Halved rather than doubled: the quartile trials' conditional-binomial term is defined only
    // while fewer than a quarter of an arm is below the limit, which is exactly the condition
    // under which that arm could report a first quartile above it at all.
    let less_censored = score_all(Some("n_blq"), 0.5);
    assert!(
        (less_censored - baseline).abs() > 1.0,
        "halving every reported below-limit count moved the objective by only {}",
        less_censored - baseline
    );
}

/// Issue #81 axis 1 phase 3: `biomarker_meta_analysis.trial_nested.model.json` extends the same
/// worked example with a real trial-level `KAPPA_TRIAL` block, nesting the 20 arms under their 4
/// trials via a declared `TRIAL` categorical covariate — the real meta-analysis scenario axis 1
/// was deferred to, rather than a toy. It is scored against its own separate
/// `biomarker_meta_analysis.trial_nested.events.json`, redrawn with a genuine trial-level effect
/// baked into the data — not the plain `.events.json` `.model.json`/`.naive.model.json` use, whose
/// own committed recovery evidence must stay pinned to data with no such component (see the
/// generator's own module doc). This proves the extended model *compiles* (a genuine
/// `CompiledGroupTier`, not the phase-1 rejection) and that cross-subject group membership
/// resolves to exactly the right structure against the real population: 4 groups of 5 arms each,
/// correctly labelled. It does not itself simulate or fit the model — see
/// `group_level_stochastic_simulation.rs` for phase 4b-i's stochastic-simulation coverage of this
/// exact fixture, now that `simulate_population_stochastic` supports a group-bearing plan; every
/// *fit*/information entry point still rejects one outright (issue #81 axis 1 phase 2), which is
/// exactly why this fixture is a separate file from `.model.json`/`.naive.model.json` rather than
/// a replacement.
#[test]
fn mbma_biomarker_trial_group_block_compiles_and_resolves_membership() {
    let directory =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/mbma/fixtures");
    let plan = load_model_package(
        std::fs::read(directory.join("biomarker_meta_analysis.trial_nested.model.json"))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .package
    .compile()
    .expect("the trial-nested worked example compiles");
    assert_eq!(plan.group_chain.len(), 1, "exactly one group-level tier");
    let tier = &plan.group_chain[0];
    assert_eq!(tier.covariate, mantra_model::SemanticId("TRIAL".into()));
    assert_eq!(tier.parent, None);
    assert_eq!(
        tier.group_effect_ids,
        [mantra_model::SemanticId("KAPPA_TRIAL".into())]
    );

    let document = load_event_document(
        std::fs::read(directory.join("biomarker_meta_analysis.trial_nested.events.json"))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .document;
    let population = compile_event_document(&document).unwrap();
    assert_eq!(population.subjects.len(), 20, "20 published arms");

    let membership = mantra_engine::group_membership::resolve_group_membership(&plan, &population)
        .expect("group membership resolves against the real population");
    assert_eq!(
        membership.tier_labels,
        vec![vec![
            "T01".to_string(),
            "T02".to_string(),
            "T03".to_string(),
            "T04".to_string(),
        ]]
    );
    assert_eq!(membership.subject_group_path.len(), 20);
    let mut arms_per_trial: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for path in membership.subject_group_path.values() {
        assert_eq!(path.len(), 1);
        *arms_per_trial.entry(path[0].clone()).or_default() += 1;
    }
    assert_eq!(
        arms_per_trial,
        std::collections::BTreeMap::from([
            ("T01".to_string(), 5),
            ("T02".to_string(), 5),
            ("T03".to_string(), 5),
            ("T04".to_string(), 5),
        ])
    );
    // Every arm's own trial label agrees with the subject id's own `T{trial:02d}-D{dose}` prefix
    // (double-checking the resolution, not just its shape) — the arm belongs to the trial its own
    // name says it does.
    for (subject, path) in &membership.subject_group_path {
        let expected_prefix = &subject.0[..3];
        assert_eq!(&path[0], expected_prefix, "subject {}", subject.0);
    }
}
