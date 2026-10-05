//! Design ablations (issue #61): early/late time removal, dose-route change, and the difference
//! between individual and population information, each altering the expected subspace in the
//! analytically predicted way.

mod support;

use mantra_identifiability::*;
use serde_json::{json, Value};
use support::*;

const MODEL: &str = include_str!("../../../validation/design_sampling/fixtures/oral.model.json");
const EVENTS: &str = include_str!("../../../validation/design_sampling/fixtures/oral.events.json");

fn with_observation_times(times: &[f64]) -> String {
    let mut document: Value = serde_json::from_str(EVENTS).unwrap();
    let records = document["records"].as_array_mut().unwrap();
    let mut template = Vec::new();
    let mut row = 0usize;
    for r in records.iter().filter(|r| r["kind"] == "dose") {
        template.push(r.clone());
    }
    let mut out = Vec::new();
    for dose in template {
        let subject = dose["subject"].clone();
        let mut dose = dose;
        dose["source_row"] = json!(row);
        row += 1;
        out.push(dose);
        for t in times {
            out.push(
                json!({"subject": subject, "time": t, "order": null, "source_row": row,
                            "kind": "observation", "value": 1.0}),
            );
            row += 1;
        }
    }
    *records = out;
    document.to_string()
}

fn report_for(events: &str) -> IdentifiabilityReport {
    let (package, population) = load(MODEL, events);
    run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    )
}

#[test]
fn late_only_sampling_leaves_the_absorption_rate_weak_not_the_clearance() {
    // Past ~5 absorption half-lives dC/dlog(Ka) is exponentially small, so the sole weak
    // direction is the one that loads on log_Ka; the early-inclusive design has none.
    let full = report_for(&with_observation_times(&[1.0, 2.0, 6.0, 12.0, 24.0]));
    let late = report_for(&with_observation_times(&[18.0, 24.0, 36.0, 48.0]));
    assert_eq!(
        full.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    let spectrum = late.points[0].spectrum.as_ref().unwrap();
    assert_ne!(
        late.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    let weakest = &spectrum.directions[spectrum.directions.len() - 1];
    assert!(matches!(
        weakest.class,
        DirectionClass::Weak | DirectionClass::Null
    ));
    let ka_loading = weakest
        .loadings
        .iter()
        .find(|l| l.parameter.ends_with("Ka"))
        .map_or(0.0, |l| l.loading.abs());
    assert!(
        ka_loading > 0.9,
        "weakest direction should be log_Ka, got {weakest:?}"
    );
    // and the information it carries is orders of magnitude below the early-inclusive design's
    let full_spectrum = full.points[0].spectrum.as_ref().unwrap();
    assert!(
        spectrum.smallest_eigenvalue < 1e-3 * full_spectrum.smallest_eigenvalue,
        "{} vs {}",
        spectrum.smallest_eigenvalue,
        full_spectrum.smallest_eigenvalue
    );
}

#[test]
fn early_only_sampling_with_two_times_cannot_support_three_coordinates() {
    let early = report_for(&with_observation_times(&[0.25, 0.5]));
    let spectrum = early.points[0].spectrum.as_ref().unwrap();
    assert_eq!(spectrum.numerical_rank, 2);
    assert_eq!(
        early.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
}

#[test]
fn a_dose_route_a_single_route_model_does_not_declare_is_a_failed_point_not_a_coerced_design() {
    // An intravenous bolus into an extravascular-first-order model is an explicit validation
    // error in the engine; the assessment reports a failed, indeterminate point carrying that
    // error, and counts it in the denominators, instead of scoring some other design.
    let mut document: Value =
        serde_json::from_str(&with_observation_times(&[0.5, 1.0, 2.0, 6.0, 12.0])).unwrap();
    for record in document["records"].as_array_mut().unwrap() {
        if record["kind"] == "dose" {
            record["administration"] = json!("iv");
        }
    }
    let (package, population) = load(MODEL, &document.to_string());
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(report.state, IdentifiabilityState::Indeterminate);
    assert_eq!(report.denominators.points_failed, 1);
    assert_eq!(report.denominators.points_assessed, 0);
    let point = &report.points[0];
    assert!(point.spectrum.is_none());
    assert!(point
        .error
        .as_ref()
        .unwrap()
        .contains("intravenous bolus dose event used with a one_compartment_linear model"));
}

/// The design-sampling oral model with its single route replaced by the route set `{iv,
/// extravascular}` (issue #259): the same disposition, one model for every route.
fn multi_route_model() -> String {
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let component = &mut document["scientific_model"]["components"][0];
    let object = component.as_object_mut().unwrap();
    object.remove("administration");
    object.remove("absorption_rate");
    object.insert(
        "routes".into(),
        json!({"iv": {}, "extravascular": {"absorption_rate": "Ka_i"}}),
    );
    document.to_string()
}

/// Every subject's first dose given as `first`, and, when `then` is set, a second dose as `then`
/// 48 h later, each followed by the same observation times.
fn with_routes_given(first: &str, then: Option<&str>) -> String {
    let mut document: Value = serde_json::from_str(EVENTS).unwrap();
    let records = document["records"].as_array_mut().unwrap();
    let templates: Vec<Value> = records
        .iter()
        .filter(|r| r["kind"] == "dose")
        .cloned()
        .collect();
    let mut out = Vec::new();
    let mut row = 0usize;
    for template in templates {
        for (offset, route) in [(0.0, Some(first)), (48.0, then)] {
            let Some(route) = route else { continue };
            let mut dose = template.clone();
            dose["source_row"] = json!(row);
            dose["time"] = json!(offset);
            dose["administration"] = json!(route);
            row += 1;
            let subject = dose["subject"].clone();
            out.push(dose);
            for t in [0.5, 1.0, 2.0, 6.0, 12.0, 24.0] {
                out.push(
                    json!({"subject": subject, "time": offset + t, "order": null,
                           "source_row": row, "kind": "observation", "value": 1.0}),
                );
                row += 1;
            }
        }
    }
    *records = out;
    document.to_string()
}

fn multi_route_report(events: &str) -> IdentifiabilityReport {
    let (package, population) = load(&multi_route_model(), events);
    run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    )
}

#[test]
fn route_changes_alter_the_expected_subspace_of_one_model_ka_is_null_under_iv_only() {
    // The dose-route ablation as a *design* change on a single model (issue #259): the
    // absorption rate is exactly uninformed when every dose is intravenous, informed under an
    // oral design, and the crossover informs it too. Wrong implementation caught: an IV dose
    // that leaks into the depot (Ka would carry information), or an IV design that is rejected
    // instead of assessed.
    let iv = multi_route_report(&with_routes_given("iv", None));
    let oral = multi_route_report(&with_routes_given("extravascular", None));
    let crossover = multi_route_report(&with_routes_given("iv", Some("extravascular")));
    assert_eq!(iv.denominators.points_failed, 0);
    assert_eq!(iv.denominators.points_assessed, 1);
    assert_eq!(
        iv.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    let spectrum = iv.points[0].spectrum.as_ref().unwrap();
    let coordinates = spectrum.eigenvalues.len();
    assert_eq!(spectrum.null_dimension, 1, "{spectrum:?}");
    assert_eq!(spectrum.numerical_rank, coordinates - 1);
    // The null direction is the absorption rate itself, and nothing else.
    let null = spectrum
        .directions
        .iter()
        .find(|d| d.class == DirectionClass::Null)
        .unwrap();
    let ka = null
        .loadings
        .iter()
        .find(|l| l.parameter.ends_with("Ka"))
        .map_or(0.0, |l| l.loading.abs());
    assert!(ka > 0.999, "null direction should be log_Ka: {null:?}");
    for design in [&oral, &crossover] {
        assert_eq!(
            design.state,
            IdentifiabilityState::LocallyIdentifiedAtTestedPoints
        );
        assert_eq!(
            design.points[0].spectrum.as_ref().unwrap().null_dimension,
            0
        );
    }
}

/// The multi-route model with a route-scoped absolute bioavailability on the oral route (issue
/// #259): `F` scales only extravascular doses.
fn bioavailability_model() -> String {
    let mut document: Value = serde_json::from_str(&multi_route_model()).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "F", "value": 0.6, "unit": {"symbol": "1"},
               "domain": "positive", "role": "structural"}));
    model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "F_i", "unit": {"symbol": "1"},
               "expression": {"op": "fixed", "id": "F"}}));
    model["components"][0]["routes"]["extravascular"]["dose_values"] =
        json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    document.to_string()
}

#[test]
fn absolute_bioavailability_is_informed_only_when_both_routes_are_observed() {
    // The crossover subspace table on one model: which coordinates a design informs depends on
    // which routes it exercises. IV-only leaves Ka and F exactly uninformed (the depot is never
    // filled, so neither reaches a prediction); oral-only leaves one direction null, the
    // exposure combination F/(CL, V) that only the intravenous leg separates; the crossover
    // informs all of them. Wrong implementation caught: F applied to the wrong route, or an oral
    // dose that ignores the route's own source.
    let model = bioavailability_model();
    let report = |events: String| {
        let (package, population) = load(&model, &events);
        run(
            &package,
            &population,
            &request(OperatorSpec::EtaZeroExpectedFim),
        )
    };
    let iv = report(with_routes_given("iv", None));
    let oral = report(with_routes_given("extravascular", None));
    let crossover = report(with_routes_given("iv", Some("extravascular")));
    let null_loadings = |report: &IdentifiabilityReport| -> Vec<(usize, Vec<String>)> {
        let spectrum = report.points[0].spectrum.as_ref().unwrap();
        vec![(
            spectrum.null_dimension,
            spectrum
                .directions
                .iter()
                .filter(|d| d.class == DirectionClass::Null)
                .flat_map(|d| d.loadings.iter().map(|l| l.parameter.clone()))
                .collect(),
        )]
    };
    let (iv_null, iv_names) = null_loadings(&iv).remove(0);
    let (oral_null, oral_names) = null_loadings(&oral).remove(0);
    let (cross_null, _) = null_loadings(&crossover).remove(0);
    assert_eq!(iv_null, 2, "{iv_names:?}");
    assert!(iv_names.iter().any(|n| n.ends_with("Ka")));
    assert!(iv_names.iter().any(|n| n.ends_with("F")));
    assert_eq!(oral_null, 1, "{oral_names:?}");
    assert!(oral_names.iter().any(|n| n.ends_with("F")));
    assert!(oral_names.iter().any(|n| n.ends_with("CL")));
    assert_eq!(cross_null, 0);
    assert_eq!(
        crossover.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    // Evidence export for `validation/multi_route/README.md` (`just validation` sets the directory).
    if let Some(directory) = std::env::var_os("MANTRA_MULTI_ROUTE_TABLE_DIR") {
        let describe = |name: &str, report: &IdentifiabilityReport| {
            let spectrum = report.points[0].spectrum.as_ref().unwrap();
            let null_loadings: Vec<Value> = spectrum
                .directions
                .iter()
                .filter(|d| d.class == DirectionClass::Null)
                .map(|d| {
                    json!(d
                        .loadings
                        .iter()
                        .map(|l| json!({"parameter": l.parameter, "loading": l.loading}))
                        .collect::<Vec<_>>())
                })
                .collect();
            json!({
                "design": name,
                "state": format!("{:?}", report.state),
                "null_dimension": spectrum.null_dimension,
                "numerical_rank": spectrum.numerical_rank,
                "eigenvalues": spectrum.eigenvalues,
                "null_directions": null_loadings,
            })
        };
        let table = json!({
            "issue": 259,
            "model": "one_compartment_linear routes {iv, extravascular}, route-scoped F",
            "designs": [describe("iv_only", &iv), describe("oral_only", &oral),
                        describe("crossover", &crossover)],
        });
        let path = std::path::Path::new(&directory).join("identifiability_table.json");
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(path, serde_json::to_string_pretty(&table).unwrap() + "\n").unwrap();
    }
}

#[test]
fn individual_information_can_be_null_while_the_population_design_is_not() {
    // One observation per subject: each subject alone has rank 1 for any three coordinates.
    // Staggering the three sampling times across subjects makes the population operator full
    // rank. Neither statement generalizes to the other.
    let times = [2.0, 6.0, 12.0];
    let mut document: Value = serde_json::from_str(EVENTS).unwrap();
    let records = document["records"].as_array_mut().unwrap();
    let mut out = Vec::new();
    let mut row = 0usize;
    let subjects: Vec<Value> = records
        .iter()
        .filter(|r| r["kind"] == "dose")
        .cloned()
        .collect();
    for (subject_index, mut dose) in subjects.into_iter().enumerate() {
        let subject = dose["subject"].clone();
        dose["source_row"] = json!(row);
        row += 1;
        out.push(dose);
        out.push(
            json!({"subject": subject, "time": times[subject_index % 3], "order": null,
                        "source_row": row, "kind": "observation", "value": 1.0}),
        );
        row += 1;
    }
    *records = out;
    let (package, population) = load(MODEL, &document.to_string());
    let population_report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(
        population_report.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    let first = population.filter_subjects(|s| s.subject.0 == population.subjects[0].subject.0);
    let individual = run(&package, &first, &request(OperatorSpec::EtaZeroExpectedFim));
    assert_eq!(
        individual.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    assert_eq!(
        individual.points[0]
            .spectrum
            .as_ref()
            .unwrap()
            .numerical_rank,
        1
    );
    // the limitations text names the random-effect treatment instead of claiming either
    assert!(population_report
        .limitations
        .iter()
        .any(|l| l.contains("population level") && l.contains("does not claim")));
}
