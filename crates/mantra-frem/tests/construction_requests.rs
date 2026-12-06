//! What a FREM construction request may ask for and what the data must hold for it (issues #212
//! and #302): every refusal names the covariate, level, cell or parameter it refuses, and the
//! interactions and named shift targets the general location model takes start where the
//! construction's module documentation says.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_frem::request::FremCategoricalRequestModel;
use mantra_frem::{
    construct, FremCategoricalRequest, FremConstructionRequest, FremCovariateRequest,
    FREM_CONSTRUCTION_REQUEST_SCHEMA,
};
use mantra_model::frem::FremTransform;
use mantra_model::load_model_package;
use mantra_types::math::ln;
use serde_json::{json, Value};

const BASE: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");

/// One subject's covariate records: each covariate's value, or `None` for the declared missing
/// state `not_recorded`.
type Subject = Vec<(&'static str, Option<Value>)>;

/// A population from declared covariates (and optional series), each subject with its covariate
/// records, one dose and one observation.
fn build(covariates: Value, series: Option<Value>, subjects: &[Subject]) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (i, subject) in subjects.iter().enumerate() {
        let id = format!("S{i:02}");
        let mut push = |mut record: Value| {
            record["subject"] = json!(id);
            record["order"] = Value::Null;
            record["source_row"] = json!(records.len());
            records.push(record);
        };
        for (covariate, value) in subject {
            let mut record =
                json!({"time": 0.0, "kind": "covariate_value", "covariate": covariate});
            match value {
                Some(value) => record["value"] = value.clone(),
                None => record["missing"] = json!("not_recorded"),
            }
            push(record);
        }
        push(
            json!({"time": 0.0, "kind": "dose", "administration": "extravascular", "amount": 100.0}),
        );
        push(json!({"time": 2.0, "kind": "observation", "value": 2.0 + 0.01 * i as f64}));
    }
    let mut document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": covariates,
        "records": records
    });
    if let Some(series) = series {
        document["series"] = series;
    }
    compile_event_document(
        &load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap()
}

fn numeric(id: &str, unit: &str) -> Value {
    json!({"id": id, "value": {"type": "numeric", "unit": unit},
           "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}})
}

fn categorical(id: &str, levels: &[&str]) -> Value {
    json!({"id": id, "value": {"type": "categorical", "levels": levels},
           "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}})
}

fn continuous(covariate: &str, transform: FremTransform) -> FremCovariateRequest {
    FremCovariateRequest {
        covariate: covariate.into(),
        transform,
        unit: None,
        effect: None,
        mean: None,
    }
}

fn level(covariate: &str, reference: &str) -> FremCategoricalRequest {
    FremCategoricalRequest {
        covariate: covariate.into(),
        reference: reference.into(),
        shifts: None,
        model: FremCategoricalRequestModel::GeneralLocation,
    }
}

fn request(
    covariates: Vec<FremCovariateRequest>,
    categorical: Vec<FremCategoricalRequest>,
) -> FremConstructionRequest {
    FremConstructionRequest {
        schema_version: FREM_CONSTRUCTION_REQUEST_SCHEMA.into(),
        covariates,
        targets: Some(vec!["ETA_CL".into(), "ETA_V".into()]),
        hold_response_covariance: false,
        hold_means: false,
        categorical,
        interactions: Vec::new(),
        minimum_cell_subjects: 1,
    }
}

fn refused(population: &SegmentedPopulation, request: &FremConstructionRequest) -> String {
    construct(BASE.as_bytes(), population, request)
        .unwrap_err()
        .to_string()
}

#[track_caller]
fn assert_names(message: &str, expected: &str) {
    assert!(
        message.contains(expected),
        "{message}\n  wanted: {expected}"
    );
}

/// Twelve subjects: weight `60 + 2 i` kg, age `30 + 3 i` years (with a wobble so the two are not
/// collinear), `RACE` cycling W, B, A and `SEX` cycling M, M, F, F (so every race-sex cell is
/// observed).
fn rich_population() -> SegmentedPopulation {
    let races = ["W", "B", "A"];
    let sexes = ["M", "M", "F", "F"];
    let subjects: Vec<Subject> = (0..12)
        .map(|i| {
            vec![
                ("WT", Some(json!(60.0 + 2.0 * i as f64))),
                (
                    "AGE",
                    Some(json!(30.0 + 3.0 * i as f64 + [0.0, 4.0, -3.0][i % 3])),
                ),
                ("RACE", Some(json!(races[i % 3]))),
                ("SEX", Some(json!(sexes[i % 4]))),
            ]
        })
        .collect();
    build(
        json!([
            numeric("WT", "kg"),
            numeric("AGE", "a"),
            categorical("RACE", &["W", "B", "A"]),
            categorical("SEX", &["M", "F"])
        ]),
        None,
        &subjects,
    )
}

#[test]
fn a_request_names_its_schema_its_covariates_once_and_its_targets() {
    let population = rich_population();
    let wt = || continuous("WT", FremTransform::Log { reference: 70.0 });
    let mut wrong = request(vec![wt()], Vec::new());
    wrong.schema_version = "mantra.frem-construction-request/v0".into();
    assert_names(
        &refused(&population, &wrong),
        "a FREM construction request is mantra.frem-construction-request/v1alpha1, not \
         mantra.frem-construction-request/v0",
    );
    assert_names(
        &refused(&population, &request(Vec::new(), Vec::new())),
        "names at least one covariate",
    );
    assert_names(
        &refused(&population, &request(vec![wt()], vec![level("WT", "W")])),
        "names covariate WT twice",
    );
    let mut empty = request(vec![wt()], Vec::new());
    empty.targets = Some(Vec::new());
    assert_names(
        &refused(&population, &empty),
        "targets, where given, name at least one effect",
    );
    let mut unknown = request(vec![wt()], Vec::new());
    unknown.targets = Some(vec!["ETA_Q".into()]);
    assert_names(
        &refused(&population, &unknown),
        "target ETA_Q is not a random effect of block IIV",
    );
}

#[test]
fn a_continuous_covariate_is_a_declared_numeric_baseline_in_a_unit_of_its_dimension() {
    let subjects: Vec<Subject> = (0..6)
        .map(|i| {
            vec![
                ("WT", Some(json!(60.0 + i as f64))),
                ("RACE", Some(json!(["W", "B"][i % 2]))),
            ]
        })
        .collect();
    let series = json!([{"id": "DOSE_PERIOD", "value": {"type": "categorical", "levels": ["1"]},
                         "missingness": {"policy": "forbidden"}}]);
    let population = build(
        json!([numeric("WT", "kg"), categorical("RACE", &["W", "B"])]),
        Some(series),
        &subjects,
    );
    let identity = FremTransform::Identity { reference: 0.0 };
    assert_names(
        &refused(
            &population,
            &request(vec![continuous("DOSE_PERIOD", identity)], Vec::new()),
        ),
        "covariate DOSE_PERIOD is a time-varying series",
    );
    assert_names(
        &refused(
            &population,
            &request(vec![continuous("HT", identity)], Vec::new()),
        ),
        "covariate HT is not declared by the event document",
    );
    assert_names(
        &refused(
            &population,
            &request(vec![continuous("RACE", identity)], Vec::new()),
        ),
        "covariate RACE is not numeric",
    );
    let mut hours = continuous("WT", identity);
    hours.unit = Some("h".into());
    assert_names(
        &refused(&population, &request(vec![hours], Vec::new())),
        "covariate WT is recorded in kg, not a unit of h's dimension",
    );
    // A unit of the same dimension is a scale: grams read the kilograms as a thousand times more.
    let mut grams = continuous(
        "WT",
        FremTransform::Identity {
            reference: 70_000.0,
        },
    );
    grams.unit = Some("g".into());
    let built = construct(
        BASE.as_bytes(),
        &population,
        &request(vec![grams], Vec::new()),
    )
    .unwrap();
    let record = &built.record.covariates[0];
    assert_eq!(
        (record.unit.as_str(), record.recorded_unit.as_str()),
        ("g", "kg")
    );
    let expected = (0..6)
        .map(|i| 1000.0 * (60.0 + i as f64) - 70_000.0)
        .sum::<f64>()
        / 6.0;
    assert!(
        (record.coordinate_mean - expected).abs() < 1e-9,
        "{} vs {expected}",
        record.coordinate_mean
    );
    // The same names under the categorical model.
    let categorical_refusal =
        |name: &str| refused(&population, &request(Vec::new(), vec![level(name, "W")]));
    assert_names(
        &categorical_refusal("DOSE_PERIOD"),
        "covariate DOSE_PERIOD is a time-varying series",
    );
    assert_names(
        &categorical_refusal("HT"),
        "covariate HT is not declared by the event document",
    );
    assert_names(
        &categorical_refusal("WT"),
        "covariate WT is requested as categorical, but the event document declares it numeric",
    );
    assert_names(
        &refused(&population, &request(Vec::new(), vec![level("RACE", "O")])),
        "categorical covariate RACE's reference O is not one of its declared levels",
    );
}

#[test]
fn a_base_with_a_frem_section_and_degenerate_covariates_are_refused_by_name() {
    let frem = include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json");
    let events = include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json");
    let fixture = compile_event_document(&load_event_document(events).unwrap().document).unwrap();
    let wt = || continuous("WT", FremTransform::Log { reference: 70.0 });
    let again = construct(frem.as_bytes(), &fixture, &request(vec![wt()], Vec::new()))
        .unwrap_err()
        .to_string();
    assert_names(&again, "the base model already declares a `frem` section");

    // WT recorded in the first half, AGE in the second: never together.
    let apart: Vec<Subject> = (0..8)
        .map(|i| {
            let (wt, age) = if i < 4 {
                (Some(json!(60.0 + i as f64)), None)
            } else {
                (None, Some(json!(30.0 + i as f64)))
            };
            vec![("WT", wt), ("AGE", age)]
        })
        .collect();
    let declared = json!([numeric("WT", "kg"), numeric("AGE", "a")]);
    let both = || {
        vec![
            wt(),
            continuous("AGE", FremTransform::Identity { reference: 40.0 }),
        ]
    };
    assert_names(
        &refused(
            &build(declared.clone(), None, &apart),
            &request(both(), Vec::new()),
        ),
        "covariates AGE and WT are observed together in 0 subject(s)",
    );
    // A constant weight.
    let constant: Vec<Subject> = (0..5)
        .map(|i| {
            vec![
                ("WT", Some(json!(70.0))),
                ("AGE", Some(json!(30.0 + i as f64))),
            ]
        })
        .collect();
    assert_names(
        &refused(
            &build(declared.clone(), None, &constant),
            &request(both(), Vec::new()),
        ),
        "covariate WT is constant over the subjects that record it",
    );
    // Age a linear function of log-weight: the sample covariance is singular.
    let collinear: Vec<Subject> = (0..6)
        .map(|i| {
            let wt = 60.0 + 5.0 * i as f64;
            let z = ln(wt / 70.0);
            vec![
                ("WT", Some(json!(wt))),
                ("AGE", Some(json!(40.0 + 10.0 * z))),
            ]
        })
        .collect();
    assert_names(
        &refused(
            &build(declared.clone(), None, &collinear),
            &request(both(), Vec::new()),
        ),
        "the covariates' sample covariance is not positive definite",
    );
    // Nearly collinear: allowed, and the record says the effects are poorly separated.
    let correlated: Vec<Subject> = (0..6)
        .map(|i| {
            let wt = 60.0 + 5.0 * i as f64;
            let z = ln(wt / 70.0);
            let wobble = [0.05, -0.05, 0.0, 0.05, -0.05, 0.0][i];
            vec![
                ("WT", Some(json!(wt))),
                ("AGE", Some(json!(40.0 + 10.0 * z + wobble))),
            ]
        })
        .collect();
    let built = construct(
        BASE.as_bytes(),
        &build(declared, None, &correlated),
        &request(both(), Vec::new()),
    )
    .unwrap();
    let covariance = &built.record.initial_covariance;
    let correlation = covariance[1][0] / (covariance[0][0] * covariance[1][1]).sqrt();
    assert!(correlation > 0.95, "{correlation}");
    assert!(
        built.record.diagnostics.iter().any(|d| d.contains(&format!(
            "covariates AGE and WT are correlated {correlation:.3}"
        ))),
        "{:?}",
        built.record.diagnostics
    );
}

/// Issue #213: under missing values the starting covariance from every available value can fail
/// to be positive definite for data in which no covariate determines another (the subjects that
/// record both sit far from each covariate's mean over the subjects that record it). The
/// construction then starts from each pair's own correlation, says so, and still refuses a
/// covariate that is a function of another.
#[test]
fn a_starting_covariance_that_missing_values_alone_make_indefinite_is_started_from_the_pairs() {
    let declared = json!([numeric("WT", "kg"), numeric("AGE", "a")]);
    let both = || {
        vec![
            continuous("WT", FremTransform::Log { reference: 70.0 }),
            continuous("AGE", FremTransform::Identity { reference: 40.0 }),
        ]
    };
    let mut subjects: Vec<Subject> = [(120.0, 70.0), (125.0, 74.0), (130.0, 71.0)]
        .iter()
        .map(|&(wt, age)| vec![("WT", Some(json!(wt))), ("AGE", Some(json!(age)))])
        .collect();
    for i in 0..10 {
        let step = 0.4 * i as f64;
        subjects.push(vec![("WT", Some(json!(60.0 + step))), ("AGE", None)]);
        subjects.push(vec![("WT", None), ("AGE", Some(json!(30.0 + step)))]);
    }
    let built = construct(
        BASE.as_bytes(),
        &build(declared.clone(), None, &subjects),
        &request(both(), Vec::new()),
    )
    .unwrap();
    assert!(
        built
            .record
            .diagnostics
            .iter()
            .any(|d| d.contains("each pair's own correlation")),
        "{:?}",
        built.record.diagnostics
    );
    let covariance = &built.record.initial_covariance;
    let correlation = covariance[1][0] / (covariance[0][0] * covariance[1][1]).sqrt();
    // The three subjects that record both: 0.2514 between log weight and age.
    assert!((correlation - 0.2514).abs() < 1e-3, "{correlation}");
    // The same mask with age a function of log weight where both are recorded: still refused.
    let mut determined = subjects.clone();
    for (subject, wt) in determined.iter_mut().zip([120.0_f64, 125.0, 130.0]) {
        subject[1] = ("AGE", Some(json!(40.0 + 60.0 * ln(wt / 70.0))));
    }
    assert_names(
        &refused(
            &build(declared, None, &determined),
            &request(both(), Vec::new()),
        ),
        "the covariates' sample covariance is not positive definite",
    );
}

/// A base whose block declares a block-diagonal structure and a Cholesky factor: the targets are
/// read by group and the response factor is the declared one, to the bit.
#[test]
fn a_structured_base_with_a_declared_factor_keeps_its_groups_and_its_factor() {
    let mut base: Value = serde_json::from_str(BASE).unwrap();
    let block = &mut base["scientific_model"]["random_effects"][0];
    // covariance [[0.09, 0.01, 0], [0.01, 0.09, 0], [0, 0, 0.16]] by its factor.
    let l10 = 0.01 / 0.3;
    let l11 = (0.09f64 - l10 * l10).sqrt();
    block["covariance_cholesky"] = json!([[0.3, 0.0, 0.0], [l10, l11, 0.0], [0.0, 0.0, 0.4]]);
    block["structure"] =
        json!({"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]});
    let base_bytes = serde_json::to_vec(&base).unwrap();
    let subjects: Vec<Subject> = (0..6)
        .map(|i| vec![("WT", Some(json!(60.0 + 3.0 * i as f64)))])
        .collect();
    let population = build(json!([numeric("WT", "kg")]), None, &subjects);
    let mut held = request(
        vec![continuous("WT", FremTransform::Log { reference: 70.0 })],
        Vec::new(),
    );
    held.hold_means = true;
    let built = construct(&base_bytes, &population, &held).unwrap();
    assert_eq!(built.record.targets, ["ETA_CL", "ETA_V"]);
    let package = load_model_package(&built.package).unwrap().package;
    let joint = package.scientific_model.random_effects[0]
        .covariance_cholesky
        .clone()
        .unwrap();
    assert_eq!(joint[1][..2], [l10, l11]);
    assert_eq!(joint[2][2], 0.4);
    // The weight row: no factor entry toward ETA_KA, its own pivot the sample SD of ln(WT/70).
    let z: Vec<f64> = (0..6).map(|i| ln((60.0 + 3.0 * i as f64) / 70.0)).collect();
    let mean = z.iter().sum::<f64>() / 6.0;
    let sd = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 5.0).sqrt();
    assert_eq!(joint[3][2], 0.0);
    assert!((joint[3][3] - sd).abs() < 1e-15, "{} vs {sd}", joint[3][3]);
    // `hold_means` holds the mean parameter (and only it: the response block is free).
    let held_request = serde_json::to_value(built.held_request.unwrap()).unwrap();
    let held_text = held_request.to_string();
    assert!(held_text.contains("MU_WT"), "{held_text}");
    assert!(!held_text.contains("ETA_CL"), "{held_text}");
    // The groups cut by a target are refused by their effects.
    let mut cut = request(
        vec![continuous("WT", FremTransform::Log { reference: 70.0 })],
        Vec::new(),
    );
    cut.targets = Some(vec!["ETA_CL".into(), "ETA_KA".into()]);
    let message = construct(&base_bytes, &population, &cut)
        .unwrap_err()
        .to_string();
    assert_names(
        &message,
        "cut a group of correlated random effects (ETA_CL, ETA_V)",
    );
}

#[test]
fn the_general_location_models_shift_targets_are_named_effects_or_covariates() {
    let population = rich_population();
    let wt = || continuous("WT", FremTransform::Log { reference: 70.0 });
    // Interactions with no general-location covariate.
    let mut lonely = request(vec![wt()], Vec::new());
    lonely.interactions = vec![vec!["RACE".into(), "SEX".into()]];
    assert_names(
        &refused(&population, &lonely),
        "an interaction names categorical covariates under the general location model, and \
         the request has none",
    );
    // A shift target that is neither.
    let mut stray = level("RACE", "W");
    stray.shifts = Some(vec!["ETA_KA".into()]);
    assert_names(
        &refused(&population, &request(vec![wt()], vec![stray])),
        "a categorical shift targets ETA_KA, which is neither a targeted response effect nor a \
         continuous covariate",
    );
    // Named by response effect and by covariate id (`WT`, whose coordinate is `Z_WT`).
    let mut named = level("RACE", "W");
    named.shifts = Some(vec!["ETA_V".into(), "WT".into()]);
    let built = construct(
        BASE.as_bytes(),
        &population,
        &request(vec![wt()], vec![named]),
    )
    .unwrap();
    let mut parameters: Vec<&str> = built
        .record
        .shifts
        .iter()
        .map(|s| s.parameter.as_str())
        .collect();
    parameters.sort_unstable();
    assert_eq!(
        parameters,
        [
            "D_RACE_A_ETA_V",
            "D_RACE_A_Z_WT",
            "D_RACE_B_ETA_V",
            "D_RACE_B_Z_WT"
        ]
    );
    // The B shift of the log-weight coordinate starts at the B subjects' mean less W's.
    let z = |i: usize| ln((60.0 + 2.0 * i as f64) / 70.0);
    let mean_of = |r: usize| {
        let values: Vec<f64> = (0..12).filter(|i| i % 3 == r).map(z).collect();
        values.iter().sum::<f64>() / values.len() as f64
    };
    let initial = |parameter: &str| {
        built
            .record
            .shifts
            .iter()
            .find(|s| s.parameter == parameter)
            .unwrap()
            .initial
    };
    assert!((initial("D_RACE_B_Z_WT") - (mean_of(1) - mean_of(0))).abs() < 1e-14);
    assert!((initial("D_RACE_A_Z_WT") - (mean_of(2) - mean_of(0))).abs() < 1e-14);
    assert_eq!(initial("D_RACE_B_ETA_V"), 0.0);
    // A parameter id the construction would add that a covariate's mean already takes.
    let mut clash = wt();
    clash.mean = Some("D_RACE_B_ETA_CL".into());
    assert_names(
        &refused(&population, &request(vec![clash], vec![level("RACE", "W")])),
        "the parameter id D_RACE_B_ETA_CL the construction would add is already taken",
    );
}

/// A level whose subjects never record the continuous covariate: its shift starts at zero, and
/// the record says why.
#[test]
fn a_shift_with_no_subject_to_read_starts_at_zero_and_says_so() {
    let subjects: Vec<Subject> = (0..9)
        .map(|i| {
            let race = ["W", "B", "A"][i % 3];
            let wt = (race != "A").then(|| json!(60.0 + 2.0 * i as f64));
            vec![("WT", wt), ("RACE", Some(json!(race)))]
        })
        .collect();
    let population = build(
        json!([numeric("WT", "kg"), categorical("RACE", &["W", "B", "A"])]),
        None,
        &subjects,
    );
    let built = construct(
        BASE.as_bytes(),
        &population,
        &request(
            vec![continuous("WT", FremTransform::Log { reference: 70.0 })],
            vec![level("RACE", "W")],
        ),
    )
    .unwrap();
    let shift = built
        .record
        .shifts
        .iter()
        .find(|s| s.parameter == "D_RACE_A_Z_WT")
        .unwrap();
    assert_eq!(shift.initial, 0.0);
    assert!(
        built.record.diagnostics.iter().any(|d| d
            .contains("WT is recorded in no subject of level A or of the reference level of RACE")),
        "{:?}",
        built.record.diagnostics
    );
}

/// Issue #302: an interaction of two categorical covariates declares one shift per combination
/// of their non-reference levels and target, starting at zero, and compiles to the section's
/// `interactions`.
#[test]
fn an_interaction_declares_each_combination_of_non_reference_levels() {
    let population = rich_population();
    let mut interacting = request(Vec::new(), vec![level("RACE", "W"), level("SEX", "M")]);
    interacting.interactions = vec![vec!["SEX".into(), "RACE".into()]];
    let built = construct(BASE.as_bytes(), &population, &interacting).unwrap();
    let interactions: Vec<(&str, f64)> = built
        .record
        .shifts
        .iter()
        .filter(|s| s.levels.len() == 2)
        .map(|s| (s.parameter.as_str(), s.initial))
        .collect();
    // RACE in {B, A} by SEX = F, on ETA_CL and ETA_V; sorted by the covariates' request order.
    assert_eq!(
        interactions,
        [
            ("D_RACE_B_SEX_F_ETA_CL", 0.0),
            ("D_RACE_B_SEX_F_ETA_V", 0.0),
            ("D_RACE_A_SEX_F_ETA_CL", 0.0),
            ("D_RACE_A_SEX_F_ETA_V", 0.0),
        ]
    );
    // Six cells, the reference (W, M) last; each observed in two subjects.
    let cells = &built.record.cells;
    assert_eq!(cells.len(), 6);
    assert_eq!(cells[5].levels["RACE"], "W");
    assert_eq!(cells[5].levels["SEX"], "M");
    assert!(cells.iter().all(|c| c.observed_subjects == 2));
    assert!(cells
        .iter()
        .all(|c| (c.initial_probability - 1.0 / 6.0).abs() < 1e-15));
    assert!(cells[5].logit.is_none());
    let plan = load_model_package(&built.package)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let section = plan.model.frem.as_ref().unwrap();
    assert_eq!(section.interactions.len(), 1);
    let interaction = &section.interactions[0];
    let members: Vec<&str> = interaction
        .covariates
        .iter()
        .map(|c| c.0.as_str())
        .collect();
    assert_eq!(members, ["RACE", "SEX"]);
    assert_eq!(interaction.shifts.len(), 2);
    assert_eq!(interaction.shifts[0].levels.len(), 2);
    // Equal cell counts: every logit starts at ln(1) and the fitted weights are uniform.
    for weight in plan.population_mixture.as_ref().unwrap().weights.values() {
        assert!((weight - 1.0 / 6.0).abs() < 1e-15, "{weight}");
    }
    // An interaction must name two distinct covariates of the request.
    let mut unknown = interacting.clone();
    unknown.interactions = vec![vec!["RACE".into(), "SMOKER".into()]];
    assert_names(
        &refused(&population, &unknown),
        "an interaction names SMOKER, which is not a categorical covariate of the request",
    );
    let mut repeated = interacting.clone();
    repeated.interactions = vec![vec!["RACE".into(), "RACE".into()]];
    assert_names(
        &refused(&population, &repeated),
        "an interaction names two or more distinct categorical covariates",
    );
    let mut single = interacting;
    single.interactions = vec![vec!["RACE".into()]];
    assert_names(
        &refused(&population, &single),
        "an interaction names two or more distinct categorical covariates",
    );
}

#[test]
fn the_threshold_model_takes_at_most_two_ordinals_with_no_shifts_and_every_level_recorded() {
    let threshold = |covariate: &str, reference: &str| FremCategoricalRequest {
        model: FremCategoricalRequestModel::Threshold,
        ..level(covariate, reference)
    };
    let subjects: Vec<Subject> = (0..9)
        .map(|i| {
            vec![
                ("G1", Some(json!(["1", "2", "3"][i % 3]))),
                ("G2", Some(json!(["1", "2"][i % 2]))),
                ("G3", Some(json!(["1", "2"][(i / 2) % 2]))),
                ("G4", Some(json!(if i == 0 { "2" } else { "1" }))),
            ]
        })
        .collect();
    let population = build(
        json!([
            categorical("G1", &["1", "2", "3"]),
            categorical("G2", &["1", "2"]),
            categorical("G3", &["1", "2"]),
            categorical("G4", &["1", "2"])
        ]),
        None,
        &subjects,
    );
    assert_names(
        &refused(
            &population,
            &request(
                Vec::new(),
                vec![
                    threshold("G1", "1"),
                    threshold("G2", "1"),
                    threshold("G3", "1"),
                ],
            ),
        ),
        "the request models 3 ordinal covariates under the threshold model",
    );
    let mut shifted = threshold("G1", "1");
    shifted.shifts = Some(vec!["ETA_CL".into()]);
    assert_names(
        &refused(&population, &request(Vec::new(), vec![shifted])),
        "ordinal covariate G1 is requested under the threshold model, which has no shifts",
    );
    let mut sparse = request(Vec::new(), vec![threshold("G4", "1")]);
    sparse.minimum_cell_subjects = 2;
    assert_names(
        &refused(&population, &sparse),
        "level 2 of ordinal covariate G4 is recorded in 1 subject(s), fewer than the request's \
         minimum_cell_subjects (2)",
    );
    // A threshold id a covariate's mean already takes.
    let numeric_population = {
        let subjects: Vec<Subject> = (0..9)
            .map(|i| {
                vec![
                    ("WT", Some(json!(60.0 + 2.0 * i as f64))),
                    ("G1", Some(json!(["1", "2", "3"][i % 3]))),
                ]
            })
            .collect();
        build(
            json!([numeric("WT", "kg"), categorical("G1", &["1", "2", "3"])]),
            None,
            &subjects,
        )
    };
    let mut clash = continuous("WT", FremTransform::Log { reference: 70.0 });
    clash.mean = Some("TAU_G1_2".into());
    assert_names(
        &refused(
            &numeric_population,
            &request(vec![clash], vec![threshold("G1", "1")]),
        ),
        "the parameter id TAU_G1_2 the construction would add is already taken",
    );
    // Two ordinals: each its own latent row and thresholds at the cumulative frequencies.
    let built = construct(
        BASE.as_bytes(),
        &population,
        &request(Vec::new(), vec![threshold("G1", "1"), threshold("G2", "1")]),
    )
    .unwrap();
    let thresholds: Vec<(&str, f64)> = built
        .record
        .thresholds
        .iter()
        .map(|t| (t.parameter.as_str(), t.initial))
        .collect();
    let quantile = mantra_engine::diagnostics::standard_normal_quantile;
    assert_eq!(
        thresholds,
        [
            ("TAU_G1_1", quantile(3.0 / 9.0)),
            ("TAU_G1_2", quantile(6.0 / 9.0)),
            ("TAU_G2_1", quantile(5.0 / 9.0)),
        ]
    );
    let plan = load_model_package(&built.package)
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert_eq!(plan.frem().unwrap().dimension(), 2);
}
