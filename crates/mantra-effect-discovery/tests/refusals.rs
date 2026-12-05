//! Every refusal of the three documents a caller writes (samples, a proposal request, a sample
//! request) names what it found. Each case changes one field of a valid document and holds the
//! refusal to its words, so a check that stopped firing, or fired for another reason, fails here.

use mantra_effect_discovery::*;
use mantra_model::load_model_package;
use serde_json::{json, Value};

const COVARIATE_MODEL: &[u8] = include_bytes!("../../../fixtures/neural_covariate.model.json");

fn with(mut document: Value, pointer: &str, value: Value) -> Value {
    *document
        .pointer_mut(pointer)
        .unwrap_or_else(|| panic!("no {pointer} in the document")) = value;
    document
}

fn refused(result: mantra_types::Result<()>, words: &str, case: &str) {
    let error = result.expect_err(case).to_string();
    assert!(error.contains(words), "{case}: {error}");
}

fn samples() -> Value {
    json!({
        "schema_version": SAMPLES_SCHEMA,
        "target": {"individual_parameter": "EFF_i", "scope": "continuous",
                   "chart": {"kind": "logit", "lower": 0.0, "upper": 1.0}, "unit": "1",
                   "constant": "absorbed"},
        "inputs": [
            {"id": "WT", "provenance": {"kind": "baseline_covariate", "covariate": "WT"},
             "unit": "kg", "domain": {"kind": "numeric", "lower": 0.0, "upper": 300.0}},
            {"id": "SEX", "provenance": {"kind": "baseline_covariate", "covariate": "SEX"},
             "unit": "1", "domain": {"kind": "categorical", "levels": ["f", "m"]}}
        ],
        "resampling_unit": "subject",
        "teacher": {"kind": "analytic", "model_hash": "none", "fit_digest": "none",
                    "events_digest": "none", "latent": "typical"},
        "rows": [
            {"unit": "s1", "context": {"kind": "subject_baseline"},
             "inputs": [{"kind": "value", "value": 70.0}, {"kind": "level", "level": "f"}],
             "output": {"kind": "value", "value": 0.1}, "weight": 1.0, "teacher_sd": 0.1},
            {"unit": "s2", "context": {"kind": "event", "record": 3, "time": 1.0, "side": "after"},
             "inputs": [{"kind": "state", "state": "missing_input", "reason": "no weight"},
                        {"kind": "level", "level": "m"}],
             "output": {"kind": "state", "state": "unavailable_context", "reason": "no fit"}}
        ]
    })
}

fn read_samples(document: Value) -> EffectSamples {
    serde_json::from_value(document).unwrap()
}

#[test]
fn samples_are_refused_by_what_is_wrong_with_them() {
    let valid = read_samples(samples());
    valid.validate().unwrap();
    assert_eq!(
        EffectSamples::row_state(&valid.rows[1]),
        Some((RowState::MissingInput, "no weight"))
    );
    assert_eq!(EffectSamples::row_state(&valid.rows[0]), None);
    assert!(valid.digest().starts_with("sha256:"));
    for (state, word) in [
        (RowState::MissingInput, "missing_input"),
        (RowState::UnavailableContext, "unavailable_context"),
        (RowState::OutOfBounds, "out_of_bounds"),
    ] {
        assert_eq!(state.word(), word);
    }

    let number = |value: f64| json!({"kind": "value", "value": value});
    let cases: Vec<(&str, Value, &str)> = vec![
        ("/schema_version", json!("other"), "declare schema"),
        ("/target/chart/lower", json!(2.0), "lower < upper"),
        ("/inputs", json!([]), "declare no input"),
        ("/inputs/1/id", json!("WT"), "declared twice"),
        (
            "/inputs/1/domain/levels",
            json!(["f"]),
            "fewer than two levels",
        ),
        (
            "/rows/0/inputs",
            json!([number(70.0)]),
            "carries 1 inputs for 2",
        ),
        (
            "/rows/0/inputs/0",
            number(-1.0),
            "outside its declared bounds",
        ),
        (
            "/rows/0/inputs/0",
            number(301.0),
            "outside its declared bounds",
        ),
        ("/rows/0/inputs/1/level", json!("x"), "undeclared level"),
        (
            "/rows/0/inputs/0",
            json!({"kind": "level", "level": "f"}),
            "carries a level",
        ),
        ("/rows/0/inputs/1", number(1.0), "carries a number"),
        (
            "/target/scope",
            json!("event_scoped"),
            "circular_evaluation_context",
        ),
        ("/rows/0/weight", json!(0.0), "weight must be positive"),
        (
            "/rows/0/teacher_sd",
            json!(-0.1),
            "standard deviation must be finite",
        ),
    ];
    for (pointer, value, words) in cases {
        let changed = read_samples(with(samples(), pointer, value));
        refused(changed.validate(), words, pointer);
    }

    // A number that is not finite has no JSON spelling; it can only be built.
    let mut not_finite = valid.clone();
    not_finite.rows[0].inputs[0] = InputValue::Value { value: f64::NAN };
    refused(not_finite.validate(), "is not finite", "a NaN input");
    let mut not_finite = valid.clone();
    not_finite.rows[0].output = Output::Value {
        value: f64::INFINITY,
    };
    refused(
        not_finite.validate(),
        "the output is not finite",
        "an infinite output",
    );
}

#[test]
fn a_target_chart_has_no_coordinate_outside_its_domain_and_inverts_inside_it() {
    let logit = TargetChart::Logit {
        lower: 0.0,
        upper: 2.0,
    };
    for chart in [TargetChart::Identity, TargetChart::Log, logit] {
        let coordinate = chart.coordinate(0.5).unwrap();
        assert!((chart.value(coordinate) - 0.5).abs() < 1e-14);
    }
    assert_eq!(TargetChart::Identity.coordinate(f64::NAN), None);
    assert_eq!(TargetChart::Log.coordinate(0.0), None);
    assert_eq!(TargetChart::Log.coordinate(f64::INFINITY), None);
    assert_eq!(logit.coordinate(2.0), None);
    assert_eq!(logit.coordinate(0.0), None);
}

fn proposal_request() -> Value {
    json!({
        "schema_version": REQUEST_SCHEMA,
        "library": {
            "inputs": [
                {"input": "WT", "reference": 70.0, "scale": 20.0,
                 "terms": [{"kind": "log"}, {"kind": "linear", "chart": "identity"},
                           {"kind": "linear", "chart": "log"}, {"kind": "power", "p": 2.0},
                           {"kind": "sqrt"}, {"kind": "exp", "rate": 0.5},
                           {"kind": "saturating", "kappa": 1.0},
                           {"kind": "log_saturating", "kappa": 0.5}]},
                {"input": "SEX", "reference_level": "f", "terms": [{"kind": "contrasts"}]}
            ],
            "interactions": [{"left": "WT:log", "right": "SEX:contrasts"}],
            "heredity": "strong",
            "collinearity": 0.999
        },
        "rows": "observed",
        "column_scale": "per_column_sd",
        "weights": "none",
        "solvers": [
            {"kind": "stlsq", "thresholds": [0.1], "ridge": 0.0, "max_iterations": 10},
            {"kind": "lasso", "lambdas": 5, "min_ratio": 0.01, "max_iterations": 10}
        ],
        "complexity": {"kind": "one_se", "folds": 5, "seed": 1},
        "resampling": {"resamples": 0, "seed": 1, "retain_min_frequency": 0.5,
                       "max_proposals": 2},
        "split": {"discovery_fraction": 0.5, "seed": 1},
        "coefficient_prefix": "XI"
    })
}

#[test]
fn a_proposal_request_is_refused_by_what_is_wrong_with_it() {
    let samples = read_samples(samples());
    let read = |document: Value| serde_json::from_value::<ProposalRequest>(document).unwrap();
    let valid = read(proposal_request());
    valid.validate(&samples).unwrap();
    let words: Vec<String> = valid.library.inputs[0]
        .terms
        .iter()
        .map(TermSpec::word)
        .collect();
    assert_eq!(
        words,
        [
            "log",
            "linear",
            "linear_log",
            "power(2)",
            "sqrt",
            "exp(0.5)",
            "saturating(1)",
            "log_saturating(0.5)"
        ]
    );
    assert_eq!(TermSpec::Contrasts.word(), "contrasts");
    assert_eq!(valid.solvers[0].word(), "stlsq");
    assert_eq!(valid.solvers[1].word(), "lasso");

    let wt_terms = "/library/inputs/0/terms";
    let cases: Vec<(&str, Value, &str)> = vec![
        ("/schema_version", json!("other"), "declares schema"),
        ("/library/inputs", json!([]), "declares no input"),
        (
            "/library/collinearity",
            json!(0.0),
            "collinearity must lie in (0, 1]",
        ),
        (
            "/library/collinearity",
            json!(1.5),
            "collinearity must lie in (0, 1]",
        ),
        ("/library/inputs/1/input", json!("WT"), "twice"),
        (
            "/library/inputs/0/input",
            json!("HT"),
            "which the samples do not declare",
        ),
        (wt_terms, json!([]), "declares no term"),
        (
            wt_terms,
            json!([{"kind": "log"}, {"kind": "log"}]),
            "lists WT:log twice",
        ),
        (
            "/library/inputs/1/terms",
            json!([{"kind": "log"}]),
            "takes the `contrasts` term alone",
        ),
        (
            "/library/inputs/1/reference_level",
            json!("x"),
            "has no level",
        ),
        (
            "/library/inputs/1/reference_level",
            Value::Null,
            "needs a reference_level",
        ),
        (
            "/library/inputs/0/reference",
            Value::Null,
            "needs a reference",
        ),
        (
            "/library/inputs/0/scale",
            Value::Null,
            "WT:linear needs a positive scale",
        ),
        (
            "/library/inputs/0/scale",
            json!(-1.0),
            "WT:linear needs a positive scale",
        ),
        (
            "/library/inputs/0/reference",
            json!(0.0),
            "which must be positive",
        ),
        (
            wt_terms,
            json!([{"kind": "contrasts"}]),
            "cannot take `contrasts`",
        ),
        (
            wt_terms,
            json!([{"kind": "power", "p": 0.0}]),
            "a power must be finite and not zero",
        ),
        (
            wt_terms,
            json!([{"kind": "exp", "rate": 0.0}]),
            "an exp rate must be finite",
        ),
        (
            wt_terms,
            json!([{"kind": "saturating", "kappa": 0.0}]),
            "kappa must be positive",
        ),
        (
            wt_terms,
            json!([{"kind": "log_saturating", "kappa": -1.0}]),
            "kappa must be positive",
        ),
        ("/library/heredity", Value::Null, "no heredity rule"),
        ("/solvers", json!([]), "declares no solver"),
        (
            "/solvers/0/thresholds",
            json!([]),
            "at least one finite threshold",
        ),
        (
            "/solvers/0/thresholds",
            json!([-0.1]),
            "at least one finite threshold",
        ),
        (
            "/solvers/0/ridge",
            json!(-1.0),
            "a ridge that is not negative",
        ),
        (
            "/solvers/0/max_iterations",
            json!(0),
            "at least one iteration",
        ),
        ("/solvers/1/lambdas", json!(1), "at least two penalties"),
        (
            "/solvers/1/min_ratio",
            json!(1.0),
            "min_ratio inside (0, 1)",
        ),
        (
            "/solvers/1/max_iterations",
            json!(0),
            "at least one iteration",
        ),
        ("/complexity/folds", json!(1), "at least two folds"),
        (
            "/complexity",
            json!({"kind": "teacher_discrepancy", "factor": 0.0}),
            "needs a positive factor",
        ),
        (
            "/resampling/retain_min_frequency",
            json!(0.0),
            "retain_min_frequency in (0, 1]",
        ),
        (
            "/resampling/max_proposals",
            json!(0),
            "max_proposals of at least one",
        ),
        (
            "/split/discovery_fraction",
            json!(1.0),
            "strictly between 0 and 1",
        ),
        ("/coefficient_prefix", json!(""), "non-empty identifier"),
        ("/coefficient_prefix", json!("X I"), "non-empty identifier"),
    ];
    for (pointer, value, words) in cases {
        let case = format!("{pointer} = {value}");
        let changed = read(with(proposal_request(), pointer, value));
        refused(changed.validate(&samples), words, &case);
    }

    // The exp term's scale is refused where nothing else in the entry asks for one.
    let mut exp_alone = with(
        proposal_request(),
        wt_terms,
        json!([{"kind": "exp", "rate": 0.5}]),
    );
    exp_alone = with(exp_alone, "/library/inputs/0/scale", json!(null));
    exp_alone = with(exp_alone, "/library/interactions", json!([]));
    refused(
        read(exp_alone).validate(&samples),
        "WT:exp(0.5) needs a positive scale",
        "exp without a scale",
    );
    let mut not_finite = valid.clone();
    not_finite.library.inputs[0].reference = Some(f64::NAN);
    refused(
        not_finite.validate(&samples),
        "the reference is not finite",
        "a NaN reference",
    );
}

fn sample_request() -> Value {
    json!({
        "schema_version": SAMPLE_REQUEST_SCHEMA,
        "target": {"individual_parameter": "CL_i", "scope": "continuous",
                   "chart": {"kind": "log"}, "unit": "L/h", "constant": "absorbed"},
        "inputs": [{"id": "WT", "provenance": {"kind": "baseline_covariate", "covariate": "WT"},
                    "unit": "kg", "domain": {"kind": "numeric", "lower": 0.0}}],
        "contexts": [{"kind": "subject_baseline"},
                     {"kind": "design_points", "points": [[70.0]]}],
        "latent": "typical",
        "teacher_kind": "network",
        "cross_fitting": {"folds": 3, "seed": 1, "unconverged": "accept"}
    })
}

#[test]
fn a_sample_request_is_refused_by_what_is_wrong_with_it() {
    let package = load_model_package(COVARIATE_MODEL).unwrap().package;
    let read = |document: Value| serde_json::from_value::<SampleRequest>(document).unwrap();
    read(sample_request()).validate(&package).unwrap();

    let events = |side: &str| json!([{"kind": "events", "record_classes": ["dose"], "side": side}]);
    let baseline = json!([{"kind": "subject_baseline"}]);
    let provenance = "/inputs/0/provenance";
    let series = |through: &str| {
        json!({"kind": "series_covariate", "covariate": "WT",
                                        "read_through": through})
    };
    let state = |individual: &str| {
        json!({"kind": "pre_event_state",
                                          "individual_parameter": individual})
    };
    let categorical = json!({"kind": "categorical", "levels": ["f", "m"]});
    // Each case is a list of changes, applied in order, and the words of the refusal.
    let cases: Vec<(Vec<(&str, Value)>, &str)> = vec![
        (vec![("/schema_version", json!("other"))], "declares schema"),
        (
            vec![("/target/individual_parameter", json!("NONE_i"))],
            "is not an individual parameter of the model",
        ),
        (
            vec![("/inputs", json!([]))],
            "at least one input and one context",
        ),
        (
            vec![("/contexts", json!([]))],
            "at least one input and one context",
        ),
        (
            vec![("/target/scope", json!("event_scoped"))],
            "has a value only at events",
        ),
        (
            vec![("/contexts/1", events("before")[0].clone())],
            "mixes event contexts with subject or design contexts",
        ),
        (
            vec![(
                "/contexts",
                json!([{"kind": "events", "record_classes": [],
                                    "side": "before"}]),
            )],
            "names no record class",
        ),
        (
            vec![
                ("/target/scope", json!("event_scoped")),
                ("/contexts", events("after")),
            ],
            "circular_evaluation_context",
        ),
        (
            vec![
                ("/cross_fitting", json!(null)),
                ("/latent", json!("conditional_modes")),
            ],
            "a design point is no subject",
        ),
        (
            vec![("/contexts/1/points", json!([[70.0, 1.0]]))],
            "design point 0 needs one finite value per declared input",
        ),
        (
            vec![
                (provenance, series("CL_i")),
                ("/contexts", events("before")),
            ],
            "whose expression is exactly that covariate",
        ),
        (
            vec![
                (provenance, series("NONE_i")),
                ("/contexts", events("before")),
            ],
            "whose expression is exactly that covariate",
        ),
        (
            vec![
                (provenance, state("NONE_i")),
                ("/contexts", events("before")),
            ],
            "which is not an individual parameter of the model",
        ),
        (
            vec![(provenance, state("CL_i"))],
            "state-derived and has a value only at an event",
        ),
        (
            vec![(provenance, json!({"kind": "prediction", "endpoint": "cp"}))],
            "no adapter samples one",
        ),
        (
            vec![
                ("/inputs/0/domain", categorical.clone()),
                (provenance, state("CL_i")),
                ("/contexts", events("before")),
            ],
            "must be a baseline covariate",
        ),
        (
            vec![("/inputs/0/domain", categorical)],
            "design points are numeric",
        ),
        (
            vec![("/cross_fitting/folds", json!(1))],
            "at least two folds",
        ),
        (
            vec![
                ("/contexts", baseline),
                ("/latent", json!("conditional_modes")),
            ],
            "declare latent: typical",
        ),
    ];
    for (changes, words) in cases {
        let case = format!("{changes:?}");
        let mut document = sample_request();
        for (pointer, value) in changes {
            document = with(document, pointer, value);
        }
        refused(read(document).validate(&package), words, &case);
    }
}
