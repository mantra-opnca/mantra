//! The population-prior document checked on its own (issue #202, `docs/population-priors.md`):
//! every refusal names what it refuses, the unmutated factors pass, and each dispersion and
//! inverse-Wishart reading is the arithmetic the document states, computed here by hand.

use mantra_fit::population_prior::{
    InverseWishartInput, NormalDispersion, PopulationPriorDocument, PriorInterval, ScalarFamily,
};
use mantra_types::{math, MantraError};
use serde_json::{json, Value};

fn document(factors: Value) -> PopulationPriorDocument {
    serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": factors,
    }))
    .unwrap()
}

/// One valid factor of every kind and family.
fn valid_factors() -> Vec<Value> {
    vec![
        json!({"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
               "family": {"kind": "normal", "mean": 1.6, "dispersion": {"sd": 0.5}}}),
        json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
               "family": {"kind": "normal", "mean": 5.0, "dispersion": {"variance": 4.0}},
               "support": "truncate_to_parameter_domain"}),
        json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
               "family": {"kind": "normal", "mean": 5.0, "dispersion": {"precision": 0.25}}}),
        json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
               "family": {"kind": "normal", "mean": 5.0,
                          "dispersion": {"historical_se": {"value": 0.7, "as": "prior_sd"}}}}),
        json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
               "family": {"kind": "normal", "mean": 5.0,
                          "dispersion": {"interval": {"lower": 3.0, "upper": 7.0,
                                                      "probability": 0.9}}}}),
        json!({"kind": "scalar", "parameter": "V", "measure": "natural",
               "family": {"kind": "lognormal", "mu": 3.0, "sigma": 0.3}}),
        json!({"kind": "scalar", "parameter": "V", "measure": "natural",
               "family": {"kind": "lognormal", "median": 20.0, "gsd": 1.5}}),
        json!({"kind": "scalar", "parameter": "KA", "measure": "chart", "chart": "log_positive",
               "family": {"kind": "student_t", "nu": 4.0, "location": 0.0,
                          "dispersion": {"sd": 1.0}}}),
        json!({"kind": "scalar", "parameter": "KA", "measure": "chart", "chart": "log_positive",
               "family": {"kind": "student_t", "nu": 1.0, "location": 0.0,
                          "dispersion": {"scale": 1.0}}}),
        json!({"kind": "scalar", "parameter": "F", "measure": "natural",
               "family": {"kind": "beta", "alpha": 2.0, "beta": 3.0}}),
        json!({"kind": "scalar", "parameter": "SIGMA", "measure": "natural",
               "family": {"kind": "inverse_gamma", "alpha": 2.0, "beta": 0.1}}),
        json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
               "charts": ["log_positive", "log_positive"], "mean": [1.6, 3.0],
               "covariance": [[0.1, 0.02], [0.02, 0.2]], "precision_multiplier": 0.5}),
        json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
               "mean": [5.0, 20.0], "precision": [[4.0, 0.0], [0.0, 1.0]],
               "support": "truncate_to_parameter_domain"}),
        json!({"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"],
               "input": {"convention": "nwpri", "omega_p": [[0.1, 0.01], [0.01, 0.2]],
                         "df": 1.5}}),
        json!({"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL"],
               "input": {"convention": "mode", "matrix": [[0.1]], "df": 0.5}}),
        json!({"kind": "flat", "parameters": ["CL"], "measure": "chart"}),
        json!({"kind": "flat", "effects": ["ETA_CL"], "measure": "natural"}),
    ]
}

fn refusal(document: &PopulationPriorDocument) -> String {
    match document.validate() {
        Err(MantraError::Validation(message)) => {
            assert!(message.starts_with("population prior: "), "{message}");
            message
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn every_factor_kind_and_family_is_accepted_as_declared() {
    for factor in valid_factors() {
        document(json!([factor.clone()]))
            .validate()
            .unwrap_or_else(|error| panic!("{factor}: {error}"));
    }
    let all = document(Value::Array(valid_factors()));
    all.validate().unwrap();
    let kinds: Vec<&str> = all.factors.iter().map(|f| f.kind_label()).collect();
    assert_eq!(kinds[0], "scalar");
    assert_eq!(kinds[11], "multivariate_normal");
    assert_eq!(kinds[13], "inverse_wishart");
    assert_eq!(kinds[15], "flat");
    assert_eq!(all.factors[11].targets(), vec!["CL", "V"]);
    assert_eq!(all.factors[13].targets(), vec!["ETA_CL", "ETA_V"]);
    assert_eq!(all.factors[16].targets(), vec!["ETA_CL"]);
    assert_eq!(all.factors[0].targets(), vec!["CL"]);
}

#[test]
fn the_document_level_refusals() {
    let mut wrong = document(json!([valid_factors()[0]]));
    wrong.schema_version = "mantra.population-prior/v0".into();
    assert!(refusal(&wrong).contains(
        "schema_version must be mantra.population-prior/v1alpha1, got mantra.population-prior/v0"
    ));
    assert!(refusal(&document(json!([])))
        .contains("a prior has at least one factor; a fit with no prior declares none"));
    // A refused factor is named by its index.
    let mut factors = valid_factors();
    factors.push(json!({"kind": "flat", "measure": "chart"}));
    let message = refusal(&document(Value::Array(factors.clone())));
    assert!(
        message.contains(&format!("factor {}: ", factors.len() - 1)),
        "{message}"
    );
}

#[test]
fn every_factor_refusal_names_what_it_refuses() {
    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "chart",
                   "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 1.0}}}),
            "a chart-measure factor names its chart (`chart`)",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural", "chart": "log_positive",
                   "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 1.0}}}),
            "a natural-measure factor names no chart",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
                   "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 1.0}},
                   "support": "truncate_to_parameter_domain"}),
            "a chart-measure factor is never truncated",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
                   "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 0.0}}}),
            "normal sd must be finite and positive, got 0",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
                   "family": {"kind": "normal", "mean": 1.0, "dispersion": {"variance": -1.0}}}),
            "normal variance must be finite and positive, got -1",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
                   "family": {"kind": "normal", "mean": 1.0, "dispersion": {"precision": 0.0}}}),
            "normal precision must be finite and positive, got 0",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
                   "family": {"kind": "normal", "mean": 1.0,
                              "dispersion": {"historical_se": {"value": -0.1, "as": "prior_sd"}}}}),
            "normal sd must be finite and positive, got -0.1",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
                   "family": {"kind": "normal", "mean": 5.0,
                              "dispersion": {"interval": {"lower": 7.0, "upper": 3.0,
                                                          "probability": 0.9}}}}),
            "an interval needs finite lower < upper, got [7, 3]",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
                   "family": {"kind": "normal", "mean": 5.0,
                              "dispersion": {"interval": {"lower": 3.0, "upper": 7.0,
                                                          "probability": 1.0}}}}),
            "an interval's probability must be in (0, 1), got 1",
        ),
        (
            json!({"kind": "scalar", "parameter": "CL", "measure": "natural",
                   "family": {"kind": "normal", "mean": 4.0,
                              "dispersion": {"interval": {"lower": 3.0, "upper": 7.0,
                                                          "probability": 0.9}}}}),
            "an interval must be central about the factor's centre 4; [3, 7] is centred at 5",
        ),
        (
            json!({"kind": "scalar", "parameter": "V", "measure": "chart", "chart": "log_positive",
                   "family": {"kind": "lognormal", "mu": 3.0, "sigma": 0.3}}),
            "a lognormal is a density on a positive value: natural measure only",
        ),
        (
            json!({"kind": "scalar", "parameter": "V", "measure": "natural",
                   "family": {"kind": "lognormal", "mu": 3.0, "median": 20.0}}),
            "a lognormal declares either `mu` and `sigma` (log scale) or `median` and `gsd`",
        ),
        (
            json!({"kind": "scalar", "parameter": "V", "measure": "natural",
                   "family": {"kind": "lognormal", "mu": 3.0, "sigma": 0.0}}),
            "lognormal sigma must be finite and positive, got 0",
        ),
        (
            json!({"kind": "scalar", "parameter": "V", "measure": "natural",
                   "family": {"kind": "lognormal", "median": -20.0, "gsd": 1.5}}),
            "lognormal median must be finite and positive, got -20",
        ),
        (
            json!({"kind": "scalar", "parameter": "V", "measure": "natural",
                   "family": {"kind": "lognormal", "median": 20.0, "gsd": 1.0}}),
            "lognormal gsd (a geometric SD) must be finite and above 1, got 1",
        ),
        (
            json!({"kind": "scalar", "parameter": "KA", "measure": "natural",
                   "family": {"kind": "student_t", "nu": 0.0, "location": 0.0,
                              "dispersion": {"scale": 1.0}}}),
            "student_t nu must be finite and positive, got 0",
        ),
        (
            json!({"kind": "scalar", "parameter": "KA", "measure": "natural",
                   "family": {"kind": "student_t", "nu": 2.0, "location": 0.0,
                              "dispersion": {"sd": 1.0}}}),
            "a Student-t with nu = 2 <= 2 has no standard deviation; declare its `scale`",
        ),
        (
            json!({"kind": "scalar", "parameter": "KA", "measure": "natural",
                   "family": {"kind": "student_t", "nu": 3.0, "location": 0.0,
                              "dispersion": {"scale": -1.0}}}),
            "student_t scale must be finite and positive, got -1",
        ),
        (
            json!({"kind": "scalar", "parameter": "F", "measure": "chart", "chart": "scaled_logit_bounded",
                   "family": {"kind": "beta", "alpha": 2.0, "beta": 3.0}}),
            "a beta is a density on (0, 1): natural measure only",
        ),
        (
            json!({"kind": "scalar", "parameter": "F", "measure": "natural",
                   "family": {"kind": "beta", "alpha": 0.0, "beta": 3.0}}),
            "beta alpha must be finite and positive, got 0",
        ),
        (
            json!({"kind": "scalar", "parameter": "F", "measure": "natural",
                   "family": {"kind": "beta", "alpha": 2.0, "beta": -3.0}}),
            "beta beta must be finite and positive, got -3",
        ),
        (
            json!({"kind": "scalar", "parameter": "SIGMA", "measure": "chart", "chart": "log_positive",
                   "family": {"kind": "inverse_gamma", "alpha": 2.0, "beta": 0.1}}),
            "an inverse-gamma is a density on a positive value: natural measure only",
        ),
        (
            json!({"kind": "scalar", "parameter": "SIGMA", "measure": "natural",
                   "family": {"kind": "inverse_gamma", "alpha": -2.0, "beta": 0.1}}),
            "inverse_gamma alpha must be finite and positive, got -2",
        ),
        (
            json!({"kind": "scalar", "parameter": "SIGMA", "measure": "natural",
                   "family": {"kind": "inverse_gamma", "alpha": 2.0, "beta": 0.0}}),
            "inverse_gamma beta must be finite and positive, got 0",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": [], "measure": "natural",
                   "mean": [], "covariance": []}),
            "a block names at least one parameter",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                   "mean": [5.0], "covariance": [[1.0, 0.0], [0.0, 1.0]]}),
            "mean must have 2 finite entries, one per parameter",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
                   "charts": ["log_positive"], "mean": [1.0, 2.0],
                   "covariance": [[1.0, 0.0], [0.0, 1.0]]}),
            "a chart-measure block names one chart per parameter (2)",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
                   "mean": [1.0, 2.0], "covariance": [[1.0, 0.0], [0.0, 1.0]]}),
            "a chart-measure block names one chart per parameter (2)",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                   "charts": ["log_positive", "log_positive"], "mean": [1.0, 2.0],
                   "covariance": [[1.0, 0.0], [0.0, 1.0]]}),
            "a natural-measure block names no charts",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
                   "charts": ["log_positive", "log_positive"], "mean": [1.0, 2.0],
                   "covariance": [[1.0, 0.0], [0.0, 1.0]],
                   "support": "truncate_to_parameter_domain"}),
            "a chart-measure block is never truncated",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                   "mean": [1.0, 2.0]}),
            "give exactly one of `covariance` and `precision`",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                   "mean": [1.0, 2.0], "covariance": [[1.0, 0.0], [0.0, 1.0]],
                   "precision": [[1.0, 0.0], [0.0, 1.0]]}),
            "give exactly one of `covariance` and `precision`",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                   "mean": [1.0, 2.0], "covariance": [[1.0, 0.0]]}),
            "covariance must be a complete 2 x 2 matrix",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                   "mean": [1.0, 2.0], "precision": [[1.0, 0.5], [0.4, 1.0]]}),
            "precision is not symmetric: [0][1] = 0.5, [1][0] = 0.4",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                   "mean": [1.0, 2.0], "covariance": [[1.0, 1.0], [1.0, 1.0]]}),
            "covariance is not numerically positive definite",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                   "mean": [1.0, 2.0], "covariance": [[1.0, 0.0], [0.0, 1.0]],
                   "precision_multiplier": 0.0}),
            "precision_multiplier must be finite and positive, got 0",
        ),
        (
            json!({"kind": "inverse_wishart", "effects": [],
                   "input": {"convention": "nwpri", "omega_p": [], "df": 3.0}}),
            "an inverse-Wishart names its unit's effects",
        ),
        (
            json!({"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"],
                   "input": {"convention": "mode", "matrix": [[0.1]], "df": 3.0}}),
            "matrix must be a complete 2 x 2 matrix",
        ),
        (
            json!({"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"],
                   "input": {"convention": "nwpri", "omega_p": [[0.1, 0.0], [0.0, -0.1]],
                             "df": 3.0}}),
            "omega_p is not numerically positive definite",
        ),
        (
            json!({"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"],
                   "input": {"convention": "nwpri", "omega_p": [[0.1, 0.0], [0.0, 0.1]],
                             "df": -3.0}}),
            "an inverse-Wishart on a 2 x 2 unit is proper only for df > 1; got -3",
        ),
        (
            json!({"kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"],
                   "input": {"convention": "nwpri", "omega_p": [[0.1, 0.0], [0.0, 0.1]],
                             "df": 1.0}}),
            "proper only for df > 1; got 1",
        ),
        (
            json!({"kind": "flat", "parameters": ["CL"], "effects": ["ETA_CL"], "measure": "natural"}),
            "a flat factor names either `parameters` or one unit's `effects`",
        ),
        (
            json!({"kind": "flat", "measure": "natural"}),
            "a flat factor names either `parameters` or one unit's `effects`",
        ),
    ];
    for (factor, phrase) in cases {
        let message = refusal(&document(json!([factor.clone()])));
        assert!(
            message.contains("factor 0: ") && message.contains(phrase),
            "{factor}: expected {phrase:?} in {message:?}"
        );
    }
}

#[test]
fn each_dispersion_and_reading_is_the_documented_arithmetic() {
    let sd = |dispersion: NormalDispersion, mean: f64| dispersion.sd(mean).unwrap();
    assert_eq!(sd(NormalDispersion::Sd(0.7), 0.0), 0.7);
    assert_eq!(sd(NormalDispersion::Variance(4.0), 0.0), 2.0);
    assert_eq!(sd(NormalDispersion::Precision(0.25), 0.0), 2.0);
    // A central 95% interval of half-width 1.959963984540054 (the standard normal's 0.975
    // quantile) about 10 is a unit SD; a 50% one of half-width 0.6744897501960817 too.
    for (half, probability) in [(1.959963984540054, 0.95), (0.6744897501960817, 0.5)] {
        let interval = PriorInterval {
            lower: 10.0 - half,
            upper: 10.0 + half,
            probability,
        };
        let got = sd(NormalDispersion::Interval(interval.clone()), 10.0);
        assert!((got - 1.0).abs() < 1e-9, "{probability}: {got}");
        assert!((interval.sd_about(10.0).unwrap() - 1.0).abs() < 1e-9);
    }
    for (dispersion, label) in [
        (NormalDispersion::Sd(1.0), "sd"),
        (NormalDispersion::Variance(1.0), "variance"),
        (NormalDispersion::Precision(1.0), "precision"),
        (
            NormalDispersion::Interval(PriorInterval {
                lower: -1.0,
                upper: 1.0,
                probability: 0.5,
            }),
            "central_interval",
        ),
    ] {
        assert_eq!(dispersion.label(), label);
    }

    // Psi = df * omega_p under `nwpri`; Psi = (df + q + 1) * M under `mode`.
    let matrix = vec![vec![0.1, 0.02], vec![0.02, 0.3]];
    let nwpri = InverseWishartInput::Nwpri {
        omega_p: matrix.clone(),
        df: 6.0,
    };
    let mode = InverseWishartInput::Mode {
        matrix: matrix.clone(),
        df: 6.0,
    };
    let times = |factor: f64| -> Vec<Vec<f64>> {
        matrix
            .iter()
            .map(|row| row.iter().map(|value| factor * value).collect())
            .collect()
    };
    assert_eq!(nwpri.scale(), times(6.0));
    assert_eq!(mode.scale(), times(9.0));
    assert_eq!(nwpri.label(), "nwpri");
    assert_eq!(mode.label(), "mode");
    assert_eq!(mode.df(), 6.0);

    let lognormal = |value: Value| -> ScalarFamily { serde_json::from_value(value).unwrap() };
    let (mu, sigma) = lognormal(json!({"kind": "lognormal", "median": 20.0, "gsd": 1.5}))
        .lognormal_parameters()
        .unwrap();
    assert!((mu - math::ln(20.0)).abs() < 1e-15 && (sigma - math::ln(1.5)).abs() < 1e-15);
    assert_eq!(
        lognormal(json!({"kind": "lognormal", "mu": 3.0, "sigma": 0.3}))
            .lognormal_parameters()
            .unwrap(),
        (3.0, 0.3)
    );
    let error = lognormal(json!({"kind": "beta", "alpha": 1.0, "beta": 1.0}))
        .lognormal_parameters()
        .unwrap_err()
        .to_string();
    assert!(error.contains("not a lognormal"), "{error}");
    assert_eq!(
        lognormal(json!({"kind": "inverse_gamma", "alpha": 1.0, "beta": 1.0})).name(),
        "inverse_gamma"
    );
}

#[test]
fn the_digest_is_canonical_and_moves_with_the_content() {
    let a = document(json!([valid_factors()[11]]));
    // The same document with its keys written in another order.
    let reordered: PopulationPriorDocument = serde_json::from_str(
        r#"{"factors": [{"precision_multiplier": 0.5, "covariance": [[0.1, 0.02], [0.02, 0.2]],
             "mean": [1.6, 3.0], "charts": ["log_positive", "log_positive"], "measure": "chart",
             "parameters": ["CL", "V"], "kind": "multivariate_normal"}],
            "schema_version": "mantra.population-prior/v1alpha1"}"#,
    )
    .unwrap();
    let digest = a.digest().unwrap();
    assert_eq!(digest.len(), 64);
    assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(digest, reordered.digest().unwrap());
    let mut moved = a.clone();
    moved.description = Some("a note".into());
    assert_ne!(digest, moved.digest().unwrap());
}
