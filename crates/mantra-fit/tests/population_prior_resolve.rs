//! A population prior resolved against a compiled plan (issue #202, `docs/population-priors.md`):
//! what a factor targets is refused by name where it cannot act, and a natural-measure density
//! truncated to its parameter's domain is normalized there, its value checked against the
//! closed form written here.
//!
//! The plan is the linear mixed model with three extra parameters nothing reads, one on each
//! domain the model lacks (`P` bounded in `(0.2, 0.8)`, `G` above 1, `H` below 3), and `A2`, the
//! dependent of a `factor` relation on `A`.

use std::path::PathBuf;

use mantra_fit::population_prior::{population_prior_value, PopulationPriorDocument};
use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::{math, MantraError};
use serde_json::{json, Value};

const LN_SQRT_TWO_PI: f64 = 0.918_938_533_204_672_8;

fn plan() -> ExecutableModelPlan {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/design_information/fixtures/lmm.model.json");
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = &mut package["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.extend([
        json!({"id": "P", "value": 0.5, "unit": {"symbol": "1"},
               "domain": {"bounded": {"lower": 0.2, "upper": 0.8}}, "role": "structural"}),
        json!({"id": "G", "value": 2.0, "unit": {"symbol": "1"},
               "domain": {"greater_than": {"lower": 1.0}}, "role": "structural"}),
        json!({"id": "H", "value": 1.0, "unit": {"symbol": "1"},
               "domain": {"less_than": {"upper": 3.0}}, "role": "structural"}),
        json!({"id": "A2", "value": 20.0, "unit": {"symbol": "mg"}, "domain": "real",
               "role": "structural"}),
        json!({"id": "F", "value": 2.0, "unit": {"symbol": "1"}, "domain": "real",
               "role": "structural"}),
    ]);
    model["parameter_relations"] = json!([{
        "id": "DOUBLE", "kind": "factor", "dependent": ["A2"], "source": ["A"], "auxiliary": "F"
    }]);
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn prior(factor: Value) -> PopulationPriorDocument {
    serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [factor],
    }))
    .unwrap()
}

fn normal(mean: f64, sd: f64) -> Value {
    json!({"kind": "normal", "mean": mean, "dispersion": {"sd": sd}})
}

#[test]
fn a_target_a_factor_cannot_act_on_is_refused_by_name() {
    let plan = plan();
    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"kind": "scalar", "parameter": "A", "measure": "natural",
                   "family": normal(10.0, 1.0), "support": "truncate_to_parameter_domain"}),
            "`A`'s domain is the real line: there is nothing to truncate to",
        ),
        (
            json!({"kind": "scalar", "parameter": "G", "measure": "natural",
                   "family": normal(2.0, 1.0)}),
            "a natural-measure normal factor on it must declare `support: \
             truncate_to_parameter_domain`",
        ),
        (
            json!({"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
                   "family": {"kind": "lognormal", "mu": -1.0, "sigma": 0.5},
                   "support": "truncate_to_parameter_domain"}),
            "a lognormal factor already lies within `SIGMA_ADD`'s domain; it is not truncated",
        ),
        (
            json!({"kind": "scalar", "parameter": "H", "measure": "natural",
                   "family": {"kind": "inverse_gamma", "alpha": 2.0, "beta": 1.0}}),
            "a inverse_gamma factor's support is (0, inf); the values `H` can take",
        ),
        (
            json!({"kind": "scalar", "parameter": "G", "measure": "natural",
                   "family": {"kind": "beta", "alpha": 2.0, "beta": 2.0}}),
            "a beta factor's support is (0, 1); the values `G` can take",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["A", "B"], "measure": "natural",
                   "mean": [10.0, 0.5], "covariance": [[1.0, 0.0], [0.0, 1.0]],
                   "support": "truncate_to_parameter_domain"}),
            "every parameter's domain is the real line: there is nothing to truncate to",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["A", "SIGMA_ADD"],
                   "measure": "natural", "mean": [10.0, 0.3],
                   "covariance": [[1.0, 0.0], [0.0, 1.0]]}),
            "a parameter's domain is not the real line: a natural-measure block on it must \
             declare `support: truncate_to_parameter_domain`",
        ),
        (
            json!({"kind": "multivariate_normal", "parameters": ["A", "A"], "measure": "natural",
                   "mean": [10.0, 10.0], "covariance": [[1.0, 0.0], [0.0, 1.0]]}),
            "`A` is listed twice",
        ),
        (
            json!({"kind": "scalar", "parameter": "A2", "measure": "natural",
                   "family": normal(20.0, 1.0)}),
            "`A2` is the dependent of parameter relation DOUBLE (issue #98): it has no \
             coordinate, and a density on it would need its relation's Jacobian; place the \
             prior on its source or its auxiliary F",
        ),
        (
            json!({"kind": "scalar", "parameter": "KA", "measure": "natural",
                   "family": normal(1.0, 1.0)}),
            "`KA` is not a parameter of the compiled model",
        ),
        (
            json!({"kind": "inverse_wishart", "effects": ["ETA_A", "ETA_A"],
                   "input": {"convention": "nwpri", "omega_p": [[1.0, 0.0], [0.0, 1.0]],
                             "df": 5.0}}),
            "effect `ETA_A` is listed twice",
        ),
        (
            json!({"kind": "inverse_wishart", "effects": ["ETA_X"],
                   "input": {"convention": "nwpri", "omega_p": [[1.0]], "df": 5.0}}),
            "`ETA_X` is not a random effect of the compiled model",
        ),
        (
            json!({"kind": "inverse_wishart", "effects": ["ETA_A", "ETA_X"],
                   "input": {"convention": "nwpri", "omega_p": [[1.0, 0.0], [0.0, 1.0]],
                             "df": 5.0}}),
            "effects `ETA_A` and `ETA_X` are not effects of one level (Omega)",
        ),
        (
            json!({"kind": "inverse_wishart", "block": "IOV", "effects": ["ETA_A"],
                   "input": {"convention": "nwpri", "omega_p": [[1.0]], "df": 5.0}}),
            "`IOV` is not a random-effect block of the model",
        ),
    ];
    for (factor, phrase) in cases {
        match population_prior_value(&prior(factor.clone()), &plan) {
            Err(MantraError::Validation(message)) => assert!(
                message.starts_with("population prior: ") && message.contains(phrase),
                "{factor}: expected {phrase:?} in {message:?}"
            ),
            other => panic!("{factor}: expected a refusal, got {other:?}"),
        }
    }
    // The source and the auxiliary are coordinates, and take a prior.
    for parameter in ["A", "F"] {
        population_prior_value(
            &prior(
                json!({"kind": "scalar", "parameter": parameter, "measure": "chart",
                          "chart": "identity_euclidean", "family": normal(1.0, 1.0)}),
            ),
            &plan,
        )
        .unwrap();
    }
}

fn value(factor: Value) -> f64 {
    population_prior_value(&prior(factor), &plan()).unwrap()
}

#[test]
fn a_truncated_natural_density_is_normalized_on_its_parameter_s_domain() {
    // `-log` of a normal truncated to where `P(X in domain) = 1/2`: the untruncated density's
    // `-log` plus `ln(1/2)`.
    let half = std::f64::consts::LN_2;
    // G = 2 on (1, inf) under N(1, 1): (2 - 1)^2 / 2.
    let expected = LN_SQRT_TWO_PI + 0.5 - half;
    let scalar = value(
        json!({"kind": "scalar", "parameter": "G", "measure": "natural",
        "family": normal(1.0, 1.0), "support": "truncate_to_parameter_domain"}),
    );
    assert!((scalar - expected).abs() < 1e-12, "{scalar} vs {expected}");
    // H = 1 on (-inf, 3) under N(3, 2): (1 - 3)^2 / 8, and ln 2 for the SD.
    let expected = LN_SQRT_TWO_PI + math::ln(2.0) + 0.5 - half;
    let scalar = value(
        json!({"kind": "scalar", "parameter": "H", "measure": "natural",
        "family": normal(3.0, 2.0), "support": "truncate_to_parameter_domain"}),
    );
    assert!((scalar - expected).abs() < 1e-12, "{scalar} vs {expected}");
    // A one-parameter block is truncated by the same normalizer, by its own code path.
    let block = value(json!({"kind": "multivariate_normal", "parameters": ["H"],
        "measure": "natural", "mean": [3.0], "covariance": [[4.0]],
        "support": "truncate_to_parameter_domain"}));
    assert!((block - expected).abs() < 1e-12, "{block} vs {expected}");
    // P = 0.5 on (0.2, 0.8) under N(0.5, 0.3): the interval is +-1 SD, P = erf(1/sqrt 2).
    let within = 0.682_689_492_137_085_9_f64;
    let expected = LN_SQRT_TWO_PI + math::ln(0.3) + math::ln(within);
    let scalar = value(
        json!({"kind": "scalar", "parameter": "P", "measure": "natural",
        "family": normal(0.5, 0.3), "support": "truncate_to_parameter_domain"}),
    );
    assert!((scalar - expected).abs() < 1e-9, "{scalar} vs {expected}");
}

#[test]
fn a_family_whose_support_contains_the_domain_is_read_untruncated() {
    // Beta(2, 2) at 0.5: density 6 x (1 - x) = 1.5.
    let beta = value(
        json!({"kind": "scalar", "parameter": "P", "measure": "natural",
        "family": {"kind": "beta", "alpha": 2.0, "beta": 2.0}}),
    );
    assert!((beta + math::ln(1.5)).abs() < 1e-12, "{beta}");
    // Lognormal(0, 1) at G = 2: -log = ln 2 + ln sqrt(2 pi) + (ln 2)^2 / 2.
    let ln2 = std::f64::consts::LN_2;
    let lognormal = value(
        json!({"kind": "scalar", "parameter": "G", "measure": "natural",
        "family": {"kind": "lognormal", "mu": 0.0, "sigma": 1.0}}),
    );
    let expected = ln2 + LN_SQRT_TWO_PI + 0.5 * ln2 * ln2;
    assert!(
        (lognormal - expected).abs() < 1e-12,
        "{lognormal} vs {expected}"
    );
}

/// The covariate example with every slot of its network a constant at the weight's own value, or
/// all but the first (issue #447).
fn network_of_constants(free: usize) -> ExecutableModelPlan {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/neural_covariate.model.json");
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = &mut package["scientific_model"];
    let mut held = Vec::new();
    for parameter in model["parameters"].as_array().unwrap() {
        if parameter["id"].as_str().unwrap().starts_with("EFF_") {
            held.push((parameter["id"].clone(), parameter["value"].clone()));
        }
    }
    let held = held.split_off(free);
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|parameter| held.iter().all(|(id, _)| *id != parameter["id"]));
    // The record of the drawn start is over every weight, and fewer are left.
    model["networks"][0]
        .as_object_mut()
        .unwrap()
        .remove("initialization");
    for layer in model["networks"][0]["layers"].as_array_mut().unwrap() {
        for slots in ["weights", "bias"] {
            for slot in layer[slots].as_array_mut().unwrap() {
                if let Some((_, value)) = held.iter().find(|(id, _)| *id == slot["parameter"]) {
                    *slot = json!({"constant": value});
                }
            }
        }
    }
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

#[test]
fn a_roughness_factor_needs_a_weight_to_act_on() {
    let factor = json!({"kind": "network_roughness", "network": "EFF", "output": "EFFECT",
        "lines": [{"input": "WT", "from": 45.0, "to": 100.0, "points": 9}], "tau": 0.3});
    match population_prior_value(&prior(factor.clone()), &network_of_constants(0)) {
        Err(MantraError::Validation(message)) => assert!(
            message.contains("every slot of network `EFF` is a constant"),
            "{message}"
        ),
        other => panic!("expected a refusal, got {other:?}"),
    }
    // One weight left free is enough.
    let value = population_prior_value(&prior(factor), &network_of_constants(1)).unwrap();
    assert!(value.is_finite() && value > 0.0, "{value}");
}

/// The model at `path` after `change`.
fn compiled(path: &str, change: impl Fn(&mut Value)) -> ExecutableModelPlan {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path);
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    change(&mut package["scientific_model"]);
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn two_classes(weights: Value) -> ExecutableModelPlan {
    compiled(
        "validation/population_mixture/fixtures/two_class_recovery.model.json",
        |model| model["population_mixture"]["weights"] = weights.clone(),
    )
}

fn refuses(factor: Value, plan: &ExecutableModelPlan, phrase: &str) {
    let error = population_prior_value(&prior(factor.clone()), plan)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(phrase),
        "{factor}: expected {phrase:?} in {error:?}"
    );
}

/// Issue #494: the density on the weights at 0.4 and 0.6, `12 (0.4) (0.6)^2` for concentrations 2
/// and 3, each read by its class's id and not by its place.
#[test]
fn a_dirichlet_reads_each_class_s_weight() {
    let of = |slow: f64, fast: f64| json!({"kind": "dirichlet", "concentration": {"SLOW": slow, "FAST": fast}});
    let fitted = two_classes(json!({"kind": "fit", "initial": [0.4, 0.6]}));
    let value = |factor| population_prior_value(&prior(factor), &fitted).unwrap();
    assert!((value(of(2.0, 3.0)) + math::ln(12.0 * 0.4 * 0.36)).abs() < 1e-12);
    assert!((value(of(3.0, 2.0)) + math::ln(12.0 * 0.16 * 0.6)).abs() < 1e-12);

    let another = json!({"kind": "dirichlet", "concentration": {"SLOW": 2.0, "QUICK": 3.0}});
    refuses(
        another,
        &fitted,
        "one concentration to each class of the mixture, SLOW, FAST",
    );
    let alone = json!({"kind": "dirichlet", "concentration": {"SLOW": 2.0}});
    refuses(
        alone,
        &fitted,
        "names every class of the mixture, at least two",
    );
    refuses(of(0.0, 3.0), &fitted, "class `SLOW`'s concentration");
    let declared = two_classes(json!({"kind": "fixed", "values": [0.4, 0.6]}));
    refuses(
        of(2.0, 3.0),
        &declared,
        "class weights are declared, not fitted",
    );
    refuses(
        of(2.0, 3.0),
        &plan(),
        "class weights, and the model has none",
    );
    let cells = compiled(
        "fixtures/frem/one_compartment_oral_frem_categorical.model.json",
        |_| {},
    );
    refuses(of(2.0, 3.0), &cells, "place a factor on each logit");
}

/// Issue #494: the fixture's thresholds are -0.4, 0.9 and 0.3, and its latent rows' entries left of
/// the diagonal 0.5, -0.3, 0.4 and -0.2, 0.3, 0.1, 0.3.
#[test]
fn the_factors_on_an_ordinal_covariate_are_normals_on_its_own_coordinates() {
    let ordinal = compiled("fixtures/frem/linear_ordinal.model.json", |_| {});
    let value = |factor| population_prior_value(&prior(factor), &ordinal).unwrap();
    let term = |x: f64, mean: f64, sd: f64| {
        0.5 * ((x - mean) / sd).powi(2) + math::ln(sd) + LN_SQRT_TWO_PI
    };
    let thresholds = |parameters: Value, mean: Value, sd: Value| json!({"kind": "ordered_normal", "parameters": parameters, "mean": mean, "sd": sd});
    let severity = thresholds(
        json!(["TAU_SEV1", "TAU_SEV2"]),
        json!([-0.5, 0.8]),
        json!([1.0, 2.0]),
    );
    let written = term(-0.4, -0.5, 1.0) + term(0.9, 0.8, 2.0);
    assert!((value(severity) - written).abs() < 1e-12);
    let grade = thresholds(json!(["TAU_GRADE"]), json!([0.0]), json!([0.5]));
    assert!((value(grade) - term(0.3, 0.0, 0.5)).abs() < 1e-12);

    let loadings =
        |effects: Value, sd: f64| json!({"kind": "latent_loadings", "effects": effects, "sd": sd});
    let of = |row: &[f64], sd: f64| row.iter().map(|x| term(*x, 0.0, sd)).sum::<f64>();
    let (severity, grade) = ([0.5, -0.3, 0.4], [-0.2, 0.3, 0.1, 0.3]);
    let one = value(loadings(json!(["L_GRADE"]), 0.7));
    assert!((one - of(&grade, 0.7)).abs() < 1e-12);
    let both = value(loadings(json!(["L_SEV", "L_GRADE"]), 2.0));
    assert!((both - of(&severity, 2.0) - of(&grade, 2.0)).abs() < 1e-12);

    let backwards = thresholds(
        json!(["TAU_SEV2", "TAU_SEV1"]),
        json!([0.8, -0.5]),
        json!([1.0, 1.0]),
    );
    let phrase = "every free threshold of one ordinal covariate, in order";
    refuses(backwards, &ordinal, phrase);
    let short = thresholds(json!(["TAU_SEV1", "TAU_SEV2"]), json!([0.0]), json!([1.0]));
    refuses(short, &ordinal, "has 2 finite means and 2 sds");
    for (effects, phrase) in [
        (
            json!(["Z_WT"]),
            "`Z_WT` is not the effect of an ordinal FREM covariate",
        ),
        (json!(["L_SEV", "L_SEV"]), "or is listed twice"),
        (json!([]), "at least one ordinal covariate's effect"),
    ] {
        refuses(loadings(effects, 1.0), &ordinal, phrase);
    }
    refuses(
        loadings(json!(["L_SEV"]), 1.0),
        &plan(),
        "no ordinal FREM covariate",
    );
}
