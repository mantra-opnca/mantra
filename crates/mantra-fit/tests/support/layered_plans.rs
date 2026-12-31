//! Plans whose subjects' data are more than their records' term (issue #494): FREM covariates of
//! each kind, population mixtures, and records that read a cell of Omega; each with its records and
//! a proper population prior.

#[path = "omega_sigma.rs"]
mod omega_sigma;
#[path = "population_mixture.rs"]
mod population_mixture;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_model::{load_model_package, ExecutableModelPlan, ParameterDomain};
use mantra_types::math;
use serde_json::{json, Value};

pub struct Case {
    pub name: &'static str,
    pub plan: ExecutableModelPlan,
    pub population: SegmentedPopulation,
    pub prior: PopulationPriorDocument,
}

fn read(path: &str) -> Vec<u8> {
    std::fs::read(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

pub fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// A normal on the chart for each parameter of `plan` but `beside`'s, and the factors `more`.
fn prior(plan: &ExecutableModelPlan, beside: &[&str], more: Value) -> PopulationPriorDocument {
    let mut factors: Vec<Value> = (plan.model.parameters.iter())
        .filter(|parameter| !beside.contains(&parameter.id.0.as_str()))
        .map(|parameter| {
            let (chart, mean) = match parameter.domain {
                ParameterDomain::Real => ("identity_euclidean", parameter.value),
                _ => ("log_positive", math::ln(parameter.value)),
            };
            json!({"kind": "scalar", "parameter": parameter.id, "measure": "chart", "chart": chart,
                "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": 0.5}}})
        })
        .collect();
    factors.extend(more.as_array().unwrap().iter().cloned());
    serde_json::from_value(
        json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": factors}),
    )
    .unwrap()
}

/// An inverse-Wishart whose mode is the diagonal `variances`.
fn wishart(effects: &[&str], variances: &[f64]) -> Value {
    let matrix: Vec<Vec<f64>> = (0..effects.len())
        .map(|i| {
            (0..effects.len())
                .map(|j| if i == j { variances[i] } else { 0.0 })
                .collect()
        })
        .collect();
    json!({"kind": "inverse_wishart", "block": "IIV", "effects": effects,
        "input": {"convention": "mode", "matrix": matrix, "df": effects.len() + 4}})
}

fn frem(name: &'static str, stem: &str, beside: &[&str], more: Value) -> Case {
    let document: Value =
        serde_json::from_slice(&read(&format!("fixtures/frem/{stem}.model.json"))).unwrap();
    let events = load_event_document(&read(&format!("fixtures/frem/{stem}.events.json"))).unwrap();
    let population = compile_event_document(&events.document).unwrap();
    let plan = bind_series_backed_covariates(compile(&document), &population.declarations).unwrap();
    Case {
        name,
        prior: prior(&plan, beside, more),
        plan,
        population,
    }
}

fn mixture(name: &'static str, weights: Value, own_covariance: bool) -> Case {
    let fitted = weights["kind"] == "fit";
    let mut document: Value = serde_json::from_slice(&read(
        "validation/population_mixture/fixtures/two_class_recovery.model.json",
    ))
    .unwrap();
    let mixture = &mut document["scientific_model"]["population_mixture"];
    mixture["weights"] = weights;
    if own_covariance {
        mixture["classes"][1]["random_effect_covariance_overrides"] =
            json!({"IIV": [[0.04, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.06]]});
    }
    let plan = compile(&document);
    let mut more = vec![wishart(&["ETA_CL", "ETA_V", "ETA_KA"], &[0.1, 0.1, 0.15])];
    if fitted {
        more.push(json!({"kind": "dirichlet", "concentration": {"SLOW": 2.0, "FAST": 3.0}}));
    }
    Case {
        name,
        prior: prior(&plan, &[], json!(more)),
        plan,
        population: population_mixture::balanced_truth_population(),
    }
}

pub fn cases() -> Vec<Case> {
    let joint = wishart(
        &["ETA_CL", "ETA_V", "Z_WT", "Z_AGE"],
        &[0.1, 0.1, 0.05, 90.0],
    );
    let absorption = wishart(&["ETA_KA"], &[0.15]);
    let read = omega_sigma::OmegaModel::VarianceForm.start_plan();
    vec![
        frem(
            "continuous FREM covariates",
            "one_compartment_oral_frem",
            &[],
            json!([joint, absorption]),
        ),
        frem(
            "categorical FREM covariates",
            "one_compartment_oral_frem_categorical",
            &[],
            json!([joint, absorption]),
        ),
        frem(
            "ordinal FREM covariates",
            "linear_ordinal",
            &["TAU_SEV1", "TAU_SEV2", "TAU_GRADE"],
            json!([
                wishart(&["ETA1", "ETA2", "Z_WT"], &[0.3, 0.2, 0.05]),
                {"kind": "ordered_normal", "parameters": ["TAU_SEV1", "TAU_SEV2"],
                 "mean": [-0.5, 0.8], "sd": [1.0, 1.0]},
                {"kind": "ordered_normal", "parameters": ["TAU_GRADE"], "mean": [0.0], "sd": [1.0]},
                {"kind": "latent_loadings", "effects": ["L_SEV", "L_GRADE"], "sd": 1.0}
            ]),
        ),
        mixture(
            "a mixture with declared weights",
            json!({"kind": "fixed", "values": [0.4, 0.6]}),
            false,
        ),
        mixture(
            "a mixture with fitted weights",
            json!({"kind": "fit", "initial": [0.4, 0.6]}),
            false,
        ),
        mixture(
            "a class with a covariance of its own",
            json!({"kind": "fit", "initial": [0.4, 0.6]}),
            true,
        ),
        Case {
            name: "records that read Omega",
            prior: prior(
                &read,
                &[],
                json!([wishart(&["ETA_CL", "ETA_V"], &[0.1, 0.1])]),
            ),
            plan: read,
            population: omega_sigma::omega_cohort(5, 8),
        },
    ]
}
