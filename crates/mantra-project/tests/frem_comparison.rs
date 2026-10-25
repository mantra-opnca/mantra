//! A FREM fit as a comparison reads it (issue #212): its objective is named as the joint density
//! of the responses and the observed covariates, never as the response-only objective it would
//! otherwise be ranked against, and every FREM parameter role (covariate means, a categorical
//! covariate's level shifts and cell logits, an ordinal one's thresholds) has its own kind word
//! and its chart in the model-only estimates.

use mantra_project::comparison::{objective_declaration, parameter_estimates, LoadedFit};
use std::fs;
use std::path::{Path, PathBuf};

const FIT: &str = "fixtures/frem/one_compartment_oral_frem.fit.json";
const EVENTS: &str = "fixtures/frem/one_compartment_oral_frem.events.json";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> Vec<u8> {
    fs::read(root().join(path)).unwrap()
}

/// The committed FREM fit without its uncertainty report (so the estimates are the model's
/// own), its model replaced by `model`'s where one is given.
fn frem_fit(model: Option<&str>) -> LoadedFit {
    let mut result: mantra_fit::FitResult = serde_json::from_slice(&read(FIT)).unwrap();
    result.uncertainty = None;
    if let Some(path) = model {
        result.model = mantra_model::load_model_package(&read(path))
            .unwrap()
            .package
            .scientific_model;
    }
    let model = result.model.clone();
    LoadedFit {
        result: result.into(),
        config: None,
        policy: mantra_model::RuntimePolicy::default(),
        events: mantra_data::load_event_document(&read(EVENTS))
            .unwrap()
            .document,
        model,
        effective_digest: "frem-cut".into(),
    }
}

#[test]
fn a_frem_fit_s_objective_names_the_covariate_density_it_adds() {
    let fit = frem_fit(None);
    let plain = fit.result.objective_name();
    let (name, quadrature) = objective_declaration(&fit);
    assert_eq!(name, format!("{plain} + FREM covariate density (WT, AGE)"));
    assert!(quadrature.is_none());
}

#[test]
fn every_frem_parameter_role_has_its_own_kind_and_chart() {
    let kinds = |model: Option<&str>| -> Vec<(String, String, String)> {
        parameter_estimates(&frem_fit(model))
            .into_iter()
            .filter(|e| !e.kind.starts_with("omega"))
            .map(|e| (e.id, e.kind, e.chart))
            .collect()
    };
    let baseline = kinds(None);
    let means: Vec<_> = baseline
        .iter()
        .filter(|(_, kind, _)| kind == "covariate_mean")
        .map(|(id, _, _)| id.as_str())
        .collect();
    assert_eq!(means, ["MU_WT", "MU_AGE"]);
    assert_eq!(
        baseline[0],
        (
            "CL".to_string(),
            "fixed".to_string(),
            "log_positive".to_string()
        )
    );

    let categorical = kinds(Some(
        "fixtures/frem/one_compartment_oral_frem_categorical.model.json",
    ));
    let of = |rows: &[(String, String, String)], id: &str| {
        rows.iter()
            .find(|(i, _, _)| i == id)
            .map(|(_, kind, chart)| (kind.clone(), chart.clone()))
            .unwrap_or_else(|| panic!("{id} missing from {rows:?}"))
    };
    assert_eq!(of(&categorical, "D_RACE_B_CL").0, "covariate_level_shift");
    assert_eq!(of(&categorical, "LOGIT_RACE_A").0, "covariate_cell_logit");

    let ordinal = kinds(Some("fixtures/frem/linear_ordinal.model.json"));
    for id in ["TAU_SEV1", "TAU_SEV2", "TAU_GRADE"] {
        assert_eq!(of(&ordinal, id).0, "covariate_threshold", "{id}");
    }
    assert_eq!(of(&ordinal, "SIG1").0, "residual");
    // A FREM role is charted as its domain is, like a structural parameter.
    let package: serde_json::Value =
        serde_json::from_slice(&read("fixtures/frem/linear_ordinal.model.json")).unwrap();
    let declared = package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "TAU_SEV1")
        .unwrap()["domain"]
        .clone();
    assert_eq!(declared, serde_json::json!("real"), "{declared}");
    assert_eq!(of(&ordinal, "TAU_SEV1").1, "identity_euclidean");
}
