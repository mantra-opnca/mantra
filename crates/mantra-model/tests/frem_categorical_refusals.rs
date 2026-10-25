//! Categorical FREM covariates (issue #302) at compile time: the general location model's cell
//! table and shifts on the committed `RACE` fixture (levels W, B, A, reference W; logits -0.4
//! for B and -0.9 for A), and the latent threshold model on the committed two-ordinal fixture
//! (`SEV` mild/moderate/severe, `GRADE` low/high). Every refusal names what it refuses; the
//! values are the cell probabilities' softmax and the threshold chart's round trip.

use mantra_model::{load_model_package, ExecutableModelPlan};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

const CATEGORICAL: &str =
    include_str!("../../../fixtures/frem/one_compartment_oral_frem_categorical.model.json");
const ORDINAL: &str = include_str!("../../../fixtures/frem/linear_ordinal.model.json");

fn compile(package: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .map_err(|e| e.to_string())
        .and_then(|loaded| loaded.package.compile().map_err(|e| e.to_string()))
}

#[track_caller]
fn assert_refused(fixture: &str, expected: &str, edit: impl FnOnce(&mut Value)) {
    let mut package: Value = serde_json::from_str(fixture).unwrap();
    edit(&mut package["scientific_model"]);
    let message = compile(&package).expect_err("the edited package must be refused");
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

fn parameter<'a>(model: &'a mut Value, id: &str) -> &'a mut Value {
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["id"] == id)
        .unwrap()
}

fn add_parameter(model: &mut Value, id: &str, role: &str) {
    model["parameters"].as_array_mut().unwrap().push(json!({
        "id": id, "value": 0.0, "unit": {"symbol": "1"}, "domain": "real", "role": role
    }));
}

/// A second categorical covariate `SEX` (M, F; reference M) with an interaction of `RACE` B and
/// `SEX` F on `ETA_CL`, and the six-cell table's five logits.
fn with_sex_interaction(model: &mut Value) {
    model["frem"]["categorical"].as_array_mut().unwrap().push(
        json!({"covariate": "SEX", "levels": ["M", "F"], "reference": "M",
                     "model": {"kind": "general_location", "shifts": []}}),
    );
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["role"] != "covariate_cell_logit");
    let mut logits = Vec::new();
    for race in ["W", "B", "A"] {
        for sex in ["M", "F"] {
            if (race, sex) == ("W", "M") {
                continue;
            }
            let id = format!("LOGIT_{race}_{sex}");
            logits.push(json!({"levels": {"RACE": race, "SEX": sex}, "parameter": id}));
            add_parameter(model, &id, "covariate_cell_logit");
        }
    }
    model["frem"]["cells"] = json!({"logits": logits});
    model["frem"]["interactions"] = json!([{
        "covariates": ["RACE", "SEX"],
        "shifts": [{"levels": {"RACE": "B", "SEX": "F"}, "parameters": {"ETA_CL": "D_INT"}}]
    }]);
    add_parameter(model, "D_INT", "covariate_level_shift");
}

#[test]
fn the_cell_probabilities_are_the_softmax_of_the_logits_against_the_reference_cell() {
    let package: Value = serde_json::from_str(CATEGORICAL).unwrap();
    let plan = compile(&package).unwrap();
    let categories = plan.frem().unwrap().categories.as_ref().unwrap();
    assert_eq!(categories.cells, vec![vec![1], vec![2], vec![0]]);
    let total = 1.0 + exp(-0.4) + exp(-0.9);
    let weights = plan.population_mixture.as_ref().unwrap().weights.values();
    for (weight, expected) in
        weights
            .iter()
            .zip([exp(-0.4) / total, exp(-0.9) / total, 1.0 / total])
    {
        assert!((weight - expected).abs() < 1e-15, "{weight} vs {expected}");
    }
    // Two categorical covariates: six cells, the reference (W, M) last, and one interaction.
    let mut package: Value = serde_json::from_str(CATEGORICAL).unwrap();
    with_sex_interaction(&mut package["scientific_model"]);
    let plan = compile(&package).unwrap();
    let categories = plan.frem().unwrap().categories.as_ref().unwrap();
    assert_eq!(categories.cells.len(), 6);
    assert_eq!(categories.cells[5], vec![0, 0]);
    assert_eq!(categories.class_of(&[1, 1]), Some(2));
    assert_eq!(categories.class_of(&[0, 0]), Some(5));
    assert_eq!(categories.class_of(&[3, 0]), None);
    // Every logit zero: the six cells are equally probable.
    for weight in plan.population_mixture.as_ref().unwrap().weights.values() {
        assert!((weight - 1.0 / 6.0).abs() < 1e-15, "{weight}");
    }
}

#[test]
fn a_categorical_covariate_declares_distinct_levels_its_reference_and_its_parameters() {
    let refused = |expected: &str, edit: &dyn Fn(&mut Value)| {
        assert_refused(CATEGORICAL, expected, |m| edit(m))
    };
    refused(
        "a `frem` section declares interactions or cells but no categorical covariate",
        &|m| {
            m["frem"].as_object_mut().unwrap().remove("categorical");
        },
    );
    refused(
        "parameter D_RACE_B_CL has a categorical FREM role but the `frem` section declares no \
         categorical covariate",
        &|m| {
            let frem = m["frem"].as_object_mut().unwrap();
            frem.remove("categorical");
            frem.remove("cells");
        },
    );
    refused(
        "categorical FREM covariate RACE declares a level more than once",
        &|m| m["frem"]["categorical"][0]["levels"] = json!(["W", "B", "B"]),
    );
    refused(
        "categorical FREM covariate RACE's reference O is not one of its levels",
        &|m| m["frem"]["categorical"][0]["reference"] = json!("O"),
    );
    refused("categorical FREM covariate RACE has no level X", &|m| {
        m["frem"]["categorical"][0]["model"]["shifts"][0]["level"] = json!("X")
    });
    refused(
        "categorical FREM covariate RACE level B is listed more than once",
        &|m| m["frem"]["categorical"][0]["model"]["shifts"][1]["level"] = json!("B"),
    );
    refused(
        "the `frem` section names parameter D_NOPE, which is not declared",
        &|m| {
            m["frem"]["categorical"][0]["model"]["shifts"][0]["parameters"]["ETA_CL"] =
                json!("D_NOPE")
        },
    );
    refused(
        "parameter D_RACE_B_CL is named more than once by the `frem` section",
        &|m| {
            m["frem"]["categorical"][0]["model"]["shifts"][1]["parameters"]["ETA_V"] =
                json!("D_RACE_B_CL")
        },
    );
    refused(
        "categorical FREM covariate RACE level B's shift parameter CL must have role \
         'covariate_level_shift' and domain 'real'",
        &|m| {
            m["frem"]["categorical"][0]["model"]["shifts"][0]["parameters"]["ETA_CL"] = json!("CL")
        },
    );
    refused(
        "categorical FREM covariate RACE level A's shift parameter D_RACE_A_AGE is in kg, but \
         it shifts a coordinate whose mean is in a",
        &|m| parameter(m, "D_RACE_A_AGE")["unit"] = json!({"symbol": "kg"}),
    );
}

#[test]
fn the_cell_table_has_one_dimensionless_finite_logit_per_non_reference_cell() {
    let refused = |expected: &str, edit: &dyn Fn(&mut Value)| {
        assert_refused(CATEGORICAL, expected, |m| edit(m))
    };
    refused(
        "a `frem` section with categorical covariates declares their cell table's logits \
         (`cells`): 2 non-reference cells",
        &|m| {
            m["frem"].as_object_mut().unwrap().remove("cells");
        },
    );
    refused("FREM cell RACE=B has more than one logit", &|m| {
        m["frem"]["cells"]["logits"][1]["levels"]["RACE"] = json!("B")
    });
    refused(
        "FREM cell logit CL must have role 'covariate_cell_logit', domain 'real' and a finite \
         value",
        &|m| m["frem"]["cells"]["logits"][0]["parameter"] = json!("CL"),
    );
    refused(
        "FREM cell logit LOGIT_RACE_B is a log-odds and is dimensionless, not kg",
        &|m| parameter(m, "LOGIT_RACE_B")["unit"] = json!({"symbol": "kg"}),
    );
    refused("give a cell probability of zero in floating point", &|m| {
        parameter(m, "LOGIT_RACE_B")["value"] = json!(-800.0)
    });
    refused(
        "a FREM model with categorical covariates shifts its response effects' means by \
         category, and a residual-effect binding reads an effect by position",
        &|m| {
            m["residual_effects"] =
                json!([{"id": "RE_KA", "scale": "SIGMA_PROP", "effect": "ETA_KA"}])
        },
    );
}

#[test]
fn an_interaction_names_one_non_reference_level_of_each_of_two_distinct_covariates() {
    let refused = |expected: &str, edit: &dyn Fn(&mut Value)| {
        assert_refused(CATEGORICAL, expected, |m| {
            with_sex_interaction(m);
            edit(m)
        })
    };
    refused(
        "a FREM interaction names at least two distinct categorical covariates",
        &|m| m["frem"]["interactions"][0]["covariates"] = json!(["RACE", "RACE"]),
    );
    refused(
        "the `frem` section names HT as a categorical covariate, but it declares no categorical \
         covariate HT",
        &|m| m["frem"]["interactions"][0]["covariates"] = json!(["RACE", "HT"]),
    );
    refused(
        "a FREM interaction shift names one level of each of its interaction's covariates, and \
         no other",
        &|m| m["frem"]["interactions"][0]["shifts"][0]["levels"] = json!({"RACE": "B"}),
    );
    refused(
        "a FREM interaction shift names reference level W of RACE",
        &|m| m["frem"]["interactions"][0]["shifts"][0]["levels"]["RACE"] = json!("W"),
    );
    refused(
        "a FREM interaction shift is declared more than once",
        &|m| {
            let shifts = m["frem"]["interactions"][0]["shifts"]
                .as_array_mut()
                .unwrap();
            shifts.push(json!({"levels": {"RACE": "B", "SEX": "F"},
                               "parameters": {"ETA_V": "D_INT2"}}));
            add_parameter(m, "D_INT2", "covariate_level_shift");
        },
    );
    refused(
        "FREM cell logit LOGIT_B_F names a level of 1 covariates",
        &|m| {
            let logits = m["frem"]["cells"]["logits"].as_array_mut().unwrap();
            let at = logits
                .iter()
                .position(|l| l["parameter"] == "LOGIT_B_F")
                .unwrap();
            logits[at]["levels"] = json!({"RACE": "B"});
        },
    );
}

#[test]
fn the_threshold_model_takes_one_or_two_ordinals_with_their_own_thresholds() {
    let refused =
        |expected: &str, edit: &dyn Fn(&mut Value)| assert_refused(ORDINAL, expected, |m| edit(m));
    refused(
        "ordinal FREM covariate GRADE names latent coordinate L_GRADE, but the block's rows \
         after the continuous covariates' must be the ordinal covariates' latent coordinates in \
         the `categorical` list's order: position 3 of block IIV is L_SEV",
        &|m| m["frem"]["categorical"].as_array_mut().unwrap().reverse(),
    );
    refused(
        "ordinal FREM covariate SEV declares 3 level(s), some repeated",
        &|m| m["frem"]["categorical"][0]["levels"] = json!(["mild", "mild", "severe"]),
    );
    refused(
        "ordinal FREM covariate SEV's reference none is not one of its levels",
        &|m| m["frem"]["categorical"][0]["reference"] = json!("none"),
    );
    refused(
        "threshold parameter TAU_SEV1 is named more than once",
        &|m| m["frem"]["categorical"][0]["model"]["thresholds"] = json!(["TAU_SEV1", "TAU_SEV1"]),
    );
    refused(
        "threshold parameter TAU_SEV2 must have role 'covariate_threshold', domain 'real', a \
         dimensionless unit and a finite value",
        &|m| parameter(m, "TAU_SEV2")["unit"] = json!({"symbol": "kg"}),
    );
    refused(
        "parameter TAU_X has role 'covariate_threshold' but no ordinal FREM covariate names it",
        &|m| add_parameter(m, "TAU_X", "covariate_threshold"),
    );
    refused(
        "a FREM section declares 3 ordinal covariates under the threshold model",
        &|m| {
            m["frem"]["categorical"]
                .as_array_mut()
                .unwrap()
                .push(json!({
                    "covariate": "STAGE", "levels": ["1", "2"], "reference": "1",
                    "model": {"kind": "threshold", "effect": "L_STAGE", "thresholds": ["TAU_STAGE"]}
                }));
            add_parameter(m, "TAU_STAGE", "covariate_threshold");
            let block = &mut m["random_effects"][0];
            block["effects"]
                .as_array_mut()
                .unwrap()
                .push(json!("L_STAGE"));
            let lower = block["covariance_cholesky"].as_array_mut().unwrap();
            for row in lower.iter_mut() {
                row.as_array_mut().unwrap().push(json!(0.0));
            }
            lower.push(json!([0.1, 0.0, 0.0, 0.0, 0.0, 1.0]));
        },
    );
}

/// The threshold chart: the first threshold, then the log of each gap. Moving the plan to a
/// chart point writes `tau_1 = c_1` and `tau_t = tau_{t-1} + exp(c_t)` into the model, and the
/// chart read back is the point.
#[test]
fn the_threshold_chart_round_trips_through_a_recompile() {
    let package: Value = serde_json::from_str(ORDINAL).unwrap();
    let plan = compile(&package).unwrap();
    let labels = plan.frem_coordinate_labels();
    let at = |label: &str| labels.iter().position(|l| l == label).unwrap();
    let coordinates = plan.frem_coordinates();
    let block = plan.frem().unwrap();
    let sev = block
        .covariates
        .iter()
        .find(|c| c.covariate.0 == "SEV")
        .unwrap();
    let values = &sev.ordinal.as_ref().unwrap().values;
    assert_eq!(coordinates[at("frem_threshold_SEV_1")], values[0]);
    assert!(
        (coordinates[at("frem_threshold_log_gap_SEV_2")] - ln(values[1] - values[0])).abs() < 1e-15
    );
    let mut moved = coordinates.clone();
    moved[at("frem_threshold_SEV_1")] = -0.25;
    moved[at("frem_threshold_log_gap_SEV_2")] = ln(0.5);
    moved[at("frem_threshold_GRADE_1")] = 0.75;
    let next = plan.with_frem_coordinates(&moved).unwrap();
    let value = |id: &str| {
        next.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    assert_eq!(value("TAU_SEV1"), -0.25);
    assert!((value("TAU_SEV2") - 0.25).abs() < 1e-15);
    assert_eq!(value("TAU_GRADE"), 0.75);
    let back = next.frem_coordinates();
    for (a, b) in moved.iter().zip(&back) {
        assert!((a - b).abs() < 1e-14, "{a} vs {b}");
    }
    let message = plan.with_frem_coordinates(&[0.0]).unwrap_err().to_string();
    assert!(
        message.contains(&format!(
            "FREM coordinate dimension mismatch: 1 given, {} expected",
            coordinates.len()
        )),
        "{message}"
    );
    // A FREM plan read without its subject's binding fails by name.
    let unbound = plan.frem_subject_term().unwrap_err().to_string();
    assert!(
        unbound.contains("a FREM plan was evaluated without its subject's covariates bound"),
        "{unbound}"
    );
    let unbound = plan.frem_covariate_density_nll().unwrap_err().to_string();
    assert!(
        unbound.contains("a FREM plan was evaluated without its subject's covariates bound"),
        "{unbound}"
    );
    let scales = plan
        .with_frem_recorded_scales(vec![1.0])
        .unwrap_err()
        .to_string();
    assert!(
        scales.contains("one finite positive number per covariate"),
        "{scales}"
    );
    let negative = plan
        .with_frem_recorded_scales(vec![1.0, -1.0, 1.0])
        .unwrap_err()
        .to_string();
    assert!(negative.contains("finite positive"), "{negative}");
    // A categorical plan evaluated without its cell bound.
    let categorical = compile(&serde_json::from_str(CATEGORICAL).unwrap()).unwrap();
    let message = categorical.frem_cell_means().unwrap_err().to_string();
    assert!(
        message.contains("evaluated without a cell of its cell table bound"),
        "{message}"
    );
}
