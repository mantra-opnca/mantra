//! What a data-binding profile is refused for, by name. The profile says which column is which
//! and how a source code is read; nothing is inferred, so a mapping without its column, a column
//! in two roles, a censoring direction whose limit is unbound, or a unit conversion that
//! contradicts its own units is an error naming the rule. Each case edits one field of the
//! fixture profile that binds `fixtures/one_compartment_oral.csv`.

use mantra_data::{bind_csv, DataBindingProfile};
use serde_json::{json, Value};

fn base() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap()
}

fn profile(value: &Value) -> DataBindingProfile {
    serde_json::from_value(value.clone()).unwrap()
}

fn refusal(edit: impl FnOnce(&mut Value)) -> String {
    let mut value = base();
    edit(&mut value);
    profile(&value)
        .validate()
        .expect_err("the edited profile must be refused")
        .to_string()
}

fn assert_refused(expected: &str, edit: impl FnOnce(&mut Value)) {
    let error = refusal(edit);
    assert!(
        error.starts_with("validation error: ") && error.contains(expected),
        "`{error}` lacks `{expected}`"
    );
}

#[test]
fn the_fixture_profile_validates_and_binds_its_csv() {
    profile(&base()).validate().unwrap();
    let outcome = bind_csv(
        &profile(&base()),
        include_bytes!("../../../fixtures/one_compartment_oral.csv"),
    );
    assert_eq!(format!("{:?}", outcome.report.status), "Success");
}

#[test]
fn identity_roles_and_column_names_are_checked() {
    assert_refused(
        "unsupported data-binding schema mantra.data-binding/v9",
        |v| v["schema_version"] = json!("mantra.data-binding/v9"),
    );
    assert_refused("binding id and event_codes cannot be empty", |v| {
        v["id"] = json!(" ")
    });
    assert_refused("binding id and event_codes cannot be empty", |v| {
        v["event_codes"] = json!({})
    });
    assert_refused("column names cannot be empty", |v| {
        v["columns"]["dv"] = json!(" ")
    });
    assert_refused(
        "a source column cannot be assigned multiple binding roles",
        |v| v["columns"]["dv"] = json!("AMT"),
    );
    assert_refused("event code mappings cannot contain an empty code", |v| {
        v["event_codes"] = json!({"": "observation", "1": "dose"})
    });
}

#[test]
fn a_previous_schema_profile_may_not_declare_the_newer_column_bindings() {
    assert_refused(
        "series, dose-tag, covariate, measurement and record-value column bindings and unit \
         definitions require mantra.data-binding/v1alpha2",
        |v| {
            v["schema_version"] = json!("mantra.data-binding/v1alpha1");
            v["series_columns"] = json!([{
                "column": "STAGE",
                "declaration": {"id": "STAGE", "value": {"type": "marker"},
                                 "missingness": {"policy": "forbidden"}},
                "occurrence": {"true_values": ["1"], "false_values": ["0"], "blank_is_false": true}
            }]);
        },
    );
    // The same profile without those bindings is admitted under the earlier schema.
    let mut earlier = base();
    earlier["schema_version"] = json!("mantra.data-binding/v1alpha1");
    profile(&earlier).validate().unwrap();
}

#[test]
fn a_boolean_mapping_needs_both_sides_and_no_overlap_and_comes_with_its_column() {
    assert_refused(
        "MDV boolean mapping requires true_values and false_values",
        |v| v["mdv_mapping"]["true_values"] = json!([]),
    );
    assert_refused(
        "MDV boolean mapping has overlapping true and false codes",
        |v| v["mdv_mapping"]["false_values"] = json!(["0", "1"]),
    );
    assert_refused(
        "CENS boolean mapping requires true_values and false_values",
        |v| v["cens_mapping"]["false_values"] = json!([]),
    );
    assert_refused("MDV column and mapping must be declared together", |v| {
        v.as_object_mut().unwrap().remove("mdv_mapping");
    });
    assert_refused("MDV column and mapping must be declared together", |v| {
        v["columns"].as_object_mut().unwrap().remove("mdv");
    });
    assert_refused("CENS column and mapping must be declared together", |v| {
        v.as_object_mut().unwrap().remove("cens_mapping");
    });
}

#[test]
fn censoring_direction_columns_are_tied_to_their_mapping_and_to_their_limit_columns() {
    assert_refused(
        "censoring-direction column requires nonempty cens_direction_mapping",
        |v| v["columns"]["cens_direction"] = json!("DIR"),
    );
    assert_refused(
        "cens_direction_mapping requires a censoring-direction column",
        |v| v["cens_direction_mapping"] = json!({"R": "right"}),
    );
    assert_refused(
        "a censoring-direction column requires the CENS column",
        |v| {
            v["columns"].as_object_mut().unwrap().remove("cens");
            v.as_object_mut().unwrap().remove("cens_mapping");
            v["columns"]["cens_direction"] = json!("DIR");
            v["cens_direction_mapping"] = json!({"L": "left"});
        },
    );
    assert_refused("a ULOQ column requires a censoring-direction column", |v| {
        v["columns"]["uloq"] = json!("ULOQ")
    });
    // A mapped direction needs the limit column it reads.
    assert_refused(
        "right censoring is mapped but its limit column is not bound",
        |v| {
            v["columns"]["cens_direction"] = json!("DIR");
            v["cens_direction_mapping"] = json!({"R": "right"});
        },
    );
    assert_refused(
        "interval censoring is mapped but its limit column is not bound",
        |v| {
            v["columns"]["cens_direction"] = json!("DIR");
            v["cens_direction_mapping"] = json!({"I": "interval"});
        },
    );
    assert_refused(
        "left censoring is mapped but its limit column is not bound",
        |v| {
            v["columns"]["lloq"] = json!("LLOQ");
            v["columns"].as_object_mut().unwrap().remove("lloq");
            v["columns"]["cens_direction"] = json!("DIR");
            v["cens_direction_mapping"] = json!({"L": "left"});
        },
    );
}

#[test]
fn route_compartment_and_endpoint_columns_come_with_their_mappings() {
    for (column, mapping, value, requires, needs_column) in [
        (
            "route",
            "route_mappings",
            json!({"IV": "bolus"}),
            "route column requires nonempty route_mappings",
            "route_mappings require a route column",
        ),
        (
            "compartment",
            "compartment_mappings",
            json!({"1": "infusion"}),
            "compartment column requires nonempty compartment_mappings",
            "compartment_mappings require a compartment column",
        ),
        (
            "endpoint",
            "endpoint_mappings",
            json!({"1": "DV"}),
            "endpoint column requires nonempty endpoint_mappings",
            "endpoint_mappings require an endpoint column",
        ),
    ] {
        assert_refused(requires, |v| v["columns"][column] = json!("COL"));
        assert_refused(needs_column, |v| v[mapping] = value.clone());
    }
    assert_refused(
        "endpoint_mappings cannot map to an empty endpoint id",
        |v| {
            v["columns"]["endpoint"] = json!("CMT");
            v["endpoint_mappings"] = json!({"1": " "});
        },
    );
}

#[test]
fn dose_and_observation_bindings_need_the_columns_that_carry_their_values() {
    assert_refused(
        "dose bindings require AMT or both RATE and DUR columns",
        |v| {
            v["columns"].as_object_mut().unwrap().remove("amt");
        },
    );
    assert_refused(
        "dose bindings require AMT or both RATE and DUR columns",
        |v| {
            v["columns"].as_object_mut().unwrap().remove("amt");
            v["columns"]["rate"] = json!("RATE");
        },
    );
    assert_refused("observation bindings require a DV column", |v| {
        v["columns"].as_object_mut().unwrap().remove("dv");
    });
}

#[test]
fn a_unit_conversion_must_agree_with_its_own_units() {
    assert_refused("time conversion units cannot be empty", |v| {
        v["units"]["time"]["source_unit"] = json!(" ")
    });
    for factor in [0.0, -1.0] {
        assert_refused(
            "amount conversion factor must be positive and finite",
            |v| v["units"]["amount"]["factor"] = json!(factor),
        );
    }
    // A factor the units contradict is a scale error the raw-scalar kernels would carry silently.
    let error = refusal(|v| v["units"]["amount"]["factor"] = json!(1000.0));
    assert_eq!(error, "validation error: amount conversion `mg` -> `mg` declares factor 1000 but the units imply 1");
    // Canonical units must still relate: rate is amount per time, concentration is amount per volume.
    assert_refused(
        "canonical rate unit `mg/min` must equal canonical amount/time (`mg`/`h`) in dimension and scale",
        |v| {
            v["units"]["rate"] = json!({"source_unit": "mg/min", "canonical_unit": "mg/min", "factor": 1.0})
        },
    );
    assert_refused(
        "canonical concentration unit `mg` must be canonical amount `mg` per volume",
        |v| {
            v["units"]["concentration"] =
                json!({"source_unit": "mg", "canonical_unit": "mg", "factor": 1.0})
        },
    );
}

#[test]
fn columns_that_mean_something_only_together_are_declared_together() {
    assert_refused("are bound together or not at all (issue #318)", |v| {
        v["columns"]["addl"] = json!("ADDL")
    });
    assert_refused(
        "observation-unit column requires nonempty observation_units",
        |v| v["columns"]["observation_unit"] = json!("DVU"),
    );
    let micrograms = json!({"source_unit": "ug/L", "canonical_unit": "mg/L", "factor": 0.001});
    assert_refused(
        "observation_units require an observation-unit column",
        |v| v["observation_units"] = json!({"ug/L": micrograms}),
    );
    assert_refused("observation_units cannot contain an empty code", |v| {
        v["columns"]["observation_unit"] = json!("DVU");
        v["observation_units"] = json!({" ": micrograms});
    });
    // A document has one concentration unit, whatever unit each row was reported in.
    assert_refused(
        "observation unit 'ng/mL' converts to `ug/L`, not to the canonical concentration unit `mg/L`",
        |v| {
            v["columns"]["observation_unit"] = json!("DVU");
            v["observation_units"] =
                json!({"ng/mL": {"source_unit": "ng/mL", "canonical_unit": "ug/L", "factor": 1.0}});
        },
    );
}

#[test]
fn a_calendar_an_anchor_and_a_state_start_say_what_they_need() {
    assert_refused(
        "a calendar binding needs a timestamp format (issue #303)",
        |v| {
            v["calendar"] = json!({"origin_column": "FIRST", "time_zone": "UTC", "format": " ",
                                    "ambiguous": "reject"})
        },
    );
    assert_refused(
        "an anchor column binding names its column and its series (issue #303)",
        |v| v["anchor_columns"] = json!([{"column": " ", "series": "BIRTH"}]),
    );
    let fixed = |time: f64| json!({"rule": "fixed", "time": time});
    assert_refused(
        "a state-start rule and a state_start EVID class both say where a subject's state begins",
        |v| {
            v["event_codes"]["9"] = json!("state_start");
            v["state_start"] = fixed(0.0);
        },
    );
    assert_refused(
        "a negative state-start time needs a declared timeline",
        |v| v["state_start"] = fixed(-1.0),
    );
}

#[test]
fn a_previous_schema_profile_may_not_declare_the_newer_rules() {
    assert_refused(
        "event_priorities.infusion requires mantra.data-binding/v1alpha2 (issue #406)",
        |v| {
            v["schema_version"] = json!("mantra.data-binding/v1alpha1");
            v["event_priorities"] = json!({"infusion": 1});
        },
    );
    assert_refused(
        "observation units and a state-start rule require mantra.data-binding/v1alpha2",
        |v| {
            v["schema_version"] = json!("mantra.data-binding/v1alpha1");
            v["state_start"] = json!({"rule": "earliest_record"});
        },
    );
}
