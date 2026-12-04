use serde_json::{json, Value};

use super::*;
use crate::test_support::{fixture, model_files};
use crate::{apply_operations, Gate, TransformOperation};

fn oral() -> Vec<u8> {
    fixture("fixtures/one_compartment_oral.model.json")
}

fn patched(patch: Value) -> crate::Transformed {
    apply_operations(
        &oral(),
        &[TransformOperation::JsonPatch {
            patch: patch.as_array().unwrap().clone(),
        }],
        Gate::Load,
    )
    .unwrap()
}

/// The pass that lists missing declarations must find none in a model the compiler accepts: a
/// position it misreads would otherwise send an author after a declaration the model has.
#[test]
fn the_reference_pass_finds_nothing_missing_in_any_fixture_that_compiles() {
    let mut compiled = 0;
    for path in model_files() {
        let bytes = std::fs::read(&path).unwrap();
        let Ok(loaded) = mantra_model::load_model_package(&bytes) else {
            continue;
        };
        if loaded.package.compile().is_err() {
            continue;
        }
        compiled += 1;
        let document = serde_json::to_value(&loaded.package).unwrap();
        let found = undeclared_references(&document);
        assert!(found.is_empty(), "{}: {found:#?}", path.display());
        let status = package_status(&loaded.package);
        assert!(status.ready && status.compiles && status.loadable);
        assert!(status.missing.is_empty() && status.invalid.is_empty() && status.next.is_empty());
    }
    assert!(compiled > 100, "only {compiled} fixtures compiled");
}

#[test]
fn an_empty_model_lacks_a_component_and_an_endpoint_and_says_how_to_add_them() {
    let document = json!({
        "schema_version": mantra_model::MODEL_PACKAGE_SCHEMA,
        "scientific_model": {"id": "m", "parameters": [], "random_effects": [],
            "individual_parameters": [], "components": [], "endpoints": []},
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let package: mantra_model::ModelPackage = serde_json::from_value(document).unwrap();
    let status = package_status(&package);
    assert!(status.loadable && !status.compiles && !status.ready);
    let codes: Vec<&str> = status.missing.iter().map(|f| f.code.as_str()).collect();
    assert_eq!(codes, ["no_component", "no_random_effects", "no_endpoint"]);
    assert!(status.invalid.is_empty());
    assert_eq!(status.next.len(), 3);
    assert!(status.next[0].starts_with("mantra model add-component MODEL "));
    let placed = status.for_model("dir with space/m.json");
    assert!(
        placed.next[0].starts_with("mantra model add-component 'dir with space/m.json' KIND"),
        "{}",
        placed.next[0]
    );
    assert!(placed.summary().contains("3 missing, 0 invalid"));
}

/// Every undeclared id is listed, not only the one the compiler stops at.
#[test]
fn every_undeclared_reference_is_named_with_its_path_and_the_declared_alternatives() {
    let out = patched(json!([
        {"op": "replace", "path": "/scientific_model/components/0/clearance", "value": "CLX"},
        {"op": "replace", "path": "/scientific_model/endpoints/0/likelihood/sigma_add", "value": "S_ADD"},
        {"op": "replace", "path": "/scientific_model/individual_parameters/1/expression/args/1/arg/id", "value": "ETA_Q"}
    ]));
    assert!(!out.compiles && !out.status.ready);
    let by_code = |code: &str| -> &Finding {
        out.status
            .missing
            .iter()
            .find(|f| f.code == code)
            .unwrap_or_else(|| panic!("no {code} in {:#?}", out.status.missing))
    };
    let individual = by_code("undeclared_individual");
    assert_eq!(
        individual.path,
        "scientific_model.components[id=PK].clearance"
    );
    assert_eq!(individual.found, Some(json!("CLX")));
    assert_eq!(individual.allowed, ["CL_i", "Ka_i", "V_i"]);
    assert_eq!(
        individual.repair.as_deref(),
        Some("mantra model add-individual MODEL CLX --unit UNIT --expression EXPRESSION")
    );
    let parameter = by_code("undeclared_parameter");
    assert_eq!(
        parameter.path,
        "scientific_model.endpoints[id=DV].likelihood.sigma_add"
    );
    assert!(parameter
        .repair
        .as_deref()
        .unwrap()
        .ends_with("--role residual"));
    let effect = by_code("undeclared_random_effect");
    assert!(
        effect
            .path
            .starts_with("scientific_model.individual_parameters[id=V_i].expression"),
        "{}",
        effect.path
    );
    assert_eq!(effect.allowed, ["ETA_CL", "ETA_KA", "ETA_V"]);
    assert_eq!(out.status.missing.len(), 3);
    // The compiler names one of them; its message is kept whole beside the list.
    assert_eq!(out.status.compile_error, out.compile_error);
    assert_eq!(out.status.next.len(), 3);
    // What the edits orphaned is listed apart, and is no error.
    let unread: Vec<&str> = out.status.unread.iter().map(|f| f.code.as_str()).collect();
    assert!(unread.contains(&"unread_individual") && unread.contains(&"unread_parameter"));
}

/// Where the pass has no explanation, the compiler's message is the finding, word for word.
#[test]
fn a_refusal_the_pass_cannot_explain_is_the_compilers_own_message() {
    let out = patched(json!([
        {"op": "replace", "path": "/scientific_model/random_effects/0/covariance/0/0", "value": -1.0}
    ]));
    assert!(!out.compiles);
    assert!(out.status.missing.is_empty(), "{:#?}", out.status.missing);
    assert_eq!(out.status.invalid.len(), 1);
    assert_eq!(out.status.invalid[0].code, "compiler");
    assert_eq!(
        Some(out.status.invalid[0].message.as_str()),
        out.compile_error.as_deref()
    );
    assert!(out.status.summary().contains("0 missing, 1 invalid"));
}

#[test]
fn a_path_names_array_members_by_id_as_the_diff_does() {
    let document: Value = serde_json::from_slice(&oral()).unwrap();
    assert_eq!(
        id_path(&document, "$.scientific_model.components[0].clearance"),
        "scientific_model.components[id=PK].clearance"
    );
    assert_eq!(
        id_path(&document, "$.scientific_model.random_effects[0].effects[2]"),
        "scientific_model.random_effects[id=IIV].effects[2]"
    );
}

/// A unit mismatch is the compiler's finding, at the declaration its sentence names, and it is
/// listed even while other declarations are still missing: a deeper error is never hidden
/// behind the list of what a draft lacks.
#[test]
fn a_compiler_refusal_about_a_declaration_is_placed_at_it_and_never_hidden() {
    let ops = [TransformOperation::SetParameter {
        id: "CL".into(),
        value: None,
        unit: Some("L".into()),
        domain: None,
    }];
    let out = apply_operations(&oral(), &ops, Gate::Load).unwrap();
    assert!(!out.compiles && out.status.missing.is_empty());
    let finding = &out.status.invalid[0];
    assert_eq!(finding.code, "compiler");
    assert_eq!(
        finding.path,
        "scientific_model.individual_parameters[id=CL_i]"
    );
    assert!(finding.message.contains("unit check") && finding.message.contains("L^3"));
    assert_eq!(
        finding.repair.as_deref(),
        Some("mantra model set-expression MODEL CL_i --expression EXPRESSION")
    );

    // The same mismatch in a draft that also lacks its endpoint: both are listed.
    let out = patched(json!([
        {"op": "replace", "path": "/scientific_model/parameters/0/unit/symbol", "value": "L"},
        {"op": "remove", "path": "/scientific_model/endpoints/0"}
    ]));
    let codes: Vec<&str> = out.status.blocking().map(|f| f.code.as_str()).collect();
    assert_eq!(codes, ["no_endpoint", "compiler"]);
    assert!(
        out.status.compile_error.is_some(),
        "the compiler's message is always carried whole"
    );

    // A message that names only what is missing is not repeated as a second finding.
    let out = patched(json!([
        {"op": "replace", "path": "/scientific_model/components/0/clearance", "value": "CLX"}
    ]));
    assert_eq!(out.status.missing.len(), 1);
    assert!(out.status.invalid.is_empty(), "{:#?}", out.status.invalid);
    assert!(mentions("unknown individual CLX here", "CLX"));
    assert!(!mentions("unknown individual CLX_i here", "CLX"));
}

/// An endpoint that names a component the model does not have is told how to add one, and the
/// summary of a draft whose only word is the compiler's prints that word.
#[test]
fn an_undeclared_component_has_a_repair_and_a_bare_compiler_refusal_is_summarized() {
    let out = patched(json!([
        {"op": "replace", "path": "/scientific_model/endpoints/0/component", "value": "PKX"}
    ]));
    let finding = out
        .status
        .missing
        .iter()
        .find(|f| f.code == "undeclared_component")
        .unwrap_or_else(|| panic!("{:#?}", out.status));
    assert_eq!(finding.found, Some(json!("PKX")));
    assert_eq!(finding.allowed, ["PK"]);
    assert_eq!(
        finding.repair.as_deref(),
        Some("mantra model add-component MODEL KIND PKX --set FIELD=VALUE")
    );

    let bare = DraftStatus {
        loadable: true,
        compiles: false,
        ready: false,
        compile_error: Some("the kernel refuses it".into()),
        missing: Vec::new(),
        invalid: Vec::new(),
        unread: Vec::new(),
        next: Vec::new(),
    };
    assert_eq!(
        bare.summary(),
        "draft: does not compile; 0 missing, 0 invalid\n  compiler: the kernel refuses it"
    );
}
