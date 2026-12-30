//! The PBPK compiler (issue #342, slice 0 and 1): an ordinary package whose every flow and sink is
//! a reaction, units verified, the certificate and construct map outside the semantic hash, the
//! partition and IVIVE arithmetic, and every refusal by name.

mod common;

use mantra_model::StructuralComponent;
use mantra_pbpk::{compile, PbpkCompound, PbpkModel, PbpkSystem};
use serde_json::{json, Value};

fn parameter(demo: &common::Demo, id: &str) -> f64 {
    demo.compiled
        .package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap_or_else(|| panic!("parameter {id}"))
        .value
}

fn component(demo: &common::Demo) -> &StructuralComponent {
    &demo.compiled.package.scientific_model.components[0]
}

fn edit<T: serde::Serialize + serde::de::DeserializeOwned>(
    value: &T,
    f: impl FnOnce(&mut Value),
) -> T {
    let mut v = serde_json::to_value(value).unwrap();
    f(&mut v);
    serde_json::from_value(v).unwrap()
}

fn refusal(system: &PbpkSystem, model: &PbpkModel, compounds: &[PbpkCompound]) -> String {
    match compile(system, model, compounds) {
        Ok(_) => panic!("compiled where a refusal was expected"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn the_package_is_an_ordinary_generic_ode_with_every_flow_a_reaction() {
    let demo = common::demo_iv();
    let package = &demo.compiled.package;
    assert_eq!(package.schema_version, mantra_model::MODEL_PACKAGE_SCHEMA);
    assert!(package.scientific_model.random_effects.is_empty());
    let StructuralComponent::GenericOde {
        compartments,
        derivatives,
        reactions,
        state_units,
        ..
    } = component(&demo)
    else {
        panic!("one generic_ode component")
    };
    assert_eq!(compartments.len(), derivatives.len());
    assert_eq!(
        state_units.len(),
        compartments.len(),
        "every state carries a unit"
    );
    // The reduced IV demonstrator: 3 pools + liver, gut, kidney, rest + urine + metabolized.
    let names: Vec<&str> = compartments.iter().map(|c| c.0.as_str()).collect();
    for expected in [
        "A_demo_iv_arterial",
        "A_demo_iv_venous",
        "A_demo_iv_lung",
        "A_demo_iv_liver",
        "A_demo_iv_gut",
        "A_demo_iv_kidney",
        "A_demo_iv_rest",
        "A_demo_iv_urine",
        "A_demo_iv_metabolized",
    ] {
        assert!(names.contains(&expected), "{expected} in {names:?}");
    }
    assert_eq!(names.len(), 9);
    // Every derivative is written from the reactions (N v): the plan carries the proof.
    assert!(!reactions.is_empty());
    match &demo.compiled.plan.kernel {
        mantra_model::CompiledComponent::GenericOde(ode) => {
            assert!(ode.reactions.is_some(), "the plan verified the reactions");
        }
        _ => panic!("generic_ode plan"),
    }
    assert!(demo.compiled.plan.unit_report.unverified.is_empty());
    // A wrong implementation that wrote derivatives by hand would leave a state no reaction
    // touches: every state here is in some reaction's stoichiometry.
    for state in compartments {
        assert!(
            reactions
                .iter()
                .any(|r| r.stoichiometry.iter().any(|(s, _)| s == state)),
            "{} is touched by a reaction",
            state.0
        );
    }
}

#[test]
fn the_extension_carries_the_certificate_outside_the_semantic_hash() {
    let demo = common::demo_iv();
    let package = &demo.compiled.package;
    let extension = package.extensions.get("pbpk").expect("extensions.pbpk");
    assert_eq!(
        extension["schema_version"],
        "mantra.pbpk-certificate/v1alpha1"
    );
    assert_eq!(
        extension["certificate"]["destination_hash"],
        json!(package.semantic_hash().unwrap())
    );
    let mut stripped = package.clone();
    stripped.extensions.clear();
    assert_eq!(
        stripped.semantic_hash().unwrap(),
        package.semantic_hash().unwrap(),
        "the extension is outside the hash"
    );
    assert!(demo
        .compiled
        .certificate
        .entries
        .iter()
        .all(|e| matches!(e.class, mantra_interop::TranslationClass::Exact)));
    assert!(!demo.compiled.certificate.lossy_approved);
    let map = &demo.compiled.construct_map;
    assert!(map
        .constructs
        .iter()
        .any(|c| c.kind == "well_stirred_liver"));
    assert_eq!(map.endpoints.len(), demo.model.observations.len());
    assert_eq!(map.mass_ledger.len(), 1);
    assert!(map.mass_ledger[0]
        .sinks
        .iter()
        .any(|(_, label)| label == "urine"));
}

#[test]
fn compilation_is_deterministic() {
    let a = common::demo_oral();
    let b = common::demo_oral();
    assert_eq!(
        a.compiled.package.semantic_hash().unwrap(),
        b.compiled.package.semantic_hash().unwrap()
    );
    assert_eq!(
        serde_json::to_vec(&a.compiled.construct_map).unwrap(),
        serde_json::to_vec(&b.compiled.construct_map).unwrap()
    );
}

#[test]
fn ivive_scales_the_assay_to_the_liver() {
    let demo = common::demo_oral();
    // 60 uL/min/mg x 40 mg/g x 1800 g x 60 / 1e6 / 0.8 = 324 L/h, as a reference parameter under
    // allometry.
    let clint = parameter(&demo, "demo_oral_CLINT_REF");
    assert!((clint - 324.0).abs() < 1e-9, "{clint}");
    let construct = demo
        .compiled
        .construct_map
        .constructs
        .iter()
        .find(|c| c.construct == "demo_oral:hepatic_clearance")
        .unwrap();
    assert_eq!(construct.kind, "ivive:microsomes");
    assert_eq!(construct.inputs["liver_mass_g"], json!(1800.0));
    assert_eq!(
        construct.inputs["provenance"],
        json!("Illustrative human liver microsomal depletion assay.")
    );
    // A hepatocyte assay reads the hepatocellularity instead.
    let compound = edit(&demo.compounds[0], |c| {
        c["hepatic_clearance"]["assay"] =
            json!({"kind": "hepatocytes", "clearance": {"value": 10.0, "unit": "uL/min/10*6"}});
    });
    let compiled = compile(&demo.system, &demo.model, &[compound]).unwrap();
    let clint = compiled
        .package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "demo_oral_CLINT_REF")
        .unwrap()
        .value;
    // 10 x 120 x 1800 x 60 / 1e6 / 0.8 = 162 L/h.
    assert!((clint - 162.0).abs() < 1e-9, "{clint}");
}

#[test]
fn partition_methods_give_their_published_values() {
    let demo = common::demo_oral();
    // Poulin-Theil, liver: P = 100, fu = 0.2, fu_t = 1/(1 + 0.5 x 0.8/0.2) = 1/3.
    let liver = demo
        .system
        .organs
        .iter()
        .find(|o| o.id == "liver")
        .unwrap()
        .composition
        .as_ref()
        .unwrap();
    let plasma = demo.system.plasma.as_ref().unwrap();
    let p = 100.0;
    let term = |nl: f64, nph: f64, w: f64| p * (nl + 0.3 * nph) + (w + 0.7 * nph);
    let expected = term(
        liver.neutral_lipids,
        liver.neutral_phospholipids,
        liver.water,
    ) / term(
        plasma.neutral_lipids,
        plasma.neutral_phospholipids,
        plasma.water,
    ) * 0.2
        / (1.0 / 3.0);
    let kp = parameter(&demo, "demo_oral_KP_liver");
    assert!((kp - expected).abs() < 1e-12, "{kp} vs {expected}");
    // The adipose reads log D, not log P: with log D = log P the two agree, otherwise not.
    let same = edit(&demo.compounds[0], |c| {
        c["lipophilicity"]["log_d_74"] = json!(2.0)
    });
    let compiled = compile(&demo.system, &demo.model, &[same]).unwrap();
    let adipose_at_log_p = compiled
        .package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "demo_oral_KP_adipose")
        .unwrap()
        .value;
    assert!(adipose_at_log_p > parameter(&demo, "demo_oral_KP_adipose"));
    assert_eq!(
        demo.compiled
            .construct_map
            .constructs
            .iter()
            .find(|c| c.construct == "demo_oral:partition")
            .unwrap()
            .kind,
        "partition:poulin_theil_2002"
    );
    // Rodgers-Rowland for the strong base: Kp = Kpu fu, Kpu above the water alone.
    let ddi = common::demo_ddi();
    let inhibitor_model = edit(&ddi.model, |m| {
        m["id"] = json!("inhibitor_alone");
        m["compound"] = json!("demo_inhibitor");
        m.as_object_mut().unwrap().remove("interaction");
        m["observations"] = json!([{"id": "cp", "analyte": {"kind": "parent"}, "matrix": {"kind": "venous_plasma"}, "error": {"kind": "proportional", "sigma_prop": 0.1}}]);
        m["dosing"] = json!({"extravascular": true});
    });
    let compiled = compile(&ddi.system, &inhibitor_model, &[ddi.compounds[1].clone()]).unwrap();
    let kp_liver = compiled
        .package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "demo_inhibitor_KP_liver")
        .unwrap()
        .value;
    let construct = compiled
        .construct_map
        .constructs
        .iter()
        .find(|c| c.construct == "demo_inhibitor:partition")
        .unwrap();
    assert_eq!(construct.kind, "partition:rodgers_rowland_2005");
    let ka = construct.inputs["acidic_phospholipid_association_constant"]
        .as_f64()
        .unwrap();
    assert!(ka > 0.0);
    // By hand: pKa 8.5, log P 3, fu 0.1, BP 1.2, Hct 0.45; X_p = 1 + 10^1.1, X_iw = 1 + 10^1.5.
    let x_p = 1.0 + mantra_types::math::powf(10.0, 1.1);
    let x_iw = 1.0 + mantra_types::math::powf(10.0, 1.5);
    let p = 1000.0;
    let kpu = x_iw / x_p * 0.573
        + 0.161
        + ka * 4.56 * mantra_types::math::powf(10.0, 1.5) / x_p
        + (p * 0.0348 + (0.3 * p + 0.7) * 0.0252) / x_p;
    assert!(
        (kp_liver - kpu * 0.1).abs() < 1e-9,
        "{kp_liver} vs {}",
        kpu * 0.1
    );
    // The supplied basis `tissue_to_blood` is scaled by BP.
    let iv = common::demo_iv();
    let blood_basis = edit(&iv.compounds[0], |c| {
        c["blood_to_plasma_ratio"] = json!(2.0);
        c["partition"]["basis"] = json!("tissue_to_blood");
    });
    let compiled = compile(&iv.system, &iv.model, &[blood_basis]).unwrap();
    let kp = compiled
        .package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "demo_iv_KP_liver")
        .unwrap()
        .value;
    assert_eq!(kp, 5.0);
}

#[test]
fn allometry_writes_reference_parameters_and_a_body_weight_covariate() {
    let demo = common::demo_oral();
    let model = &demo.compiled.package.scientific_model;
    assert!(model.parameters.iter().any(|p| p.id.0 == "V_liver_REF"));
    assert!(model
        .individual_parameters
        .iter()
        .any(|p| p.id.0 == "V_liver"));
    assert!(model.parameters.iter().any(|p| p.id.0 == "BW"));
    assert_eq!(parameter(&demo, "BW_REF"), 70.0);
    // Without allometry the volumes are population parameters themselves.
    let iv = common::demo_iv();
    assert!(iv
        .compiled
        .package
        .scientific_model
        .parameters
        .iter()
        .any(|p| p.id.0 == "V_liver"));
    assert!(iv
        .compiled
        .package
        .scientific_model
        .individual_parameters
        .is_empty());
}

#[test]
fn refusals_are_by_name() {
    let iv = common::demo_iv();
    // A unit of the wrong dimension.
    let wrong_unit = edit(&iv.compounds[0], |c| {
        c["hepatic_clearance"]["clearance"] = json!({"value": 50.0, "unit": "mg/L"});
    });
    let message = refusal(&iv.system, &iv.model, &[wrong_unit]);
    assert!(message.contains("hepatic clearance"), "{message}");
    assert!(
        message.contains("mg/L") || message.contains("L/h"),
        "{message}"
    );
    // A permeability-limited organ with no PS.
    let perm_model = edit(&iv.model, |m| {
        m["tissues"] = json!({"rest": "permeability_limited"})
    });
    let message = refusal(&iv.system, &perm_model, &iv.compounds);
    assert!(
        message.contains("rest") && message.contains("permeability"),
        "{message}"
    );
    // A supplied partition missing an organ.
    let missing_kp = edit(&iv.compounds[0], |c| {
        c["partition"]["coefficients"]
            .as_object_mut()
            .unwrap()
            .remove("rest");
    });
    let message = refusal(&iv.system, &iv.model, &[missing_kp]);
    assert!(message.contains("`rest`"), "{message}");
    // A template that leaves the circulation open.
    let open_template = edit(&iv.model, |m| {
        m["template"] = json!({"kind": "organs", "include": ["liver", "gut", "kidney"]});
    });
    let message = refusal(&iv.system, &open_template, &iv.compounds);
    assert!(message.contains("rest"), "{message}");
    // Flows that do not close.
    let unbalanced = edit(&iv.system, |s| s["cardiac_output"]["value"] = json!(400.0));
    let message = refusal(&unbalanced, &iv.model, &iv.compounds);
    assert!(message.contains("cardiac output"), "{message}");
    // An observation of a matrix the model does not produce.
    let feces = edit(&iv.model, |m| {
        m["observations"].as_array_mut().unwrap().push(json!({"id": "feces", "analyte": {"kind": "parent"}, "matrix": {"kind": "feces"}, "error": {"kind": "additive", "sigma_add": 0.1}}));
    });
    let message = refusal(&iv.system, &feces, &iv.compounds);
    assert!(message.contains("feces"), "{message}");
    // A predicted partition without its inputs.
    let no_log_p = edit(&iv.compounds[0], |c| {
        c["partition"] = json!({"kind": "poulin_theil"})
    });
    let message = refusal(&iv.system, &iv.model, &[no_log_p]);
    assert!(message.contains("log P"), "{message}");
    // A compound the model does not describe.
    let other = edit(&iv.compounds[0], |c| c["id"] = json!("other"));
    let message = refusal(&iv.system, &iv.model, &[other]);
    assert!(
        message.contains("demo_iv") && message.contains("other"),
        "{message}"
    );
    // An interaction without the perpetrator among the compounds.
    let ddi = common::demo_ddi();
    let message = refusal(&ddi.system, &ddi.model, &ddi.compounds[..1]);
    assert!(message.contains("demo_inhibitor"), "{message}");
    // A metabolite in a permeability-limited organ without its own PS.
    let oral = common::demo_oral();
    let no_met_ps = edit(&oral.compounds[0], |c| {
        c["metabolites"][0]
            .as_object_mut()
            .unwrap()
            .remove("permeability");
    });
    let message = refusal(&oral.system, &oral.model, &[no_met_ps]);
    assert!(
        message.contains("demo_m1") && message.contains("muscle"),
        "{message}"
    );
    // An unknown field anywhere.
    let unknown: Result<PbpkCompound, _> = serde_json::from_value(edit(
        &serde_json::to_value(&iv.compounds[0]).unwrap(),
        |c| c["clearance_route"] = json!("hepatic"),
    ));
    assert!(unknown.is_err());
}

#[test]
fn the_ddi_model_declares_the_covariate_and_enzyme_state() {
    let ddi = common::demo_ddi();
    let model = &ddi.compiled.package.scientific_model;
    assert!(model
        .covariates
        .iter()
        .any(|c| c.id.0 == "inhibitor_liver_unbound"));
    let StructuralComponent::GenericOde {
        compartments,
        reactions,
        initial_state,
        ..
    } = component(&ddi)
    else {
        panic!("generic_ode")
    };
    assert!(compartments.iter().any(|c| c.0 == "E_cyp_demo"));
    let ids: Vec<&str> = reactions.iter().map(|r| r.id.0.as_str()).collect();
    for expected in [
        "cyp_demo_synthesis",
        "cyp_demo_degradation",
        "cyp_demo_inactivation_by_demo_inhibitor",
        "demo_oral_hepatic_to_demo_m1",
    ] {
        assert!(ids.contains(&expected), "{expected} in {ids:?}");
    }
    assert!(matches!(
        initial_state.get(&mantra_model::SemanticId("E_cyp_demo".into())),
        Some(mantra_model::InitialValueSource::Literal { value }) if *value == 1.0
    ));
    for id in [
        "demo_inhibitor_KI",
        "demo_inhibitor_KINACT",
        "demo_inhibitor_KIAPP",
        "demo_inhibitor_EMAX",
        "demo_inhibitor_EC50",
        "cyp_demo_KDEG",
    ] {
        assert!(model.parameters.iter().any(|p| p.id.0 == id), "{id}");
    }
}

#[test]
fn the_oral_model_compiles_transit_metabolite_and_two_space_muscle() {
    let oral = common::demo_oral();
    let StructuralComponent::GenericOde {
        compartments,
        reactions,
        ..
    } = component(&oral)
    else {
        panic!("generic_ode")
    };
    let names: Vec<&str> = compartments.iter().map(|c| c.0.as_str()).collect();
    for expected in [
        "A_demo_oral_stomach",
        "A_demo_oral_cat_1",
        "A_demo_oral_cat_7",
        "A_demo_oral_feces",
        "A_demo_oral_muscle_vas",
        "A_demo_oral_muscle_tis",
        "A_demo_m1_liver",
        "A_demo_m1_muscle_tis",
        "A_demo_m1_metabolized",
        "A_demo_oral_metabolized",
        "A_demo_oral_urine",
        "A_demo_m1_urine",
    ] {
        assert!(names.contains(&expected), "{expected}");
    }
    // The metabolite forms with the molar-mass ratio as its stoichiometry.
    let formation = reactions
        .iter()
        .find(|r| r.id.0 == "demo_oral_hepatic_to_demo_m1")
        .unwrap();
    let ratio = *formation
        .stoichiometry
        .get(&mantra_model::SemanticId("A_demo_m1_liver".into()))
        .unwrap();
    assert!((ratio - 366.0 / 350.0).abs() < 1e-12);
    assert!(reactions
        .iter()
        .any(|r| r.id.0 == "demo_oral_tubular_secretion"));
    assert!(reactions
        .iter()
        .any(|r| r.id.0 == "demo_oral_muscle_exchange"));
}
