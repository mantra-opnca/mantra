//! Every PBPK document refuses what it cannot mean, by name (issue #342): each case below is one
//! edit of a committed fixture and the words its refusal must carry. A validation that accepted
//! the edit, or refused it for another reason, fails its case.

mod common;

use mantra_pbpk::population::PbpkPopulation;
use mantra_pbpk::request::PbpkAnalysisRequest;
use mantra_pbpk::{compile, CredibilityPlan, PbpkCompound, PbpkModel, PbpkProtocol, PbpkSystem};
use serde_json::{json, Value};

type Edit = fn(&mut Value);

fn edited<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T, f: Edit) -> T {
    let mut v = serde_json::to_value(value).unwrap();
    f(&mut v);
    serde_json::from_value(v).unwrap_or_else(|e| panic!("the edited document still parses: {e}"))
}

/// Each edit of `base` is refused by `check` with its words.
fn refused<T: serde::Serialize + serde::de::DeserializeOwned>(
    base: &T,
    check: impl Fn(&T) -> Result<(), String>,
    cases: &[(&str, Edit)],
) {
    check(base).expect("the fixture itself is accepted");
    for (words, f) in cases {
        match check(&edited(base, *f)) {
            Ok(()) => panic!("accepted where `{words}` was expected"),
            Err(message) => assert!(message.contains(words), "`{words}` not in: {message}"),
        }
    }
}

fn push_copy(list: &mut Value, index: usize, f: impl FnOnce(&mut Value)) {
    let mut copy = list[index].clone();
    f(&mut copy);
    list.as_array_mut().unwrap().push(copy);
}

#[test]
fn a_system_refuses_a_physiology_that_cannot_circulate() {
    let system = common::system("adult_reduced.system.json");
    // The fixture's organs, in order: arterial, venous, lung, liver, gut, kidney, rest.
    refused(
        &system,
        |s: &PbpkSystem| s.validate().map_err(|e| e.to_string()),
        &[
            ("is not `mantra.pbpk-system/v1alpha1`", |s| {
                s["schema_version"] = json!("mantra.pbpk-system/v0")
            }),
            ("id is blank", |s| s["id"] = json!("  ")),
            ("provenance is blank", |s| s["provenance"] = json!(" ")),
            ("an organ id is blank", |s| s["organs"][6]["id"] = json!("")),
            ("must be ASCII letters", |s| {
                s["organs"][6]["id"] = json!("the-rest")
            }),
            ("organ id `rest` is declared twice", |s| {
                s["organs"][5]["id"] = json!("rest")
            }),
            ("(tissue) declares no blood_flow", |s| {
                s["organs"][6].as_object_mut().unwrap().remove("blood_flow");
            }),
            ("(lung) declares a blood_flow", |s| {
                s["organs"][2]["blood_flow"] = json!({"value": 390.0, "unit": "L/h"})
            }),
            (
                "exactly one organ of kind `lung` is required, found 2",
                |s| push_copy(&mut s["organs"], 2, |o| o["id"] = json!("lung_two")),
            ),
            ("at most one organ of kind `kidney`, found 2", |s| {
                push_copy(&mut s["organs"], 5, |o| o["id"] = json!("kidney_two"))
            }),
            ("drains into the liver, and no liver", |s| {
                s["organs"].as_array_mut().unwrap().remove(3);
            }),
            ("at least one perfused organ besides the blood pools", |s| {
                s["organs"].as_array_mut().unwrap().truncate(3)
            }),
            ("exceeds the total water", |s| {
                s["organs"][6]["composition"]["extracellular_water"] = json!(0.5)
            }),
            ("albumin_ratio: -0.1 is not a nonnegative number", |s| {
                s["organs"][6]["composition"]["albumin_ratio"] = json!(-0.1)
            }),
            (
                "glomerular_filtration_rate: -120 mL/min is not positive",
                |s| s["glomerular_filtration_rate"]["value"] = json!(-120.0),
            ),
            ("acidic_phospholipids: -0.5 mg/g is negative", |s| {
                s["blood_cells"]["acidic_phospholipids"]["value"] = json!(-0.5)
            }),
            ("the cardiac output is 400", |s| {
                s["cardiac_output"]["value"] = json!(400.0)
            }),
        ],
    );
}

#[test]
fn a_compound_refuses_properties_that_contradict_each_other() {
    let check = |c: &PbpkCompound| c.validate().map_err(|e| e.to_string());
    refused(
        &common::compound("demo_oral.compound.json"),
        check,
        &[
            ("is not `mantra.pbpk-compound/v1alpha1`", |c| {
                c["schema_version"] = json!("mantra.pbpk-compound/v0")
            }),
            ("compound: id is blank", |c| c["id"] = json!("")),
            ("id `demo-oral` must be ASCII letters", |c| {
                c["id"] = json!("demo-oral")
            }),
            ("provenance is blank", |c| c["provenance"] = json!("")),
            ("metabolite id `demo_oral` is not distinct", |c| {
                c["metabolites"][0]["id"] = json!("demo_oral")
            }),
            ("a metabolite declares no enzyme turnover", |c| {
                c["metabolites"][0]["enzyme"] = c["enzyme"].clone()
            }),
            ("fractions formed sum to 1.2, above one", |c| {
                push_copy(&mut c["metabolites"], 0, |m| m["id"] = json!("demo_m2"))
            }),
            (
                "formed by the hepatic clearance, and none is declared",
                |c| {
                    c.as_object_mut().unwrap().remove("hepatic_clearance");
                },
            ),
            ("blood_to_plasma_ratio: 0 is not positive", |c| {
                c["blood_to_plasma_ratio"] = json!(0.0)
            }),
            ("a neutral compound declares no pKa", |c| {
                c["ionization"]["class"] = json!("neutral")
            }),
            ("needs a pKa", |c| {
                c["ionization"].as_object_mut().unwrap().remove("pka");
            }),
            ("a strong_base has pKa of 7 or above, found 6", |c| {
                c["ionization"]["class"] = json!("strong_base")
            }),
            ("a weak_base has pKa below 7, found 8", |c| {
                c["ionization"]["pka"] = json!(8.0)
            }),
            ("the Poulin-Theil predictor reads log P", |c| {
                c.as_object_mut().unwrap().remove("lipophilicity");
            }),
            ("in-vitro clearance: provenance is blank", |c| {
                c["hepatic_clearance"]["provenance"] = json!(" ")
            }),
            ("declares neither filtration nor secretion", |c| {
                c["renal_clearance"] = json!({"glomerular_filtration": false})
            }),
            ("fraction_absorbed is refused with a transit chain", |c| {
                c["absorption"]["fraction_absorbed"] = json!(0.9)
            }),
            ("absorption transit: at least one segment", |c| {
                c["absorption"]["transit"]["segments"] = json!(0)
            }),
            ("a single depot needs fraction_absorbed", |c| {
                c["absorption"].as_object_mut().unwrap().remove("transit");
            }),
        ],
    );
    refused(
        &common::compound("demo_iv.compound.json"),
        check,
        &[
            ("partition: no coefficient supplied", |c| {
                c["partition"]["coefficients"] = json!({})
            }),
            (
                "partition coefficient of `liver`: -2.5 is not positive",
                |c| c["partition"]["coefficients"]["liver"] = json!(-2.5),
            ),
        ],
    );
    refused(
        &common::compound("demo_inhibitor.compound.json"),
        check,
        &[
            ("the ionization class and pKa; declare both", |c| {
                c.as_object_mut().unwrap().remove("ionization");
            }),
            ("perpetrator declares no mechanism", |c| {
                c["perpetrator"] = json!({})
            }),
            ("induction emax: -1 is not a nonnegative number", |c| {
                c["perpetrator"]["induction"]["emax"] = json!(-1.0)
            }),
        ],
    );
}

#[test]
fn a_protocol_refuses_a_schedule_that_cannot_be_given_or_read() {
    let check = |p: &PbpkProtocol| p.validate().map_err(|e| e.to_string());
    refused(
        &common::protocol("demo_iv.protocol.json"),
        check,
        &[
            ("is not `mantra.pbpk-protocol/v1alpha1`", |p| {
                p["schema_version"] = json!("mantra.pbpk-protocol/v0")
            }),
            ("context_of_use.question is blank", |p| {
                p["context_of_use"]["question"] = json!("")
            }),
            ("at least one arm", |p| p["arms"] = json!([])),
            ("arm `bolus` is declared twice", |p| {
                p["arms"][1]["id"] = json!("bolus")
            }),
            ("at least one sampling schedule", |p| {
                p["arms"][0]["sampling"] = json!([])
            }),
            ("sampling of `cp` has no times", |p| {
                p["arms"][0]["sampling"][0]["times"] = json!([])
            }),
            ("sampling times of `cp` are not strictly increasing", |p| {
                p["arms"][0]["sampling"][0]["times"] = json!([1.0, 1.0])
            }),
            ("exposure metric `cmax` is declared twice", |p| {
                p["exposure_metrics"][0]["id"] = json!("cmax")
            }),
            ("has a window that is not an increasing", |p| {
                p["exposure_metrics"][0]["window"] = json!({"start": 24.0, "end": 0.0})
            }),
            ("exposure ratio `auc_ratio` is declared twice", |p| {
                p["exposure_ratios"][1]["id"] = json!("auc_ratio")
            }),
            ("names metric `auc_0_12`, which is not declared", |p| {
                p["exposure_ratios"][0]["metric"] = json!("auc_0_12")
            }),
            ("compares arm `bolus` with itself", |p| {
                p["exposure_ratios"][0]["arm"] = json!("bolus")
            }),
            ("amount 0 is not a positive dose", |p| {
                p["arms"][0]["regimens"][0]["amount"] = json!(0.0)
            }),
            ("at least one dose", |p| {
                p["arms"][0]["regimens"][0]["doses"] = json!(0)
            }),
            ("3 doses need an interval", |p| {
                p["arms"][0]["regimens"][0]["doses"] = json!(3)
            }),
            ("interval -1 is not positive", |p| {
                p["arms"][0]["regimens"][0]["interval"] = json!(-1.0)
            }),
            ("duration 0 is not positive", |p| {
                p["arms"][1]["regimens"][0]["duration"] = json!(0.0)
            }),
            ("duration 1 exceeds the dosing interval", |p| {
                p["arms"][1]["regimens"][0]["interval"] = json!(0.5)
            }),
        ],
    );
    refused(
        &common::protocol("demo_ddi.protocol.json"),
        check,
        &[
            ("the perpetrator has no regimen", |p| {
                p["arms"][1]["perpetrator"]["regimens"] = json!([])
            }),
            ("perpetrator series_step 0 is not positive", |p| {
                p["arms"][1]["perpetrator"]["series_step"] = json!(0.0)
            }),
        ],
    );
    // Against a model: the perpetrator an arm doses is the one the model's interaction names.
    let ddi = common::model("demo_ddi.model.json");
    let against = |model: PbpkModel| {
        move |p: &PbpkProtocol| p.validate_against(&model).map_err(|e| e.to_string())
    };
    refused(
        &common::protocol("demo_ddi.protocol.json"),
        against(ddi.clone()),
        &[
            ("declares an interaction with `demo_inhibitor`", |p| {
                p["arms"][1]["perpetrator"]["compound"] = json!("another")
            }),
            ("is of observation `c_brain`, which model", |p| {
                p["exposure_metrics"][0]["observation"] = json!("c_brain")
            }),
        ],
    );
    let no_interaction = edited(&ddi, |m| {
        m.as_object_mut().unwrap().remove("interaction");
    });
    let error = common::protocol("demo_ddi.protocol.json")
        .validate_against(&no_interaction)
        .unwrap_err()
        .to_string();
    assert!(error.contains("no interaction"), "{error}");
}

#[test]
fn a_model_refuses_what_it_cannot_observe_or_dose() {
    refused(
        &common::model("demo_iv.model.json"),
        |m: &PbpkModel| m.validate().map_err(|e| e.to_string()),
        &[
            ("is not `mantra.pbpk-model/v1alpha1`", |m| {
                m["schema_version"] = json!("mantra.pbpk-model/v0")
            }),
            ("dosing accepts no route", |m| m["dosing"] = json!({})),
            ("at least one observation", |m| {
                m["observations"] = json!([])
            }),
            ("observation id `cp` is declared twice", |m| {
                m["observations"][1]["id"] = json!("cp")
            }),
            ("sigma_prop: 0 is not positive", |m| {
                m["observations"][0]["error"] =
                    json!({"kind": "combined", "sigma_add": 0.1, "sigma_prop": 0.0})
            }),
            ("sigma_add: -1 is not positive", |m| {
                m["observations"][0]["error"] =
                    json!({"kind": "combined", "sigma_add": -1.0, "sigma_prop": 0.1})
            }),
            ("template includes no organ", |m| {
                m["template"] = json!({"kind": "organs", "include": []})
            }),
        ],
    );
}

#[test]
fn the_compiler_refuses_a_model_its_system_or_compound_cannot_carry() {
    let iv = common::demo_iv();
    let refusal = |system: &PbpkSystem, model: &PbpkModel, compounds: &[PbpkCompound]| match compile(
        system, model, compounds,
    ) {
        Ok(_) => panic!("compiled where a refusal was expected"),
        Err(e) => e.to_string(),
    };
    let model = |f: Edit| edited(&iv.model, f);
    let message = refusal(
        &iv.system,
        &model(|m| m["system"] = json!("other")),
        &iv.compounds,
    );
    assert!(
        message.contains("is built on system `other`, not on `adult_reduced`"),
        "{message}"
    );
    let message = refusal(
        &iv.system,
        &model(|m| m["tissues"] = json!({"brain": "permeability_limited"})),
        &iv.compounds,
    );
    assert!(
        message.contains("tissues names organ `brain`, which the template does not hold"),
        "{message}"
    );
    let message = refusal(
        &iv.system,
        &model(|m| m["tissues"] = json!({"liver": "permeability_limited"})),
        &iv.compounds,
    );
    assert!(
        message.contains("organ `liver` (liver) is declared permeability-limited"),
        "{message}"
    );
    let message = refusal(
        &iv.system,
        &model(|m| m["dosing"] = json!({"intravenous": true, "extravascular": true})),
        &iv.compounds,
    );
    assert!(
        message.contains("accepts extravascular doses") && message.contains("absorption"),
        "{message}"
    );
    let message = refusal(
        &iv.system,
        &model(|m| m["observations"][2]["matrix"]["organ"] = json!("brain")),
        &iv.compounds,
    );
    assert!(message.contains("`brain`"), "{message}");
    let no_gfr = edited(&iv.system, |s| {
        s.as_object_mut()
            .unwrap()
            .remove("glomerular_filtration_rate");
    });
    let message = refusal(&no_gfr, &iv.model, &iv.compounds);
    assert!(
        message.contains("declares no glomerular_filtration_rate"),
        "{message}"
    );
    let ddi = common::demo_ddi();
    let other_enzyme = edited(&ddi.model, |m| {
        m["interaction"]["enzyme"] = json!("cyp_other")
    });
    let message = refusal(&ddi.system, &other_enzyme, &ddi.compounds);
    assert!(
        message.contains("the interaction names enzyme `cyp_other`"),
        "{message}"
    );
}

/// The inhibitor alone on the reduced system, its ionization as given.
fn inhibitor_alone(f: Edit, system: Edit) -> Result<(mantra_pbpk::Compiled, PbpkSystem), String> {
    let ddi = common::demo_ddi();
    let model = edited(&ddi.model, |m| {
        m["id"] = json!("inhibitor_alone");
        m["compound"] = json!("demo_inhibitor");
        m.as_object_mut().unwrap().remove("interaction");
        m["observations"] = json!([{"id": "cp", "analyte": {"kind": "parent"},
            "matrix": {"kind": "venous_plasma"},
            "error": {"kind": "proportional", "sigma_prop": 0.1}}]);
        m["dosing"] = json!({"extravascular": true});
    });
    let system = edited(&ddi.system, system);
    let compound = edited(&ddi.compounds[1], f);
    compile(&system, &model, &[compound])
        .map(|c| (c, system))
        .map_err(|e| e.to_string())
}

fn kp_liver(compiled: &mantra_pbpk::Compiled) -> f64 {
    compiled
        .package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "demo_inhibitor_KP_liver")
        .unwrap()
        .value
}

#[test]
fn rodgers_rowland_for_acids_weak_bases_and_neutrals_gives_its_published_value() {
    // Rodgers and Rowland (2006), by hand on the fixture's liver and plasma: log P 3, fu 0.1.
    let pow10 = |x: f64| mantra_types::math::powf(10.0, x);
    let p = 1000.0;
    let lipid = |nl: f64, np: f64| p * nl + (0.3 * p + 0.7) * np;
    let by_hand = |ion_iw: f64, ion_p: f64, protein_ratio: f64| {
        let ka_pr = 1.0 / 0.1 - 1.0 - lipid(0.0035, 0.00225) / ion_p;
        let kpu =
            0.161 + ion_iw / ion_p * 0.573 + lipid(0.0348, 0.0252) / ion_p + ka_pr * protein_ratio;
        kpu * 0.1
    };
    let cases: [(Edit, f64); 3] = [
        (
            |c| c["ionization"] = json!({"class": "acid", "pka": 4.0}),
            by_hand(1.0 + pow10(3.0), 1.0 + pow10(3.4), 0.086),
        ),
        (
            |c| c["ionization"] = json!({"class": "weak_base", "pka": 6.0}),
            by_hand(1.0 + pow10(-1.0), 1.0 + pow10(-1.4), 0.086),
        ),
        (
            |c| c["ionization"] = json!({"class": "neutral"}),
            by_hand(1.0, 1.0, 0.161),
        ),
    ];
    let mut seen = Vec::new();
    for (f, expected) in cases {
        let (compiled, _) = inhibitor_alone(f, |_| {}).unwrap();
        let kp = kp_liver(&compiled);
        assert!(
            (kp - expected).abs() < 1e-9 * expected,
            "{kp} vs {expected}"
        );
        let construct = compiled
            .construct_map
            .constructs
            .iter()
            .find(|c| c.construct == "demo_inhibitor:partition")
            .unwrap();
        assert_eq!(construct.kind, "partition:rodgers_rowland_2006");
        assert!(construct.inputs["plasma_protein_association_term"]
            .as_f64()
            .is_some_and(|k| k > 0.0));
        seen.push(kp);
    }
    // The ionized fractions matter: the three classes do not share a coefficient.
    assert!(seen[0] != seen[1] && seen[1] != seen[2] && seen[0] != seen[2]);
}

#[test]
fn a_partition_method_refuses_a_compound_or_system_outside_its_reach() {
    let refusal = |f: Edit, system: Edit| match inhibitor_alone(f, system) {
        Ok(_) => panic!("compiled where a refusal was expected"),
        Err(message) => message,
    };
    // A blood-to-plasma ratio below what the cells' water and lipids hold.
    let message = refusal(|c| c["blood_to_plasma_ratio"] = json!(0.56), |_| {});
    assert!(
        message.contains("non-positive acidic phospholipid association constant"),
        "{message}"
    );
    // A neutral compound whose plasma lipids alone exceed its binding.
    let message = refusal(
        |c| {
            c["ionization"] = json!({"class": "neutral"});
            c["lipophilicity"]["log_p"] = json!(5.0);
        },
        |_| {},
    );
    assert!(
        message.contains("negative plasma protein binding term"),
        "{message}"
    );
    let message = refusal(
        |_| {},
        |s| {
            s.as_object_mut().unwrap().remove("blood_cells");
        },
    );
    assert!(
        message.contains("reads the blood cells' composition"),
        "{message}"
    );
    let message = refusal(
        |_| {},
        |s| {
            s.as_object_mut().unwrap().remove("plasma");
        },
    );
    assert!(
        message.contains("reads the plasma composition"),
        "{message}"
    );
    let message = refusal(
        |_| {},
        |s| {
            s["organs"][3]["composition"]
                .as_object_mut()
                .unwrap()
                .remove("extracellular_water");
        },
    );
    assert!(
        message.contains("reads extracellular water of organ `liver`"),
        "{message}"
    );
    let message = refusal(
        |c| c["ionization"] = json!({"class": "acid", "pka": 4.0}),
        |s| {
            s["organs"][3]["composition"]
                .as_object_mut()
                .unwrap()
                .remove("albumin_ratio");
        },
    );
    assert!(message.contains("`liver`"), "{message}");
    // Poulin-Theil reads each organ's composition and the plasma's.
    let oral = common::demo_oral();
    let no_plasma = edited(&oral.system, |s| {
        s.as_object_mut().unwrap().remove("plasma");
    });
    let message = compile(&no_plasma, &oral.model, &oral.compounds)
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("reads the plasma composition"),
        "{message}"
    );
    let no_log_d = edited(&oral.compounds[0], |c| {
        c["lipophilicity"]
            .as_object_mut()
            .unwrap()
            .remove("log_d_74");
    });
    let message = compile(&oral.system, &oral.model, &[no_log_d])
        .unwrap_err()
        .to_string();
    assert!(message.contains("reads log D at pH 7.4"), "{message}");
}

#[test]
fn a_population_a_request_and_a_plan_refuse_their_own_contradictions() {
    refused(
        &common::read::<PbpkPopulation>("demo.population.json"),
        |p: &PbpkPopulation| p.validate().map_err(|e| e.to_string()),
        &[
            ("is not `mantra.pbpk-population/v1alpha1`", |p| {
                p["schema_version"] = json!("mantra.pbpk-population/v0")
            }),
            ("provenance is blank", |p| p["provenance"] = json!("")),
            ("size is zero", |p| p["size"] = json!(0)),
            ("no parameter varies", |p| p["variation"] = json!([])),
            ("`BW` varies twice", |p| {
                p["variation"][1]["parameter"] = json!("BW")
            }),
            ("bounds [120, 40] of `BW`", |p| {
                p["variation"][0]["lower"] = json!(120.0);
                p["variation"][0]["upper"] = json!(40.0);
            }),
            ("cv 0 of `BW` is not positive", |p| {
                p["variation"][0]["measure"]["cv"] = json!(0.0)
            }),
            (
                "log-normal of `BW` needs a positive median and sd_log",
                |p| {
                    p["variation"][0]["measure"] =
                        json!({"kind": "log_normal", "median": -70.0, "sd_log": 0.2})
                },
            ),
            ("constraint `clearance_per_weight` is declared twice", |p| {
                push_copy(&mut p["constraints"], 0, |_| {})
            }),
            ("constraint `clearance_per_weight` has no bound", |p| {
                let c = p["constraints"][0].as_object_mut().unwrap();
                c.remove("lower");
                c.remove("upper");
            }),
            ("rule `cp_24h_detectable` is declared twice", |p| {
                push_copy(&mut p["plausibility"], 0, |_| {})
            }),
            ("rule `cp_24h_detectable` has no bound", |p| {
                let c = p["plausibility"][0].as_object_mut().unwrap();
                c.remove("lower");
                c.remove("upper");
            }),
        ],
    );
    refused(
        &common::read::<PbpkAnalysisRequest>("demo.analysis-request.json"),
        |r: &PbpkAnalysisRequest| r.validate().map_err(|e| e.to_string()),
        &[
            ("is not `mantra.pbpk-analysis-request/v1alpha1`", |r| {
                r["schema_version"] = json!("mantra.pbpk-analysis-request/v0")
            }),
            ("no parameter is estimated", |r| r["estimated"] = json!([])),
            ("`demo_iv_CLINT` is estimated twice", |r| {
                r["estimated"] = json!(["demo_iv_CLINT", "demo_iv_CLINT"])
            }),
            ("optimizer is blank", |r| r["optimizer"] = json!(" ")),
            ("max_iterations is zero", |r| r["max_iterations"] = json!(0)),
        ],
    );
    refused(
        &common::read::<CredibilityPlan>("demo.credibility-plan.json"),
        |p: &CredibilityPlan| p.validate().map_err(|e| e.to_string()),
        &[
            ("is not `mantra.pbpk-credibility-plan/v1alpha1`", |p| {
                p["schema_version"] = json!("mantra.pbpk-credibility-plan/v0")
            }),
            ("context_of_use.question is blank", |p| {
                p["context_of_use"]["question"] = json!("")
            }),
            ("applicability is blank", |p| p["applicability"] = json!("")),
            ("no verification activity", |p| {
                p["verification"] = json!([])
            }),
            ("activity `flows_close` is declared twice", |p| {
                p["verification"][1]["id"] = json!("flows_close")
            }),
            ("`mass_conserved` tolerance 0 is not positive", |p| {
                p["verification"][3]["tolerance"] = json!(0.0)
            }),
            ("`mass_conserved` step 0 is not positive", |p| {
                p["verification"][3]["step"] = json!(0.0)
            }),
            ("needs at least two positive thread counts", |p| {
                p["verification"][4]["threads"] = json!([1])
            }),
            ("activity `auc_within_twofold` is declared twice", |p| {
                p["validation"][1]["id"] = json!("auc_within_twofold")
            }),
            ("`auc_within_twofold` observed -5 is not positive", |p| {
                p["validation"][0]["observed"] = json!(-5.0)
            }),
            ("`plasma_within_twofold` has no observed point", |p| {
                p["validation"][1]["observed"] = json!([])
            }),
            ("positive finite value at a finite time", |p| {
                p["validation"][1]["observed"][0]["value"] = json!(-1.4)
            }),
            ("`plasma_within_twofold` fold 1 is not above one", |p| {
                p["validation"][1]["fold"] = json!(1.0)
            }),
            ("fraction_required 2", |p| {
                p["validation"][1]["fraction_required"] = json!(2.0)
            }),
        ],
    );
}
