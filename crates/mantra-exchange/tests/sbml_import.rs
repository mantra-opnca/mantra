//! SBML import (issue #329, slice 3): documents written here against closed forms, simulated by the
//! engine from the imported package; each refusal by name; the certificate's entries.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::simulate_subject;
use mantra_exchange::{import_sbml, SbmlImportRequest};
use mantra_interop::TranslationClass;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math::exp;
use serde_json::{json, Value};

const L3V2: &str = "http://www.sbml.org/sbml/level3/version2/core";
const MATHML: &str = "http://www.w3.org/1998/Math/MathML";

fn document(body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="{L3V2}" level="3" version="2">
  <model id="m" timeUnits="hour" substanceUnits="mole">
    <listOfUnitDefinitions>
      <unitDefinition id="hour"><listOfUnits>
        <unit kind="second" exponent="1" scale="0" multiplier="3600"/>
      </listOfUnits></unitDefinition>
      <unitDefinition id="per_hour"><listOfUnits>
        <unit kind="second" exponent="-1" scale="0" multiplier="3600"/>
      </listOfUnits></unitDefinition>
    </listOfUnitDefinitions>
    {body}
  </model>
</sbml>"#
    )
}

fn math(content: &str) -> String {
    format!(r#"<math xmlns="{MATHML}">{content}</math>"#)
}

fn request(observe: &[&str]) -> SbmlImportRequest {
    SbmlImportRequest {
        observe: observe.iter().map(|s| s.to_string()).collect(),
        ..SbmlImportRequest::default()
    }
}

fn plan(package: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap_or_else(|e| panic!("{e}\n{package:#}"))
        .package
        .compile()
        .unwrap_or_else(|e| panic!("{e}\n{package:#}"))
}

/// The endpoint `endpoint`'s predictions at `times` (h).
fn predicted(plan: &ExecutableModelPlan, endpoint: &str, times: &[f64]) -> Vec<f64> {
    let records: Vec<Value> = times
        .iter()
        .enumerate()
        .map(|(row, t)| {
            json!({"subject": "s", "time": t, "order": 0, "source_row": row,
                   "kind": "observation", "endpoint": endpoint, "value": 1.0})
        })
        .collect();
    let events = json!({"schema_version": "mantra.events/v1alpha5",
                        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                        "records": records});
    let document = load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    simulate_subject(
        plan,
        &population.subjects[0],
        &[],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|p| p.prediction)
    .collect()
}

fn reversible() -> String {
    document(&format!(
        r#"<listOfCompartments>
      <compartment id="V" size="2" units="litre" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="V" initialConcentration="5" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="V" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="kf" value="0.7" units="per_hour" constant="true"/>
      <parameter id="kr" value="0.3" units="per_hour" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="conversion" reversible="true">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw>{}</kineticLaw>
      </reaction>
    </listOfReactions>"#,
        math("<apply><times/><ci>V</ci><apply><minus/><apply><times/><ci>kf</ci><ci>A</ci></apply><apply><times/><ci>kr</ci><ci>B</ci></apply></apply></apply>")
    ))
}

#[test]
fn a_reversible_reaction_in_concentration_is_its_closed_form() {
    let imported = import_sbml(
        &reversible(),
        &request(&["B", "A", "amount(B)", "concentration(B)"]),
    )
    .unwrap();
    assert_eq!(imported.level_version, (3, 2));
    assert!(
        imported.certificate.accepted(),
        "{:?}",
        imported.certificate
    );
    let plan = plan(&imported.package);
    let times = [0.0, 0.5, 1.0, 3.0, 8.0];
    let b = predicted(&plan, "B", &times);
    let a = predicted(&plan, "A", &times);
    let (kf, kr, a0) = (0.7, 0.3, 5.0);
    for (i, t) in times.iter().enumerate() {
        let b_closed = a0 * kf / (kf + kr) * (1.0 - exp(-(kf + kr) * t));
        assert!(
            (b[i] - b_closed).abs() < 1e-6,
            "B at {t}: {} vs {b_closed}",
            b[i]
        );
        assert!((a[i] + b[i] - a0).abs() < 1e-6, "A + B at {t}");
    }
    // A species read as an amount is its concentration times the size (2); read as a
    // concentration it is what SBML math reads.
    let amount = predicted(&plan, "B_amount", &times);
    let concentration = predicted(&plan, "B_concentration", &times);
    for i in 0..times.len() {
        assert!((amount[i] - 2.0 * b[i]).abs() < 1e-9, "amount(B) at {i}");
        assert_eq!(
            concentration[i].to_bits(),
            b[i].to_bits(),
            "concentration(B)"
        );
    }
    let refused = import_sbml(&reversible(), &request(&["amount(kf)"])).unwrap_err();
    assert!(refused.contains("`kf` is not a species"), "{refused}");
    // A species reference's id reads its constant stoichiometry: `kf * sA * A` with sA = 1 is
    // the same model.
    let with_reference = reversible()
        .replace(
            r#"<speciesReference species="A""#,
            r#"<speciesReference id="sA" species="A""#,
        )
        .replace("<ci>kf</ci><ci>A</ci>", "<ci>kf</ci><ci>sA</ci><ci>A</ci>");
    let referenced = import_sbml(&with_reference, &request(&["B"])).unwrap();
    let b_referenced = predicted(&self::plan(&referenced.package), "B", &times);
    for (i, value) in b_referenced.iter().enumerate() {
        assert!((value - b[i]).abs() < 1e-12, "B with sA at {i}");
    }
    // An observed parameter keeps its id: the output and endpoint are renamed.
    let observed = import_sbml(&reversible(), &request(&["kf"])).unwrap();
    assert_eq!(
        observed.package["scientific_model"]["endpoints"][0]["id"],
        "kf_observed"
    );
    let _ = self::plan(&observed.package);
    // The reaction is declared, the derivatives proved, and A + B is a conserved moiety.
    let component = &imported.package["scientific_model"]["components"][0];
    assert_eq!(component["reactions"][0]["id"], "conversion");
    assert_eq!(
        component["reactions"][0]["stoichiometry"],
        json!({"A": -1.0, "B": 1.0})
    );
    let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel else {
        panic!("not a generic_ode plan")
    };
    let reactions = ode.reactions.as_ref().expect("declared reactions");
    let moieties = reactions
        .conserved
        .as_ref()
        .expect("conservation determined");
    assert_eq!(moieties.len(), 1);
    // Units mapped to UCUM; the time unit from the model's own.
    let kf_parameter = imported.package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "kf")
        .unwrap()
        .clone();
    assert_eq!(kf_parameter["unit"]["symbol"], "h-1");
    // Byte determinism.
    let again = import_sbml(
        &reversible(),
        &request(&["B", "A", "amount(B)", "concentration(B)"]),
    )
    .unwrap();
    assert_eq!(
        serde_json::to_vec(&again.package).unwrap(),
        serde_json::to_vec(&imported.package).unwrap()
    );
    assert!(imported.declared.iter().any(|d| d.contains("SD_B")));
}

#[test]
fn functions_local_parameters_rules_and_a_piecewise_input_are_their_closed_forms() {
    let body = format!(
        r#"<listOfFunctionDefinitions>
      <functionDefinition id="first_order">{lambda}</functionDefinition>
    </listOfFunctionDefinitions>
    <listOfCompartments>
      <compartment id="cell" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="cell" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="P" value="3" constant="false"/>
      <parameter id="kp" value="0.4" units="per_hour" constant="true"/>
      <parameter id="twice_P" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="P">{rate_rule}</rateRule>
      <assignmentRule variable="twice_P">{assignment}</assignmentRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="input" reversible="false">
        <listOfProducts><speciesReference species="S" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw>{input}</kineticLaw>
      </reaction>
      <reaction id="loss" reversible="false">
        <listOfReactants><speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw>{loss}<listOfLocalParameters><localParameter id="k" value="0.5"/></listOfLocalParameters></kineticLaw>
      </reaction>
    </listOfReactions>"#,
        lambda = math("<lambda><bvar><ci>x</ci></bvar><bvar><ci>y</ci></bvar><apply><times/><ci>x</ci><ci>y</ci></apply></lambda>"),
        rate_rule = math("<apply><minus/><apply><times/><ci>kp</ci><ci>P</ci></apply></apply>"),
        assignment = math("<apply><times/><cn type=\"integer\">2</cn><ci>P</ci></apply>"),
        input = math("<piecewise><piece><cn>1</cn><apply><lt/><csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/time\">t</csymbol><cn>2</cn></apply></piece><otherwise><cn>0</cn></otherwise></piecewise>"),
        loss = math("<apply><ci>first_order</ci><ci>k</ci><ci>S</ci></apply>"),
    );
    // `P`, `twice_P`, `cell` and the local `k` carry no unit: a lossy entry the request accepts.
    let refused = import_sbml(&document(&body), &request(&["S", "twice_P"])).unwrap_err();
    assert!(
        refused.contains("--allow-lossy") && refused.contains("4 declarations"),
        "{refused}"
    );
    let mut lossy = request(&["S", "twice_P"]);
    lossy.allow_lossy = true;
    let imported = import_sbml(&document(&body), &lossy).unwrap();
    let entries = &imported.certificate.entries;
    assert!(entries
        .iter()
        .any(|e| e.construct == "rate rule P" && e.class == TranslationClass::EquivalentRewrite));
    let parameters = imported.package["scientific_model"]["parameters"]
        .as_array()
        .unwrap();
    assert!(parameters
        .iter()
        .any(|p| p["id"] == "loss_k" && p["value"] == 0.5));
    let plan = plan(&imported.package);
    let times = [0.5, 1.5, 2.5, 4.0];
    let s = predicted(&plan, "S", &times);
    let twice = predicted(&plan, "twice_P", &times);
    let k = 0.5_f64;
    for (i, t) in times.iter().enumerate() {
        let s_closed = if *t <= 2.0 {
            (1.0 - exp(-k * t)) / k
        } else {
            (1.0 - exp(-k * 2.0)) / k * exp(-k * (t - 2.0))
        };
        assert!(
            (s[i] - s_closed).abs() < 1e-5,
            "S at {t}: {} vs {s_closed}",
            s[i]
        );
        let p_closed = 2.0 * 3.0 * exp(-0.4 * t);
        assert!((twice[i] - p_closed).abs() < 1e-6, "2P at {t}");
    }
}

#[test]
fn every_construct_outside_the_subset_is_refused_by_name() {
    let base = reversible();
    let cases: Vec<(String, &str)> = vec![
        (
            base.replace(
                "</listOfReactions>",
                &format!(r#"</listOfReactions><listOfEvents><event id="e"><trigger>{}</trigger></event></listOfEvents>"#, math("<true/>")),
            ),
            "events are not read",
        ),
        (
            base.replace(
                "</listOfParameters>",
                &format!(r#"</listOfParameters><listOfRules><algebraicRule>{}</algebraicRule></listOfRules>"#, math("<ci>kf</ci>")),
            ),
            "algebraic rule",
        ),
        (base.replace(r#"reversible="true""#, r#"reversible="true" fast="true""#), "is fast"),
        (
            base.replace("<ci>kf</ci><ci>A</ci>", "<ci>kf</ci><ci>conversion</ci>"),
            "math reads reaction `conversion`'s rate",
        ),
        (
            base.replacen("<model ", r#"<model conversionFactor="A" "#, 1),
            "the conversion factor `A` is not a constant parameter",
        ),
        (
            base.replace(r#"units="litre" constant="true"/>"#, r#"units="litre" constant="false"/>"#)
                .replace(
                    "</listOfParameters>",
                    &format!(r#"</listOfParameters><listOfRules><rateRule variable="V">{}</rateRule></listOfRules>"#, math("<cn>1</cn>")),
                ),
            "changes size",
        ),
        (
            base.replace("<ci>kf</ci><ci>A</ci>", r#"<ci>kf</ci><apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/delay">d</csymbol><ci>A</ci><cn>1</cn></apply>"#),
            "delay",
        ),
        (
            base.replace("<ci>kf</ci><ci>A</ci>", "<ci>kf</ci><piecewise><piece><ci>A</ci><apply><gt/><ci>A</ci><cn>1</cn></apply></piece><otherwise><cn>0</cn></otherwise></piecewise>"),
            "reads a species or other state",
        ),
        (
            base.replace("<ci>kf</ci><ci>A</ci>", "<ci>kf</ci><apply><floor/><ci>A</ci></apply>"),
            "<floor>",
        ),
        (
            base.replace(r#"level="3" version="2""#, r#"level="3" version="2" xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1" comp:required="true""#),
            "requires the SBML package",
        ),
        (base.replace(r#"version="2""#, r#"version="9""#), "Level 3 Version 9"),
        (
            base.replace(
                "</listOfParameters>",
                &format!(
                    r#"<parameter id="x" constant="false"/><parameter id="y" constant="false"/></listOfParameters><listOfRules><assignmentRule variable="x">{}</assignmentRule><assignmentRule variable="y">{}</assignmentRule></listOfRules>"#,
                    math("<ci>y</ci>"),
                    math("<ci>x</ci>")
                ),
            ),
            "algebraic loop",
        ),
    ];
    for (text, needle) in cases {
        let mut observe = vec!["B"];
        if needle == "algebraic loop" {
            observe.push("x");
        }
        let mut request = request(&observe);
        request.allow_lossy = true;
        let error = import_sbml(&text, &request).unwrap_err();
        assert!(error.contains(needle), "{needle}: {error}");
    }
    let error = import_sbml(&base, &request(&[])).unwrap_err();
    assert!(error.contains("--observe"), "{error}");
    // Annotations are metadata the package does not carry: lossy, accepted only when asked.
    let annotated = base.replace(
        r#"<model id="m" timeUnits="hour" substanceUnits="mole">"#,
        r#"<model id="m" timeUnits="hour" substanceUnits="mole"><annotation><x xmlns="urn:x"/></annotation>"#,
    );
    let error = import_sbml(&annotated, &request(&["B"])).unwrap_err();
    assert!(
        error.contains("--allow-lossy") && error.contains("annotations"),
        "{error}"
    );
    let mut lossy = request(&["B"]);
    lossy.allow_lossy = true;
    let accepted = import_sbml(&annotated, &lossy).unwrap();
    assert!(accepted.certificate.accepted() && accepted.certificate.lossy_approved);
}

/// `S1 -> 0` at rate `k S1` beside the conservation law `0 = S1 + S2 - T` (issue #22), the SBML
/// test suite's commonest algebraic rule: `S2` is a species no reaction changes, determined by
/// the rule, read in concentration in a compartment of size 2.
fn conservation(only_substance: bool, s2_initial: &str) -> String {
    let only = if only_substance { "true" } else { "false" };
    // T is in what the rule reads: an amount, or a concentration in the compartment.
    let t_unit = if only_substance {
        "mole"
    } else {
        "mole_per_litre"
    };
    document(&format!(
        r#"<listOfCompartments>
      <compartment id="V" size="2" units="litre" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S1" compartment="V" initialAmount="3" hasOnlySubstanceUnits="{only}" boundaryCondition="false" constant="false"/>
      <species id="S2" compartment="V" {s2_initial} hasOnlySubstanceUnits="{only}" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.4" units="per_hour" constant="true"/>
      <parameter id="T" value="5" units="{t_unit}" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <algebraicRule>{}</algebraicRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="decay" reversible="false">
        <listOfReactants><speciesReference species="S1" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw>{}</kineticLaw>
      </reaction>
    </listOfReactions>"#,
        math("<apply><minus/><apply><plus/><ci>S1</ci><ci>S2</ci></apply><ci>T</ci></apply>"),
        math(if only_substance {
            "<apply><times/><ci>k</ci><ci>S1</ci></apply>"
        } else {
            "<apply><times/><ci>V</ci><ci>k</ci><ci>S1</ci></apply>"
        }),
    ))
    .replace(
        "</listOfUnitDefinitions>",
        r#"<unitDefinition id="mole_per_litre"><listOfUnits>
        <unit kind="mole" exponent="1" scale="0" multiplier="1"/>
        <unit kind="litre" exponent="-1" scale="0" multiplier="1"/>
      </listOfUnits></unitDefinition>
    </listOfUnitDefinitions>"#,
    )
}

#[test]
fn an_algebraic_conservation_law_is_an_algebraic_variable_and_its_closed_form() {
    let times = [0.0, 0.5, 1.0, 3.0, 8.0];
    // In amount: S1 = 3 e^{-k t}, S2 = T - S1.
    let imported = import_sbml(
        &conservation(true, r#"initialAmount="0""#),
        &request(&["S2", "S1"]),
    )
    .unwrap();
    assert!(
        imported.certificate.accepted(),
        "{:?}",
        imported.certificate
    );
    assert!(imported
        .certificate
        .entries
        .iter()
        .any(|entry| entry.construct == "algebraic rules"));
    let component = &imported.package["scientific_model"]["components"][0];
    assert_eq!(component["compartments"], json!(["S1"]));
    assert_eq!(component["algebraic"][0]["id"], "S2");
    // The declared initial amount, inconsistent with the rule, is only Newton's guess.
    assert_eq!(component["algebraic"][0]["guess"], json!(0.0));
    let plan = plan(&imported.package);
    let s2 = predicted(&plan, "S2", &times);
    let s1 = predicted(&plan, "S1", &times);
    for (i, t) in times.iter().enumerate() {
        let s1_closed = 3.0 * exp(-0.4 * t);
        assert!((s1[i] - s1_closed).abs() < 1e-6, "S1 at {t}: {}", s1[i]);
        assert!(
            (s2[i] - (5.0 - s1_closed)).abs() < 1e-6,
            "S2 at {t}: {} against {}",
            s2[i],
            5.0 - s1_closed
        );
    }
    // In concentration, size 2: [S1] = 1.5 e^{-k t}, [S2] = T - [S1], the amount twice it.
    let imported = import_sbml(
        &conservation(false, r#"initialConcentration="1""#),
        &request(&["S2", "amount(S2)"]),
    )
    .unwrap();
    assert_eq!(
        imported.package["scientific_model"]["components"][0]["algebraic"][0]["guess"],
        json!(2.0)
    );
    let plan = self::plan(&imported.package);
    let s2 = predicted(&plan, "S2", &times);
    let amount = predicted(&plan, "S2_amount", &times);
    for (i, t) in times.iter().enumerate() {
        let concentration = 5.0 - 1.5 * exp(-0.4 * t);
        assert!((s2[i] - concentration).abs() < 1e-6, "[S2] at {t}");
        assert!((amount[i] - 2.0 * concentration).abs() < 1e-6, "S2 at {t}");
    }
}

#[test]
fn algebraic_rules_that_do_not_determine_one_variable_each_are_refused_by_name() {
    // A second rule with no symbol left to determine.
    let extra = conservation(true, r#"initialAmount="0""#).replace(
        "</listOfRules>",
        &format!(
            "<algebraicRule>{}</algebraicRule></listOfRules>",
            math("<apply><minus/><ci>T</ci><cn>5</cn></apply>")
        ),
    );
    let refused = import_sbml(&extra, &request(&["S2"])).unwrap_err();
    assert!(
        refused.contains("2 algebraic rule(s) leave 1 symbol(s)"),
        "{refused}"
    );
    // A rule that reads its variable nowhere a constraint can solve for it: `0 = S1 - T` leaves
    // S2 undetermined by any rule; S2 is read by no rule, so no variable is left.
    let unread = conservation(true, r#"initialAmount="0""#).replace(
        "<apply><plus/><ci>S1</ci><ci>S2</ci></apply>",
        "<ci>S1</ci>",
    );
    let refused = import_sbml(&unread, &request(&["S1"])).unwrap_err();
    assert!(refused.contains("leave 0 symbol(s)"), "{refused}");
}
