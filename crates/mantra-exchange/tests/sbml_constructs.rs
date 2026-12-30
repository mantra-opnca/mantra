//! The SBML subset construct by construct (issue #329, slice 3, `docs/exchange.md`): every MathML
//! operator the import reads is its value through the engine, every construct outside the subset
//! is refused by name, the document checks name what they refuse, units are read as UCUM, and the
//! export writes every expression the grammar holds and refuses the rest by name.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::simulate_subject;
use mantra_exchange::{export_sbml, import_sbml, SbmlExportRequest, SbmlImportRequest};
use mantra_interop::TranslationClass;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use serde_json::{json, Value};

const L3V2: &str = "http://www.sbml.org/sbml/level3/version2/core";
const MATHML: &str = "http://www.w3.org/1998/Math/MathML";
const TIME: &str =
    r#"<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>"#;

fn wrap(content: &str) -> String {
    format!(r#"<math xmlns="{MATHML}">{content}</math>"#)
}

/// A Level 3 Version 2 document whose model carries `body`, with `attributes` on `<model>`.
fn document_with(attributes: &str, body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="{L3V2}" level="3" version="2">
  <model id="m" {attributes}>
    {body}
  </model>
</sbml>"#
    )
}

fn lossy(observe: &[&str]) -> SbmlImportRequest {
    SbmlImportRequest {
        observe: observe.iter().map(|s| s.to_string()).collect(),
        allow_lossy: true,
        ..SbmlImportRequest::default()
    }
}

fn compile(package: &Value) -> ExecutableModelPlan {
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
        &vec![0.0; plan.eta_dimension()],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|p| p.prediction)
    .collect()
}

/// One species per expression, each with the expression as its rate rule from an initial amount
/// of zero: a constant right-hand side, so the species at one hour is the expression's value.
fn rate_rules(expressions: &[String]) -> String {
    let species: String = (0..expressions.len())
        .map(|i| {
            format!(
                r#"<species id="x{i}" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>"#
            )
        })
        .collect();
    let rules: String = expressions
        .iter()
        .enumerate()
        .map(|(i, e)| format!(r#"<rateRule variable="x{i}">{}</rateRule>"#, wrap(e)))
        .collect();
    format!(
        r#"<listOfFunctionDefinitions>
      <functionDefinition id="f">{f}</functionDefinition>
      <functionDefinition id="h">{h}</functionDefinition>
    </listOfFunctionDefinitions>
    <listOfUnitDefinitions>
      <unitDefinition id="hour"><listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="3600"/></listOfUnits></unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>{species}</listOfSpecies>
    <listOfParameters><parameter id="k" value="0.5" constant="true"/></listOfParameters>
    <listOfRules>{rules}</listOfRules>"#,
        f = wrap("<lambda><bvar><ci>a</ci></bvar><bvar><ci>b</ci></bvar><apply><plus/><apply><times/><ci>a</ci><ci>b</ci></apply><cn>1</cn></apply></lambda>"),
        h = wrap("<lambda><bvar><ci>a</ci></bvar><apply><plus/><ci>a</ci><ci>z</ci></apply></lambda>"),
    )
}

/// A piecewise worth 1 where `condition` holds and 0 elsewhere.
fn indicator(condition: &str) -> String {
    format!("<piecewise><piece><cn>1</cn>{condition}</piece><otherwise><cn>0</cn></otherwise></piecewise>")
}

#[test]
fn every_mathml_operator_in_the_subset_reads_as_its_value() {
    let one = |op: &str, x: f64| format!("<apply><{op}/><cn>{x:?}</cn></apply>");
    let k = 0.5_f64;
    let cases: Vec<(String, f64)> = vec![
        (r#"<cn type="integer">3</cn>"#.into(), 3.0),
        (r#"<cn type="e-notation">1.5<sep/>-1</cn>"#.into(), 0.15),
        (r#"<cn type="rational">1<sep/>4</cn>"#.into(), 0.25),
        ("<pi/>".into(), std::f64::consts::PI),
        ("<exponentiale/>".into(), std::f64::consts::E),
        (
            r#"<semantics><cn>2</cn><annotation encoding="text">two</annotation></semantics>"#
                .into(),
            2.0,
        ),
        (
            r#"<apply><times/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/avogadro">NA</csymbol><cn>1e-23</cn></apply>"#.into(),
            6.022_141_79e23 * 1e-23,
        ),
        ("<apply><plus/></apply>".into(), 0.0),
        ("<apply><plus/><cn>2</cn></apply>".into(), 2.0),
        ("<apply><times/></apply>".into(), 1.0),
        ("<apply><times/><cn>2</cn></apply>".into(), 2.0),
        ("<apply><minus/><cn>2</cn></apply>".into(), -2.0),
        ("<apply><minus/><cn>2</cn><cn>0.5</cn></apply>".into(), 1.5),
        ("<apply><divide/><cn>3</cn><cn>4</cn></apply>".into(), 0.75),
        ("<apply><power/><cn>2</cn><cn>3</cn></apply>".into(), 8.0),
        // An integer power of a negative number: `k - 1` is -0.5.
        (
            "<apply><power/><apply><minus/><ci>k</ci><cn>1</cn></apply><cn>2</cn></apply>".into(),
            0.25,
        ),
        (
            "<apply><power/><apply><minus/><ci>k</ci><cn>1</cn></apply><cn>-3</cn></apply>".into(),
            -8.0,
        ),
        (
            "<apply><power/><ci>k</ci><cn>1.5</cn></apply>".into(),
            math::powf(k, 1.5),
        ),
        ("<apply><root/><cn>9</cn></apply>".into(), 3.0),
        (
            "<apply><root/><degree><cn>3</cn></degree><cn>27</cn></apply>".into(),
            math::powf(27.0, 1.0 / 3.0),
        ),
        (one("exp", 0.5), math::exp(0.5)),
        (one("ln", 2.0), math::ln(2.0)),
        (one("log", 100.0), math::ln(100.0) / math::ln(10.0)),
        (
            "<apply><log/><logbase><cn>2</cn></logbase><cn>8</cn></apply>".into(),
            math::ln(8.0) / math::ln(2.0),
        ),
        (one("abs", -1.5), 1.5),
        (one("sin", 0.5), math::sin(0.5)),
        (one("cos", 0.5), math::cos(0.5)),
        (one("tan", 0.5), math::tan(0.5)),
        (one("arcsin", 0.5), math::asin(0.5)),
        (one("arccos", 0.5), math::acos(0.5)),
        (one("arctan", 0.5), math::atan(0.5)),
        (one("sinh", 0.5), math::sinh(0.5)),
        (one("cosh", 0.5), math::cosh(0.5)),
        (one("tanh", 0.5), math::tanh(0.5)),
        (one("arcsinh", 0.5), math::asinh(0.5)),
        (one("arccosh", 1.5), math::acosh(1.5)),
        (one("arctanh", 0.5), math::atanh(0.5)),
        (one("sec", 0.5), 1.0 / math::cos(0.5)),
        (one("csc", 0.5), 1.0 / math::sin(0.5)),
        (one("cot", 0.5), 1.0 / math::tan(0.5)),
        (one("sech", 0.5), 1.0 / math::cosh(0.5)),
        (one("csch", 0.5), 1.0 / math::sinh(0.5)),
        (one("coth", 0.5), 1.0 / math::tanh(0.5)),
        (one("arcsec", 2.0), math::acos(0.5)),
        (one("arccsc", 2.0), math::asin(0.5)),
        (one("arccot", 2.0), math::atan(0.5)),
        (one("arcsech", 0.5), math::acosh(2.0)),
        (one("arccsch", 0.5), math::asinh(2.0)),
        (one("arccoth", 2.0), math::atanh(0.5)),
        (one("floor", -1.5), -2.0),
        (one("ceiling", -1.5), -1.0),
        (one("factorial", 5.0), 120.0),
        ("<apply><quotient/><cn>-7</cn><cn>2</cn></apply>".into(), -3.0),
        ("<apply><rem/><cn>-7</cn><cn>2</cn></apply>".into(), -1.0),
        ("<apply><min/><cn>3</cn><cn>1</cn><cn>2</cn></apply>".into(), 1.0),
        ("<apply><max/><cn>3</cn><cn>1</cn><cn>2</cn></apply>".into(), 3.0),
        ("<apply><ci>f</ci><cn>2</cn><cn>3</cn></apply>".into(), 7.0),
        ("<apply><times/><ci>k</ci><cn>4</cn></apply>".into(), k * 4.0),
        // Conditions on constants and parameters, each with the value the comparison gives.
        (indicator("<apply><eq/><cn>0.5</cn><cn>0.5</cn></apply>"), 1.0),
        (indicator("<apply><neq/><cn>0.5</cn><cn>0.5</cn></apply>"), 0.0),
        (indicator("<apply><gt/><cn>0.5</cn><cn>0.5</cn></apply>"), 0.0),
        (indicator("<apply><geq/><cn>0.5</cn><cn>0.5</cn></apply>"), 1.0),
        (indicator("<apply><lt/><cn>0.5</cn><cn>1</cn></apply>"), 1.0),
        (indicator("<apply><lt/><cn>1</cn><cn>0.5</cn></apply>"), 0.0),
        (indicator("<apply><leq/><cn>0.5</cn><cn>0.5</cn></apply>"), 1.0),
        (indicator("<apply><leq/><cn>1</cn><cn>0.5</cn></apply>"), 0.0),
        (
            indicator("<apply><and/><apply><gt/><cn>0.5</cn><cn>0</cn></apply><apply><lt/><cn>0.5</cn><cn>1</cn></apply></apply>"),
            1.0,
        ),
        (
            indicator("<apply><and/><apply><gt/><cn>0.5</cn><cn>0</cn></apply><apply><gt/><cn>0.5</cn><cn>1</cn></apply></apply>"),
            0.0,
        ),
        (
            indicator("<apply><or/><apply><gt/><cn>0.5</cn><cn>1</cn></apply><apply><lt/><cn>0.5</cn><cn>1</cn></apply></apply>"),
            1.0,
        ),
        (
            indicator("<apply><or/><apply><gt/><cn>0.5</cn><cn>1</cn></apply><apply><lt/><cn>0.5</cn><cn>0</cn></apply></apply>"),
            0.0,
        ),
        (
            indicator("<apply><not/><apply><gt/><cn>0.5</cn><cn>1</cn></apply></apply>"),
            1.0,
        ),
        // Each of the relations between more than two holds, or the chain does not.
        (indicator("<apply><lt/><cn>1</cn><cn>2</cn><cn>3</cn></apply>"), 1.0),
        (indicator("<apply><lt/><cn>1</cn><cn>3</cn><cn>2</cn></apply>"), 0.0),
        (indicator("<apply><xor/><true/><true/></apply>"), 0.0),
        (indicator("<apply><xor/><true/><true/><true/></apply>"), 1.0),
        (indicator("<apply><implies/><true/><false/></apply>"), 0.0),
        (indicator("<apply><implies/><false/><false/></apply>"), 1.0),
        (
            indicator("<piecewise><piece><false/><true/></piece><otherwise><true/></otherwise></piecewise>"),
            0.0,
        ),
        // A number where a boolean is read holds unless it is zero, and the other way round.
        (indicator("<apply><plus/><cn>2</cn></apply>"), 1.0),
        (indicator("<apply><minus/><cn>2</cn><cn>2</cn></apply>"), 0.0),
        ("<apply><gt/><cn>1</cn><cn>2</cn></apply>".into(), 0.0),
        ("<apply><plus/><true/><true/><false/></apply>".into(), 2.0),
        // The rate of a constant.
        (
            r#"<apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">r</csymbol><ci>k</ci></apply>"#.into(),
            0.0,
        ),
        (indicator("<true/>"), 1.0),
        (indicator("<false/>"), 0.0),
        (
            "<piecewise><piece><cn>5</cn><apply><gt/><cn>0.5</cn><cn>1</cn></apply></piece><piece><cn>6</cn><apply><gt/><cn>0.5</cn><cn>0</cn></apply></piece><otherwise><cn>7</cn></otherwise></piecewise>".into(),
            6.0,
        ),
    ];
    let expressions: Vec<String> = cases.iter().map(|(e, _)| e.clone()).collect();
    let observed: Vec<String> = (0..cases.len()).map(|i| format!("x{i}")).collect();
    let observe: Vec<&str> = observed.iter().map(String::as_str).collect();
    let text = document_with(
        r#"timeUnits="hour" substanceUnits="mole""#,
        &rate_rules(&expressions),
    );
    let imported = import_sbml(&text, &lossy(&observe)).unwrap_or_else(|e| panic!("{e}"));
    let plan = compile(&imported.package);
    for (i, (expression, value)) in cases.iter().enumerate() {
        let at = predicted(&plan, &observed[i], &[1.0])[0];
        assert!(
            (at - value).abs() <= 1e-9 * value.abs().max(1.0),
            "{expression}: {at} against {value}"
        );
    }
}

#[test]
fn every_mathml_construct_outside_the_subset_is_refused_by_name() {
    let time_applied = format!("<apply>{TIME}<cn>1</cn></apply>");
    let cases: Vec<(&str, &str)> = vec![
        ("", "an empty <math> element"),
        ("<cn>1</cn><cn>2</cn>", "more than one child"),
        ("<infinity/>", "<infinity> is not in the subset"),
        ("<semantics/>", "an empty <semantics>"),
        (
            r#"<apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">r</csymbol><cn>1</cn></apply>"#,
            "rateOf symbol of anything but one symbol",
        ),
        (
            r#"<csymbol encoding="text" definitionURL="urn:unknown">u</csymbol>"#,
            "the MathML symbol `urn:unknown` is not held",
        ),
        (
            &time_applied,
            "applied as a function is not held",
        ),
        ("<apply/>", "an empty <apply> element"),
        ("<apply><ci>g</ci><cn>1</cn></apply>", "no function definition declares it"),
        ("<apply><ci>f</ci><cn>1</cn></apply>", "takes 2 arguments and is applied to 1"),
        ("<apply><ci>h</ci><cn>1</cn></apply>", "reads `z`, which is not one of its arguments"),
        ("<apply><minus/><cn>1</cn><cn>2</cn><cn>3</cn></apply>", "one or two arguments, given 3"),
        ("<apply><exp/><cn>1</cn><cn>2</cn></apply>", "<exp> takes one argument, given 2"),
        ("<apply><root/><degree/><cn>4</cn></apply>", "an empty <degree>"),
        ("<apply><log/><logbase/><cn>4</cn></apply>", "an empty <logbase>"),
        ("<apply><gt/><cn>1</cn></apply>", "a <gt> condition over 1 arguments"),
        (
            "<apply><not/><true/><false/></apply>",
            "a <not> condition over 2 arguments",
        ),
        (
            "<apply><neq/><cn>1</cn><cn>2</cn><cn>3</cn></apply>",
            "a <neq> condition over 3 arguments",
        ),
        ("<apply><factorial/><cn>3.5</cn></apply>", "<factorial> (with 1 arguments)"),
        ("<apply><ceiling/><ci>k</ci></apply>", "<ceiling> (with 1 arguments)"),
        ("<apply><rem/><cn>3</cn><cn>0</cn></apply>", "<rem> of these numbers is not finite"),
        (
            "<piecewise><piece><cn>1</cn></piece><otherwise><cn>0</cn></otherwise></piecewise>",
            "without exactly a value and a condition",
        ),
        ("<piecewise><otherwise/></piecewise>", "an empty <otherwise>"),
        ("<piecewise><foo/></piecewise>", "<foo> inside <piecewise>"),
        (
            "<piecewise><piece><cn>1</cn><true/></piece></piecewise>",
            "with no <otherwise>",
        ),
        (
            "<piecewise><piece><cn>1</cn><ci>k</ci></piece><otherwise><cn>0</cn></otherwise></piecewise>",
            "reads the parameter `k`",
        ),
        (
            "<piecewise><piece><cn>1</cn><apply/></piece><otherwise><cn>0</cn></otherwise></piecewise>",
            "an empty condition",
        ),
        (
            "<piecewise><piece><cn>1</cn><piecewise><piece><true/><true/></piece></piecewise></piece><otherwise><cn>0</cn></otherwise></piecewise>",
            "without a last <otherwise>",
        ),
        (
            "<piecewise><piece><cn>1</cn><apply><gt/><ci>k</ci><cn>1</cn></apply></piece><otherwise><cn>0</cn></otherwise></piecewise>",
            "reads the parameter `k`",
        ),
        ("<cn>abc</cn>", "`abc` is not a number"),
        ("<cn>INF</cn>", "the number `INF` is not finite"),
        (r#"<cn type="rational">1</cn>"#, "of 1 parts is not held"),
    ];
    for (expression, needle) in cases {
        let text = document_with(
            r#"timeUnits="hour" substanceUnits="mole""#,
            &rate_rules(&[expression.to_string()]),
        );
        let error = import_sbml(&text, &lossy(&["x0"])).unwrap_err();
        assert!(error.contains(needle), "{expression}: {error}");
    }
    // Time read in a model that declares no time unit UCUM can express.
    let text = document_with(
        r#"substanceUnits="mole""#,
        &rate_rules(&[TIME.to_string()]).replace(
            r#"<unitDefinition id="hour">"#,
            r#"<unitDefinition id="unused">"#,
        ),
    );
    let error = import_sbml(&text, &lossy(&["x0"])).unwrap_err();
    assert!(error.contains("pass --time-unit"), "{error}");
    let mut request = lossy(&["x0"]);
    request.time_unit = Some("h".into());
    let imported = import_sbml(&text, &request).unwrap();
    let plan = compile(&imported.package);
    // d x0 / dt = t from zero: t^2 / 2.
    let at = predicted(&plan, "x0", &[2.0])[0];
    assert!((at - 2.0).abs() < 1e-8, "{at}");
}

/// A decay `A -> 0` at `k A` in a compartment of size 2, its body editable by the cases.
fn decay() -> String {
    document_with(
        r#"timeUnits="hour" substanceUnits="mole""#,
        &format!(
            r#"<listOfUnitDefinitions>
      <unitDefinition id="hour"><listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="3600"/></listOfUnits></unitDefinition>
      <unitDefinition id="per_hour"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="3600"/></listOfUnits></unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments><compartment id="V" size="2" units="litre" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="V" initialAmount="4" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k" value="0.25" units="per_hour" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="loss" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw>{}</kineticLaw>
      </reaction>
    </listOfReactions>"#,
            wrap("<apply><times/><ci>k</ci><ci>A</ci></apply>")
        ),
    )
}

#[test]
fn every_document_construct_outside_the_subset_is_refused_by_name() {
    let base = decay();
    assert!(import_sbml(&base, &lossy(&["A"])).is_ok());
    let species = r#"<species id="A" compartment="V" initialAmount="4" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>"#;
    let reference = r#"<speciesReference species="A" stoichiometry="1" constant="true"/>"#;
    let law = format!(
        "<kineticLaw>{}</kineticLaw>",
        wrap("<apply><times/><ci>k</ci><ci>A</ci></apply>")
    );
    let cases: Vec<(String, &str)> = vec![
        ("not xml".into(), "does not parse"),
        (
            r#"<?xml version="1.0"?><notsbml level="3" version="2"/>"#.into(),
            "not <sbml>",
        ),
        (
            base.replace(L3V2, "urn:not-sbml"),
            "is not an SBML core namespace",
        ),
        (
            format!(r#"<?xml version="1.0"?><sbml xmlns="{L3V2}" level="3" version="2"/>"#),
            "the document has no <model>",
        ),
        (
            base.replace("<listOfParameters>", "<listOfThings/><listOfParameters>"),
            "<listOfThings> is not in the subset read",
        ),
        (
            base.replace(
                "</listOfReactions>",
                &format!(
                    r#"</listOfReactions><listOfRules><derivedRule variable="A">{}</derivedRule></listOfRules>"#,
                    wrap("<cn>1</cn>")
                ),
            ),
            "the rule <derivedRule> is not read",
        ),
        (
            base.replace(
                r#"<species id="A""#,
                r#"<species conversionFactor="A" id="A""#,
            ),
            "the conversion factor `A` is not a constant parameter",
        ),
        (
            base.replace(r#"compartment="V" initialAmount"#, "initialAmount"),
            "species `A` names no compartment",
        ),
        (
            base.replace(r#"compartment="V" initialAmount"#, r#"compartment="W" initialAmount"#),
            "in `W`, which is not declared",
        ),
        (
            base.replace(
                "</listOfReactions>",
                &format!(
                    r#"</listOfReactions><listOfRules><rateRule variable="nothing">{}</rateRule></listOfRules>"#,
                    wrap("<cn>1</cn>")
                ),
            ),
            "not a species, a parameter, a compartment or a stoichiometry",
        ),
        (
            base.replace(species, "")
                .replace(
                    &format!(
                        r#"<reaction id="loss" reversible="false">
        <listOfReactants>{reference}</listOfReactants>
        {law}
      </reaction>"#
                    ),
                    "",
                ),
            "`A`, which the model does not declare",
        ),
        (
            base.replace(
                reference,
                &format!(
                    r#"<speciesReference species="A"><stoichiometryMath>{}</stoichiometryMath></speciesReference>"#,
                    wrap("<ci>nothing</ci>")
                ),
            ),
            "the stoichiometry of `A`: math reads `nothing`",
        ),
        (
            base.replace(reference, r#"<speciesReference species="A" constant="true"/>"#),
            "the stoichiometry of `A`: not declared",
        ),
        (
            base.replace(reference, r#"<speciesReference species="k" stoichiometry="1" constant="true"/>"#),
            "names `k`, which is not a species",
        ),
        (
            base.replace(
                r#"boundaryCondition="false" constant="false""#,
                r#"boundaryCondition="false" constant="true""#,
            ),
            "a constant species that is not a boundary condition",
        ),
        (base.replace(&law, ""), "reaction `loss` has no kinetic law"),
        (
            base.replace(&law, "<kineticLaw/>"),
            "reaction `loss` has no kinetic law with math",
        ),
        (
            base.replace(
                "</kineticLaw>",
                r#"<listOfLocalParameters><localParameter id="q"/></listOfLocalParameters></kineticLaw>"#,
            ),
            "local parameter `q` has no value",
        ),
        (
            base.replace(r#"hasOnlySubstanceUnits="true""#, r#"hasOnlySubstanceUnits="maybe""#),
            "is not a boolean",
        ),
        (
            base.replace(r#" boundaryCondition="false" constant="false""#, r#" boundaryCondition="false""#),
            "which this level requires",
        ),
        (
            base.replace(r#"value="0.25""#, r#"value="abc""#),
            "is not a number",
        ),
        (
            base.replace(r#"value="0.25""#, r#"value="INF""#),
            "is not finite",
        ),
        (
            base.replace(r#"size="2" "#, "")
                .replace(r#"hasOnlySubstanceUnits="true""#, r#"hasOnlySubstanceUnits="false""#),
            "the size of compartment `V`, which declares none",
        ),
        (
            base.replace(r#"initialAmount="4" "#, ""),
            "species `A` has no initial value",
        ),
        (
            base.replace(
                "<listOfReactions>",
                &format!(
                    r#"<listOfInitialAssignments><initialAssignment symbol="A">{}</initialAssignment></listOfInitialAssignments><listOfReactions>"#,
                    wrap("<apply><plus/><ci>A</ci><cn>1</cn></apply>")
                ),
            ),
            "the initial assignment of `A` reads itself",
        ),
    ];
    for (text, needle) in cases {
        let error = import_sbml(&text, &lossy(&["A"])).unwrap_err();
        assert!(error.contains(needle), "{needle}: {error}");
    }
    let mut request = lossy(&["A"]);
    request.dose_compartment = Some("k".into());
    let error = import_sbml(&base, &request).unwrap_err();
    assert!(error.contains("--dose-compartment `k`"), "{error}");
    let mut request = lossy(&["A"]);
    request.time_unit = Some("not a unit((".into());
    let error = import_sbml(&base, &request).unwrap_err();
    assert!(error.contains("is not UCUM"), "{error}");
}

#[test]
fn constraints_optional_packages_boundary_reactions_and_initial_assignments_are_read_as_declared() {
    let base = decay();
    // Constraints are checks on a simulation, and a package the document does not require is not
    // read: both lossy by name.
    let text = base
        .replace(
            r#"level="3" version="2""#,
            r#"level="3" version="2" xmlns:fbc="http://www.sbml.org/sbml/level3/version1/fbc/version2" fbc:required="false""#,
        )
        .replace(
            "</listOfReactions>",
            &format!(
                r#"</listOfReactions><listOfConstraints><constraint>{}</constraint></listOfConstraints>"#,
                wrap("<true/>")
            ),
        );
    // A package the document names and uses nothing of, required or not, changes nothing.
    let unused = text.replace("fbc:required=\"false\"", "fbc:required=\"true\"");
    let imported = import_sbml(&unused, &lossy(&["A"])).unwrap();
    let entry = imported
        .certificate
        .entries
        .iter()
        .find(|e| e.construct.starts_with("package "))
        .unwrap();
    assert_eq!(entry.class, TranslationClass::Exact);
    let text = text.replacen("<model ", "<model fbc:strict=\"true\" ", 1);
    let strict = SbmlImportRequest {
        observe: vec!["A".into()],
        ..SbmlImportRequest::default()
    };
    let error = import_sbml(&text, &strict).unwrap_err();
    assert!(error.contains("--allow-lossy"), "{error}");
    let imported = import_sbml(&text, &lossy(&["A"])).unwrap();
    let lossy_entries: Vec<&str> = imported
        .certificate
        .entries
        .iter()
        .filter(|e| e.class == TranslationClass::Lossy)
        .map(|e| e.construct.as_str())
        .collect();
    assert!(lossy_entries.contains(&"constraints"), "{lossy_entries:?}");
    assert!(
        lossy_entries.iter().any(|c| c.starts_with("package ")),
        "{lossy_entries:?}"
    );

    // A reaction that changes only boundary species changes no state: not declared, by name. A
    // boundary species keeps its value. An initial assignment on a species and a compartment.
    let text = base
        .replace(
            "</listOfParameters>",
            r#"<parameter id="a0" value="2" units="mole" constant="true"/></listOfParameters>"#,
        )
        .replace(
            "<listOfSpecies>",
            r#"<listOfSpecies><species id="S" compartment="V" initialConcentration="3" hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/>"#,
        )
        .replace(
            "</listOfReactions>",
            &format!(
                r#"<reaction id="source" reversible="false">
        <listOfProducts><speciesReference species="S" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw>{}</kineticLaw>
      </reaction></listOfReactions>
      <listOfInitialAssignments>
        <initialAssignment symbol="A">{}</initialAssignment>
      </listOfInitialAssignments>"#,
                wrap("<ci>k</ci>"),
                wrap("<apply><times/><cn>2</cn><ci>a0</ci></apply>"),
            ),
        );
    let imported = import_sbml(&text, &lossy(&["A", "concentration(S)", "amount(S)"]))
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(imported.certificate.entries.iter().any(|e| {
        e.construct == "reaction source" && e.class == TranslationClass::EquivalentRewrite
    }));
    let reactions = imported.package["scientific_model"]["components"][0]["reactions"]
        .as_array()
        .unwrap();
    assert_eq!(reactions.len(), 1);
    let plan = compile(&imported.package);
    let times = [0.0, 1.0, 3.0];
    let a = predicted(&plan, "A", &times);
    let s = predicted(&plan, "S_concentration", &times);
    let s_amount = predicted(&plan, "S_amount", &times);
    for (i, t) in times.iter().enumerate() {
        // A(0) = 2 a0 = 4 from the initial assignment.
        let closed = 4.0 * math::exp(-0.25 * t);
        assert!((a[i] - closed).abs() < 1e-6, "A at {t}: {}", a[i]);
        assert!((s[i] - 3.0).abs() < 1e-12, "S at {t}: {}", s[i]);
        assert!((s_amount[i] - 6.0).abs() < 1e-12, "S amount at {t}");
    }

    // A compartment whose size is an initial assignment is an individual parameter.
    let text = base
        .replace(
            "</listOfParameters>",
            r#"<parameter id="v0" value="1" units="litre" constant="true"/></listOfParameters>"#,
        )
        .replace(
            "<listOfReactions>",
            &format!(
                r#"<listOfInitialAssignments><initialAssignment symbol="V">{}</initialAssignment></listOfInitialAssignments><listOfReactions>"#,
                wrap("<apply><times/><cn>2</cn><ci>v0</ci></apply>")
            ),
        );
    let imported = import_sbml(&text, &lossy(&["concentration(A)"])).unwrap();
    let individuals = imported.package["scientific_model"]["individual_parameters"]
        .as_array()
        .unwrap();
    assert!(
        individuals.iter().any(|p| p["id"] == "V"),
        "{individuals:?}"
    );
    let plan = compile(&imported.package);
    let at = predicted(&plan, "A_concentration", &[2.0])[0];
    assert!((at - 4.0 * math::exp(-0.5) / 2.0).abs() < 1e-6, "{at}");
}

/// `A -> B` with the attributes and the stoichiometry elements given.
fn conversion(model: &str, b: &str, reactant: &str, product: &str, extra: &str) -> String {
    let species = |id: &str, amount: f64, attributes: &str| {
        format!(
            r#"<species id="{id}" compartment="V" initialAmount="{amount}" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false" {attributes}/>"#
        )
    };
    document_with(
        &format!(r#"timeUnits="second" {model}"#),
        &format!(
            r#"<listOfCompartments><compartment id="V" size="2" constant="false"/></listOfCompartments>
    <listOfSpecies>{}{}</listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.25" constant="true"/>
      <parameter id="f" value="3" constant="true"/>
      <parameter id="g" value="0.5" constant="true"/>
    </listOfParameters>
    {extra}
    <listOfReactions>
      <reaction id="J" reversible="false">
        <listOfReactants><speciesReference species="A" {reactant}/></listOfReactants>
        <listOfProducts><speciesReference species="B" {product}/></listOfProducts>
        <kineticLaw>{}</kineticLaw>
      </reaction>
    </listOfReactions>"#,
            species("A", 4.0, ""),
            species("B", 1.0, b),
            wrap("<apply><times/><ci>k</ci><ci>A</ci></apply>")
        ),
    )
}

/// `mantra`'s A and B at 0, 1 and 3 hours against `closed(t)`. The model's second is read in the
/// events' hours, so a rate per second is 3600 times as fast; the rates here are declared per hour
/// by `--time-unit`.
fn holds(text: &str, closed: impl Fn(f64) -> (f64, f64)) -> Value {
    let request = SbmlImportRequest {
        time_unit: Some("h".into()),
        ..lossy(&["A", "B"])
    };
    let imported = import_sbml(text, &request).unwrap_or_else(|e| panic!("{e}"));
    let plan = compile(&imported.package);
    let times = [0.0, 1.0, 3.0];
    let (a, b) = (predicted(&plan, "A", &times), predicted(&plan, "B", &times));
    for (i, t) in times.iter().enumerate() {
        let (ca, cb) = closed(*t);
        assert!((a[i] - ca).abs() < 1e-5, "A at {t}: {} against {ca}", a[i]);
        assert!((b[i] - cb).abs() < 1e-5, "B at {t}: {} against {cb}", b[i]);
    }
    imported.package["scientific_model"]["components"][0]["reactions"].clone()
}

/// The model's factor converts what the reaction takes from A, and B's own factor replaces it
/// (issue #479): `A' = -f k A`, `B' = g k A`. A compartment declared not constant that nothing
/// changes keeps its size.
#[test]
fn conversion_factors_scale_each_species_change_and_a_species_own_factor_wins() {
    let one = r#"stoichiometry="1" constant="true""#;
    let both = holds(
        &conversion(
            r#"conversionFactor="f""#,
            r#"conversionFactor="g""#,
            one,
            one,
            "",
        ),
        |t| {
            let left = math::exp(-0.75 * t);
            (4.0 * left, 1.0 + 4.0 * (1.0 - left) * 0.5 / 3.0)
        },
    );
    assert_eq!(both.as_array().unwrap().len(), 2, "{both:#}");
    // One factor for every species keeps one reaction, and the factor stays a parameter.
    let shared = holds(
        &conversion(r#"conversionFactor="f""#, "", one, one, ""),
        |t| {
            let left = math::exp(-0.75 * t);
            (4.0 * left, 1.0 + 4.0 * (1.0 - left))
        },
    );
    assert_eq!(shared.as_array().unwrap().len(), 1, "{shared:#}");
    assert!(shared.to_string().contains(r#""id":"f""#), "{shared:#}");
}

/// A stoichiometry an initial assignment computes, `n = 3 g = 1.5`, and one a rule sets to A's
/// amount (issue #479): `A' = -n k A`, `B' = A k A`.
#[test]
fn assigned_stoichiometries_multiply_the_rate() {
    let extra = format!(
        r#"<listOfInitialAssignments><initialAssignment symbol="n">{}</initialAssignment></listOfInitialAssignments>
    <listOfRules><assignmentRule variable="m">{}</assignmentRule></listOfRules>"#,
        wrap("<apply><times/><cn>3</cn><ci>g</ci></apply>"),
        wrap("<ci>A</ci>")
    );
    let text = conversion(
        "",
        "",
        r#"id="n" constant="true""#,
        r#"id="m" stoichiometry="7" constant="false""#,
        &extra,
    );
    holds(&text, |t| {
        let c = 1.5 * 0.25;
        (
            4.0 * math::exp(-c * t),
            1.0 + 0.25 * 16.0 * (1.0 - math::exp(-2.0 * c * t)) / (2.0 * c),
        )
    });
    // One nothing sets is the number declared, constant or not.
    let text = conversion(
        "",
        "",
        r#"id="n" stoichiometry="2" constant="false""#,
        r#"stoichiometry="1" constant="true""#,
        "",
    );
    let reactions = holds(&text, |t| {
        let left = math::exp(-0.5 * t);
        (4.0 * left, 1.0 + 2.0 * (1.0 - left))
    });
    assert_eq!(reactions[0]["stoichiometry"], json!({"A": -2.0, "B": 1.0}));
}

#[test]
fn level_2_version_4_defaults_are_read() {
    // Level 2 has a compartment's `volume`, a stoichiometry of one by default and species that
    // are not constant by default.
    let text = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="l2">
    <listOfCompartments><compartment id="V" volume="2"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="V" initialAmount="4" hasOnlySubstanceUnits="true"/></listOfSpecies>
    <listOfParameters><parameter id="k" value="0.25"/></listOfParameters>
    <listOfReactions>
      <reaction id="loss" reversible="false">
        <listOfReactants><speciesReference species="A"/></listOfReactants>
        <kineticLaw>{}</kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"#,
        wrap("<apply><times/><ci>k</ci><ci>A</ci></apply>")
    );
    let mut request = lossy(&["A"]);
    request.time_unit = Some("h".into());
    let imported = import_sbml(&text, &request).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(imported.level_version, (2, 4));
    let plan = compile(&imported.package);
    let at = predicted(&plan, "A", &[2.0])[0];
    assert!((at - 4.0 * math::exp(-0.5)).abs() < 1e-6, "{at}");
}

#[test]
fn units_are_read_as_ucum_and_an_unmapped_one_is_lossy() {
    let text = document_with(
        r#"timeUnits="minute" substanceUnits="nanomole" volumeUnits="millilitre""#,
        &format!(
            r#"<listOfUnitDefinitions>
      <unitDefinition id="minute"><listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="60"/></listOfUnits></unitDefinition>
      <unitDefinition id="nanomole"><listOfUnits><unit kind="mole" exponent="1" scale="-9" multiplier="1"/></listOfUnits></unitDefinition>
      <unitDefinition id="millilitre"><listOfUnits><unit kind="litre" exponent="1" scale="-3" multiplier="1"/></listOfUnits></unitDefinition>
      <unitDefinition id="per_nM_per_min"><listOfUnits>
        <unit kind="mole" exponent="-1" scale="-9" multiplier="1"/>
        <unit kind="litre" exponent="1" scale="0" multiplier="1"/>
        <unit kind="second" exponent="-1" scale="0" multiplier="60"/>
      </listOfUnits></unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments><compartment id="V" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="V" initialAmount="4" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.25" units="per_nM_per_min" constant="true"/>
      <parameter id="w" value="2" units="gram" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="loss" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw>{}</kineticLaw>
      </reaction>
    </listOfReactions>"#,
            wrap("<apply><times/><ci>k</ci><ci>A</ci><apply><divide/><ci>A</ci><ci>V</ci></apply></apply>")
        ),
    );
    let imported = import_sbml(
        &text,
        &SbmlImportRequest {
            observe: vec!["A".into()],
            ..SbmlImportRequest::default()
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let unit = |id: &str| -> String {
        imported.package["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap_or_else(|| panic!("{id}"))["unit"]["symbol"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(unit("k"), "nmol-1.L.min-1");
    assert_eq!(unit("w"), "g");
    assert_eq!(unit("V"), "mL");
    // A unit with no UCUM form (a scale of 10^-4) makes every unit of the import `1`, lossy.
    let unmapped = text.replace(r#"scale="-9""#, r#"scale="-4""#);
    let strict = SbmlImportRequest {
        observe: vec!["A".into()],
        ..SbmlImportRequest::default()
    };
    let error = import_sbml(&unmapped, &strict).unwrap_err();
    assert!(error.contains("--allow-lossy"), "{error}");
    let imported = import_sbml(&unmapped, &lossy(&["A"])).unwrap();
    assert!(imported.package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .all(|p| p["unit"]["symbol"] == "1"));
}

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn reversible() -> Value {
    let bytes = std::fs::read(root().join("fixtures/reactions/reversible.model.json")).unwrap();
    serde_json::to_value(load_model_package(&bytes).unwrap().package).unwrap()
}

#[test]
fn every_expression_the_grammar_holds_is_written_as_its_mathml() {
    let mut package = reversible();
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let c = |v: f64| json!({"op": "constant", "value": v});
    let unary = |op: &str, v: f64| json!({"op": op, "arg": c(v)});
    let time = json!({"op": "time", "unit": {"symbol": "h"}});
    let select = |cmp: &str| {
        json!({"op": "select", "cmp": cmp, "lhs": time.clone(), "rhs": c(-1.0),
               "then": c(0.5), "otherwise": c(0.25)})
    };
    let terms = vec![
        unary("exp", 0.1),
        unary("log", 2.0),
        unary("sqrt", 4.0),
        unary("abs", -0.5),
        unary("sin", 0.5),
        unary("cos", 0.5),
        unary("tan", 0.5),
        unary("asin", 0.5),
        unary("acos", 0.5),
        unary("atan", 0.5),
        unary("sinh", 0.5),
        unary("cosh", 0.5),
        unary("tanh", 0.5),
        unary("asinh", 0.5),
        unary("acosh", 1.5),
        unary("atanh", 0.5),
        json!({"op": "negate", "arg": c(-0.1)}),
        json!({"op": "pow", "base": c(2.0), "exponent": c(0.5)}),
        json!({"op": "min", "left": c(0.2), "right": c(0.3)}),
        json!({"op": "max", "left": c(0.2), "right": c(0.3)}),
        json!({"op": "subtract", "left": c(0.4), "right": c(0.1)}),
        json!({"op": "divide", "numerator": c(1.0), "denominator": c(4.0)}),
        json!({"op": "multiply", "args": [c(0.01), time.clone(), fixed("KF")]}),
        select("gt"),
        select("ge"),
        json!({"op": "select", "cmp": "eq", "lhs": c(2.0), "rhs": c(2.0),
               "then": c(0.5), "otherwise": c(0.25)}),
        json!({"op": "divide", "numerator": {"op": "individual", "id": "K_i"}, "denominator": fixed("KF")}),
    ];
    let model = &mut package["scientific_model"];
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "RATE", "value": 1.0,
        "unit": {"symbol": "mg/h"}, "domain": "positive", "role": "structural"}));
    model["random_effects"] = json!([{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}]);
    model["individual_parameters"] = json!([{
        "id": "K_i", "unit": {"symbol": "1/h"},
        "expression": {"op": "multiply", "args": [fixed("KF"),
                       {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}
    }]);
    let component = &mut model["components"][0];
    component.as_object_mut().unwrap().remove("reactions");
    component["derivatives"][0] = json!({"op": "subtract",
        "left": {"op": "multiply", "args": [fixed("RATE"), {"op": "add", "args": terms}]},
        "right": {"op": "multiply", "args": [fixed("KF"), {"op": "state", "id": "A"}]}});
    component["derivatives"][1] = json!({"op": "subtract",
        "left": {"op": "multiply", "args": [fixed("KF"), {"op": "state", "id": "A"}]},
        "right": {"op": "multiply", "args": [fixed("KR"), {"op": "state", "id": "B"}]}});
    let exported = export_sbml(
        &package,
        &SbmlExportRequest {
            allow_lossy: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for element in [
        "<arcsinh/>",
        "<arccosh/>",
        "<arctanh/>",
        "<root/>",
        "<ln/>",
        "<geq/>",
        "<eq/>",
        "<piecewise>",
        "<min/>",
        "<max/>",
        "definitionURL=\"http://www.sbml.org/sbml/symbols/time\"",
    ] {
        assert!(exported.document.contains(element), "{element}");
    }
    // The output takes the unit of the endpoint that observes it.
    assert!(
        exported
            .document
            .contains(r#"<parameter id="B_CONC" units="unit_mg_per_L""#),
        "{}",
        exported.document
    );
    let lossy: Vec<&str> = exported
        .certificate
        .entries
        .iter()
        .filter(|e| e.class == TranslationClass::Lossy)
        .map(|e| e.explanation.as_str())
        .collect();
    assert!(
        lossy.iter().any(|e| e.contains("each is read at zero")),
        "{lossy:?}"
    );
    assert!(
        lossy.iter().any(|e| e.contains("parameter domains")),
        "{lossy:?}"
    );
    // Read back, the model simulates as the package did at its random effects' mean.
    let imported = import_sbml(&exported.document, &lossy_import(&["B_CONC"]))
        .unwrap_or_else(|e| panic!("{e}\n{}", exported.document));
    let (original, again) = (compile(&package), compile(&imported.package));
    let times = [0.5, 2.0, 6.0];
    let before = predicted(&original, "B_CONC", &times);
    let after = predicted(&again, "B_CONC", &times);
    for i in 0..times.len() {
        assert!(
            (before[i] - after[i]).abs() <= 1e-6 * before[i].abs().max(1e-12),
            "at {}: {} before, {} after",
            times[i],
            before[i],
            after[i]
        );
    }
}

/// An edit of a package that the export must refuse.
type Edit = Box<dyn Fn(&mut Value)>;

fn lossy_import(observe: &[&str]) -> SbmlImportRequest {
    lossy(observe)
}

#[test]
fn units_ids_and_what_export_does_not_write() {
    let allow = SbmlExportRequest {
        allow_lossy: true,
        ..Default::default()
    };
    // Units with prefixes and a parenthesized group are written as definitions; one SBML cannot
    // express is lossy by name. A model id that does not start as an SId is prefixed.
    let mut package = reversible();
    package["scientific_model"]["id"] = json!("2-compartment");
    let parameters = package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap();
    for (id, unit) in [
        ("P1", "mL/(nmol.h)"),
        ("P2", "ug"),
        ("P3", "kg"),
        ("P4", "[iU]"),
        ("P5", "1/min"),
        ("P6", "d"),
        ("P7", "m2"),
    ] {
        parameters.push(json!({"id": id, "value": 1.0, "unit": {"symbol": unit},
                               "domain": "real", "role": "structural"}));
    }
    package["data_bindings"] = json!([{"id": "b"}]);
    let exported = export_sbml(&package, &allow).unwrap_or_else(|e| panic!("{e}"));
    assert!(exported
        .document
        .contains(r#"<model id="_2_compartment" name="2-compartment""#));
    assert!(exported
        .document
        .contains(r#"kind="litre" exponent="1" scale="-3""#));
    assert!(exported
        .document
        .contains(r#"kind="mole" exponent="-1" scale="-9""#));
    assert!(exported
        .document
        .contains(r#"kind="gram" exponent="1" scale="-6""#));
    assert!(exported.document.contains(r#"kind="metre" exponent="2""#));
    let entries = &exported.certificate.entries;
    assert!(entries
        .iter()
        .any(|e| e.construct == "units" && e.explanation.contains("[iU]")));
    assert!(entries.iter().any(|e| e.construct == "data_bindings"));
    assert!(entries
        .iter()
        .any(|e| e.construct == "model id" && e.class == TranslationClass::EquivalentRewrite));

    let refusals: Vec<(Edit, &str)> = vec![
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["interface"]["outputs"][0]["expression"] =
                    json!({"op": "random_effect", "id": "NOPE"});
            }),
            "the random effect `NOPE` is not declared",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
                    "op": "select", "cmp": "gt", "lhs": {"op": "constant", "value": 1.0},
                    "rhs": {"op": "constant", "value": 0.0}, "then": {"op": "constant", "value": 1.0},
                    "otherwise": {"op": "constant", "value": 0.0}, "smoothing": {"width": 1.0}});
            }),
            "a smoothed switch has no SBML form",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
                    "op": "select", "cmp": "lt", "lhs": {"op": "constant", "value": 1.0},
                    "rhs": {"op": "constant", "value": 0.0}, "then": {"op": "constant", "value": 1.0},
                    "otherwise": {"op": "constant", "value": 0.0}});
            }),
            "is not written",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["interface"]["outputs"][0]["expression"] =
                    json!({"op": "constant"});
            }),
            "a constant without a value",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["interface"]["outputs"][0]["expression"] =
                    json!({"op": "add"});
            }),
            "`add` has no `args`",
        ),
        (
            Box::new(|p: &mut Value| {
                let component = p["scientific_model"]["components"][0].clone();
                p["scientific_model"]["components"] = json!([component.clone(), component]);
            }),
            "writes one component; the model has 2",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["components"][0]["absorption_lag"] = json!({"id": "x"});
            }),
            "the component declares `absorption_lag`",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["interface"]["outputs"][0]["expression"] = json!({
                    "op": "add", "args": [{"op": "time", "unit": {"symbol": "h"}},
                                          {"op": "time", "unit": {"symbol": "min"}}]});
            }),
            "reads time in several units",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["components"][0]["initial_state"] =
                    json!({"A": {"source": "table"}});
            }),
            "which SBML export does not write",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["individual_parameters"] = json!([{
                    "id": "K_i", "unit": {"symbol": "1/h"}, "bounded": true,
                    "expression": {"op": "fixed", "id": "KF"}}]);
            }),
            "individual parameter `K_i` declares `bounded`",
        ),
        (
            Box::new(|p: &mut Value| {
                p["scientific_model"]["interface"]["inputs"] = json!([{"id": "u"}]);
            }),
            "declares input ports",
        ),
    ];
    for (edit, needle) in refusals {
        let mut edited = reversible();
        edit(&mut edited);
        let error = export_sbml(&edited, &allow).unwrap_err();
        assert!(error.contains(needle), "{needle}: {error}");
    }
}
