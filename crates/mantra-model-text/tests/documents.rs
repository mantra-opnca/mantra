//! Documents as a person writes them: whole ones, broken ones and damaged ones.

use std::path::{Path, PathBuf};

use mantra_model::{load_model_package, ModelPackage};
use mantra_model_text::syntax::Item;
use mantra_model_text::{analyze, export, format, Analysis, Diagnostic, Severity};

fn example(slug: &str) -> ModelPackage {
    let path = models().join(slug).join("model.json");
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
}

fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/models")
}

fn errors(analysis: &Analysis) -> Vec<&Diagnostic> {
    analysis
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect()
}

fn digest(text: &str) -> String {
    let analysis = analyze(text, 1);
    if let Some(error) = errors(&analysis).first() {
        panic!("{}", error.render("document", text));
    }
    analysis.compiled.expect("it compiles").canonical_digest
}

/// The bolus model as issue #503 sketches it, its comment and spacing included.
const BOLUS: &str = "\
Model one-compartment-iv-bolus

Structural parameters
    CL = 5   [L/h] positive
    V  = 50  [L]   positive

Residual parameters
    SIGMA_PROP = 0.1 [1] nonnegative

Subject variability IIV
    Structure = dense
    variance ETA_CL = 0.09
    variance ETA_V  = 0.04
    covariance ETA_CL, ETA_V = 0    # starting value, free to estimate

Individual parameters
    CL_i = CL * exp(ETA_CL) [L/h]
    V_i  = V  * exp(ETA_V)  [L]

Component PK
    Type = one compartment linear
    Administration = IV bolus
    Clearance = CL_i
    Volume = V_i

Observe DV from PK
    Prediction = central concentration
    Unit = mg/L
    Likelihood = proportional normal
    sigma_prop = SIGMA_PROP
";

/// Target-mediated disposition as the issue sketches it, with the sections it leaves out.
const TMDD: &str = "\
Model tmdd-full-two-compartment
Structural parameters
    V    = 3    [L]          positive
    KEL  = 0.1  [1/d]        positive
    K12  = 0.2  [1/d]        positive
    K21  = 0.15 [1/d]        positive
    KON  = 80   [L/(nmol.d)] positive
    KOFF = 8    [1/d]        positive
    KINT = 0.5  [1/d]        positive
    KDEG = 1.5  [1/d]        positive
    KSYN = 1.5  [nmol/(L.d)] positive
Residual parameters
    PROP_C    = 0.15 [1] nonnegative
    PROP_RTOT = 0.1  [1] nonnegative
Subject variability IIV
    Structure = dense
    variance ETA_V    = 0.04
    variance ETA_KEL  = 0.09
    variance ETA_KSYN = 0.09
    Other covariances = 0
Individual parameters
    V_i    = V * exp(ETA_V)       [L]
    KEL_i  = KEL * exp(ETA_KEL)   [1/d]
    KSYN_i = KSYN * exp(ETA_KSYN) [nmol/(L.d)]
    R0_i   = (KSYN_i / KDEG) * V_i [nmol]

Differential equations TMDD
    State A, AP, R, RC
    Dose into A
    Initial R = R0_i

    d(A)/dt  = -KEL_i * A - K12 * A + K21 * AP -
               KON * A * R / V_i + KOFF * RC
    d(AP)/dt = K12 * A - K21 * AP
    d(R)/dt  = KSYN_i * V_i - KDEG * R - KON * A * R / V_i + KOFF * RC
    d(RC)/dt = KON * A * R / V_i - (KOFF + KINT) * RC

Outputs
    CFREE = A / V_i
    RTOT  = (R + RC) / V_i

Observe FREE_DRUG from TMDD
    Prediction = output(CFREE)
    Unit = nmol/L
    Likelihood = proportional normal
    sigma_prop = PROP_C

Observe TOTAL_TARGET from TMDD
    Prediction = output(RTOT)
    Unit = nmol/L
    Likelihood = proportional normal
    sigma_prop = PROP_RTOT
";

#[test]
fn the_hand_written_bolus_is_the_committed_package() {
    assert_eq!(
        digest(BOLUS),
        example("one-compartment-iv-bolus")
            .canonical_digest()
            .unwrap()
    );
}

#[test]
fn the_hand_written_tmdd_is_the_committed_package() {
    assert_eq!(
        digest(TMDD),
        example("tmdd-full").canonical_digest().unwrap()
    );
}

#[test]
fn space_and_the_case_of_keywords_carry_no_meaning() {
    let flat: String = BOLUS
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ") + "\r\n")
        .collect();
    let shouted = flat
        .replace("Structural parameters", "\tSTRUCTURAL PARAMETERS:")
        .replace(
            "Type = one compartment linear",
            "TYPE = One Compartment Linear",
        )
        .replace("CL = 5 [L/h] positive", "CL=5[L/h] Positive");
    assert_ne!(shouted, flat);
    assert_eq!(digest(&shouted), digest(BOLUS));
}

// ---- what a wrong implementation would let through ------------------------------------------

#[test]
fn declaration_order_is_kept_and_is_part_of_the_package() {
    let irt = example("irt-mixed-item-3pl");
    let text = export(&irt).unwrap();
    let read = analyze(&text, 1).package.unwrap();
    let ids = |p: &ModelPackage| -> Vec<String> {
        p.scientific_model
            .parameters
            .iter()
            .map(|p| p.id.0.clone())
            .collect()
    };
    assert_eq!(ids(&read), ids(&irt));
    let mut sorted = ids(&irt);
    sorted.sort();
    assert_ne!(
        sorted,
        ids(&irt),
        "the example no longer tells a sorted reader apart"
    );
    let swapped = BOLUS.replace(
        "    CL = 5   [L/h] positive\n    V  = 50  [L]   positive\n",
        "    V  = 50  [L]   positive\n    CL = 5   [L/h] positive\n",
    );
    assert_ne!(digest(&swapped), digest(BOLUS));
}

#[test]
fn a_declared_cholesky_factor_is_kept_to_the_bit() {
    let frem = example("frem-covariates");
    let factor = |p: &ModelPackage| {
        p.scientific_model.random_effects[0]
            .covariance_cholesky
            .clone()
    };
    assert!(factor(&frem).is_some());
    let text = export(&frem).unwrap();
    assert_eq!(factor(&analyze(&text, 1).package.unwrap()), factor(&frem));
    let without: String = text
        .lines()
        .filter(|l| !l.trim().starts_with("factor "))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(factor(&analyze(&without, 1).package.unwrap()), None);
}

#[test]
fn a_free_covariance_at_zero_is_not_a_fixed_one() {
    let fixed = BOLUS
        .replace("Structure = dense", "Structure = blocks (ETA_CL), (ETA_V)")
        .replace(
            "    covariance ETA_CL, ETA_V = 0    # starting value, free to estimate\n",
            "",
        );
    let free = analyze(BOLUS, 1).package.unwrap();
    let held = analyze(&fixed, 1).package.unwrap();
    let block = |p: &ModelPackage| p.scientific_model.random_effects[0].clone();
    assert_eq!(block(&free).covariance, block(&held).covariance);
    assert!(block(&free).structure.is_none() && block(&held).structure.is_some());

    let unstated = BOLUS.replace("    Structure = dense\n", "");
    assert_eq!(
        errors(&analyze(&unstated, 1))[0].code,
        "structure_not_stated"
    );
    let silent = BOLUS.replace("    covariance ETA_CL, ETA_V = 0 ", "    # none ");
    assert_eq!(
        errors(&analyze(&silent, 1))[0].code,
        "covariance_not_stated"
    );
}

#[test]
fn an_undeclared_name_is_an_error_and_never_a_covariate() {
    let text = BOLUS.replace("CL * exp(ETA_CL)", "CL * WT * exp(ETA_CL)");
    let analysis = analyze(&text, 1);
    let found = errors(&analysis);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        (found[0].code.as_str(), found[0].range.text(&text)),
        ("undeclared_name", "WT")
    );
    let read = BOLUS.replace("CL * exp(ETA_CL)", "CL * covariate(WT) * exp(ETA_CL)");
    assert!(errors(&analyze(&read, 1)).is_empty());
}

#[test]
fn an_endpoint_unit_is_not_copied_to_a_state() {
    let analysis = analyze(TMDD, 1);
    let package = serde_json::to_value(analysis.package.as_ref().unwrap()).unwrap();
    let component = &package["scientific_model"]["components"][0];
    let units = component.get("state_units").and_then(|u| u.as_object());
    assert!(units.is_none_or(|u| u.is_empty()));
    assert!(analysis
        .diagnostics
        .iter()
        .any(|d| d.code == "unverified_unit"));
}

#[test]
fn a_network_weight_is_the_one_written_and_never_redrawn() {
    let text = export(&example("neural-covariate-effect")).unwrap();
    assert!(text.contains("seed 17"));
    let edited = text.replace("0.47570220130560115", "0.25");
    assert_ne!(edited, text);
    let package = analyze(&edited, 1).package.unwrap();
    let weight = package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "EFF_L1_W0_0")
        .unwrap();
    assert_eq!(weight.value, 0.25);
}

#[test]
fn a_shorthand_reports_the_value_it_resolved_to() {
    let text = BOLUS
        .replace("variance ETA_CL = 0.09", "sd ETA_CL = 0.3")
        .replace(
            "covariance ETA_CL, ETA_V = 0 ",
            "correlation ETA_CL, ETA_V = 0.5 ",
        );
    let analysis = analyze(&text, 1);
    let block = &analysis
        .package
        .as_ref()
        .unwrap()
        .scientific_model
        .random_effects[0];
    assert_eq!(block.covariance[0][0], 0.3 * 0.3);
    assert!((block.covariance[0][1] - 0.03).abs() < 1e-15);
    let notes: Vec<_> = analysis
        .diagnostics
        .iter()
        .filter(|d| d.code == "resolved_value")
        .collect();
    assert_eq!(notes.len(), 2);
    assert!(notes[0].message.contains("0.3") && notes[0].message.contains("0.09"));
}

// ---- drafts ---------------------------------------------------------------------------------

#[test]
fn a_slot_given_a_parameter_offers_the_individual_that_reads_it() {
    let text = BOLUS.replace("Clearance = CL_i", "Clearance = CL");
    let analysis = analyze(&text, 1);
    let found = errors(&analysis);
    assert_eq!(found.len(), 1, "{found:?}");
    let error = found[0];
    assert_eq!(error.code, "wrong_class");
    assert_eq!(
        error.range.start,
        text.find("Clearance = CL").unwrap() + "Clearance = ".len()
    );
    assert_eq!(error.range.text(&text), "CL");
    assert_eq!(error.suggestions.len(), 1);
    assert_eq!(error.suggestions[0].replacement, "CL_i");
    assert_eq!(error.related[0].range.text(&text), "CL");
    assert!(error.message.contains("individual parameter") && error.message.contains("line 4"));
}

#[test]
fn a_lost_parenthesis_costs_its_own_row_and_the_next_section_is_still_checked() {
    let text = BOLUS
        .replace("CL * exp(ETA_CL) [L/h]", "CL * exp(ETA_CL [L/h]")
        .replace("Volume = V_i", "Volume = V_j");
    let analysis = analyze(&text, 7);
    assert_eq!(analysis.version, 7);
    assert!(analysis.package.is_none() && analysis.compiled.is_none());
    let found: Vec<(&str, &str)> = errors(&analysis)
        .iter()
        .map(|d| (d.code.as_str(), d.range.text(&text)))
        .collect();
    assert_eq!(
        found,
        [("unclosed_bracket", "("), ("undeclared_name", "V_j")]
    );
    // The broken row still declares its name, so the slot that reads it is not blamed.
    let mended = analyze(BOLUS, 8);
    assert!(errors(&mended).is_empty());
}

#[test]
fn a_misspelled_field_word_and_heading_are_each_reported_once() {
    let text = BOLUS
        .replace("Residual parameters", "Residul parameters")
        .replace("Volume = V_i", "Volum = V_i")
        .replace("IV bolus", "IV bolos")
        .replace("proportional normal", "proportonal normal");
    let analysis = analyze(&text, 1);
    let found: Vec<(&str, &str, &str)> = errors(&analysis)
        .iter()
        .map(|d| {
            let offered = d.suggestions.first().map_or("", |s| s.replacement.as_str());
            (d.code.as_str(), d.range.text(&text), offered)
        })
        .collect();
    assert_eq!(
        found,
        [
            (
                "unknown_heading",
                "Residul parameters",
                "Residual parameters"
            ),
            ("missing_field", "Component PK", ""),
            ("unknown_word", "IV bolos", "IV bolus"),
            ("unknown_field", "Volum", "Volume"),
            ("unknown_word", "proportonal normal", "proportional normal"),
        ]
    );
}

#[test]
fn a_range_holds_through_tabs_unicode_and_lines() {
    let text = BOLUS.replace(
        "    CL_i = CL * exp(ETA_CL) [L/h]",
        "\tCL_i = CL *   # débit, µ\n\t\texp(ETA_CL +\n\t\tETA_KL) [L/h]",
    );
    let analysis = analyze(&text, 1);
    let found = errors(&analysis);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].range.start, text.find("ETA_KL").unwrap());
    assert_eq!(found[0].range.text(&text), "ETA_KL");
    assert_eq!(found[0].suggestions[0].replacement, "ETA_CL");
    let shown = found[0].render("draft.mantra", &text);
    assert!(
        shown.contains("\t\tETA_KL) [L/h]\n    \t\t^^^^^^\n"),
        "{shown}"
    );
}

#[test]
fn a_name_declared_twice_points_to_both_places() {
    let text = BOLUS.replace("    V  = 50  [L]   positive", "    CL = 50  [L]   positive");
    let analysis = analyze(&text, 1);
    let twice = errors(&analysis)
        .into_iter()
        .find(|d| d.code == "duplicate_declaration")
        .unwrap()
        .clone();
    assert_eq!(twice.related[0].range.start, text.find("CL = 5 ").unwrap());
    assert!(twice.range.start > twice.related[0].range.start);
    let derivative = TMDD.replace("    d(AP)/dt = K12", "    d(A)/dt = K12");
    let codes: Vec<String> = errors(&analyze(&derivative, 1))
        .iter()
        .map(|d| d.code.clone())
        .collect();
    assert_eq!(codes, ["missing_derivative", "duplicate_derivative"]);
}

#[test]
fn a_compiler_refusal_is_placed_at_the_declaration_it_names() {
    let text = BOLUS.replace("exp(ETA_V)  [L]", "exp(ETA_V)  [h]");
    let analysis = analyze(&text, 1);
    let found = errors(&analysis);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].code, "compiler");
    assert!(
        found[0].range.text(&text).contains("V_i"),
        "{}",
        found[0].render("d", &text)
    );
}

#[test]
fn a_misspelled_parameter_of_a_mixture_is_refused_and_never_a_panic() {
    let text = export(&example("zero-inflated-counts")).unwrap();
    let analysis = analyze(&text.replace("lambda = ", "lamda = "), 1);
    let found = errors(&analysis);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].code, "compiler");
    assert!(
        found[0].message.contains("unknown parameter lamda"),
        "{}",
        found[0].message
    );
}

/// The capabilities have one older spelling, and a document says them once.
#[test]
fn capabilities_are_said_once_by_either_name() {
    let heading = BOLUS.lines().next().unwrap();
    let with = |rows: &str| BOLUS.replacen(heading, &format!("{heading}\n{rows}"), 1);
    let digests: Vec<String> = ["Capabilities", "Requires"]
        .map(|word| digest(&with(&format!("    {word} = nothing"))))
        .into();
    assert_eq!(digests[0], digests[1]);
    assert_ne!(digests[0], digest(BOLUS));
    let agreeing = with("    Capabilities = nothing\n    Requires = nothing");
    assert_eq!(digests[0], digest(&agreeing));
    let both = with("    Capabilities = nothing\n    Requires = iiv.lognormal");
    let analysis = analyze(&both, 1);
    let found = errors(&analysis);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].code, "duplicate_field");
    assert!(both[..found[0].range.start].ends_with("nothing\n    "));
}

/// What a package carries beside its model, in every shape JSON has.
#[test]
fn metadata_reads_back_whole() {
    let mut package = example("one-compartment-iv-bolus");
    let plain = package.canonical_digest().unwrap();
    let notes: Vec<serde_json::Value> = (0..12)
        .map(|i| serde_json::json!({"at": -1.5e-7 * f64::from(i), "why": "a # b = c, \"[d]\""}))
        .collect();
    for (name, value) in [
        ("role", serde_json::json!("simple-population-initial")),
        ("tier", serde_json::json!(4)),
        (
            "a name",
            serde_json::json!({"x": [], "y": {}, "z": null, "odd key": [true, [0.1]]}),
        ),
        ("notes", serde_json::json!(notes)),
        ("Outputs", serde_json::json!("d\u{e9}bit\n\ttwo lines")),
    ] {
        package.extensions.insert(name.into(), value);
    }
    let text = export(&package).unwrap();
    assert!(text.contains("\nPackage metadata\n"), "{text}");
    assert_eq!(format(&text).text, text);
    assert_eq!(digest(&text), package.canonical_digest().unwrap());
    // It is part of the package and no part of the model.
    assert_ne!(digest(&text), plain);
    let hash = analyze(&text, 1).compiled.unwrap().semantic_hash;
    assert_eq!(hash, package.semantic_hash().unwrap());
}

#[test]
fn metadata_given_twice_or_not_as_json_is_an_error_in_its_place() {
    let text = export(&example("one-compartment-iv-bolus")).unwrap();
    let rows = "\nPackage metadata\n    a = 1\n    a = 2\n    b = plain words\n    \
                c = {\"x\": 1, \"x\": 2}\n";
    let text = text + rows;
    let analysis = analyze(&text, 1);
    let found: Vec<(&str, &str)> = errors(&analysis)
        .iter()
        .map(|d| (d.code.as_str(), d.range.text(&text)))
        .collect();
    assert_eq!(
        found,
        [
            ("duplicate_field", "a"),
            ("metadata", "plain words"),
            ("metadata", "{\"x\": 1, \"x\": 2}"),
        ]
    );
    assert!(errors(&analysis)[2].message.contains("`x` is given twice"));
}

#[test]
fn an_embedded_data_binding_is_refused_by_path() {
    let mut value = serde_json::to_value(example("one-compartment-iv-bolus")).unwrap();
    value["data_bindings"] = serde_json::json!([{
        "id": "csv", "subject": "ID", "time": "TIME", "event": "EVID", "amount": "AMT",
        "observation": "DV"
    }]);
    let package: ModelPackage = serde_json::from_value(value).unwrap();
    assert_eq!(export(&package).unwrap_err().path, "data_bindings");
}

// ---- the formatter --------------------------------------------------------------------------

/// `text` with everything from `from` up to `to`, or to its end, replaced.
fn replaced(text: &str, from: &str, to: &str, with: &str) -> String {
    let start = text.find(from).unwrap_or_else(|| panic!("no {from}"));
    let end = text[start..].find(to).map_or(text.len(), |i| start + i);
    format!("{}{with}{}", &text[..start], &text[end..])
}

/// Occasions written by hand, in another order and case than an export's, with comments.
#[test]
fn hand_written_occasion_variability_is_the_committed_package() {
    let original = example("iov-occasions");
    let text = export(&original).unwrap();
    let hand = replaced(
        &text,
        "Variability IOV",
        "Individual parameters",
        "variability IOV
  # one draw a dosing occasion
  sharing = Independent
  level = occasion      # not a period
  starts at = each   dose
  before first = reject
  structure = dense
  sd KAPPA_CL = 0.2
  variance KAPPA_KA = 0.09
  covariance KAPPA_CL, KAPPA_KA = 0
",
    );
    assert_ne!(hand, text);
    assert_eq!(
        analyze(&hand, 1)
            .package
            .unwrap()
            .canonical_digest()
            .unwrap(),
        {
            let mut expected = original.clone();
            // An SD of 0.2 is the variance 0.2 * 0.2, which is not 0.04 to the bit.
            expected.scientific_model.random_effects[1].covariance[0][0] = 0.2 * 0.2;
            expected.canonical_digest().unwrap()
        }
    );
    let level = |rows: &str| {
        let text = text.replace("    Starts at = each dose\n", rows);
        let package = analyze(&text, 1)
            .package
            .map(|p| serde_json::to_value(p).unwrap());
        package.map(|p| p["scientific_model"]["random_effects"][1]["level"].clone())
    };
    let trigger = |rows: &str| level(rows).unwrap()["occasion"]["trigger"].clone();
    assert_eq!(
        trigger("    Starts at = every 2 doses\n"),
        serde_json::json!({"kind": "dose", "every_nth": 2})
    );
    // Every record of a series, and only those whose value differs, are two rules.
    assert_eq!(
        trigger("    Starts at = each record of VISIT\n"),
        serde_json::json!({"kind": "series_occurrence", "series": "VISIT"})
    );
    assert_eq!(
        trigger("    Starts at = each change of VISIT\n"),
        serde_json::json!({"kind": "series_change", "series": "VISIT"})
    );
    assert!(level("").is_none());
}

#[test]
fn a_hand_written_mixture_is_the_committed_package() {
    let original = example("population-mixture");
    let text = export(&original).unwrap();
    let hand = replaced(
        &text,
        "Population mixture",
        "\0",
        "Population mixture PHENOTYPE
    # poor metabolizers are the fourth part
    Class EM = 0.75
    Class PM = 0.25
    Weights  = estimated
",
    )
    .replace("PM = CL_PM", "otherwise = CL_PM");
    assert_ne!(hand, text);
    assert_eq!(digest(&hand), original.canonical_digest().unwrap());

    // A weight belongs to its class, whatever the order; the classes keep theirs.
    let swapped = text.replace("    Class EM = 0.75\n", "").replace(
        "    Class PM = 0.25\n",
        "    Class PM = 0.25\n    Class EM = 0.75\n",
    );
    let package = serde_json::to_value(analyze(&swapped, 1).package.unwrap()).unwrap();
    let mixture = &package["scientific_model"]["population_mixture"];
    assert_eq!(mixture["classes"][0]["id"], "PM");
    assert_eq!(
        mixture["weights"]["initial"],
        serde_json::json!([0.25, 0.75])
    );

    // A class's own covariance goes to that class and that block.
    let own = format!("{text}    Class PM covariance of IIV = [[1, 0, 0], [0, 2, 0], [0, 0, 3]]\n");
    let package = analyze(&own, 1).package.unwrap();
    let classes = &package
        .scientific_model
        .population_mixture
        .as_ref()
        .unwrap()
        .classes;
    assert!(classes[0].random_effect_covariance_overrides.is_empty());
    assert_eq!(
        classes[1]
            .random_effect_covariance_overrides
            .values()
            .next()
            .unwrap()[1][1],
        2.0
    );
    assert!(export(&package)
        .unwrap()
        .contains("Class PM covariance of IIV = "));
}

/// The shared chain as issue #503 sketches it: a sub-heading for each table of logits.
#[test]
fn a_hand_written_hidden_chain_is_the_committed_package() {
    let original = example("hmm-fev1-pro-bivariate");
    let text = export(&original).unwrap();
    let hand = replaced(
        &text,
        "Hidden Markov chain",
        "Observe",
        "Hidden Markov chain copd
    States = remission, exacerbation
    # where a subject starts
    Initial logits:   # relative to remission
        remission = reference
        # the only free one
        exacerbation = PI_E
    Transition logits from remission
    remission = reference
    exacerbation = T_RE + ETA_RE - SLP * covariate(TRT)  # treated less often
    transition logits from exacerbation
        remission = T_ER
        exacerbation = reference
    Correlation FEV1, PRO
        remission = RHO_R
        exacerbation = RHO_E

",
    );
    assert_eq!(digest(&hand), original.canonical_digest().unwrap());
    let laid = format(&hand);
    assert!(laid.kept.is_empty());
    assert_eq!(format(&laid.text).text, laid.text);
    let comments = |text: &str| text.matches('#').count();
    assert_eq!((comments(&hand), comments(&laid.text)), (4, 4));
    assert!(
        laid.text.contains(
            "
    # where a subject starts
    Initial logits  # relative to remission
        remission = reference
        # the only free one
        exacerbation = PI_E

    Transition logits from remission
        remission    = reference
        exacerbation = T_RE + ETA_RE - SLP * covariate(TRT)  # treated less often

    Transition logits from exacerbation
"
        ),
        "{}",
        laid.text
    );
    assert_eq!(digest(&laid.text), original.canonical_digest().unwrap());
}

/// Each mistake in a rare section is reported once, at what is wrong, and never read as
/// something else.
#[test]
fn a_mistake_in_a_rare_section_is_placed_and_never_guessed() {
    let iov = export(&example("iov-occasions")).unwrap();
    let mixture = export(&example("population-mixture")).unwrap();
    let chain = export(&example("hmm-fev1-pro-bivariate")).unwrap();
    let network = export(&example("neural-covariate-effect")).unwrap();
    for (text, from, to, code, at) in [
        (
            &iov,
            "Before first = reject",
            "Before first = rejct",
            "unknown_word",
            "rejct",
        ),
        (
            &iov,
            "Starts at = each dose",
            "Starts at = each dse",
            "unknown_word",
            "each dse",
        ),
        (
            &iov,
            "Starts at = each dose",
            "Start = each dose",
            "unknown_field",
            "Start",
        ),
        (
            &iov,
            "Starts at = each dose",
            "Starts at = each dose\n    Starts at = every 2 doses",
            "duplicate_field",
            "Starts at",
        ),
        (
            &mixture,
            "Class PM = 0.25",
            "Class PM = a",
            "not_a_number",
            "a",
        ),
        (
            &mixture,
            "Class PM = 0.25",
            "Class EM = 0.25",
            "duplicate_field",
            "Class EM",
        ),
        (
            &chain,
            "= PI_E",
            "= PI_E + ETA_XX",
            "undeclared_name",
            "ETA_XX",
        ),
        (&chain, "Emissions", "Emision", "not_a_row", "Emision"),
        (
            &network,
            "dense 4 tanh",
            "dense 4 tan",
            "unknown_word",
            "tan",
        ),
        (&network, "center 70", "center x", "not_a_number", "x"),
    ] {
        assert!(text.contains(from), "no {from}");
        let wrong = text.replacen(from, to, 1);
        let analysis = analyze(&wrong, 1);
        let found = errors(&analysis);
        let first = found.iter().find(|d| d.code == code);
        let ranges: Vec<_> = found
            .iter()
            .map(|d| (&d.code, d.range.text(&wrong)))
            .collect();
        assert_eq!(
            first.map(|d| d.range.text(&wrong)),
            Some(at),
            "{to}: {ranges:?}"
        );
        assert!(analysis.package.is_none(), "{to}");
    }
    // A row that is missing is named as a person would write it.
    for (text, row, name) in [
        (&iov, "    Sharing = independent\n", "`Sharing`"),
        (&iov, "    Before first = reject\n", "`Before first`"),
        (&chain, "    Initial logits\n", "`Initial logits`"),
    ] {
        let wrong = text.replacen(row, "", 1);
        let analysis = analyze(&wrong, 1);
        let messages: Vec<&str> = errors(&analysis)
            .iter()
            .map(|d| d.message.as_str())
            .collect();
        assert!(messages.iter().any(|m| m.contains(name)), "{messages:?}");
    }
    for (text, from, to, offered) in [
        (&iov, "Before first", "Before frist", "Before first"),
        (&chain, "Initial logits", "Initial logit", "Initial logits"),
        (
            &chain,
            "Correlation FEV1, PRO",
            "Corelation FEV1, PRO",
            "Correlation FEV1, PRO",
        ),
    ] {
        let wrong = text.replacen(from, to, 1);
        let analysis = analyze(&wrong, 1);
        let mut offers = analysis.diagnostics.iter().flat_map(|d| &d.suggestions);
        assert!(offers.any(|s| s.replacement == offered), "{to}");
    }
    // A choice by class names every class, or ends with `otherwise`.
    let wrong = mixture.replace("(EM = CL_EM, PM = CL_PM)", "(EM = CL_EM)");
    assert!(!errors(&analyze(&wrong, 1)).is_empty());
    // A sub-heading belongs to a section that has some.
    let wrong = iov.replace("Structure = dense", "Structure = dense\n    Emissions");
    assert!(!errors(&analyze(&wrong, 1)).is_empty());
}

#[test]
fn a_document_is_laid_out_and_its_comments_stay_with_their_rows() {
    let text = "\
model  m
# about the parameters
structural PARAMETERS
# clearance
CL=5[L/h] positive # typical


KEL = 10 [1/h]   between 0 and 100
individual parameters
A=-3*CL-KEL^ - 2 [1]
B = (CL + # inside
  KEL) [1]
C = (CL
# last
";
    let expected = "\
Model m

# about the parameters
Structural parameters
    # clearance
    CL = 5 [L/h] positive  # typical

    KEL = 10 [1/h] between 0 and 100

Individual parameters
    A = -3 * CL - KEL ^ - 2 [1]
B = (CL + # inside
  KEL) [1]
C = (CL
    # last
";
    let once = format(text);
    assert_eq!(once.text, expected);
    assert_eq!(once.kept.len(), 2);
    assert_eq!(format(&once.text).text, expected);
}

/// Every committed example as a document, with its name, and the rare sections' fixtures.
fn library() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = std::fs::read_dir(models())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("model.json").is_file())
        .map(|path| {
            let slug = path.file_name().unwrap().to_str().unwrap().to_string();
            let text = export(&example(&slug)).unwrap();
            (slug, text)
        })
        .collect();
    // The library has few examples of the rare sections; these fixtures have the rest.
    let root = models().join("../..");
    for path in [
        "fixtures/one_compartment_oral_iov_lumped_and_occasion_block.model.json",
        "fixtures/one_compartment_oral_segmented_iov.model.json",
        "fixtures/mammillary_complex_routes_iv.model.json",
        "fixtures/hidden_markov_fev1_emission_treatment.model.json",
        "validation/model_composition/fixtures/cavg_ss_driven_monolith.model.json",
        "validation/differential_classes/fixtures/dde/delayed_inhibition.model.json",
        "validation/model_reduction/fixtures/fast_equilibrium.model.json",
    ] {
        let bytes = std::fs::read(root.join(path)).unwrap();
        let mut loaded = load_model_package(&bytes).unwrap();
        loaded.package.extensions.clear();
        out.push((path.into(), export(&loaded.package).unwrap()));
    }
    out.sort();
    assert!(out.len() >= 56);
    out
}

#[test]
fn a_squeezed_document_is_laid_out_as_its_export() {
    let without_blanks = |text: &str| -> String {
        text.lines()
            .filter(|l| !l.is_empty())
            .map(|l| format!("{l}\n"))
            .collect()
    };
    for (slug, text) in library() {
        let squeezed: String = text
            .lines()
            .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" ") + "\n")
            .collect();
        assert_ne!(squeezed, text);
        assert_eq!(
            without_blanks(&format(&squeezed).text),
            without_blanks(&text),
            "{slug}"
        );
    }
}

/// Damages every document in one way at evenly spread places. Reading must not panic, ranges
/// must lie on characters inside the text, and formatting must settle at once and move only space.
fn survives(damage: impl Fn(&str, usize) -> String) {
    const PLACES: usize = 20;
    let words = |text: &str| -> String { text.chars().filter(|c| !c.is_whitespace()).collect() };
    for (slug, text) in library() {
        for k in 0..PLACES {
            let mut at = text.len() * (2 * k + 1) / (2 * PLACES);
            while !text.is_char_boundary(at) {
                at += 1;
            }
            let damaged = damage(&text, at);
            let analysis = analyze(&damaged, k as i64);
            for d in &analysis.diagnostics {
                let _ = d.range.text(&damaged);
                let _ = d.render(&slug, &damaged);
            }
            assert!(analysis.compiled.is_none() || !analysis.has_errors());
            let once = format(&damaged);
            assert_eq!(
                format(&once.text).text,
                once.text,
                "{slug} at {at}: not settled"
            );
            let (a, b) = (
                words(&damaged).to_lowercase(),
                words(&once.text).to_lowercase(),
            );
            // A formatted heading drops its optional colon and nothing else changes.
            assert_eq!(a, b, "{slug} at {at}: more than space moved");
        }
    }
}

#[test]
fn a_row_no_section_takes_is_never_dropped_in_silence() {
    for (name, text) in library() {
        let document = analyze(&text, 1).document;
        for item in &document.items {
            let Item::Heading(line) = item else { continue };
            for row in ["State ZZ", "Dose into ZZ", "Emissions ZZ", "ZZ", "ZZ = 1"] {
                let end = line.range.end;
                let strayed = format!("{}\n    {row}{}", &text[..end], &text[end..]);
                let analysis = analyze(&strayed, 1);
                let read = analysis
                    .package
                    .is_some_and(|package| serde_json::to_string(&package).unwrap().contains("ZZ"));
                assert!(
                    read || !errors(&analyze(&strayed, 1)).is_empty(),
                    "{name}: `{row}` under `{}` says nothing",
                    line.range.text(&text)
                );
            }
        }
    }
}

#[test]
fn a_document_cut_short_is_still_read() {
    survives(|text, at| text[..at].to_string());
}

#[test]
fn a_document_with_a_character_lost_is_still_read() {
    survives(|text, at| {
        let next = text[at..].chars().next().map_or(0, char::len_utf8);
        format!("{}{}", &text[..at], &text[at + next..])
    });
}

#[test]
fn a_document_with_a_stray_mark_is_still_read() {
    survives(|text, at| {
        let mark = ["(", ")", "=", "[", "\"", "\n", "é", ",", "- ", "#"][at % 10];
        format!("{}{mark}{}", &text[..at], &text[at..])
    });
}

#[test]
fn a_document_with_a_line_lost_is_still_read() {
    survives(|text, at| {
        let start = text[..at].rfind('\n').map_or(0, |i| i + 1);
        let end = text[at..].find('\n').map_or(text.len(), |i| at + i + 1);
        format!("{}{}", &text[..start], &text[end..])
    });
}

#[test]
fn nothing_at_all_is_a_document_without_a_model() {
    for text in [
        "",
        "\n\n",
        "# only a comment",
        "=",
        " = 3\n",
        "Model",
        "Model\n = \n",
    ] {
        let analysis = analyze(text, 1);
        assert!(analysis.has_errors(), "{text:?}");
        assert_eq!(format(&format(text).text).text, format(text).text);
    }
}
