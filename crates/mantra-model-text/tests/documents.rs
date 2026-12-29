//! Documents as a person writes them: whole ones, broken ones and damaged ones.

use std::path::{Path, PathBuf};

use mantra_model::{load_model_package, ModelPackage};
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
    assert!(text.contains("seed = 17"));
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

#[test]
fn a_composition_is_refused_by_name() {
    let analysis = analyze("Composition pkpd\n    Child pk = pk.mantra\n", 1);
    assert!(errors(&analysis).iter().any(|d| d.code == "unsupported"));
}

#[test]
fn a_package_with_an_extension_is_refused_by_path() {
    let mut value = serde_json::to_value(example("one-compartment-iv-bolus")).unwrap();
    value["extensions"] = serde_json::json!({"note": {"a": 1}});
    let package: ModelPackage = serde_json::from_value(value).unwrap();
    assert_eq!(export(&package).unwrap_err().path, "extensions");
}

// ---- the formatter --------------------------------------------------------------------------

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

/// Every committed example as a document, with its name.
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
    out.sort();
    assert!(out.len() >= 49);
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
