//! What a model's document says of a row or a section it cannot take: the code, and the words that
//! tell an author what to write.

use std::path::Path;

use mantra_model::load_model_package;
use mantra_model_text::{
    analyze, difference, export, Child, Construction, Expansion, Host, Severity, LANGUAGE_VERSION,
};
use serde_json::Value;

fn example(slug: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/models")
        .join(slug)
        .join("model.json");
    export(
        &load_model_package(&std::fs::read(path).unwrap())
            .unwrap()
            .package,
    )
    .unwrap()
}

/// A program that has no files and runs nothing.
struct Nothing;

impl Host for Nothing {
    fn prior(
        &self,
        _: &mantra_model::ModelPackage,
        _: Option<&mantra_model::held::HeldParameterRequest>,
        document: &Value,
    ) -> Result<Value, String> {
        Ok(document.clone())
    }
    fn expand(&self, _: &str) -> Result<Expansion, String> {
        Err("no source".into())
    }
    fn has_events(&self) -> bool {
        false
    }
    fn construct_frem(
        &self,
        _: &mantra_model::ModelPackage,
        _: &Value,
        _: Option<&str>,
    ) -> Result<Construction, String> {
        Err("no construction".into())
    }
    fn child(&self, path: &str) -> Result<Child, String> {
        Err(format!("{path} is not here"))
    }
}

/// Each error of a document: its code, and its words.
fn errors(text: &str) -> Vec<(String, String)> {
    let analysis = analyze(text, 1);
    let beside = analysis.check_builds(&Nothing);
    let all = analysis.diagnostics.iter().chain(&beside);
    all.filter(|d| d.severity == Severity::Error)
        .map(|d| (d.code.clone(), d.message.clone()))
        .collect()
}

/// Holds each change of `text` to a code and words; every miss is listed.
fn hold(text: &str, cases: &[(&str, &str, &str, &str)]) {
    assert_eq!(errors(text), [], "the document itself is good");
    let mut missed = Vec::new();
    for (from, to, code, says) in cases {
        let wrong = if from.is_empty() {
            format!("{text}{to}")
        } else {
            assert!(text.contains(from), "no {from} in {text}");
            text.replacen(from, to, 1)
        };
        let found = errors(&wrong);
        if !found.iter().any(|(c, m)| c == code && m.contains(says)) {
            missed.push(format!("{to:?}\n  wants {code}: {says}\n  has {found:#?}"));
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

#[test]
fn a_model_says_what_its_rows_take() {
    let text = example("one-compartment-iv-bolus");
    let model = text.lines().next().unwrap();
    let version = format!("{model}\n    Language = {LANGUAGE_VERSION}0\n");
    hold(
        &text,
        &[
            (
                model,
                &version,
                "language_version",
                "reads language version",
            ),
            (
                "",
                "\nModel another\n",
                "duplicate_model",
                "a document says one model",
            ),
            ("= 5 ", "= ", "missing_value", "goes before the unit"),
            (
                "covariance ETA_CL, ETA_V",
                "covariance ETA_CL",
                "covariance",
                "is between two effects",
            ),
            (
                "covariance ETA_CL, ETA_V = 0",
                "Other covariances = 1",
                "covariance",
                "can only be 0",
            ),
            (
                "    variance ETA_V  ",
                "    # ",
                "undeclared_name",
                "no effect of this block",
            ),
            (
                "    covariance ETA_CL, ETA_V = 0",
                "    covariance ETA_CL, ETA_V = 0\n    covariance ETA_V, ETA_CL = 0.1",
                "duplicate_field",
                "twice",
            ),
            (
                "Unit = mg/L",
                "Unit = mg/L\n    Unit = mg/L",
                "duplicate_field",
                "twice",
            ),
            (
                "",
                "\nFit settings\n",
                "missing_field",
                "`Max iterations = 100`",
            ),
            ("", "\nData\n", "missing_field", "`Events = \"PATH\"`"),
        ],
    );
}

#[test]
fn trajectories_and_equations_say_what_their_rows_take() {
    hold(
        &example("claret-tumor-size"),
        &[
            (
                "EXPO imputation = step forward",
                "EXPO imputation = step forward\n    EXPO imputation = step forward",
                "duplicate_field",
                "has an imputation already",
            ),
            (
                "EXPO imputation",
                "EXPO impute",
                "unknown_field",
                "`impute` is no field here",
            ),
            (
                "Initial R = 1",
                "Initial R = 1\n    Initial R = 2",
                "duplicate_field",
                "starts at two values",
            ),
        ],
    );
}

const EXPANSION: &str = "
Expand model mixed
    Base = one-compartment-iv-bolus

    Call lab.iiv as a
        Changes = CL
        size = 0.9 [L/h]

Build mixed
    Expand model = mixed
";

const FREM: &str = "
Construct FREM f
    Covariate WT = log, reference 70 [kg]
    Covariate AGE = identity, reference 40
    Categorical SEX = threshold, reference F
    Targets = ETA_CL

Build f
    Construct FREM = f
";

#[test]
fn a_recipe_says_what_its_rows_take() {
    let base = example("one-compartment-iv-bolus");
    hold(
        &format!("{base}{EXPANSION}"),
        &[
            (
                "Call lab.iiv as a",
                "Call lab.iiv",
                "unreadable",
                "`Call MODULE as NAME`",
            ),
            (
                "\nBuild mixed",
                "\n    Call lab.pk as a\n\nBuild mixed",
                "duplicate_field",
                "two calls are named `a`",
            ),
            (
                "Base = one-compartment-iv-bolus",
                "Basis = x",
                "unknown_field",
                "Basis",
            ),
            (
                "Base = one-compartment-iv-bolus",
                "Base = one-compartment-iv-bolus\n    Source = \"s.json\"",
                "recipe",
                "leave `Source` out",
            ),
            (
                "Base = one-compartment-iv-bolus",
                "Base = other",
                "undeclared_name",
                "and `other` is not it",
            ),
            (
                "",
                "\nExpand model bare\n",
                "missing_field",
                "needs `Source`",
            ),
            (
                "size = 0.9 [L/h]",
                "size = [1, 2]",
                "unreadable",
                "an argument is a number",
            ),
            (
                "Expand model = mixed",
                "Expand model = mixd",
                "unknown_section",
                "mixd",
            ),
        ],
    );
    hold(
        &format!("{base}{FREM}"),
        &[
            ("reference 70", "reference x", "not_a_number", "x"),
            (
                "Targets = ETA_CL",
                "Targets = ETA_CL\n    Minimum cell subjects = few",
                "not_a_number",
                "`few` is not a whole number",
            ),
        ],
    );
}

#[test]
fn a_prior_and_a_hold_say_what_they_lack() {
    let base = example("one-compartment-iv-bolus");
    hold(
        &format!(
            "{base}\nHeld parameters h\n    Parameter = CL\n\nBuild b\n    Held parameters = h\n"
        ),
        &[
            (
                "Parameter = CL",
                "Covariance = ETA_CL",
                "covariance",
                "is between two effects",
            ),
            (
                "Parameter = CL",
                "Effects = ETA_CL, ETA_X",
                "held",
                "a random effect `ETA_X`",
            ),
            ("Build b", "Build b b", "heading_name", "written in quotes"),
            (
                "",
                "\nFit settings default\n    Max iterations = 3\n",
                "reserved_name",
                "use another name",
            ),
        ],
    );
}

#[test]
fn a_composition_says_what_its_rows_take() {
    // No model can be read here, so what is asked of each case is its own message.
    let text = "Composition pkpd\n    Model pk = \"pk.json\"\n    Model pd = \"pd.json\"\n    \
                Dose into pk\n    Connect pk.CP -> pd.CP_IN\n";
    for (from, to, code, says) in [
        (
            "    Model pk = \"pk.json\"\n    Model pd = \"pd.json\"\n",
            "",
            "missing_field",
            "a composition needs a row `Model NAME = \"PATH\"`",
        ),
        ("", "\nComposition other\n", "duplicate_model", "one"),
        (
            "Dose into pk",
            "Dose into pk\n    Colour = red",
            "unknown_field",
            "Colour",
        ),
        (
            "Dose into pk",
            "Dose into pk\n    Hash tox = \"sha256:0\"",
            "undeclared_name",
            "no child `tox`",
        ),
        (
            "",
            "\nExposure AUC\n    Sauce = pk.CP\n",
            "unknown_field",
            "Sauce",
        ),
        (
            "",
            "\nInputs\n    X = 3\n",
            "misplaced_section",
            "`Inputs` is a section of a model",
        ),
    ] {
        let wrong = match from {
            "" => format!("{text}{to}"),
            _ => text.replacen(from, to, 1),
        };
        let found = errors(&wrong);
        let said = found.iter().any(|(c, m)| c == code && m.contains(says));
        assert!(said, "{to}\n{found:#?}");
    }
}

#[test]
fn packages_that_differ_are_told_apart_by_path() {
    let of = |text: &str| serde_json::from_str::<Value>(text).unwrap();
    let a = of(r#"{"a": [1, {"b": 2}], "c": null}"#);
    for (b, path) in [
        (r#"{"a": [1, {"b": 2}], "c": null}"#, None),
        (r#"{"a": [1, {"b": 3}], "c": null}"#, Some("m.a[1].b")),
        (r#"{"a": [1], "c": null}"#, Some("m.a")),
        (r#"{"a": [1, {"b": 2}], "c": null, "d": 1}"#, Some("m.d")),
    ] {
        assert_eq!(difference(&a, &of(b), "m").as_deref(), path, "{b}");
    }
}
