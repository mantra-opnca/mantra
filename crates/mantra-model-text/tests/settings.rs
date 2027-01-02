//! Every setting a `Fit settings` section may give: what each takes, what it gives `mantra fit`,
//! and which may not stand together.

use std::path::Path;

use mantra_model::held::HeldParameterRequest;
use mantra_model::{load_model_package, ModelPackage};
use mantra_model_text::{
    analyze, export, export_analysis, BuildRefusal, Construction, Expansion, FitInputs, Host,
    Override, Setting, Takes, DEFAULT_SET, NOT_SETTINGS, SETTINGS,
};
use serde_json::{json, Value};

fn bolus() -> ModelPackage {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/models/one-compartment-iv-bolus/model.json");
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
}

/// A program that runs no recipe and takes every prior as it is.
struct Plain;

impl Host for Plain {
    fn prior(
        &self,
        _: &ModelPackage,
        _: Option<&HeldParameterRequest>,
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
        _: &ModelPackage,
        _: &Value,
        _: Option<&str>,
    ) -> Result<Construction, String> {
        Err("no construction".into())
    }
}

/// The words of a command that `rows` stand for, or what is wrong with them.
fn words(rows: &str) -> Result<Vec<String>, Vec<String>> {
    let text = format!("{}\nFit settings\n{rows}", export(&bolus()).unwrap());
    let analysis = analyze(&text, 1);
    let found: Vec<String> = analysis
        .check_builds(&Plain)
        .iter()
        .map(|d| d.message.clone())
        .collect();
    match analysis.build(None, &Plain) {
        Ok(built) => {
            let words = |e: &mantra_model_text::Effective| e.words(|path| format!("at/{path}"));
            Ok(built.settings.values.iter().flat_map(words).collect())
        }
        Err(BuildRefusal::Findings(_)) => Err(found),
        Err(BuildRefusal::Selection(message)) => panic!("{message}"),
    }
}

fn of(flag: &str) -> &'static Setting {
    Setting::of_flag(flag).unwrap_or_else(|| panic!("no setting {flag}"))
}

#[test]
fn a_value_of_every_kind_is_what_the_flag_is_given_and_no_other_is_read() {
    for setting in SETTINGS {
        let (name, flag) = (setting.name, format!("--{}", setting.flag));
        // Each value a document may have with the words after the flag; none, no flag at all.
        let (good, bad): (Vec<(String, Option<&str>)>, Vec<&str>) = match setting.takes {
            Takes::Word(all) => (
                all.iter().map(|w| (w.to_string(), Some(*w))).collect(),
                vec!["nonesuch", "1"],
            ),
            Takes::Count(least) => (
                vec![("7".into(), Some("7"))],
                if least > 0 {
                    vec!["0", "-1", "1.5"]
                } else {
                    vec!["-1", "many"]
                },
            ),
            Takes::Number(_, high) if high.is_finite() => {
                (vec![("1e-3".into(), Some("1e-3"))], vec!["2", "0", "small"])
            }
            Takes::Number(low, _) => (
                vec![("0.5".into(), Some("0.5"))],
                if low.is_finite() {
                    vec!["0", "nan"]
                } else {
                    vec!["low"]
                },
            ),
            Takes::WordOrNumber(all) => (
                vec![(all[0].into(), Some(all[0])), ("0.5".into(), Some("0.5"))],
                vec!["0", "never"],
            ),
            Takes::Counts => (vec![("20, 5".into(), Some("20,5"))], vec!["20", "20, x"]),
            Takes::Switch => (
                vec![("yes".into(), Some("")), ("no".into(), None)],
                vec!["true"],
            ),
            Takes::YesNo => (
                vec![("yes".into(), Some("true")), ("no".into(), Some("false"))],
                vec!["1"],
            ),
            Takes::Only(word) => (
                vec![(word.into(), Some("")), (DEFAULT_SET.into(), None)],
                vec!["yes"],
            ),
            Takes::ByName => (Vec::new(), vec!["0.5"]),
            Takes::File | Takes::Files => (
                vec![("\"a b.json\"".into(), Some("at/a b.json"))],
                vec!["a.json", "\"\""],
            ),
        };
        for (value, after) in good {
            // What a value needs beside it is the next test's.
            let beside = match setting.flag {
                "agq-grid-factor" | "agq-anchor" => "    Quadrature nodes = 3\n",
                "variational-step-check" => "    Variational request = \"v.json\"\n",
                _ => "",
            };
            let said = words(&format!("{beside}    {name} = {value}\n"))
                .unwrap_or_else(|why| panic!("{name} = {value}: {why:?}"));
            let at = said.iter().position(|w| *w == flag);
            match after {
                None => assert_eq!(at, None, "{name} = {value}"),
                Some("") => assert!(at.is_some(), "{name} = {value}: {said:?}"),
                Some(after) => assert_eq!(said[at.expect("the flag") + 1], after, "{name}"),
            }
        }
        for value in bad {
            let why = words(&format!("    {name} = {value}\n")).expect_err(name);
            assert_eq!(why.len(), 1, "{name} = {value}: {why:?}");
            assert!(why[0].contains(&format!("`{name}")), "{why:?}");
        }
    }
}

#[test]
fn a_setting_for_a_name_has_it_in_its_key() {
    let rows = "    ODE state tolerance GUT = 1e-6\n    ODE state tolerance \"a b\" = 1e-5\n";
    assert_eq!(
        words(rows).unwrap(),
        [
            "--generic-ode-state-atol",
            "GUT=1e-6",
            "--generic-ode-state-atol",
            "a b=1e-5"
        ]
    );
    let why = words("    ODE state tolerance GUT = 0\n").unwrap_err();
    assert!(why[0].contains("a positive number"), "{why:?}");
}

#[test]
fn a_flag_is_no_key_and_says_what_is() {
    let why = words("    --agq-nodes = 3\n").unwrap_err();
    assert!(
        why[0].contains("by its name, `Quadrature nodes`"),
        "{why:?}"
    );
    for (flag, reason) in NOT_SETTINGS {
        let why = words(&format!("    {flag} = 3\n")).unwrap_err();
        assert!(why[0].contains(reason), "{flag}: {why:?}");
    }
}

#[test]
fn settings_that_cannot_hold_together_are_named_with_who_gave_them() {
    for (rows, says) in [
        (
            "    ODE solver = per_fit\n    ODE value solver = tsit45\n",
            "leaves the solver to the fit",
        ),
        (
            "    Uncertainty draws = 5\n    Uncertainty = none\n",
            "what the other leaves out",
        ),
        (
            "    Expected curvature = yes\n    Quadrature nodes = 3\n",
            "two different objectives",
        ),
        (
            "    Stage request = \"s.json\"\n    Max iterations = 9\n",
            "states the optimizer",
        ),
        (
            "    Quadrature anchor = prior-floored\n",
            "goes with `Quadrature nodes`, which is not given",
        ),
        (
            "    Variational step check = same-draws\n",
            "goes with `Variational request`, which is not given",
        ),
    ] {
        let why = words(rows).expect_err(rows);
        assert_eq!(why.len(), 1, "{rows}: {why:?}");
        assert!(why[0].contains(says), "{rows}: {why:?}");
        if rows.matches('=').count() == 2 {
            assert_eq!(why[0].matches("(common settings)").count(), 2, "{why:?}");
        }
    }
}

/// A run's flags written as rows say the same flags when they are read again.
#[test]
fn the_flags_of_a_fit_are_written_as_rows_and_read_back() {
    let given = |flag: &str, values: &[&str]| Override {
        flag: of(flag).flag.into(),
        values: values.iter().map(|v| v.to_string()).collect(),
    };
    let settings = vec![
        given("block-schedule", &["20,5"]),
        given("plateau-step-gate", &["none"]),
        given("no-uncertainty", &[""]),
        given("exclude-zero-variance-records", &[""]),
        given("generic-ode-state-atol", &["GUT=1e-6", "a b=1e-5"]),
        given("retry-captured-subjects", &["false"]),
        given("output-trace-request", &["a.json", "b.json"]),
    ];
    let inputs = FitInputs {
        settings,
        events: Some("data/events.json".into()),
        ..FitInputs::default()
    };
    let text = export_analysis(&bolus(), &inputs, &Plain).unwrap();
    for row in [
        "Block schedule = 20, 5",
        "Uncertainty = none",
        "Exclude zero variance records = yes",
        "ODE state tolerance GUT = 1e-6",
        "ODE state tolerance \"a b\" = 1e-5",
        "Retry captured subjects = no",
        "Output trace request = \"b.json\"",
        "Events = \"data/events.json\"",
    ] {
        let squeezed: Vec<&str> = text.split_whitespace().collect();
        assert!(squeezed.join(" ").contains(row), "{row}: {text}");
    }
    // What no row can say is refused by its path.
    for (inputs, path) in [
        (
            FitInputs {
                settings: vec![Override {
                    flag: "latent-seed".into(),
                    values: vec!["run".into()],
                }],
                ..FitInputs::default()
            },
            "settings.latent-seed",
        ),
        (
            FitInputs {
                prior: Some(json!({"factors": [], "colour": 3})),
                ..FitInputs::default()
            },
            "colour",
        ),
    ] {
        let refused = export_analysis(&bolus(), &inputs, &Plain).unwrap_err();
        assert!(refused.to_string().contains(path), "{refused}");
    }
}
