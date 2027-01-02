//! What a module may register, what an author's call of it must say, and what the module may answer.
//!
//! The shipped modules run in `mantra-cli`'s tests; the module here answers what each case gives it.

use std::path::Path;

use mantra_model::held::HeldParameterRequest;
use mantra_model::{load_model_package, ModelPackage};
use mantra_model_text::{
    analyze_in, export, extension_reference, format_in, Construction, Expansion, Extension, Host,
    Written,
};
use serde_json::{json, Value};

fn extension(change: impl Fn(&mut Value)) -> Extension {
    let mut said = json!({
        "id": "lab.dose", "version": "1.0.0", "description": "Lab shorthand",
        "declarations": [
            {
                "id": "effects", "description": "Parameters with an effect on the log",
                "heading": "Log parameters {group}", "within": "Individual parameters",
                "rows": [
                    {"name": "Unit", "key": "unit", "type": "unit"},
                    {"name": "Scale", "key": "scale", "type": "word", "words": ["log", "logit"],
                     "default": "log"},
                    {"name": "Power", "key": "power", "type": "number", "above": 0, "default": "1"},
                ],
                "table": {"columns": [
                    {"name": "Typical", "key": "typical", "type": "expression"},
                    {"name": "Effect", "key": "effect", "type": "name"},
                    {"name": "Order", "key": "order", "type": "integer", "minimum": 1,
                     "default": "1"},
                ]},
                "writes": ["CL_i", "State"],
            },
            {
                "id": "whole", "description": "A section of its own",
                "heading": "Lab section {name}",
                "rows": [{"name": "Typical", "key": "typical", "type": "expression"}],
                "writes": ["Individual parameters"],
            },
        ],
    });
    change(&mut said);
    serde_json::from_value(said).unwrap()
}

/// A program with the one module, which answers what it is told to.
struct Lab {
    extension: Extension,
    answer: Vec<Written>,
}

impl Host for Lab {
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
    fn extension(&self, id: &str) -> Result<Extension, String> {
        let known = (id == self.extension.id).then(|| self.extension.clone());
        known.ok_or("there is none".into())
    }
    fn expand_call(&self, _: &str, _: &str, _: &Value) -> Result<Vec<Written>, String> {
        Ok(self.answer.clone())
    }
}

fn written(lines: &[(&str, &str)]) -> Vec<Written> {
    let line = |(kind, text): &(&str, &str)| json!({"kind": kind, "text": text});
    let lines: Vec<Value> = lines.iter().map(line).collect();
    serde_json::from_value(json!(lines)).unwrap()
}

/// The bolus example with its clearance written as `call`.
fn document(call: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/models/one-compartment-iv-bolus/model.json");
    let package = load_model_package(&std::fs::read(path).unwrap()).unwrap();
    let text = export(&package.package).unwrap();
    let row = text
        .lines()
        .find(|l| l.trim_start().starts_with("CL_i"))
        .unwrap();
    let text = text.replacen(&format!("{row}\n"), call, 1);
    format!("Use DSL extension lab.dose\n\n{text}")
}

const CALL: &str = "    Log parameters CL\n        Unit = L/h\n        Typical, Effect\n        \
                    CL, ETA_CL\n";
const CORE: &[(&str, &str)] = &[("row", "CL_i = CL * exp(ETA_CL) [L/h]")];

/// The errors of a document, each with what it is at.
fn said(text: &str, answer: &[(&str, &str)]) -> Vec<(String, String, String)> {
    let host = Lab {
        extension: extension(|_| ()),
        answer: written(answer),
    };
    let analysis = analyze_in(text, 1, &host);
    let found = analysis.diagnostics.iter();
    let found = found.filter(|d| d.severity == mantra_model_text::Severity::Error);
    found
        .map(|d| (d.code.clone(), d.range.text(text).into(), d.message.clone()))
        .collect()
}

#[test]
fn a_registration_an_author_could_not_use_is_refused() {
    assert_eq!(extension(|_| ()).validate(), Ok(()));
    let first = |change: fn(&mut Value)| extension(|e| change(&mut e["declarations"][0]));
    for (wrong, says) in [
        (extension(|e| e["id"] = json!("lab dose")), "is not an id"),
        (
            extension(|e| e["declarations"] = json!([])),
            "registers no declaration",
        ),
        (
            extension(|e| e["declarations"][1]["id"] = json!("effects")),
            "given twice",
        ),
        (
            extension(|e| e["declarations"][1]["heading"] = json!("Log parameters of {x}")),
            "begin alike",
        ),
        (
            first(|d| d["heading"] = json!("{group}")),
            "no word of its own",
        ),
        (
            first(|d| d["heading"] = json!("Component {x}")),
            "own heading `Component`",
        ),
        (first(|d| d["heading"] = json!("State {x}")), "begins a row"),
        (
            first(|d| d["within"] = json!("Nowhere")),
            "no section `Nowhere`",
        ),
        (
            first(|d| d["heading"] = json!("Log parameters {a} {a}")),
            "empty or given twice",
        ),
        (
            first(|d| d["rows"][1]["name"] = json!("unit")),
            "given twice",
        ),
        (
            first(|d| d["rows"][0]["name"] = json!("Unit, other")),
            "could not write",
        ),
        (
            first(|d| d["rows"][1]["words"] = json!([])),
            "lists its words",
        ),
        (
            first(|d| d["rows"][0]["minimum"] = json!(1)),
            "only a number has a bound",
        ),
        (
            first(|d| d["rows"][1]["default"] = json!("cube")),
            "is not one of log, logit",
        ),
        (
            first(|d| d["rows"][2]["default"] = json!("0")),
            "0 is not above 0",
        ),
        (first(|d| d["writes"] = json!([])), "nothing it writes"),
    ] {
        let why = wrong.validate().expect_err(says);
        assert!(why.contains(says), "{says}: {why}");
    }
    let page = extension_reference(&extension(|_| ()));
    for words in [
        "Log parameters GROUP",
        "`log` / `logit`",
        "a number, above 0",
    ] {
        assert!(page.contains(words), "{words}: {page}");
    }
}

#[test]
fn a_call_that_says_too_little_or_too_much_is_reported_where_it_is() {
    assert_eq!(said(&document(CALL), CORE), []);
    for (from, to, code, at, says) in [
        (
            "Unit = L/h",
            "Scale = log",
            "missing_field",
            "Log parameters CL",
            "needs `Unit`",
        ),
        (
            "Unit = L/h",
            "Unit = L/h\n        Scale = cube",
            "unreadable",
            "cube",
            "not one of",
        ),
        (
            "Unit = L/h",
            "Unit = L/h\n        Power = 0",
            "unreadable",
            "0",
            "not above 0",
        ),
        (
            "Unit = L/h",
            "Unit = L/h\n        Power = big",
            "unreadable",
            "big",
            "not a number",
        ),
        (
            "Unit = L/h",
            "Unit = L/h\n        Unit = L",
            "duplicate_field",
            "Unit = L",
            "twice",
        ),
        (
            "Unit = L/h",
            "Unt = L/h",
            "unknown_field",
            "Unt",
            "has Unit, Scale, Power",
        ),
        (
            "Log parameters CL",
            "Log parameters C-L",
            "name",
            "C-L",
            "not a plain name",
        ),
        (
            "Log parameters CL",
            "Log parameters CL V",
            "incomplete_heading",
            "Log parameters CL V",
            "write `Log parameters GROUP`",
        ),
        (
            "Typical, Effect",
            "Typical, Efect",
            "table",
            "Efect",
            "no column `Efect`",
        ),
        (
            "Typical, Effect",
            "Typical",
            "missing_field",
            "Typical",
            "a column `Effect`",
        ),
        (
            "Typical, Effect\n",
            "Typical, Typical\n",
            "duplicate_field",
            "Typical",
            "the column `Typical` is given twice",
        ),
        (
            "CL, ETA_CL\n",
            "CL\n",
            "table",
            "CL",
            "1 cells and the table 2 columns",
        ),
        (
            "CL, ETA_CL\n",
            "CL, \n",
            "unfinished_row",
            ",",
            "missing after `,`",
        ),
        (
            "CL, ETA_CL\n",
            "CL, 1x\n",
            "unreadable",
            "1x",
            "not a plain name",
        ),
    ] {
        let text = document(&CALL.replacen(from, to, 1));
        let found = said(&text, CORE);
        let one = found
            .iter()
            .find(|(c, place, message)| c == code && place.trim() == at && message.contains(says));
        assert!(one.is_some(), "{to}: {found:#?}");
    }
    let bare = document("    Log parameters CL\n        Unit = L/h\n");
    assert!(said(&bare, CORE)[0]
        .2
        .contains("a line `Typical, Effect, Order`"));
    let unknown = document(CALL).replace("lab.dose", "lab.other");
    assert!(said(&unknown, CORE)[0]
        .2
        .contains("cannot be used: there is none"));
}

#[test]
fn a_module_writes_what_it_registered_and_nothing_else() {
    let long: Vec<(&str, &str)> = vec![("row", "CL_i = CL [L/h]"); 2_001];
    for (answer, says) in [
        (&[("row", "V_i = V [L]")][..], "did not register"),
        (&[("row", "CL_i = CL [L/h] # mine")], "not one line"),
        (&[("row", "")], "not one line"),
        (&[("section", "Inputs")], "the call stands in one"),
        (&[("section", "CL_i = CL")], "not one line of the language"),
        (&[("row", "d(GUT)/dt = 1")], "neither names nor introduces"),
        (&long, "more than 2000 rows"),
    ] {
        let found = said(&document(CALL), answer);
        let one = found
            .iter()
            .find(|(code, at, _)| code == "extension" && at == "Log parameters CL");
        let one = one.unwrap_or_else(|| panic!("{says}: {found:#?}"));
        assert!(
            one.2.contains(says) && one.2.contains("lab.dose 1.0.0"),
            "{one:?}"
        );
    }
    // A call that is a section begins with one.
    let whole = |answer: &[(&str, &str)]| {
        let text = format!("{}\nLab section x\n    Typical = CL\n", document(CALL));
        said(&text, answer)
    };
    for (answer, says) in [
        (&[("row", "CL_i = CL [L/h]")][..], "stands in no section"),
        (&[("section", "Model x")], "no section of a model"),
        (&[("section", "Inputs")], "did not register"),
    ] {
        let found = whole(answer);
        let one = found
            .iter()
            .any(|(_, at, m)| at == "Lab section x" && m.contains(says));
        assert!(one, "{says}: {found:#?}");
    }
}

#[test]
fn a_call_is_laid_out_with_its_table_in_columns() {
    let host = Lab {
        extension: extension(|_| ()),
        answer: written(CORE),
    };
    let squeezed = "    Log parameters CL   # the clearance\n  Unit=L/h\n Scale   =  log\n  \
                    Typical,Effect,Order # names\n  CL,ETA_CL,1\n";
    let laid = format_in(&document(squeezed), &host).text;
    for line in [
        "    Log parameters CL",
        "        Unit  = L/h",
        "        Scale = log",
        "        Typical, Effect, Order",
        "        CL,      ETA_CL, 1",
    ] {
        assert!(
            laid.lines().any(|l| l.trim_end().starts_with(line)),
            "{line}: {laid}"
        );
    }
    assert!(laid.contains("# the clearance") && laid.contains("# names"));
    assert_eq!(format_in(&laid, &host).text, laid);
}
