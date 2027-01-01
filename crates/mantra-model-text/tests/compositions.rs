//! A `Composition` document: that it says every committed composition and makes the package
//! `flatten` makes, and that what is wrong is reported at the row it is in.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::flatten;
use mantra_model::held::HeldParameterRequest;
use mantra_model::{load_model_package, ModelPackage};
use mantra_model_text::{
    analyze, analyze_in, export, export_composition, format, Analysis, Child, Construction,
    Diagnostic, Expansion, Host, Severity,
};
use serde_json::Value;

const FIXTURES: &str = "validation/model_composition/fixtures";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn package(path: &str) -> ModelPackage {
    let bytes = std::fs::read(root().join(path)).unwrap();
    load_model_package(&bytes).unwrap().package
}

fn fixture(name: &str) -> ModelPackage {
    package(&format!("{FIXTURES}/{name}.model.json"))
}

/// The files a document names: packages, and documents that may name others.
#[derive(Default)]
struct Files {
    packages: BTreeMap<String, ModelPackage>,
    texts: BTreeMap<String, String>,
}

impl Files {
    fn of(packages: &[(&str, ModelPackage)]) -> Self {
        let packages = packages.iter().map(|(n, p)| (n.to_string(), p.clone()));
        Self {
            packages: packages.collect(),
            texts: BTreeMap::new(),
        }
    }
}

impl Host for Files {
    fn prior(
        &self,
        _: &ModelPackage,
        _: Option<&HeldParameterRequest>,
        _: &[Value],
    ) -> Result<Value, String> {
        Err("no prior here".into())
    }

    fn expand(&self, _: &str) -> Result<Expansion, String> {
        Err("no expansion here".into())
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
        Err("no construction here".into())
    }

    fn child(&self, path: &str) -> Result<Child, String> {
        if let Some(text) = self.texts.get(path) {
            return Child::of_document(text, self);
        }
        let package = self.packages.get(path).ok_or("no such file")?;
        Ok(Child::of_package(package.clone()))
    }
}

/// Every committed composition, by its path.
fn committed() -> Vec<(String, ModelComposition)> {
    let mut paths: Vec<String> = std::fs::read_dir(root().join(FIXTURES))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".composition.json"))
        .map(|name| format!("{FIXTURES}/{name}"))
        .collect();
    paths.push("examples/models/pkpd-composition/pkpd.composition.json".into());
    paths.sort();
    let read = |path: &String| {
        let bytes = std::fs::read(root().join(path)).unwrap();
        serde_json::from_slice(&bytes).unwrap()
    };
    paths.iter().map(|p| (p.clone(), read(p))).collect()
}

fn errors(analysis: &Analysis) -> Vec<&Diagnostic> {
    let found = analysis.diagnostics.iter();
    found.filter(|d| d.severity == Severity::Error).collect()
}

/// The only error of `text`, with the text it points at.
fn only<'t>(text: &'t str, files: &Files) -> (Diagnostic, &'t str) {
    let analysis = analyze_in(text, 1, files);
    let found = errors(&analysis);
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(analysis.composition().is_none());
    (found[0].clone(), found[0].range.text(text))
}

fn pkpd() -> Files {
    Files::of(&[
        ("pk.json", fixture("pk_oral_concentration")),
        ("pd.json", fixture("pd_irm")),
        ("tox.json", fixture("cumulative_exposure")),
    ])
}

const HEAD: &str = "Composition pkpd\n    Model pk = \"pk.json\"\n    Model pd = \"pd.json\"\n";

fn with(rows: &str) -> String {
    format!("{HEAD}    Dose into pk\n{rows}")
}

#[test]
fn every_committed_composition_is_said_whole_and_makes_the_same_package() {
    let committed = committed();
    assert_eq!(committed.len(), 14);
    for (path, composition) in committed {
        let mut sources = BTreeMap::new();
        let mut files = Files::default();
        let mut children = BTreeMap::new();
        for child in &composition.children {
            let source = child.source.clone().unwrap();
            let model = package(&source);
            children.insert(child.namespace.clone(), model.clone());
            files.packages.insert(source.clone(), model);
            sources.insert(child.namespace.clone(), source);
        }
        let text = export_composition(&composition, &sources).unwrap();
        assert_eq!(format(&text).text, text, "{path}");
        let analysis = analyze_in(&text, 1, &files);
        assert!(errors(&analysis).is_empty(), "{path}: {text}");
        let made = analysis.composition().unwrap();
        assert_eq!(made.document, composition, "{path}");
        let flat = flatten(&composition, &children).unwrap();
        assert_eq!(analysis.package.as_ref(), Some(&flat.package), "{path}");
        assert_eq!(made.record, flat.record, "{path}");
        // The readable rows say all of it: none is in the grammar's own form.
        assert!(
            !text.contains("(kind") && !text.contains("anchored("),
            "{text}"
        );
    }
}

#[test]
fn a_child_may_be_a_document_and_a_document_may_be_a_composition() {
    let mut files = pkpd();
    let pk = export(&fixture("pk_oral_concentration")).unwrap();
    files.texts.insert("pk.mantra".into(), pk);
    let inner = with("    Connect pk.CP -> pd.CP_IN\n");
    files.texts.insert("inner.mantra".into(), inner.clone());
    let from_package = analyze_in(&inner, 1, &files).package.unwrap();
    let of_text = analyze_in(&inner.replace("pk.json", "pk.mantra"), 1, &files);
    assert_eq!(of_text.package, Some(from_package));
    // The outer names a port of the inner, which has a dot of its own.
    let outer = "Composition outer\n    Version = v1alpha1\n    Model inner = \"inner.mantra\"\n    Model tox = \
                 \"tox.json\"\n    Dose into inner\n    Connect exposure.AUC -> tox.AUC_IN\n\n\
                 Exposure AUC\n    Source = inner.pk.CP\n    Metric = cumulative integral\n    \
                 Unit = mg.h/L\n";
    let analysis = analyze_in(outer, 1, &files);
    let found = errors(&analysis);
    assert!(
        found.is_empty() || found.iter().all(|d| d.range.text(outer).contains("inner")),
        "{found:#?}"
    );
}

#[test]
fn a_model_that_changed_is_an_error_with_its_new_hash() {
    let files = pkpd();
    let now = fixture("pk_oral_concentration").semantic_hash().unwrap();
    let pinned = with(&format!(
        "    Hash pk = \"{now}\"\n    Connect pk.CP -> pd.CP_IN\n"
    ));
    assert!(errors(&analyze_in(&pinned, 1, &files)).is_empty());
    let mut changed = files;
    let mut package = fixture("pk_oral_concentration");
    package.scientific_model.parameters[0].value *= 2.0;
    let hash = package.semantic_hash().unwrap();
    assert_ne!(hash, now);
    changed.packages.insert("pk.json".into(), package);
    let (found, at) = only(&pinned, &changed);
    assert_eq!(found.code, "stale_child");
    assert!(at.contains(&now), "{at}");
    assert!(found.message.contains(&hash), "{}", found.message);
    // What it suggests is the whole refresh.
    let fixed = pinned.replace(at, &found.suggestions[0].replacement);
    assert!(errors(&analyze_in(&fixed, 1, &changed)).is_empty());
}

#[test]
fn a_port_that_is_not_there_is_reported_with_those_that_are() {
    let files = pkpd();
    for (row, code, at, says) in [
        (
            "Connect pk.CPP -> pd.CP_IN",
            "port",
            "pk.CPP",
            "it has CP [mg/L]",
        ),
        (
            "Connect pk.CP -> pd.CP",
            "port",
            "pd.CP",
            "covariate that `CP_IN` reads",
        ),
        (
            "Connect pkk.CP -> pd.CP_IN",
            "undeclared_name",
            "pkk.CP",
            "there is pd, pk",
        ),
        (
            "Connect exposure.A -> pd.CP_IN",
            "undeclared_name",
            "exposure.A",
            "no `Exposure A`",
        ),
        (
            "Shared parameter K = pk.KA, pd.KAA at 1",
            "port",
            "pk.KA, pd.KAA",
            "no parameter `KAA`",
        ),
    ] {
        let text = with(&format!("    {row}\n"));
        let (found, place) = only(&text, &files);
        assert_eq!(found.code, code, "{row}");
        assert_eq!(place, at, "{row}");
        assert!(found.message.contains(says), "{}", found.message);
    }
}

#[test]
fn a_refusal_of_putting_together_is_placed_at_its_row() {
    let files = pkpd();
    // The unit of an amount into an input of a concentration, beside a connection that is right.
    let text = "Composition c\n    Model pk = \"pk.json\"\n    Model pd = \"pd.json\"\n    Model \
                tox = \"tox.json\"\n    Dose into pk\n    Connect pk.CP -> pd.CP_IN\n    Connect \
                pk.CP -> tox.AUC_IN\n";
    let (found, at) = only(text, &files);
    assert_eq!(found.code, "composition");
    assert!(at.starts_with("Connect pk.CP -> tox.AUC_IN"), "{at}");
    let says = "(output CP [mg/L] in pk.json; input AUC_IN [mg.h/L] in tox.json)";
    assert!(found.message.contains(says), "{}", found.message);
}

#[test]
fn the_place_of_a_port_is_its_line_where_the_child_is_a_document() {
    let mut files = pkpd();
    let tox = export(&fixture("cumulative_exposure")).unwrap();
    let line = 1 + tox
        .lines()
        .position(|l| l.trim_start().starts_with("AUC_IN"))
        .unwrap();
    files.texts.insert("tox.mantra".into(), tox);
    let text = "Composition c\n    Model pk = \"pk.json\"\n    Model tox = \"tox.mantra\"\n    \
                Dose into pk\n    Connect pk.CP -> tox.AUC_IN\n";
    let (found, _) = only(text, &files);
    let says = format!("in tox.mantra:{line}");
    assert!(found.message.contains(&says), "{}", found.message);
}

#[test]
fn a_factor_and_a_conversion_reach_the_document_as_written() {
    let files = pkpd();
    let text = with("    Connect pk.CP -> pd.CP_IN times 1 [1]\n");
    let analysis = analyze_in(&text, 1, &files);
    assert!(errors(&analysis).is_empty(), "{:#?}", errors(&analysis));
    let link = &analysis.composition().unwrap().document.links[0];
    let scale = link.scale.as_ref().unwrap();
    assert_eq!((scale.value, scale.unit.symbol.as_str()), (1.0, "1"));
    assert!(link.conversion.is_none());
    for rows in [
        "    Connect pk.CP -> pd.CP_IN times 1000 [ug/mg]\n",
        "    Connect pk.CP -> pd.CP_IN converting [mg/L] to [ug/L]\n",
        "    Connect pk.CP -> pd.CP_IN\n    Shared parameter KA = pk.KA, pd.KIN at 1.2\n",
        "    Connect pk.CP -> pd.CP_IN\n    Joint variability = pk, pd\n",
    ] {
        // Each is read and written back, whatever the models make of it.
        let text = with(rows);
        let first = analyze_in(&text, 1, &files);
        assert!(
            errors(&first).iter().all(|d| d.code == "composition"),
            "{:#?}",
            errors(&first)
        );
        assert_eq!(format(&text).text, text);
    }
}

#[test]
fn sections_stand_in_the_document_they_are_of() {
    let files = pkpd();
    let text =
        with("    Connect pk.CP -> pd.CP_IN\n\nStructural parameters\n    CL = 5 [L/h] positive\n");
    let (found, at) = only(&text, &files);
    assert_eq!(
        (found.code.as_str(), at),
        ("misplaced_section", "Structural parameters")
    );
    let model = export(&fixture("pk_oral_concentration")).unwrap();
    let text = format!("{model}\nExposure AUC\n    Source = pk.CP\n");
    let analysis = analyze(&text, 1);
    assert!(errors(&analysis)
        .iter()
        .any(|d| d.code == "misplaced_section" && d.range.text(&text).starts_with("Exposure")));
    let text = model.replacen("\n\n", "\n    Connect pk.CP -> pd.CP_IN\n\n", 1);
    assert!(errors(&analyze(&text, 1))
        .iter()
        .any(|d| d.message.contains("begins with `Composition NAME`")));
}

#[test]
fn a_connection_is_the_compositions_under_an_exposure_too() {
    let files = pkpd();
    let text = "Composition c\n    Version = v1alpha1\n    Model pk = \"pk.json\"\n    Model tox = \"tox.json\"\n    Dose \
                into pk\n\nExposure AUC\n    Source = pk.CP\n    Metric = cumulative integral\n    \
                Unit = mg.h/L\n    Connect exposure.AUC -> tox.AUC_IN\n";
    let analysis = analyze_in(text, 1, &files);
    assert!(errors(&analysis).is_empty(), "{:#?}", errors(&analysis));
    assert_eq!(analysis.composition().unwrap().document.links.len(), 1);
}

#[test]
fn what_an_exposure_leaves_out_is_named() {
    let files = pkpd();
    let text = "Composition c\n    Model pk = \"pk.json\"\n    Model tox = \"tox.json\"\n    Dose \
                into pk\n    Connect exposure.AUC -> tox.AUC_IN\n\nExposure AUC\n    Source = \
                pk.CP\n    Metric = integral\n";
    let (found, at) = only(text, &files);
    assert_eq!((found.code.as_str(), at), ("missing_field", "Exposure AUC"));
    for row in ["`Unit`", "`Window`", "`Available`"] {
        assert!(found.message.contains(row), "{}", found.message);
    }
}

#[test]
fn nothing_is_read_where_no_files_are_and_the_document_says_so() {
    let text = with("    Connect pk.CP -> pd.CP_IN\n");
    let analysis = analyze(&text, 1);
    let found = errors(&analysis);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].code, "child");
    let text = text.replace("pd.json", "nowhere.json");
    let (found, at) = only(&text, &pkpd());
    assert_eq!((found.code.as_str(), at), ("child", "\"nowhere.json\""));
}

#[test]
fn an_unfinished_connection_says_how_one_is_written() {
    let files = pkpd();
    for row in [
        "Connect pk.CP",
        "Connect pk -> pd.CP_IN",
        "Connect pk.CP -> pd.CP_IN by 3",
    ] {
        let text = with(&format!("    {row}\n"));
        let (found, _) = only(&text, &files);
        assert!(
            ["unreadable", "unknown_word"].contains(&found.code.as_str()),
            "{row}: {found:?}"
        );
    }
}
