//! `docs/model-text.md` and its reference page against the reader they describe.
//!
//! A block of the guide is one of three things. A whole document compiles and is laid out as the
//! formatter would. A quoted section, marked `<!-- from FILE -->`, is in that model's export. A
//! message, marked `<!-- replace: A | B -->`, is what the document above says after that change
//! (`of the next document:` takes the one below). Sections marked `<!-- with FILE -->` stand after that
//! model's export, and are laid out and checked with it. Sections marked `<!-- after those operations -->`
//! are in the export of the model the `json` block before them makes. A whole figure builds, with the
//! sections marked `<!-- after the figure above -->` too, and a message marked
//! `<!-- of the figure above, replace: A | B -->` is what it says after that change.

use std::path::{Path, PathBuf};

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_model::composition::document::ModelComposition;
use mantra_model::held::HeldParameterRequest;
use mantra_model::{load_model_package, ModelPackage};
use mantra_model_text::{
    analyze, analyze_plot, export, export_composition, format, reference, BoundInput, CellKind,
    Cells, Construction, Expansion, Host, PlotAnalysis, PlotHost, ReportRows, ReportTable,
    Severity,
};
use mantra_plot_spec::{Provenance, SourceRef};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> String {
    std::fs::read_to_string(root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The guide's `text` blocks, each with the comment on the line above it.
fn blocks() -> Vec<(Option<String>, String)> {
    let guide = read("docs/model-text.md");
    let mut out = Vec::new();
    let mut above = "";
    let mut lines = guide.lines();
    while let Some(line) = lines.next() {
        if line == "```text" {
            let block: Vec<&str> = lines.by_ref().take_while(|l| *l != "```").collect();
            let mark = above
                .strip_prefix("<!-- ")
                .and_then(|m| m.strip_suffix(" -->"));
            out.push((mark.map(String::from), block.join("\n") + "\n"));
        }
        above = line;
    }
    out
}

/// A package as its export has it.
fn exported(package: &[u8]) -> String {
    export(&load_model_package(package).unwrap().package).unwrap()
}

/// The sections of a text, each as its lines without comments, blank lines and alignment.
fn sections(text: &str) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = Vec::new();
    for line in text.lines() {
        let line = line.split(" #").next().unwrap();
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.is_empty() || words[0].starts_with('#') {
            continue;
        }
        if !line.starts_with(' ') {
            out.push(Vec::new());
        }
        out.last_mut().expect("a heading").push(words.join(" "));
    }
    out
}

#[test]
fn a_whole_document_of_the_guide_compiles_as_it_is_laid_out() {
    let whole: Vec<String> = blocks()
        .into_iter()
        .map(|b| b.1)
        .filter(|b| b.starts_with("Model ") && !b.starts_with("Model event"))
        .collect();
    assert_eq!(whole.len(), 2);
    for text in whole {
        let analysis = analyze(&text, 1);
        let said: Vec<String> = analysis
            .diagnostics
            .iter()
            .map(|d| d.render("guide", &text))
            .collect();
        assert!(said.is_empty(), "{}", said.join("\n"));
        assert!(analysis.compiled.is_some());
        assert_eq!(format(&text).text, text);
    }
}

#[test]
fn a_quoted_section_is_in_the_model_it_is_quoted_from() {
    let mut quoted = 0;
    for (mark, text) in blocks() {
        let Some(path) = mark.as_deref().and_then(|m| m.strip_prefix("from ")) else {
            continue;
        };
        let theirs = sections(&exported(read(path).as_bytes()));
        for section in sections(&text) {
            assert!(theirs.contains(&section), "{path} has no {section:#?}");
            quoted += 1;
        }
    }
    assert!(quoted >= 23, "{quoted} sections");
}

#[test]
fn a_composition_of_the_guide_says_the_one_it_is_quoted_from() {
    let mut quoted = 0;
    for (mark, text) in blocks() {
        let Some(path) = mark.as_deref().and_then(|m| m.strip_prefix("composes ")) else {
            continue;
        };
        let composition: ModelComposition = serde_json::from_str(&read(path)).unwrap();
        let children = composition.children.iter();
        let sources = children
            .map(|c| (c.namespace.clone(), format!("{}.mantra", c.namespace)))
            .collect();
        let theirs = export_composition(&composition, &sources).unwrap();
        let theirs: Vec<&str> = theirs
            .lines()
            .filter(|l| !l.trim_start().starts_with("Hash "))
            .collect();
        assert_eq!(text.lines().collect::<Vec<_>>(), theirs);
        quoted += 1;
    }
    assert_eq!(quoted, 1);
}

#[test]
fn the_operations_of_the_guide_make_the_sections_under_them() {
    let guide = read("docs/model-text.md");
    let (_, after) = guide.split_once("<!-- operations on ").unwrap();
    let (path, after) = after.split_once(" -->\n```json\n").unwrap();
    let (operations, _) = after.split_once("```").unwrap();
    let operations: Vec<TransformOperation> = serde_json::from_str(operations).unwrap();
    let base = read(path);
    let made = apply_operations(base.as_bytes(), &operations, Gate::Compile).unwrap();
    let theirs = sections(&exported(&made.bytes));
    let (_, shown) = blocks()
        .into_iter()
        .find(|b| b.0.as_deref() == Some("after those operations"))
        .unwrap();
    let shown = sections(&shown);
    assert_eq!(shown.len(), 3);
    for section in shown {
        assert!(theirs.contains(&section), "not made: {section:#?}");
    }
}

/// What a check asks of the program that runs it: every prior of the guide is a good one.
struct Checks;

impl Host for Checks {
    fn prior(
        &self,
        _: &ModelPackage,
        _: Option<&HeldParameterRequest>,
        document: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        Ok(document.clone())
    }
    fn expand(&self, _: &str) -> Result<Expansion, String> {
        unreachable!("the guide's builds are made without one")
    }
    fn has_events(&self) -> bool {
        false
    }
    fn construct_frem(
        &self,
        _: &ModelPackage,
        _: &serde_json::Value,
        _: Option<&str>,
    ) -> Result<Construction, String> {
        unreachable!("there are no events")
    }
}

#[test]
fn the_builds_of_the_guide_are_made_with_the_model_above_them() {
    let (mut made, mut waiting) = (0, 0);
    for (mark, text) in blocks() {
        let Some(path) = mark.as_deref().and_then(|m| m.strip_prefix("with ")) else {
            continue;
        };
        let text = format!("{}\n{text}", exported(read(path).as_bytes()));
        assert_eq!(format(&text).text, text);
        let analysis = analyze(&text, 1);
        let mut said = analysis.check_builds(&Checks);
        said.retain(|d| d.severity != Severity::Note);
        assert!(said.is_empty(), "{said:#?}");
        for build in analysis.builds() {
            match analysis.build(Some(&build.build), &Checks) {
                Ok(_) => made += 1,
                Err(_) if build.inputs == ["events"] => waiting += 1,
                // A module is the program's to run.
                Err(_) if build.inputs[0].starts_with("package macro") => waiting += 1,
                Err(refusal) => panic!("{refusal:#?}"),
            }
        }
    }
    assert_eq!((made, waiting), (16, 2));
}

#[test]
fn a_message_of_the_guide_is_what_the_reader_says() {
    let blocks = blocks();
    let whole = |text: &str| text.starts_with("Model ") && !text.starts_with("Model event");
    let mut messages = 0;
    for (i, (mark, expected)) in blocks.iter().enumerate() {
        let Some(mark) = mark else { continue };
        let (change, after) = match mark.strip_prefix("of the next document: ") {
            Some(change) => (change, true),
            None => match mark.strip_prefix("replace: ") {
                Some(change) => (change, false),
                None => continue,
            },
        };
        let (from, to) = change.split_once(" | ").expect("A | B");
        let from = from.replace("\\n", "\n");
        let source = if after {
            blocks[i..].iter().find(|b| whole(&b.1))
        } else {
            blocks[..i].iter().rev().find(|b| whole(&b.1))
        };
        let source = &source.expect("a whole document").1;
        assert_eq!(source.matches(&from).count(), 1, "{from}");
        let broken = source.replace(&from, to);
        let analysis = analyze(&broken, 1);
        let said: Vec<String> = analysis
            .diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .map(|d| d.render("draft.mantra", &broken))
            .collect();
        assert_eq!(said.join("\n").trim_end(), expected.trim_end());
        messages += 1;
    }
    assert_eq!(messages, 3);
}

/// What the figures of the guide read.
struct Sources;

impl PlotHost for Sources {
    fn file(&self, path: &str) -> Result<Vec<u8>, String> {
        assert_eq!(path, "profile.csv");
        Ok(b"hour,p10,median,p90,P01\n8,0.65,0.89,1.27,1.07\n".to_vec())
    }
    fn input(&self, _: &str) -> Option<Result<BoundInput, String>> {
        Some(Ok(BoundInput {
            provenance: Provenance::default(),
            notes: Vec::new(),
        }))
    }
    fn rows(&self, _: &str, table: &ReportTable) -> Result<ReportRows, String> {
        let columns = table.columns.iter().map(|(name, kind)| {
            let cells = match kind {
                CellKind::Number => Cells::Number(vec![Some(-4.4)]),
                CellKind::Text => Cells::Text(vec![Some("CL".into())]),
            };
            (name.to_string(), cells)
        });
        Ok(ReportRows {
            columns: columns.collect(),
            source: SourceRef {
                kind: "run_bundle:population_diagnostics".into(),
                id: None,
                digest: None,
            },
            notes: Vec::new(),
        })
    }
}

#[test]
fn the_figures_of_the_guide_build_and_their_messages_are_the_readers() {
    let errors = |analysis: &PlotAnalysis, text: &str| {
        let found = analysis.diagnostics.iter();
        let found = found.map(|d| d.render("cohort.mantra", text));
        found.collect::<Vec<_>>().join("\n")
    };
    let (mut above, mut figures, mut messages) = (String::new(), 0, 0);
    for (mark, block) in blocks() {
        let mark = mark.unwrap_or_default();
        if let Some(change) = mark.strip_prefix("of the figure above, replace: ") {
            let (from, to) = change.split_once(" | ").expect("A | B");
            let from = from.replace("\\n", "\n");
            assert_eq!(above.matches(&from).count(), 1, "{from}");
            let broken = above.replace(&from, to.trim_end());
            let said = errors(&analyze_plot(&broken, 1, &Sources), &broken);
            assert_eq!(said.trim_end(), block.trim_end());
            messages += 1;
            continue;
        }
        if mark == "after the figure above" {
            above = format!("{above}\n{block}");
        } else if block.starts_with("Plot ") {
            above = block;
        } else {
            continue;
        }
        let analysis = analyze_plot(&above, 1, &Sources);
        assert!(analysis.figure.is_some(), "{}", errors(&analysis, &above));
        assert_eq!(format(&above).text, above);
        figures += 1;
    }
    assert_eq!((figures, messages), (4, 1));
}

#[test]
fn every_block_of_the_guide_is_checked() {
    for (mark, text) in blocks() {
        let known = [
            "from ",
            "with ",
            "composes ",
            "replace: ",
            "of the next document: ",
            "after those operations",
            "of the figure above, replace: ",
            "after the figure above",
        ];
        let marked = mark.is_some_and(|m| known.iter().any(|k| m.starts_with(k)));
        let whole = text.starts_with("Model ") || text.starts_with("Plot ");
        assert!(marked || whole, "unchecked: {text}");
    }
}

#[test]
fn the_reference_page_is_what_the_table_gives() {
    // What follows is of the extensions, which are the program's to read.
    assert!(
        read("docs/model-text-reference.md").starts_with(&reference()),
        "write it again: mantra dsl reference > docs/model-text-reference.md"
    );
}
