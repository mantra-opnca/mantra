//! `docs/model-text-reference.md`, written from the spelling table and the diagnostic codes, so
//! the page cannot say other rows than the reader takes. A test holds the committed file to it.

use mantra_authoring::grammar_text;

use crate::diagnostic::CODES;
use crate::extension::Extension;
use crate::forms::{shown, Form, Piece};
use crate::kinds::Kind;
use crate::settings::{NOT_SETTINGS, SETTINGS};
use crate::spellings;
use crate::vocabulary::{phrase, Accessory, Heading, DECLARATIONS};

/// Tables that are neither a section, a component nor a likelihood, with their titles.
const OTHERS: &[(&str, &str)] = &[
    ("RandomEffectBlock", "Any random-effect block"),
    ("Level", "`Variability NAME`"),
];

/// Tables of phrases read inside a row, by what a row shows in their place.
const PHRASES: &[(&str, &str)] = &[
    ("TimeAnchor", "`ANCHOR`, an instant"),
    ("ModelEventAction", "`ACTION`, what a model event does"),
    ("Law", "A likelihood in one phrase, `Likelihood = ...`"),
    ("Emission", "`LAW`, the law of a hidden state"),
    (
        "ScaleDistribution",
        "`SCALE LAW`, the law of a shrinkage prior's scale",
    ),
];

const INTRODUCTION: &str = "\
# Every readable row of a `.mantra` document

This page is generated from the reader's own table; do not edit it. `docs/model-text.md` explains the
language and is the page to read first. To write this one again:

```sh
mantra dsl reference > docs/model-text-reference.md
```

Capitals stand for what you write: `NAME` or `A, B` for names, `N` for a number, `EXPRESSION` for any
expression, `LOGIT` for a number, a residual parameter or an expression, `[UNIT]` for a unit in its
brackets. Words between slashes are alternatives. `ANCHOR`, `ACTION`, `LAW` and `SCALE LAW` are
phrases with their own lists at the end, and `VALUE` is a value written as `mantra model` writes it, `tag(field = value)`.
A word listed here is one the grammar has; the compiler may still refuse it, and says why.

A section also takes every field of its grammar definition by the field's name in words. Those are not
repeated here: `mantra model explain` describes them.
";

const COMPOSITIONS: &str = "
## Compositions

A document begins with `Composition NAME` in place of `Model NAME` where its model is put together from
other files. `CHILD.PORT` is an output or an input one of them declares, and `exposure.NAME` is an
`Exposure` of the document.
";

const BESIDE: &str = "
## Beside the model

These sections are in no package. A request without a name goes with every build; one with a name, and
every recipe, goes with the builds that select it. `Default build = NAME` and `Default settings = NAME`
stand above the first heading.
";

const SETTINGS_INTRODUCTION: &str = "\
The section without a name holds for every fit; one named set may stand over it. `default` is the
common section alone. An empty place in the third column means that what holds depends on the
optimizer or the model, or that nothing does.
";

/// The whole page.
pub fn reference() -> String {
    let mut out = String::from(INTRODUCTION);
    let mut written: Vec<&str> = Vec::new();
    let mut part = |out: &mut String, title: &str, table: &'static str| {
        written.push(table);
        section(out, title, spellings::table(table));
    };
    out.push_str("\n## Sections\n");
    for (table, title) in OTHERS {
        part(&mut out, title, table);
    }
    for d in DECLARATIONS {
        if let Some(table) = spellings::tables().find(|table| *table == d.definition) {
            let id = if d.id { " NAME" } else { "" };
            part(&mut out, &format!("`{}{id}`", d.words), table);
        }
    }
    for (heading, owner, row) in [
        ("Components", "StructuralComponent.", "Type"),
        ("Likelihoods", "ObservationLikelihood.", "Likelihood"),
    ] {
        out.push_str(&format!("\n## {heading}\n"));
        for table in spellings::tables() {
            let Some(kind) = table.strip_prefix(owner) else {
                continue;
            };
            let title = if kind == "generic_ode" {
                "`Differential equations NAME`".to_string()
            } else {
                format!("`{row} = {}`", phrase(kind))
            };
            part(&mut out, &title, table);
        }
    }
    for (heading, id) in [(Heading::Composition, "NAME"), (Heading::Exposure, "NAME")] {
        let words = heading.words();
        if heading == Heading::Composition {
            out.push_str(COMPOSITIONS);
        }
        section(
            &mut out,
            &format!("`{words} {id}`"),
            spellings::table(words),
        );
    }
    out.push_str(BESIDE);
    for kind in Accessory::ALL {
        let words = kind.words();
        if kind == Accessory::FitSettings {
            settings(&mut out);
            continue;
        }
        let id = if kind.is_recipe() { "NAME" } else { "[NAME]" };
        section(
            &mut out,
            &format!("`{words} {id}`"),
            spellings::table(words),
        );
    }
    let build = Heading::Build.words();
    section(&mut out, "`Build NAME`", spellings::table(build));
    out.push_str("\n## Phrases inside a row\n");
    for (table, title) in PHRASES {
        part(&mut out, title, table);
    }
    for table in spellings::tables() {
        assert!(written.contains(&table), "{table} has no place on the page");
    }
    out.push_str(&crate::plot::page());
    out.push_str(
        "\n## Diagnostic codes\n\nA code is stable and its message is not. `unread_CLASS` is the one \
         family not listed: a warning\nthat nothing reads a declaration of that class.\n\n\
         | Code | Meaning |\n| --- | --- |\n",
    );
    for (code, meaning) in CODES {
        out.push_str(&format!("| `{code}` | {meaning} |\n"));
    }
    out
}

/// An extension's declarations as the page has them.
pub fn extension_reference(extension: &Extension) -> String {
    let mut out = format!(
        "\n### `{}` {}\n\n{}.\n",
        extension.id, extension.version, extension.description
    );
    for declaration in &extension.declarations {
        let place = match &declaration.within {
            Some(within) => format!("under `{within}`"),
            None => "a section of its own".into(),
        };
        out.push_str(&format!(
            "\n`{}`, {place}. {}\n\n| Part | Holds | Without it | Says |\n| --- | --- | --- | --- |\n",
            declaration.shown(),
            declaration.description
        ));
        let rows = declaration.rows.iter().map(|f| ("row", f));
        let columns = declaration.table.iter().flat_map(|t| &t.columns);
        for (part, field) in rows.chain(columns.map(|f| ("column", f))) {
            let default = match &field.default {
                Some(default) => format!("`{default}`"),
                None => "needed".into(),
            };
            out.push_str(&format!(
                "| {part} `{}` | {} | {default} | {} |\n",
                field.name,
                field.holds(),
                field.description.as_deref().unwrap_or_default()
            ));
        }
        let writes: Vec<String> = declaration
            .writes
            .iter()
            .map(|w| format!("`{w}`"))
            .collect();
        out.push_str(&format!("\nIt writes {}.\n", writes.join(", ")));
    }
    out
}

/// The rows of `Fit settings`, and the flags of a fit that are not among them.
fn settings(out: &mut String) {
    let words = Accessory::FitSettings.words();
    out.push_str(&format!(
        "\n### `{words} [NAME]`\n\n{SETTINGS_INTRODUCTION}\n"
    ));
    out.push_str(
        "| Row | Value | Without it | Flag of `mantra fit` |\n| --- | --- | --- | --- |\n",
    );
    for s in SETTINGS {
        let name = if s.takes == crate::settings::Takes::ByName {
            format!("{} NAME", s.name)
        } else {
            s.name.to_string()
        };
        let default = s.default.map(|d| format!("`{d}`")).unwrap_or_default();
        let choices = s.choices();
        out.push_str(&format!(
            "| `{name}` | {choices} | {default} | `--{}` |\n",
            s.flag
        ));
    }
    out.push_str(
        "\nThe other flags of `mantra fit` are no setting:\n\n| Flag | Why |\n| --- | --- |\n",
    );
    for (flag, why) in NOT_SETTINGS {
        out.push_str(&format!("| `--{flag}` | {why} |\n"));
    }
}

/// A title over a table's rows, those under a sub-heading set below it.
fn section(out: &mut String, title: &str, forms: &[Form]) {
    out.push_str(&format!("\n### {title}\n\n```text\n"));
    let mut above = None;
    let mut last = String::new();
    // In a document too, a section's own rows stand above its first sub-heading.
    let (own, grouped): (Vec<&Form>, Vec<&Form>) = forms.iter().partition(|f| f.header.is_none());
    for form in own.iter().chain(&grouped) {
        let header = form.header.as_ref().map(|header| shown(header));
        if header != above {
            if let Some(header) = &header {
                let gap = if out.ends_with("```text\n") { "" } else { "\n" };
                out.push_str(&format!("{gap}{header}\n"));
            }
            above = header;
            last.clear();
        }
        let indent = if above.is_some() { "    " } else { "" };
        let key = text(&form.key);
        let row = match form.value.as_deref().map(text) {
            Some(value) if key.is_empty() => value,
            Some(value) => format!("{key} = {value}"),
            None => key,
        };
        // Two spellings may differ only in what a hole holds.
        if row != last {
            out.push_str(&format!("{indent}{row}\n"));
        }
        last = row;
    }
    out.push_str("```\n");
}

/// A template as the page has it: a hole for a word of an enumeration lists the words.
fn text(pieces: &[Piece]) -> String {
    pieces
        .iter()
        .map(|piece| match piece {
            Piece::Hole {
                kind: Kind::Word(of),
                ..
            } => {
                let words = grammar_text::enumeration(of);
                let words: Vec<String> = words.iter().map(|word| phrase(word)).collect();
                words.join(" / ")
            }
            other => shown(std::slice::from_ref(other)),
        })
        .collect()
}
