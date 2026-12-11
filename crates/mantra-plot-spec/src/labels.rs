//! Display labels (issue #87): a declared rule set that writes an id as it is read on a figure,
//! a table or a terminal view (`omega_variance[ETA_CL]` as `ω²(CL)`, `ETA_CL` as `η_CL`,
//! `SIGMA_ADD` as `σ_add`, a user's abbreviations), with an ASCII form of every rule for a
//! terminal without the glyphs. Display only: a figure's specification, tables, provenance and
//! metadata keep every id exact, and a rendering records each substitution it made. Two ids that
//! would read alike keep their exact names, so a substitution never merges two levels.
//!
//! A rule's pattern is literal text with `{name}` placeholders; a placeholder takes one or more
//! characters of an identifier (letters, digits, `_`, `.`), as many as leave the rest to match.
//! Its output writes `{name}` or `{name:lower}`; an abbreviation applies to every captured value
//! too. A label matched as a whole is rewritten as a whole; otherwise each of its
//! whitespace-separated words is (leading `(` and trailing `,;:.)` kept as they are).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One declared rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LabelRule {
    /// Literal text with `{name}` placeholders, each matching one or more identifier characters.
    pub pattern: String,
    /// What a match is written as, with `{name}` or `{name:lower}` for a captured value.
    pub unicode: String,
    /// The same output in ASCII, written where the labels ask for `ascii`.
    pub ascii: String,
}

/// The display-label settings of a theme. The default substitutes nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DisplayLabels {
    /// Built-in rule sets applied after `rules`, in order: `greek` (the covariance, residual and
    /// random-effect ids MANTRA writes, as Greek symbols).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rule_sets: Vec<String>,
    /// Declared rules, tried before the built-in sets, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rules: Vec<LabelRule>,
    /// Exact substitutions of a whole word (or of a value a rule captures), tried first.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub abbreviations: BTreeMap<String, String>,
    /// Each rule's ASCII form.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ascii: bool,
}

impl DisplayLabels {
    pub const RULE_SETS: [&'static str; 1] = ["greek"];

    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }

    /// The `greek` rule set on its own, in its Unicode or ASCII form.
    pub fn greek(ascii: bool) -> Self {
        Self {
            rule_sets: vec!["greek".into()],
            ascii,
            ..Self::default()
        }
    }

    /// What is wrong with the settings: an unknown rule set, a pattern that cannot match, an
    /// output naming a placeholder its pattern does not have.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        for set in &self.rule_sets {
            if !Self::RULE_SETS.contains(&set.as_str()) {
                out.push(format!(
                    "labels.rule_sets: no built-in rule set `{set}` (one of {})",
                    Self::RULE_SETS.join(", ")
                ));
            }
        }
        for (i, rule) in self.rules.iter().enumerate() {
            match Pattern::parse(&rule.pattern) {
                Err(e) => out.push(format!("labels.rules[{i}].pattern: {e}")),
                Ok(p) => {
                    for (side, text) in [("unicode", &rule.unicode), ("ascii", &rule.ascii)] {
                        for name in template_names(text) {
                            if !p.names().any(|n| n == name) {
                                out.push(format!(
                                    "labels.rules[{i}].{side}: `{{{name}}}` is not a placeholder of the pattern"
                                ));
                            }
                        }
                    }
                }
            }
        }
        for (from, to) in &self.abbreviations {
            if from.is_empty() || to.is_empty() {
                out.push("labels.abbreviations: an empty name or abbreviation".into());
            }
        }
        out
    }

    /// The compiled labeller, or the settings' problems.
    pub fn labeller(&self) -> Result<Labeller, Vec<String>> {
        let problems = self.problems();
        if !problems.is_empty() {
            return Err(problems);
        }
        let mut rules = Vec::new();
        for rule in &self.rules {
            rules.push(Compiled::new(rule, "declared"));
        }
        for set in &self.rule_sets {
            if set == "greek" {
                for rule in greek() {
                    rules.push(Compiled::new(&rule, "greek"));
                }
            }
        }
        Ok(Labeller {
            rules: rules
                .into_iter()
                .collect::<Result<_, _>>()
                .map_err(|e| vec![e])?,
            abbreviations: self.abbreviations.clone(),
            ascii: self.ascii,
        })
    }
}

/// The `greek` rule set: MANTRA's covariance-cell, residual and random-effect ids, at every level
/// (Omega; the occasion level's Pi and the period level's Rho; the group level's covariance).
fn greek() -> Vec<LabelRule> {
    let r = |pattern: &str, unicode: &str, ascii: &str| LabelRule {
        pattern: pattern.into(),
        unicode: unicode.into(),
        ascii: ascii.into(),
    };
    vec![
        r("omega_variance[ETA_{a}]", "ω²({a})", "omega^2({a})"),
        r("omega_variance[{a}]", "ω²({a})", "omega^2({a})"),
        r(
            "omega_covariance[ETA_{a},ETA_{b}]",
            "ω({a}, {b})",
            "omega({a}, {b})",
        ),
        r(
            "omega_covariance[{a},{b}]",
            "ω({a}, {b})",
            "omega({a}, {b})",
        ),
        r("pi_variance[KAPPA_{a}]", "π²({a})", "pi^2({a})"),
        r("pi_variance[{a}]", "π²({a})", "pi^2({a})"),
        r(
            "pi_covariance[KAPPA_{a},KAPPA_{b}]",
            "π({a}, {b})",
            "pi({a}, {b})",
        ),
        r("pi_covariance[{a},{b}]", "π({a}, {b})", "pi({a}, {b})"),
        r("rho_variance[KAPPA_{a}]", "ρ²({a})", "rho^2({a})"),
        r("rho_variance[{a}]", "ρ²({a})", "rho^2({a})"),
        r(
            "rho_covariance[KAPPA_{a},KAPPA_{b}]",
            "ρ({a}, {b})",
            "rho({a}, {b})",
        ),
        r("rho_covariance[{a},{b}]", "ρ({a}, {b})", "rho({a}, {b})"),
        r(
            "sigma_group_variance[{a}]",
            "σ²_group({a})",
            "sigma^2_group({a})",
        ),
        r(
            "sigma_group_covariance[{a},{b}]",
            "σ_group({a}, {b})",
            "sigma_group({a}, {b})",
        ),
        r("ETA_{a}", "η_{a}", "eta_{a}"),
        r("KAPPA_{a}", "κ_{a}", "kappa_{a}"),
        r("THETA_{a}", "θ_{a}", "theta_{a}"),
        r("SIGMA_{a}", "σ_{a:lower}", "sigma_{a:lower}"),
    ]
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    Literal(String),
    Hole(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Pattern(Vec<Piece>);

fn identifier(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '.'
}

impl Pattern {
    fn parse(text: &str) -> Result<Self, String> {
        let mut pieces = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            match rest.find('{') {
                Some(0) => {
                    let end = rest.find('}').ok_or("an unclosed `{`")?;
                    let name = &rest[1..end];
                    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                        return Err(format!("`{{{name}}}` is not a placeholder name"));
                    }
                    if matches!(pieces.last(), Some(Piece::Hole(_))) {
                        return Err("two placeholders with nothing between them".into());
                    }
                    pieces.push(Piece::Hole(name.to_string()));
                    rest = &rest[end + 1..];
                }
                Some(at) => {
                    pieces.push(Piece::Literal(rest[..at].to_string()));
                    rest = &rest[at..];
                }
                None => {
                    pieces.push(Piece::Literal(rest.to_string()));
                    rest = "";
                }
            }
        }
        if pieces.is_empty() {
            return Err("an empty pattern".into());
        }
        Ok(Self(pieces))
    }

    fn names(&self) -> impl Iterator<Item = &str> {
        self.0.iter().filter_map(|p| match p {
            Piece::Hole(n) => Some(n.as_str()),
            Piece::Literal(_) => None,
        })
    }

    /// The placeholders' values where `text` matches the whole pattern.
    fn capture(&self, text: &str) -> Option<BTreeMap<String, String>> {
        fn go(pieces: &[Piece], text: &str, out: &mut BTreeMap<String, String>) -> bool {
            match pieces.split_first() {
                None => text.is_empty(),
                Some((Piece::Literal(l), rest)) => text
                    .strip_prefix(l.as_str())
                    .is_some_and(|t| go(rest, t, out)),
                Some((Piece::Hole(name), rest)) => {
                    // Every identifier prefix, longest first, that leaves the rest to match.
                    let reach = text.find(|c: char| !identifier(c)).unwrap_or(text.len());
                    let ends: Vec<usize> = text[..reach]
                        .char_indices()
                        .map(|(i, c)| i + c.len_utf8())
                        .collect();
                    for &end in ends.iter().rev() {
                        if go(rest, &text[end..], out) {
                            out.insert(name.clone(), text[..end].to_string());
                            return true;
                        }
                    }
                    false
                }
            }
        }
        let mut out = BTreeMap::new();
        go(&self.0, text, &mut out).then_some(out)
    }
}

fn template_names(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find('{') {
        let Some(end) = rest[start..].find('}') else {
            break;
        };
        let inner = &rest[start + 1..start + end];
        out.push(inner.split(':').next().unwrap_or_default().to_string());
        rest = &rest[start + end + 1..];
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Compiled {
    pattern: Pattern,
    unicode: String,
    ascii: String,
    source: String,
}

impl Compiled {
    fn new(rule: &LabelRule, set: &str) -> Result<Self, String> {
        Ok(Self {
            pattern: Pattern::parse(&rule.pattern)?,
            unicode: rule.unicode.clone(),
            ascii: rule.ascii.clone(),
            source: format!("{set}: {}", rule.pattern),
        })
    }
}

/// One substitution a rendering made.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AppliedLabel {
    /// The id as the figure holds it.
    pub exact: String,
    pub shown: String,
    /// `abbreviation`, or the rule set and pattern that wrote it.
    pub rule: String,
}

/// Compiled display-label settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Labeller {
    rules: Vec<Compiled>,
    abbreviations: BTreeMap<String, String>,
    ascii: bool,
}

impl Labeller {
    fn word(&self, word: &str) -> Option<(String, String)> {
        if let Some(a) = self.abbreviations.get(word) {
            return Some((a.clone(), "abbreviation".into()));
        }
        for rule in &self.rules {
            let Some(captured) = rule.pattern.capture(word) else {
                continue;
            };
            let template = if self.ascii {
                &rule.ascii
            } else {
                &rule.unicode
            };
            let mut out = template.clone();
            for (name, value) in &captured {
                let value = self.abbreviations.get(value).unwrap_or(value);
                out = out
                    .replace(&format!("{{{name}:lower}}"), &value.to_lowercase())
                    .replace(&format!("{{{name}}}"), value);
            }
            return Some((out, rule.source.clone()));
        }
        None
    }

    /// `text` as it is shown, and the substitutions made in it.
    pub fn show(&self, text: &str) -> (String, Vec<AppliedLabel>) {
        if let Some((shown, rule)) = self.word(text) {
            return (
                shown.clone(),
                vec![AppliedLabel {
                    exact: text.to_string(),
                    shown,
                    rule,
                }],
            );
        }
        let mut applied = Vec::new();
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while !rest.is_empty() {
            let start = rest
                .find(|c: char| !c.is_whitespace())
                .unwrap_or(rest.len());
            out.push_str(&rest[..start]);
            rest = &rest[start..];
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let token = &rest[..end];
            let lead = token.len() - token.trim_start_matches('(').len();
            let core_end = token
                .trim_end_matches([',', ';', ':', '.', ')'])
                .len()
                .max(lead);
            let core = &token[lead..core_end];
            match (!core.is_empty()).then(|| self.word(core)).flatten() {
                Some((shown, rule)) => {
                    out.push_str(&token[..lead]);
                    out.push_str(&shown);
                    out.push_str(&token[core_end..]);
                    applied.push(AppliedLabel {
                        exact: core.to_string(),
                        shown,
                        rule,
                    });
                }
                None => out.push_str(token),
            }
            rest = &rest[end..];
        }
        (out, applied)
    }

    /// The text of `figure` as it is shown: scale, facet and fill labels and levels, every text
    /// and category value of its tables, layer names, panel keys, title and notes; never its
    /// provenance, extensions or footer. A value that two exact values would both be shown as is
    /// kept exact for both, and the substitutions are returned once each.
    pub fn display(&self, figure: &crate::Figure) -> (crate::Figure, Vec<AppliedLabel>) {
        use crate::{ColorScale, ColumnValues, Facet, Scale};
        // Every string the figure keys on, to keep the map one to one.
        let mut keys: BTreeSet<String> = BTreeSet::new();
        for scale in [&figure.x, &figure.y] {
            if let Scale::Discrete { levels, .. } = scale {
                keys.extend(levels.iter().cloned());
            }
        }
        if let Some(ColorScale::Discrete { levels, .. }) = &figure.fill {
            keys.extend(levels.iter().cloned());
        }
        if let Some(facet) = &figure.facet {
            for v in facet.variables() {
                keys.extend(v.levels.iter().cloned());
            }
        }
        for table in &figure.tables {
            for column in &table.columns {
                match &column.values {
                    ColumnValues::Category { levels, .. } => keys.extend(levels.iter().cloned()),
                    ColumnValues::Text { data } => keys.extend(data.iter().flatten().cloned()),
                    _ => {}
                }
            }
        }
        let mut shown_of: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for key in &keys {
            shown_of
                .entry(self.show(key).0)
                .or_default()
                .push(key.clone());
        }
        let clash: BTreeSet<String> = shown_of
            .values()
            .filter(|v| v.len() > 1)
            .flat_map(|v| v.iter().filter(|k| self.show(k).0 != **k).cloned())
            .collect();
        let mut applied: BTreeSet<AppliedLabel> = BTreeSet::new();
        let mut map = |text: &str| -> String {
            if clash.contains(text) {
                return text.to_string();
            }
            let (shown, made) = self.show(text);
            applied.extend(made);
            shown
        };
        let mut out = figure.clone();
        out.title = map(&figure.title);
        for scale in [&mut out.x, &mut out.y] {
            match scale {
                Scale::Discrete { label, levels } => {
                    *label = map(label);
                    levels.iter_mut().for_each(|l| *l = map(l));
                }
                Scale::Continuous { label, .. } => *label = map(label),
            }
        }
        if let Some(fill) = &mut out.fill {
            match fill {
                ColorScale::Discrete { label, levels } => {
                    *label = map(label);
                    levels.iter_mut().for_each(|l| *l = map(l));
                }
                ColorScale::Continuous { label, .. } => *label = map(label),
            }
        }
        if let Some(facet) = &mut out.facet {
            let variables = match facet {
                Facet::Wrap { variables, .. } => variables.iter_mut().collect::<Vec<_>>(),
                Facet::Grid { rows, cols, .. } => rows.iter_mut().chain(cols.iter_mut()).collect(),
            };
            for v in variables {
                v.label = map(&v.label);
                v.levels.iter_mut().for_each(|l| *l = map(l));
            }
        }
        for table in &mut out.tables {
            for column in &mut table.columns {
                match &mut column.values {
                    ColumnValues::Category { levels, .. } => {
                        levels.iter_mut().for_each(|l| *l = map(l))
                    }
                    ColumnValues::Text { data } => {
                        data.iter_mut().flatten().for_each(|v| *v = map(v))
                    }
                    _ => {}
                }
            }
        }
        for layer in &mut out.layers {
            layer.name = map(&layer.name);
        }
        for note in &mut out.panel_notes {
            note.panel.0.iter_mut().for_each(|(_, l)| *l = map(l));
            note.text = map(&note.text);
        }
        for a in &mut out.annotations {
            a.text = map(&a.text);
            if let Some(panel) = &mut a.panel {
                panel.0.iter_mut().for_each(|(_, l)| *l = map(l));
            }
        }
        out.notes.iter_mut().for_each(|n| *n = map(n));
        (out, applied.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn greek(ascii: bool) -> Labeller {
        DisplayLabels::greek(ascii).labeller().unwrap()
    }

    #[test]
    fn the_greek_rules_write_mantra_ids_as_their_symbols_and_ascii_spells_them() {
        let g = greek(false);
        for (id, shown) in [
            ("omega_variance[ETA_CL]", "ω²(CL)"),
            ("omega_covariance[ETA_V,ETA_CL]", "ω(V, CL)"),
            ("omega_variance[CL_IOV_OCC1]", "ω²(CL_IOV_OCC1)"),
            ("pi_variance[KAPPA_CL]", "π²(CL)"),
            ("pi_covariance[KAPPA_A,KAPPA_CL]", "π(A, CL)"),
            ("rho_variance[KAPPA_PERIOD]", "ρ²(PERIOD)"),
            ("rho_covariance[KAPPA_A,KAPPA_B]", "ρ(A, B)"),
            ("sigma_group_covariance[G1,G2]", "σ_group(G1, G2)"),
            ("KAPPA_CL", "κ_CL"),
            ("ETA_CL", "η_CL"),
            ("SIGMA_ADD", "σ_add"),
            ("CL", "CL"),
            ("ETA_", "ETA_"),
        ] {
            assert_eq!(g.show(id).0, shown, "{id}");
        }
        assert_eq!(
            greek(true).show("omega_covariance[ETA_V,ETA_CL]").0,
            "omega(V, CL)"
        );
        // Within a sentence, each word, its punctuation kept.
        let (shown, applied) = g.show("omega_variance[ETA_CL] / V (ETA_KA):");
        assert_eq!(shown, "ω²(CL) / V (η_KA):");
        assert_eq!(applied.len(), 2);
        assert_eq!(applied[0].rule, "greek: omega_variance[ETA_{a}]");
    }

    #[test]
    fn declared_rules_and_abbreviations_come_first_and_reach_captured_values() {
        let labels = DisplayLabels {
            rule_sets: vec!["greek".into()],
            rules: vec![LabelRule {
                pattern: "TV_{p}".into(),
                unicode: "typical {p}".into(),
                ascii: "typical {p}".into(),
            }],
            abbreviations: BTreeMap::from([("KA".to_string(), "ka".to_string())]),
            ascii: false,
        };
        let l = labels.labeller().unwrap();
        assert_eq!(l.show("TV_CL").0, "typical CL");
        assert_eq!(l.show("omega_variance[ETA_KA]").0, "ω²(ka)");
        assert_eq!(l.show("KA").0, "ka");
        let bad = DisplayLabels {
            rule_sets: vec!["runic".into()],
            rules: vec![LabelRule {
                pattern: "{a}{b}".into(),
                unicode: "{c}".into(),
                ascii: "{a}".into(),
            }],
            ..DisplayLabels::default()
        };
        let problems = bad.problems();
        assert!(
            problems.iter().any(|p| p.contains("`runic`")),
            "{problems:?}"
        );
        assert!(
            problems.iter().any(|p| p.contains("nothing between")),
            "{problems:?}"
        );
    }

    #[test]
    fn a_figure_is_shown_with_its_levels_and_columns_rewritten_alike_and_never_merged() {
        use crate::{Column, DataTable, Figure, Scale};
        let mut figure = Figure::new(
            "Estimates",
            Scale::continuous("estimate"),
            Scale::Discrete {
                label: "parameter".into(),
                levels: vec![
                    "omega_variance[ETA_CL]".into(),
                    "omega_variance[CL]".into(),
                    "ETA_V".into(),
                ],
            },
        );
        figure.tables.push(
            DataTable::new("t")
                .with(Column::finite("x", [1.0, 2.0, 3.0]))
                .with(Column::category(
                    "y",
                    vec![
                        "omega_variance[ETA_CL]".into(),
                        "omega_variance[CL]".into(),
                        "ETA_V".into(),
                    ],
                    vec![Some(0), Some(1), Some(2)],
                )),
        );
        let (shown, applied) = greek(false).display(&figure);
        // Both omega cells would read ω²(CL): both keep their ids; η_V is written.
        assert!(matches!(&shown.y, Scale::Discrete { levels, .. }
            if levels == &["omega_variance[ETA_CL]", "omega_variance[CL]", "η_V"]));
        assert_eq!(applied.len(), 1);
        assert_eq!(applied[0].exact, "ETA_V");
        // The figure itself is untouched, and the shown one is still valid.
        assert!(matches!(&figure.y, Scale::Discrete { levels, .. } if levels[2] == "ETA_V"));
        assert!(shown.problems(&[]).is_empty(), "{:?}", shown.problems(&[]));
    }
}
