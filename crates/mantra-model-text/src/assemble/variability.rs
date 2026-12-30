//! Random-effect blocks: the spread of each effect, how they vary together, and per what they are
//! drawn.
//!
//! A covariance is never filled in. Two effects or more need a `Structure`, and every covariance
//! the structure leaves free needs a starting value, given one by one or by
//! `Other covariances = 0`. A covariance started at zero is still estimated; only the structure
//! fixes one there.

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use super::{push, Assembler, Place, Section};
use crate::diagnostic::{Diagnostic, Range, Severity};
use crate::rows::{self, Owner};
use crate::spellings;
use crate::syntax::{pieces, trim, Row};
use crate::vocabulary::{normal, Heading};

/// The grammar type a block's rows are fields of.
const BLOCK: Owner = Owner {
    definition: "RandomEffectBlock",
    variant: None,
};

/// The rows a block takes, as a message lists them.
const BLOCK_ROWS: [&str; 10] = [
    "variance NAME",
    "sd NAME",
    "covariance A, B",
    "correlation A, B",
    "Other covariances",
    "factor NAME",
    "Structure",
    "Level",
    "Effects",
    "Same",
];

/// What a block's rows say of its covariance, before it is a matrix.
#[derive(Default)]
struct Spread {
    /// The effects in the order first named, which is the order of the matrix.
    effects: Vec<(String, Range)>,
    variances: BTreeMap<String, f64>,
    /// A correlation is kept as one until every variance is known.
    pairs: Vec<Pair>,
    /// The rows of a declared Cholesky factor.
    factors: BTreeMap<String, Vec<f64>>,
    /// The start of every covariance no row gives, which can only be zero.
    others: Option<f64>,
}

impl Spread {
    /// Adds an effect where no earlier row named it.
    fn effect(&mut self, effect: String, range: Range) {
        if !self.effects.iter().any(|(e, _)| *e == effect) {
            self.effects.push((effect, range));
        }
    }

    /// An effect's place in the matrix.
    fn index(&self, name: &str) -> Option<usize> {
        self.effects.iter().position(|(e, _)| e == name)
    }
}

/// `covariance A, B = x` or `correlation A, B = x`.
struct Pair {
    a: String,
    b: String,
    value: f64,
    correlation: bool,
    range: Range,
}

/// A block as its rows are read.
struct Reading {
    /// The block in the package, but for its effects and covariance.
    block: Value,
    spread: Spread,
    /// The structure with its place; null for `dense`, which the package leaves unsaid.
    structure: Option<(Value, Range)>,
    /// The fields of a level written as rows (`Starts at`, `Before first`, ...).
    level: Value,
    /// Whether any row said what the block is drawn per.
    has_level: bool,
}

/// The groups a `blocks` structure keeps apart; one group where it is `dense`.
struct Groups(Option<Vec<Vec<String>>>);

impl Groups {
    /// Whether two effects may covary.
    fn together(&self, a: &str, b: &str) -> bool {
        let has = |group: &Vec<String>, name: &str| group.iter().any(|e| e == name);
        self.0
            .as_ref()
            .is_none_or(|groups| groups.iter().any(|g| has(g, a) && has(g, b)))
    }
}

impl<'d> Assembler<'d> {
    /// One `Subject variability` or `Variability` section.
    pub(super) fn block(&mut self, section: &Section<'d>, model: &mut Map<String, Value>) {
        let id = section.id.clone().unwrap_or_default();
        let path = format!("scientific_model.random_effects[id={id}]");
        self.place(&path, section.line.range, None);
        let mut read = Reading {
            block: json!({ "id": id }),
            spread: Spread::default(),
            structure: None,
            level: Value::Null,
            has_level: false,
        };
        let mut ok = true;
        for row in &section.rows {
            ok &= self.block_row(section, row, &path, &mut read);
        }
        ok &= self.level(section, ok, &mut read);
        let Reading {
            mut block,
            spread,
            structure,
            ..
        } = read;
        for (i, (_, range)) in spread.effects.iter().enumerate() {
            self.places.push(Place {
                path: format!("{path}.effects[{i}]"),
                range: *range,
                key: None,
            });
        }
        let effects: Vec<&String> = spread.effects.iter().map(|(effect, _)| effect).collect();
        block["effects"] = json!(effects);
        if ok {
            self.covariance(section, &spread, structure, &mut block);
        }
        if block.get("covariance").is_none() && spread.factors.is_empty() {
            // The document has an error by now: the identity stands in, so the rest is checked.
            let n = effects.len();
            block["covariance"] = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| json!(f64::from(u8::from(i == j))))
                        .collect::<Value>()
                })
                .collect();
        }
        push(model, "random_effects", block);
    }

    /// Reads one row of a block; false where it was an error.
    fn block_row(
        &mut self,
        section: &Section<'d>,
        row: &Row,
        path: &str,
        read: &mut Reading,
    ) -> bool {
        let (Some(value), None) = (row.value, &row.problem) else {
            return false;
        };
        let before = self.diagnostics.len();
        let key = normal(row.key.text(self.clean));
        read.has_level |= key == "level";
        let level = format!("{path}.level");
        let table = BLOCK.table();
        if self.spelled_row("Level", Some(BLOCK), None, row, &level, &mut read.level)
            || self.spelled_row(&table, Some(BLOCK), None, row, path, &mut read.block)
            || self.spread_row(row, value, &mut read.spread)
        {
            return !self.failed_since(before);
        }
        // `normal` reads a hyphen as a space, so a stray one before the key is caught here.
        let one_word = pieces(self.clean, row.key).len() == 1;
        match key.as_str() {
            "structure" if one_word => {
                read.structure = self.structure(value).map(|s| (s, value));
            }
            "level" | "covariance" | "same" if one_word => {
                self.field_row(BLOCK, row, value, path, &mut read.block);
            }
            _ => {
                let mut known = BLOCK_ROWS.map(String::from).to_vec();
                if section.line.heading == Heading::Variability {
                    for key in self.spelled_keys("Level", None) {
                        if !known.contains(&key) {
                            known.push(key);
                        }
                    }
                }
                let known: Vec<&str> = known.iter().map(String::as_str).collect();
                self.unknown_row(row.key, &known);
            }
        }
        !self.failed_since(before)
    }

    /// Puts the level's rows together, where every row of the block could be read, and asks for a
    /// level where the heading needs one; false where it was an error.
    fn level(&mut self, section: &Section<'d>, ok: bool, read: &mut Reading) -> bool {
        let mut packed = true;
        if !read.level.is_null() && ok {
            read.has_level = true;
            match spellings::packed("Level", read.level.take()) {
                Ok(level) => read.block["level"] = level,
                Err(message) => {
                    packed = false;
                    self.error("missing_field", section.line.range, message);
                }
            }
        }
        let needs_one = section.line.heading == Heading::Variability;
        if needs_one && !read.has_level && section.line.problem.is_none() {
            self.error(
                "missing_field",
                section.line.range,
                "say what this block is drawn per with a `Level` row, or write `Subject variability`",
            );
            return false;
        }
        packed
    }

    /// Reads a row that says how effects vary; false where it is another kind of row.
    fn spread_row(&mut self, row: &Row, value: Range, spread: &mut Spread) -> bool {
        let words = pieces(self.clean, row.key);
        let form = normal(words[0].text(self.clean));
        let rest = words
            .get(1)
            .map(|first| Range::new(first.start, row.key.end));
        match (form.as_str(), rest) {
            ("variance" | "sd", Some(rest)) => {
                self.variance_row(form == "sd", rest, row, value, spread);
            }
            ("covariance" | "correlation", Some(rest)) => {
                self.pair_row(&form, rest, row, value, spread);
            }
            ("factor", Some(rest)) => self.factor_row(rest, value, spread),
            ("other", Some(rest)) if normal(rest.text(self.clean)) == "covariances" => {
                let before = self.diagnostics.len();
                spread.others = self.number(value).filter(|x| *x == 0.0);
                if spread.others.is_none() && self.diagnostics.len() == before {
                    self.error("covariance", value, "`Other covariances` can only be 0");
                }
            }
            ("effects", None) => {
                for (effect, range) in self.names(value) {
                    spread.effect(effect, range);
                }
            }
            _ => return false,
        }
        true
    }

    /// `variance ETA_CL = 0.09`, or `sd ETA_CL = 0.3`, which is stored as its square and said so.
    fn variance_row(
        &mut self,
        is_sd: bool,
        name: Range,
        row: &Row,
        value: Range,
        spread: &mut Spread,
    ) {
        let effect = self.name(name);
        let (Some(effect), Some(x)) = (effect, self.number(value)) else {
            return;
        };
        let variance = if is_sd { x * x } else { x };
        if is_sd {
            self.resolved(
                value,
                format!(
                    "an SD of {} is stored as the variance {}",
                    rows::number(x),
                    rows::number(variance)
                ),
            );
        }
        if spread.variances.insert(effect.clone(), variance).is_some() {
            self.error(
                "duplicate_field",
                row.key,
                format!("the spread of `{effect}` is given twice"),
            );
        }
        spread.effect(effect, name);
    }

    /// `covariance A, B = x` or `correlation A, B = x`, whichever `form` is.
    fn pair_row(&mut self, form: &str, pair: Range, row: &Row, value: Range, spread: &mut Spread) {
        let before = self.diagnostics.len();
        let names = self.names(pair);
        let value = self.number(value);
        if let ([(a, _), (b, _)], Some(x)) = (names.as_slice(), value) {
            spread.pairs.push(Pair {
                a: a.clone(),
                b: b.clone(),
                value: x,
                correlation: form == "correlation",
                range: row.range,
            });
        } else if names.len() != 2 && self.diagnostics.len() == before {
            self.error(
                "covariance",
                row.key,
                format!("`{form}` is between two effects: `{form} ETA_CL, ETA_V = 0`"),
            );
        }
    }

    /// `factor ETA_V = 0.1, 0.2`: one row of a declared Cholesky factor.
    fn factor_row(&mut self, name: Range, value: Range, spread: &mut Spread) {
        let Some(effect) = self.name(name) else {
            return;
        };
        let mut cells = Vec::new();
        let mut start = value.start;
        for piece in value.text(self.clean).split(',') {
            let cell = Range::new(start, start + piece.len());
            cells.extend(self.number(trim(self.clean, cell)));
            start += piece.len() + 1;
        }
        spread.factors.insert(effect.clone(), cells);
        spread.effect(effect, name);
    }

    /// Notes a value the package stores in another form than the row gives it.
    fn resolved(&mut self, range: Range, message: String) {
        self.report(Diagnostic::new(
            Severity::Note,
            "resolved_value",
            range,
            message,
        ));
    }

    /// `dense`, or `blocks (A, B), (C)`.
    pub(super) fn structure(&mut self, value: Range) -> Option<Value> {
        let text = value.text(self.clean);
        if normal(text) == "dense" {
            return Some(Value::Null);
        }
        let mut blocks: Vec<Vec<String>> = Vec::new();
        let mut rest = text
            .split_once('(')
            .filter(|(word, _)| normal(word) == "blocks")
            .map(|r| r.1);
        while let Some(open) = rest {
            let (inside, after) = open.split_once(')')?;
            blocks.push(
                rows::names(inside)
                    .ok()?
                    .into_iter()
                    .map(|(name, _)| name)
                    .collect(),
            );
            let after = after.trim_start_matches([',', ' ', '\t', '\n', '\r']);
            rest = after.strip_prefix('(');
            if rest.is_none() && !after.is_empty() {
                blocks.clear();
            }
        }
        if blocks.is_empty() {
            self.error(
                "structure",
                value,
                "a structure is `dense` (every covariance is estimated) or `blocks (A, B), (C)` \
                 (covariances between groups are fixed at zero)",
            );
            return None;
        }
        Some(json!({"kind": "block_diagonal", "blocks": blocks}))
    }

    /// The covariance of a block, or its factor, into `block`. Where a row already gave a whole
    /// matrix there is nothing to put together.
    fn covariance(
        &mut self,
        section: &Section<'d>,
        spread: &Spread,
        structure: Option<(Value, Range)>,
        block: &mut Value,
    ) {
        let heading = section.line.range;
        let whole = block.get("covariance").is_some() || block.get("covariance_cholesky").is_some();
        if structure.is_none() && spread.effects.len() > 1 && !whole && spread.factors.is_empty() {
            self.error(
                "structure_not_stated",
                heading,
                "say how these effects vary together: `Structure = dense` estimates every \
                 covariance, `Structure = blocks (A, B), (C)` fixes those between groups at zero",
            );
            return;
        }
        let groups = Groups(
            structure
                .as_ref()
                .and_then(|(s, _)| serde_json::from_value(s["blocks"].clone()).ok()),
        );
        if let Some((structure, range)) = structure.filter(|(s, _)| !s.is_null()) {
            block["structure"] = structure;
            let id = block["id"].as_str().unwrap_or_default();
            let path = format!("scientific_model.random_effects[id={id}].structure");
            self.place(path, range, Some("Structure"));
        }
        if !spread.factors.is_empty() {
            let Some(factor) = self.factor(spread) else {
                return;
            };
            block["covariance_cholesky"] = json!(factor);
            if spread.variances.is_empty() {
                return;
            }
        }
        if whole {
            return;
        }
        let cells = self.cells(spread, &groups);
        self.unstated(heading, spread, &groups, &cells);
        block["covariance"] = cells
            .iter()
            .map(|row| {
                row.iter()
                    .map(|cell| json!(cell.unwrap_or(0.0)))
                    .collect::<Value>()
            })
            .collect();
    }

    /// The declared Cholesky factor as a matrix, its upper triangle zero.
    fn factor(&mut self, spread: &Spread) -> Option<Vec<Vec<f64>>> {
        let n = spread.effects.len();
        let mut factor = vec![vec![0.0; n]; n];
        for (i, (effect, range)) in spread.effects.iter().enumerate() {
            let cells = spread.factors.get(effect).map_or(&[][..], Vec::as_slice);
            if cells.len() != i + 1 {
                self.error(
                    "factor",
                    *range,
                    format!(
                        "`factor {effect}` is row {} of a lower triangle: it has {} numbers",
                        i + 1,
                        i + 1
                    ),
                );
                return None;
            }
            factor[i][..=i].copy_from_slice(cells);
        }
        Some(factor)
    }

    /// The covariance as far as the rows state it, a correlation resolved by the two variances.
    fn cells(&mut self, spread: &Spread, groups: &Groups) -> Vec<Vec<Option<f64>>> {
        let n = spread.effects.len();
        let mut cells: Vec<Vec<Option<f64>>> = vec![vec![None; n]; n];
        for (i, (effect, range)) in spread.effects.iter().enumerate() {
            cells[i][i] = spread.variances.get(effect).copied();
            if cells[i][i].is_none() {
                self.error(
                    "missing_field",
                    *range,
                    format!("`{effect}` has no variance"),
                );
            }
        }
        for pair in &spread.pairs {
            let (Some(i), Some(j)) = (spread.index(&pair.a), spread.index(&pair.b)) else {
                let known = spread.index(&pair.a).is_some();
                let unknown = if known { &pair.b } else { &pair.a };
                self.error(
                    "undeclared_name",
                    pair.range,
                    format!("`{unknown}` is no effect of this block"),
                );
                continue;
            };
            if i == j || cells[i][j].is_some() {
                self.error(
                    "duplicate_field",
                    pair.range,
                    "this covariance is given twice, or is a variance",
                );
                continue;
            }
            let value = if pair.correlation {
                let (Some(vi), Some(vj)) = (cells[i][i], cells[j][j]) else {
                    continue;
                };
                let covariance = pair.value * (vi * vj).sqrt();
                self.resolved(
                    pair.range,
                    format!(
                        "a correlation of {} is stored as the covariance {}",
                        rows::number(pair.value),
                        rows::number(covariance)
                    ),
                );
                covariance
            } else {
                pair.value
            };
            if value != 0.0 && !groups.together(&pair.a, &pair.b) {
                self.error(
                    "structural_zero",
                    pair.range,
                    format!(
                        "the structure fixes the covariance of `{}` and `{}` at zero",
                        pair.a, pair.b
                    ),
                );
            }
            cells[i][j] = Some(value);
            cells[j][i] = Some(value);
        }
        cells
    }

    /// Reports each covariance that will be estimated and was given no starting value.
    fn unstated(
        &mut self,
        heading: Range,
        spread: &Spread,
        groups: &Groups,
        cells: &[Vec<Option<f64>>],
    ) {
        if spread.others.is_some() {
            return;
        }
        let mut unstated = Vec::new();
        for (i, row) in cells.iter().enumerate() {
            for (j, cell) in row[..i].iter().enumerate() {
                let (a, b) = (&spread.effects[j].0, &spread.effects[i].0);
                if cell.is_none() && groups.together(a, b) {
                    unstated.push(format!("{a}, {b}"));
                }
            }
        }
        if !unstated.is_empty() {
            self.error(
                "covariance_not_stated",
                heading,
                format!(
                    "give a starting value for the covariance of {}; `Other covariances = 0` starts \
                     every one not listed at zero, and each is still estimated",
                    unstated.join("; ")
                ),
            );
        }
    }
}
