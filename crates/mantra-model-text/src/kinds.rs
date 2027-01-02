//! What a hole of a spelling holds: how each kind of value is read from a row and written in one.

use mantra_authoring::expression_text::{self, TextError};
use mantra_authoring::grammar_text;
use serde_json::{json, Map, Value};

use crate::after_fit::OfFit;
use crate::assemble::{json_of, json_text};
use crate::diagnostic::Range;
use crate::export::model_id;
use crate::forms::{eat, read_phrase, top_level, write_phrase, Fault};
use crate::rows::{self, expression, whole_numbers, Names};
use crate::spellings::table;
use crate::syntax::{string_end, trim, unit_end};
use crate::vocabulary::{is_plain, normal, phrase, quoted};

/// What a hole holds. The table names a kind in lower case, `{rate:name}`; [`Kind::of`] reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Kind {
    /// `CL_i`, in quotes where it is not a plain word.
    Name,
    /// Names between commas.
    Names,
    /// `A, B`, each a list of its own, or `(A, B), (C, D)`.
    Groups,
    /// `0.5`, kept as written.
    Number,
    /// `3`.
    Integer,
    /// `0.5, 1, 2`.
    Numbers,
    /// The id of a model, as the `Model` heading has it: in quotes only where it has to be.
    Model,
    /// `CL / V`, to the end of the hole.
    Expression,
    /// `[kg]`.
    Unit,
    /// A unit without its brackets, as a `Unit` row has it.
    Code,
    /// A quoted text.
    Text,
    /// A JSON value on one line, which the document does not interpret.
    Json,
    /// A word of an enumeration, as a phrase.
    Word(String),
    /// A word of an enumeration, as the grammar has it: a function's name.
    Function(String),
    /// A number or an individual parameter.
    Source,
    /// The same, or an expression.
    Computed,
    /// A number or a residual parameter.
    Coefficient,
    /// `mu = prediction, sigma = SD`: a distribution's parameters.
    Bindings,
    /// A chain's logit: a number, a residual parameter or an expression.
    Logit,
    /// `reference`, or a logit with its terms on the time since the last visit: `A + B * log(dt)`.
    Target,
    /// A mixture component's logit.
    Weight,
    /// `a > b and c = d or ...`.
    Guard,
    /// `SEX F, RACE B`.
    Pairs,
    /// `fast 2, slow 3`: a number for each name.
    Amounts,
    /// `ETA_CL = A, ETA_V = B`.
    Map,
    /// `A + 2 B -> C`.
    Stoichiometry,
    /// `[[1, 0], [0, 1]]`.
    Matrix,
    /// A value of a grammar definition in its systematic form.
    Any(String),
    /// A phrase of another table.
    Phrase(String),
    /// What a package macro is given: `0.9 [L/h]`, `3`, `true` or a name.
    Argument,
    /// `pk.CP`, a child's port.
    Port,
    /// `pk.KA, pd.KA`, parameters of children.
    Members,
    /// `"goodness-of-fit", source = this fit, against = ipred`: what a figure is made with.
    Call,
}

impl Kind {
    /// The kind a table names. A name that is none is a mistake in the table, found by its tests.
    pub fn of(text: &str) -> Self {
        if let Some((kind, of)) = text.split_once('/') {
            let of = of.to_string();
            return match kind {
                "word" => Self::Word(of),
                "function" => Self::Function(of),
                "any" => Self::Any(of),
                "phrase" => Self::Phrase(of),
                other => panic!("no kind {other}"),
            };
        }
        match text {
            "name" => Self::Name,
            "model" => Self::Model,
            "names" => Self::Names,
            "groups" => Self::Groups,
            "number" => Self::Number,
            "integer" => Self::Integer,
            "numbers" => Self::Numbers,
            "expression" => Self::Expression,
            "unit" => Self::Unit,
            "code" => Self::Code,
            "text" => Self::Text,
            "json" => Self::Json,
            "source" => Self::Source,
            "computed" => Self::Computed,
            "coefficient" => Self::Coefficient,
            "bindings" => Self::Bindings,
            "logit" => Self::Logit,
            "target" => Self::Target,
            "weight" => Self::Weight,
            "guard" => Self::Guard,
            "pairs" => Self::Pairs,
            "amounts" => Self::Amounts,
            "map" => Self::Map,
            "stoichiometry" => Self::Stoichiometry,
            "matrix" => Self::Matrix,
            "argument" => Self::Argument,
            "port" => Self::Port,
            "members" => Self::Members,
            "call" => Self::Call,
            other => panic!("no kind {other}"),
        }
    }

    /// What goes there, as a message shows it. Capitals mark it as no word to type.
    pub fn shown(&self) -> &'static str {
        match self {
            Self::Name | Self::Model => "NAME",
            Self::Names => "A, B",
            Self::Groups => "A, B",
            Self::Number | Self::Integer => "N",
            Self::Numbers => "N, N",
            Self::Expression => "EXPRESSION",
            Self::Unit => "[UNIT]",
            Self::Code => "UNIT",
            Self::Text => "\"TEXT\"",
            Self::Json => "JSON",
            Self::Word(_) => "WORD",
            Self::Function(_) => "FAMILY",
            Self::Source => "N or NAME",
            Self::Computed => "VALUE",
            Self::Coefficient => "N or NAME",
            Self::Bindings => "PARAMETER = prediction",
            Self::Logit => "LOGIT",
            Self::Target => "reference or LOGIT",
            Self::Weight => "NAME",
            Self::Guard => "A > B",
            Self::Pairs => "COVARIATE LEVEL",
            Self::Amounts => "NAME N, NAME N",
            Self::Map => "NAME = PARAMETER",
            Self::Stoichiometry => "A + B -> C",
            Self::Matrix => "[[N]]",
            Self::Any(_) => "VALUE",
            Self::Argument => "VALUE",
            Self::Port => "CHILD.PORT",
            Self::Members => "CHILD.PARAMETER, CHILD.PARAMETER",
            Self::Call => "\"NAME\", ARGUMENT = VALUE",
            Self::Phrase(of) => match of.as_str() {
                "TimeAnchor" => "ANCHOR",
                "ModelEventAction" => "ACTION",
                "Emission" => "LAW",
                "ScaleDistribution" => "SCALE LAW",
                _ => "VALUE",
            },
        }
    }

    /// The value in this kind's text, or none where it has no such text.
    pub fn write(&self, value: &Value, names: &Names) -> Option<String> {
        let id = |v: &Value| v.as_str().map(quoted);
        let list = |v: &Value| -> Option<Vec<String>> { v.as_array()?.iter().map(id).collect() };
        let number = |v: &Value| v.is_number().then(|| whole_numbers(v).to_string());
        Some(match self {
            Self::Name => id(value)?,
            Self::Model => model_id(value.as_str()?),
            Self::Names => list(value).filter(|l| !l.is_empty())?.join(", "),
            Self::Groups => {
                let groups: Vec<Vec<String>> =
                    value.as_array()?.iter().map(list).collect::<Option<_>>()?;
                let single = groups.iter().all(|g| g.len() == 1);
                let groups: Vec<String> = groups
                    .iter()
                    .map(|g| {
                        let inside = g.join(", ");
                        if single {
                            inside
                        } else {
                            format!("({inside})")
                        }
                    })
                    .collect();
                groups.join(", ")
            }
            Self::Number | Self::Integer => number(value)?,
            Self::Numbers => {
                let numbers: Vec<String> = value
                    .as_array()?
                    .iter()
                    .map(number)
                    .collect::<Option<_>>()?;
                numbers.join(", ")
            }
            Self::Expression => expression(value, names),
            Self::Unit => format!("[{}]", value["symbol"].as_str()?),
            Self::Code => value["symbol"].as_str()?.to_string(),
            Self::Text => json!(value.as_str()?).to_string(),
            Self::Json => json_text(value),
            Self::Word(_) => phrase(value.as_str()?),
            Self::Function(_) => value.as_str()?.to_string(),
            Self::Source | Self::Computed => match value["source"].as_str()? {
                "literal" => number(&value["value"])?,
                "individual" => id(&value["id"])?,
                "event" => "event".into(),
                "expression" if *self == Self::Computed => expression(&value["expression"], names),
                _ => return None,
            },
            Self::Coefficient => coefficient(value)?,
            Self::Bindings => {
                let bindings: Vec<String> = value
                    .as_object()?
                    .iter()
                    .map(|(name, b)| Some(format!("{} = {}", quoted(name), binding(b)?)))
                    .collect::<Option<_>>()?;
                bindings.join(", ")
            }
            Self::Logit => match value.get("expression") {
                Some(e) => expression(e, names),
                None => coefficient(value)?,
            },
            Self::Target => {
                let mut terms = Vec::new();
                if let Some(logit) = value.get("logit") {
                    terms.push(Self::Logit.write(logit, names)?);
                }
                for gap in value["gap_terms"].as_array().into_iter().flatten() {
                    terms.push(term(gap, "dt")?);
                }
                if terms.is_empty() {
                    "reference".into()
                } else {
                    terms.join(" + ")
                }
            }
            Self::Weight => match value.get("linear_in_prediction") {
                Some(line) => {
                    let of = match line["transform"].as_str() {
                        Some("log") => "log(prediction)",
                        _ => "prediction",
                    };
                    format!(
                        "{} + {} * {of}",
                        id(&line["intercept"])?,
                        id(&line["slope"])?
                    )
                }
                None => coefficient(value)?,
            },
            Self::Guard => {
                let clauses: Vec<String> = value["any"]
                    .as_array()?
                    .iter()
                    .map(|clause| {
                        let tests: Vec<String> = clause["all"]
                            .as_array()?
                            .iter()
                            .map(|test| {
                                let sign = match test["cmp"].as_str()? {
                                    "eq" => "=",
                                    "gt" => ">",
                                    "ge" => ">=",
                                    _ => return None,
                                };
                                let side = |k: &str| expression(&test[k], names);
                                Some(format!("{} {sign} {}", side("lhs"), side("rhs")))
                            })
                            .collect::<Option<_>>()?;
                        Some(tests.join(" and "))
                    })
                    .collect::<Option<_>>()?;
                clauses.join(" or ")
            }
            Self::Pairs => {
                let pairs: Vec<String> = value
                    .as_object()?
                    .iter()
                    .map(|(k, v)| Some(format!("{} {}", quoted(k), id(v)?)))
                    .collect::<Option<_>>()?;
                pairs.join(", ")
            }
            Self::Amounts => {
                let pairs: Vec<String> = value
                    .as_object()?
                    .iter()
                    .map(|(k, v)| Some(format!("{} {}", quoted(k), number(v)?)))
                    .collect::<Option<_>>()?;
                pairs.join(", ")
            }
            Self::Map => {
                let pairs: Vec<String> = value
                    .as_object()?
                    .iter()
                    .map(|(k, v)| Some(format!("{} = {}", quoted(k), id(v)?)))
                    .collect::<Option<_>>()?;
                pairs.join(", ")
            }
            Self::Stoichiometry => {
                let side = |sign: f64| -> Option<String> {
                    let species: Vec<String> = value
                        .as_object()?
                        .iter()
                        .filter_map(|(s, n)| Some((s, n.as_f64()? * sign)))
                        .filter(|(_, n)| *n > 0.0)
                        .map(|(s, n)| match n {
                            1.0 => quoted(s),
                            n => format!("{} {}", rows::number(n), quoted(s)),
                        })
                        .collect();
                    Some(if species.is_empty() {
                        "nothing".into()
                    } else {
                        species.join(" + ")
                    })
                };
                format!("{} -> {}", side(-1.0)?, side(1.0)?)
            }
            Self::Matrix => whole_numbers(value).to_string().replace(',', ", "),
            Self::Any(of) => {
                let text = grammar_text::print_compact(of, &whole_numbers(value), names);
                if is_plain(&text) && value.get("kind").is_some_and(|k| *k == text) {
                    phrase(&text)
                } else {
                    text
                }
            }
            Self::Phrase(of) => write_phrase(table(of), value, names)?,
            Self::Argument => match value {
                Value::String(text) => quoted(text),
                Value::Object(_) => format!("{} [{}]", value["value"], value["unit"].as_str()?),
                other => other.to_string(),
            },
            Self::Port => of_child(value, "port")?,
            Self::Members => {
                let members = value.as_array().filter(|m| !m.is_empty())?.iter();
                let members: Option<Vec<String>> =
                    members.map(|m| of_child(m, "parameter")).collect();
                members?.join(", ")
            }
            Self::Call => {
                let mut out = vec![json!(value["of"].as_str()?).to_string()];
                for one in value["given"].as_array()? {
                    out.push(given(one)?);
                }
                out.join(", ")
            }
        })
    }
}

/// `NAME = VALUE` of a call.
fn given(one: &Value) -> Option<String> {
    let value = &one["value"];
    let text = if let Some(part) = value["fit"].as_str() {
        let part = serde_json::from_value::<OfFit>(json!(part)).ok()?;
        let words = OfFit::ALL.iter().find(|(known, _)| *known == part)?;
        words.1.to_string()
    } else if let Some(each) = value["each"].as_array() {
        let each: Vec<String> = each.iter().map(given).collect::<Option<_>>()?;
        format!("{{{}}}", each.join(", "))
    } else if let Some(all) = value["list"].as_array() {
        let all: Option<Vec<&str>> = all.iter().map(Value::as_str).collect();
        let all: Vec<String> = all?.into_iter().map(quoted).collect();
        format!("[{}]", all.join(", "))
    } else {
        let text = value["text"].as_str()?;
        match text.parse::<f64>() {
            Ok(_) => text.into(),
            Err(_) => quoted(text),
        }
    };
    Some(format!("{} = {text}", quoted(one["name"].as_str()?)))
}

/// `pk.CP`, the child and its `field`.
fn of_child(value: &Value, field: &str) -> Option<String> {
    let id = |v: &Value| v.as_str().map(quoted);
    Some(format!("{}.{}", id(&value["child"])?, id(&value[field])?))
}

/// A number or a residual parameter as text.
fn coefficient(value: &Value) -> Option<String> {
    if let Some(number) = value.pointer("/constant/value").filter(|v| v.is_number()) {
        return Some(whole_numbers(number).to_string());
    }
    value.pointer("/residual/id")?.as_str().map(quoted)
}

/// `B * log(dt)`, with `source` where the term names none.
fn term(value: &Value, source: &str) -> Option<String> {
    let source = value["source"].as_str().unwrap_or(source);
    let of = match value["transform"].as_str().unwrap_or("identity") {
        "identity" => source.to_string(),
        transform => format!("{transform}({source})"),
    };
    Some(format!("{} * {of}", coefficient(&value["coefficient"])?))
}

/// Adds a term, a negative constant by its sign.
fn plus(sum: &str, term: &str) -> String {
    match term.strip_prefix('-') {
        Some(rest) => format!("{sum} - {rest}"),
        None => format!("{sum} + {term}"),
    }
}

/// `expit(prediction + B * lag)`: a distribution parameter as a function of the prediction.
fn binding(value: &Value) -> Option<String> {
    if let Some(alone) = coefficient(value) {
        return Some(alone);
    }
    let (kind, content) = value.as_object()?.iter().next()?;
    let sum = match kind.as_str() {
        "prediction" => "prediction".to_string(),
        "shifted" => plus("prediction", &coefficient(&content["shift"])?),
        "lagged" => {
            let terms = content["terms"].as_array().filter(|t| !t.is_empty())?;
            let mut sum = "prediction".to_string();
            for t in terms {
                sum = plus(&sum, &term(t, "lag")?);
            }
            sum
        }
        _ => return None,
    };
    Some(match content["link"].as_str().unwrap_or("identity") {
        "log" => format!("exp({sum})"),
        "logit" => format!("expit({sum})"),
        _ => sum,
    })
}

/// Reads a hole's text.
pub(crate) struct Kinds<'t> {
    pub text: &'t str,
    pub names: &'t Names,
}

/// A hole's value, or why its text is none.
type Reading = Result<Value, Fault>;

impl Kinds<'_> {
    /// The text in `range`.
    fn of(&self, range: Range) -> &str {
        range.text(self.text)
    }

    /// A reader's error as a fault from the column it names to the end of the hole.
    fn unread(&self, range: Range, error: TextError) -> Fault {
        let start = (range.start + error.column.max(1) - 1).min(range.end);
        Fault::new("", Range::new(start, range.end), error.message)
    }

    /// A name.
    fn name(&self, range: Range) -> Result<String, Fault> {
        rows::name(self.of(range)).map_err(|e| self.unread(range, e))
    }

    /// A finite number, with the digits written.
    fn number(&self, range: Range) -> Reading {
        let text = self.of(range);
        let number = text.parse::<f64>().ok().filter(|x| {
            x.is_finite() && !text.contains(|c: char| c.is_alphabetic() && c != 'e' && c != 'E')
        });
        let Some(number) = number else {
            return Err(Fault::new(
                "not_a_number",
                range,
                format!("`{text}` is not a number"),
            ));
        };
        Ok(serde_json::from_str::<serde_json::Number>(text).map_or(json!(number), Value::Number))
    }

    /// Whether a hole that takes a number or a name holds a number.
    fn looks_numeric(&self, range: Range) -> bool {
        let text = self.of(range).trim_start_matches(['-', '+']);
        text.starts_with(|c: char| c.is_ascii_digit() || c == '.') && self.number(range).is_ok()
    }

    /// `CHILD.NAME`: a child's name has no dot, and a name inside it may.
    fn of_child(&self, range: Range, field: &str) -> Reading {
        let text = self.of(range);
        let dot = if text.starts_with('"') {
            let end = string_end(self.text, range.start) - range.start;
            text[end..].starts_with('.').then_some(end)
        } else {
            text.find('.')
        };
        let Some(dot) = dot else {
            let message = format!("write `CHILD.{}` here", field.to_uppercase());
            return Err(Fault::new("", range, message));
        };
        let child = self.name(Range::new(range.start, range.start + dot))?;
        let inside = self.name(Range::new(range.start + dot + 1, range.end))?;
        Ok(json!({"child": child, field: inside}))
    }

    /// `range` cut at each of `marks` outside brackets, with the mark before each piece.
    fn split(&self, range: Range, marks: &[&str]) -> Vec<(usize, Range)> {
        let mut out = Vec::new();
        let (mut start, mut before) = (range.start, usize::MAX);
        for (at, _) in top_level(self.text, range) {
            if at < start {
                continue;
            }
            let found = marks.iter().position(|mark| {
                let head = &self.text[range.start..at];
                let sign = matches!(*mark, "+" | "-");
                // A sign opens a piece or an exponent; it does not cut there.
                let opens = head.trim_end().is_empty()
                    || head.trim_end().ends_with(['+', '-', '*', '/', '^', '('])
                    || head.ends_with(['e', 'E'])
                        && head[..head.len() - 1]
                            .ends_with(|c: char| c.is_ascii_digit() || c == '.')
                        && self.text[at + 1..].starts_with(|c: char| c.is_ascii_digit());
                self.text[at..range.end].starts_with(|c: char| !c.is_whitespace())
                    && !(sign && opens)
                    && eat(self.text, at, range.end, &[mark.to_string()]).is_some()
            });
            if let Some(mark) = found {
                out.push((before, trim(self.text, Range::new(start, at))));
                before = mark;
                start = at + marks[mark].len();
            }
        }
        out.push((before, trim(self.text, Range::new(start, range.end))));
        out
    }

    /// `range` cut at its commas outside brackets.
    fn pieces(&self, range: Range) -> Vec<Range> {
        self.split(range, &[","]).into_iter().map(|p| p.1).collect()
    }

    /// `name = value` between commas.
    fn keyed(&self, range: Range) -> Result<Vec<(String, Range)>, Fault> {
        self.pieces(range)
            .into_iter()
            .map(|piece| {
                let parts = self.split(piece, &["="]);
                let [(_, name), (_, value)] = parts.as_slice() else {
                    return Err(Fault::new("", piece, "write `NAME = value` here"));
                };
                if value.start == value.end {
                    return Err(Fault::new("", piece, "a value is missing"));
                }
                Ok((self.name(*name)?, *value))
            })
            .collect()
    }

    /// The `NAME = VALUE` arguments of a call, each name once.
    fn given(&self, range: Range) -> Result<Vec<Value>, Fault> {
        let mut out: Vec<Value> = Vec::new();
        for (name, value) in self.keyed(range)? {
            if out.iter().any(|one| one["name"] == name.as_str()) {
                let message = format!("`{name}` is given twice");
                return Err(Fault::new("duplicate_field", value, message));
            }
            let value = self.given_value(value)?;
            out.push(json!({"name": name, "value": value}));
        }
        Ok(out)
    }

    /// `this fit`, `{A = this fit}`, `[a, b]`, or one word, number or quoted text.
    fn given_value(&self, range: Range) -> Reading {
        let text = self.of(range);
        let words: Vec<&str> = text.split_whitespace().collect();
        let words = words.join(" ");
        let part = OfFit::ALL
            .iter()
            .find(|(_, w)| words.eq_ignore_ascii_case(w));
        if let Some((part, _)) = part {
            return Ok(json!({"fit": part}));
        }
        let inside = |open: char, close: char| {
            let inner = text.strip_prefix(open)?.strip_suffix(close)?;
            let inner = Range::new(range.start + 1, range.start + 1 + inner.len());
            Some(trim(self.text, inner))
        };
        if let Some(inner) = inside('{', '}') {
            return Ok(json!({"each": self.given(inner)?}));
        }
        let one = |range: Range| -> Result<String, Fault> {
            match self.of(range).parse::<f64>() {
                Ok(_) => Ok(self.of(range).into()),
                Err(_) => self.name(range),
            }
        };
        if let Some(inner) = inside('[', ']') {
            let all = self.pieces(inner).into_iter().map(one);
            return Ok(json!({"list": all.collect::<Result<Vec<_>, _>>()?}));
        }
        Ok(json!({"text": one(range)?}))
    }

    /// Entries as an object, each name once.
    fn map(entries: Vec<(String, Value, Range)>) -> Reading {
        let mut out = Map::new();
        for (name, value, range) in entries {
            if out.contains_key(&name) {
                let message = format!("`{name}` is given twice");
                return Err(Fault::new("duplicate_field", range, message));
            }
            out.insert(name, value);
        }
        Ok(Value::Object(out))
    }

    /// An expression, whose fault keeps the column of an undeclared name.
    fn expression(&self, range: Range) -> Reading {
        expression_text::parse_value(self.of(range), self.names).map_err(|e| Fault {
            expression: true,
            range: Range::new((range.start + e.column - 1).min(range.end), range.end),
            ..Fault::new("", range, e.message)
        })
    }

    /// A number or a residual parameter.
    fn coefficient(&self, range: Range) -> Reading {
        if self.looks_numeric(range) {
            return Ok(json!({"constant": {"value": self.number(range)?}}));
        }
        Ok(json!({"residual": {"id": self.name(range)?}}))
    }

    /// The inside of `function(...)`.
    fn call(&self, range: Range, function: &str) -> Option<Range> {
        let open = eat(
            self.text,
            range.start,
            range.end,
            &[function.into(), "(".into()],
        )?;
        let close = range.end.checked_sub(1)?;
        let inside = Range::new(open, close.max(open));
        let whole = self.of(range).ends_with(')')
            && !top_level(self.text, inside)
                .iter()
                .any(|(i, _)| self.text[*i..].starts_with(')'));
        whole.then(|| trim(self.text, inside))
    }

    /// `B * log(source)`; `negative` where a minus stands before it.
    fn term(&self, range: Range, negative: bool, sources: &[&str]) -> Reading {
        let shape = || {
            Fault::new(
                "",
                range,
                format!("write `NAME * {0}` or `NAME * log({0})` here", sources[0]),
            )
        };
        let parts = self.split(range, &["*"]);
        let [(_, factor), (_, of)] = parts.as_slice() else {
            return Err(shape());
        };
        let mut found = None;
        for transform in ["identity", "log", "log1p"] {
            let inside = match transform {
                "identity" => Some(*of),
                function => self.call(*of, function),
            };
            let source = inside.and_then(|r| {
                let text = self.of(r);
                sources.iter().find(|s| text.eq_ignore_ascii_case(s))
            });
            found = found.or(source.map(|s| (transform, *s)));
        }
        let (transform, source) = found.ok_or_else(shape)?;
        let coefficient = self.signed(*factor, negative)?;
        let mut out = json!({"coefficient": coefficient, "transform": transform});
        if sources.len() > 1 {
            out["source"] = json!(source);
        }
        Ok(out)
    }

    /// A coefficient, a constant one taking the sign before it.
    fn signed(&self, range: Range, negative: bool) -> Reading {
        let mut value = self.coefficient(range)?;
        if negative {
            let Some(x) = value.pointer("/constant/value").and_then(Value::as_f64) else {
                return Err(Fault::new(
                    "",
                    range,
                    "a coefficient is added; give the parameter the sign it needs",
                ));
            };
            value["constant"]["value"] = json!(-x);
        }
        Ok(value)
    }

    /// A distribution's parameter: a coefficient, or a function of `prediction`.
    fn binding(&self, range: Range) -> Reading {
        let (link, inside) = [("log", "exp"), ("logit", "expit")]
            .into_iter()
            .find_map(|(link, function)| Some((link, self.call(range, function)?)))
            .unwrap_or(("identity", range));
        let terms = self.split(inside, &["+", "-"]);
        let (_, first) = terms[0];
        if !self.of(first).eq_ignore_ascii_case("prediction") {
            if link == "identity" && terms.len() == 1 {
                return self.coefficient(range);
            }
            return Err(Fault::new(
                "",
                first,
                "write a parameter, a number, or a function of `prediction` such as `prediction`, \
                 `exp(prediction)`, `expit(prediction + B * lag)`",
            ));
        }
        let rest = &terms[1..];
        if rest.is_empty() {
            return Ok(json!({"prediction": {"link": link}}));
        }
        if let [(sign, only)] = rest {
            if self.split(*only, &["*"]).len() == 1 {
                let shift = self.signed(*only, *sign == 1)?;
                return Ok(json!({"shifted": {"link": link, "shift": shift}}));
            }
        }
        let terms: Vec<Value> = rest
            .iter()
            .map(|(sign, r)| self.term(*r, *sign == 1, &["lag", "dt"]))
            .collect::<Result<_, _>>()?;
        Ok(json!({"lagged": {"link": link, "terms": terms}}))
    }

    /// Reads the text in `range` as `kind`; the inverse of [`Kind::write`].
    pub fn read(&self, kind: &Kind, range: Range) -> Reading {
        let text = self.of(range);
        match kind {
            Kind::Name => self.name(range).map(Value::String),
            Kind::Model if !text.starts_with('"') => Ok(json!(text)),
            Kind::Model => self.name(range).map(Value::String),
            Kind::Names => {
                let names = rows::names(text).map_err(|e| self.unread(range, e))?;
                Ok(names.into_iter().map(|(n, _)| json!(n)).collect())
            }
            Kind::Groups if !text.starts_with('(') => {
                let names = rows::names(text).map_err(|e| self.unread(range, e))?;
                Ok(names.into_iter().map(|(n, _)| json!([n])).collect())
            }
            Kind::Groups => self
                .pieces(range)
                .into_iter()
                .map(|group| match self.call(group, "") {
                    _ if !self.of(group).starts_with('(') || !self.of(group).ends_with(')') => {
                        Err(Fault::new("", group, "write each group as `(A, B)`"))
                    }
                    _ => {
                        let inside = Range::new(group.start + 1, group.end - 1);
                        self.read(&Kind::Names, trim(self.text, inside))
                    }
                })
                .collect(),
            Kind::Number => self.number(range),
            Kind::Integer => match text.parse::<u64>() {
                Ok(n) => Ok(json!(n)),
                Err(_) => Err(Fault::new(
                    "not_a_number",
                    range,
                    format!("`{text}` is not a whole number"),
                )),
            },
            Kind::Numbers => self
                .pieces(range)
                .into_iter()
                .map(|piece| self.number(piece))
                .collect(),
            Kind::Expression => self.expression(range),
            Kind::Unit if unit_end(self.text, range.start) != Some(range.end) => Err(Fault::new(
                "missing_unit",
                range,
                "a unit is written `[UNIT]`",
            )),
            Kind::Unit => Ok(json!({"symbol": &text[1..text.len() - 1]})),
            Kind::Code => Ok(json!({ "symbol": text })),
            Kind::Text => serde_json::from_str::<String>(text)
                .map(Value::String)
                .map_err(|_| Fault::new("", range, "write this text in quotes")),
            Kind::Json => json_of(text)
                .map_err(|e| Fault::new("", range, format!("this is a JSON value: {e}"))),
            Kind::Word(of) | Kind::Function(of) => {
                grammar_text::parse_value(of, &normal(text).replace(' ', "_"), self.names)
                    .map_err(|e| Fault::new("unknown_word", range, phrases(&e.message)))
            }
            Kind::Source | Kind::Computed if self.looks_numeric(range) => {
                Ok(json!({"source": "literal", "value": self.number(range)?}))
            }
            Kind::Source if text == "event" => Ok(json!({"source": "event"})),
            Kind::Source => Ok(json!({"source": "individual", "id": self.name(range)?})),
            Kind::Computed => {
                let individual = is_plain(text) && {
                    let classes = self.names.classes(text);
                    self.names.individuals.contains(text) && classes.len() == 1
                };
                if individual {
                    return Ok(json!({"source": "individual", "id": text}));
                }
                Ok(json!({"source": "expression", "expression": self.expression(range)?}))
            }
            Kind::Coefficient => self.coefficient(range),
            Kind::Bindings => Self::map(
                self.keyed(range)?
                    .into_iter()
                    .map(|(name, value)| Ok((name, self.binding(value)?, value)))
                    .collect::<Result<_, Fault>>()?,
            ),
            Kind::Logit => {
                let alone = is_plain(text)
                    && (self.names.residuals.contains(text) || self.names.classes(text).is_empty());
                if alone || text.starts_with('"') || self.looks_numeric(range) {
                    return self.coefficient(range);
                }
                Ok(json!({"expression": self.expression(range)?}))
            }
            Kind::Target if text.eq_ignore_ascii_case("reference") => Ok(json!({})),
            Kind::Target => {
                let pieces = self.split(range, &["+"]);
                let gaps = pieces
                    .iter()
                    .rev()
                    .map_while(|(_, r)| self.term(*r, false, &["dt"]).ok())
                    .count();
                let (logit, terms) = pieces.split_at(pieces.len() - gaps);
                let mut out = Map::new();
                if let (Some((_, first)), Some((_, last))) = (logit.first(), logit.last()) {
                    let logit = self.read(&Kind::Logit, Range::new(first.start, last.end))?;
                    out.insert("logit".into(), logit);
                }
                let terms: Vec<Value> = terms
                    .iter()
                    .map(|(_, r)| self.term(*r, false, &["dt"]))
                    .collect::<Result<_, _>>()?;
                if !terms.is_empty() {
                    out.insert("gap_terms".into(), json!(terms));
                }
                Ok(Value::Object(out))
            }
            Kind::Weight => {
                let terms = self.split(range, &["+"]);
                let [(_, intercept), (_, slope)] = terms.as_slice() else {
                    return self.coefficient(range);
                };
                let parts = self.split(*slope, &["*"]);
                let transform = |of: Range| match self.of(of) {
                    "prediction" => Some("identity"),
                    _ => self
                        .call(of, "log")
                        .filter(|r| self.of(*r) == "prediction")
                        .map(|_| "log"),
                };
                match parts.as_slice() {
                    [(_, slope), (_, of)] if transform(*of).is_some() => {
                        Ok(json!({"linear_in_prediction": {
                            "intercept": self.name(*intercept)?,
                            "slope": self.name(*slope)?,
                            "transform": transform(*of),
                        }}))
                    }
                    _ => Err(Fault::new(
                        "",
                        *slope,
                        "write `A + B * prediction` or `A + B * log(prediction)`",
                    )),
                }
            }
            Kind::Guard => {
                let mut any = Vec::new();
                for (_, clause) in self.split(range, &["or"]) {
                    let mut all = Vec::new();
                    for (_, test) in self.split(clause, &["and"]) {
                        let parts = self.split(test, &[">=", ">", "="]);
                        let [(_, left), (cmp, right)] = parts.as_slice() else {
                            return Err(Fault::new(
                                "",
                                test,
                                "a condition is `A > B`, `A >= B` or `A = B`, joined by `and` and `or`",
                            ));
                        };
                        let cmp = ["ge", "gt", "eq"][*cmp];
                        all.push(json!({
                            "cmp": cmp,
                            "lhs": self.expression(*left)?,
                            "rhs": self.expression(*right)?,
                        }));
                    }
                    any.push(json!({ "all": all }));
                }
                Ok(json!({ "any": any }))
            }
            Kind::Pairs => Self::map(
                self.pieces(range)
                    .into_iter()
                    .map(|pair| {
                        let words = crate::syntax::pieces(self.text, pair);
                        let [covariate, level] = words.as_slice() else {
                            return Err(Fault::new("", pair, "write `COVARIATE LEVEL` here"));
                        };
                        Ok((self.name(*covariate)?, json!(self.name(*level)?), pair))
                    })
                    .collect::<Result<_, Fault>>()?,
            ),
            Kind::Amounts => Self::map(
                self.pieces(range)
                    .into_iter()
                    .map(|pair| {
                        let words = crate::syntax::pieces(self.text, pair);
                        let [name, number] = words.as_slice() else {
                            return Err(Fault::new("", pair, "write `NAME N` here"));
                        };
                        Ok((self.name(*name)?, self.number(*number)?, pair))
                    })
                    .collect::<Result<_, Fault>>()?,
            ),
            Kind::Map => Self::map(
                self.keyed(range)?
                    .into_iter()
                    .map(|(name, value)| Ok((name, json!(self.name(value)?), value)))
                    .collect::<Result<_, Fault>>()?,
            ),
            Kind::Stoichiometry => {
                let sides = self.split(range, &["->"]);
                let [(_, from), (_, to)] = sides.as_slice() else {
                    return Err(Fault::new(
                        "",
                        range,
                        "a reaction is written `A + 2 B -> C`",
                    ));
                };
                let mut out = Vec::new();
                for (side, sign) in [(from, -1.0), (to, 1.0)] {
                    if self.of(*side).eq_ignore_ascii_case("nothing") {
                        continue;
                    }
                    for (_, species) in self.split(*side, &["+"]) {
                        let words = crate::syntax::pieces(self.text, species);
                        let (count, name) = match words.as_slice() {
                            [name] => (1.0, *name),
                            [count, name] => (self.number(*count)?.as_f64().unwrap_or(1.0), *name),
                            _ => return Err(Fault::new("", *side, "write `A + 2 B` here")),
                        };
                        out.push((self.name(name)?, json!(sign * count), species));
                    }
                }
                Self::map(out)
            }
            Kind::Matrix => serde_json::from_str::<Vec<Vec<f64>>>(text)
                .map(|m| json!(m))
                .map_err(|_| Fault::new("", range, "a matrix is written `[[1, 0], [0, 1]]`")),
            Kind::Any(of) => grammar_text::parse_compact(of, text, self.names).or_else(|error| {
                let word = normal(text).replace(' ', "_");
                (word != text && is_plain(&word))
                    .then(|| grammar_text::parse_compact(of, &word, self.names).ok())
                    .flatten()
                    .ok_or_else(|| self.unread(range, error))
            }),
            Kind::Phrase(of) => read_phrase(table(of), self.text, range, self.names),
            Kind::Argument => {
                let text = self.of(range);
                let wrong = || {
                    let message = "an argument is a number with its unit, such as `0.9 [L/h]`, a \
                                   whole number, `true` or `false`, or a name";
                    Fault::new("", range, message)
                };
                if let Some((number, unit)) = text.split_once('[') {
                    let value: f64 = number.trim().parse().map_err(|_| wrong())?;
                    let unit = unit.strip_suffix(']').ok_or_else(wrong)?;
                    return Ok(json!({"value": value, "unit": unit}));
                }
                match text.parse::<Value>() {
                    Ok(Value::Object(_) | Value::Array(_) | Value::Null) => Err(wrong()),
                    Ok(value) => Ok(value),
                    Err(_) => self.name(range).map(|name| json!(name)),
                }
            }
            Kind::Port => self.of_child(range, "port"),
            Kind::Members => self
                .pieces(range)
                .into_iter()
                .map(|piece| self.of_child(piece, "parameter"))
                .collect(),
            Kind::Call => {
                let pieces = self.pieces(range);
                let of = pieces[0];
                if !self.of(of).starts_with('"') {
                    let message = "the name comes first, in quotes";
                    return Err(Fault::new("", of, message));
                }
                let of = self.name(of)?;
                let given = match pieces.get(1) {
                    Some(first) => self.given(Range::new(first.start, range.end))?,
                    None => Vec::new(),
                };
                Ok(json!({"of": of, "given": given}))
            }
        }
    }
}

/// A message that lists the grammar's words, with the words as phrases.
fn phrases(message: &str) -> String {
    message.replace('_', " ")
}

#[cfg(test)]
impl Kind {
    pub fn sample(&self) -> String {
        match self {
            Self::Name => "N1".into(),
            Self::Model => "a-model".into(),
            Self::Names => "A, B".into(),
            Self::Groups => "(A, B), (C, D)".into(),
            Self::Number => "-2.5".into(),
            Self::Integer => "3".into(),
            Self::Numbers => "0.5, 2".into(),
            Self::Expression => "P + 1".into(),
            Self::Unit => "[mg/L]".into(),
            Self::Code => "mg/L".into(),
            Self::Text => "\"a text\"".into(),
            Self::Json => "{\"a\": [1]}".into(),
            Self::Word(of) | Self::Function(of) => {
                let schema = crate::spellings::tests::schema();
                let of = &schema["$defs"][of];
                let parts = of["oneOf"].as_array().cloned().unwrap_or(vec![of.clone()]);
                let first = parts
                    .iter()
                    .find_map(|p| p["enum"][0].as_str().or(p["const"].as_str()))
                    .expect("an enumeration");
                match self {
                    Self::Word(_) => phrase(first),
                    _ => first.into(),
                }
            }
            Self::Source => "I_i".into(),
            Self::Computed => "P * 2".into(),
            Self::Coefficient => "P".into(),
            Self::Bindings => "mu = exp(prediction - 2), sigma = P".into(),
            Self::Logit => "P".into(),
            Self::Target => "P * 2 + P * log(dt)".into(),
            Self::Weight => "A + B * log(prediction)".into(),
            Self::Guard => "P > 1 and P = 2 or P >= 3".into(),
            Self::Pairs => "RACE B, SEX F".into(),
            Self::Amounts => "A 2, B 0.5".into(),
            Self::Map => "ETA_A = X, ETA_B = Y".into(),
            Self::Stoichiometry => "A + 2 B -> C".into(),
            Self::Matrix => "[[1, 0], [0, 1]]".into(),
            Self::Any(of) => match of.as_str() {
                "SegmentLocationLaw" => "uniform over admissible cut sets".into(),
                "InadmissibleCount" => "error".into(),
                "ObservationLikelihood" => "poisson".into(),
                "HiddenEmission" => "mixed_likelihood(components = [])".into(),
                "AbsorptionModel" => "transit(n = 3, rate = K)".into(),
                "TransitShape" => "3".into(),
                "ReferenceDose" => {
                    "declared(administration = iv, amount = 1, offset = 0, rate = 2)".into()
                }
                "StateHistory" => {
                    "series(interpolation = step, offsets = [0], unit = [h], values = [1])".into()
                }
                "MetricKind" => "maximum".into(),
                "ProcessedWindow" => {
                    "literal(end = 24, end_side = before, start = 0, start_side = after)".into()
                }
                "Availability" => "after_window(before = refused)".into(),
                other => panic!("no example of {other}"),
            },
            Self::Argument => "0.9 [L/h]".into(),
            Self::Port => "pk.CP".into(),
            Self::Members => "pk.KA, pd.KA".into(),
            Self::Call => {
                r#""a-name", source = this fit, bind = {a = this fit}, n = [1, two], k = 0.5"#
                    .into()
            }
            Self::Phrase(of) => match of.as_str() {
                "ScaleDistribution" => "half normal, scale 1".into(),
                "TimeAnchor" => "IV dose record with tag FORM = tablet".into(),
                "ModelEventAction" => "IV dose of 500 with bioavailability I_i".into(),
                _ => "normal(mu = prediction + P * lag, sigma = P)".into(),
            },
        }
    }
}
