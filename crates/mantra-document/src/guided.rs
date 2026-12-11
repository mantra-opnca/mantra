//! Guided entry: one question at a time, answered in plain text.
//!
//! The state machine is headless. `next` reads a draft and says what to ask; `answer` turns the
//! author's text into the same typed operations the noninteractive leaves record, or into a retry
//! that says why. The CLI's `document prompt` and `build --interactive` and the R console loop all
//! drive it, so an answer means the same thing wherever it is typed. Nothing is defaulted: a
//! schema default or example is offered and labelled, never written.

use crate::catalog::{Context, Entry};
use crate::draft::{Draft, Literal, Operation};
use crate::lossless;
use crate::pointer;
use crate::schema::{scalar_text, ChildSchema, Facets, LocateError, SchemaGraph};
use crate::status;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DOCUMENT_PROMPT_SCHEMA: &str = "mantra.document-prompt/v1alpha1";

/// Where guided entry stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PromptState {
    /// A field wants an answer.
    Ask,
    /// Nothing is left to ask, but the document is not complete: a check layer still refuses
    /// it, or a required field was set aside.
    Review,
    /// The document passes every layer that can run; it can be exported.
    Complete,
}

/// One alternative offered at a choice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    /// The name the alternative is chosen by.
    pub label: String,
    /// What the alternative is, from the contract.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// The question at one pointer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Question {
    /// The instance pointer the answer is written at.
    pub pointer: String,
    /// What the answer is: `choice`, `object`, `element` (one more element of the array at
    /// `pointer`), `any`, or the field's scalar type (`string`, `number`, `integer`, `boolean`,
    /// or several joined by `or`).
    pub kind: String,
    /// For an `element`: what one element is, in the same words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<String>,
    /// Whether the contract requires the field.
    pub required: bool,
    /// The field's description, from the contract.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The alternatives of a choice (of an element, for an `element`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<Offer>,
    /// The values the schema allows, where it lists them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed: Vec<String>,
    /// Whether `:null` is an answer.
    pub nullable: bool,
    /// The schema's default: offered, never written unless given as the answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    /// The schema's examples: offered, never written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub examples: Vec<Value>,
    /// The value present, when the question edits one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current: Option<Value>,
    /// For an `element`: how many elements the array holds (absent: the array is absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elements: Option<usize>,
    /// The question as a person reads it.
    pub text: String,
}

/// What an answer did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// Operations were applied to the draft.
    Applied,
    /// The answer was refused; the draft is unchanged and the question stands.
    Retry,
    /// The question was set aside (`:skip`).
    Skipped,
    /// The last operation was taken back (`:back`).
    Back,
    /// Help was shown (`:help`); nothing changed.
    Help,
    /// The array being filled was closed (`:done` inside an array).
    Closed,
    /// A pointer was queued to be asked next (`:include`, `:edit`).
    Included,
    /// The author asked to save the draft (`:save`); the driver writes it.
    Saved,
    /// The author asked to stop (`:quit`); the driver writes nothing.
    Quit,
    /// The author asked to finish (`:done` with nothing asked); the driver exports if it can.
    Done,
}

/// What the last answer did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reply {
    pub outcome: Outcome,
    /// Why an answer was refused, or what a word did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// The operations the answer applied, as the draft records them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<Operation>,
}

/// One step of guided entry (`mantra.document-prompt/v1alpha1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Prompt {
    pub schema_version: String,
    /// The catalog key of the contract being built.
    pub key: String,
    pub state: PromptState,
    /// What the last answer did, when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<Reply>,
    /// What is asked now, under `ask`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<Question>,
    /// Under `review`: what still keeps the document from being complete.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
    /// The navigation words an answer may be.
    pub words: Vec<String>,
}

/// The next step for `draft`.
pub fn next(entry: &Entry, draft: &Draft, context: &Context) -> Prompt {
    let found = status::status(entry, draft, context, "DRAFT");
    let question = next_question(entry.graph(), draft, &found);
    let state = match (&question, found.complete) {
        (Some(_), _) => PromptState::Ask,
        (None, true) => PromptState::Complete,
        (None, false) => PromptState::Review,
    };
    let problems = if state == PromptState::Review {
        found
            .unresolved
            .iter()
            .map(|u| format!("{} needs a choice (set aside)", u.pointer))
            .chain(
                found
                    .missing
                    .iter()
                    .map(|m| format!("{} is required (set aside)", m.pointer)),
            )
            .chain(
                found
                    .check
                    .layers
                    .iter()
                    .flat_map(|layer| layer.diagnostics.iter())
                    .filter(|d| d.is_error())
                    .map(|d| d.line()),
            )
            .collect()
    } else {
        Vec::new()
    };
    Prompt {
        schema_version: DOCUMENT_PROMPT_SCHEMA.into(),
        key: entry.key.clone(),
        state,
        words: words(question.as_ref(), draft),
        reply: None,
        question,
        problems,
    }
}

fn words(question: Option<&Question>, draft: &Draft) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    if let Some(question) = question {
        words.push(":help".into());
        words.push(":skip".into());
        if question.nullable {
            words.push(":null".into());
        }
        let kind = question.element.as_deref().unwrap_or(&question.kind);
        if kind.contains("string") {
            words.push(":empty".into());
        }
        if kind == "choice" {
            words.push(":discard ALTERNATIVE".into());
        }
        if kind == "object" {
            words.push(":add".into());
        }
        if question.kind == "element" || !draft.cursor.is_empty() {
            words.extend([":done", ":remove N", ":move N M"].map(String::from));
        }
        words.extend([":string TEXT", ":number X", ":integer N", ":boolean B"].map(String::from));
    } else {
        words.push(":done".into());
    }
    words.extend(
        [
            ":back",
            ":include POINTER",
            ":edit POINTER",
            ":save",
            ":quit",
        ]
        .map(String::from),
    );
    words
}

fn next_question(graph: &SchemaGraph, draft: &Draft, found: &status::Status) -> Option<Question> {
    let required = |pointer: &str| found.missing.iter().any(|m| m.pointer == pointer);
    if let Some(pointer) = draft.pending.first() {
        return question_at(graph, draft, pointer, required(pointer));
    }
    let open = |pointer: &str, scope: Option<&str>| {
        !draft.visited.iter().any(|v| v == pointer)
            && scope.is_none_or(|scope| pointer.starts_with(&format!("{scope}/")))
    };
    let first = |scope: Option<&str>| {
        found
            .unresolved
            .iter()
            .map(|u| u.pointer.as_str())
            .find(|p| open(p, scope))
            .or_else(|| {
                found
                    .missing
                    .iter()
                    .map(|m| m.pointer.as_str())
                    .find(|p| open(p, scope))
            })
    };
    if let Some(scope) = draft.cursor.last() {
        if let Some(pointer) = first(Some(scope)) {
            return question_at(graph, draft, pointer, true);
        }
        return element_question(graph, draft, scope, false);
    }
    let pointer = first(None)?;
    question_at(graph, draft, pointer, true)
}

fn offers(graph: &SchemaGraph, union: &[String]) -> Vec<Offer> {
    graph
        .leaf_alternatives(union)
        .into_iter()
        .map(|a| Offer {
            label: a.label,
            description: a.description,
        })
        .collect()
}

fn blank(at: &str, kind: &str, required: bool, current: Option<Value>) -> Question {
    Question {
        pointer: at.into(),
        kind: kind.into(),
        element: None,
        required,
        description: None,
        alternatives: Vec::new(),
        allowed: Vec::new(),
        nullable: false,
        default: None,
        examples: Vec::new(),
        current,
        elements: None,
        text: String::new(),
    }
}

fn question_at(graph: &SchemaGraph, draft: &Draft, at: &str, required: bool) -> Option<Question> {
    let current = value_at(&draft.instance, at).cloned();
    let facets = match graph.locate(&draft.instance, at, &draft.choices) {
        // A union settled at this very pointer is asked again as the choice it is (`:edit`).
        Ok(located)
            if located
                .through
                .last()
                .is_some_and(|choice| choice.instance_pointer == at) =>
        {
            let union_at = &located.through.last().expect("checked").schema_pointer;
            match graph.facets(union_at) {
                Ok(union) if union.union.is_some() => Some(union),
                _ => located.facets,
            }
        }
        Ok(located) => located.facets,
        Err(LocateError::Unresolved {
            instance_pointer,
            candidates,
            ..
        }) if instance_pointer == at => {
            let mut question = blank(at, "choice", required, current);
            question.alternatives = candidates
                .into_iter()
                .map(|label| Offer {
                    label,
                    description: None,
                })
                .collect();
            return Some(finish(question));
        }
        Err(_) => return None,
    };
    let Some(facets) = facets else {
        let mut question = blank(at, "any", required, current);
        question.nullable = true;
        return Some(finish(question));
    };
    if facets.union.is_none() && facets.is_array() {
        return element_question(graph, draft, at, required);
    }
    let mut question = blank(at, &kind_of(&facets), required, current);
    question.description = facets.description.clone();
    question.alternatives = facets
        .union
        .as_ref()
        .map(|(_, union)| offers(graph, union))
        .unwrap_or_default();
    question.allowed = allowed(&facets);
    question.nullable = facets.nullable();
    question.default = facets.default.clone();
    question.examples = facets.examples.clone();
    Some(finish(question))
}

fn value_at<'v>(instance: &'v Value, at: &str) -> Option<&'v Value> {
    pointer::get(instance, &pointer::parse(at).ok()?)
}

fn kind_of(facets: &Facets) -> String {
    if facets.union.is_some() {
        "choice".into()
    } else if facets.is_object() && !facets.is_array() {
        "object".into()
    } else {
        let name = facets.type_name();
        let kinds: Vec<&str> = name.split(" or ").filter(|k| *k != "null").collect();
        if kinds.is_empty() {
            name
        } else {
            kinds.join(" or ")
        }
    }
}

fn allowed(facets: &Facets) -> Vec<String> {
    facets
        .enumeration
        .iter()
        .flatten()
        .chain(facets.constant.iter())
        .filter(|v| !v.is_null())
        .map(scalar_text)
        .collect()
}

fn element_question(
    graph: &SchemaGraph,
    draft: &Draft,
    at: &str,
    required: bool,
) -> Option<Question> {
    let facets = graph
        .locate(&draft.instance, at, &draft.choices)
        .ok()?
        .facets?;
    let count = value_at(&draft.instance, at)
        .and_then(Value::as_array)
        .map(Vec::len);
    let item = match graph.item_schema(&facets, count.unwrap_or(0)) {
        Some(ChildSchema::Declared(p)) => graph.facets(&p).ok(),
        _ => None,
    };
    let mut question = blank(at, "element", required, None);
    question.elements = count;
    question.examples = facets.examples.clone();
    question.description = facets.description.clone();
    match &item {
        Some(item) => {
            question.element = Some(kind_of(item));
            question.alternatives = item
                .union
                .as_ref()
                .map(|(_, union)| offers(graph, union))
                .unwrap_or_default();
            question.allowed = allowed(item);
            question.nullable = item.nullable();
            if question.description.is_none() {
                question.description = item.description.clone();
            }
        }
        None => {
            question.element = Some("any".into());
            question.nullable = true;
        }
    }
    Some(finish(question))
}

/// Writes the question's text.
fn finish(mut question: Question) -> Question {
    let place = if question.pointer.is_empty() {
        "(document)".to_string()
    } else {
        question.pointer.clone()
    };
    let mut lines = Vec::new();
    if question.kind == "element" {
        let element = question.element.as_deref().unwrap_or("any");
        lines.push(match question.elements {
            None => format!(
                "{place}: a list of {element}, absent{}. Give its first element, or :done for an empty list",
                if question.required { " and required" } else { "" }
            ),
            Some(n) => format!(
                "{place}: {n} element(s) so far. Give another {element}, or :done to close the list"
            ),
        });
    } else {
        lines.push(format!(
            "{place} ({}{})",
            question.kind,
            if question.required { ", required" } else { "" }
        ));
    }
    if let Some(description) = &question.description {
        lines.push(format!("  {description}"));
    }
    if !question.alternatives.is_empty() {
        lines.push("  choose one:".into());
        for (index, offer) in question.alternatives.iter().enumerate() {
            lines.push(match &offer.description {
                Some(d) => format!("    {}. {}: {}", index + 1, offer.label, first_sentence(d)),
                None => format!("    {}. {}", index + 1, offer.label),
            });
        }
    } else if !question.allowed.is_empty() {
        lines.push(format!("  one of: {}", question.allowed.join(", ")));
    }
    if question.kind == "object" || question.element.as_deref() == Some("object") {
        lines.push("  answer :add (or yes) to start it; its fields are asked next".into());
    }
    if let Some(default) = &question.default {
        lines.push(format!(
            "  schema default (offered, not written): {}",
            scalar_text(default)
        ));
    }
    if !question.examples.is_empty() {
        lines.push(format!(
            "  example (not written): {}",
            question
                .examples
                .iter()
                .map(scalar_text)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if let Some(current) = &question.current {
        lines.push(format!("  now: {}", scalar_text(current)));
    }
    question.text = lines.join("\n");
    question
}

fn first_sentence(text: &str) -> &str {
    match text.find(". ") {
        Some(end) => &text[..=end],
        None => text,
    }
}

fn reply(outcome: Outcome, message: Option<String>) -> Reply {
    Reply {
        outcome,
        message,
        operations: Vec::new(),
    }
}

/// Applies the author's answer `text` to the draft, or refuses it with a reason. The question
/// answered is the one `next` gives for the draft as it stands.
pub fn answer(entry: &Entry, draft: &mut Draft, context: &Context, text: &str) -> Reply {
    let graph = entry.graph();
    let text = text.trim_end_matches(['\n', '\r']);
    let found = status::status(entry, draft, context, "DRAFT");
    let question = next_question(graph, draft, &found);
    let (word, rest) = match text.strip_prefix(':') {
        Some(word) => match word.split_once(' ') {
            Some((w, r)) => (Some(w), r.trim()),
            None => (Some(word.trim()), ""),
        },
        None => (None, ""),
    };
    match word {
        Some("help") => {
            let prompt = next(entry, draft, context);
            let mut lines = vec![prompt
                .question
                .as_ref()
                .map_or_else(|| "nothing is asked now".to_string(), |q| q.text.clone())];
            lines.push(format!("words: {}", prompt.words.join("  ")));
            return reply(Outcome::Help, Some(lines.join("\n")));
        }
        Some("quit") => return reply(Outcome::Quit, None),
        Some("save") => return reply(Outcome::Saved, None),
        Some("back") => {
            return match draft.undo(graph) {
                Ok(Some((replayed, operation))) => {
                    *draft = replayed;
                    if let Some(last) = draft.visited.pop() {
                        draft.pending.retain(|p| p != &last);
                    }
                    reply(
                        Outcome::Back,
                        Some(format!("took back {}", describe(&operation))),
                    )
                }
                Ok(None) => reply(Outcome::Retry, Some("there is nothing to take back".into())),
                Err(refused) => reply(
                    Outcome::Retry,
                    Some(format!(
                        "the earlier operations no longer replay: {}",
                        refused
                            .iter()
                            .map(|d| d.line())
                            .collect::<Vec<_>>()
                            .join("; ")
                    )),
                ),
            };
        }
        Some(name @ ("include" | "edit")) => {
            if rest.is_empty() || pointer::parse(rest).is_err() {
                return reply(
                    Outcome::Retry,
                    Some(format!(
                        "give a pointer: :{name} /field (`mantra document show` lists the fields)"
                    )),
                );
            }
            if graph
                .locate(&draft.instance, rest, &draft.choices)
                .is_err_and(|e| !matches!(e, LocateError::Unresolved { .. }))
            {
                return reply(
                    Outcome::Retry,
                    Some(format!("{rest} is not a field of {}", entry.key)),
                );
            }
            draft.pending.retain(|p| p != rest);
            draft.pending.insert(0, rest.to_string());
            draft.visited.retain(|p| p != rest);
            return reply(Outcome::Included, Some(format!("{rest} is asked next")));
        }
        _ => {}
    }
    let Some(question) = question else {
        return match word {
            Some("done") => reply(Outcome::Done, None),
            _ => reply(
                Outcome::Retry,
                Some(
                    "nothing is asked now: :done to finish, :include POINTER to add a field, :back to take back"
                        .into(),
                ),
            ),
        };
    };
    let at = question.pointer.clone();
    let in_list = question.kind == "element";
    match word {
        Some("skip") => {
            draft.pending.retain(|p| p != &at);
            draft.cursor.retain(|p| p != &at);
            draft.visited.push(at.clone());
            return reply(Outcome::Skipped, Some(format!("{at} set aside")));
        }
        Some("done") if in_list && question.elements.is_none() => {
            // An absent list closed as given: written empty.
            let operation = Operation::Set {
                path: at.clone(),
                value: Literal::Array,
            };
            return apply_answer(entry, draft, &at, vec![operation], false);
        }
        Some("done") if in_list => {
            draft.pending.retain(|p| p != &at);
            draft.cursor.retain(|p| p != &at);
            draft.visited.push(at.clone());
            return reply(Outcome::Closed, Some(format!("{at} closed")));
        }
        Some("done") => {
            if let Some(open) = draft.cursor.pop() {
                draft.visited.push(open.clone());
                return reply(Outcome::Closed, Some(format!("{open} closed")));
            }
            return reply(
                Outcome::Retry,
                Some(format!("{at} is still asked: answer it, or :skip it")),
            );
        }
        Some(name @ ("remove" | "move")) => {
            let list = if in_list {
                Some(at.clone())
            } else {
                draft.cursor.last().cloned()
            };
            let Some(list) = list else {
                return reply(Outcome::Retry, Some("no list is being filled".into()));
            };
            let numbers: Vec<&str> = rest.split_whitespace().collect();
            let operation = match (name, numbers.as_slice()) {
                ("remove", [n]) => Operation::Remove {
                    path: pointer::child(&list, n),
                },
                ("move", [from, to]) => Operation::Move {
                    from: pointer::child(&list, from),
                    to: pointer::child(&list, to),
                },
                _ => {
                    return reply(
                        Outcome::Retry,
                        Some("give element numbers: :remove N or :move N M (from 0)".into()),
                    )
                }
            };
            return apply_answer(entry, draft, &list, vec![operation], true);
        }
        _ => {}
    }
    match operations_for(&question, word, rest, text) {
        Ok(operations) => apply_answer(entry, draft, &at, operations, in_list),
        Err(message) => reply(Outcome::Retry, Some(message)),
    }
}

fn describe(operation: &Operation) -> String {
    match operation {
        Operation::Set { path, .. }
        | Operation::Unset { path }
        | Operation::Insert { path, .. }
        | Operation::Remove { path }
        | Operation::Import { path, .. } => format!("{} at {path}", operation.word()),
        Operation::Choose {
            path, alternative, ..
        } => format!("choose {alternative} at {path}"),
        Operation::Move { from, to } => format!("move {from} to {to}"),
    }
}

/// The operations an answer means at `question`. A choice's `discarded` here only marks
/// `:discard`; the operation records what the choice actually drops.
fn operations_for(
    question: &Question,
    word: Option<&str>,
    rest: &str,
    text: &str,
) -> Result<Vec<Operation>, String> {
    let at = &question.pointer;
    let in_list = question.kind == "element";
    let target = if in_list {
        pointer::child(at, "-")
    } else {
        at.clone()
    };
    let kind = if in_list {
        question.element.clone().unwrap_or_else(|| "any".into())
    } else {
        question.kind.clone()
    };
    let write = |value: Literal| -> Operation {
        if in_list {
            Operation::Insert {
                path: target.clone(),
                value,
            }
        } else {
            Operation::Set {
                path: target.clone(),
                value,
            }
        }
    };
    let choose = |label: &str, discard: bool| -> Result<Vec<Operation>, String> {
        let label = pick(&question.alternatives, label).ok_or_else(|| {
            format!(
                "{label:?} is not one of: {}",
                question
                    .alternatives
                    .iter()
                    .map(|a| a.label.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        Ok(vec![Operation::Choose {
            path: target.clone(),
            alternative: label,
            discarded: if discard {
                vec!["*".into()]
            } else {
                Vec::new()
            },
        }])
    };
    match word {
        Some("null") => return Ok(vec![write(Literal::Null)]),
        Some("empty") => return Ok(vec![write(Literal::String(String::new()))]),
        Some("string") => return Ok(vec![write(Literal::String(rest.to_string()))]),
        Some("number") => return Ok(vec![write(number(rest)?)]),
        Some("integer") => return Ok(vec![write(integer(rest)?)]),
        Some("boolean") => return Ok(vec![write(Literal::Boolean(boolean(rest)?))]),
        Some("discard") if kind == "choice" => return choose(rest, true),
        Some("add") if kind == "object" => return Ok(vec![write(Literal::Object)]),
        Some(other) => {
            return Err(format!(
                "`:{other}` is not a word here; :help lists them (to give text that starts with `:`, answer :string TEXT)"
            ))
        }
        None => {}
    }
    match kind.as_str() {
        "choice" => choose(text.trim(), false),
        "object" => match text.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => Ok(vec![write(Literal::Object)]),
            _ => Err("answer :add (or yes) to start this object, or :skip".into()),
        },
        "any" => Err(
            "the schema declares nothing here: give the kind, as :string TEXT, :number X, :integer N or :boolean B"
                .into(),
        ),
        _ => scalar(&kind, &question.allowed, text).map(|value| vec![write(value)]),
    }
}

fn pick(alternatives: &[Offer], text: &str) -> Option<String> {
    if let Some(offer) = alternatives.iter().find(|a| a.label == text) {
        return Some(offer.label.clone());
    }
    let index: usize = text.parse().ok()?;
    alternatives
        .get(index.checked_sub(1)?)
        .map(|a| a.label.clone())
}

fn number(text: &str) -> Result<Literal, String> {
    let text = text.trim();
    // JSON's own number syntax, as `--number` takes it: no leading zero, `+`, bare `.5`.
    if serde_json::from_str::<serde_json::Number>(text).is_err() {
        return Err(format!(
            "{text:?} is not a number as JSON writes one (`7`, `0.5`, `-1e-3`)"
        ));
    }
    // Written without a fraction or exponent: kept as written (`0`, not `0.0`), exactly.
    if !text.contains(['.', 'e', 'E']) {
        if let Ok(literal) = integer(text) {
            return Ok(literal);
        }
    }
    let x: f64 = text
        .parse()
        .map_err(|_| format!("{text:?} is not a number"))?;
    if !x.is_finite() {
        return Err(format!("{text:?} is not a finite number"));
    }
    if let Some(finding) = lossless::number_finding(text, "") {
        if finding.is_error() {
            return Err(finding.message);
        }
    }
    Ok(Literal::Number(x))
}

fn integer(text: &str) -> Result<Literal, String> {
    let text = text.trim();
    if let Ok(n) = text.parse::<i64>() {
        Ok(Literal::Integer(n.into()))
    } else if let Ok(n) = text.parse::<u64>() {
        Ok(Literal::Integer(n.into()))
    } else {
        Err(format!("{text:?} is not a whole number within 64 bits"))
    }
}

fn boolean(text: &str) -> Result<bool, String> {
    match text.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "y" => Ok(true),
        "false" | "no" | "n" => Ok(false),
        other => Err(format!("{other:?} is not true or false (yes or no)")),
    }
}

/// A plain answer read as the field's scalar kind. Where the field admits a string and the text
/// also reads as another kind, the answer is ambiguous and the author names the kind.
fn scalar(kind: &str, allowed: &[String], text: &str) -> Result<Literal, String> {
    let kinds: Vec<&str> = kind.split(" or ").collect();
    let admits_string = kinds.contains(&"string");
    if text.is_empty() {
        return Err(if admits_string {
            "an empty answer is not a value: give one, :empty for the empty string, or :skip".into()
        } else {
            "an empty answer is not a value: give one, or :skip".into()
        });
    }
    // A listed value, by its text or its number in the list.
    if !allowed.is_empty() && admits_string {
        if allowed.iter().any(|a| a == text) {
            return Ok(Literal::String(text.into()));
        }
        if let Some(value) = text
            .parse::<usize>()
            .ok()
            .and_then(|i| allowed.get(i.checked_sub(1)?))
        {
            return Ok(Literal::String(value.clone()));
        }
    }
    let mut readings: Vec<(&str, Literal)> = Vec::new();
    for kind in &kinds {
        let reading = match *kind {
            "integer" => integer(text).ok(),
            "number" => number(text).ok(),
            "boolean" => boolean(text).ok().map(Literal::Boolean),
            _ => None,
        };
        if let Some(reading) = reading {
            readings.push((kind, reading));
        }
    }
    match (admits_string, readings.len()) {
        (true, 0) => Ok(Literal::String(text.into())),
        (true, _) => Err(format!(
            "{text:?} reads as a string and as {}: answer :string {text} or :{} {text}",
            article(readings[0].0),
            readings[0].0
        )),
        (false, 0) => Err(format!("{text:?} is not {}", article(kind))),
        (false, _) => Ok(readings.remove(0).1),
    }
}

fn article(kind: &str) -> String {
    if kind.starts_with(['a', 'e', 'i', 'o', 'u']) {
        format!("an {kind}")
    } else {
        format!("a {kind}")
    }
}

fn apply_answer(
    entry: &Entry,
    draft: &mut Draft,
    at: &str,
    operations: Vec<Operation>,
    in_list: bool,
) -> Reply {
    let graph = entry.graph();
    let mut trial = draft.clone();
    let mut recorded = Vec::new();
    for operation in operations {
        let result = match operation {
            Operation::Choose {
                path,
                alternative,
                discarded,
            } => trial
                .choose(graph, &path, &alternative, !discarded.is_empty())
                .map(|_| ()),
            other => trial.apply(graph, other).map(|_| ()),
        };
        if let Err(refused) = result {
            let message = refused
                .iter()
                .map(|d| {
                    if d.code == "choice_discards" {
                        format!(
                            "{}; answer :discard with the alternative to accept that",
                            d.message
                        )
                    } else {
                        d.message.clone()
                    }
                })
                .collect::<Vec<_>>()
                .join("; ");
            return reply(Outcome::Retry, Some(message));
        }
        recorded.push(trial.operations.last().cloned().expect("applied above"));
    }
    *draft = trial;
    draft.pending.retain(|p| p != at);
    if in_list {
        if draft.cursor.last().map(String::as_str) != Some(at) {
            draft.cursor.retain(|p| p != at);
            draft.cursor.push(at.to_string());
        }
    } else if !draft.visited.iter().any(|v| v == at) {
        draft.visited.push(at.to_string());
    }
    // A list removed or replaced is no longer being filled.
    let instance = &draft.instance;
    draft
        .cursor
        .retain(|p| value_at(instance, p).is_some_and(Value::is_array));
    Reply {
        outcome: Outcome::Applied,
        message: None,
        operations: recorded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Role;
    use serde_json::json;

    fn entry(schema: Value) -> Entry {
        let mut entry = Entry::new("t", Role::Input, "T", schema);
        entry.deserialize = Some(Box::new(|_| Ok(crate::catalog::Typed::default())));
        entry
    }

    fn schema() -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "schema_version": {"const": "t/v1"},
                "name": {"type": "string", "description": "A name."},
                "count": {"type": "integer", "format": "uint8"},
                "kind": {"type": "string", "enum": ["a", "b"]},
                "label": {"type": ["string", "number"]},
                "flag": {"type": "boolean", "default": false},
                "tags": {"type": "array", "items": {"type": "string"}},
                "shape": {"oneOf": [
                    {"type": "object", "properties": {"kind": {"const": "circle"}, "r": {"type": "number"}}, "required": ["kind", "r"], "additionalProperties": false},
                    {"type": "object", "properties": {"kind": {"const": "square"}, "side": {"type": "number"}}, "required": ["kind", "side"], "additionalProperties": false}
                ]}
            },
            "required": ["schema_version", "name", "count", "kind", "tags", "shape"],
            "additionalProperties": false
        })
    }

    /// Answers each question by its pointer (`*` for an element of a list), until a pointer
    /// with no answer is asked.
    fn session(entry: &Entry, draft: &mut Draft, answers: &[(&str, &str)]) -> Vec<Reply> {
        let mut replies = Vec::new();
        let mut given = answers.to_vec();
        while let Some(question) = next(entry, draft, &Context::default()).question {
            let key = if question.kind == "element" {
                format!("{}/*", question.pointer)
            } else {
                question.pointer.clone()
            };
            let Some(index) = given.iter().position(|(p, _)| *p == key) else {
                break;
            };
            let (_, text) = given.remove(index);
            replies.push(answer(entry, draft, &Context::default(), text));
        }
        replies
    }

    const SQUARE: &[(&str, &str)] = &[
        ("/name", "007"),
        ("/count", "12"),
        ("/kind", "b"),
        ("/tags/*", "x"),
        ("/tags/*", "y"),
        ("/tags/*", ":done"),
        ("/shape", "2"),
        ("/shape/side", "3.5"),
    ];

    #[test]
    fn a_scripted_session_builds_the_document_with_no_json() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        // Required fields are asked in the order the contract declares them.
        let first = next(&entry, &draft, &Context::default());
        assert_eq!(first.question.as_ref().unwrap().pointer, "/name");
        let replies = session(&entry, &mut draft, SQUARE);
        // "007" is a string here: the field takes text however numeric it looks.
        assert!(
            replies.iter().all(|r| r.outcome != Outcome::Retry),
            "{replies:?}"
        );
        assert_eq!(replies.len(), SQUARE.len());
        assert_eq!(
            draft.instance,
            json!({"schema_version": "t/v1", "shape": {"kind": "square", "side": 3.5},
                   "name": "007", "count": 12, "kind": "b", "tags": ["x", "y"]})
        );
        assert_eq!(
            next(&entry, &draft, &Context::default()).state,
            PromptState::Complete
        );
    }

    #[test]
    fn a_refused_answer_changes_nothing_and_says_why() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        session(&entry, &mut draft, &[("/name", "n")]);
        assert_eq!(
            next(&entry, &draft, &Context::default())
                .question
                .unwrap()
                .pointer,
            "/count"
        );
        let before = draft.clone();
        for bad in ["300", "1.5", "", "twelve", ":frobnicate", ":add"] {
            let r = answer(&entry, &mut draft, &Context::default(), bad);
            assert_eq!(r.outcome, Outcome::Retry, "{bad:?}");
            assert!(r.message.is_some());
            assert_eq!(draft, before, "{bad:?} changed the draft");
        }
    }

    #[test]
    fn an_ambiguous_scalar_is_named_and_the_kind_settles_it() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        answer(&entry, &mut draft, &Context::default(), ":include /label");
        let r = answer(&entry, &mut draft, &Context::default(), "42");
        assert_eq!(r.outcome, Outcome::Retry);
        assert!(r.message.unwrap().contains(":string 42"));
        let r = answer(&entry, &mut draft, &Context::default(), ":string 42");
        assert_eq!(r.outcome, Outcome::Applied);
        assert_eq!(draft.instance["label"], json!("42"));
    }

    #[test]
    fn a_default_is_offered_never_written() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        answer(&entry, &mut draft, &Context::default(), ":include /flag");
        let prompt = next(&entry, &draft, &Context::default());
        let question = prompt.question.unwrap();
        assert_eq!(question.pointer, "/flag");
        assert_eq!(question.default, Some(json!(false)));
        assert!(question.text.contains("not written"));
        assert!(draft.instance.get("flag").is_none());
    }

    #[test]
    fn back_takes_the_last_operation_back() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        session(&entry, &mut draft, &[("/name", "n"), ("/count", "2")]);
        assert_eq!(draft.instance["count"], json!(2));
        let r = answer(&entry, &mut draft, &Context::default(), ":back");
        assert_eq!(r.outcome, Outcome::Back);
        assert!(draft.instance.get("count").is_none());
        let asked = next(&entry, &draft, &Context::default()).question.unwrap();
        assert_eq!(asked.pointer, "/count");
    }

    #[test]
    fn a_choice_that_drops_values_needs_discard() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        session(&entry, &mut draft, SQUARE);
        answer(&entry, &mut draft, &Context::default(), ":edit /shape");
        let asked = next(&entry, &draft, &Context::default()).question.unwrap();
        assert_eq!(
            (asked.pointer.as_str(), asked.kind.as_str()),
            ("/shape", "choice")
        );
        let r = answer(&entry, &mut draft, &Context::default(), "circle");
        assert_eq!(r.outcome, Outcome::Retry, "{r:?}");
        assert!(r.message.unwrap().contains(":discard"));
        assert_eq!(draft.instance["shape"]["side"], json!(3.5));
        let r = answer(&entry, &mut draft, &Context::default(), ":discard circle");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["shape"], json!({"kind": "circle"}));
    }

    #[test]
    fn skipping_a_required_field_ends_in_review_not_complete() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        let mut answers = SQUARE.to_vec();
        answers[0] = ("/name", ":skip");
        session(&entry, &mut draft, &answers);
        let prompt = next(&entry, &draft, &Context::default());
        assert_eq!(prompt.state, PromptState::Review);
        assert!(prompt.problems.iter().any(|p| p.contains("/name")));
    }
}
