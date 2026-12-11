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
    // A queued pointer that is no longer a question (its enclosing choice went another way) is
    // passed over, never left to stall the session.
    if let Some(question) = draft
        .pending
        .iter()
        .find_map(|pointer| question_at(graph, draft, pointer, required(pointer)))
    {
        return Some(question);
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
            // Nothing lies below a value the schema types as a scalar (a string, a number).
            let parent = &rest[..rest.rfind('/').unwrap_or(0)];
            let under_scalar = !rest.is_empty()
                && graph
                    .locate(&draft.instance, parent, &draft.choices)
                    .ok()
                    .and_then(|located| located.facets)
                    .is_some_and(|f| {
                        f.union.is_none()
                            && f.types
                                .as_ref()
                                .is_some_and(|t| !t.contains("object") && !t.contains("array"))
                    });
            if under_scalar {
                return reply(
                    Outcome::Retry,
                    Some(format!("{rest} is not a field of {}", entry.key)),
                );
            }
            // A field below a choice not yet made is asked after that choice.
            let choice_first = match graph.locate(&draft.instance, rest, &draft.choices) {
                Err(LocateError::Unresolved {
                    instance_pointer, ..
                }) if instance_pointer != rest => Some(instance_pointer),
                Err(LocateError::Unresolved { .. }) | Ok(_) => None,
                Err(_) => {
                    return reply(
                        Outcome::Retry,
                        Some(format!("{rest} is not a field of {}", entry.key)),
                    );
                }
            };
            draft.pending.retain(|p| p != rest);
            draft.pending.insert(0, rest.to_string());
            draft.visited.retain(|p| p != rest);
            if let Some(choice) = choice_first {
                draft.pending.retain(|p| *p != choice);
                draft.pending.insert(0, choice.clone());
                draft.visited.retain(|p| *p != choice);
                return reply(
                    Outcome::Included,
                    Some(format!(
                        "{rest} lies under the choice at {choice}: that is asked first, then {rest}"
                    )),
                );
            }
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

    /// A contract with a list of objects, a nested object, fields the schema leaves free, a
    /// null-only field and a described choice.
    fn rich_schema() -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "schema_version": {"const": "r/v1"},
                "items": {"type": "array", "description": "The items.", "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "weight": {"type": "number"}},
                    "required": ["id"], "additionalProperties": false}},
                "opts": {"type": "object", "properties": {"depth": {"type": "integer"}},
                         "required": ["depth"], "additionalProperties": false},
                "free": {"type": "object"},
                "anything": {"type": "array"},
                "nothing": {"type": "null"},
                "big": {"type": "integer", "examples": [5, 6]},
                "note": {"type": ["string", "null"]},
                "on": {"type": "boolean"},
                "mode": {"description": "How it runs.", "oneOf": [
                    {"description": "Fast mode. Skips checks.", "type": "object",
                     "properties": {"kind": {"const": "fast"}}, "required": ["kind"],
                     "additionalProperties": false},
                    {"description": "Slow mode", "type": "object",
                     "properties": {"kind": {"const": "slow"}}, "required": ["kind"],
                     "additionalProperties": false}
                ]}
            },
            "required": ["schema_version", "items", "opts"],
            "additionalProperties": false
        })
    }

    fn ask(entry: &Entry, draft: &Draft) -> Question {
        next(entry, draft, &Context::default())
            .question
            .expect("a question is asked")
    }

    fn say(entry: &Entry, draft: &mut Draft, text: &str) -> Reply {
        answer(entry, draft, &Context::default(), text)
    }

    /// Asserts `text` is refused at the current question, with a message holding `says`, and
    /// that the draft is unchanged.
    fn refused(entry: &Entry, draft: &mut Draft, text: &str, says: &str) {
        let before = draft.clone();
        let r = say(entry, draft, text);
        assert_eq!(r.outcome, Outcome::Retry, "{text:?}: {r:?}");
        let message = r.message.unwrap_or_default();
        assert!(message.contains(says), "{text:?}: {message}");
        assert_eq!(*draft, before, "{text:?} changed the draft");
    }

    #[test]
    fn help_repeats_the_question_with_its_words_and_changes_nothing() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        let before = draft.clone();
        let r = say(&entry, &mut draft, ":help");
        assert_eq!(r.outcome, Outcome::Help);
        let message = r.message.unwrap();
        assert!(message.starts_with("/name (string, required)"), "{message}");
        assert!(message.contains("  A name."), "{message}");
        assert!(message.contains("words: :help  :skip  :empty"), "{message}");
        assert_eq!(draft, before);
        // With nothing left to ask, help says so and offers :done.
        session(&entry, &mut draft, SQUARE);
        let r = say(&entry, &mut draft, ":help");
        assert_eq!(r.outcome, Outcome::Help);
        let message = r.message.unwrap();
        assert!(message.starts_with("nothing is asked now"), "{message}");
        assert!(message.contains("words: :done  :back"), "{message}");
    }

    #[test]
    fn the_words_offered_follow_the_question() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        // A list of objects: the element words and :add, no :null or :empty.
        let prompt = next(&entry, &draft, &Context::default());
        let question = prompt.question.as_ref().unwrap();
        assert_eq!(
            (question.pointer.as_str(), question.kind.as_str()),
            ("/items", "element")
        );
        assert_eq!(question.element.as_deref(), Some("object"));
        for word in [":add", ":done", ":remove N", ":move N M"] {
            assert!(prompt.words.iter().any(|w| w == word), "{word}");
        }
        assert!(!prompt.words.iter().any(|w| w == ":null" || w == ":empty"));
        assert!(question.text.contains("answer :add (or yes) to start it"));
        assert!(question
            .text
            .starts_with("/items: a list of object, absent and required."));
        // A nullable text field: :null and :empty, and no list words.
        say(&entry, &mut draft, ":include /note");
        let prompt = next(&entry, &draft, &Context::default());
        assert_eq!(prompt.question.as_ref().unwrap().kind, "string");
        assert!(prompt.question.as_ref().unwrap().nullable);
        for word in [":null", ":empty"] {
            assert!(prompt.words.iter().any(|w| w == word), "{word}");
        }
        assert!(!prompt.words.iter().any(|w| w == ":done" || w == ":add"));
        // A choice: :discard.
        say(&entry, &mut draft, ":include /mode");
        let prompt = next(&entry, &draft, &Context::default());
        assert_eq!(prompt.question.as_ref().unwrap().kind, "choice");
        assert!(prompt.words.iter().any(|w| w == ":discard ALTERNATIVE"));
    }

    #[test]
    fn a_choice_offers_each_alternative_by_the_first_sentence_of_its_description() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        // An unsettled choice offers the alternatives by name alone.
        say(&entry, &mut draft, ":include /mode");
        let question = ask(&entry, &draft);
        assert!(question.text.contains("    1. fast\n"), "{}", question.text);
        assert_eq!(say(&entry, &mut draft, "fast").outcome, Outcome::Applied);
        // Asked again as the choice it is, each alternative carries its description's first
        // sentence.
        say(&entry, &mut draft, ":edit /mode");
        let question = ask(&entry, &draft);
        assert_eq!(question.kind, "choice");
        assert_eq!(question.current, Some(json!({"kind": "fast"})));
        assert_eq!(question.description.as_deref(), Some("How it runs."));
        let labels: Vec<&str> = question
            .alternatives
            .iter()
            .map(|a| a.label.as_str())
            .collect();
        assert_eq!(labels, ["fast", "slow"]);
        assert!(
            question.text.contains("    1. fast: Fast mode.\n"),
            "{}",
            question.text
        );
        assert!(!question.text.contains("Skips checks"));
        assert!(question.text.contains("    2. slow: Slow mode"));
    }

    #[test]
    fn a_choice_by_an_unknown_name_or_number_lists_the_alternatives() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        answer(&entry, &mut draft, &Context::default(), ":include /shape");
        assert_eq!(ask(&entry, &draft).kind, "choice");
        for bad in ["hexagon", "0", "3"] {
            refused(
                &entry,
                &mut draft,
                bad,
                &format!("{bad:?} is not one of: circle, square"),
            );
        }
        let r = say(&entry, &mut draft, "1");
        assert_eq!(r.outcome, Outcome::Applied);
        assert_eq!(draft.instance["shape"], json!({"kind": "circle"}));
    }

    #[test]
    fn a_list_of_objects_asks_each_elements_fields_then_closes() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        // An object element is started by :add, recorded as an insert at the list's end.
        let r = say(&entry, &mut draft, ":add");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(
            r.operations,
            vec![Operation::Insert {
                path: "/items/-".into(),
                value: Literal::Object
            }]
        );
        assert_eq!(draft.cursor, vec!["/items".to_string()]);
        // The element's own required field is asked next, as required.
        let question = ask(&entry, &draft);
        assert_eq!(
            (question.pointer.as_str(), question.required),
            ("/items/0/id", true)
        );
        assert_eq!(say(&entry, &mut draft, "a1").outcome, Outcome::Applied);
        // Then the list again, with its count.
        let question = ask(&entry, &draft);
        assert_eq!(
            (question.pointer.as_str(), question.elements),
            ("/items", Some(1))
        );
        assert!(question
            .text
            .starts_with("/items: 1 element(s) so far. Give another object"));
        assert_eq!(say(&entry, &mut draft, "yes").outcome, Outcome::Applied);
        assert_eq!(ask(&entry, &draft).pointer, "/items/1/id");
        assert_eq!(say(&entry, &mut draft, "a2").outcome, Outcome::Applied);
        let r = say(&entry, &mut draft, ":done");
        assert_eq!(r.outcome, Outcome::Closed);
        assert_eq!(r.message.as_deref(), Some("/items closed"));
        assert!(draft.cursor.is_empty());
        // A plain object is started by yes, never by another word.
        let question = ask(&entry, &draft);
        assert_eq!(
            (question.pointer.as_str(), question.kind.as_str()),
            ("/opts", "object")
        );
        assert!(next(&entry, &draft, &Context::default())
            .words
            .iter()
            .any(|w| w == ":add"));
        refused(&entry, &mut draft, "no", "answer :add (or yes)");
        let r = say(&entry, &mut draft, "Y");
        assert_eq!(r.outcome, Outcome::Applied);
        assert_eq!(ask(&entry, &draft).pointer, "/opts/depth");
        assert_eq!(say(&entry, &mut draft, "4").outcome, Outcome::Applied);
        assert_eq!(
            draft.instance,
            json!({"schema_version": "r/v1", "items": [{"id": "a1"}, {"id": "a2"}],
                   "opts": {"depth": 4}})
        );
        assert_eq!(
            next(&entry, &draft, &Context::default()).state,
            PromptState::Complete
        );
    }

    #[test]
    fn done_at_an_elements_field_closes_the_enclosing_list() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        say(&entry, &mut draft, ":add");
        assert_eq!(ask(&entry, &draft).pointer, "/items/0/id");
        let r = say(&entry, &mut draft, ":done");
        assert_eq!(r.outcome, Outcome::Closed);
        assert_eq!(r.message.as_deref(), Some("/items closed"));
        assert!(draft.cursor.is_empty());
        assert!(draft.visited.iter().any(|v| v == "/items"));
        assert_eq!(draft.instance["items"], json!([{}]));
    }

    #[test]
    fn remove_at_an_elements_field_edits_the_enclosing_list() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        say(&entry, &mut draft, ":add");
        assert_eq!(ask(&entry, &draft).pointer, "/items/0/id");
        let r = say(&entry, &mut draft, ":remove 0");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(
            r.operations,
            vec![Operation::Remove {
                path: "/items/0".into()
            }]
        );
        assert_eq!(draft.instance["items"], json!([]));
        let question = ask(&entry, &draft);
        assert_eq!(
            (question.pointer.as_str(), question.elements),
            ("/items", Some(0))
        );
    }

    #[test]
    fn done_on_a_plain_field_is_refused() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        refused(
            &entry,
            &mut draft,
            ":done",
            "/name is still asked: answer it, or :skip it",
        );
    }

    #[test]
    fn done_on_an_absent_list_writes_it_empty() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        session(
            &entry,
            &mut draft,
            &[("/name", "n"), ("/count", "1"), ("/kind", "a")],
        );
        let question = ask(&entry, &draft);
        assert_eq!(
            (question.pointer.as_str(), question.elements),
            ("/tags", None)
        );
        assert!(question.text.contains("or :done for an empty list"));
        let r = say(&entry, &mut draft, ":done");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(
            r.operations,
            vec![Operation::Set {
                path: "/tags".into(),
                value: Literal::Array
            }]
        );
        assert_eq!(draft.instance["tags"], json!([]));
        // The list written empty is closed as given: the next field is asked.
        assert!(draft.cursor.is_empty());
        assert_eq!(ask(&entry, &draft).pointer, "/shape");
    }

    #[test]
    fn remove_and_move_edit_the_list_being_filled() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        // With no list being filled, the list words are refused.
        refused(&entry, &mut draft, ":remove 0", "no list is being filled");
        session(
            &entry,
            &mut draft,
            &[
                ("/name", "n"),
                ("/count", "1"),
                ("/kind", "a"),
                ("/tags/*", "x"),
                ("/tags/*", "y"),
                ("/tags/*", "z"),
            ],
        );
        assert_eq!(ask(&entry, &draft).pointer, "/tags");
        let r = say(&entry, &mut draft, ":move 0 2");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(
            r.operations,
            vec![Operation::Move {
                from: "/tags/0".into(),
                to: "/tags/2".into()
            }]
        );
        assert_eq!(draft.instance["tags"], json!(["y", "z", "x"]));
        let r = say(&entry, &mut draft, ":remove 1");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["tags"], json!(["y", "x"]));
        for bad in [":remove", ":remove 0 1", ":move 1", ":move"] {
            refused(&entry, &mut draft, bad, "give element numbers");
        }
        // An element that is not there: the draft's refusal, unchanged.
        let before = draft.clone();
        let r = say(&entry, &mut draft, ":remove 7");
        assert_eq!(r.outcome, Outcome::Retry, "{r:?}");
        assert_eq!(draft, before);
        // The list is still the one being filled.
        assert_eq!(ask(&entry, &draft).pointer, "/tags");
    }

    #[test]
    fn back_names_what_it_took_back() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        refused(&entry, &mut draft, ":back", "there is nothing to take back");
        session(
            &entry,
            &mut draft,
            &[
                ("/name", "n"),
                ("/count", "1"),
                ("/kind", "a"),
                ("/tags/*", "x"),
                ("/tags/*", "y"),
            ],
        );
        say(&entry, &mut draft, ":move 0 1");
        let r = say(&entry, &mut draft, ":back");
        assert_eq!(r.outcome, Outcome::Back);
        assert_eq!(
            r.message.as_deref(),
            Some("took back move /tags/0 to /tags/1")
        );
        assert_eq!(draft.instance["tags"], json!(["x", "y"]));
        let r = say(&entry, &mut draft, ":back");
        assert_eq!(r.message.as_deref(), Some("took back insert at /tags/-"));
        assert_eq!(draft.instance["tags"], json!(["x"]));
        say(&entry, &mut draft, ":done");
        assert_eq!(ask(&entry, &draft).pointer, "/shape");
        say(&entry, &mut draft, "square");
        assert_eq!(draft.instance["shape"], json!({"kind": "square"}));
        let r = say(&entry, &mut draft, ":back");
        assert_eq!(
            r.message.as_deref(),
            Some("took back choose square at /shape")
        );
        assert!(draft.instance.get("shape").is_none());
        assert!(draft.choices.is_empty());
    }

    #[test]
    fn back_is_refused_when_the_earlier_operations_no_longer_replay() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        session(&entry, &mut draft, &[("/name", "n")]);
        // An earlier operation the contract refuses (300 is past uint8), then one more.
        draft.operations.insert(
            0,
            Operation::Set {
                path: "/count".into(),
                value: Literal::Integer(300.into()),
            },
        );
        let before = draft.clone();
        let r = say(&entry, &mut draft, ":back");
        assert_eq!(r.outcome, Outcome::Retry, "{r:?}");
        let message = r.message.unwrap();
        assert!(
            message.starts_with("the earlier operations no longer replay: "),
            "{message}"
        );
        assert!(message.contains("/count"), "{message}");
        assert_eq!(draft, before);
    }

    #[test]
    fn include_and_edit_refuse_what_is_not_a_field() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        for bad in [":include", ":include name", ":edit", ":edit ~"] {
            let name = if bad.starts_with(":include") {
                "include"
            } else {
                "edit"
            };
            refused(
                &entry,
                &mut draft,
                bad,
                &format!("give a pointer: :{name} /field"),
            );
        }
        refused(
            &entry,
            &mut draft,
            ":include /nope",
            "/nope is not a field of t",
        );
        refused(&entry, &mut draft, ":edit /tags/x", "is not a field of t");
        let r = say(&entry, &mut draft, ":edit /count");
        assert_eq!(r.outcome, Outcome::Included);
        assert_eq!(r.message.as_deref(), Some("/count is asked next"));
        assert_eq!(draft.pending, vec!["/count".to_string()]);
        assert_eq!(ask(&entry, &draft).pointer, "/count");
    }

    #[test]
    fn with_nothing_asked_only_done_save_and_quit_are_answers() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        session(&entry, &mut draft, SQUARE);
        assert!(next(&entry, &draft, &Context::default()).question.is_none());
        refused(
            &entry,
            &mut draft,
            "anything",
            "nothing is asked now: :done to finish",
        );
        refused(&entry, &mut draft, ":skip", "nothing is asked now");
        let before = draft.clone();
        for (word, outcome) in [
            (":done", Outcome::Done),
            (":save", Outcome::Saved),
            (":quit", Outcome::Quit),
        ] {
            let r = say(&entry, &mut draft, word);
            assert_eq!(r.outcome, outcome, "{word}");
            assert!(r.operations.is_empty());
            assert_eq!(draft, before, "{word}");
        }
    }

    #[test]
    fn a_field_the_schema_leaves_free_takes_only_a_named_kind() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        say(&entry, &mut draft, ":include /free");
        assert_eq!(ask(&entry, &draft).kind, "object");
        assert_eq!(say(&entry, &mut draft, "yes").outcome, Outcome::Applied);
        say(&entry, &mut draft, ":include /free/x");
        let question = ask(&entry, &draft);
        assert_eq!(
            (question.pointer.as_str(), question.kind.as_str()),
            ("/free/x", "any")
        );
        assert!(question.nullable);
        refused(
            &entry,
            &mut draft,
            "hello",
            "the schema declares nothing here",
        );
        refused(
            &entry,
            &mut draft,
            ":discard x",
            "`:discard` is not a word here",
        );
        let r = say(&entry, &mut draft, ":string hello");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["free"], json!({"x": "hello"}));
    }

    #[test]
    fn an_untyped_list_takes_elements_of_any_named_kind() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        say(&entry, &mut draft, ":include /anything");
        let question = ask(&entry, &draft);
        assert_eq!(
            (question.kind.as_str(), question.element.as_deref()),
            ("element", Some("any"))
        );
        assert!(question.nullable);
        assert!(question
            .text
            .starts_with("/anything: a list of any, absent."));
        refused(&entry, &mut draft, "3", "the schema declares nothing here");
        for word in [":integer 3", ":null", ":boolean yes", ":number 0.5"] {
            let r = say(&entry, &mut draft, word);
            assert_eq!(r.outcome, Outcome::Applied, "{word}: {r:?}");
        }
        assert_eq!(draft.instance["anything"], json!([3, null, true, 0.5]));
    }

    #[test]
    fn a_null_only_field_is_asked_as_null() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        say(&entry, &mut draft, ":include /nothing");
        let question = ask(&entry, &draft);
        assert_eq!(question.kind, "null");
        assert!(question.nullable);
        refused(&entry, &mut draft, "x", "\"x\" is not a null");
        let r = say(&entry, &mut draft, ":null");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["nothing"], Value::Null);
    }

    #[test]
    fn kind_words_read_their_text_strictly() {
        let entry = entry(rich_schema());
        let (mut draft, _) = Draft::new("t", "r/v1", entry.graph());
        say(&entry, &mut draft, ":include /big");
        let question = ask(&entry, &draft);
        assert!(
            question.text.contains("example (not written): 5, 6"),
            "{}",
            question.text
        );
        refused(
            &entry,
            &mut draft,
            ":number abc",
            "is not a number as JSON writes one",
        );
        refused(
            &entry,
            &mut draft,
            ":number 007",
            "is not a number as JSON writes one",
        );
        refused(
            &entry,
            &mut draft,
            ":number 99999999999999999999",
            "outside the 64-bit range",
        );
        refused(
            &entry,
            &mut draft,
            ":integer 1.5",
            "is not a whole number within 64 bits",
        );
        // A whole :number is written as an integer, exactly.
        let r = say(&entry, &mut draft, ":number 7");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["big"], json!(7));
        // :integer takes the whole unsigned 64-bit range.
        say(&entry, &mut draft, ":edit /big");
        let r = say(&entry, &mut draft, ":integer 18446744073709551615");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["big"], json!(u64::MAX));
        assert!(ask_now(&entry, &draft).is_some_and(|q| q.pointer == "/items"));
        // Booleans by their words.
        say(&entry, &mut draft, ":include /on");
        refused(&entry, &mut draft, "maybe", "is not a boolean");
        refused(
            &entry,
            &mut draft,
            ":boolean maybe",
            "\"maybe\" is not true or false",
        );
        let r = say(&entry, &mut draft, "n");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["on"], json!(false));
        // The empty string, only by its word.
        say(&entry, &mut draft, ":include /note");
        refused(&entry, &mut draft, "", ":empty for the empty string");
        let r = say(&entry, &mut draft, ":empty");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["note"], json!(""));
    }

    fn ask_now(entry: &Entry, draft: &Draft) -> Option<Question> {
        next(entry, draft, &Context::default()).question
    }

    #[test]
    fn a_listed_value_is_taken_by_its_number_in_the_list() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        session(&entry, &mut draft, &[("/name", "n"), ("/count", "1")]);
        let question = ask(&entry, &draft);
        assert_eq!(question.allowed, ["a", "b"]);
        assert!(question.text.contains("  one of: a, b"));
        // Past the list's end the text is a string the enumeration refuses.
        let before = draft.clone();
        let r = say(&entry, &mut draft, "3");
        assert_eq!(r.outcome, Outcome::Retry, "{r:?}");
        assert_eq!(draft, before);
        let r = say(&entry, &mut draft, "2");
        assert_eq!(r.outcome, Outcome::Applied, "{r:?}");
        assert_eq!(draft.instance["kind"], json!("b"));
    }

    #[test]
    fn a_question_at_the_document_itself_names_it() {
        let question = finish(blank("", "object", true, Some(json!({"a": 1}))));
        assert!(
            question.text.starts_with("(document) (object, required)"),
            "{}",
            question.text
        );
        assert!(question.text.contains("now: {\"a\":1}"));
        let element = finish(Question {
            elements: Some(2),
            element: Some("string".into()),
            ..blank("", "element", false, None)
        });
        assert!(element
            .text
            .starts_with("(document): 2 element(s) so far. Give another string"));
    }

    #[test]
    fn a_field_below_an_unmade_choice_is_asked_after_the_choice() {
        let entry = entry(schema());
        // `kind` is a field of both shapes, so its pointer does not decide the choice.
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        let r = say(&entry, &mut draft, ":include /shape/kind");
        assert_eq!(r.outcome, Outcome::Included);
        assert!(r.message.unwrap_or_default().contains("choice at /shape"));
        let question = ask(&entry, &draft);
        assert_eq!(
            (question.pointer.as_str(), question.kind.as_str()),
            ("/shape", "choice")
        );
        say(&entry, &mut draft, "square");
        assert_eq!(draft.instance["shape"], json!({"kind": "square"}));
        // The queued field holds its tag now; the session goes on rather than stalling on it.
        assert!(next(&entry, &draft, &Context::default()).question.is_some());
        // `side` belongs to one shape only: its pointer decides the choice, so it is asked now.
        let (mut other, _) = Draft::new("t", "t/v1", entry.graph());
        let r = say(&entry, &mut other, ":include /shape/side");
        assert_eq!(r.message.as_deref(), Some("/shape/side is asked next"));
        assert_eq!(ask(&entry, &other).pointer, "/shape/side");
    }

    #[test]
    fn nothing_below_a_scalar_field_can_be_included() {
        let entry = entry(schema());
        let (mut draft, _) = Draft::new("t", "t/v1", entry.graph());
        for word in [":include", ":edit"] {
            refused(
                &entry,
                &mut draft,
                &format!("{word} /name/deeper"),
                "/name/deeper is not a field of t",
            );
        }
    }
}
