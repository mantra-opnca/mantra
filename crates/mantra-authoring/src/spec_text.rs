//! The text a `mantra model` leaf takes for a declaration that is not an expression (issue #396):
//! a block's covariance structure, a covariate's imputation, and a block's level with its occasion
//! rule. Each parser reads exactly what its printer writes, so `show` prints each declaration in
//! the form its leaf takes, and a test holds the round trip over every committed model. Every
//! word is the grammar's own (its serde name), parsed through the grammar's types: nothing here
//! defaults a field the grammar requires.

use mantra_model::{
    CovarianceStructure, InferredOccasionProcess, OccasionKey, OccasionMissingValue, OccasionRule,
    OccasionSharing, OccasionTrigger, PreBoundaryPolicy, RandomEffectLevel, SeriesImputation,
    SmoothCurve,
};
use mantra_types::SemanticId;
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;

/// A refusal, naming what was given and what is accepted.
pub type SpecResult<T> = Result<T, String>;

/// A grammar word, read through the grammar's own type; the refusal lists `accepted`.
fn word<T: DeserializeOwned>(text: &str, what: &str, accepted: &str) -> SpecResult<T> {
    serde_json::from_value(Value::String(text.to_string()))
        .map_err(|_| format!("`{text}` is no {what}; one of {accepted}"))
}

/// The grammar's word for a unit variant.
fn word_of<T: Serialize>(value: &T) -> String {
    match serde_json::to_value(value) {
        Ok(Value::String(word)) => word,
        other => format!("{other:?}"),
    }
}

/// A block-diagonal structure from its groups, each `E1,E2,...`; none is the dense block.
pub fn parse_structure(groups: &[String]) -> SpecResult<Option<CovarianceStructure>> {
    if groups.is_empty() {
        return Ok(None);
    }
    let blocks = groups
        .iter()
        .map(|group| {
            let members: Vec<SemanticId> = group
                .split(',')
                .map(str::trim)
                .filter(|member| !member.is_empty())
                .map(|member| SemanticId(member.to_string()))
                .collect();
            if members.is_empty() {
                return Err(format!("`{group}` names no effect; a group is `E1,E2,...`"));
            }
            Ok(members)
        })
        .collect::<SpecResult<_>>()?;
    Ok(Some(CovarianceStructure::BlockDiagonal { blocks }))
}

/// The groups `parse_structure` reads back, one `E1,E2,...` each.
pub fn print_structure(structure: &CovarianceStructure) -> Vec<String> {
    let CovarianceStructure::BlockDiagonal { blocks } = structure;
    blocks
        .iter()
        .map(|group| {
            group
                .iter()
                .map(|member| member.0.as_str())
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect()
}

/// The structure as the leaf's flags: `--group A,B --group C`, or `--dense`.
pub fn structure_flags(structure: Option<&CovarianceStructure>) -> String {
    match structure {
        None => "--dense".into(),
        Some(structure) => print_structure(structure)
            .iter()
            .map(|group| format!("--group {group}"))
            .collect::<Vec<_>>()
            .join(" "),
    }
}

const IMPUTATIONS: &str = "step_forward, step_backward, smooth:linear, smooth:log";

/// `step_forward`, `step_backward`, `smooth` (linear), `smooth:linear` or `smooth:log`.
pub fn parse_imputation(text: &str) -> SpecResult<SeriesImputation> {
    match text.split_once(':') {
        None if text == "smooth" => Ok(SeriesImputation::Smooth {
            curve: SmoothCurve::Linear,
        }),
        None => match text {
            "step_forward" => Ok(SeriesImputation::StepForward),
            "step_backward" => Ok(SeriesImputation::StepBackward),
            _ => Err(format!("`{text}` is no imputation; one of {IMPUTATIONS}")),
        },
        Some(("smooth", curve)) => Ok(SeriesImputation::Smooth {
            curve: word(curve, "smooth curve", "linear, log")?,
        }),
        Some(_) => Err(format!("`{text}` is no imputation; one of {IMPUTATIONS}")),
    }
}

/// What `parse_imputation` reads back; a smooth curve is always named.
pub fn print_imputation(imputation: &SeriesImputation) -> String {
    match imputation {
        SeriesImputation::StepForward => "step_forward".into(),
        SeriesImputation::StepBackward => "step_backward".into(),
        SeriesImputation::Smooth { curve } => format!("smooth:{}", word_of(curve)),
    }
}

/// A level as the leaf takes it: the level word and the flags that complete it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LevelSpec {
    /// `subject`, `group:COVARIATE[:PARENT]`, `occasion`, `period` or `inferred_occasion`.
    pub level: String,
    pub trigger: Option<String>,
    pub sharing: Option<String>,
    pub before_first_boundary: Option<String>,
    pub missing_value: Option<String>,
    /// An inferred occasion process as JSON (`docs/segmented-iov.md` section 2).
    pub process: Option<String>,
}

impl LevelSpec {
    /// The level and its flags as one line, in the leaf's own order.
    pub fn line(&self) -> String {
        let mut out = self.level.clone();
        for (flag, value) in [
            ("--trigger", &self.trigger),
            ("--sharing", &self.sharing),
            ("--before-first-boundary", &self.before_first_boundary),
            ("--missing-value", &self.missing_value),
            ("--process", &self.process),
        ] {
            if let Some(value) = value {
                out.push_str(&format!(" {flag} {value}"));
            }
        }
        out
    }
}

const TRIGGERS: &str = "dose, dose:every_nth=N, dose:administration_change, dose:tag_change=TAG, \
                        series_occurrence:SERIES, series_change:SERIES";
const SHARINGS: &str =
    "independent, pooled_by_key:series_value=SERIES, pooled_by_key:dose_tag=TAG, \
                        pooled_by_key:administration";

/// An occasion trigger: see `TRIGGERS`.
pub fn parse_trigger(text: &str) -> SpecResult<OccasionTrigger> {
    let refuse = || format!("`{text}` is no occasion trigger; one of {TRIGGERS}");
    match text.split_once(':') {
        None if text == "dose" => Ok(OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: None,
        }),
        Some(("dose", "administration_change")) => Ok(OccasionTrigger::Dose {
            every_nth: None,
            administration_change: true,
            tag_change: None,
        }),
        Some(("dose", qualifier)) => match qualifier.split_once('=') {
            Some(("every_nth", n)) => Ok(OccasionTrigger::Dose {
                every_nth: Some(
                    n.parse()
                        .map_err(|_| format!("`{n}` is no dose count (`every_nth=N`)"))?,
                ),
                administration_change: false,
                tag_change: None,
            }),
            Some(("tag_change", tag)) if !tag.is_empty() => Ok(OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: Some(tag.to_string()),
            }),
            _ => Err(refuse()),
        },
        Some(("series_occurrence", series)) if !series.is_empty() => {
            Ok(OccasionTrigger::SeriesOccurrence {
                series: series.to_string(),
            })
        }
        Some(("series_change", series)) if !series.is_empty() => {
            Ok(OccasionTrigger::SeriesChange {
                series: series.to_string(),
            })
        }
        _ => Err(refuse()),
    }
}

/// What `parse_trigger` reads back. A dose trigger carrying more than one qualifier, which the
/// grammar refuses, is printed with each it carries.
pub fn print_trigger(trigger: &OccasionTrigger) -> String {
    match trigger {
        OccasionTrigger::SeriesOccurrence { series } => format!("series_occurrence:{series}"),
        OccasionTrigger::SeriesChange { series } => format!("series_change:{series}"),
        OccasionTrigger::Dose {
            every_nth,
            administration_change,
            tag_change,
        } => {
            let mut qualifiers = Vec::new();
            if let Some(n) = every_nth {
                qualifiers.push(format!("every_nth={n}"));
            }
            if *administration_change {
                qualifiers.push("administration_change".into());
            }
            if let Some(tag) = tag_change {
                qualifiers.push(format!("tag_change={tag}"));
            }
            match qualifiers.as_slice() {
                [] => "dose".into(),
                _ => format!("dose:{}", qualifiers.join(",")),
            }
        }
    }
}

/// Occasion sharing: see `SHARINGS`.
pub fn parse_sharing(text: &str) -> SpecResult<OccasionSharing> {
    let refuse = || format!("`{text}` is no occasion sharing; one of {SHARINGS}");
    match text.split_once(':') {
        None if text == "independent" => Ok(OccasionSharing::Independent),
        Some(("pooled_by_key", key)) => {
            let key = match key.split_once('=') {
                None if key == "administration" => OccasionKey::Administration,
                Some(("series_value", series)) if !series.is_empty() => OccasionKey::SeriesValue {
                    series: series.to_string(),
                },
                Some(("dose_tag", tag)) if !tag.is_empty() => OccasionKey::DoseTag {
                    tag: tag.to_string(),
                },
                _ => return Err(refuse()),
            };
            Ok(OccasionSharing::PooledByKey { key })
        }
        _ => Err(refuse()),
    }
}

/// What `parse_sharing` reads back.
pub fn print_sharing(sharing: &OccasionSharing) -> String {
    match sharing {
        OccasionSharing::Independent => "independent".into(),
        OccasionSharing::PooledByKey { key } => format!(
            "pooled_by_key:{}",
            match key {
                OccasionKey::SeriesValue { series } => format!("series_value={series}"),
                OccasionKey::DoseTag { tag } => format!("dose_tag={tag}"),
                OccasionKey::Administration => "administration".into(),
            }
        ),
    }
}

/// An occasion rule from its four parts; the trigger, sharing and pre-boundary policy are
/// required, as the grammar requires them.
pub fn parse_rule(
    trigger: Option<&str>,
    sharing: Option<&str>,
    before_first_boundary: Option<&str>,
    missing_value: Option<&str>,
) -> SpecResult<OccasionRule> {
    fn required<'a>(value: Option<&'a str>, flag: &str) -> SpecResult<&'a str> {
        value.ok_or_else(|| format!("an occasion rule needs `{flag}`; nothing is assumed"))
    }
    Ok(OccasionRule {
        trigger: parse_trigger(required(trigger, "--trigger")?)?,
        sharing: parse_sharing(required(sharing, "--sharing")?)?,
        before_first_boundary: word::<PreBoundaryPolicy>(
            required(before_first_boundary, "--before-first-boundary")?,
            "pre-boundary policy",
            "reject, own_occasion, join_first",
        )?,
        missing_value: missing_value
            .map(|text| {
                word::<OccasionMissingValue>(text, "missing-value rule", "reject, as_level")
            })
            .transpose()?,
    })
}

/// The flags of a rule, in `LevelSpec`'s fields.
fn rule_spec(level: &str, rule: &OccasionRule) -> LevelSpec {
    LevelSpec {
        level: level.into(),
        trigger: Some(print_trigger(&rule.trigger)),
        sharing: Some(print_sharing(&rule.sharing)),
        before_first_boundary: Some(word_of(&rule.before_first_boundary)),
        missing_value: rule.missing_value.as_ref().map(word_of),
        process: None,
    }
}

/// A level from its spec. A rule flag on a level that takes no rule, or a process on one that is
/// not inferred, is refused rather than ignored.
pub fn parse_level(spec: &LevelSpec) -> SpecResult<RandomEffectLevel> {
    let has_rule = spec.trigger.is_some()
        || spec.sharing.is_some()
        || spec.before_first_boundary.is_some()
        || spec.missing_value.is_some();
    let ruled = matches!(spec.level.as_str(), "occasion" | "period");
    if has_rule && !ruled {
        return Err(format!(
            "level `{}` takes no occasion rule; `--trigger` and the others are for `occasion` and \
             `period`",
            spec.level
        ));
    }
    if spec.process.is_some() && spec.level != "inferred_occasion" {
        return Err(format!(
            "level `{}` takes no `--process`; it is for `inferred_occasion`",
            spec.level
        ));
    }
    let rule = || {
        parse_rule(
            spec.trigger.as_deref(),
            spec.sharing.as_deref(),
            spec.before_first_boundary.as_deref(),
            spec.missing_value.as_deref(),
        )
    };
    match spec.level.split(':').collect::<Vec<_>>().as_slice() {
        ["subject"] => Ok(RandomEffectLevel::Subject),
        ["occasion"] => Ok(RandomEffectLevel::Occasion(rule()?)),
        ["period"] => Ok(RandomEffectLevel::Period(rule()?)),
        ["inferred_occasion"] => {
            let process = spec.process.as_deref().ok_or(
                "level `inferred_occasion` needs `--process`, its process as JSON \
                 (`docs/segmented-iov.md` section 2); nothing is assumed",
            )?;
            let process: InferredOccasionProcess = serde_json::from_str(process)
                .map_err(|e| format!("`--process` is no inferred occasion process: {e}"))?;
            Ok(RandomEffectLevel::InferredOccasion(process))
        }
        ["group", covariate] if !covariate.is_empty() => Ok(RandomEffectLevel::Group {
            covariate: SemanticId(covariate.to_string()),
            parent: None,
        }),
        ["group", covariate, parent] if !covariate.is_empty() && !parent.is_empty() => {
            Ok(RandomEffectLevel::Group {
                covariate: SemanticId(covariate.to_string()),
                parent: Some(SemanticId(parent.to_string())),
            })
        }
        _ => Err(format!(
            "`{}` is no level; one of subject, group:COVARIATE[:PARENT], occasion, period, \
             inferred_occasion",
            spec.level
        )),
    }
}

/// What `parse_level` reads back.
pub fn print_level(level: &RandomEffectLevel) -> LevelSpec {
    match level {
        RandomEffectLevel::Subject => LevelSpec {
            level: "subject".into(),
            ..LevelSpec::default()
        },
        RandomEffectLevel::Occasion(rule) => rule_spec("occasion", rule),
        RandomEffectLevel::Period(rule) => rule_spec("period", rule),
        RandomEffectLevel::InferredOccasion(process) => LevelSpec {
            level: "inferred_occasion".into(),
            process: Some(serde_json::to_string(process).expect("a process serializes")),
            ..LevelSpec::default()
        },
        RandomEffectLevel::Group { covariate, parent } => LevelSpec {
            level: match parent {
                None => format!("group:{}", covariate.0),
                Some(parent) => format!("group:{}:{}", covariate.0, parent.0),
            },
            ..LevelSpec::default()
        },
    }
}
