//! A use against a declared context, and a declared context against the data, one dimension at a
//! time. Nothing is converted, guessed or extended: what is not declared is undetermined, and what
//! is outside is a gap.

use crate::assessment::{ApplicabilityResult, CandidateUse, DimensionResult, Fit, UseStanding};
use crate::request::{ContextOfUse, CovariateRange, Interval, MmfType, UseScope};
use mantra_data::{CanonicalEventDocument, DeclaredValueType, EventKind, SeriesValue};
use mantra_types::DoseAdministration;
use std::collections::{BTreeMap, BTreeSet};

/// Which side a comparison's sentences call `inner` and `outer`.
struct Sides {
    inner: &'static str,
    outer: &'static str,
}

const USE_IN_CONTEXT: Sides = Sides {
    inner: "the candidate use",
    outer: "the declared context",
};
const CONTEXT_IN_DATA: Sides = Sides {
    inner: "the declared context",
    outer: "the data",
};

fn result(dimension: &str, fit: Fit, message: String) -> DimensionResult {
    DimensionResult {
        dimension: dimension.into(),
        fit,
        message,
    }
}

fn silent(dimension: &str, who: &str) -> DimensionResult {
    result(
        dimension,
        Fit::Undetermined,
        format!("{who} does not state it"),
    )
}

fn text(
    dimension: &str,
    inner: Option<&String>,
    outer: Option<&String>,
    sides: &Sides,
) -> Option<DimensionResult> {
    Some(match (inner, outer) {
        (None, None) => return None,
        (None, Some(_)) => silent(dimension, sides.inner),
        (Some(_), None) => silent(dimension, sides.outer),
        (Some(inner), Some(outer)) if inner == outer => {
            result(dimension, Fit::Within, format!("both state `{outer}`"))
        }
        (Some(inner), Some(outer)) => result(
            dimension,
            Fit::Outside,
            format!(
                "{} states `{inner}` and {} `{outer}`",
                sides.inner, sides.outer
            ),
        ),
    })
}

fn set(
    dimension: &str,
    inner: &BTreeSet<&str>,
    outer: &BTreeSet<&str>,
    sides: &Sides,
) -> Option<DimensionResult> {
    if inner.is_empty() && outer.is_empty() {
        return None;
    }
    if inner.is_empty() {
        return Some(silent(dimension, sides.inner));
    }
    if outer.is_empty() {
        return Some(silent(dimension, sides.outer));
    }
    let beyond: Vec<&str> = inner.difference(outer).copied().collect();
    let held = outer.iter().copied().collect::<Vec<_>>().join(", ");
    Some(if beyond.is_empty() {
        result(
            dimension,
            Fit::Within,
            format!("{} covers {held}", sides.outer),
        )
    } else {
        result(
            dimension,
            Fit::Outside,
            format!(
                "{} is not in {}, which covers {held}",
                beyond.join(", "),
                sides.outer
            ),
        )
    })
}

fn interval(
    dimension: &str,
    inner: Option<&Interval>,
    outer: Option<&Interval>,
    sides: &Sides,
) -> Option<DimensionResult> {
    let words = |i: &Interval| format!("{} to {} {}", i.lower, i.upper, i.unit);
    Some(match (inner, outer) {
        (None, None) => return None,
        (None, Some(_)) => silent(dimension, sides.inner),
        (Some(_), None) => silent(dimension, sides.outer),
        (Some(inner), Some(outer)) if inner.unit != outer.unit => result(
            dimension,
            Fit::Undetermined,
            format!(
                "the units differ (`{}` and `{}`) and are not converted",
                inner.unit, outer.unit
            ),
        ),
        (Some(inner), Some(outer)) => {
            let within = inner.lower >= outer.lower && inner.upper <= outer.upper;
            result(
                dimension,
                if within { Fit::Within } else { Fit::Outside },
                format!(
                    "{} asks for {}, and {} covers {}",
                    sides.inner,
                    words(inner),
                    sides.outer,
                    words(outer)
                ),
            )
        }
    })
}

fn routes(scope: &UseScope) -> BTreeSet<&'static str> {
    scope
        .routes
        .iter()
        .map(|route| match route {
            DoseAdministration::Iv => "iv",
            DoseAdministration::Extravascular => "extravascular",
        })
        .collect()
}

fn names(values: &[String]) -> BTreeSet<&str> {
    values.iter().map(String::as_str).collect()
}

fn covariates(inner: &UseScope, outer: &UseScope, sides: &Sides) -> Vec<DimensionResult> {
    fn by_id(scope: &UseScope) -> BTreeMap<&str, &Interval> {
        scope
            .covariates
            .iter()
            .map(|c| (c.covariate.as_str(), &c.range))
            .collect()
    }
    let (inner, outer) = (by_id(inner), by_id(outer));
    let ids: BTreeSet<&str> = inner.keys().chain(outer.keys()).copied().collect();
    ids.into_iter()
        .filter_map(|id| {
            interval(
                &format!("covariate {id}"),
                inner.get(id).copied(),
                outer.get(id).copied(),
                sides,
            )
        })
        .collect()
}

/// A candidate use against the declared context. One dimension outside is enough to leave the use
/// unsupported, whatever the criteria say.
pub fn candidate(
    candidate: &CandidateUse,
    context: &ContextOfUse,
    mmf_type: MmfType,
) -> ApplicabilityResult {
    let (inner, outer, sides) = (&candidate.scope, &context.scope, &USE_IN_CONTEXT);
    let mut dimensions: Vec<DimensionResult> = [
        text(
            "population",
            inner.population.as_ref(),
            outer.population.as_ref(),
            sides,
        ),
        text(
            "product",
            inner.product.as_ref(),
            outer.product.as_ref(),
            sides,
        ),
        set(
            "formulation",
            &names(&inner.formulations),
            &names(&outer.formulations),
            sides,
        ),
        set("route", &routes(inner), &routes(outer), sides),
        interval(
            "dose amount",
            inner.dose_amount.as_ref(),
            outer.dose_amount.as_ref(),
            sides,
        ),
        set(
            "endpoint",
            &names(&inner.endpoints),
            &names(&outer.endpoints),
            sides,
        ),
    ]
    .into_iter()
    .flatten()
    .collect();
    dimensions.extend(covariates(inner, outer, sides));
    let has = |fit: Fit| dimensions.iter().any(|d| d.fit == fit);
    let standing = if has(Fit::Outside) {
        UseStanding::UnsupportedOutsideContext
    } else if has(Fit::Undetermined) || dimensions.is_empty() {
        UseStanding::Undetermined
    } else {
        UseStanding::WithinDeclaredContext
    };
    let mut message = match standing {
        UseStanding::WithinDeclaredContext => {
            "the declared context covers this use; what the packet offers it is the criteria's outcomes, and the context's assumptions still have to hold".to_string()
        }
        UseStanding::UnsupportedOutsideContext => {
            "no criterion of this packet speaks to this use; it needs its own context, plan and evidence".to_string()
        }
        UseStanding::Undetermined => {
            "whether the declared context covers this use cannot be read from what is stated".to_string()
        }
    };
    match mmf_type {
        MmfType::ProductModel => {}
        MmfType::Framework | MmfType::Method => message.push_str(
            "; the packet describes a reusable method or framework, so a product model built with it needs its own assessment",
        ),
    }
    ApplicabilityResult {
        candidate_use: candidate.id.clone(),
        standing,
        dimensions,
        message,
    }
}

/// The declared context against what the datasets held.
pub fn context_support(context: &ContextOfUse, supports: &[UseScope]) -> Vec<DimensionResult> {
    let sides = &CONTEXT_IN_DATA;
    let scope = &context.scope;
    let data = union(supports);
    let mut out: Vec<DimensionResult> = [
        (!scope.routes.is_empty())
            .then(|| set("route", &routes(scope), &routes(&data), sides))
            .flatten(),
        scope
            .dose_amount
            .as_ref()
            .and_then(|dose| interval("dose amount", Some(dose), data.dose_amount.as_ref(), sides)),
        (!scope.endpoints.is_empty())
            .then(|| {
                set(
                    "endpoint",
                    &names(&scope.endpoints),
                    &names(&data.endpoints),
                    sides,
                )
            })
            .flatten(),
    ]
    .into_iter()
    .flatten()
    .collect();
    let declared = UseScope {
        covariates: data
            .covariates
            .iter()
            .filter(|held| {
                scope
                    .covariates
                    .iter()
                    .any(|c| c.covariate == held.covariate)
            })
            .cloned()
            .collect(),
        ..UseScope::default()
    };
    out.extend(covariates(scope, &declared, sides));
    out
}

fn widen(range: &mut Option<Interval>, value: f64, unit: &str) {
    match range {
        Some(range) => {
            range.lower = range.lower.min(value);
            range.upper = range.upper.max(value);
        }
        None => {
            *range = Some(Interval {
                lower: value,
                upper: value,
                unit: unit.into(),
            })
        }
    }
}

fn union(supports: &[UseScope]) -> UseScope {
    let mut all = UseScope::default();
    for support in supports {
        for route in &support.routes {
            if !all.routes.contains(route) {
                all.routes.push(*route);
            }
        }
        for endpoint in &support.endpoints {
            if !all.endpoints.contains(endpoint) {
                all.endpoints.push(endpoint.clone());
            }
        }
        if let Some(dose) = &support.dose_amount {
            // Datasets in different units are not pooled: the first one's unit stands.
            if all.dose_amount.as_ref().is_none_or(|d| d.unit == dose.unit) {
                widen(&mut all.dose_amount, dose.lower, &dose.unit);
                widen(&mut all.dose_amount, dose.upper, &dose.unit);
            }
        }
        for held in &support.covariates {
            match all
                .covariates
                .iter_mut()
                .find(|c| c.covariate == held.covariate)
            {
                Some(c) if c.range.unit == held.range.unit => {
                    c.range.lower = c.range.lower.min(held.range.lower);
                    c.range.upper = c.range.upper.max(held.range.upper);
                }
                Some(_) => {}
                None => all.covariates.push(held.clone()),
            }
        }
    }
    all
}

/// What a dataset holds: subjects, records by state, and the routes, doses, endpoints and numeric
/// covariates it covers. `only_endpoint` names the endpoint of a record that names none.
pub fn describe(
    events: &CanonicalEventDocument,
    only_endpoint: Option<&str>,
) -> (u64, BTreeMap<String, u64>, UseScope) {
    let mut subjects = BTreeSet::new();
    let mut records: BTreeMap<String, u64> = BTreeMap::new();
    let mut support = UseScope::default();
    let mut routes: Vec<DoseAdministration> = Vec::new();
    let mut endpoints = BTreeSet::new();
    let amount_unit = events
        .units
        .as_ref()
        .map_or("not stated", |u| u.amount.as_str());
    let units: BTreeMap<&str, &str> = events
        .covariates
        .iter()
        .map(|c| (c.id.as_str(), &c.value))
        .chain(events.series.iter().map(|s| (s.id.as_str(), &s.value)))
        .filter_map(|(id, value)| match value {
            DeclaredValueType::Numeric { unit, .. } => Some((id, unit.as_str())),
            DeclaredValueType::Marker | DeclaredValueType::Categorical { .. } => None,
        })
        .collect();
    let mut ranges: BTreeMap<&str, Option<Interval>> = BTreeMap::new();
    for record in &events.records {
        subjects.insert(&record.subject.0);
        *records
            .entry(mantra_data::event_state(&record.event).into())
            .or_default() += 1;
        if record.event.is_observation() {
            if let Some(endpoint) = record
                .endpoint
                .as_ref()
                .map(|e| e.0.as_str())
                .or(only_endpoint)
            {
                endpoints.insert(endpoint);
            }
        }
        match &record.event {
            EventKind::Dose {
                administration,
                amount,
                ..
            } => {
                if !routes.contains(administration) {
                    routes.push(*administration);
                }
                if let Some(amount) = amount {
                    widen(&mut support.dose_amount, *amount, amount_unit);
                }
            }
            EventKind::CovariateValue {
                covariate: id,
                value: Some(SeriesValue::Number(value)),
                ..
            }
            | EventKind::SeriesEvent {
                series: id,
                value: Some(SeriesValue::Number(value)),
                ..
            } => {
                if let Some(unit) = units.get(id.as_str()) {
                    widen(ranges.entry(id).or_default(), *value, unit);
                }
            }
            _ => {}
        }
    }
    support.routes = routes;
    support.endpoints = endpoints.into_iter().map(str::to_string).collect();
    support.covariates = ranges
        .into_iter()
        .filter_map(|(id, range)| {
            Some(CovariateRange {
                covariate: id.into(),
                range: range?,
            })
        })
        .collect();
    (subjects.len() as u64, records, support)
}
