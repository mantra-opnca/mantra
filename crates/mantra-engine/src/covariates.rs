//! Declared covariates: time-invariant numeric (issue #60, Stage 1), series-backed / time-varying
//! numeric (issue #60, Stage 2), time-invariant categorical (issue #187 Stage 3, issue #219),
//! series-backed / time-varying categorical (issue #187 Stage 3's own follow-up), and categorical
//! legality inside a `generic_ode` component's `derivatives` and an endpoint's likelihood (issue
//! #187, Stage 3's remaining item).
//!
//! A covariate is data: it is resolved from a subject's own declared records, never from a
//! prediction or a random effect, and — at any single evaluation point — carries no derivative of
//! its own (see `mantra_model::Expression::Covariate`'s doc comment). Concerns live here:
//!
//! - [`resolve_subject_covariates`] extracts the one already-validated value each declared
//!   time-invariant numeric covariate record carries for a subject (`mantra-data`'s
//!   `compile_records` already enforces "exactly one record per declared covariate", and each
//!   record's value against its declaration's numeric bounds — this function trusts that and just
//!   reads it off); [`resolve_subject_categorical_covariates`] is its categorical sibling, reading
//!   a declared level instead of a number; [`bind_subject_covariates`] binds both in one call.
//! - [`resolve_subject_series_covariate`] extracts a series-backed *numeric* covariate's ordered
//!   sequence of declared changes for a subject (Stage 2) — the breakpoints a per-segment kernel
//!   evaluator must stop at and re-read, generalizing `occasions::build_subject_schedule`'s
//!   `in_force` scan from occasion-trigger points to arbitrary evaluation times;
//!   [`resolve_subject_categorical_series_covariate`]/[`merged_categorical_series_breakpoints`] are
//!   its categorical sibling. Unlike a numeric `Covariate` leaf (a genuine runtime map lookup, so a
//!   per-segment kernel evaluator just mutates the map between segments), a `CategoricalSelect`
//!   node used inside an **individual-parameter expression** is *eliminated* by
//!   `ExecutableModelPlan::with_categorical_covariates`'s substitution — so a series-backed one
//!   used this way is left **deferred** by a call that lacks its current value
//!   (`ExecutableModelPlan::series_backed_categorical_covariates` names which ids to defer) and
//!   finished by a second call, once per solver segment, with that segment's in-force level; this
//!   path is legal only for a `one_compartment_linear`/`mammillary_linear` kernel, not
//!   `generic_ode`, since `categorical_select` can never be tape-lowered. A `categorical_select`
//!   used inside a `generic_ode` component's `derivatives` or an endpoint's likelihood instead
//!   desugars, at `compile()` time, into `select` comparing a genuine numeric
//!   `categorical_covariate_equals` leaf against `1.0` (issue #187, Stage 3's remaining item) —
//!   resolved through the exact same per-subject/per-segment machinery as a numeric covariate
//!   (this module's own [`resolve_subject_categorical_equality_covariates`]/[`merged_series_
//!   breakpoints`]'s categorical-equality loop), so it needs no substitution, no deferral, and is
//!   legal for `generic_ode` too — only a series-backed categorical covariate reaching a
//!   likelihood this way is still rejected (`validate_plan_categorical_covariates`), since a
//!   likelihood is resolved once per record, not once per solver segment. No `smooth` imputation
//!   exists for a categorical covariate either way (a label has no interpolation between declared
//!   occurrences).
//! - [`classify_plan_covariates`]/[`validate_plan_against_declarations`] and
//!   [`classify_plan_categorical_covariates`]/[`validate_plan_categorical_covariates`] are the
//!   binding-time chokepoints a compiled plan and a loaded event document's declarations both need:
//!   model and data are separate artifacts, so `compile()` cannot check a `covariate`/
//!   `categorical_select`/`categorical_covariate_equals` leaf's id, or a compared literal, against
//!   anything (mirrors `occasions::validate_rule_against_declarations`). Every numeric covariate
//!   the plan reads must resolve to either a declared time-invariant covariate or a declared
//!   **numeric** event series, each with `Forbidden` missingness — a covariate whose declaration
//!   admits missing states, or a series declared `Marker`/`Categorical`, has no way to be branched
//!   on inside an individual-parameter expression yet (`select` isn't legal there; that's issue
//!   #187), so reading one directly is rejected by name rather than left to fail confusingly deep
//!   inside evaluation. Every categorical covariate the plan reads must resolve to a declared
//!   **numeric** time-invariant declaration or a declared **categorical** event series, each with
//!   `Forbidden` missingness and (for a series) `step_forward`/`step_backward` imputation, and
//!   every literal it is compared against must be one of the resolved declaration's own levels. A
//!   series-backed classification of either kind additionally routes through
//!   `ExecutableModelPlan::series_scoped_parameters_for`/`series_scoped_categorical_parameters_for`,
//!   which rejects a series-backed covariate read from a context this landing's engine does not
//!   re-evaluate per solver segment (a likelihood expression reached through an individual
//!   parameter, an `initial_state` source, a `dose_values` source reading a series-backed
//!   *categorical* covariate, or — for a series-backed categorical covariate reached through an
//!   individual parameter specifically — `generic_ode`). A `dose_values` source reading a numeric
//!   series or a marker is evaluated at each dose with the values in force at its time (issue
//!   #237, `dose_events`).
use mantra_types::math;

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{
    DeclaredValueType, EventDeclarations, EventKind, MissingnessDeclaration, SeriesValue,
    SubjectEvents,
};
use mantra_model::{
    categorical_covariate_equality_synthetic_id, DualNumber, ExecutableModelPlan, SemanticId,
    SeriesBackedCovariate, SeriesImputation, SmoothCurve,
};
use mantra_types::{MantraError, Result};

/// The resolved declared covariate values of `subject`, keyed by covariate id. Trusts that
/// `mantra-data` already validated "exactly one record per declared covariate, each a finite
/// value inside its declared bounds" at population-compile time — this is a plain extraction, not
/// a re-validation.
pub fn resolve_subject_covariates(subject: &SubjectEvents) -> BTreeMap<SemanticId, f64> {
    subject
        .events
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::CovariateValue {
                covariate,
                value: Some(SeriesValue::Number(value)),
                ..
            } => Some((SemanticId(covariate.clone()), *value)),
            _ => None,
        })
        .collect()
}

/// The resolved declared categorical covariate values of `subject`, keyed by covariate id (issue
/// #187 Stage 3, issue #219) — the categorical analogue of [`resolve_subject_covariates`], reading
/// a `CovariateValue` record's declared `Level` instead of its `Number`. Trusts the same
/// population-compile-time validation.
pub fn resolve_subject_categorical_covariates(
    subject: &SubjectEvents,
) -> BTreeMap<SemanticId, String> {
    subject
        .events
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::CovariateValue {
                covariate,
                value: Some(SeriesValue::Level(level)),
                ..
            } => Some((SemanticId(covariate.clone()), level.clone())),
            _ => None,
        })
        .collect()
}

/// Binds a subject's declared covariate values (issue #60, Stage 1), declared categorical
/// covariate values (issue #187 Stage 3, issue #219), and every declared marker series'
/// occurrence state (issue #187 Stage 3's marker item) — the single chokepoint every top-level
/// per-subject entry point across `mantra-engine`/`mantra-information` should call before
/// dispatching to any evaluator, rather than hand-rolling the "bind numeric, then categorical,
/// then marker, if the model reads any" sequence at each call site. Returns `None` when the model
/// reads none of the three, so callers keep the existing "no clone" contract for a model that uses
/// no covariate at all.
///
/// A `has_covariate_occurred` id resolves through the same numeric map `covariate` does, but
/// unlike a plain covariate it always has a safe default even with zero declared data: 0.0 ("not
/// yet occurred") for every id the plan reads, overridden by `merged_series_breakpoints`'s own
/// marker-occurrence entry once (if ever) the per-segment kernel evaluator reaches it. Without
/// this default, a model reading `has_covariate_occurred` on a subject whose marker never occurs
/// would see "unresolved fixed parameter or covariate" — a marker that never fires is not missing
/// data, it is the value 0.0 for the subject's entire record.
pub fn bind_subject_covariates(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Option<ExecutableModelPlan>> {
    // A unit's members are each bound to their own covariates where they are scored (issue #494).
    if crate::subject_unit::of(model).is_some() {
        return Ok(None);
    }
    crate::frem::check_trajectory_measurements(model, subject)?;
    // A time_to_event endpoint's records, and what would clear its cumulative hazard (issue #387).
    crate::time_to_event::check_subject(model, subject)?;
    if !model.uses_covariates()
        && !model.uses_categorical_covariates()
        && !model.uses_has_covariate_occurred()
        && model.frem().is_none()
    {
        return Ok(None);
    }
    crate::telemetry::record_covariate_plan_bind();
    let mut bound = model.clone();
    if model.uses_covariates()
        || model.uses_has_covariate_occurred()
        || model.uses_categorical_covariates()
    {
        let mut numeric = resolve_subject_covariates(subject);
        for id in model.has_covariate_occurred_series.keys() {
            numeric.entry(id.clone()).or_insert(0.0);
        }
        numeric.extend(resolve_subject_categorical_equality_covariates(
            model, subject,
        )?);
        bound = bound.with_covariates(&numeric)?;
    }
    if model.uses_categorical_covariates() {
        bound =
            bound.with_categorical_covariates(&resolve_subject_categorical_covariates(subject))?;
    }
    // A FREM plan's covariates are scored, not read (issue #212).
    if let Some(binding) = crate::frem::subject_frem_binding(model, subject)? {
        bound = bound.with_frem_binding(binding);
    }
    Ok(Some(bound))
}

/// Every `(covariate id, compared literal)` pair a `categorical_covariate_equals` leaf reads
/// (`plan.categorical_covariate_value_references()`) synthesizes one 0.0/1.0-valued numeric
/// covariate id (issue #187, Stage 3's remaining item): the desugared tape/likelihood-legal form
/// of `categorical_select` compares against this synthetic id through the ordinary numeric
/// `covariate`/`fixed` machinery, never a fresh runtime map of its own — see
/// `categorical_covariate_equality_synthetic_id`'s own doc comment. Resolves only the
/// **time-invariant** case here, for `bind_subject_covariates`'s one-shot numeric map: a
/// series-backed categorical id is left out (its equality breakpoints are derived per-segment
/// instead, by `merged_series_breakpoints`).
fn resolve_subject_categorical_equality_covariates(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<BTreeMap<SemanticId, f64>> {
    let references = plan.categorical_covariate_value_references();
    if references.is_empty() {
        return Ok(BTreeMap::new());
    }
    let time_invariant = resolve_subject_categorical_covariates(subject);
    let mut resolved = BTreeMap::new();
    for (id, literals) in references {
        if plan.series_backed_categorical_covariates.contains_key(&id) {
            continue;
        }
        // A missing entry here is a data-binding error surfaced elsewhere
        // (`validate_plan_against_declarations`/`classify_plan_categorical_covariates`), not
        // silently treated as "never equal" — leaving it unresolved lets the ordinary "unresolved
        // fixed parameter or covariate" evaluator error surface instead of a wrong 0.0.
        let Some(actual) = time_invariant.get(&id) else {
            continue;
        };
        for literal in literals {
            resolved.insert(
                categorical_covariate_equality_synthetic_id(&id, &literal),
                if actual == &literal { 1.0 } else { 0.0 },
            );
        }
    }
    Ok(resolved)
}

/// One resolved change point for a series-backed covariate (issue #60, Stage 2): the compiled
/// record order key and the new value in force from that point on.
#[derive(Debug, Clone, PartialEq)]
pub struct CovariateChangePoint {
    pub time: f64,
    pub order: Option<i32>,
    pub source_row: usize,
    pub value: f64,
}

/// The ordered sequence of a subject's declared values for series `series_id` (issue #60, Stage
/// 2) — the covariate analogue of `occasions::build_subject_schedule`'s `in_force` scan,
/// generalized from occasion-trigger points to arbitrary evaluation times: every declared value
/// change is a breakpoint a per-segment kernel evaluator must stop at and re-read. Trusts
/// `mantra-data`'s own record-level series validation (numeric, in bounds) the same way
/// `resolve_subject_covariates` trusts covariate-record validation. Errors if the subject carries
/// no record for `series_id` at all: a series-backed covariate has no step-forward value to start
/// from without at least one declared occurrence.
pub fn resolve_subject_series_covariate(
    subject: &SubjectEvents,
    series_id: &str,
) -> Result<Vec<CovariateChangePoint>> {
    let changes: Vec<CovariateChangePoint> = subject
        .events
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::SeriesEvent {
                series,
                value: Some(SeriesValue::Number(value)),
                ..
            } if series == series_id => Some(CovariateChangePoint {
                time: record.time,
                order: record.order,
                source_row: record.source_row,
                value: *value,
            }),
            _ => None,
        })
        .collect();
    if changes.is_empty() {
        return Err(MantraError::Validation(format!(
            "subject {} has no declared value for series-backed covariate series '{series_id}'; \
a series-backed covariate needs at least one declared occurrence to resolve from",
            subject.subject.0
        )));
    }
    Ok(changes)
}

/// Transforms `resolve_subject_series_covariate`'s raw ascending declared points into the
/// breakpoint sequence that reproduces `SeriesImputation::StepBackward` (NOCB) semantics through
/// the exact same "insert on due, keep active until overridden" drain every consumer already runs
/// for `StepForward` (issue #60, Stage 3) — no engine change needed, only a different sequence fed
/// into the unchanged mechanism, so no solver ever sees a vanishingly narrow segment.
///
/// `StepForward`'s own convention is "value `v_i` governs `[t_i, t_{i+1})`" (in force from its own
/// record, onward). `StepBackward` is the exact structural mirror: "value `v_i` governs
/// `[t_{i-1}, t_i)`" (in force from the *previous* record, onward) for `i = 2..=n`, built by
/// associating each later point's value with the *previous* point's own declared time. The very
/// first value additionally governs everything strictly before `t_1` (primed at
/// `f64::NEG_INFINITY`) — the leading gap `StepForward` leaves as an explicit error — and the very
/// last value governs everything from `t_{n-1}` onward, including flat continuation past `t_n`,
/// same as `StepForward`'s own trailing behavior (nothing further to carry either direction once
/// the data runs out). Like `StepForward`'s own tie convention at a shared declared instant, which
/// of two values applies at an *exact* declared time boundary is this same kind of arbitrary,
/// explicit, named convention — not a claim that either is more "correct" — matching the project's
/// existing `abs`/`min`/`max` kink-convention precedent.
pub(crate) fn step_backward_breakpoints(
    points: &[CovariateChangePoint],
) -> Vec<CovariateChangePoint> {
    debug_assert!(!points.is_empty());
    let mut out = Vec::with_capacity(points.len());
    out.push(CovariateChangePoint {
        time: f64::NEG_INFINITY,
        order: points[0].order,
        source_row: points[0].source_row,
        value: points[0].value,
    });
    for pair in points.windows(2) {
        let (previous, next) = (&pair[0], &pair[1]);
        out.push(CovariateChangePoint {
            time: previous.time,
            order: next.order,
            source_row: next.source_row,
            value: next.value,
        });
    }
    out
}

/// One resolved change point for a series-backed **categorical** covariate (issue #187 Stage 3
/// follow-up) — the categorical sibling of [`CovariateChangePoint`].
#[derive(Debug, Clone, PartialEq)]
pub struct CategoricalChangePoint {
    pub time: f64,
    pub order: Option<i32>,
    pub source_row: usize,
    pub value: String,
}

/// The ordered sequence of a subject's declared levels for categorical series `series_id` (issue
/// #187 Stage 3 follow-up) — the categorical sibling of [`resolve_subject_series_covariate`].
/// Trusts `mantra-data`'s own record-level series validation (a declared level) the same way its
/// numeric sibling does.
pub fn resolve_subject_categorical_series_covariate(
    subject: &SubjectEvents,
    series_id: &str,
) -> Result<Vec<CategoricalChangePoint>> {
    let changes: Vec<CategoricalChangePoint> = subject
        .events
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::SeriesEvent {
                series,
                value: Some(SeriesValue::Level(level)),
                ..
            } if series == series_id => Some(CategoricalChangePoint {
                time: record.time,
                order: record.order,
                source_row: record.source_row,
                value: level.clone(),
            }),
            _ => None,
        })
        .collect();
    if changes.is_empty() {
        return Err(MantraError::Validation(format!(
            "subject {} has no declared value for series-backed categorical covariate series \
'{series_id}'; a series-backed covariate needs at least one declared occurrence to resolve from",
            subject.subject.0
        )));
    }
    Ok(changes)
}

/// The categorical sibling of [`step_backward_breakpoints`], same NOCB convention, values cloned
/// rather than copied since a categorical value is a `String`.
fn step_backward_categorical_breakpoints(
    points: &[CategoricalChangePoint],
) -> Vec<CategoricalChangePoint> {
    debug_assert!(!points.is_empty());
    let mut out = Vec::with_capacity(points.len());
    out.push(CategoricalChangePoint {
        time: f64::NEG_INFINITY,
        order: points[0].order,
        source_row: points[0].source_row,
        value: points[0].value.clone(),
    });
    for pair in points.windows(2) {
        let (previous, next) = (&pair[0], &pair[1]);
        out.push(CategoricalChangePoint {
            time: previous.time,
            order: next.order,
            source_row: next.source_row,
            value: next.value.clone(),
        });
    }
    out
}

/// One resolved series-covariate breakpoint for a categorical covariate (issue #187 Stage 3
/// follow-up) — the categorical sibling of [`SeriesCovariateBreakpoint`]. No `Smooth` variant
/// exists here: a label has no interpolation between declared occurrences, so only
/// `StepForward`/`StepBackward` are legal imputations for a categorical covariate
/// (`classify_plan_categorical_covariates` rejects `Smooth` before a plan's
/// `series_backed_categorical_covariates` is ever populated).
#[derive(Debug, Clone, PartialEq)]
pub struct CategoricalCovariateBreakpoint {
    pub time: f64,
    pub order: Option<i32>,
    pub source_row: usize,
    pub id: SemanticId,
    pub value: String,
}

fn sort_categorical_breakpoints(breakpoints: &mut [CategoricalCovariateBreakpoint]) {
    breakpoints.sort_by(|a, b| {
        a.time
            .partial_cmp(&b.time)
            .expect("record times are finite")
            .then(a.order.cmp(&b.order))
            .then(a.source_row.cmp(&b.source_row))
    });
}

/// Merges every series-backed categorical covariate `plan` reads
/// (`plan.series_backed_categorical_covariates`) into one time-ordered breakpoint queue for
/// `subject` (issue #187 Stage 3 follow-up) — the categorical sibling of
/// [`merged_series_breakpoints`], consumed by `one_compartment_linear`/`mammillary_linear`'s own
/// per-segment closed-form recompute machinery (`series_scoped_categorical_parameters_for` already
/// rejects any other kernel). Empty when the plan reads no series-backed categorical covariate.
pub fn merged_categorical_series_breakpoints(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<CategoricalCovariateBreakpoint>> {
    let mut breakpoints = Vec::new();
    for (id, binding) in &plan.series_backed_categorical_covariates {
        let resolved = match binding.imputation {
            SeriesImputation::Smooth { .. } => {
                // Defensive only: `classify_plan_categorical_covariates` already rejects `smooth`
                // imputation for a categorical covariate before `series_backed_categorical_
                // covariates` is ever populated this way.
                return Err(MantraError::Validation(format!(
                    "categorical covariate '{}' declares smooth imputation, which is not legal \
for a categorical covariate (a label has no interpolation between declared occurrences)",
                    id.0
                )));
            }
            SeriesImputation::StepForward => {
                resolve_subject_categorical_series_covariate(subject, &binding.series)?
            }
            SeriesImputation::StepBackward => step_backward_categorical_breakpoints(
                &resolve_subject_categorical_series_covariate(subject, &binding.series)?,
            ),
        };
        for change in resolved {
            breakpoints.push(CategoricalCovariateBreakpoint {
                time: change.time,
                order: change.order,
                source_row: change.source_row,
                id: id.clone(),
                value: change.value,
            });
        }
    }
    sort_categorical_breakpoints(&mut breakpoints);
    Ok(breakpoints)
}

/// Interpolation between a series-backed covariate's declared change points along a declared
/// [`SmoothCurve`] shape, flat before the first and after the last (`SeriesImputation::Smooth`,
/// issue #60, Stage 3) — an explicit nonsmooth-at-the-declared-points convention, not an
/// approximation of some hidden underlying smoother curve, matching `abs`/`min`/`max`'s existing
/// documented kink convention.
///
/// It also carries the event time itself (issue #303): a `time` leaf is a continuous input of the
/// same kind, whose value at absolute time `t` is `t`, so every path that evaluates a smooth
/// covariate at the solver's absolute time evaluates the event time the same way, in the same
/// `fixed` slot discipline (`mantra_model::TIME_LEAF_SYNTHETIC_ID`).
#[derive(Debug, Clone)]
pub struct SeriesInterpolator {
    shape: InterpolatorShape,
}

#[derive(Debug, Clone)]
enum InterpolatorShape {
    /// Ascending by time, always nonempty (built only from `resolve_subject_series_covariate`'s
    /// own already-nonempty output).
    Points {
        points: Vec<(f64, f64)>,
        curve: SmoothCurve,
    },
    /// The absolute event time (issue #303).
    EventTime,
}

impl SeriesInterpolator {
    /// `id` is used only to name the covariate in a `Log`-curve non-positive-value error;
    /// `Linear` never rejects a point.
    fn from_change_points(
        points: &[CovariateChangePoint],
        curve: SmoothCurve,
        id: &SemanticId,
    ) -> Result<Self> {
        debug_assert!(!points.is_empty());
        if curve == SmoothCurve::Log {
            if let Some(bad) = points
                .iter()
                .find(|point| point.value.is_nan() || point.value <= 0.0)
            {
                return Err(MantraError::Validation(format!(
                    "series-backed covariate '{}' declares value {} at time {}, which is not \
strictly positive; `smooth` imputation's `log` curve requires every declared point positive \
(geometric interpolation has no fixed point to interpolate through or past zero)",
                    id.0, bad.value, bad.time
                )));
            }
        }
        Ok(Self {
            shape: InterpolatorShape::Points {
                points: points
                    .iter()
                    .map(|point| (point.time, point.value))
                    .collect(),
                curve,
            },
        })
    }

    /// The event time itself (issue #303): `value_at(t) = t`.
    pub fn event_time() -> Self {
        Self {
            shape: InterpolatorShape::EventTime,
        }
    }

    /// True for the event time (issue #303), false for a smooth covariate.
    pub fn is_event_time(&self) -> bool {
        matches!(self.shape, InterpolatorShape::EventTime)
    }

    /// The interpolated value at `t`. Fails under: reading only the nearest declared point (a
    /// step, not a true interpolation), extrapolating past the first/last point instead of
    /// holding flat, or interpolating linearly regardless of the declared `curve`.
    pub fn value_at(&self, t: f64) -> f64 {
        let (points, curve) = match &self.shape {
            InterpolatorShape::EventTime => return t,
            InterpolatorShape::Points { points, curve } => (points, *curve),
        };
        let first = points[0];
        if t <= first.0 {
            return first.1;
        }
        let last = points[points.len() - 1];
        if t >= last.0 {
            return last.1;
        }
        // `first.0 < t < last.0` here, so `idx` lands strictly inside `[1, len - 1]`.
        let idx = points.partition_point(|&(time, _)| time <= t);
        let (t0, v0) = points[idx - 1];
        let (t1, v1) = points[idx];
        if t1 <= t0 {
            return v0;
        }
        let frac = (t - t0) / (t1 - t0);
        match curve {
            SmoothCurve::Linear => v0 + (v1 - v0) * frac,
            SmoothCurve::Log => {
                // Small-difference cancellation on *both* ends of this formula, guarded the same
                // way `~/opnca`'s `opnca-backend-ndarray::numerics::stable_phi1`/`stable_phi2`
                // guard their own `expm1`-based small-`q` regime — a covariate barely changing
                // between two declared points is the common case here, not an edge case:
                //
                // - Forming the log-ratio: naively `v1.ln() - v0.ln()` subtracts two logs of the
                //   same order of magnitude and loses precision as `v0` and `v1` converge — at
                //   close enough separation it collapses to exactly `0.0` (both logs round to the
                //   identical f64). `ln_1p` on the *relative* difference stays exact as `v1 ->
                //   v0` (`ln_1p(0) = 0` exactly), where `(v1 / v0).ln()` would already have
                //   rounded the ratio itself toward `1.0` first and lost precision one step
                //   earlier.
                // - Reconstructing the value: naively `v0 * (frac * log_ratio).exp()` rounds
                //   `exp(x)` itself to exactly `1.0` once `x` drops below `f64::EPSILON / 2`
                //   (the tiny correction `1 + x` has no representable double between it and
                //   `1.0`), silently discarding the entire interpolated difference before the
                //   multiply ever happens — this is `stable_phi1`/`stable_phi2`'s exact `expm1`
                //   concern, mirrored on this side of the formula. `exp_m1` stays accurate for
                //   tiny `x`, so `v0 + v0 * exp_m1(x)` never loses that correction to rounding.
                //
                // Positivity of every declared point is enforced at construction
                // (`from_change_points`), so `v0 > 0` always holds here.
                let log_ratio = math::ln_1p((v1 - v0) / v0);
                let exponent = frac * log_ratio;
                v0 + v0 * math::exp_m1(exponent)
            }
        }
    }
}

/// One resolved series-covariate breakpoint in a subject's compiled record order (issue #60,
/// Stage 2): at `(time, order, source_row)`, covariate `id` changes to `value`. A `stop_only`
/// breakpoint changes nothing: it is a declared point of a `Smooth`-imputed series, where a
/// `generic_ode` solve stops so that its integrator never steps across a change of the
/// interpolated slope ([`generic_ode_breakpoints`], issue #34). Only that queue holds one.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesCovariateBreakpoint {
    pub time: f64,
    pub order: Option<i32>,
    pub source_row: usize,
    pub id: SemanticId,
    pub value: f64,
    pub stop_only: bool,
}

pub(crate) fn sort_breakpoints(breakpoints: &mut [SeriesCovariateBreakpoint]) {
    breakpoints.sort_by(|a, b| {
        a.time
            .partial_cmp(&b.time)
            .expect("record times are finite")
            .then(a.order.cmp(&b.order))
            .then(a.source_row.cmp(&b.source_row))
    });
}

/// Applies every series-covariate breakpoint at or before `at_time` to `fixed` (issue #60, Stage
/// 2), draining them from `breakpoints` — shared by every subject-level driver that segments on
/// them (the `generic_ode` loops at every order, and the matrix-exponential loop of a component
/// proved affine in its state, issue #139), each of which calls this whenever it has just advanced
/// the state to a new time. A no-op when `breakpoints` is empty (the model reads no series-backed
/// covariate, or every breakpoint later than `at_time` remains queued).
pub(crate) fn apply_due_series_breakpoints<T: DualNumber>(
    breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
    fixed: &mut BTreeMap<SemanticId, T>,
    at_time: f64,
    dimension: usize,
) {
    enter_due_series_breakpoints(breakpoints, fixed, None, at_time, dimension);
}

/// The latest instant a change of the model may have and still act before `record` is answered: the
/// record's own time, or just before it for a probe that reads the side before (issue #512). A
/// covariate that changes, or an event a rule generates, at a `before` probe's time acts after it.
pub(crate) fn changes_due_by(record: &mantra_data::EventRecord) -> f64 {
    match record.event {
        mantra_data::EventKind::AnalysisProbe {
            side: mantra_data::AnalysisProbeSide::Before,
        } => record.time.next_down(),
        _ => record.time,
    }
}

/// [`apply_due_series_breakpoints`] that also records each value it enters in `entered`, for a
/// loop that rebuilds `fixed` from its seeds at an occasion switch and must carry the covariate
/// values in force across it (the matrix-exponential loop, issue #139).
pub(crate) fn enter_due_series_breakpoints<T: DualNumber>(
    breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
    fixed: &mut BTreeMap<SemanticId, T>,
    mut entered: Option<&mut BTreeMap<SemanticId, T>>,
    at_time: f64,
    dimension: usize,
) {
    while breakpoints.first().is_some_and(|bp| bp.time <= at_time) {
        let bp = breakpoints.remove(0);
        if !bp.stop_only {
            let value = T::constant(bp.value, dimension);
            if let Some(entered) = entered.as_deref_mut() {
                entered.insert(bp.id.clone(), value.clone());
            }
            fixed.insert(bp.id, value);
        }
    }
}

/// The breakpoint queue of a `generic_ode` solve: [`merged_series_breakpoints`], plus every
/// declared point of every `Smooth`-imputed series `plan` reads as a `stop_only` breakpoint
/// (issue #34). An interpolated covariate is continuous but its slope changes at each declared
/// point, so the right-hand side it enters is not smooth there. An adaptive integrator that steps
/// across such a point controls its error on a step the point lies inside, and the error it
/// leaves then changes with the parameters at the scale of `rtol`; a fit sees that as noise in
/// its objective (a trajectory replayed every quarter hour stalled the trust region in half its
/// fits, `validation/model_composition` section 5). Stopping at the point leaves each segment
/// smooth, as a dose time does. Nothing changes value at a stop.
pub fn generic_ode_breakpoints(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<SeriesCovariateBreakpoint>> {
    let mut breakpoints = merged_series_breakpoints(plan, subject)?;
    let before = breakpoints.len();
    // Issue #303: every instant the dynamics switch in time is a stop too, inside the subject's
    // span (a switch before the state starts or after the last record changes nothing solved).
    let start = subject.state_start();
    let last = subject.events.last().map(|record| record.time);
    // Issue #303: each anchored clock's slots, piece by piece between its anchor instants; a
    // switch on a clock has one instant per piece.
    let clocks = crate::clocks::SubjectClocks::resolve(plan, subject)?;
    if !clocks.is_empty() {
        breakpoints.extend(clocks.dynamics_breakpoints());
    }
    for time in plan.clock_switch_times(&clocks.pieces())? {
        if time > start && last.is_some_and(|last| time < last) {
            breakpoints.push(SeriesCovariateBreakpoint {
                time,
                order: None,
                source_row: usize::MAX,
                id: mantra_model::time_leaf_synthetic_id(),
                value: time,
                stop_only: true,
            });
        }
    }
    for (id, binding) in &plan.series_backed_covariates {
        if !matches!(binding.imputation, SeriesImputation::Smooth { .. }) {
            continue;
        }
        for change in resolve_subject_series_covariate(subject, &binding.series)? {
            breakpoints.push(SeriesCovariateBreakpoint {
                time: change.time,
                order: change.order,
                source_row: change.source_row,
                id: id.clone(),
                value: change.value,
                stop_only: true,
            });
        }
    }
    if breakpoints.len() > before {
        sort_breakpoints(&mut breakpoints);
    }
    Ok(breakpoints)
}

/// True when `plan` reads any `Smooth`-imputed series-backed covariate (issue #60, Stage 3) — used
/// to gate a driver that does not yet evaluate one continuously (an explicit rejection rather than
/// silently treating it as a constant), and to decide whether the CLI should surface the
/// closed-form-kernel approximation warning.
pub fn has_smooth_series_covariate(plan: &ExecutableModelPlan) -> bool {
    plan.series_backed_covariates
        .values()
        .any(|binding| matches!(binding.imputation, SeriesImputation::Smooth { .. }))
}

/// The first declared occurrence of marker series `series_id` for `subject`, if any (issue #187
/// Stage 3's marker item) — a `has_covariate_occurred` leaf's only possible breakpoint: a marker
/// only ever flips 0.0 -> 1.0, once, and stays there, so there is at most one. `None` when the
/// series never occurs for this subject — a legitimate, common case (never `ADA`-positive, say),
/// unlike a series-backed numeric/categorical covariate's "no declared occurrence at all" error:
/// a marker's implicit default is 0.0 ("not yet occurred"), so having nothing to report is not a
/// missing-data problem.
fn resolve_subject_marker_occurrence(
    subject: &SubjectEvents,
    series_id: &str,
) -> Option<CovariateChangePoint> {
    subject
        .events
        .iter()
        .filter(|record| {
            matches!(
                &record.event,
                EventKind::SeriesEvent { series, value: None, missing: None } if series == series_id
            )
        })
        .min_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .expect("record times are finite")
                .then(a.order.cmp(&b.order))
                .then(a.source_row.cmp(&b.source_row))
        })
        .map(|record| CovariateChangePoint {
            time: record.time,
            order: record.order,
            source_row: record.source_row,
            value: 1.0,
        })
}

/// Merges every `StepForward`/`StepBackward`-imputed series-backed covariate `plan` reads
/// (`plan.series_backed_covariates`), every declared marker series a `has_covariate_occurred`
/// leaf reads (`plan.has_covariate_occurred_series`, issue #187 Stage 3's marker item), and every
/// series-backed categorical covariate a `categorical_covariate_equals` leaf reads (issue #187,
/// Stage 3's remaining item) into one time-ordered breakpoint queue for `subject` (issue #60,
/// Stage 2/3) — the per-segment kernel evaluators' single source of "where does a solver segment
/// need to stop and re-read a covariate". All three kinds share this one queue and its consumers'
/// runtime representation unchanged (a marker occurrence or a categorical equality check is just
/// another `f64`-valued breakpoint, 0.0 or 1.0), which is exactly why `has_covariate_occurred_
/// series` is a value in the same `SeriesCovariateBreakpoint` currency despite being a separate
/// plan field (see that field's own doc comment for why it isn't simply folded into
/// `series_backed_covariates` itself) — and why a series-backed categorical covariate needs no
/// driver change at all to reach `generic_ode` (this is the very queue `ode.rs`'s solver already
/// re-evaluates every segment for a series-backed *numeric* covariate). A `Smooth`-imputed
/// (numeric) covariate contributes no entry here: `generic_ode` evaluates it continuously instead
/// (`resolve_subject_smooth_covariates`), and a closed-form kernel needs the denser
/// event-resampled queue [`merged_series_breakpoints_with_smooth_resampling`] builds on top of
/// this one — no `Smooth` case exists for a marker or a categorical covariate at all (there is
/// nothing to interpolate). Empty when the plan reads none of the three — a provable no-op for
/// every existing caller, matching every other Stage 1/2 field's empty-is-inert precedent.
pub fn merged_series_breakpoints(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<SeriesCovariateBreakpoint>> {
    let mut breakpoints = Vec::new();
    for (id, binding) in &plan.series_backed_covariates {
        let resolved = match binding.imputation {
            SeriesImputation::Smooth { .. } => continue,
            SeriesImputation::StepForward => {
                resolve_subject_series_covariate(subject, &binding.series)?
            }
            SeriesImputation::StepBackward => step_backward_breakpoints(
                &resolve_subject_series_covariate(subject, &binding.series)?,
            ),
        };
        for change in resolved {
            breakpoints.push(SeriesCovariateBreakpoint {
                time: change.time,
                order: change.order,
                source_row: change.source_row,
                id: id.clone(),
                value: change.value,
                stop_only: false,
            });
        }
    }
    for (id, series) in &plan.has_covariate_occurred_series {
        if let Some(change) = resolve_subject_marker_occurrence(subject, series) {
            breakpoints.push(SeriesCovariateBreakpoint {
                time: change.time,
                order: change.order,
                source_row: change.source_row,
                id: id.clone(),
                value: change.value,
                stop_only: false,
            });
        }
    }
    if !plan.series_backed_categorical_covariates.is_empty() {
        let categorical_breakpoints = merged_categorical_series_breakpoints(plan, subject)?;
        for (id, literals) in plan.categorical_covariate_value_references() {
            if !plan.series_backed_categorical_covariates.contains_key(&id) {
                continue;
            }
            for literal in literals {
                let synthetic = categorical_covariate_equality_synthetic_id(&id, &literal);
                for change in categorical_breakpoints
                    .iter()
                    .filter(|change| change.id == id)
                {
                    breakpoints.push(SeriesCovariateBreakpoint {
                        time: change.time,
                        order: change.order,
                        source_row: change.source_row,
                        id: synthetic.clone(),
                        value: if change.value == literal { 1.0 } else { 0.0 },
                        stop_only: false,
                    });
                }
            }
        }
    }
    sort_breakpoints(&mut breakpoints);
    Ok(breakpoints)
}

/// Every `Smooth`-imputed series-backed covariate `plan` reads (issue #60, Stage 3), resolved to
/// its per-subject [`SeriesInterpolator`] — `generic_ode`'s continuous-time RHS consumption: the
/// interpolator is evaluated fresh at whatever integration time each right-hand-side call lands
/// on, rather than being frozen per solver segment like a `StepForward`/`StepBackward` covariate.
/// Empty when the plan reads no smooth-imputed covariate — a provable no-op for every existing
/// caller.
pub fn resolve_subject_smooth_covariates(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<BTreeMap<SemanticId, SeriesInterpolator>> {
    let mut interpolators = BTreeMap::new();
    for (id, binding) in &plan.series_backed_covariates {
        if let SeriesImputation::Smooth { curve } = binding.imputation {
            let points = resolve_subject_series_covariate(subject, &binding.series)?;
            interpolators.insert(
                id.clone(),
                SeriesInterpolator::from_change_points(&points, curve, id)?,
            );
        }
    }
    // Issue #303: the event time is a continuous input of the same kind, where the dynamics read
    // it; a record reads its own time (`ode::fixed_at_record`).
    if plan.dynamics_read_time() {
        interpolators.insert(
            mantra_model::time_leaf_synthetic_id(),
            SeriesInterpolator::event_time(),
        );
    }
    Ok(interpolators)
}

/// The `one_compartment_linear`/`mammillary_linear` sibling of
/// [`resolve_subject_smooth_covariates`] (issue #60, Stage 3): since a closed-form kernel's
/// solution has no continuously-varying-coefficient form, a `Smooth`-imputed covariate is instead
/// **resampled at every one of the subject's own event times**, added as an ordinary breakpoint
/// carrying the interpolated value at that instant — a closed-form kernel's existing per-segment
/// recompute machinery ([`merged_series_breakpoints`]'s own consumers) then treats it exactly like
/// any other breakpoint, unchanged. This is a genuine, named approximation (the interpolated curve
/// is only actually consulted at each subject's own event times, not truly continuously) — callers
/// building a closed-form kernel's breakpoint queue must use this function, not
/// `merged_series_breakpoints` alone, and must surface [`has_smooth_series_covariate`]'s warning.
pub fn merged_series_breakpoints_with_smooth_resampling(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<SeriesCovariateBreakpoint>> {
    let mut breakpoints = merged_series_breakpoints(plan, subject)?;
    for (id, interpolator) in resolve_subject_smooth_covariates(plan, subject)? {
        // A closed-form kernel never resamples the event time (issue #303): compilation refuses
        // one whose kinetics read it, and a pointwise read takes the record's own time.
        if interpolator.is_event_time() {
            continue;
        }
        breakpoints.extend(
            subject
                .events
                .iter()
                .map(|record| SeriesCovariateBreakpoint {
                    time: record.time,
                    order: record.order,
                    source_row: record.source_row,
                    id: id.clone(),
                    value: interpolator.value_at(record.time),
                    stop_only: false,
                }),
        );
    }
    sort_breakpoints(&mut breakpoints);
    Ok(breakpoints)
}

/// How a covariate id the plan reads resolves against the event document's declarations (issue
/// #60): a declared time-invariant covariate (Stage 1), or a declared numeric event series (Stage
/// 2), naming which series and how it imputes between declared occurrences (Stage 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CovariateBinding {
    TimeInvariant,
    SeriesBacked {
        series: String,
        imputation: SeriesImputation,
    },
}

/// Checks every covariate id `plan` actually reads against `declarations` and classifies how each
/// resolves (issue #60): a declared, time-invariant covariate (Stage 1) with `Forbidden`
/// missingness, or a declared **numeric** event series (Stage 2 — `Marker`/`Categorical` rejected,
/// since neither has a legal expression use yet, issue #187) also with `Forbidden` missingness.
/// Mirrors `occasions::validate_rule_against_declarations`'s role for occasion rules — the
/// binding-time check `compile()` alone cannot make, since a covariate id is data-bound, not part
/// of the model. Does not itself check *where* a series-backed id is legal to read — see
/// `validate_plan_against_declarations`.
pub fn classify_plan_covariates(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<BTreeMap<SemanticId, CovariateBinding>> {
    let mut classification = BTreeMap::new();
    for id in plan.covariate_ids() {
        let name = id.0.clone();
        match declarations.covariate(&name) {
            Some(declaration) => {
                if declaration.missingness != MissingnessDeclaration::Forbidden {
                    return Err(MantraError::Validation(format!(
                        "covariate '{name}' is read by the model but declared with non-forbidden \
missingness; a model cannot yet branch on a missing covariate (issue #187), so reading one \
requires forbidden missingness"
                    )));
                }
                classification.insert(id, CovariateBinding::TimeInvariant);
            }
            None => match declarations.series(&name) {
                Some(declaration) => {
                    if !matches!(declaration.value, DeclaredValueType::Numeric { .. }) {
                        return Err(MantraError::Validation(format!(
                            "covariate '{name}' is read by the model but its declared series is \
not numeric; a series-backed covariate must be a numeric series (marker/categorical series have \
no legal expression use yet, issue #187)"
                        )));
                    }
                    if declaration.missingness != MissingnessDeclaration::Forbidden {
                        return Err(MantraError::Validation(format!(
                            "covariate '{name}' is read by the model but its declared series \
admits missing states; a model cannot yet branch on a missing covariate (issue #187), so reading \
one requires forbidden missingness"
                        )));
                    }
                    // Issue #60, Stage 2/3: imputation is a *model*-declared choice
                    // (`ScientificModel::covariates`), never the event document's — the event
                    // document only ever declares *whether* a covariate is time-varying and what
                    // its declared occurrences are, never how to interpolate between them. An id
                    // the model doesn't mention in `covariates` defaults to `StepForward`.
                    let imputation = plan
                        .covariate_imputations
                        .get(&id)
                        .copied()
                        .unwrap_or_default();
                    classification.insert(
                        id,
                        CovariateBinding::SeriesBacked {
                            series: name.clone(),
                            imputation,
                        },
                    );
                }
                None => {
                    return Err(MantraError::Validation(format!(
                        "covariate '{name}' is read by the model but the event document declares \
no such covariate or series"
                    )));
                }
            },
        }
    }
    Ok(classification)
}

/// Classifies every covariate id `plan` reads (see [`classify_plan_covariates`]) and additionally
/// checks that every series-backed one is only read from a context this landing's engine
/// re-evaluates per solver segment (`ExecutableModelPlan::series_scoped_parameters_for`).
pub fn validate_plan_against_declarations(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<()> {
    let classification = classify_plan_covariates(plan, declarations)?;
    let mut series_backed: BTreeSet<SemanticId> = classification
        .iter()
        .filter(|(_, binding)| matches!(binding, CovariateBinding::SeriesBacked { .. }))
        .map(|(id, _)| id.clone())
        .collect();
    // Issue #187 Stage 3's marker item: `has_covariate_occurred` resolves through the identical
    // `resolved_covariates`/`fixed` runtime map as a series-backed numeric `covariate`, so it
    // shares that leaf's exact reachability restriction (`series_scoped_parameters_for` traces
    // both tags — see its own doc comment) rather than getting a parallel restriction of its own.
    series_backed.extend(classify_plan_has_covariate_occurred(plan, declarations)?.into_keys());
    plan.series_scoped_parameters_for(&series_backed)?;
    let categorical_classification = classify_plan_categorical_covariates(plan, declarations)?;
    let categorical_series_backed: BTreeSet<SemanticId> = categorical_classification
        .iter()
        .filter(|(_, binding)| matches!(binding, CovariateBinding::SeriesBacked { .. }))
        .map(|(id, _)| id.clone())
        .collect();
    plan.series_scoped_categorical_parameters_for(&categorical_series_backed)?;
    validate_plan_categorical_covariates(plan, declarations)?;
    Ok(())
}

/// Checks every `has_covariate_occurred` id `plan` reads (issue #187 Stage 3's marker item)
/// against `declarations` and resolves which declared marker series each names — the marker
/// sibling of [`classify_plan_covariates`]. Requires a declared [`DeclaredValueType::Marker`]
/// series (`EventDeclarations::validate` already requires `Forbidden` missingness for one, but
/// this checks it again defensively, matching every other `classify_*` function here) — a
/// `has_covariate_occurred` id can never resolve against a time-invariant `CovariateDeclaration`
/// at all, since a `Marker` covariate declaration is rejected outright
/// (`mantra_data::CovariateDeclaration`'s own doc comment).
pub fn classify_plan_has_covariate_occurred(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<BTreeMap<SemanticId, String>> {
    let mut classification = BTreeMap::new();
    for id in plan.has_covariate_occurred_ids() {
        let name = id.0.clone();
        let declaration = declarations.series(&name).ok_or_else(|| {
            MantraError::Validation(format!(
                "has_covariate_occurred '{name}' is read by the model but the event document \
declares no such series"
            ))
        })?;
        if !matches!(declaration.value, DeclaredValueType::Marker) {
            return Err(MantraError::Validation(format!(
                "has_covariate_occurred '{name}' is read by the model but its declared series is \
not a marker"
            )));
        }
        if declaration.missingness != MissingnessDeclaration::Forbidden {
            return Err(MantraError::Validation(format!(
                "has_covariate_occurred '{name}' is read by the model but its declared series \
admits missing states; a marker series must declare forbidden missingness"
            )));
        }
        classification.insert(id, name);
    }
    Ok(classification)
}

/// Checks every categorical covariate id `plan` reads (issue #187 Stage 3, extended by its
/// series-backed follow-up) against `declarations` and classifies how each resolves — the
/// categorical sibling of [`classify_plan_covariates`]: a declared time-invariant categorical
/// covariate (Stage 3), or a declared **categorical** event series (the follow-up), each requiring
/// `Forbidden` missingness. A series-backed categorical covariate additionally requires
/// `StepForward`/`StepBackward` imputation: `smooth` has no meaning for a label (no interpolation
/// between declared occurrences), so it is rejected here by name rather than left to silently do
/// something wrong. Does not itself check *where* a series-backed id is legal to read — see
/// [`validate_plan_against_declarations`].
pub fn classify_plan_categorical_covariates(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<BTreeMap<SemanticId, CovariateBinding>> {
    let mut classification = BTreeMap::new();
    for id in plan.categorical_covariate_ids() {
        let name = id.0.clone();
        match declarations.covariate(&name) {
            Some(declaration) => {
                if !matches!(declaration.value, DeclaredValueType::Categorical { .. }) {
                    return Err(MantraError::Validation(format!(
                        "categorical covariate '{name}' is read by the model but its declaration \
is not categorical"
                    )));
                }
                if declaration.missingness != MissingnessDeclaration::Forbidden {
                    return Err(MantraError::Validation(format!(
                        "categorical covariate '{name}' is read by the model but declared with \
non-forbidden missingness; a model cannot yet branch on a missing covariate (issue #187), so \
reading one requires forbidden missingness"
                    )));
                }
                classification.insert(id, CovariateBinding::TimeInvariant);
            }
            None => match declarations.series(&name) {
                Some(declaration) => {
                    if !matches!(declaration.value, DeclaredValueType::Categorical { .. }) {
                        return Err(MantraError::Validation(format!(
                            "categorical covariate '{name}' is read by the model but its declared \
series is not categorical"
                        )));
                    }
                    if declaration.missingness != MissingnessDeclaration::Forbidden {
                        return Err(MantraError::Validation(format!(
                            "categorical covariate '{name}' is read by the model but its declared \
series admits missing states; a model cannot yet branch on a missing covariate (issue #187), so \
reading one requires forbidden missingness"
                        )));
                    }
                    let imputation = plan
                        .covariate_imputations
                        .get(&id)
                        .copied()
                        .unwrap_or_default();
                    if matches!(imputation, SeriesImputation::Smooth { .. }) {
                        return Err(MantraError::Validation(format!(
                            "categorical covariate '{name}' declares smooth imputation, which is \
not legal for a categorical covariate: a label has no interpolation between declared occurrences \
(issue #187); use step_forward or step_backward instead"
                        )));
                    }
                    classification.insert(
                        id,
                        CovariateBinding::SeriesBacked {
                            series: name.clone(),
                            imputation,
                        },
                    );
                }
                None => {
                    return Err(MantraError::Validation(format!(
                        "categorical covariate '{name}' is read by the model but the event \
document declares no such covariate or series"
                    )));
                }
            },
        }
    }
    Ok(classification)
}

/// Checks every categorical covariate id `plan` reads (issue #187 Stage 3) against
/// `declarations` via [`classify_plan_categorical_covariates`], and additionally checks that every
/// literal the model compares against is one of the resolved declaration's own `levels` — caught
/// here rather than left to fail confusingly deep inside `with_categorical_covariates`.
pub fn validate_plan_categorical_covariates(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<()> {
    let classification = classify_plan_categorical_covariates(plan, declarations)?;
    for (id, literals) in plan.categorical_covariate_value_references() {
        let name = id.0.clone();
        let levels = match &classification[&id] {
            CovariateBinding::TimeInvariant => {
                let DeclaredValueType::Categorical { levels } = &declarations
                    .covariate(&name)
                    .expect("classified as time-invariant")
                    .value
                else {
                    unreachable!("classify_plan_categorical_covariates already checked this")
                };
                levels
            }
            CovariateBinding::SeriesBacked { series, .. } => {
                let DeclaredValueType::Categorical { levels } = &declarations
                    .series(series)
                    .expect("classified as series-backed")
                    .value
                else {
                    unreachable!("classify_plan_categorical_covariates already checked this")
                };
                levels
            }
        };
        if let Some(literal) = literals.iter().find(|literal| !levels.contains(literal)) {
            return Err(MantraError::Validation(format!(
                "categorical covariate '{name}' is compared against '{literal}', which is not one \
of its declared levels {levels:?}"
            )));
        }
    }
    // Issue #187, Stage 3's remaining item: a series-backed categorical covariate read directly by
    // a `categorical_covariate_equals` leaf inside an endpoint's likelihood is rejected here —
    // unlike a `generic_ode` component's own `derivatives` (re-evaluated every solver segment
    // through `merged_series_breakpoints`, the same queue a series-backed numeric covariate
    // already uses there), a likelihood is resolved once per observation record, and this landing
    // does not re-derive a categorical breakpoint's in-force value against arbitrary record times
    // — only against solver-segment boundaries. Mirrors the existing restriction on a
    // series-backed *numeric* covariate reaching a likelihood through an individual parameter
    // (`ExecutableModelPlan::series_scoped_parameters_for`).
    for id in plan.categorical_covariate_equals_ids_in_likelihoods() {
        if let CovariateBinding::SeriesBacked { .. } = &classification[&id] {
            return Err(MantraError::Validation(format!(
                "categorical covariate '{}' is read by an endpoint's likelihood via \
categorical_covariate_equals (or categorical_select/categorical_condition desugared into it), but \
is declared as a series-backed (time-varying) covariate; a likelihood is resolved once per \
observation record, which this landing does not re-derive a categorical breakpoint's in-force \
value against — declare a time-invariant categorical covariate instead, or read it only from a \
generic_ode component's derivatives",
                id.0
            )));
        }
    }
    Ok(())
}

/// Classifies every covariate id `plan` reads against `declarations` (see
/// [`classify_plan_covariates`]), validates every series-backed one the same way
/// [`validate_plan_against_declarations`] does, and returns `plan` with
/// `series_backed_covariates` populated — the single chokepoint any caller that combines a
/// freshly compiled plan with a population's declarations should go through, rather than
/// hand-rolling classification + `ExecutableModelPlan::with_series_backed_covariates` itself.
///
/// This exists because that hand-rolled sequence was found missing from a *second* compile site
/// (issue #60, Stage 2 follow-up): `mantra_cli`'s own `compile_checked` was the only caller doing
/// it, but `mantra_fit::estimate_parameter_uncertainty` also recompiles a plan from the fitted
/// package (to evaluate at the fitted point) and must reclassify covariates against the same
/// population before any of that plan's series-backed-covariate-aware evaluators can resolve
/// anything — without this, a model with a series-backed covariate fits fine but its
/// `--uncertainty-draws`/`--uncertainty-request` pass fails with "unresolved fixed parameter or
/// covariate", since the recompiled plan's `series_backed_covariates` was silently left empty.
/// Every future caller that recompiles a plan from a package + population pair should use this
/// instead of repeating the classify-then-bind sequence by hand.
pub fn bind_series_backed_covariates(
    plan: ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<ExecutableModelPlan> {
    validate_plan_categorical_covariates(&plan, declarations)?;
    let classification = classify_plan_covariates(&plan, declarations)?;
    let series_backed: BTreeMap<SemanticId, SeriesBackedCovariate> = classification
        .into_iter()
        .filter_map(|(id, binding)| match binding {
            CovariateBinding::SeriesBacked { series, imputation } => {
                Some((id, SeriesBackedCovariate { series, imputation }))
            }
            CovariateBinding::TimeInvariant => None,
        })
        .collect();
    // Issue #187 Stage 3's marker item: `has_covariate_occurred` shares `covariate`'s exact
    // reachability restriction (see `validate_plan_against_declarations`'s own comment on this),
    // so its ids join the same `series_scoped_parameters_for` check rather than a parallel one.
    let has_covariate_occurred = classify_plan_has_covariate_occurred(&plan, declarations)?;
    let mut series_scoped_ids: BTreeSet<SemanticId> = series_backed.keys().cloned().collect();
    series_scoped_ids.extend(has_covariate_occurred.keys().cloned());
    plan.series_scoped_parameters_for(&series_scoped_ids)?;
    let plan = plan.with_series_backed_covariates(&series_backed)?;
    let plan = plan.with_has_covariate_occurred_series(&has_covariate_occurred)?;

    // Issue #187 Stage 3 follow-up: the categorical sibling, populating
    // `series_backed_categorical_covariates` so a later per-subject `with_categorical_covariates`
    // call knows which ids to leave deferred for the closed-form kernels' own per-segment
    // recompute, AND so `merged_series_breakpoints` (issue #187, Stage 3's remaining item) knows
    // which ids to derive `categorical_covariate_equals`'s synthetic breakpoints for.
    // `series_scoped_categorical_parameters_for` only rejects a kernel other than
    // `one_compartment_linear`/`mammillary_linear` when the id is reached through an
    // individual-parameter `categorical_select` — a `categorical_covariate_equals` reference
    // (`generic_ode`'s own derivatives, or a time-invariant one in a likelihood) is unaffected.
    let categorical_classification = classify_plan_categorical_covariates(&plan, declarations)?;
    let categorical_series_backed: BTreeMap<SemanticId, SeriesBackedCovariate> =
        categorical_classification
            .into_iter()
            .filter_map(|(id, binding)| match binding {
                CovariateBinding::SeriesBacked { series, imputation } => {
                    Some((id, SeriesBackedCovariate { series, imputation }))
                }
                CovariateBinding::TimeInvariant => None,
            })
            .collect();
    plan.series_scoped_categorical_parameters_for(
        &categorical_series_backed.keys().cloned().collect(),
    )?;
    let plan = plan.with_series_backed_categorical_covariates(&categorical_series_backed)?;
    // A FREM plan's covariates (issue #212) are checked here too, and their recorded units
    // resolved, before any subject is bound.
    crate::frem::bind_frem_declarations(plan, declarations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{CovariateDeclaration, DeclaredValueType, EventRecord};
    use mantra_types::SubjectId;

    fn record(source_row: usize, event: EventKind) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: None,
            source_row,
            event,
        }
    }

    fn covariate_value(id: &str, value: f64) -> EventKind {
        EventKind::CovariateValue {
            covariate: id.into(),
            value: Some(SeriesValue::Number(value)),
            missing: None,
        }
    }

    fn declaration(id: &str, missingness: MissingnessDeclaration) -> CovariateDeclaration {
        CovariateDeclaration {
            id: id.into(),
            value: DeclaredValueType::Numeric {
                unit: "kg".into(),
                lower: None,
                upper: None,
            },
            missingness,
        }
    }

    #[test]
    fn resolves_declared_covariate_values_and_ignores_other_records() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, covariate_value("wt", 70.5)),
                record(1, covariate_value("age", 42.0)),
                record(2, EventKind::Observation { value: 1.2 }),
                record(
                    3,
                    EventKind::SeriesEvent {
                        series: "occasion".into(),
                        value: Some(SeriesValue::Level("first".into())),
                        missing: None,
                    },
                ),
            ],
        };
        let resolved = resolve_subject_covariates(&subject);
        assert_eq!(
            resolved,
            BTreeMap::from([
                (SemanticId("wt".into()), 70.5),
                (SemanticId("age".into()), 42.0),
            ])
        );
    }

    #[test]
    fn resolves_no_covariates_for_a_subject_with_none() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![record(0, EventKind::Observation { value: 1.2 })],
        };
        assert!(resolve_subject_covariates(&subject).is_empty());
    }

    /// A minimal compiled plan whose sole individual parameter reads `covariate("WT")` — real
    /// enough to exercise `validate_plan_against_declarations` itself, not just the declaration
    /// lookup it wraps.
    fn covariate_reading_plan() -> ExecutableModelPlan {
        use mantra_model::{
            Endpoint, Expression, IndividualParameter, ObservationLikelihood, ParameterDomain,
            ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
            ScientificModel, StructuralComponent, Unit,
        };
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 5.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 1.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Covariate {
                                id: SemanticId("WT".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(mantra_model::AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    #[test]
    fn validation_accepts_a_declared_forbidden_numeric_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            series: Vec::new(),
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: vec![declaration("WT", MissingnessDeclaration::Forbidden)],
            measured_covariates: Vec::new(),
        };
        assert!(validate_plan_against_declarations(&plan, &declarations).is_ok());
    }

    #[test]
    fn validation_rejects_an_undeclared_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations::default();
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("declares no such covariate"), "{error}");
    }

    #[test]
    fn validation_rejects_non_forbidden_missingness() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            series: Vec::new(),
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: vec![declaration(
                "WT",
                MissingnessDeclaration::ExplicitStates {
                    states: vec!["not_measured".into()],
                },
            )],
            measured_covariates: Vec::new(),
        };
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("non-forbidden missingness"), "{error}");
    }

    fn numeric_series(
        id: &str,
        missingness: MissingnessDeclaration,
    ) -> mantra_data::SeriesDeclaration {
        mantra_data::SeriesDeclaration {
            id: id.into(),
            value: DeclaredValueType::Numeric {
                unit: "kg".into(),
                lower: None,
                upper: None,
            },
            missingness,
        }
    }

    /// A series-backed covariate (issue #60, Stage 2) read directly by a structural individual
    /// parameter (`CL_i`, `OneCompartmentLinear` kernel) is legal: `covariate_reading_plan`'s
    /// kernel is one of the two supported analytical kernels and `CL_i` feeds no dose_values/
    /// initial_state/likelihood context.
    #[test]
    fn validation_accepts_a_series_backed_numeric_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            series: vec![numeric_series("WT", MissingnessDeclaration::Forbidden)],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
            measured_covariates: Vec::new(),
        };
        assert!(validate_plan_against_declarations(&plan, &declarations).is_ok());
        let classification = classify_plan_covariates(&plan, &declarations).unwrap();
        assert_eq!(
            classification.get(&SemanticId("WT".into())),
            Some(&CovariateBinding::SeriesBacked {
                series: "WT".into(),
                imputation: SeriesImputation::StepForward,
            })
        );
    }

    /// Issue #60, Stage 3: a covariate id the *model* declares a non-default imputation for
    /// (`ScientificModel::covariates`, `ExecutableModelPlan::covariate_imputations`) classifies
    /// with that method carried through, not silently normalized to `StepForward` — and the event
    /// document's own series declaration carries no imputation of its own to consult at all.
    #[test]
    fn classification_carries_a_non_default_imputation_method_through() {
        let mut plan = covariate_reading_plan();
        plan.covariate_imputations =
            BTreeMap::from([(SemanticId("WT".into()), SeriesImputation::StepBackward)]);
        let declarations = EventDeclarations {
            record_values: Default::default(),
            series: vec![numeric_series("WT", MissingnessDeclaration::Forbidden)],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let classification = classify_plan_covariates(&plan, &declarations).unwrap();
        assert_eq!(
            classification.get(&SemanticId("WT".into())),
            Some(&CovariateBinding::SeriesBacked {
                series: "WT".into(),
                imputation: SeriesImputation::StepBackward,
            })
        );
    }

    #[test]
    fn validation_rejects_a_marker_series_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            series: vec![mantra_data::SeriesDeclaration {
                id: "WT".into(),
                value: DeclaredValueType::Marker,
                missingness: MissingnessDeclaration::Forbidden,
            }],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not numeric"), "{error}");
    }

    #[test]
    fn validation_rejects_a_categorical_series_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            series: vec![mantra_data::SeriesDeclaration {
                id: "WT".into(),
                value: DeclaredValueType::Categorical {
                    levels: vec!["low".into(), "high".into()],
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not numeric"), "{error}");
    }

    #[test]
    fn validation_rejects_a_series_covariate_with_non_forbidden_missingness() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            series: vec![numeric_series(
                "WT",
                MissingnessDeclaration::ExplicitStates {
                    states: vec!["not_measured".into()],
                },
            )],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("non-forbidden missingness") || error.contains("admits missing states"),
            "{error}"
        );
    }

    /// Fails under: the resolver not tracking (time, order, source_row) or silently returning
    /// the wrong ordering, and under an implementation that reads only the *last* record instead
    /// of the full step schedule.
    #[test]
    fn resolves_a_series_backed_covariates_ordered_change_points() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(
                    0,
                    EventKind::SeriesEvent {
                        series: "WT".into(),
                        value: Some(SeriesValue::Number(50.0)),
                        missing: None,
                    },
                ),
                record(1, EventKind::Observation { value: 1.0 }),
                EventRecord {
                    time: 1.0,
                    source_row: 2,
                    ..record(
                        2,
                        EventKind::SeriesEvent {
                            series: "WT".into(),
                            value: Some(SeriesValue::Number(70.0)),
                            missing: None,
                        },
                    )
                },
            ],
        };
        let changes = resolve_subject_series_covariate(&subject, "WT").unwrap();
        assert_eq!(changes.len(), 2);
        assert_eq!(changes[0].value, 50.0);
        assert_eq!(changes[0].time, 0.0);
        assert_eq!(changes[1].value, 70.0);
        assert_eq!(changes[1].time, 1.0);
    }

    #[test]
    fn resolving_a_series_with_no_declared_occurrence_is_an_explicit_error() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![record(0, EventKind::Observation { value: 1.0 })],
        };
        let error = resolve_subject_series_covariate(&subject, "WT")
            .unwrap_err()
            .to_string();
        assert!(error.contains("no declared value"), "{error}");
    }

    /// End-to-end: `simulate_subject` (the production entry point `mantra simulate` uses)
    /// resolves the subject's own declared covariate value and produces a prediction scaled
    /// accordingly — not just that the lower-level plumbing type-checks (issue #60, Stage 1).
    #[test]
    fn simulate_subject_resolves_and_scales_by_the_subjects_own_covariate() {
        let plan = covariate_reading_plan();
        let dose = record(
            0,
            EventKind::Dose {
                administration: mantra_data::DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        );
        let observation = EventRecord {
            time: 1.0,
            source_row: 1,
            endpoint: None,
            ..record(1, EventKind::Observation { value: 0.0 })
        };
        let light = SubjectEvents {
            subject: SubjectId("light".into()),
            events: vec![
                dose.clone(),
                observation.clone(),
                record(2, covariate_value("WT", 50.0)),
            ],
        };
        let heavy = SubjectEvents {
            subject: SubjectId("heavy".into()),
            events: vec![dose, observation, record(2, covariate_value("WT", 100.0))],
        };
        let generic_ode_solver = mantra_model::GenericOdeSolverPolicy::default();
        let light_predictions =
            crate::simulate_subject(&plan, &light, &[0.0], generic_ode_solver).unwrap();
        let heavy_predictions =
            crate::simulate_subject(&plan, &heavy, &[0.0], generic_ode_solver).unwrap();
        assert_eq!(light_predictions.len(), 1);
        assert_eq!(heavy_predictions.len(), 1);
        // CL doubles with WT, so the heavier subject clears the same dose faster: a lower
        // concentration at the same observation time. A wrong implementation that resolved no
        // covariate (or the same value for both) would make these predictions identical.
        assert!(
            heavy_predictions[0].prediction < light_predictions[0].prediction,
            "light={}, heavy={}",
            light_predictions[0].prediction,
            heavy_predictions[0].prediction
        );
    }

    /// Fails under: an implementation that only reads `plan.series_backed_covariates` for one id,
    /// or that fails to merge two different series-backed covariates' breakpoints into a single
    /// time-ordered queue.
    #[test]
    fn merges_two_series_backed_covariates_breakpoints_in_time_order() {
        let mut plan = covariate_reading_plan();
        plan.series_backed_covariates = BTreeMap::from([
            (
                SemanticId("WT".into()),
                SeriesBackedCovariate {
                    series: "WT_SERIES".into(),
                    imputation: SeriesImputation::StepForward,
                },
            ),
            (
                SemanticId("EGFR".into()),
                SeriesBackedCovariate {
                    series: "EGFR_SERIES".into(),
                    imputation: SeriesImputation::StepForward,
                },
            ),
        ]);
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(
                    0,
                    EventKind::SeriesEvent {
                        series: "WT_SERIES".into(),
                        value: Some(SeriesValue::Number(50.0)),
                        missing: None,
                    },
                ),
                record(
                    1,
                    EventKind::SeriesEvent {
                        series: "EGFR_SERIES".into(),
                        value: Some(SeriesValue::Number(90.0)),
                        missing: None,
                    },
                ),
                EventRecord {
                    time: 1.0,
                    source_row: 2,
                    ..record(
                        2,
                        EventKind::SeriesEvent {
                            series: "WT_SERIES".into(),
                            value: Some(SeriesValue::Number(70.0)),
                            missing: None,
                        },
                    )
                },
                EventRecord {
                    time: 0.5,
                    source_row: 3,
                    ..record(
                        3,
                        EventKind::SeriesEvent {
                            series: "EGFR_SERIES".into(),
                            value: Some(SeriesValue::Number(60.0)),
                            missing: None,
                        },
                    )
                },
            ],
        };
        let breakpoints = merged_series_breakpoints(&plan, &subject).unwrap();
        let times: Vec<f64> = breakpoints.iter().map(|bp| bp.time).collect();
        assert_eq!(times, vec![0.0, 0.0, 0.5, 1.0]);
        let ids: Vec<&str> = breakpoints.iter().map(|bp| bp.id.0.as_str()).collect();
        assert_eq!(ids, vec!["WT", "EGFR", "EGFR", "WT"]);
    }

    fn series_event_at(source_row: usize, time: f64, value: f64) -> EventRecord {
        EventRecord {
            time,
            source_row,
            ..record(
                source_row,
                EventKind::SeriesEvent {
                    series: "WT_SERIES".into(),
                    value: Some(SeriesValue::Number(value)),
                    missing: None,
                },
            )
        }
    }

    /// The exact same "insert on due, keep active until overridden" drain every production
    /// consumer runs (`crate::apply_due_series_breakpoints_map` in `lib.rs`, private to that
    /// module) — reproduced here only to check the *effect* of a breakpoint sequence once drained,
    /// not just its raw shape.
    fn drain_at(breakpoints: &[CovariateChangePoint], at_time: f64) -> Option<f64> {
        let mut active = None;
        for bp in breakpoints {
            if bp.time <= at_time {
                active = Some(bp.value);
            }
        }
        active
    }

    fn drain_bp_at(breakpoints: &[SeriesCovariateBreakpoint], at_time: f64) -> Option<f64> {
        let mut active = None;
        for bp in breakpoints {
            if bp.time <= at_time {
                active = Some(bp.value);
            }
        }
        active
    }

    /// Issue #60, Stage 3: `StepBackward` fills the leading gap `StepForward` leaves as an error,
    /// uses the *next* declared value across an interior gap (the opposite of `StepForward`'s
    /// *previous*-value fill), and agrees with `StepForward` past the last declared point (both
    /// hold flat — nothing further to carry either direction).
    #[test]
    fn step_backward_fills_the_leading_gap_and_uses_the_next_value_across_interior_gaps() {
        let points = vec![
            CovariateChangePoint {
                time: 0.0,
                order: None,
                source_row: 0,
                value: 50.0,
            },
            CovariateChangePoint {
                time: 6.0,
                order: None,
                source_row: 1,
                value: 79.0,
            },
        ];
        let breakpoints = step_backward_breakpoints(&points);
        // Leading gap (before the very first declared record): filled by the first known value,
        // not an error — the whole point of NOCB.
        assert_eq!(drain_at(&breakpoints, -5.0), Some(50.0));
        // Interior gap: the *next* value is carried backward, the opposite of StepForward.
        assert_eq!(drain_at(&breakpoints, 3.0), Some(79.0));
        // Past the last declared point: flat continuation, same as StepForward.
        assert_eq!(drain_at(&breakpoints, 10.0), Some(79.0));
    }

    /// Issue #60, Stage 3: `StepBackward` classifies through `merged_series_breakpoints` end to
    /// end (not just the standalone transform), including a subject whose first declared record
    /// happens after the subject's own simulation start (t=0) — the case `StepForward` cannot
    /// resolve at all (it would error, no value yet), which is exactly what `StepBackward` is for.
    #[test]
    fn merged_series_breakpoints_dispatches_step_backward_for_a_step_backward_declared_series() {
        let mut plan = covariate_reading_plan();
        plan.series_backed_covariates = BTreeMap::from([(
            SemanticId("WT".into()),
            SeriesBackedCovariate {
                series: "WT_SERIES".into(),
                imputation: SeriesImputation::StepBackward,
            },
        )]);
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![series_event_at(0, 2.0, 50.0), series_event_at(1, 6.0, 79.0)],
        };
        let breakpoints = merged_series_breakpoints(&plan, &subject).unwrap();
        assert_eq!(drain_bp_at(&breakpoints, 0.0), Some(50.0));
        assert_eq!(drain_bp_at(&breakpoints, 4.0), Some(79.0));
    }

    fn two_change_points(v0: f64, v1: f64) -> Vec<CovariateChangePoint> {
        vec![
            CovariateChangePoint {
                time: 0.0,
                order: None,
                source_row: 0,
                value: v0,
            },
            CovariateChangePoint {
                time: 10.0,
                order: None,
                source_row: 1,
                value: v1,
            },
        ]
    }

    #[test]
    fn interpolator_is_flat_outside_the_declared_range_and_linear_between_points() {
        let points = two_change_points(70.0, 80.0);
        let interpolator =
            SeriesInterpolator::from_change_points(&points, SmoothCurve::Linear, &wt_id()).unwrap();
        assert_eq!(interpolator.value_at(-5.0), 70.0);
        assert_eq!(interpolator.value_at(0.0), 70.0);
        assert_eq!(interpolator.value_at(5.0), 75.0);
        assert_eq!(interpolator.value_at(10.0), 80.0);
        assert_eq!(interpolator.value_at(15.0), 80.0);
    }

    fn wt_id() -> SemanticId {
        SemanticId("WT".into())
    }

    /// `Log` curve interpolates geometrically, not arithmetically: at the midpoint it lands on the
    /// two declared values' geometric mean (`sqrt(v0 * v1)`), not their arithmetic mean —
    /// distinguishing it from `Linear`, which a wrong implementation could otherwise pass through
    /// unchanged regardless of the declared `curve`.
    #[test]
    fn log_curve_interpolates_geometrically_between_declared_points() {
        let points = two_change_points(50.0, 200.0);
        let interpolator =
            SeriesInterpolator::from_change_points(&points, SmoothCurve::Log, &wt_id()).unwrap();
        assert_eq!(interpolator.value_at(-5.0), 50.0);
        assert_eq!(interpolator.value_at(0.0), 50.0);
        assert!((interpolator.value_at(5.0) - (50.0_f64 * 200.0).sqrt()).abs() < 1e-9);
        assert_eq!(interpolator.value_at(10.0), 200.0);
        assert_eq!(interpolator.value_at(15.0), 200.0);
    }

    /// The small-difference cancellation `value_at`'s doc comment names (mirroring `~/opnca`'s
    /// `expm1`-based `stable_phi1`/`stable_phi2`), reproduced concretely: at this separation
    /// (about one f64 ulp near 70.0), the naive `v1.ln() - v0.ln()` a first implementation might
    /// reach for collapses to *exactly* `0.0` — both logs round to the identical f64 — losing the
    /// entire declared difference and making the interpolated value equal `v0` everywhere between
    /// the two points instead of a tiny nonzero ramp. Fails under exactly that naive
    /// implementation (this test's own premise, asserted below, is that `v1.ln() - v0.ln()`
    /// really does vanish here — if it stops vanishing on some platform, the test's premise, not
    /// its content, needs revisiting).
    #[test]
    fn log_curve_resolves_a_near_ulp_relative_difference_naive_ln_subtraction_would_lose() {
        let v0 = 70.0_f64;
        let v1 = 70.0 + 2e-14;
        assert!(
            v1 > v0,
            "test's own premise: v1 must be distinguishable from v0"
        );
        assert_eq!(
            math::ln(v1) - math::ln(v0),
            0.0,
            "test's own premise: naive log subtraction must vanish at this separation"
        );

        let points = two_change_points(v0, v1);
        let interpolator =
            SeriesInterpolator::from_change_points(&points, SmoothCurve::Log, &wt_id()).unwrap();
        // Queried at `frac = 0.9` (`t = 9.0`, not the midpoint): at `frac = 0.5` here the *true*
        // mathematical interpolated value itself sits almost exactly halfway between the two
        // f64s adjacent to `v0` — a genuine representability tie no formula can resolve either
        // way, not a computational defect — so this test deliberately queries far enough toward
        // `v1` that the true answer is unambiguously representable as distinct from `v0`, and
        // checks that this implementation actually reaches it.
        let queried = interpolator.value_at(9.0);
        assert!(
            queried > v0,
            "collapsed to v0 exactly (lost the declared difference): {queried}"
        );
        let expected = v0 + (v1 - v0) * 0.9;
        assert!(
            (queried - expected).abs() < 1e-3 * (v1 - v0).abs(),
            "queried={queried}, expected={expected}"
        );
    }

    /// A non-positive declared point under `Log` is an explicit binding-time error naming the
    /// covariate — never a silent `Linear` fallback or a NaN reaching a solver. Fails under: an
    /// implementation that only checks the *first* point, or that defers the check to `value_at`
    /// (where it would surface as a NaN deep inside a solver instead of a named rejection here).
    #[test]
    fn log_curve_rejects_a_non_positive_declared_point() {
        let points = two_change_points(50.0, -1.0);
        let error = SeriesInterpolator::from_change_points(&points, SmoothCurve::Log, &wt_id())
            .unwrap_err()
            .to_string();
        assert!(error.contains("WT"), "{error}");
        assert!(error.contains("not strictly positive"), "{error}");
    }

    #[test]
    fn has_smooth_series_covariate_detects_only_smooth_imputed_bindings() {
        let mut plan = covariate_reading_plan();
        plan.series_backed_covariates = BTreeMap::from([(
            SemanticId("WT".into()),
            SeriesBackedCovariate {
                series: "WT_SERIES".into(),
                imputation: SeriesImputation::StepForward,
            },
        )]);
        assert!(!has_smooth_series_covariate(&plan));
        plan.series_backed_covariates.insert(
            SemanticId("WT".into()),
            SeriesBackedCovariate {
                series: "WT_SERIES".into(),
                imputation: SeriesImputation::Smooth {
                    curve: SmoothCurve::Linear,
                },
            },
        );
        assert!(has_smooth_series_covariate(&plan));
    }

    /// Issue #60, Stage 3: a `Smooth`-imputed covariate contributes nothing to
    /// `merged_series_breakpoints` (`generic_ode` reads it continuously instead), but
    /// `merged_series_breakpoints_with_smooth_resampling` resamples the interpolated curve at
    /// every one of the subject's own event times, in addition to whatever
    /// `merged_series_breakpoints` already produces for any step-imputed covariate. Fails under: an
    /// implementation that only resamples at the declared series-event times (that's `StepForward`
    /// with extra steps, not a resample of the *interpolation*), or that leaves `Smooth` ids out of
    /// the resampling function entirely.
    #[test]
    fn smooth_resampling_adds_one_entry_per_event_time_using_the_interpolated_value() {
        let mut plan = covariate_reading_plan();
        plan.series_backed_covariates = BTreeMap::from([(
            SemanticId("WT".into()),
            SeriesBackedCovariate {
                series: "WT_SERIES".into(),
                imputation: SeriesImputation::Smooth {
                    curve: SmoothCurve::Linear,
                },
            },
        )]);
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                series_event_at(0, 0.0, 70.0),
                series_event_at(1, 10.0, 80.0),
                EventRecord {
                    time: 5.0,
                    source_row: 2,
                    ..record(2, EventKind::Observation { value: 1.0 })
                },
            ],
        };
        assert!(merged_series_breakpoints(&plan, &subject)
            .unwrap()
            .is_empty());
        let breakpoints =
            merged_series_breakpoints_with_smooth_resampling(&plan, &subject).unwrap();
        let at = |t: f64| -> f64 {
            breakpoints
                .iter()
                .find(|bp| bp.time == t)
                .unwrap_or_else(|| panic!("no resampled breakpoint at t={t}"))
                .value
        };
        assert_eq!(at(0.0), 70.0);
        assert_eq!(at(5.0), 75.0);
        assert_eq!(at(10.0), 80.0);
    }

    fn categorical_declaration(id: &str, levels: &[&str]) -> CovariateDeclaration {
        CovariateDeclaration {
            id: id.into(),
            value: DeclaredValueType::Categorical {
                levels: levels.iter().map(|level| level.to_string()).collect(),
            },
            missingness: MissingnessDeclaration::Forbidden,
        }
    }

    fn categorical_covariate_value(id: &str, level: &str) -> EventKind {
        EventKind::CovariateValue {
            covariate: id.into(),
            value: Some(SeriesValue::Level(level.into())),
            missing: None,
        }
    }

    /// Issue #187 Stage 3 / issue #219: a `categorical_select`-reading plan, mirroring
    /// `covariate_reading_plan`'s numeric shape — `V_i` branches on covariate `FORM`.
    fn categorical_covariate_reading_plan() -> ExecutableModelPlan {
        use mantra_model::{CategoricalComparison, CategoricalTarget, Expression};
        let mut plan = covariate_reading_plan();
        // Swap `V_i`'s definition (originally `fixed("V")`) for a `categorical_select`, leaving
        // `CL_i`'s numeric `covariate("WT")` read untouched so both kinds coexist in one plan.
        let v_i = SemanticId("V_i".into());
        plan.model.individual_parameters[1].expression = Expression::CategoricalSelect {
            target: Box::new(CategoricalTarget {
                covariate: SemanticId("FORM".into()),
                cmp: CategoricalComparison::Eq,
                value: "iv".into(),
            }),
            then: Box::new(Expression::Fixed {
                id: SemanticId("V".into()),
            }),
            otherwise: Box::new(Expression::Constant { value: 2.0 }),
        };
        let definition = plan.model.individual_parameters[1].expression.clone();
        plan.individual_parameter_definitions
            .insert(v_i, definition);
        plan
    }

    #[test]
    fn resolves_declared_categorical_covariate_values_and_ignores_other_records() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, categorical_covariate_value("form", "iv")),
                record(1, covariate_value("wt", 70.5)),
                record(2, EventKind::Observation { value: 1.2 }),
            ],
        };
        let resolved = resolve_subject_categorical_covariates(&subject);
        assert_eq!(
            resolved,
            BTreeMap::from([(SemanticId("form".into()), "iv".to_string())])
        );
    }

    #[test]
    fn validate_plan_categorical_covariates_accepts_a_declared_level() {
        let plan = categorical_covariate_reading_plan();
        let declarations = EventDeclarations {
            covariates: vec![categorical_declaration("FORM", &["iv", "oral"])],
            ..Default::default()
        };
        assert!(validate_plan_categorical_covariates(&plan, &declarations).is_ok());
    }

    #[test]
    fn validate_plan_categorical_covariates_rejects_an_undeclared_covariate() {
        let plan = categorical_covariate_reading_plan();
        let error = validate_plan_categorical_covariates(&plan, &EventDeclarations::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("declares no such covariate"), "{error}");
    }

    #[test]
    fn validate_plan_categorical_covariates_rejects_a_non_categorical_declaration() {
        let plan = categorical_covariate_reading_plan();
        let declarations = EventDeclarations {
            covariates: vec![declaration("FORM", MissingnessDeclaration::Forbidden)],
            ..Default::default()
        };
        let error = validate_plan_categorical_covariates(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("is not categorical"), "{error}");
    }

    #[test]
    fn validate_plan_categorical_covariates_rejects_non_forbidden_missingness() {
        let plan = categorical_covariate_reading_plan();
        let declarations = EventDeclarations {
            covariates: vec![CovariateDeclaration {
                missingness: MissingnessDeclaration::ExplicitStates {
                    states: vec!["not_recorded".into()],
                },
                ..categorical_declaration("FORM", &["iv", "oral"])
            }],
            ..Default::default()
        };
        let error = validate_plan_categorical_covariates(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("non-forbidden missingness"), "{error}");
    }

    /// Issue #219: a literal the model compares a categorical covariate against must be one of
    /// the covariate's own declared levels — caught here, not left to fail confusingly deep
    /// inside `with_categorical_covariates` at evaluation time.
    #[test]
    fn validate_plan_categorical_covariates_rejects_an_undeclared_literal() {
        let plan = categorical_covariate_reading_plan();
        let declarations = EventDeclarations {
            covariates: vec![categorical_declaration("FORM", &["oral", "sc"])],
            ..Default::default()
        };
        let error = validate_plan_categorical_covariates(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("'iv'") && error.contains("not one of its declared levels"),
            "{error}"
        );
    }

    /// End-to-end: `bind_subject_covariates` binds both a numeric and a categorical covariate for
    /// one subject in a single call, and the categorical branch actually changes which value the
    /// model resolves — not just that the plumbing type-checks.
    #[test]
    fn bind_subject_covariates_binds_both_numeric_and_categorical_in_one_call() {
        let plan = categorical_covariate_reading_plan();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, covariate_value("WT", 70.0)),
                record(1, categorical_covariate_value("FORM", "iv")),
            ],
        };
        let bound = bind_subject_covariates(&plan, &subject)
            .unwrap()
            .expect("plan reads both a numeric and a categorical covariate");
        let eta = [0.0];
        let value = bound.individual_values(&eta).unwrap().volume.value;
        assert_eq!(value, 20.0); // FORM == "iv" takes `then` (fixed("V") == 20.0)

        let oral_subject = SubjectEvents {
            subject: SubjectId("s2".into()),
            events: vec![
                record(0, covariate_value("WT", 70.0)),
                record(1, categorical_covariate_value("FORM", "oral")),
            ],
        };
        let oral_bound = bind_subject_covariates(&plan, &oral_subject)
            .unwrap()
            .expect("plan reads both a numeric and a categorical covariate");
        let oral_value = oral_bound.individual_values(&eta).unwrap().volume.value;
        assert_eq!(oral_value, 2.0); // FORM != "iv" takes `otherwise` (constant 2.0)
    }

    #[test]
    fn bind_subject_covariates_is_a_no_op_for_a_model_reading_neither_kind() {
        let mut plan = categorical_covariate_reading_plan();
        // Neither individual parameter reads a covariate of either kind once both are replaced.
        plan.model.individual_parameters[0].expression = mantra_model::Expression::Fixed {
            id: SemanticId("CL".into()),
        };
        plan.model.individual_parameters[1].expression = mantra_model::Expression::Fixed {
            id: SemanticId("V".into()),
        };
        let plan = plan.model.clone().compile().unwrap();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![record(0, EventKind::Observation { value: 1.0 })],
        };
        assert!(bind_subject_covariates(&plan, &subject).unwrap().is_none());
    }

    // --- Issue #187 Stage 3 follow-up: series-backed (time-varying) categorical covariates ---

    fn categorical_series(id: &str, levels: &[&str]) -> mantra_data::SeriesDeclaration {
        mantra_data::SeriesDeclaration {
            id: id.into(),
            value: DeclaredValueType::Categorical {
                levels: levels.iter().map(|level| level.to_string()).collect(),
            },
            missingness: MissingnessDeclaration::Forbidden,
        }
    }

    fn categorical_series_event(series: &str, level: &str) -> EventKind {
        EventKind::SeriesEvent {
            series: series.into(),
            value: Some(SeriesValue::Level(level.into())),
            missing: None,
        }
    }

    #[test]
    fn classify_plan_categorical_covariates_classifies_a_series_backed_id() {
        let plan = categorical_covariate_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            covariates: Vec::new(),
            series: vec![categorical_series("FORM", &["iv", "oral"])],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let classification = classify_plan_categorical_covariates(&plan, &declarations).unwrap();
        assert_eq!(
            classification.get(&SemanticId("FORM".into())),
            Some(&CovariateBinding::SeriesBacked {
                series: "FORM".into(),
                imputation: SeriesImputation::StepForward,
            })
        );
    }

    #[test]
    fn classify_plan_categorical_covariates_rejects_smooth_imputation() {
        let mut plan = categorical_covariate_reading_plan();
        plan.covariate_imputations = BTreeMap::from([(
            SemanticId("FORM".into()),
            SeriesImputation::Smooth {
                curve: mantra_model::SmoothCurve::default(),
            },
        )]);
        let declarations = EventDeclarations {
            record_values: Default::default(),
            covariates: Vec::new(),
            series: vec![categorical_series("FORM", &["iv", "oral"])],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let error = classify_plan_categorical_covariates(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("smooth imputation"), "{error}");
    }

    #[test]
    fn resolves_a_series_backed_categorical_covariates_ordered_change_points() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, categorical_series_event("FORM", "oral")),
                record(1, EventKind::Observation { value: 1.0 }),
                EventRecord {
                    time: 1.0,
                    source_row: 2,
                    ..record(2, categorical_series_event("FORM", "iv"))
                },
            ],
        };
        let changes = resolve_subject_categorical_series_covariate(&subject, "FORM").unwrap();
        assert_eq!(changes.len(), 2);
        assert_eq!(changes[0].value, "oral");
        assert_eq!(changes[0].time, 0.0);
        assert_eq!(changes[1].value, "iv");
        assert_eq!(changes[1].time, 1.0);
    }

    /// End-to-end (the point of this follow-up): a subject whose `FORM` covariate changes value
    /// partway through their record gets `V` recomputed at the change — built as two subjects
    /// switching in *opposite* directions (`oral` -> `iv` and `iv` -> `oral`, `oral` reading
    /// `V=2.0`, `iv` reading `V=20.0`) rather than comparing against a same-value-throughout
    /// subject, since a switching subject's post-breakpoint state genuinely depends on its own
    /// pre-breakpoint history (state is continuous across the boundary) — there is no bit-for-bit
    /// invariant to check there. What the opposite-direction pair *does* give: right after dosing
    /// (before either switch fires), the `oral`-first subject's small `V` must show a starkly
    /// higher concentration than the `iv`-first subject's large `V` (concentration ~ dose/V while
    /// little has eliminated yet); right after the shared breakpoint time (both have just switched
    /// to the *other* value), that comparison must invert. Fails under an implementation that
    /// resolves categorical covariates only once per subject (the old Stage 3 behavior, which
    /// would show no inversion at all) or that never drains the categorical breakpoint queue.
    #[test]
    fn simulate_subject_recomputes_v_at_a_series_backed_categorical_covariates_breakpoint() {
        let plan = categorical_covariate_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            covariates: vec![declaration("WT", MissingnessDeclaration::Forbidden)],
            series: vec![categorical_series("FORM", &["iv", "oral"])],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let plan = bind_series_backed_covariates(plan, &declarations).unwrap();
        assert_eq!(
            plan.series_backed_categorical_covariates
                .get(&SemanticId("FORM".into())),
            Some(&mantra_model::SeriesBackedCovariate {
                series: "FORM".into(),
                imputation: SeriesImputation::StepForward,
            })
        );

        let dose = record(
            0,
            EventKind::Dose {
                administration: mantra_data::DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        );
        let subject_with = |name: &str, first: &str, second: &str| SubjectEvents {
            subject: SubjectId(name.into()),
            events: vec![
                dose.clone(),
                record(1, covariate_value("WT", 70.0)),
                record(2, categorical_series_event("FORM", first)),
                EventRecord {
                    time: 0.001,
                    source_row: 3,
                    endpoint: None,
                    ..record(3, EventKind::Observation { value: 0.0 })
                },
                EventRecord {
                    time: 0.01,
                    source_row: 4,
                    ..record(4, categorical_series_event("FORM", second))
                },
                EventRecord {
                    time: 0.011,
                    source_row: 5,
                    endpoint: None,
                    ..record(5, EventKind::Observation { value: 0.0 })
                },
            ],
        };
        let oral_then_iv = subject_with("oral_then_iv", "oral", "iv");
        let iv_then_oral = subject_with("iv_then_oral", "iv", "oral");
        let generic_ode_solver = mantra_model::GenericOdeSolverPolicy::default();
        let oral_then_iv_predictions =
            crate::simulate_subject(&plan, &oral_then_iv, &[0.0], generic_ode_solver).unwrap();
        let iv_then_oral_predictions =
            crate::simulate_subject(&plan, &iv_then_oral, &[0.0], generic_ode_solver).unwrap();
        assert_eq!(oral_then_iv_predictions.len(), 2);
        assert_eq!(iv_then_oral_predictions.len(), 2);
        // t=0.001: neither has switched yet. `oral` (V=2.0) must show a starkly higher
        // concentration than `iv` (V=20.0) for the same dose shortly after t=0.
        assert!(
            oral_then_iv_predictions[0].prediction > 3.0 * iv_then_oral_predictions[0].prediction,
            "oral={}, iv={}",
            oral_then_iv_predictions[0].prediction,
            iv_then_oral_predictions[0].prediction
        );
        // t=0.011: both have just switched to the *other* value — the comparison must invert.
        assert!(
            iv_then_oral_predictions[1].prediction > 3.0 * oral_then_iv_predictions[1].prediction,
            "oral_then_iv={}, iv_then_oral={}",
            oral_then_iv_predictions[1].prediction,
            iv_then_oral_predictions[1].prediction
        );
    }

    // --- Issue #187 Stage 3's marker item: has_covariate_occurred ---

    fn has_covariate_occurred_reading_plan() -> ExecutableModelPlan {
        use mantra_model::Expression;
        let mut plan = covariate_reading_plan();
        // Swap `V_i`'s definition (originally `fixed("V")`) so it doubles once `ADA` has ever
        // occurred, leaving `CL_i`'s numeric `covariate("WT")` read untouched so both kinds
        // coexist in one plan.
        let v_i = SemanticId("V_i".into());
        plan.model.individual_parameters[1].expression = Expression::Multiply {
            args: vec![
                Expression::Fixed {
                    id: SemanticId("V".into()),
                },
                Expression::Add {
                    args: vec![
                        Expression::Constant { value: 1.0 },
                        Expression::HasCovariateOccurred {
                            id: SemanticId("ADA".into()),
                        },
                    ],
                },
            ],
        };
        let definition = plan.model.individual_parameters[1].expression.clone();
        plan.individual_parameter_definitions
            .insert(v_i, definition);
        plan
    }

    fn marker_series(id: &str) -> mantra_data::SeriesDeclaration {
        mantra_data::SeriesDeclaration {
            id: id.into(),
            value: DeclaredValueType::Marker,
            missingness: MissingnessDeclaration::Forbidden,
        }
    }

    fn marker_occurrence(series: &str) -> EventKind {
        EventKind::SeriesEvent {
            series: series.into(),
            value: None,
            missing: None,
        }
    }

    #[test]
    fn resolve_subject_marker_occurrence_finds_the_first_occurrence_and_ignores_later_ones() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, EventKind::Observation { value: 1.0 }),
                EventRecord {
                    time: 2.0,
                    source_row: 1,
                    ..record(1, marker_occurrence("ADA"))
                },
                EventRecord {
                    time: 5.0,
                    source_row: 2,
                    ..record(2, marker_occurrence("ADA"))
                },
            ],
        };
        let change = resolve_subject_marker_occurrence(&subject, "ADA").unwrap();
        assert_eq!(change.time, 2.0);
        assert_eq!(change.value, 1.0);
    }

    #[test]
    fn resolve_subject_marker_occurrence_is_none_when_the_series_never_occurs() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![record(0, EventKind::Observation { value: 1.0 })],
        };
        assert!(resolve_subject_marker_occurrence(&subject, "ADA").is_none());
    }

    #[test]
    fn classify_plan_has_covariate_occurred_accepts_a_declared_marker_series() {
        let plan = has_covariate_occurred_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            covariates: Vec::new(),
            series: vec![marker_series("ADA")],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let classification = classify_plan_has_covariate_occurred(&plan, &declarations).unwrap();
        assert_eq!(
            classification.get(&SemanticId("ADA".into())),
            Some(&"ADA".to_string())
        );
    }

    #[test]
    fn classify_plan_has_covariate_occurred_rejects_a_non_marker_series() {
        let plan = has_covariate_occurred_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            covariates: Vec::new(),
            series: vec![numeric_series("ADA", MissingnessDeclaration::Forbidden)],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let error = classify_plan_has_covariate_occurred(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not a marker"), "{error}");
    }

    #[test]
    fn classify_plan_has_covariate_occurred_rejects_an_undeclared_series() {
        let plan = has_covariate_occurred_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            covariates: Vec::new(),
            series: Vec::new(),
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let error = classify_plan_has_covariate_occurred(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("declares no such series"), "{error}");
    }

    #[test]
    fn bind_subject_covariates_defaults_a_never_occurred_marker_to_zero() {
        let plan = has_covariate_occurred_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            covariates: vec![declaration("WT", MissingnessDeclaration::Forbidden)],
            series: vec![marker_series("ADA")],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let plan = bind_series_backed_covariates(plan, &declarations).unwrap();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, covariate_value("WT", 70.0)),
                record(1, EventKind::Observation { value: 1.0 }),
            ],
        };
        let bound = bind_subject_covariates(&plan, &subject)
            .unwrap()
            .expect("plan reads both a numeric covariate and a marker");
        let value = bound.individual_values(&[0.0]).unwrap().volume.value;
        assert_eq!(value, 20.0); // fixed("V") * (1 + 0), ADA never occurs for this subject
    }

    /// End-to-end: a subject whose `ADA` marker occurs partway through their record gets `V`
    /// recomputed at the occurrence — the prediction before must reflect the un-occurred value,
    /// the prediction after must reflect the occurred one. Fails under an implementation that
    /// resolves `has_covariate_occurred` only once per subject, or that never folds the marker's
    /// breakpoint into `merged_series_breakpoints`'s queue.
    #[test]
    fn simulate_subject_recomputes_v_when_the_marker_occurs_partway_through() {
        let plan = has_covariate_occurred_reading_plan();
        let declarations = EventDeclarations {
            record_values: Default::default(),
            covariates: vec![declaration("WT", MissingnessDeclaration::Forbidden)],
            series: vec![marker_series("ADA")],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            measured_covariates: Vec::new(),
        };
        let plan = bind_series_backed_covariates(plan, &declarations).unwrap();
        assert_eq!(
            plan.has_covariate_occurred_series
                .get(&SemanticId("ADA".into())),
            Some(&"ADA".to_string())
        );

        let dose = record(
            0,
            EventKind::Dose {
                administration: mantra_data::DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        );
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                dose,
                record(1, covariate_value("WT", 70.0)),
                EventRecord {
                    time: 0.5,
                    source_row: 2,
                    endpoint: None,
                    ..record(2, EventKind::Observation { value: 0.0 })
                },
                EventRecord {
                    time: 1.0,
                    source_row: 3,
                    ..record(3, marker_occurrence("ADA"))
                },
                EventRecord {
                    time: 1.5,
                    source_row: 4,
                    endpoint: None,
                    ..record(4, EventKind::Observation { value: 0.0 })
                },
            ],
        };
        let generic_ode_solver = mantra_model::GenericOdeSolverPolicy::default();
        let predictions =
            crate::simulate_subject(&plan, &subject, &[0.0], generic_ode_solver).unwrap();
        assert_eq!(predictions.len(), 2);
        // V doubles at the occurrence, so the post-occurrence prediction is diluted into a
        // suddenly-larger volume: it must be noticeably lower than a naive same-rate-of-decline
        // extrapolation would predict, and in particular lower than the pre-occurrence value
        // despite only 0.5h of additional elimination — a wrong implementation that never applies
        // the breakpoint would instead show the ordinary smooth monotonic decay of a constant-V
        // one-compartment model.
        assert!(
            predictions[1].prediction < predictions[0].prediction,
            "before={}, after={}",
            predictions[0].prediction,
            predictions[1].prediction
        );
        // Cross-check against a subject whose ADA is declared to have occurred from time zero
        // (V doubled for the whole record): the post-occurrence segment should behave like an
        // early segment of that subject's own decay, not like this subject's own pre-occurrence
        // segment continued unchanged.
        let always_occurred_subject = SubjectEvents {
            subject: SubjectId("s2".into()),
            events: vec![
                record(
                    0,
                    EventKind::Dose {
                        administration: mantra_data::DoseAdministration::Iv,
                        amount: Some(100.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    },
                ),
                record(1, covariate_value("WT", 70.0)),
                record(2, marker_occurrence("ADA")),
                EventRecord {
                    time: 0.5,
                    source_row: 3,
                    endpoint: None,
                    ..record(3, EventKind::Observation { value: 0.0 })
                },
            ],
        };
        let always_occurred_predictions =
            crate::simulate_subject(&plan, &always_occurred_subject, &[0.0], generic_ode_solver)
                .unwrap();
        assert_eq!(always_occurred_predictions.len(), 1);
        // Same dose, same WT, same V (doubled) governing the whole 0.5h window in both cases: the
        // pre-occurrence prediction here is on the *undoubled*-V decay curve, so it must differ
        // from the always-doubled subject's own prediction at the same 0.5h mark.
        assert_ne!(
            predictions[0].prediction,
            always_occurred_predictions[0].prediction
        );
    }
}
