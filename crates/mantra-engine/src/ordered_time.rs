//! Stage 3 of segmented IOV (issue #293, `docs/segmented-iov.md` section 7):
//! `SegmentedIovOrderedTimeLaplace`, the occasion boundaries as continuous ordered times.
//!
//! For a count `K` the cut times are a declared pushforward of Gaussian latents `u ~ N(0, I_K)`
//! onto the uniform order statistics of a subject's window `[a, b]` with a minimum separation
//! `delta`, so every Laplace block's prior stays Gaussian:
//!
//! ```text
//! L' = (b - a) - (K + 1) delta,  v_k = Phi(u_k)
//! y_1 = L' (1 - (1 - v_1)^(1/K)),  y_k = y_{k-1} + (L' - y_{k-1}) (1 - (1 - v_k)^(1/(K-k+1)))
//! tau_k = a + k delta + y_k
//! ```
//!
//! Each count is **desugared** into an ordinary single-level model (gate G3's design choice,
//! 2026-12-03): the structural component lowered to the `generic_ode` it solves
//! (`composition::lower`), one subject-level block holding the original effects, the occasion block
//! repeated `K + 1` times as `same` replicas of its first copy, and the `u_k` with unit variance,
//! held; every read of an occasion effect is the nested `select` on the time clock that switches
//! copies at `tau_k`. A `select` comparing a clock with a parameter in `generic_ode` dynamics is a
//! moving switch whose derivatives are exact at every order (issue #303), and one that falls on a
//! dose is refused by name there, so the collision rule of section 7 is the machinery's own. The
//! window ends are each subject's declared covariates (`SEGMENT_WINDOW_START`/`END`), written by
//! [`window_population`]; `delta` is a held parameter.
//!
//! [`ordered_time_report`] evaluates each count's Laplace term from several seeds of the cut times
//! (the midpoints of the window's record intervals, mapped to `u` by the inverse of the
//! bijection), keeps each subject's best mode, counts its separated modes, and combines the counts
//! by the prior of section 3 over the counts whose `L'` is positive.

use std::collections::BTreeMap;

use mantra_data::{
    declared_values::{CovariateDeclaration, DeclaredValueType, MissingnessDeclaration},
    EventKind, EventRecord, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_model::{held::HeldParameterRequest, ModelPackage, ScientificModel};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const ORDERED_TIME_OBJECTIVE: &str = "SegmentedIovOrderedTimeLaplace";
pub const ORDERED_TIME_REPORT_SCHEMA: &str = "mantra.ordered-time-report/v1alpha1";
pub const ORDERED_TIME_REQUEST_SCHEMA: &str = "mantra.ordered-time-request/v1alpha1";
pub const WINDOW_START: &str = "SEGMENT_WINDOW_START";
pub const WINDOW_END: &str = "SEGMENT_WINDOW_END";
const MIN_SEPARATION: &str = "SEGMENT_MIN_SEPARATION";

/// Where a subject's window starts. Its end is the subject's last record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WindowStart {
    /// The subject's state start (event time zero without one).
    StateStart,
    /// The subject's first dose.
    FirstDose,
}

/// What Stage 3 is asked to evaluate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderedTimeRequest {
    pub window_start: WindowStart,
    /// The smallest distance between consecutive cuts and from a cut to the window's ends, in the
    /// events' time unit: a domain restriction, not an optimizer epsilon.
    pub min_separation: f64,
}

/// One count's desugared model.
#[derive(Debug, Clone)]
pub struct OrderedTimeModel {
    pub count: usize,
    pub model: ScientificModel,
    /// The held unit variances of the `u_k` and the held separation.
    pub held: HeldParameterRequest,
    /// The occasion effects, then their copies per segment.
    pub occasion_effects: Vec<String>,
    pub time_effects: Vec<String>,
}

fn copy_id(effect: &str, segment: usize) -> String {
    format!("{effect}__SEG{segment}")
}

fn time_effect(k: usize) -> String {
    format!("SEGMENT_U_{k}")
}

fn tau_id(k: usize) -> String {
    format!("SEGMENT_TAU_{k}")
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

/// The count-`count` model of an inferred-occasion model (see the module documentation).
pub fn desugar(model: &ScientificModel, count: usize, time_unit: &str) -> Result<OrderedTimeModel> {
    let (lowered, _) = mantra_model::composition::lower::lower_model(model)?;
    let mut value = serde_json::to_value(&lowered)
        .map_err(|e| MantraError::Validation(format!("serialize the model: {e}")))?;
    let blocks = value["random_effects"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let is_inferred = |b: &Value| {
        b.get("level")
            .and_then(|l| l.get("inferred_occasion"))
            .is_some()
    };
    let subject: Vec<&Value> = blocks.iter().filter(|b| b.get("level").is_none()).collect();
    let inferred: Vec<&Value> = blocks.iter().filter(|b| is_inferred(b)).collect();
    let ([subject], [inferred]) = (subject.as_slice(), inferred.as_slice()) else {
        return Err(MantraError::Unsupported(
            "SegmentedIovOrderedTimeLaplace needs one subject-level block and one \
             inferred_occasion block (issue #293)"
                .into(),
        ));
    };
    if subject.get("covariance_cholesky").is_some() || inferred.get("covariance_cholesky").is_some()
    {
        return Err(MantraError::Unsupported(
            "SegmentedIovOrderedTimeLaplace reads blocks declared by covariance; this one is \
             declared by its factor (issue #293)"
                .into(),
        ));
    }
    let ids = |b: &Value| -> Vec<String> {
        b["effects"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|e| e.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    };
    let matrix = |b: &Value| -> Vec<Vec<f64>> {
        b["covariance"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .map(|r| {
                        r.as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_f64().unwrap())
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let subject_effects = ids(subject);
    let occasion_effects = ids(inferred);
    let pi = matrix(inferred);
    let omega = matrix(subject);
    let time_effects: Vec<String> = (1..=count).map(time_effect).collect();

    // The one subject-level block.
    let mut effects = subject_effects.clone();
    let mut structure: Vec<Vec<String>> =
        match subject.get("structure") {
            Some(s) if s["kind"] == "block_diagonal" => s["blocks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| {
                    b.as_array()
                        .unwrap()
                        .iter()
                        .map(|e| e.as_str().unwrap().to_string())
                        .collect()
                })
                .collect(),
            Some(_) => return Err(MantraError::Unsupported(
                "SegmentedIovOrderedTimeLaplace keeps a subject block's structure only where it \
                 is block diagonal (issue #293)"
                    .into(),
            )),
            None => vec![subject_effects.clone()],
        };
    let copies: Vec<Vec<String>> = (0..=count)
        .map(|c| occasion_effects.iter().map(|e| copy_id(e, c)).collect())
        .collect();
    for copy in &copies {
        effects.extend(copy.iter().cloned());
        structure.push(copy.clone());
    }
    for u in &time_effects {
        effects.push(u.clone());
        structure.push(vec![u.clone()]);
    }
    let n = effects.len();
    let mut covariance = vec![vec![0.0; n]; n];
    let place = |cov: &mut Vec<Vec<f64>>, at: usize, block: &[Vec<f64>]| {
        for (i, row) in block.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                cov[at + i][at + j] = *v;
            }
        }
    };
    place(&mut covariance, 0, &omega);
    let mut at = subject_effects.len();
    for _ in 0..=count {
        place(&mut covariance, at, &pi);
        at += occasion_effects.len();
    }
    for _ in 0..count {
        covariance[at][at] = 1.0;
        at += 1;
    }
    let mut same: Vec<Value> = subject
        .get("same")
        .and_then(|s| s.as_array().cloned())
        .unwrap_or_default();
    if count > 0 {
        same.push(json!({"source": copies[0], "replicas": copies[1..]}));
    }
    let block_id = subject["id"].clone();
    let mut new_block = json!({
        "id": block_id,
        "effects": effects,
        "covariance": covariance,
        "structure": {"kind": "block_diagonal", "blocks": structure},
    });
    if !same.is_empty() {
        new_block["same"] = json!(same);
    }
    value["random_effects"] = json!([new_block]);

    // Every read of an occasion effect: the copy in force at the record's time.
    let time = json!({"op": "time", "unit": {"symbol": time_unit}});
    let chain = |effect: &str| -> Value {
        let mut expression = json!({"op": "random_effect", "id": copy_id(effect, 0)});
        for k in 1..=count {
            expression = json!({"op": "select", "cmp": "ge", "lhs": time.clone(),
                                "rhs": {"op": "individual", "id": tau_id(k)},
                                "then": {"op": "random_effect", "id": copy_id(effect, k)},
                                "otherwise": expression});
        }
        expression
    };
    fn rewrite(node: &mut Value, occasion: &[String], chain: &dyn Fn(&str) -> Value) {
        match node {
            Value::Object(map) => {
                if map.get("op").and_then(|o| o.as_str()) == Some("random_effect") {
                    if let Some(id) = map.get("id").and_then(|i| i.as_str()) {
                        if occasion.iter().any(|e| e == id) {
                            *node = chain(id);
                            return;
                        }
                    }
                }
                for v in map.values_mut() {
                    rewrite(v, occasion, chain);
                }
            }
            Value::Array(items) => {
                for v in items {
                    rewrite(v, occasion, chain);
                }
            }
            _ => {}
        }
    }
    for key in [
        "individual_parameters",
        "components",
        "endpoints",
        "interface",
    ] {
        if let Some(node) = value.get_mut(key) {
            rewrite(node, &occasion_effects, &chain);
        }
    }

    // The cut times: the bijection onto the window's uniform order statistics.
    let unit = json!({"symbol": time_unit});
    let individual = |id: &str| json!({"op": "individual", "id": id});
    let covariate = |id: &str| json!({"op": "covariate", "id": id});
    let separation = json!({"op": "fixed", "id": MIN_SEPARATION});
    let mut definitions: Vec<Value> = Vec::new();
    if count > 0 {
        definitions.push(json!({"id": "SEGMENT_SPAN", "unit": unit, "expression": {
            "op": "subtract",
            "left": {"op": "subtract", "left": covariate(WINDOW_END), "right": covariate(WINDOW_START)},
            "right": {"op": "multiply", "args": [constant((count + 1) as f64), separation.clone()]}}}));
        for k in 1..=count {
            let v = json!({"op": "multiply", "args": [constant(0.5), {"op": "add", "args": [constant(1.0),
                {"op": "erf", "arg": {"op": "multiply", "args": [
                    {"op": "random_effect", "id": time_effect(k)}, constant(std::f64::consts::FRAC_1_SQRT_2)]}}]}]});
            let fraction = json!({"op": "subtract", "left": constant(1.0), "right": {"op": "pow",
                "base": {"op": "subtract", "left": constant(1.0), "right": v},
                "exponent": constant(1.0 / (count - k + 1) as f64)}});
            let y = if k == 1 {
                json!({"op": "multiply", "args": [individual("SEGMENT_SPAN"), fraction]})
            } else {
                let previous = individual(&format!("SEGMENT_Y_{}", k - 1));
                json!({"op": "add", "args": [previous.clone(), {"op": "multiply", "args": [
                    {"op": "subtract", "left": individual("SEGMENT_SPAN"), "right": previous}, fraction]}]})
            };
            definitions
                .push(json!({"id": format!("SEGMENT_Y_{k}"), "unit": unit, "expression": y}));
            definitions.push(
                json!({"id": tau_id(k), "unit": unit, "expression": {"op": "add", "args": [
                covariate(WINDOW_START),
                {"op": "multiply", "args": [constant(k as f64), separation.clone()]},
                individual(&format!("SEGMENT_Y_{k}"))]}}),
            );
        }
    }
    let parameters = value["individual_parameters"].as_array_mut().unwrap();
    for (i, d) in definitions.into_iter().enumerate() {
        parameters.insert(i, d);
    }
    value["parameters"].as_array_mut().unwrap().push(json!({
        "id": MIN_SEPARATION, "value": 0.0, "unit": unit, "domain": "real", "role": "structural"}));
    let model: ScientificModel = serde_json::from_value(value)
        .map_err(|e| MantraError::Validation(format!("the desugared count-{count} model: {e}")))?;
    let mut held = vec![json!({"kind": "parameter", "id": MIN_SEPARATION})];
    if count > 0 {
        held.push(
            json!({"kind": "random_effect_group", "block": block_id, "effects": time_effects}),
        );
    }
    let held: HeldParameterRequest = serde_json::from_value(json!({
        "schema_version": "mantra.held-parameter-request/v1alpha1", "held": held}))
    .map_err(|e| MantraError::Validation(format!("the held request: {e}")))?;
    Ok(OrderedTimeModel {
        count,
        model,
        held,
        occasion_effects,
        time_effects,
    })
}

/// The desugared model with the separation set, compiled, its held parameters applied.
pub fn compile_count(
    package: &ModelPackage,
    desugared: &OrderedTimeModel,
    min_separation: f64,
) -> Result<mantra_model::ExecutableModelPlan> {
    let mut model = desugared.model.clone();
    for p in &mut model.parameters {
        if p.id.0 == MIN_SEPARATION {
            p.value = min_separation;
        }
    }
    let mut package = package.clone();
    package.scientific_model = model;
    let plan = package.compile()?;
    let resolved =
        mantra_model::held::resolve_held_parameters(&package.scientific_model, &desugared.held)?;
    plan.with_held_parameters(&resolved)
}

/// Each subject's window `[a, b]`.
pub fn window(subject: &SubjectEvents, start: WindowStart) -> Result<(f64, f64)> {
    let a = match start {
        WindowStart::StateStart => subject.state_start(),
        WindowStart::FirstDose => subject
            .events
            .iter()
            .filter(|r| matches!(r.event, EventKind::Dose { .. }))
            .map(|r| r.time)
            .fold(f64::INFINITY, f64::min),
    };
    let b = subject
        .events
        .iter()
        .map(|r| r.time)
        .fold(f64::NEG_INFINITY, f64::max);
    if !a.is_finite() || !b.is_finite() || b <= a {
        return Err(MantraError::Validation(format!(
            "subject {} has no window: it starts at {a} and its last record is at {b}",
            subject.subject.0
        )));
    }
    Ok((a, b))
}

/// The population with each subject's window ends as declared covariates.
pub fn window_population(
    population: &SegmentedPopulation,
    start: WindowStart,
    time_unit: &str,
) -> Result<SegmentedPopulation> {
    let mut out = population.clone();
    for id in [WINDOW_START, WINDOW_END] {
        if out.declarations.covariates.iter().any(|c| c.id == id) {
            return Err(MantraError::Validation(format!(
                "the events already declare {id}, which Stage 3 writes (issue #293)"
            )));
        }
        out.declarations.covariates.push(CovariateDeclaration {
            id: id.into(),
            value: DeclaredValueType::Numeric {
                unit: time_unit.into(),
                lower: None,
                upper: None,
            },
            missingness: MissingnessDeclaration::Forbidden,
        });
    }
    for subject in &mut out.subjects {
        let (a, b) = window(subject, start)?;
        let row = subject
            .events
            .iter()
            .map(|r| r.source_row)
            .max()
            .unwrap_or(0)
            + 1;
        let at = subject.events.first().map_or(0.0, |r| r.time);
        for (offset, (id, value)) in [(WINDOW_START, a), (WINDOW_END, b)].into_iter().enumerate() {
            subject.events.insert(
                0,
                EventRecord {
                    record_values: Default::default(),
                    subject: subject.subject.clone(),
                    time: at,
                    order: Some(i32::MIN + offset as i32),
                    source_row: row + offset,
                    endpoint: None,
                    nominal_time: None,
                    event: EventKind::CovariateValue {
                        covariate: id.into(),
                        value: Some(SeriesValue::Number(value)),
                        missing: None,
                    },
                },
            );
        }
        subject.events.sort_by(mantra_data::execution_order);
    }
    Ok(out)
}

/// The latent `u` that puts the cuts at `taus` (ordered, inside the restricted window): the
/// bijection's inverse, used to seed mode searches.
pub fn u_for_times(taus: &[f64], a: f64, b: f64, delta: f64) -> Option<Vec<f64>> {
    let k = taus.len();
    let span = (b - a) - (k + 1) as f64 * delta;
    if span <= 0.0 {
        return None;
    }
    let mut previous = 0.0;
    let mut u = Vec::with_capacity(k);
    for (index, tau) in taus.iter().enumerate() {
        let y = tau - a - (index + 1) as f64 * delta;
        let ratio = (y - previous) / (span - previous);
        if !(0.0..1.0).contains(&ratio) {
            return None;
        }
        let m = (k - index) as f64;
        let v = 1.0 - mantra_types::math::powf(1.0 - ratio, m);
        u.push(crate::diagnostics::refined_standard_normal_quantile(
            v.clamp(1e-12, 1.0 - 1e-12),
        ));
        previous = y;
    }
    Some(u)
}

/// One seed's outcome for a subject: its Laplace term and cut times, or why it has none.
type SeedOutcome = std::result::Result<(f64, Vec<f64>), String>;

/// The report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderedTimeReport {
    pub schema_version: String,
    pub objective: String,
    /// Each count's marginal approximation: the Laplace term, or adaptive Gauss-Hermite over every
    /// latent effect (the cut times' `u` included) as its reference.
    pub approximation: mantra_model::MarginalApproximation,
    pub request: OrderedTimeRequest,
    pub max_breakpoints: usize,
    pub count_probabilities: Vec<f64>,
    pub mixture_objective: f64,
    pub subjects: Vec<OrderedTimeSubject>,
    pub failed_subjects: Vec<OrderedTimeFailure>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderedTimeFailure {
    pub subject: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderedTimeSubject {
    pub subject: String,
    pub window: [f64; 2],
    pub counts: Vec<OrderedTimeCount>,
    pub prior_by_count: Vec<f64>,
    pub posterior_by_count: Vec<f64>,
    pub mixture_nll: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderedTimeCount {
    pub count: usize,
    /// Whether the count fits the window (`L' > 0`).
    pub admissible: bool,
    /// The Laplace term at the best mode the seeds reached; `None` where none did.
    pub laplace_nll: Option<f64>,
    /// The cut times at that mode.
    pub cut_times: Vec<f64>,
    pub seeds: usize,
    /// Seeds whose search ended at a block with no Laplace term (no Cholesky factor of its
    /// conditional Hessian), or failed otherwise, each with its reason.
    pub failed_seeds: Vec<String>,
    /// Modes the seeds reached whose cut times differ from the best's by more than the
    /// separation threshold and whose Laplace term is within 2 of it: a timing posterior with more
    /// than one important mode, where the Laplace term around one is not qualified.
    pub separated_modes: usize,
    /// A cut time at the best mode within `1e-6` of a record's time: a mode at a kink of the
    /// likelihood in the cut times, where the curvature differs on each side and the Laplace term
    /// is not qualified (section 7).
    pub at_record: bool,
}

/// The Laplace terms of every count from seeded searches, combined by the prior over counts.
pub fn ordered_time_report(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    request: &OrderedTimeRequest,
    time_unit: &str,
    policy: &mantra_model::RuntimePolicy,
    approximation: mantra_model::MarginalApproximation,
) -> Result<OrderedTimeReport> {
    let block = package
        .scientific_model
        .random_effects
        .iter()
        .find_map(|b| match &b.level {
            mantra_model::RandomEffectLevel::InferredOccasion(p) => Some(p.clone()),
            _ => None,
        })
        .ok_or_else(|| {
            MantraError::Validation(
                "SegmentedIovOrderedTimeLaplace needs an inferred_occasion block (issue #293)"
                    .into(),
            )
        })?;
    let k_max = block.max_breakpoints as usize;
    let probabilities = block.count_law.probabilities().to_vec();
    let windowed = window_population(population, request.window_start, time_unit)?;
    let delta = request.min_separation;
    // Per count, every subject's best Laplace term over the seeds.
    let mut per_count: Vec<BTreeMap<String, OrderedTimeCount>> = Vec::new();
    for count in 0..=k_max {
        let desugared = desugar(&package.scientific_model, count, time_unit)?;
        let plan = compile_count(package, &desugared, delta)?;
        let q = plan.eta_dimension();
        let u_at = q - count;
        // The seeds: cut times at the midpoints of the window's record intervals, every ordered
        // choice of `count` of them that keeps the separation, at most 64.
        let mut seeds_by_subject: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
        let mut windows: BTreeMap<String, (f64, f64)> = BTreeMap::new();
        for subject in &windowed.subjects {
            let (a, b) = window(subject, request.window_start)?;
            windows.insert(subject.subject.0.clone(), (a, b));
            let mut times: Vec<f64> = subject.events.iter().map(|r| r.time).collect();
            times.sort_by(f64::total_cmp);
            times.dedup();
            let mids: Vec<f64> = times
                .windows(2)
                .map(|w| 0.5 * (w[0] + w[1]))
                .filter(|t| *t > a + delta && *t < b - delta)
                .collect();
            let mut seeds = Vec::new();
            if count == 0 {
                seeds.push(Vec::new());
            } else {
                choose(&mids, count, delta, &mut Vec::new(), &mut seeds);
            }
            seeds.truncate(64);
            seeds_by_subject.insert(
                subject.subject.0.clone(),
                seeds
                    .into_iter()
                    .filter_map(|t| u_for_times(&t, a, b, delta))
                    .collect(),
            );
        }
        let rounds = seeds_by_subject
            .values()
            .map(Vec::len)
            .max()
            .unwrap_or(0)
            .max(1);
        let mut results: BTreeMap<String, Vec<SeedOutcome>> = BTreeMap::new();
        for round in 0..rounds {
            let mut cache = crate::SubjectModeCache::new();
            let mut active = Vec::new();
            for subject in &windowed.subjects {
                let seeds = &seeds_by_subject[&subject.subject.0];
                if count > 0 && round >= seeds.len() {
                    continue;
                }
                let mut eta = vec![0.0; q];
                if count > 0 {
                    eta[u_at..].copy_from_slice(&seeds[round]);
                }
                cache.record(subject.subject.clone(), eta);
                active.push(subject.clone());
            }
            if active.is_empty() {
                continue;
            }
            let sub_population = SegmentedPopulation {
                total_records: active.iter().map(|s| s.events.len()).sum(),
                subjects: active,
                declarations: windowed.declarations.clone(),
            };
            let policy = mantra_model::RuntimePolicy {
                capture_subject_failures: true,
                ..policy.clone()
            };
            let evaluation = crate::evaluate_population_with_approximation(
                &plan,
                &sub_population,
                &policy,
                approximation,
                Some(&cache),
                None,
            )?;
            for s in &evaluation.subjects {
                let taus = cut_times(&s.eta[u_at..], windows[&s.subject.0], delta);
                results
                    .entry(s.subject.0.clone())
                    .or_default()
                    .push(Ok((s.laplace_nll, taus)));
            }
            for failure in &evaluation.failures {
                results
                    .entry(failure.subject.0.clone())
                    .or_default()
                    .push(Err(failure.message.clone()));
            }
        }
        let mut by_subject = BTreeMap::new();
        for subject in &windowed.subjects {
            let id = subject.subject.0.clone();
            let (a, b) = windows[&id];
            let admissible = count == 0 || (b - a) - (count + 1) as f64 * delta > 0.0;
            let tries = results.remove(&id).unwrap_or_default();
            let seeds = tries.len();
            let failed_seeds: Vec<String> = tries
                .iter()
                .filter_map(|r| r.as_ref().err().cloned())
                .collect();
            let found: Vec<(f64, Vec<f64>)> = tries.into_iter().filter_map(|r| r.ok()).collect();
            let best = found.iter().min_by(|x, y| x.0.total_cmp(&y.0)).cloned();
            let separated_modes = match &best {
                Some((value, taus)) => {
                    let mut distinct: Vec<&Vec<f64>> = Vec::new();
                    for (v, t) in &found {
                        let far = t.iter().zip(taus).any(|(x, y)| (x - y).abs() > 1.0);
                        if far
                            && v - value < 2.0
                            && !distinct
                                .iter()
                                .any(|d| d.iter().zip(t).all(|(x, y)| (x - y).abs() <= 1.0))
                        {
                            distinct.push(t);
                        }
                    }
                    distinct.len()
                }
                None => 0,
            };
            let record_times: Vec<f64> = subject.events.iter().map(|r| r.time).collect();
            let at_record = best.as_ref().is_some_and(|(_, taus)| {
                taus.iter().any(|t| {
                    record_times
                        .iter()
                        .any(|r| (t - r).abs() <= 1e-6 * r.abs().max(1.0))
                })
            });
            by_subject.insert(
                id,
                OrderedTimeCount {
                    count,
                    admissible: admissible && best.is_some(),
                    laplace_nll: best.as_ref().map(|b| b.0).filter(|_| admissible),
                    cut_times: best.map(|b| b.1).unwrap_or_default(),
                    seeds,
                    failed_seeds,
                    separated_modes,
                    at_record,
                },
            );
        }
        per_count.push(by_subject);
    }
    // The prior over counts, renormalized over the counts each subject admits, and the mixture.
    let mut subjects = Vec::new();
    let mut failed_subjects = Vec::new();
    let mut total = 0.0;
    for subject in &windowed.subjects {
        let id = subject.subject.0.clone();
        let counts: Vec<OrderedTimeCount> = per_count
            .iter_mut()
            .map(|m| m.remove(&id).unwrap())
            .collect();
        let mass: f64 = counts
            .iter()
            .filter(|c| c.laplace_nll.is_some())
            .map(|c| probabilities[c.count])
            .sum();
        if mass <= 0.0 {
            failed_subjects.push(OrderedTimeFailure {
                subject: id,
                reason: "no count with prior mass has a Laplace term".into(),
            });
            continue;
        }
        let prior: Vec<f64> = counts
            .iter()
            .map(|c| {
                if c.laplace_nll.is_some() {
                    probabilities[c.count] / mass
                } else {
                    0.0
                }
            })
            .collect();
        let logs: Vec<f64> = counts
            .iter()
            .zip(&prior)
            .map(|(c, p)| match c.laplace_nll {
                Some(nll) if *p > 0.0 => mantra_types::math::ln(*p) - nll,
                _ => f64::NEG_INFINITY,
            })
            .collect();
        let lse = mantra_types::math::log_sum_exp(&logs);
        let posterior = logs
            .iter()
            .map(|v| mantra_types::math::exp(v - lse))
            .collect();
        total -= lse;
        let (a, b) = window(subject, request.window_start)?;
        subjects.push(OrderedTimeSubject {
            subject: id,
            window: [a, b],
            counts,
            prior_by_count: prior,
            posterior_by_count: posterior,
            mixture_nll: -lse,
        });
    }
    Ok(OrderedTimeReport {
        schema_version: ORDERED_TIME_REPORT_SCHEMA.into(),
        objective: ORDERED_TIME_OBJECTIVE.into(),
        approximation,
        request: request.clone(),
        max_breakpoints: k_max,
        count_probabilities: probabilities,
        mixture_objective: total,
        subjects,
        failed_subjects,
    })
}

/// The cut times at latent `u`, by the bijection.
pub fn cut_times(u: &[f64], (a, b): (f64, f64), delta: f64) -> Vec<f64> {
    let k = u.len();
    let span = (b - a) - (k + 1) as f64 * delta;
    let mut previous = 0.0;
    let mut out = Vec::with_capacity(k);
    for (index, value) in u.iter().enumerate() {
        let v = 0.5 * (1.0 + mantra_model::special::erf(value * std::f64::consts::FRAC_1_SQRT_2));
        let fraction = 1.0 - mantra_types::math::powf(1.0 - v, 1.0 / (k - index) as f64);
        let y = previous + (span - previous) * fraction;
        out.push(a + (index + 1) as f64 * delta + y);
        previous = y;
    }
    out
}

fn choose(points: &[f64], k: usize, delta: f64, current: &mut Vec<f64>, out: &mut Vec<Vec<f64>>) {
    if current.len() == k {
        out.push(current.clone());
        return;
    }
    for (i, &p) in points.iter().enumerate() {
        if current
            .last()
            .is_some_and(|&last| p - last < delta.max(1e-9))
        {
            continue;
        }
        current.push(p);
        choose(&points[i + 1..], k, delta, current, out);
        current.pop();
    }
}
