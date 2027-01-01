//! Shared time-to-event validation machinery (issue #82, stage 4).
//!
//! Each scenario is a population with one event-time record per subject, evaluated at `t = 0` right
//! after an IV bolus so that the structural prediction `dose / V` is a constant the survival family
//! reads as its rate or scale. Event times are drawn by the production simulator (exact family
//! samplers, direction-aware administrative censoring); the checks compare
//!
//!   * the hazard `f/S` recovered from the production expressions with a closed-form hazard,
//!   * the model survival `exp(-(-ln S))` with the Kaplan–Meier estimate of the simulated data,
//!   * the observed censoring fraction with `S(c)`,
//!   * interval-censored contributions with `ln(S(l) - S(u))`,
//!   * parameter recovery through a production optimizer.
//!
//! Used by `tests/tte_validation.rs` (assertions) and `examples/tte_evidence.rs` (the README
//! tables and figures).

#![allow(dead_code)]
use mantra_types::math;

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{simulate_subject_stochastic, PredictionRecordState, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::distributions::build;
use mantra_model::{
    evaluate_likelihood_expression, load_model_package, CensoringLimits, DistributionFamily as F,
    ExecutableModelPlan, Expression, ParameterBinding, ParameterLink, RuntimePolicy,
};
use mantra_reference::likelihood::reference_normal_cdf;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const DOSE: f64 = 1.0;
pub const KM_SUBJECTS: usize = 4000;
pub const FIT_SUBJECTS: usize = 400;
pub const SHAPE_ID: &str = "SHAPE";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Constant,
    Increasing,
    Decreasing,
    Unimodal,
}

impl Shape {
    pub fn name(self) -> &'static str {
        match self {
            Shape::Constant => "constant",
            Shape::Increasing => "increasing",
            Shape::Decreasing => "decreasing",
            Shape::Unimodal => "rises then falls",
        }
    }
}

pub struct Scenario {
    pub label: &'static str,
    pub family: F,
    /// Every family parameter in canonical order with its true value.
    pub params: Vec<(&'static str, f64)>,
    /// The parameter the structural prediction `dose / V` drives (identity link).
    pub pred_param: &'static str,
    /// Perturbed start for the one estimated residual parameter (`None` for a one-parameter family).
    pub shape_start: Option<f64>,
    /// Administrative censoring time.
    pub censor: f64,
    pub shape: Shape,
}

impl Scenario {
    pub fn pred_value(&self) -> f64 {
        self.params
            .iter()
            .find(|(n, _)| *n == self.pred_param)
            .unwrap()
            .1
    }

    /// The estimated (residual) parameter `(family parameter, true value)`, if any.
    pub fn shape_param(&self) -> Option<(&'static str, f64)> {
        self.params
            .iter()
            .find(|(n, _)| *n != self.pred_param)
            .map(|(n, v)| (*n, *v))
    }

    pub fn true_volume(&self) -> f64 {
        DOSE / self.pred_value()
    }

    fn bindings(&self) -> BTreeMap<String, ParameterBinding> {
        self.params
            .iter()
            .map(|(name, _)| {
                let binding = if *name == self.pred_param {
                    ParameterBinding::Prediction {
                        link: ParameterLink::Identity,
                    }
                } else {
                    ParameterBinding::Residual {
                        id: SemanticId(SHAPE_ID.into()),
                    }
                };
                (name.to_string(), binding)
            })
            .collect()
    }

    fn parameters_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        for (name, _) in &self.params {
            map.insert(
                name.to_string(),
                if *name == self.pred_param {
                    json!({"prediction": {"link": "identity"}})
                } else {
                    json!({"residual": {"id": SHAPE_ID}})
                },
            );
        }
        Value::Object(map)
    }
}

pub fn scenarios() -> Vec<Scenario> {
    vec![
        Scenario {
            label: "exponential (constant hazard)",
            family: F::Exponential,
            params: vec![("beta", 0.25)],
            pred_param: "beta",
            shape_start: None,
            censor: 6.0,
            shape: Shape::Constant,
        },
        Scenario {
            label: "weibull (accelerated failure time, decreasing hazard)",
            family: F::Weibull,
            params: vec![("alpha", 0.75), ("sigma", 5.0)],
            pred_param: "sigma",
            shape_start: Some(1.6),
            censor: 8.0,
            shape: Shape::Decreasing,
        },
        Scenario {
            label: "weibull_ph (proportional hazards, increasing hazard)",
            family: F::WeibullPh,
            params: vec![("lambda", 0.06), ("k", 1.6)],
            pred_param: "lambda",
            shape_start: Some(0.9),
            censor: 8.0,
            shape: Shape::Increasing,
        },
        Scenario {
            label: "gompertz (exponentially growing hazard)",
            family: F::Gompertz,
            params: vec![("lambda", 0.08), ("gamma", 0.35)],
            pred_param: "lambda",
            shape_start: Some(0.7),
            censor: 6.0,
            shape: Shape::Increasing,
        },
        Scenario {
            label: "log_logistic (hazard rises then falls)",
            family: F::LogLogistic,
            params: vec![("alpha", 4.0), ("beta", 2.8)],
            pred_param: "alpha",
            shape_start: Some(1.6),
            censor: 7.0,
            shape: Shape::Unimodal,
        },
        Scenario {
            label: "lognormal (hazard rises then falls)",
            family: F::Lognormal,
            params: vec![("mu", 1.4), ("sigma", 0.8)],
            pred_param: "mu",
            shape_start: Some(1.5),
            censor: 9.0,
            shape: Shape::Unimodal,
        },
    ]
}

// ---- closed-form hazard (natural scale, independent of the production expressions) -----------

pub fn closed_form_hazard(s: &Scenario, t: f64) -> f64 {
    let p = |name: &str| s.params.iter().find(|(n, _)| *n == name).unwrap().1;
    match s.family {
        F::Exponential => p("beta"),
        F::Weibull => p("alpha") / p("sigma") * math::powf(t / p("sigma"), p("alpha") - 1.0),
        F::WeibullPh => p("lambda") * p("k") * math::powf(t, p("k") - 1.0),
        F::Gompertz => p("lambda") * math::exp(p("gamma") * t),
        F::LogLogistic => {
            let x = math::powf(t / p("alpha"), p("beta"));
            p("beta") / p("alpha") * math::powf(t / p("alpha"), p("beta") - 1.0) / (1.0 + x)
        }
        F::Lognormal => {
            let z = (math::ln(t) - p("mu")) / p("sigma");
            let pdf = math::exp(-0.5 * z * z) / (2.0 * std::f64::consts::PI).sqrt();
            pdf / (p("sigma") * t * reference_normal_cdf(-z))
        }
        other => panic!("no closed-form hazard for {}", other.name()),
    }
}

/// The hazard's shape over a series, classified from its numerical differences.
pub fn classify(hazard: &[f64]) -> Shape {
    let diffs: Vec<f64> = hazard.windows(2).map(|w| w[1] - w[0]).collect();
    let scale = hazard.iter().cloned().fold(0.0, f64::max);
    let flat = diffs.iter().all(|d| d.abs() < 1e-9 * scale.max(1.0));
    if flat {
        return Shape::Constant;
    }
    let up = diffs.iter().all(|d| *d >= -1e-12 * scale);
    let down = diffs.iter().all(|d| *d <= 1e-12 * scale);
    if up {
        Shape::Increasing
    } else if down {
        Shape::Decreasing
    } else {
        let peak = diffs.iter().position(|d| *d < 0.0).unwrap();
        if diffs[..peak].iter().all(|d| *d >= 0.0)
            && diffs[peak..].iter().all(|d| *d <= 1e-12 * scale)
        {
            Shape::Unimodal
        } else {
            panic!("hazard is neither monotone nor single-peaked");
        }
    }
}

// ---- production expressions --------------------------------------------------------------------

/// The production observed / right-censored / interval-censored expressions of a scenario, evaluated
/// at the true parameters.
pub struct Production {
    observed: Expression,
    right: Expression,
    interval: Expression,
    prediction: f64,
    parameters: BTreeMap<SemanticId, f64>,
}

impl Production {
    pub fn new(s: &Scenario) -> Self {
        let built = build(s.family, &s.bindings()).unwrap();
        let mut parameters = BTreeMap::new();
        if let Some((_, value)) = s.shape_param() {
            parameters.insert(SemanticId(SHAPE_ID.into()), value);
        }
        Self {
            observed: built.observed_nll,
            right: built.right_censored_nll.expect("right-censored branch"),
            interval: built
                .interval_censored_nll
                .expect("interval-censored branch"),
            prediction: s.pred_value(),
            parameters,
        }
    }

    fn eval(
        &self,
        expression: &Expression,
        observation: Option<f64>,
        limits: CensoringLimits,
    ) -> f64 {
        evaluate_likelihood_expression(
            expression,
            &BTreeMap::new(),
            &self.parameters,
            self.prediction,
            observation,
            limits,
        )
        .unwrap()
    }

    /// `ln h(t) = ln f(t) - ln S(t)`, from the observed and the right-censored contributions.
    pub fn log_hazard(&self, t: f64) -> f64 {
        -self.eval(&self.observed, Some(t), CensoringLimits::NONE)
            + self.eval(&self.right, None, CensoringLimits::new(None, Some(t)))
    }

    pub fn hazard(&self, t: f64) -> f64 {
        math::exp(self.log_hazard(t))
    }

    /// `S(t) = P(Y > t)`.
    pub fn survival(&self, t: f64) -> f64 {
        math::exp(-self.eval(&self.right, None, CensoringLimits::new(None, Some(t))))
    }

    /// `-ln P(lower < Y < upper)`.
    pub fn interval_nll(&self, lower: f64, upper: f64) -> f64 {
        self.eval(
            &self.interval,
            None,
            CensoringLimits::new(Some(lower), Some(upper)),
        )
    }
}

// ---- the model and simulated data ----------------------------------------------------------------

fn model_document(s: &Scenario, volume: f64, shape: Option<f64>) -> Value {
    let mut parameters = vec![
        json!({"id": "CL", "value": 1.0, "unit": {"symbol": "L/h"},
               "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": volume, "unit": {"symbol": "L"},
               "domain": "positive", "role": "structural"}),
    ];
    if let Some(value) = shape {
        parameters.push(
            json!({"id": SHAPE_ID, "value": value, "unit": {"symbol": "1"},
                               "domain": "positive", "role": "residual"}),
        );
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": format!("tte-{}", s.family.name()),
            "parameters": parameters,
            // The executable subset needs one subject-level random-effect block. It sits on the
            // clearance, which cannot affect a prediction at t = 0, so the event-time model has no
            // between-subject variability (the simulator also draws no random effects).
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{
                "kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"
            }],
            "endpoints": [{
                "id": "T", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "distribution", "family": s.family.name(),
                               "parameters": s.parameters_json()}
            }]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compile(document: Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub fn true_plan(s: &Scenario) -> ExecutableModelPlan {
    compile(model_document(
        s,
        s.true_volume(),
        s.shape_param().map(|(_, v)| v),
    ))
}

pub fn start_plan(s: &Scenario) -> ExecutableModelPlan {
    compile(model_document(s, s.true_volume() * 1.5, s.shape_start))
}

fn record(subject: &str, row: usize, order: i32, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.into()),
        time: 0.0,
        order: Some(order),
        source_row: row,
        event,
    }
}

fn bolus() -> EventKind {
    EventKind::Dose {
        administration: DoseAdministration::Iv,
        amount: Some(DOSE),
        rate: None,
        duration: None,
        lag: None,
        bioavailability: None,
        tags: Default::default(),
    }
}

/// One simulated event-time dataset: for each subject the latent event time, and the record the
/// simulator returned (observed at the draw, or right-censored at the administrative limit).
pub struct Draws {
    pub latent: Vec<f64>,
    pub censored: Vec<bool>,
    pub censor: f64,
}

impl Draws {
    /// `(time, event)` after administrative censoring, as the simulator recorded it.
    pub fn observed(&self) -> (Vec<f64>, Vec<bool>) {
        let time = self
            .latent
            .iter()
            .zip(&self.censored)
            .map(|(t, c)| if *c { self.censor } else { *t })
            .collect();
        (time, self.censored.iter().map(|c| !c).collect())
    }

    /// The dataset a simulator with the censoring direction inverted would have produced: a draw
    /// *below* the limit is censored (at the limit), one above it is an event at the draw.
    pub fn inverted(&self) -> (Vec<f64>, Vec<bool>) {
        let time = self
            .latent
            .iter()
            .map(|t| if *t < self.censor { self.censor } else { *t })
            .collect();
        (
            time,
            self.latent.iter().map(|t| *t >= self.censor).collect(),
        )
    }
}

fn template(subjects: usize, censor: f64) -> SegmentedPopulation {
    let mut records = Vec::new();
    for s in 0..subjects {
        let subject = format!("S{s:05}");
        records.push(record(&subject, 0, 0, bolus()));
        records.push(record(&subject, 1, 1, EventKind::right_censored(censor)));
    }
    compile_events(&records).unwrap()
}

/// Simulates `subjects` event times through the production simulator at the true parameters.
pub fn simulate(s: &Scenario, subjects: usize, seed: u64) -> Draws {
    let truth = true_plan(s);
    let population = template(subjects, s.censor);
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: 1,
        with_random_effects: false,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: Default::default(),
    };
    let mut latent = Vec::with_capacity(subjects);
    let mut censored = Vec::with_capacity(subjects);
    for subject in &population.subjects {
        let records = simulate_subject_stochastic(&truth, subject, 0, &config).unwrap();
        let record = records.last().unwrap();
        latent.push(record.simulated_observation.unwrap());
        censored.push(record.record_state == PredictionRecordState::Censored);
    }
    Draws {
        latent,
        censored,
        censor: s.censor,
    }
}

/// The fit dataset: observed events at their times, censored subjects right-censored at the limit.
pub fn fit_population(s: &Scenario, draws: &Draws) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (i, (latent, censored)) in draws.latent.iter().zip(&draws.censored).enumerate() {
        let subject = format!("S{i:05}");
        records.push(record(&subject, 0, 0, bolus()));
        let event = if *censored {
            EventKind::right_censored(s.censor)
        } else {
            EventKind::Observation { value: *latent }
        };
        records.push(record(&subject, 1, 1, event));
    }
    compile_events(&records).unwrap()
}

// ---- Kaplan–Meier ----------------------------------------------------------------------------------

pub struct KmStep {
    pub time: f64,
    pub before: f64,
    pub after: f64,
}

/// The product-limit estimate, one step per distinct event time.
pub fn kaplan_meier(time: &[f64], event: &[bool]) -> Vec<KmStep> {
    let mut order: Vec<usize> = (0..time.len()).collect();
    order.sort_by(|&a, &b| time[a].partial_cmp(&time[b]).unwrap());
    let mut at_risk = time.len() as f64;
    let mut survival = 1.0;
    let mut steps = Vec::new();
    let mut i = 0;
    while i < order.len() {
        let t = time[order[i]];
        let mut events = 0.0;
        let mut leaving = 0.0;
        while i < order.len() && time[order[i]] == t {
            events += f64::from(event[order[i]]);
            leaving += 1.0;
            i += 1;
        }
        if events > 0.0 {
            let before = survival;
            survival *= 1.0 - events / at_risk;
            steps.push(KmStep {
                time: t,
                before,
                after: survival,
            });
        }
        at_risk -= leaving;
    }
    steps
}

/// The largest distance between the Kaplan–Meier curve and `survival`, over both sides of every step.
pub fn sup_gap(steps: &[KmStep], survival: &dyn Fn(f64) -> f64) -> f64 {
    steps
        .iter()
        .map(|s| {
            let model = survival(s.time);
            (s.before - model).abs().max((s.after - model).abs())
        })
        .fold(0.0, f64::max)
}

/// The two-sided Dvoretzky–Kiefer–Wolfowitz bound at confidence `1 - alpha` for `n` subjects; the
/// KM-vs-model gap of a correct simulator stays below it, and a wrong censoring direction exceeds it.
pub fn dkw_bound(n: usize, alpha: f64) -> f64 {
    (math::ln(2.0 / alpha) / (2.0 * n as f64)).sqrt()
}

// ---- recovery ----------------------------------------------------------------------------------------

pub struct Recovery {
    /// The recovered prediction-bound parameter, `dose / V`.
    pub pred_estimate: f64,
    pub shape_estimate: Option<f64>,
    pub converged: bool,
    pub final_gradient_norm: f64,
}

pub fn recover(s: &Scenario, seed: u64) -> Recovery {
    recover_with(s, seed, OptimizerKind::Rtr)
}

pub fn recover_with(s: &Scenario, seed: u64, optimizer: OptimizerKind) -> Recovery {
    let draws = simulate(s, FIT_SUBJECTS, seed);
    let population = fit_population(s, &draws);
    let config = FitConfig {
        max_iterations: 150,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        optimizer,
        &start_plan(s),
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let fitted = fit.model.compile().expect("the fitted model recompiles");
    let volume = fitted
        .fixed_parameter_values()
        .into_iter()
        .find(|(name, _)| name == "V")
        .map(|(_, value)| value)
        .unwrap();
    Recovery {
        pred_estimate: DOSE / volume,
        shape_estimate: fitted
            .residual_parameter_values()
            .into_iter()
            .find(|(name, _)| name == SHAPE_ID)
            .map(|(_, value)| value),
        converged: fit.converged,
        final_gradient_norm: fit.iterations.last().map_or(f64::NAN, |i| i.gradient_norm),
    }
}
