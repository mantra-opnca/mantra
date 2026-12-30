//! Shared MBMA generator, oracles and model builders (issue #206).
//!
//! Used by `tests/mbma_recovery.rs` and by `examples/mbma_evidence.rs`, so the committed evidence
//! and the every-commit test exercise identical code rather than two drifting copies.
//!
//! The generator is deliberately **not** production simulation. It draws each timepoint's underlying
//! sample itself, censors at the reporting threshold and summarizes what survives — the study's own
//! reporting step, with its own RNG — so the data owe nothing to the likelihood being fitted.

#![allow(dead_code)]
use mantra_types::math;

use mantra_data::{compile_event_document, CanonicalEventDocument, DeclaredValueType, EventRecord};
use mantra_data::{
    DoseAdministration, EventKind, MissingnessDeclaration, SegmentedPopulation,
    SummaryStatisticDeclaration, SummaryStatisticValue, EVENTS_SCHEMA,
};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Truth. `CL`/`V` set the profile; `SIGMA_ADD` is the per-observation SD of the underlying sample,
/// which is what the composites have to recover from summaries of it.
pub const TRUE_CL: f64 = 4.0;
pub const TRUE_V: f64 = 20.0;
pub const TRUE_SIGMA: f64 = 0.45;
/// The reporting threshold. Chosen so a substantial minority of the underlying sample falls below it
/// at the later timepoints — if nothing were censored the truncation correction would be untested.
pub const THRESHOLD: f64 = 1.1;
pub const SUBJECTS: usize = 60;
pub const TIMES: [f64; 5] = [1.0, 2.0, 4.0, 6.0, 9.0];
/// Underlying sample size per reported record, cycled; MBMA data never has a constant `n`.
pub const SAMPLE_SIZES: [f64; 5] = [18.0, 40.0, 12.0, 60.0, 25.0];
/// Sample sizes small enough that `mbma_truncated_summary`'s central-limit statement about the
/// reported mean is at its worst: after censoring, several records retain only one or two
/// observations, where the approximation error grid (stage 6) is largest.
pub const SMALL_SAMPLE_SIZES: [f64; 5] = [4.0, 6.0, 3.0, 8.0, 5.0];

/// A plain xorshift + Box-Muller, so the generated data owe nothing to the production RNG.
pub struct Rng(pub u64);

impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

/// One subject's IV-bolus concentration at `time` under its own cleared volume.
pub fn concentration(time: f64, cl: f64, v: f64, dose: f64) -> f64 {
    dose / v * math::exp(-cl / v * time)
}

/// What a study reports about one timepoint's sample, having drawn and censored it.
pub struct Reported {
    /// The mean of the retained observations; `None` when every one was censored.
    pub mean: Option<f64>,
    /// The SD of the retained observations, where at least two survived.
    pub sd: Option<f64>,
    pub n: f64,
    pub censored: f64,
    /// The empirical quartiles of the *whole* sample, for the order-statistic composite.
    pub quartiles: (f64, f64, f64),
}

/// Draws `n` observations around `mu`, censors them at `THRESHOLD`, and summarizes — the study's
/// own reporting step, written here rather than taken from the engine.
pub fn draw_and_summarize(mu: f64, n: f64, sigma: f64, rng: &mut Rng, censor: bool) -> Reported {
    let mut sample: Vec<f64> = (0..n as usize).map(|_| mu + sigma * rng.normal()).collect();
    sample.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let quantile = |p: f64| {
        // The order statistic at rank `p*(n+1)`, linearly interpolated — the convention
        // `mbma_order_statistic_summary` assumes, and what a study computing quartiles does.
        let rank = p * (n + 1.0);
        let lower = (rank.floor() as usize).clamp(1, sample.len());
        let upper = (rank.ceil() as usize).clamp(1, sample.len());
        let weight = rank - rank.floor();
        sample[lower - 1] * (1.0 - weight) + sample[upper - 1] * weight
    };
    let quartiles = (quantile(0.25), quantile(0.5), quantile(0.75));
    let retained: Vec<f64> = if censor {
        sample.iter().copied().filter(|v| *v >= THRESHOLD).collect()
    } else {
        sample.clone()
    };
    let censored = n - retained.len() as f64;
    let mean = (!retained.is_empty()).then(|| retained.iter().sum::<f64>() / retained.len() as f64);
    let sd = match (retained.len(), mean) {
        (count, Some(mean)) if count >= 2 => Some(
            (retained.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1) as f64).sqrt(),
        ),
        _ => None,
    };
    Reported {
        mean,
        sd,
        n,
        censored,
        quartiles,
    }
}

pub fn declaration(id: &str, lower: Option<f64>) -> SummaryStatisticDeclaration {
    SummaryStatisticDeclaration {
        id: id.to_owned(),
        value: DeclaredValueType::Numeric {
            unit: "1".to_owned(),
            lower,
            upper: None,
        },
        missingness: MissingnessDeclaration::Forbidden,
    }
}

pub fn record(subject: &str, row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.to_owned()),
        time,
        order: if matches!(event, EventKind::Dose { .. }) {
            Some(0)
        } else {
            None
        },
        source_row: row,
        event,
    }
}

pub fn dose(subject: &str, row: usize, amount: f64) -> EventRecord {
    record(
        subject,
        row,
        0.0,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

pub fn aggregate(
    subject: &str,
    row: usize,
    time: f64,
    value: Option<f64>,
    statistics: Vec<(&str, f64)>,
) -> EventRecord {
    record(
        subject,
        row,
        time,
        EventKind::AggregateObservation {
            value,
            direction: Default::default(),
            lloq: value.is_none().then_some(THRESHOLD),
            uloq: None,
            statistics: statistics
                .into_iter()
                .map(|(id, v)| (id.to_owned(), SummaryStatisticValue::Number(v)))
                .collect(),
        },
    )
}

/// Which summaries a generated cohort reports.
#[derive(Clone, Copy, PartialEq)]
pub enum Shape {
    /// Mean, `n` and the censored count, censored at `THRESHOLD`.
    TruncatedMean,
    /// The same, over `SMALL_SAMPLE_SIZES`: the central-limit statement's worst case.
    SmallTruncatedMean,
    /// Median and interquartile bounds of the whole (uncensored) sample.
    Quartiles,
}

impl Shape {
    /// Whether the underlying sample is censored at `THRESHOLD` before being summarized.
    fn censors(self) -> bool {
        !matches!(self, Shape::Quartiles)
    }

    fn sample_sizes(self) -> &'static [f64; 5] {
        match self {
            Shape::SmallTruncatedMean => &SMALL_SAMPLE_SIZES,
            _ => &SAMPLE_SIZES,
        }
    }
}

/// A cohort: each subject gets its own `(CL, V)` from a lognormal IIV draw, and each timepoint's
/// reported summary comes from an independently drawn underlying sample.
pub fn cohort(shape: Shape, seed: u64) -> SegmentedPopulation {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut records = Vec::new();
    for index in 0..SUBJECTS {
        let subject = format!("S{index:03}");
        let cl = TRUE_CL * math::exp(0.3 * rng.normal());
        let mut row = 0;
        records.push(dose(&subject, row, 100.0));
        for (slot, &time) in TIMES.iter().enumerate() {
            row += 1;
            let sizes = shape.sample_sizes();
            let n = sizes[slot % sizes.len()];
            let mu = concentration(time, cl, TRUE_V, 100.0);
            let reported = draw_and_summarize(mu, n, TRUE_SIGMA, &mut rng, shape.censors());
            match shape {
                Shape::TruncatedMean | Shape::SmallTruncatedMean => records.push(aggregate(
                    &subject,
                    row,
                    time,
                    reported.mean,
                    vec![
                        ("n", reported.n),
                        ("n_censored", reported.censored),
                        ("lloq", THRESHOLD),
                    ],
                )),
                Shape::Quartiles => {
                    let (q1, median, q3) = reported.quartiles;
                    records.push(aggregate(
                        &subject,
                        row,
                        time,
                        Some(median),
                        vec![("n", reported.n), ("q1", q1), ("q3", q3)],
                    ));
                }
            }
            // `sd` is declared for every cohort so one events document serves both shapes; it is
            // only read by the two-record model below.
            if let Some(EventKind::AggregateObservation { statistics, .. }) =
                records.last_mut().map(|r| &mut r.event)
            {
                statistics.insert(
                    "sd".to_owned(),
                    SummaryStatisticValue::Number(reported.sd.unwrap_or(TRUE_SIGMA)),
                );
            }
        }
    }
    let declarations = match shape {
        Shape::TruncatedMean | Shape::SmallTruncatedMean => vec![
            declaration("n", Some(1.0)),
            declaration("n_censored", Some(0.0)),
            declaration("lloq", None),
            declaration("sd", Some(0.0)),
        ],
        Shape::Quartiles => vec![
            declaration("n", Some(1.0)),
            declaration("q1", None),
            declaration("q3", None),
            declaration("sd", Some(0.0)),
        ],
    };
    let document = CanonicalEventDocument {
        record_values: Default::default(),
        unit_definitions: None,
        resets: None,
        model_infusions: Vec::new(),
        timeline: None,
        measured_covariates: Vec::new(),
        schema_version: EVENTS_SCHEMA.to_owned(),
        units: None,
        series: Vec::new(),
        dose_tags: Vec::new(),
        covariates: Vec::new(),
        summary_statistics: declarations,
        records,
    };
    compile_event_document(&document).unwrap()
}

/// A start plan perturbed off the truth on every parameter the fit has to move.
pub fn start_plan(likelihood: Value, sigma_start: f64) -> ExecutableModelPlan {
    plan_at(likelihood, TRUE_CL * 1.6, TRUE_V * 0.8, sigma_start)
}

/// A plan at the given parameter values — `start_plan` for a perturbed fit, `truth_plan` for
/// probing densities and moments at the truth.
pub fn plan_at(likelihood: Value, cl: f64, v: f64, sigma: f64) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "mbma-recovery",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": sigma, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "conc", "component": "PK", "prediction": "central_concentration",
                 "likelihood": likelihood}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

pub fn truncated_likelihood() -> Value {
    json!({
        "kind": "mbma_truncated_summary",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "sample_size": "n",
        "censoring": {"count": "n_censored", "threshold": "lloq"}
    })
}

/// The naive alternative: the reported mean scored as `N(pred, sigma^2/n)`, ignoring that part of
/// each sample was censored.
pub fn naive_likelihood() -> Value {
    json!({
        "kind": "sample_size_scaled",
        "n": {"kind": "event", "statistic": "n"},
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}
    })
}

/// A median-only order-statistic likelihood, for probing the single order statistic's density and
/// its normalization. The three-quantile form is a *joint* density, so integrating it over the
/// median alone with the quartiles pinned would not integrate to one.
pub fn median_only_likelihood() -> Value {
    json!({
        "kind": "mbma_order_statistic_summary",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "sample_size": "n",
        "quantiles": [{"probability": 0.5}]
    })
}

pub fn order_statistic_likelihood() -> Value {
    json!({
        "kind": "mbma_order_statistic_summary",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "sample_size": "n",
        "quantiles": [
            {"probability": 0.25, "statistic": "q1"},
            {"probability": 0.5},
            {"probability": 0.75, "statistic": "q3"}
        ]
    })
}

pub struct Fitted {
    pub sigma: f64,
    pub cl: f64,
    pub converged: bool,
    pub gradient_norm: f64,
}

pub fn fit(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> Fitted {
    let config = FitConfig {
        max_iterations: 150,
        ..FitConfig::default()
    };
    let result = fit_with_optimizer(
        OptimizerKind::Rtr,
        plan,
        population,
        &RuntimePolicy::default(),
        &config,
    )
    .expect("the fit runs");
    let fitted = result.model.compile().expect("the fitted model recompiles");
    let residuals: BTreeMap<String, f64> = fitted.residual_parameter_values().into_iter().collect();
    let fixed: BTreeMap<String, f64> = fitted.fixed_parameter_values().into_iter().collect();
    Fitted {
        sigma: residuals["SIGMA_ADD"],
        cl: fixed["CL"],
        converged: result.converged,
        gradient_norm: result
            .iterations
            .last()
            .map_or(f64::NAN, |iteration| iteration.gradient_norm),
    }
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

// ---- independent oracles, for the committed evidence ----------------------------------------

pub fn phi(x: f64) -> f64 {
    math::exp(-0.5 * x * x) / (2.0 * std::f64::consts::PI).sqrt()
}

/// `Phi(x)` by composite-Simpson integration of `phi` over the small tail. An erf approximation is
/// not accurate enough once a density multiplies `ln Phi` by `n`.
pub fn big_phi(x: f64) -> f64 {
    let tail = |from: f64| {
        let steps = 100_000;
        let h = 16.0 / steps as f64;
        let mut total = 0.0;
        for step in 0..=steps {
            let w = if step == 0 || step == steps {
                1.0
            } else if step % 2 == 1 {
                4.0
            } else {
                2.0
            };
            total += w * phi(from + h * step as f64);
        }
        total * h / 3.0
    };
    if x <= 0.0 {
        tail(-x)
    } else {
        1.0 - tail(x)
    }
}

/// The mean and variance of `N(mu, sigma^2)` truncated to `(c, inf)`, by **direct integration** of
/// the truncated density — deliberately not the inverse-Mills closed form the production
/// expressions are built from, so agreement is evidence about the formula rather than a restatement.
pub fn truncated_moments(mu: f64, sigma: f64, c: f64) -> (f64, f64) {
    let lower = c.max(mu - 12.0 * sigma);
    let upper = mu + 14.0 * sigma;
    let steps = 200_000;
    let h = (upper - lower) / steps as f64;
    let (mut mass, mut first, mut second) = (0.0, 0.0, 0.0);
    for step in 0..=steps {
        let x = lower + h * step as f64;
        let w = if step == 0 || step == steps {
            1.0
        } else if step % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let density = phi((x - mu) / sigma) / sigma;
        mass += w * density;
        first += w * x * density;
        second += w * x * x * density;
    }
    let mean = first / mass;
    (mean, second / mass - mean * mean)
}

pub fn ln_factorial(k: u64) -> f64 {
    (1..=k).map(|i| math::ln(i as f64)).sum()
}

/// The **discrete** density of the `r`-th order statistic of `n` i.i.d. `N(mu, sigma^2)` draws, from
/// explicit factorials.
pub fn discrete_order_statistic_density(x: f64, mu: f64, sigma: f64, n: u64, r: u64) -> f64 {
    let z = (x - mu) / sigma;
    let f = big_phi(z);
    let ln_c = ln_factorial(n) - ln_factorial(r - 1) - ln_factorial(n - r);
    math::exp(
        ln_c + (r - 1) as f64 * math::ln(f)
            + (n - r) as f64 * math::ln(1.0 - f)
            + math::ln(phi(z) / sigma),
    )
}

/// A one-record population reporting a median alone, for probing the order-statistic density.
pub fn median_record_population(n: f64, median: f64) -> SegmentedPopulation {
    let document = CanonicalEventDocument {
        record_values: Default::default(),
        unit_definitions: None,
        resets: None,
        model_infusions: Vec::new(),
        timeline: None,
        measured_covariates: Vec::new(),
        schema_version: EVENTS_SCHEMA.to_owned(),
        units: None,
        series: Vec::new(),
        dose_tags: Vec::new(),
        covariates: Vec::new(),
        summary_statistics: vec![
            declaration("n", Some(1.0)),
            declaration("q1", None),
            declaration("q3", None),
        ],
        records: vec![
            dose("probe", 0, 100.0),
            aggregate(
                "probe",
                1,
                2.0,
                Some(median),
                vec![("n", n), ("q1", median - 1.0), ("q3", median + 1.0)],
            ),
        ],
    };
    compile_event_document(&document).unwrap()
}

/// A one-record population reporting a mean with a declared censored count and threshold.
pub fn truncated_record_population(
    n: f64,
    censored: f64,
    threshold: f64,
    mean: f64,
) -> SegmentedPopulation {
    let document = CanonicalEventDocument {
        record_values: Default::default(),
        unit_definitions: None,
        resets: None,
        model_infusions: Vec::new(),
        timeline: None,
        measured_covariates: Vec::new(),
        schema_version: EVENTS_SCHEMA.to_owned(),
        units: None,
        series: Vec::new(),
        dose_tags: Vec::new(),
        covariates: Vec::new(),
        summary_statistics: vec![
            declaration("n", Some(1.0)),
            declaration("n_censored", Some(0.0)),
            declaration("lloq", None),
        ],
        records: vec![
            dose("probe", 0, 100.0),
            aggregate(
                "probe",
                1,
                2.0,
                Some(mean),
                vec![("n", n), ("n_censored", censored), ("lloq", threshold)],
            ),
        ],
    };
    compile_event_document(&document).unwrap()
}

/// A plan at the *true* parameters, for probing densities and moments rather than fitting.
pub fn truth_plan(likelihood: Value) -> ExecutableModelPlan {
    plan_at(likelihood, TRUE_CL, TRUE_V, TRUE_SIGMA)
}
