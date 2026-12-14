//! The runner of issue #53's study (`validation/laplace_information/`): at the truth and at each
//! `LaplaceContinuous` fit of simulated data sets, the production Laplace information beside the
//! exact marginal's, by `mantra-reference`'s quadrature or importance sampling.
//!
//! `cargo run --release -p mantra-fit --example laplace_information -- <cells.json> <out.json>
//! [--threads N]` writes matrices and gradients; every verdict is the Python script's
//! (`validation/scripts/laplace_information_evidence.py`), from its own linear algebra. A cell
//! holds:
//!
//! - **replicates**: a data set, its fit, and at the fitted point and the truth the production
//!   gradient and exact observed Hessian of the Laplace objective, the Hessian of its
//!   conditional term alone (the negative control), the metric the fitter steps in, and the
//!   oracle's loglikelihood, score and observed information twice: at `N` and `2N` nodes, or
//!   under two keys;
//! - **expected**: at the truth, over subjects simulated once for both sides, each side's mean
//!   score and score outer product, by batch.
//!
//! The four models are closed forms written twice: as packages for production and, for the
//! oracle, in second-order jets of the closures' own coordinates. The oracle integrates over the
//! individual parameters, so its data are the records as they were simulated and the parameters
//! enter through the prior and the residual law.

#![allow(clippy::needless_range_loop)]

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::geometric_uncertainty_occasion::{
    OccasionExperimentalMetricKind, OccasionMetricField,
};
use mantra_fit::{fit_any, FitConfig, LatentStructureSettings, OptimizerKind};
use mantra_geometry::laplace_adequacy::analyze_laplace_adequacy;
use mantra_geometry::laplace_information::analyze_laplace_information;
use mantra_information::{
    occasion_theta_coordinates, population_conditional_nll_implicit_function_theorem_closure,
    population_laplace_nll_implicit_function_theorem_closure,
    population_occasion_laplace_nll_closure, LogdetGradientCandidate, OccasionClosureSettings,
};
use mantra_model::{load_model_package, AgqSpec, ExecutableModelPlan, GridFactor, RuntimePolicy};
use mantra_reference::frem_geometry::{jet_gaussian_loglik, jet_normal_loglik_sd, Jet2};
use mantra_reference::marginal_information::{
    jet_left_censored_normal_loglik, keyed_uniform, reference_importance_marginal,
    reference_quadrature_marginal,
};
use mantra_types::{math, SemanticId, SubjectId};
use serde::Deserialize;
use serde_json::{json, Value};

type Matrix = Vec<Vec<f64>>;
const DOSE: f64 = 100.0;
/// Time between an occasion's dose and the next.
const OCCASION: f64 = 24.0;

#[derive(Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
enum Family {
    /// `Central = D + (R + eta) t`, additive error: the Laplace term is exact.
    Linear,
    /// Bolus, one compartment, effects on `ln CL` and, where the cell has two, `ln V`.
    Pk,
    /// The parent's whole loss is the metabolite's input; effects on both rates, and the parent's
    /// is in both endpoints.
    ParentMetabolite,
    /// Bolus at each occasion, `ln CL` with a subject and an occasion effect, `V` shared.
    Iov,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    id: String,
    family: Family,
    seed: u64,
    subjects: usize,
    replicates: usize,
    expected_subjects: usize,
    expected_batches: usize,
    /// Structural values in the model's order.
    fixed: Vec<f64>,
    /// Residual SDs, one per endpoint.
    sigma: Vec<f64>,
    /// The lower factor of the subject effects' covariance, by rows.
    omega_factor: Matrix,
    /// The occasion effect's SD.
    #[serde(default)]
    occasion_sd: f64,
    #[serde(default = "one")]
    occasions: usize,
    /// Record times; subject `i` takes row `i mod len`. An occasion repeats them.
    schedule: Vec<Vec<f64>>,
    #[serde(default)]
    lloq: Option<f64>,
    /// Multipliers of every structural value and SD at the fit's start.
    start_factor: f64,
    oracle: Oracle,
}

fn one() -> usize {
    1
}

#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Oracle {
    Quadrature { nodes: usize },
    Importance { draws: usize, expected_draws: usize },
}

#[derive(Clone, Copy)]
struct Record {
    occasion: usize,
    time: f64,
    endpoint: usize,
    value: Option<f64>,
}

type Subject = Vec<Record>;

impl Cell {
    fn effects(&self) -> usize {
        self.omega_factor.len()
    }
    fn latent(&self) -> usize {
        self.effects()
            + if self.family == Family::Iov {
                self.occasions
            } else {
                0
            }
    }
    /// The true point in the closures' order: structural, residual, Omega's factor, Pi's.
    fn truth(&self) -> Vec<f64> {
        let mut at: Vec<f64> = match self.family {
            Family::Linear => self.fixed.clone(),
            _ => self.fixed.iter().map(|v| math::ln(*v)).collect(),
        };
        at.extend(self.sigma.iter().map(|s| math::ln(*s)));
        for (i, row) in self.omega_factor.iter().enumerate() {
            at.extend((0..=i).map(|j| if i == j { math::ln(row[j]) } else { row[j] }));
        }
        if self.family == Family::Iov {
            at.push(math::ln(self.occasion_sd));
        }
        at
    }

    /// The package with every structural value and SD multiplied by `factor`.
    fn plan(&self, factor: f64) -> ExecutableModelPlan {
        let unit = |u: &str| json!({"symbol": u});
        let fixed = |id: &str| json!({"op": "fixed", "id": id});
        let effect = |id: &str| json!({"op": "random_effect", "id": id});
        let lognormal = |id: &str, parameter: &str, u: &str, effects: &[&str]| {
            let sum = match effects {
                [only] => effect(only),
                _ => {
                    json!({"op": "add", "args": effects.iter().map(|e| effect(e)).collect::<Vec<_>>()})
                }
            };
            json!({"id": id, "unit": unit(u), "expression": {"op": "multiply", "args": [
                fixed(parameter), {"op": "exp", "arg": sum}]}})
        };
        let covariance: Matrix = (0..self.effects())
            .map(|i| {
                (0..self.effects())
                    .map(|j| {
                        let cell = |k: usize| self.omega_factor[i][k] * self.omega_factor[j][k];
                        (0..=i.min(j)).map(cell).sum::<f64>() * factor * factor
                    })
                    .collect()
            })
            .collect();
        let value = |i: usize| self.fixed[i] * factor;
        let structural = |id: &str, v: f64, u: &str, domain: &str| json!({"id": id, "value": v, "unit": unit(u), "domain": domain, "role": "structural"});
        let residual = |id: &str, i: usize, u: &str| {
            json!({"id": id, "value": self.sigma[i] * factor, "unit": unit(u),
                   "domain": "nonnegative", "role": "residual"})
        };
        let proportional = |id: &str| json!({"kind": "proportional_normal", "sigma_prop": id});
        let block =
            |effects: &[&str]| json!({"id": "IIV", "effects": effects, "covariance": covariance});
        let bolus = json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                           "clearance": "CL_i", "volume": "V_i"});
        let concentration = json!({"id": "DV", "component": "PK",
            "prediction": "central_concentration", "likelihood": proportional("SIGMA")});
        let volume = match self.effects() {
            2 => lognormal("V_i", "V", "L", &["ETA_V"]),
            _ => json!({"id": "V_i", "unit": unit("L"), "expression": fixed("V")}),
        };
        let mut model = match self.family {
            Family::Linear => json!({
                "parameters": [structural("R", value(0), "1", "real"), residual("SIGMA", 0, "1")],
                "random_effects": [block(&["ETA"])],
                "individual_parameters": [{"id": "r_i", "unit": unit("1"),
                    "expression": {"op": "add", "args": [fixed("R"), effect("ETA")]}}],
                "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                    "derivatives": [{"op": "individual", "id": "r_i"}],
                    "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
                "endpoints": [{"id": "DV", "component": "PK",
                    "prediction": {"compartment": {"id": "Central"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]}),
            Family::Pk => json!({
                "parameters": [structural("CL", value(0), "L/h", "positive"),
                    structural("V", value(1), "L", "positive"), residual("SIGMA", 0, "1")],
                "random_effects": [block(&["ETA_CL", "ETA_V"][..self.effects()])],
                "individual_parameters": [lognormal("CL_i", "CL", "L/h", &["ETA_CL"]),
                    volume],
                "components": [bolus], "endpoints": [concentration]}),
            Family::ParentMetabolite => json!({
                "parameters": [structural("K", value(0), "1/h", "positive"),
                    structural("KM", value(1), "1/h", "positive"),
                    residual("SIGMA_P", 0, "1"), residual("SIGMA_M", 1, "1")],
                "random_effects": [block(&["ETA_K", "ETA_KM"])],
                "individual_parameters": [lognormal("k_i", "K", "1/h", &["ETA_K"]),
                    lognormal("km_i", "KM", "1/h", &["ETA_KM"])],
                "components": [{"kind": "matrix_exponential", "id": "PK",
                    "compartments": ["Parent", "Metabolite"],
                    "transfers": [{"from": "Parent", "to": "Metabolite", "rate": "k_i"}],
                    "eliminations": [{"compartment": "Metabolite", "rate": "km_i"}],
                    "dose_compartment": "Parent"}],
                "endpoints": [
                    {"id": "PARENT", "component": "PK", "prediction": {"compartment": {"id": "Parent"}},
                     "likelihood": proportional("SIGMA_P")},
                    {"id": "METABOLITE", "component": "PK",
                     "prediction": {"compartment": {"id": "Metabolite"}},
                     "likelihood": proportional("SIGMA_M")}]}),
            Family::Iov => json!({
                "parameters": [structural("CL", value(0), "L/h", "positive"),
                    structural("V", value(1), "L", "positive"), residual("SIGMA", 0, "1")],
                "random_effects": [block(&["ETA_CL"]),
                    {"id": "IOV", "effects": ["KAPPA_CL"],
                     "covariance": [[(self.occasion_sd * factor).powi(2)]],
                     "level": {"occasion": {"trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}}],
                "individual_parameters": [
                    lognormal("CL_i", "CL", "L/h", &["ETA_CL", "KAPPA_CL"]),
                    volume],
                "components": [bolus], "endpoints": [concentration]}),
        };
        model["id"] = json!("laplace-information");
        let package = json!({"schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": model, "data_bindings": [], "capability_requirements": [],
            "extensions": {}});
        load_model_package(&serde_json::to_vec(&package).expect("a package"))
            .expect("the cell's package loads")
            .package
            .compile()
            .expect("the cell's package compiles")
    }

    fn design(&self, index: usize) -> Vec<(usize, f64, usize)> {
        let endpoints = self.sigma.len();
        let times = &self.schedule[index % self.schedule.len()];
        (0..self.occasions)
            .flat_map(|k| {
                times
                    .iter()
                    .flat_map(move |&time| (0..endpoints).map(move |e| (k, time, e)))
            })
            .collect()
    }

    /// Each record's mean (and its jets) at an individual's latent values: `phi` on the scale the
    /// model adds its effects on, with the population parameters no effect moves from `at`.
    fn means(&self, at: &[Jet2], phi: &[f64], design: &[(usize, f64, usize)]) -> Vec<Jet2> {
        let m = at[0].m;
        let held = |v: f64| Jet2::constant(m, v);
        match self.family {
            Family::Linear => design
                .iter()
                .map(|(_, time, _)| held(DOSE + phi[0] * time))
                .collect(),
            Family::Pk => {
                let volume = phi
                    .get(1)
                    .map_or_else(|| at[1].exp(), |v| held(math::exp(*v)));
                let rate = held(math::exp(phi[0])).div(&volume);
                let initial = held(DOSE).div(&volume);
                design
                    .iter()
                    .map(|(_, time, _)| initial.mul(&rate.scale(-time).exp()))
                    .collect()
            }
            Family::ParentMetabolite => {
                let (k, km) = (math::exp(phi[0]), math::exp(phi[1]));
                design
                    .iter()
                    .map(|(_, time, endpoint)| {
                        let parent = math::exp(-k * time);
                        held(match endpoint {
                            0 => DOSE * parent,
                            _ => DOSE * k / (km - k) * (parent - math::exp(-km * time)),
                        })
                    })
                    .collect()
            }
            Family::Iov => {
                let volume = at[1].exp();
                let rate = |occasion: usize| held(math::exp(phi[1 + occasion])).div(&volume);
                // The amount each occasion starts with, its dose and what the last one left.
                let mut starts = vec![held(DOSE)];
                for k in 1..self.occasions {
                    let left = starts[k - 1].mul(&rate(k - 1).scale(-OCCASION).exp());
                    starts.push(left.add_constant(DOSE));
                }
                design
                    .iter()
                    .map(|(k, time, _)| starts[*k].mul(&rate(*k).scale(-time).exp()).div(&volume))
                    .collect()
            }
        }
    }

    /// `ln p(y | phi) + ln p(phi)` in jets of the coordinates, at `phi` = `x` from the population
    /// values at `point`.
    fn complete(&self, point: &[f64], subject: &Subject, x: &[f64]) -> Jet2 {
        let m = point.len();
        let at: Vec<Jet2> = (0..m).map(|i| Jet2::variable(m, i, point[i])).collect();
        let structural = self.fixed.len();
        let endpoints = self.sigma.len();
        let q = self.effects();
        let mut phi: Vec<f64> = (0..q).map(|i| point[i] + x[i]).collect();
        let mut cursor = structural + endpoints;
        let mut factor: Vec<Vec<Jet2>> = Vec::new();
        for i in 0..q {
            let mut row = Vec::new();
            for j in 0..=i {
                row.push(if i == j {
                    at[cursor].exp()
                } else {
                    at[cursor].clone()
                });
                cursor += 1;
            }
            factor.push(row);
        }
        let deviation: Vec<Jet2> = (0..q).map(|i| at[i].neg().add_constant(phi[i])).collect();
        let mut total = jet_gaussian_loglik(m, &deviation, &factor);
        if self.family == Family::Iov {
            let sd = at[cursor].exp();
            for k in 0..self.occasions {
                phi.push(phi[0] + x[q + k]);
                total = total.add(&jet_normal_loglik_sd(
                    x[q + k],
                    &Jet2::constant(m, 0.0),
                    &sd,
                ));
            }
        }
        let design: Vec<(usize, f64, usize)> = subject
            .iter()
            .map(|r| (r.occasion, r.time, r.endpoint))
            .collect();
        for (record, mean) in subject.iter().zip(self.means(&at, &phi, &design)) {
            let sigma = at[structural + record.endpoint].exp();
            let sd = match self.family {
                Family::Linear => sigma,
                _ => sigma.mul(&mean),
            };
            total = total.add(&match record.value {
                Some(y) => jet_normal_loglik_sd(y, &mean, &sd),
                None => {
                    let limit = self.lloq.expect("a censored record has a limit");
                    jet_left_censored_normal_loglik(limit, &mean, &sd)
                }
            });
        }
        total
    }

    /// Subject `index` of the data set `stream`, drawn at the truth.
    fn simulate(&self, stream: u64, index: usize) -> Subject {
        let key = self
            .seed
            .wrapping_mul(0x1000_0000_01B3)
            .wrapping_add(stream << 32)
            .wrapping_add(index as u64);
        let mut draw = 0;
        let mut normal = || {
            let (a, b) = (keyed_uniform(key, draw), keyed_uniform(key, draw + 1));
            draw += 2;
            (-2.0 * math::ln(a)).sqrt() * math::cos(2.0 * std::f64::consts::PI * b)
        };
        let point = self.truth();
        let z: Vec<f64> = (0..self.effects()).map(|_| normal()).collect();
        let mut phi: Vec<f64> = (0..self.effects())
            .map(|i| point[i] + (0..=i).map(|j| self.omega_factor[i][j] * z[j]).sum::<f64>())
            .collect();
        if self.family == Family::Iov {
            for _ in 0..self.occasions {
                phi.push(phi[0] + self.occasion_sd * normal());
            }
        }
        let at: Vec<Jet2> = point.iter().map(|v| Jet2::constant(1, *v)).collect();
        let design = self.design(index);
        design
            .iter()
            .zip(self.means(&at, &phi, &design))
            .map(|((occasion, time, endpoint), mean)| {
                let sd = match self.family {
                    Family::Linear => self.sigma[0],
                    _ => self.sigma[*endpoint] * mean.v,
                };
                let y = mean.v + sd * normal();
                Record {
                    occasion: *occasion,
                    time: *time,
                    endpoint: *endpoint,
                    value: self.lloq.is_none_or(|limit| y >= limit).then_some(y),
                }
            })
            .collect()
    }

    fn population(&self, subjects: &[Subject]) -> SegmentedPopulation {
        let names: &[&str] = match self.family {
            Family::ParentMetabolite => &["PARENT", "METABOLITE"],
            _ => &["DV"],
        };
        let mut records = Vec::new();
        for (index, subject) in subjects.iter().enumerate() {
            let id = SubjectId(format!("s{index:05}"));
            let mut row = 0;
            let mut push = |time: f64, order, endpoint: Option<usize>, event| {
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: endpoint.map(|e| SemanticId(names[e].into())),
                    subject: id.clone(),
                    time,
                    order,
                    source_row: row,
                    event,
                });
                row += 1;
            };
            for k in 0..self.occasions {
                let start = OCCASION * k as f64;
                let dose = EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(DOSE),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                };
                push(start, Some(0), None, dose);
                for record in subject.iter().filter(|r| r.occasion == k) {
                    let event = match record.value {
                        Some(value) => EventKind::Observation { value },
                        None => EventKind::left_censored(self.lloq.expect("a limit")),
                    };
                    push(start + record.time, None, Some(record.endpoint), event);
                }
            }
        }
        compile_events(&records).expect("the simulated events compile")
    }
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-10,
        eta_max_iterations: 400,
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    }
}

fn add(into: &mut Matrix, from: &Matrix, factor: f64) {
    for (a, b) in into.iter_mut().zip(from) {
        for (x, y) in a.iter_mut().zip(b) {
            *x += factor * y;
        }
    }
}

struct Laplace {
    names: Vec<String>,
    gradient: Vec<f64>,
    hessian: Matrix,
    conditional_only: Matrix,
    scores: Vec<(String, Vec<f64>)>,
    failed: usize,
    unconverged: usize,
}

/// Production's gradient of `-ln L` and its exact observed Hessian, and the Hessian of its
/// conditional term alone.
fn laplace(
    cell: &Cell,
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
) -> Result<Laplace, String> {
    let text = |e: mantra_types::MantraError| e.to_string();
    if cell.family == Family::Iov {
        let settings = OccasionClosureSettings {
            logdet_gradient: LogdetGradientCandidate::Exact,
        };
        let closure =
            population_occasion_laplace_nll_closure(plan, people, &policy(), &settings, None)
                .map_err(text)?;
        let conditional_only = closure.conditional_hessian.information.values.clone();
        let mut hessian = conditional_only.clone();
        add(
            &mut hessian,
            closure
                .logdet_hessian
                .as_ref()
                .ok_or("no exact log-determinant")?,
            1.0,
        );
        return Ok(Laplace {
            names: closure.conditional_hessian.information.parameters.clone(),
            gradient: closure.gradient.gradient.values.clone(),
            hessian,
            conditional_only,
            scores: closure
                .gradient
                .subjects
                .into_iter()
                .map(|s| (s.subject.0, s.values))
                .collect(),
            failed: closure.conditional_hessian.failed_subjects.len(),
            unconverged: closure.unconverged_subjects.len(),
        });
    }
    let (gradient, hessian) =
        population_laplace_nll_implicit_function_theorem_closure(plan, people, &policy())
            .map_err(text)?;
    let (_, conditional) =
        population_conditional_nll_implicit_function_theorem_closure(plan, people, &policy())
            .map_err(text)?;
    Ok(Laplace {
        names: hessian.information.parameters.clone(),
        gradient: gradient.gradient.values.clone(),
        hessian: hessian.information.values,
        conditional_only: conditional.information.values,
        scores: gradient
            .subjects
            .into_iter()
            .map(|s| (s.subject.0, s.values))
            .collect(),
        failed: hessian.failed_subjects.len(),
        unconverged: 0,
    })
}

/// The expected-information metric the fitter steps in, before its ridge, in the closures' order
/// of the coordinates.
fn metric(
    cell: &Cell,
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
) -> Result<Value, String> {
    let text = |e: mantra_types::MantraError| e.to_string();
    let policy = policy();
    if cell.family == Family::Iov {
        let kind =
            OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
        let field =
            OccasionMetricField::new(plan, people, &policy, kind, 1e-4, 0.0).map_err(text)?;
        let at = field.coordinates().map_err(text)?;
        let (values, _) = field.unregularized_metric_at(&at).map_err(text)?;
        // This field holds the residual SD last, after the covariance tiers.
        let order = [0, 1, 4, 2, 3];
        let point = occasion_theta_coordinates(plan).map_err(text)?;
        for (own, &theirs) in point.iter().zip(&order) {
            assert!((own - at[theirs]).abs() < 1e-12, "{point:?} is not {at:?}");
        }
        let values: Matrix = order
            .iter()
            .map(|&a| order.iter().map(|&b| values[a][b]).collect())
            .collect();
        return Ok(json!({"values": values}));
    }
    let kind = ExperimentalMetricKind::ExpectedBlockProduct;
    let field = PopulationMetricField::new(plan, people, &policy, kind, 1e-4, 0.0).map_err(text)?;
    let at = field.coordinates().map_err(text)?;
    let (values, _) = field.unregularized_metric_at(&at).map_err(text)?;
    Ok(json!({"values": values}))
}

struct Exact {
    loglik: f64,
    score: Vec<f64>,
    information: Matrix,
    /// The same by twice the nodes, or under another key.
    check: Matrix,
    /// Monte Carlo variances of the information's entries, where it is an importance sample.
    variance: Option<Matrix>,
}

/// One subject's exact marginal under `oracle`, `salt` choosing the importance sample's stream.
fn exact_subject(
    cell: &Cell,
    point: &[f64],
    subject: &Subject,
    oracle: Oracle,
    salt: u64,
) -> Option<(f64, Vec<f64>, Matrix, Option<Matrix>)> {
    let complete = |x: &[f64]| cell.complete(point, subject, x);
    match oracle {
        Oracle::Quadrature { nodes } => {
            let m = reference_quadrature_marginal(&complete, cell.latent(), nodes)?;
            Some((m.loglik, m.score, m.observed_information, None))
        }
        Oracle::Importance { draws, .. } => {
            let key = cell.seed.wrapping_mul(0x9E37_79B9).wrapping_add(salt);
            let m = reference_importance_marginal(&complete, cell.latent(), draws, key)?;
            let variance = m
                .observed_information_error
                .iter()
                .map(|row| row.iter().map(|e| e * e).collect())
                .collect();
            Some((m.loglik, m.score, m.observed_information, Some(variance)))
        }
    }
}

fn exact(cell: &Cell, point: &[f64], subjects: &[Subject], oracle: Oracle) -> Option<Exact> {
    let m = point.len();
    let zero = || vec![vec![0.0; m]; m];
    let finer = match oracle {
        Oracle::Quadrature { nodes } => Oracle::Quadrature { nodes: 2 * nodes },
        other => other,
    };
    let mut sum = Exact {
        loglik: 0.0,
        score: vec![0.0; m],
        information: zero(),
        check: zero(),
        variance: matches!(oracle, Oracle::Importance { .. }).then(zero),
    };
    for (index, subject) in subjects.iter().enumerate() {
        let salt = 2 * index as u64;
        let (loglik, score, information, variance) =
            exact_subject(cell, point, subject, oracle, salt)?;
        let (_, _, check, _) = exact_subject(cell, point, subject, finer, salt + 1)?;
        sum.loglik += loglik;
        for (a, b) in sum.score.iter_mut().zip(&score) {
            *a += b;
        }
        add(&mut sum.information, &information, 1.0);
        add(&mut sum.check, &check, 1.0);
        if let (Some(total), Some(variance)) = (&mut sum.variance, &variance) {
            add(total, variance, 1.0);
        }
    }
    Some(sum)
}

/// Everything at one point. The oracle's failure is a named `null`.
fn at_point(cell: &Cell, plan: &ExecutableModelPlan, subjects: &[Subject]) -> Value {
    let people = cell.population(subjects);
    let point = match occasion_theta_coordinates(plan) {
        Ok(point) if cell.family == Family::Iov => point,
        _ => mantra_fit::geometric_uncertainty::coordinates_of(plan).expect("coordinates"),
    };
    let production = match laplace(cell, plan, &people) {
        Ok(found) => json!({"names": found.names, "gradient": found.gradient,
            "hessian": found.hessian, "conditional_only": found.conditional_only,
            "failed_subjects": found.failed, "unconverged_subjects": found.unconverged}),
        Err(error) => json!({"error": error}),
    };
    let reference = exact(cell, &point, subjects, cell.oracle).map(|e| {
        json!({"loglik": e.loglik, "score": e.score, "information": e.information,
               "check": e.check, "variance": e.variance})
    });
    json!({"point": point, "laplace": production, "exact": reference,
           "metric": metric(cell, plan, &people).unwrap_or_else(|error| json!({"error": error}))})
}

fn replicate(cell: &Cell, index: usize) -> Value {
    let subjects: Vec<Subject> = (0..cell.subjects)
        .map(|i| cell.simulate(1 + index as u64, i))
        .collect();
    let people = cell.population(&subjects);
    let records: usize = subjects.iter().map(Vec::len).sum();
    let censored = subjects
        .iter()
        .flatten()
        .filter(|r| r.value.is_none())
        .count();
    let config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    // A structured fit evaluates every subject and does not read the capture setting.
    let fit_policy = RuntimePolicy {
        capture_subject_failures: cell.family != Family::Iov,
        ..policy()
    };
    let fit = fit_any(
        OptimizerKind::Rtr,
        &cell.plan(cell.start_factor),
        &people,
        &fit_policy,
        &config,
        &LatentStructureSettings::default(),
    );
    let mut report = json!({"replicate": index, "records": records, "censored_records": censored,
        "truth": at_point(cell, &cell.plan(1.0), &subjects)});
    let fitted = match &fit {
        Err(error) => {
            report["fit"] = json!({"error": error.to_string()});
            return report;
        }
        Ok(result) => {
            report["fit"] = json!({"converged": result.converged(), "objective": result.objective(),
                "boundary_diagnostics": result.boundary_diagnostics()});
            result
                .model()
                .clone()
                .compile()
                .expect("the fitted model recompiles")
        }
    };
    report["fitted"] = at_point(cell, &fitted, &subjects);
    if cell.family != Family::Iov {
        report["adequacy"] = match analyze_laplace_adequacy(
            &fitted,
            &people,
            &policy(),
            None::<AgqSpec>,
        ) {
            Ok(found) => {
                let smallest = found
                    .subjects
                    .iter()
                    .filter_map(|s| s.smallest_prior_whitened_eigenvalue)
                    .fold(f64::INFINITY, f64::min);
                let gains: Vec<f64> = found
                    .subjects
                    .iter()
                    .map(|s| s.predicted_log_marginal_gain)
                    .collect();
                json!({"predicted_log_marginal_gains": gains, "failed_subjects": found.failures.len(),
                       "smallest_prior_whitened_eigenvalue": smallest})
            }
            Err(error) => json!({"error": error.to_string()}),
        };
    }
    if cell.family == Family::ParentMetabolite {
        let alone: Vec<Value> = (0..2)
            .map(|endpoint| {
                let subjects: Vec<Subject> = subjects
                    .iter()
                    .map(|s| {
                        s.iter()
                            .filter(|r| r.endpoint == endpoint)
                            .copied()
                            .collect()
                    })
                    .collect();
                at_point(cell, &fitted, &subjects)
            })
            .collect();
        report["endpoints_alone"] = json!(alone);
    }
    if index == 0 {
        // The command's own section at this point, which the script reads its numbers against.
        if cell.family != Family::Iov {
            let spec = AgqSpec::new(15, GridFactor::default());
            report["section"] = match analyze_laplace_information(&fitted, &people, &policy(), spec)
            {
                Ok(found) => json!(found),
                Err(error) => json!({"error": error.to_string()}),
            };
        }
        // The two oracles at one point, for the cells short enough to have both.
        if let (Oracle::Quadrature { .. }, true) = (cell.oracle, cell.latent() > 1) {
            let point: Vec<f64> = serde_json::from_value(report["fitted"]["point"].clone())
                .expect("the fitted point");
            let importance = Oracle::Importance {
                draws: 20_000,
                expected_draws: 0,
            };
            report["importance"] = json!(exact(cell, &point, &subjects, importance)
                .map(|e| json!({"information": e.information, "variance": e.variance})));
        }
    }
    report
}

/// One batch of the simulated score moments at the truth, the subjects the same on both sides.
fn expected_batch(cell: &Cell, batch: usize) -> Value {
    let plan = cell.plan(1.0);
    let point = cell.truth();
    let m = point.len();
    let count = cell.expected_subjects / cell.expected_batches;
    // The design is the data set's, subject by subject.
    let first = batch * count;
    let subjects: Vec<Subject> = (0..count)
        .map(|i| cell.simulate(1 << 20, first + i))
        .collect();
    let people = cell.population(&subjects);
    let found = match laplace(cell, &plan, &people) {
        Ok(found) => found,
        Err(error) => return json!({"error": error, "subjects": count}),
    };
    let oracle = match cell.oracle {
        Oracle::Importance { expected_draws, .. } => Oracle::Importance {
            draws: expected_draws,
            expected_draws,
        },
        other => other,
    };
    let zero = || (vec![0.0; m], vec![vec![0.0; m]; m]);
    let mut sides = [zero(), zero()];
    let mut used = 0;
    for (name, gradient) in &found.scores {
        let index: usize = name[1..].parse().expect("a subject's index");
        let salt = (1 << 40) + (first + index) as u64;
        let Some((_, score, _, _)) = exact_subject(cell, &point, &subjects[index], oracle, salt)
        else {
            continue;
        };
        used += 1;
        // Production's gradient is of `-ln L`.
        let own: Vec<f64> = gradient.iter().map(|g| -g).collect();
        for ((mean, product), s) in sides.iter_mut().zip([&own, &score]) {
            for a in 0..m {
                mean[a] += s[a];
                for b in 0..m {
                    product[a][b] += s[a] * s[b];
                }
            }
        }
    }
    let [(laplace_score, laplace_product), (exact_score, exact_product)] = sides;
    json!({"subjects": count, "used": used,
        "laplace": {"score": laplace_score, "product": laplace_product},
        "exact": {"score": exact_score, "product": exact_product}})
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, rest @ ..] = arguments.as_slice() else {
        panic!("laplace_information <cells.json> <out.json> [--threads N]");
    };
    let threads = match rest {
        [] => None,
        [flag, n] if flag == "--threads" => Some(n.parse().expect("a thread count")),
        _ => panic!("unknown arguments {rest:?}"),
    };
    let cells: Vec<Cell> =
        serde_json::from_slice(&std::fs::read(input).expect("the cells")).expect("the cells parse");
    let mut tasks = Vec::new();
    for (index, cell) in cells.iter().enumerate() {
        tasks.extend((0..cell.replicates).map(|r| (index, false, r)));
        tasks.extend((0..cell.expected_batches).map(|b| (index, true, b)));
    }
    let done = mantra_exec::map_outer_items(
        mantra_exec::Axis::Replicate,
        threads,
        &tasks,
        |(index, expected, item)| {
            if *expected {
                expected_batch(&cells[*index], *item)
            } else {
                replicate(&cells[*index], *item)
            }
        },
    )
    .expect("the tasks run");
    let report: Vec<Value> = cells
        .iter()
        .enumerate()
        .map(|(index, cell)| {
            let of = |wanted: bool| -> Vec<&Value> {
                tasks
                    .iter()
                    .zip(&done)
                    .filter(|((i, expected, _), _)| *i == index && *expected == wanted)
                    .map(|(_, value)| value)
                    .collect()
            };
            json!({"id": cell.id, "truth": cell.truth(), "replicates": of(false), "expected": of(true)})
        })
        .collect();
    std::fs::write(output, serde_json::to_vec(&report).expect("a report")).expect("written");
}
