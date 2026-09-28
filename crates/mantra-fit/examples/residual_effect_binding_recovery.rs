//! Issue #81 axis 3 (phases 4a/4b): parameter recovery for a Subject-level residual-effect
//! binding, fit end to end via the default `Rtr` optimizer, with a naive control.
//!
//! Ground truth (Variant A, the dual-purpose case): `ETA_CL` drives clearance *and* is bound to
//! the endpoint's own `SIGMA_PROP` (`sigma_prop_i = SIGMA_PROP * exp(ETA_CL)`), the between-study
//! residual-heterogeneity scenario the binding grammar was built for, and the case that most
//! stress-tests the implementation (`pred` and the residual scale share the same latent
//! coordinate). Data are simulated independently of the fit (a plain xorshift RNG, not any MANTRA
//! internal), then fit two ways against the *same* replicate:
//! - **Binding-aware**: the model declares `residual_effects`, exactly as simulated.
//! - **Naive control**: a plain `proportional_normal` model with no binding at all — what an
//!   analyst unaware of the heterogeneity would fit.
//!
//! Per this project's own testing philosophy, the naive control's systematic bias is the primary
//! evidence that the binding-aware fit is doing real work, not just "doesn't panic" — mirroring
//! issue #206's "+181%" and axis 3 phase 3's own "13.8x" naive-bias findings.
//!
//! Run: `cargo run -p mantra-fit --release --example residual_effect_binding_recovery`

use std::collections::BTreeMap;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, IndividualParameter,
    ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
    RandomEffectBlock, RandomEffectLevel, ResidualEffectBinding, RuntimePolicy, ScientificModel,
    SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;

const TRUE_CL: f64 = 4.0;
const TRUE_V: f64 = 20.0;
const TRUE_SIGMA_PROP: f64 = 0.15;
const TRUE_OMEGA_CL: f64 = 0.25;
const DOSE: f64 = 100.0;
const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
const N_SUBJECTS: usize = 200;
const N_REPLICATES: usize = 20;

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }
    fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 11) as f64 / (1_u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn one_compartment_iv_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * (-(cl / v) * t).exp()
}

fn binding_model(cl: f64, v: f64, sigma_prop: f64, omega_cl: f64) -> ScientificModel {
    ScientificModel {
        id: SemanticId("residual-effect-binding-recovery".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: cl,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: v,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_PROP".into()),
                value: sigma_prop,
                unit: Unit::new("1").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            id: SemanticId("IIV_CL".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![omega_cl]],
            level: RandomEffectLevel::Subject,
            same: Vec::new(),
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
            administration: AdministrationRoute::IvBolus,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
            initial_state: BTreeMap::new(),
        }],
        endpoints: vec![Endpoint {
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::ProportionalNormal {
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: vec![ResidualEffectBinding {
            id: SemanticId("ROG_SIGMA_PROP".into()),
            scale: SemanticId("SIGMA_PROP".into()),
            effect: SemanticId("ETA_CL".into()),
        }],
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
    }
}

fn naive_model(cl: f64, v: f64, sigma_prop: f64, omega_cl: f64) -> ScientificModel {
    let mut model = binding_model(cl, v, sigma_prop, omega_cl);
    model.residual_effects = Vec::new();
    model
}

fn simulate_population(seed: u64) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(N_SUBJECTS);
    let mut total_records = 0;
    for i in 0..N_SUBJECTS {
        let eta_cl = rng.normal() * TRUE_OMEGA_CL.sqrt();
        let cl_i = TRUE_CL * eta_cl.exp();
        let sigma_eff = TRUE_SIGMA_PROP * eta_cl.exp();
        let subject_id = SubjectId(format!("s{i}"));
        let mut events = vec![EventRecord {
            endpoint: None,
            subject: subject_id.clone(),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(DOSE),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        }];
        for (row, &t) in TIMES.iter().enumerate() {
            let pred = one_compartment_iv_bolus(cl_i, TRUE_V, DOSE, t);
            let noise = rng.normal() * sigma_eff * pred;
            let observed = (pred + noise).max(1e-6);
            events.push(EventRecord {
                endpoint: None,
                subject: subject_id.clone(),
                time: t,
                order: None,
                source_row: row + 1,
                event: EventKind::Observation { value: observed },
            });
        }
        total_records += events.len();
        subjects.push(SubjectEvents {
            subject: subject_id,
            events,
        });
    }
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: Default::default(),
    }
}

fn param(model: &ScientificModel, id: &str) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap_or_else(|| panic!("parameter {id} not found"))
        .value
}

fn omega_cl(model: &ScientificModel) -> f64 {
    model.random_effects[0].covariance[0][0]
}

fn fit_one(model: ScientificModel, population: &SegmentedPopulation) -> Option<ScientificModel> {
    let plan: ExecutableModelPlan = model.compile().unwrap();
    let policy = RuntimePolicy::default();
    let config = FitConfig::default();
    let result =
        fit_with_optimizer(OptimizerKind::Rtr, &plan, population, &policy, &config).ok()?;
    if !result.converged {
        return None;
    }
    Some(result.model)
}

struct Stats {
    mean_bias_pct: f64,
    rmse: f64,
}

fn summarize(estimates: &[f64], truth: f64) -> Stats {
    let n = estimates.len() as f64;
    let mean_bias_pct = estimates
        .iter()
        .map(|e| (e - truth) / truth * 100.0)
        .sum::<f64>()
        / n;
    let rmse = (estimates.iter().map(|e| (e - truth).powi(2)).sum::<f64>() / n).sqrt();
    Stats {
        mean_bias_pct,
        rmse,
    }
}

fn main() {
    // Perturbed starting point, shared by both the binding-aware and naive fits.
    let start_cl = TRUE_CL * 1.3;
    let start_v = TRUE_V * 0.8;
    let start_sigma = TRUE_SIGMA_PROP * 1.5;
    let start_omega = TRUE_OMEGA_CL * 1.5;

    let mut binding_cl = Vec::new();
    let mut binding_v = Vec::new();
    let mut binding_sigma = Vec::new();
    let mut binding_omega = Vec::new();
    let mut naive_sigma = Vec::new();
    let mut naive_omega = Vec::new();
    let mut binding_converged = 0;
    let mut naive_converged = 0;

    for replicate in 0..N_REPLICATES {
        let population = simulate_population(0x5e51_1da1_u64.wrapping_add(replicate as u64));

        if let Some(fitted) = fit_one(
            binding_model(start_cl, start_v, start_sigma, start_omega),
            &population,
        ) {
            binding_converged += 1;
            binding_cl.push(param(&fitted, "CL"));
            binding_v.push(param(&fitted, "V"));
            binding_sigma.push(param(&fitted, "SIGMA_PROP"));
            binding_omega.push(omega_cl(&fitted));
        }

        if let Some(fitted) = fit_one(
            naive_model(start_cl, start_v, start_sigma, start_omega),
            &population,
        ) {
            naive_converged += 1;
            naive_sigma.push(param(&fitted, "SIGMA_PROP"));
            naive_omega.push(omega_cl(&fitted));
        }
    }

    println!(
        "Converged: binding-aware {binding_converged}/{N_REPLICATES}, naive {naive_converged}/{N_REPLICATES}"
    );
    println!();
    println!("Binding-aware fit recovery (true value, mean estimate, bias%, RMSE):");
    for (name, estimates, truth) in [
        ("CL", &binding_cl, TRUE_CL),
        ("V", &binding_v, TRUE_V),
        ("SIGMA_PROP", &binding_sigma, TRUE_SIGMA_PROP),
        ("OMEGA_CL", &binding_omega, TRUE_OMEGA_CL),
    ] {
        let s = summarize(estimates, truth);
        let mean = estimates.iter().sum::<f64>() / estimates.len() as f64;
        println!(
            "  {name:12} true={truth:8.4}  mean={mean:8.4}  bias={:7.2}%  rmse={:8.4}",
            s.mean_bias_pct, s.rmse
        );
    }
    println!();
    println!("Naive control (no residual_effects binding declared):");
    for (name, estimates, truth) in [
        ("SIGMA_PROP", &naive_sigma, TRUE_SIGMA_PROP),
        ("OMEGA_CL", &naive_omega, TRUE_OMEGA_CL),
    ] {
        let s = summarize(estimates, truth);
        let mean = estimates.iter().sum::<f64>() / estimates.len() as f64;
        println!(
            "  {name:12} true={truth:8.4}  mean={mean:8.4}  bias={:7.2}%  rmse={:8.4}",
            s.mean_bias_pct, s.rmse
        );
    }
}
