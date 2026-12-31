//! Shared support for issue #81 axis 1 phase 4b-ii-G: validation evidence for the group-hub
//! production fit path (`mantra_fit::group_fit::fit_trust_region_group`).
//!
//! Three independent checks, all cheap enough to run every `just check` except the last:
//!
//! - **Individual-level nested recovery** (primary, cheap — closed-form one-compartment kernel):
//!   `RandomEffectLevel::Group` is designed for a `<covariate> > individual` nesting on individual
//!   (not necessarily aggregate) data — study, site, patient-type, or any other declared
//!   categorical covariate. `individual_group_plan`/`individual_naive_plan`/`individual_cohort`
//!   build that scenario (a `STUDY` covariate standing in for whatever the caller's own nesting
//!   covariate is), ported from `crates/mantra-fit/tests/group_fit.rs`'s own phase 4b-ii-E fixture.
//!   This is the primary evidence for this phase, not the aggregate MBMA case below: aggregate
//!   summaries carry far less information than individual observations to separate subject-level
//!   IIV from a group-level component, so recovery evidence belongs on the general (individual)
//!   case the grammar is designed for, not only the harder aggregate special case.
//! - **Exact closed-form cross-check** (cheap): a `generic_ode` ramp linear in `[eta; kappa_group]`
//!   with additive-normal residual makes the marginal likelihood exactly Gaussian regardless of
//!   dimension, the direct group-hub sibling of axis 2 phase 6's own `linear_ramp_period_plan`/
//!   `exact_reference` — reusing the *same* independent oracle,
//!   `mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, with a
//!   block-diagonal `G = diag(sigma_group^2, omega^2, omega^2, ...)` instead of `diag(omega^2,
//!   pi^2*I_k, rho^2*I_m)` — the covariance structure differs, the oracle function does not).
//! - **Real-fixture recovery** (secondary, expensive: the real MBMA trial-nested worked example is
//!   a nonlinear `generic_ode` indirect-response model scored through `aggregate_likelihood` on
//!   *aggregate* arm-level summaries — reported means and quartiles, not individual observations —
//!   tens of seconds per trust-region iteration even after phase 4b-ii-F's warm-start fix). This is
//!   a genuinely harder identifiability case than the individual-level scenario above, so it is
//!   reported as a bounded-iteration finding, not asserted to converge.
//!   `trial_nested_plan`/`trial_nested_population` load the real, committed
//!   `biomarker_meta_analysis.trial_nested.*` fixture (issue #81 axis 1 phase 3's own worked
//!   example); `naive_collapsed_plan` loads the *same* scenario's non-nested sibling
//!   (`biomarker_meta_analysis.model.json`, no `KAPPA_TRIAL` block) as the naive control, fit
//!   through the ordinary production default (`OptimizerKind::Rtr`) against the *same* events.
//!   Deliberately **not** exercised by the every-commit `tests/group_hub_recovery.rs` — a single
//!   real recovery run costs on the order of minutes even bounded, so it lives only in
//!   `examples/group_hub_mbma_recovery_evidence.rs --mode full` (`just
//!   group-hub-mbma-recovery-full`, on demand), the same "smoke stays cheap, `-full` pays for the
//!   real number" split `nested_group_hub_scaling_evidence.rs` already established for this axis.
//!
//! `#![allow(dead_code)]`: several items here are only used by
//! `examples/group_hub_mbma_recovery_evidence.rs`, not `tests/group_hub_recovery.rs` — the same
//! module-only-partially-used-per-binary shape `tests/support/nested_group_hub.rs` already has.

#![allow(dead_code)]
use mantra_types::math;

use std::path::{Path, PathBuf};

use mantra_data::{DoseAdministration, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::group_membership::resolve_group_membership;
use mantra_fit::group_fit::{fit_trust_region_group, GroupFitConfig, GroupFitResult};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::population_group_laplace_nll_closure;
use mantra_model::{
    load_model_package, AdministrationRoute, Endpoint, ExecutableModelPlan, Expression,
    GenericOdeSolverPolicy, IndividualParameter, ObservationLikelihood, ParameterDomain,
    ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock, RandomEffectLevel,
    RuntimePolicy, ScientificModel, SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;
use serde_json::json;
use std::collections::BTreeMap;

// ---- the real MBMA trial-nested fixture (issue #81 axis 1 phase 3's own worked example) --------

pub const TRUE_R0: f64 = 100.0;
pub const TRUE_KOUT: f64 = 0.35;
pub const TRUE_IC50: f64 = 60.0;
pub const TRUE_SIGMA_ADD: f64 = 12.0;
pub const TRUE_OMEGA_R0: f64 = 0.15;
pub const TRUE_OMEGA_TRIAL: f64 = 0.10;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/mbma/fixtures")
}

fn load_plan(filename: &str) -> ExecutableModelPlan {
    let bytes = std::fs::read(fixtures_dir().join(filename))
        .unwrap_or_else(|error| panic!("read {filename}: {error}"));
    load_model_package(&bytes)
        .unwrap_or_else(|error| panic!("load {filename}: {error}"))
        .package
        .compile()
        .unwrap_or_else(|error| panic!("compile {filename}: {error}"))
}

/// The real worked example: 4 trials x 5 arms, a declared `TRIAL` categorical covariate backing a
/// `Group` random-effect block on `KAPPA_TRIAL`. Checked-in with the perturbed `start` values
/// already embedded as the model's own parameter/covariance values (`biomarker_meta_analysis.
/// trial_nested.truth.json`'s own `start` block), so no override is needed before fitting.
pub fn trial_nested_plan() -> ExecutableModelPlan {
    load_plan("biomarker_meta_analysis.trial_nested.model.json")
}

/// The naive collapsed-trial control: the same scenario's non-nested sibling, with no `KAPPA_TRIAL`
/// block at all, also checked in at the same perturbed start values.
pub fn naive_collapsed_plan() -> ExecutableModelPlan {
    load_plan("biomarker_meta_analysis.model.json")
}

pub fn trial_nested_population() -> SegmentedPopulation {
    let bytes =
        std::fs::read(fixtures_dir().join("biomarker_meta_analysis.trial_nested.events.json"))
            .expect("read biomarker_meta_analysis.trial_nested.events.json");
    let document = mantra_data::load_event_document(&bytes)
        .expect("load biomarker_meta_analysis.trial_nested.events.json")
        .document;
    mantra_data::compile_event_document(&document)
        .expect("compile biomarker_meta_analysis.trial_nested.events.json")
}

/// A fitted model, kept whole rather than picked apart into named fields — the MBMA scenario's
/// parameters (`R0`/`KOUT`/`IC50`/`SIGMA_ADD`) and the individual-level scenario's (`CL`/`V`/
/// `SIGMA`) are different names on the same shape, so accessors read them generically by id/level
/// instead of the struct hard-coding either scenario's own names.
#[derive(Debug, Clone)]
pub struct Fitted {
    pub model: ScientificModel,
    pub converged: bool,
    pub final_gradient_norm: f64,
}

impl Fitted {
    pub fn parameter(&self, id: &str) -> f64 {
        self.model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap_or_else(|| panic!("fitted model has no parameter {id}"))
            .value
    }

    /// The `Subject`-level random-effect block's own variance (assumes a single scalar block, true
    /// of every scenario this module builds).
    pub fn subject_variance(&self) -> f64 {
        self.model
            .random_effects
            .iter()
            .find(|b| matches!(b.level, RandomEffectLevel::Subject))
            .expect("fitted model has no Subject-level random-effect block")
            .covariance[0][0]
    }

    /// The `Group`-level random-effect block's own variance, or `None` for a naive control that
    /// declares no group block at all.
    pub fn group_variance(&self) -> Option<f64> {
        self.model
            .random_effects
            .iter()
            .find(|b| matches!(b.level, RandomEffectLevel::Group { .. }))
            .map(|b| b.covariance[0][0])
    }
}

fn fitted_from(
    model: ScientificModel,
    converged: bool,
    iterations: &[mantra_fit::FitIteration],
) -> Fitted {
    let final_gradient_norm = iterations
        .last()
        .map(|it| it.gradient_norm)
        .unwrap_or(f64::NAN);
    Fitted {
        model,
        converged,
        final_gradient_norm,
    }
}

/// Fits `plan` through `fit_trust_region_group` — the sole production entry point for
/// group-hub fitting.
pub fn fit_group(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    max_iterations: usize,
) -> Fitted {
    let policy = RuntimePolicy::default();
    let config = GroupFitConfig {
        fit: FitConfig {
            max_iterations,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let result: GroupFitResult = fit_trust_region_group(plan, population, &policy, &config)
        .expect("the group-hub fitter runs");
    fitted_from(result.model, result.converged, &result.iterations)
}

/// Fits `plan` through the ordinary production default (`OptimizerKind::Rtr`) — the plain eta-only
/// path every naive control in this module uses.
pub fn fit_naive(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    max_iterations: usize,
) -> Fitted {
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations,
        ..FitConfig::default()
    };
    let result = fit_with_optimizer(OptimizerKind::Rtr, plan, population, &policy, &config)
        .expect("the default Rtr fitter runs against the naive control");
    fitted_from(result.model, result.converged, &result.iterations)
}

// ---- individual-level nested random effect (PRIMARY phase 4b-ii-G evidence) --------------------
//
// `RandomEffectLevel::Group` is designed for individual (or combined individual-and-aggregate)
// data identifying a `<covariate> > individual` nesting -- study > individual, site > individual,
// patient-type > individual, or any other declared categorical covariate > individual; the real
// MBMA trial-nested fixture above is one motivating *aggregate*-data instance of that, not the
// general case. Aggregate summaries carry far less information than individual observations do to
// separate subject-level IIV from the group-level component, so this individual-level scenario --
// not the aggregate one -- is this phase's primary recovery evidence. Ported from
// `crates/mantra-fit/tests/group_fit.rs`'s own phase 4b-ii-E fixture (a `STUDY` covariate stands in
// for whatever the caller's own nesting covariate is; the grammar doesn't care which).

pub const INDIVIDUAL_TRUE_CL: f64 = 5.0;
pub const INDIVIDUAL_TRUE_V: f64 = 20.0;
pub const INDIVIDUAL_TRUE_SIGMA_ADD: f64 = 0.3;
pub const INDIVIDUAL_TRUE_OMEGA_VARIANCE: f64 = 0.04;
pub const INDIVIDUAL_TRUE_GROUP_VARIANCE: f64 = 0.09;
const INDIVIDUAL_SAMPLE_TIMES: [f64; 3] = [0.5, 1.0, 4.0];

fn individual_one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * math::exp(-(cl / v) * t)
}

fn individual_model(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_variance: f64,
    group_variance: Option<f64>,
) -> ScientificModel {
    let mut random_effects = vec![RandomEffectBlock {
        id: SemanticId("IIV_CL".into()),
        effects: vec![SemanticId("ETA_CL".into())],
        covariance: vec![vec![omega_variance]],
        level: RandomEffectLevel::Subject,
        same: Vec::new(),
        covariance_cholesky: None,
        structure: None,
    }];
    let mut cl_terms = vec![Expression::RandomEffect {
        id: SemanticId("ETA_CL".into()),
    }];
    if let Some(group_variance) = group_variance {
        random_effects.push(RandomEffectBlock {
            id: SemanticId("IOG_STUDY".into()),
            effects: vec![SemanticId("KAPPA_STUDY".into())],
            covariance: vec![vec![group_variance]],
            level: RandomEffectLevel::Group {
                covariate: SemanticId("STUDY".into()),
                parent: None,
            },
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        });
        cl_terms.push(Expression::RandomEffect {
            id: SemanticId("KAPPA_STUDY".into()),
        });
    }
    ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-hub-individual-recovery".into()),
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
                id: SemanticId("SIGMA".into()),
                value: sigma_add,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects,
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
                            // `Add` is variadic arithmetic requiring at least two arguments; the
                            // naive control's single `ETA_CL` term skips the wrapper entirely.
                            arg: Box::new(if cl_terms.len() == 1 {
                                cl_terms.into_iter().next().unwrap()
                            } else {
                                Expression::Add { args: cl_terms }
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
            administration: Some(AdministrationRoute::IvBolus),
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
                sigma_add: SemanticId("SIGMA".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    }
}

/// `study > individual` (or site/patient-type/any other declared covariate), individual-level
/// observations.
pub fn individual_group_plan(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_variance: f64,
    group_variance: f64,
) -> ExecutableModelPlan {
    individual_model(cl, v, sigma_add, omega_variance, Some(group_variance))
        .compile()
        .expect("the individual-level group plan compiles")
}

/// The naive control: the same scenario with no group-level block at all -- the model a modeller
/// reaches for without recognizing the study/site-level structure, pooling every subject as if only
/// individual IIV existed.
pub fn individual_naive_plan(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_variance: f64,
) -> ExecutableModelPlan {
    individual_model(cl, v, sigma_add, omega_variance, None)
        .compile()
        .expect("the individual-level naive plan compiles")
}

fn individual_subject_events(id: &str, study: &str, observations: &[f64]) -> SubjectEvents {
    let covariate = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: Some(-1),
        source_row: 0,
        event: EventKind::CovariateValue {
            covariate: "STUDY".into(),
            value: Some(mantra_data::SeriesValue::Level(study.into())),
            missing: None,
        },
    };
    let dose = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: None,
        source_row: 1,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    };
    let mut events = vec![covariate, dose];
    for (index, (&time, &value)) in INDIVIDUAL_SAMPLE_TIMES.iter().zip(observations).enumerate() {
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: 2 + index,
            event: EventKind::Observation { value },
        });
    }
    SubjectEvents {
        subject: SubjectId(id.into()),
        events,
    }
}

/// A `study > individual` cohort generated under the model's own kernel (no model misspecification
/// confound), with a plain, MANTRA-independent RNG -- the same convention `nested_group_hub.rs`/
/// `group_fit.rs` use.
pub fn individual_cohort(
    seed: u64,
    n_groups: usize,
    subjects_per_group: usize,
) -> SegmentedPopulation {
    let mut rng = Rng(seed);
    let mut subjects = Vec::with_capacity(n_groups * subjects_per_group);
    for group in 0..n_groups {
        let study = format!("S{group}");
        let kappa_g = INDIVIDUAL_TRUE_GROUP_VARIANCE.sqrt() * rng.normal();
        for member in 0..subjects_per_group {
            let eta_i = INDIVIDUAL_TRUE_OMEGA_VARIANCE.sqrt() * rng.normal();
            let cl_i = INDIVIDUAL_TRUE_CL * math::exp(eta_i + kappa_g);
            let observations: Vec<f64> = INDIVIDUAL_SAMPLE_TIMES
                .iter()
                .map(|&t| {
                    let pred = individual_one_compartment_bolus(cl_i, INDIVIDUAL_TRUE_V, 100.0, t);
                    (pred + INDIVIDUAL_TRUE_SIGMA_ADD * rng.normal()).max(0.01)
                })
                .collect();
            let id = format!("g{group}s{member}");
            subjects.push(individual_subject_events(&id, &study, &observations));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: mantra_data::EventDeclarations {
            covariates: vec![mantra_data::CovariateDeclaration {
                id: "STUDY".into(),
                value: mantra_data::DeclaredValueType::Categorical {
                    levels: (0..n_groups).map(|g| format!("S{g}")).collect(),
                },
                missingness: mantra_data::MissingnessDeclaration::Forbidden,
            }],
            ..mantra_data::EventDeclarations::default()
        },
    }
}

// ---- the exact closed-form cross-check (cheap, run every `just check`) -------------------------

/// A `generic_ode` ramp linear in `[eta; kappa_group]` with additive-normal residual and a single,
/// unparented `Group` random-effect block on a declared `SITE` categorical covariate — the
/// group-hub sibling of `nested_period_recovery.rs`'s own `linear_ramp_period_plan`, one mechanism
/// over: `dA/dt = RATE_i = RATE + ETA_RATE + KAPPA_GROUP`, so `A(t) = dose_sum(t) + RATE_i * t` is
/// exactly linear in the shared `kappa_group` and each member's own private `eta`.
pub fn group_linear_ramp_plan(omega: f64, sigma_group: f64, sigma_add: f64) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-hub-exact-linear-ramp",
            "parameters": [
                {"id": "RATE", "value": 0.5, "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_RATE"], "covariance": [[omega * omega]]},
                {"id": "IOG", "effects": ["KAPPA_GROUP"], "covariance": [[sigma_group * sigma_group]],
                 "level": {"group": {"covariate": "SITE"}}}
            ],
            "individual_parameters": [
                {"id": "RATE_i", "unit": {"symbol": "mg/h"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "RATE"},
                    {"op": "random_effect", "id": "ETA_RATE"},
                    {"op": "random_effect", "id": "KAPPA_GROUP"}
                ]}}
            ],
            "components": [
                {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                 "derivatives": [{"op": "individual", "id": "RATE_i"}],
                 "dosing": {"mode": "direct", "dose_compartment": "Central"}}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn group_linear_subject(name: &str, site: &str, doses: usize) -> SubjectEvents {
    let mut events = Vec::new();
    events.push(EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(name.into()),
        time: 0.0,
        order: Some(-1),
        source_row: 0,
        event: EventKind::CovariateValue {
            covariate: "SITE".into(),
            value: Some(mantra_data::SeriesValue::Level(site.into())),
            missing: None,
        },
    });
    for d in 0..doses {
        let time = 24.0 * d as f64;
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.into()),
            time,
            order: None,
            source_row: events.len(),
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(5.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        for offset in [6.0, 20.0] {
            let row = events.len();
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(name.into()),
                time: time + offset,
                order: None,
                source_row: row,
                event: EventKind::Observation { value: 0.0 },
            });
        }
    }
    SubjectEvents {
        subject: SubjectId(name.into()),
        events,
    }
}

pub struct GroupExactOracleResult {
    pub reference_nll: f64,
    pub laplace_nll: f64,
    pub design_matrix_max_abs_kernel_mismatch: f64,
    /// The linear plan and the data the two values are of.
    pub plan: ExecutableModelPlan,
    pub population: SegmentedPopulation,
}

struct Rng(u64);
impl Rng {
    fn normal(&mut self) -> f64 {
        let mut next = || {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 11) as f64 / (1_u64 << 53) as f64
        };
        let (u1, u2) = (next().max(1e-12), next());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

/// One group's exact-linear design: `y`, the typical-value `mean`, and `Z` whose column 0 is
/// `d(prediction)/d(kappa_group)` and column `1+i` is `d(prediction)/d(eta)` for member `i` only —
/// checked against the kernel at unit latents before being trusted, mirroring
/// `nested_period_recovery.rs`'s own `linear_subject_design` one mechanism over.
struct GroupLinearDesign {
    y: Vec<f64>,
    mean: Vec<f64>,
    z: Vec<Vec<f64>>,
}

#[allow(clippy::needless_range_loop)]
fn group_linear_design(
    plan: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    doses: usize,
    max_design_check: &mut f64,
) -> GroupLinearDesign {
    let m = members.len();
    let (mut y, mut mean, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for (member_index, subject) in members.iter().enumerate() {
        let at = |eta: &[f64], group: &[f64]| -> Vec<f64> {
            mantra_engine::simulate_subject_with_group(
                plan,
                subject,
                eta,
                group,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap()
            .into_iter()
            .map(|p| p.prediction)
            .collect()
        };
        let base = at(&[0.0], &[0.0]);
        let with_kappa = at(&[0.0], &[1.0]);
        let with_eta = at(&[1.0], &[0.0]);
        let mut row_index = 0;
        for event in &subject.events {
            if let EventKind::Observation { value } = event.event {
                let t = event.time;
                let doses_so_far = (0..doses).filter(|d| 24.0 * *d as f64 <= t).count() as f64;
                y.push(value);
                mean.push(5.0 * doses_so_far + 0.5 * t);
                *max_design_check =
                    max_design_check.max((base[row_index] - mean.last().unwrap()).abs());
                *max_design_check =
                    max_design_check.max((with_kappa[row_index] - base[row_index] - t).abs());
                *max_design_check =
                    max_design_check.max((with_eta[row_index] - base[row_index] - t).abs());
                let mut row = vec![t];
                row.extend((0..m).map(|i| if i == member_index { t } else { 0.0 }));
                z.push(row);
                row_index += 1;
            }
        }
    }
    GroupLinearDesign { y, mean, z }
}

/// The exact control: builds every group's own `Z`/`G` for `reference_gaussian_marginal_loglik`
/// (`z`'s width `1 + members`: column 0 is `kappa_group`'s sensitivity, column `1+i` member `i`'s
/// own private `eta`, `g` block-diagonal `diag(sigma_group^2, omega^2, omega^2, ...)`), and
/// compares the sum over groups against the production `joint_laplace` value from
/// `population_group_laplace_nll_closure` — exact here because the model is linear.
pub fn exact_group_reference(
    omega: f64,
    sigma_group: f64,
    sigma_add: f64,
    groups: usize,
    members_per_group: usize,
) -> GroupExactOracleResult {
    const DOSES: usize = 3;
    let plan = group_linear_ramp_plan(omega, sigma_group, sigma_add);
    let mut subjects = Vec::new();
    for g in 0..groups {
        let site = format!("S{g}");
        for m in 0..members_per_group {
            subjects.push(group_linear_subject(&format!("g{g}m{m}"), &site, DOSES));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    let mut population = SegmentedPopulation {
        subjects,
        total_records,
        declarations: mantra_data::EventDeclarations {
            covariates: vec![mantra_data::CovariateDeclaration {
                id: "SITE".into(),
                value: mantra_data::DeclaredValueType::Categorical {
                    levels: (0..groups).map(|g| format!("S{g}")).collect(),
                },
                missingness: mantra_data::MissingnessDeclaration::Forbidden,
            }],
            ..mantra_data::EventDeclarations::default()
        },
    };

    // Simulate a fixed, reproducible latent draw per group/member (not a stochastic replicate --
    // this checks agreement at declared variance components, not recovery).
    let mut rng = Rng(0xA5A5_5A5A_1234_5678_u64);
    let membership =
        resolve_group_membership(&plan, &population).expect("group membership resolves");
    let mut groups_by_label: std::collections::BTreeMap<String, Vec<SubjectId>> =
        std::collections::BTreeMap::new();
    for (subject, path) in &membership.subject_group_path {
        groups_by_label
            .entry(path[0].clone())
            .or_default()
            .push(subject.clone());
    }
    let mut latent: std::collections::BTreeMap<SubjectId, (f64, f64)> =
        std::collections::BTreeMap::new();
    for member_ids in groups_by_label.values() {
        let kappa_g = sigma_group * rng.normal();
        for id in member_ids {
            latent.insert(id.clone(), (kappa_g, omega * rng.normal()));
        }
    }
    for subject in &mut population.subjects {
        let (kappa_g, eta_i) = latent[&subject.subject];
        let predictions = mantra_engine::simulate_subject_with_group(
            &plan,
            subject,
            &[eta_i],
            &[kappa_g],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mut predicted = predictions.into_iter();
        for event in &mut subject.events {
            if let EventKind::Observation { value } = &mut event.event {
                *value = predicted.next().unwrap().prediction + sigma_add * rng.normal();
            }
        }
    }

    let mut max_design_check = 0.0_f64;
    let mut reference_nll = 0.0;
    for member_ids in groups_by_label.values() {
        let members: Vec<&SubjectEvents> = member_ids
            .iter()
            .map(|id| {
                population
                    .subjects
                    .iter()
                    .find(|s| &s.subject == id)
                    .expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
            })
            .collect();
        let design = group_linear_design(&plan, &members, DOSES, &mut max_design_check);
        let width = 1 + members.len();
        let mut g = vec![vec![0.0; width]; width];
        g[0][0] = sigma_group * sigma_group;
        for (index, row) in g.iter_mut().enumerate().take(width).skip(1) {
            row[index] = omega * omega;
        }
        reference_nll += -mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik(
            &design.y,
            &design.mean,
            &vec![sigma_add * sigma_add; design.y.len()],
            &design.z,
            &g,
        );
    }

    let closure = population_group_laplace_nll_closure(
        &plan,
        &population,
        &RuntimePolicy::default(),
        1e-4,
        None,
    )
    .expect("the production group-hub closure evaluates on the exact-linear scenario");

    GroupExactOracleResult {
        reference_nll,
        laplace_nll: closure.objective,
        design_matrix_max_abs_kernel_mismatch: max_design_check,
        plan,
        population,
    }
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}
