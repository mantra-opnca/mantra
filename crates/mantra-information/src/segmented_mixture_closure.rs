//! The `SegmentedIovMixtureLaplace` objective and its exact derivatives (issue #293,
//! `docs/segmented-iov.md` section 5).
//!
//! A subject's term is `-ln sum_S p(S | psi) Laplace_S(theta)` over its admissible segmentations
//! ([`mantra_engine::segmentation`]). Each `Laplace_S` is the occasion Laplace term under the
//! segmentation's schedule ([`SubjectOccasionSchedule::from_cuts`]), at its own conditional mode and
//! of its own dimension, differentiated by the exact occasion closure
//! ([`crate::subject_occasion_exact_laplace_closure`]). The outer sum is exact and combined by the
//! one log-sum-exp mixture ([`crate::log_sum_exp_mixture`]), dispersion term included.
//!
//! The derivative is over the occasion closures' theta, `[fixed_log; free residual_log;
//! omega_log_cholesky; pi_log_cholesky]`, and, where the count law is fitted, the natural count
//! probabilities `p_0..p_Kmax` after it (a fitter chains them through its simplex chart).
//!
//! A segmentation whose count has no prior mass is not evaluated: its weight is zero by
//! construction. A segmentation of positive mass that fails numerically fails its subject by name;
//! it is never dropped from the sum.

use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_execution::evaluate_subject_occasion_aware_laplace_detailed_and_period;
use mantra_engine::occasions::SubjectOccasionSchedule;
use mantra_engine::segmentation::{
    enumerate_segmentations, SegmentationPrior, SegmentationSupport, SubjectSegmentations,
};
use mantra_exec::reduce::Accumulator;
use mantra_model::{ExecutableModelPlan, InferredOccasionProcess, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

use crate::log_sum_exp_mixture::log_sum_exp_mixture;
use crate::occasion_exact_closure::subject_occasion_exact_laplace_closure;
use crate::zero_matrix;

/// The objective's name (issue #293): a mixture of dimension-specific occasion Laplace terms
/// over the admissible segmentations, never `LaplaceContinuous`.
pub const SEGMENTED_IOV_MIXTURE_LAPLACE_NAME: &str = "SegmentedIovMixtureLaplace";

/// What an evaluation computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentedDerivatives {
    /// The value alone (a trial point).
    Value,
    /// The value and gradient.
    Gradient,
    /// The value, gradient and Hessian.
    Hessian,
}

/// The modes of each `(subject, segmentation)` from the last accepted point: warm starts only.
/// Nothing is evicted, and a result depends on the seeds as any warm-started search does: on the
/// history of accepted points, never on threads.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SegmentationModeCache {
    modes: BTreeMap<(SubjectId, String), Vec<f64>>,
}

impl SegmentationModeCache {
    pub fn seed(&self, subject: &SubjectId, fingerprint: &str) -> Option<&[f64]> {
        self.modes
            .get(&(subject.clone(), fingerprint.to_string()))
            .map(Vec::as_slice)
    }

    pub fn record(&mut self, subject: SubjectId, fingerprint: String, mode: Vec<f64>) {
        self.modes.insert((subject, fingerprint), mode);
    }

    /// Records every evaluated configuration's mode of `evaluation`.
    pub fn record_from(&mut self, evaluation: &SegmentedPopulationClosure) {
        for subject in &evaluation.subjects {
            for configuration in &subject.configurations {
                if let Some(mode) = &configuration.mode {
                    self.record(
                        subject.subject.clone(),
                        configuration.fingerprint.clone(),
                        mode.clone(),
                    );
                }
            }
        }
    }
}

/// One segmentation's term in a subject's sum.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentedConfiguration {
    pub fingerprint: String,
    pub count: usize,
    pub cuts: Vec<usize>,
    pub source_rows: Vec<usize>,
    /// `log p(S | psi)`; negative infinity for a count without prior mass (not evaluated).
    pub log_prior: f64,
    /// The segmentation's occasion Laplace term; `None` where it was not evaluated.
    pub laplace_nll: Option<f64>,
    /// `-ln p(y | latent) - ln p(latent)` at its conditional mode, where evaluated: what the
    /// two-start comparison of a closing evaluation reads (issue #400).
    pub conditional_nll: Option<f64>,
    /// `P(S | y)`.
    pub posterior: f64,
    /// The conditional mode `[eta; kappa_0; ...]`, where evaluated.
    pub mode: Option<Vec<f64>>,
    pub converged: bool,
}

/// One subject's segmented term.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectSegmentedClosure {
    pub subject: SubjectId,
    /// `-ln sum_S p(S) Laplace_S`.
    pub nll: f64,
    /// Over theta, then the natural count probabilities where the law is fitted; empty for a
    /// value-only evaluation.
    pub gradient: Vec<f64>,
    /// Empty unless asked for.
    pub hessian: Vec<Vec<f64>>,
    pub configurations: Vec<SegmentedConfiguration>,
    pub segmentations: SubjectSegmentations,
}

/// The population's segmented objective: subjects evaluated in parallel and summed in population
/// order (`mantra_exec`), bitwise invariant to threads.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentedPopulationClosure {
    pub objective: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    pub subjects: Vec<SubjectSegmentedClosure>,
    /// The dimension of theta; the count probabilities follow it in `gradient` where fitted.
    pub theta_dimension: usize,
    /// Whether the count law is fitted, and so in the derivative.
    pub count_law_fitted: bool,
}

/// The plan's inferred occasion process, or a named refusal.
pub fn inferred_process<'a>(
    model: &'a ExecutableModelPlan,
    entry_point: &str,
) -> Result<&'a InferredOccasionProcess> {
    model
        .occasion_block
        .as_ref()
        .and_then(|block| block.inferred())
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "{entry_point} needs a plan with an inferred_occasion block (issue #293)"
            ))
        })
}

/// One subject's term under `segmentations` and `prior`.
#[allow(clippy::too_many_arguments)]
pub fn subject_segmented_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    segmentations: SubjectSegmentations,
    prior: &SegmentationPrior,
    count_law_fitted: bool,
    policy: &RuntimePolicy,
    derivatives: SegmentedDerivatives,
    seeds: Option<&SegmentationModeCache>,
) -> Result<SubjectSegmentedClosure> {
    let counts = prior.log_weight_by_count.len();
    let mut configurations = Vec::with_capacity(segmentations.segmentations.len());
    let mut ln_terms = Vec::new();
    let mut gradients = Vec::new();
    let mut hessians = Vec::new();
    let mut evaluated = Vec::new();
    let mut theta_dimension = 0;
    for (position, segmentation) in segmentations.segmentations.iter().enumerate() {
        let count = segmentation.count();
        let fingerprint = segmentation.fingerprint();
        let log_prior = prior.log_weight_by_count[count];
        let mut configuration = SegmentedConfiguration {
            fingerprint: fingerprint.clone(),
            count,
            cuts: segmentation.cuts.clone(),
            source_rows: segmentation.source_rows.clone(),
            log_prior,
            laplace_nll: None,
            conditional_nll: None,
            posterior: 0.0,
            mode: None,
            converged: false,
        };
        if log_prior == f64::NEG_INFINITY {
            configurations.push(configuration);
            continue;
        }
        let in_configuration = |error: MantraError| {
            MantraError::Validation(format!(
                "subject {}, segmentation {fingerprint} (K = {count}): {error}",
                subject.subject.0
            ))
        };
        let schedule = SubjectOccasionSchedule::from_cuts(subject, &segmentation.cuts)?;
        let seed = seeds.and_then(|cache| cache.seed(&subject.subject, &fingerprint));
        let (laplace_nll, conditional_nll, mode, converged) =
            if derivatives == SegmentedDerivatives::Value {
                let detailed = evaluate_subject_occasion_aware_laplace_detailed_and_period(
                    model,
                    subject,
                    &schedule,
                    None,
                    policy.eta_tolerance,
                    policy.eta_max_iterations,
                    policy.generic_ode_solver,
                    seed,
                )
                .map_err(in_configuration)?;
                (
                    detailed.result.laplace_nll,
                    detailed.result.conditional_nll,
                    detailed.result.mode,
                    detailed.result.converged,
                )
            } else {
                let closure = subject_occasion_exact_laplace_closure(
                    model,
                    subject,
                    &schedule,
                    policy,
                    derivatives == SegmentedDerivatives::Hessian,
                    seed,
                )
                .map_err(in_configuration)?;
                theta_dimension = closure.conditional_gradient.len();
                // `-a_S = laplace_nll - log p(S)`: theta from the closure, the count probabilities
                // from the prior.
                let mut gradient = closure.laplace_gradient();
                if count_law_fitted {
                    gradient.extend(prior.gradient_by_count[count].iter().map(|value| -value));
                }
                gradients.push(gradient);
                if derivatives == SegmentedDerivatives::Hessian {
                    let theta_hessian = closure.laplace_hessian().ok_or_else(|| {
                        in_configuration(MantraError::Validation(
                            "the exact closure gave no Hessian".into(),
                        ))
                    })?;
                    let dimension = theta_dimension + if count_law_fitted { counts } else { 0 };
                    let mut hessian = zero_matrix(dimension);
                    for (a, row) in theta_hessian.iter().enumerate() {
                        hessian[a][..theta_dimension].copy_from_slice(row);
                    }
                    if count_law_fitted {
                        for j in 0..counts {
                            for l in 0..counts {
                                hessian[theta_dimension + j][theta_dimension + l] =
                                    -prior.hessian_by_count[count][j][l];
                            }
                        }
                    }
                    hessians.push(hessian);
                }
                (
                    closure.laplace_nll,
                    closure.conditional_nll,
                    closure.mode,
                    closure.converged,
                )
            };
        ln_terms.push(log_prior - laplace_nll);
        configuration.laplace_nll = Some(laplace_nll);
        configuration.conditional_nll = Some(conditional_nll);
        configuration.mode = Some(mode);
        configuration.converged = converged;
        evaluated.push(position);
        configurations.push(configuration);
    }
    let dimension = if derivatives == SegmentedDerivatives::Value {
        0
    } else {
        theta_dimension + if count_law_fitted { counts } else { 0 }
    };
    let empty: Vec<Vec<f64>> = vec![Vec::new(); ln_terms.len()];
    let mixture = log_sum_exp_mixture(
        &ln_terms,
        if dimension == 0 { &empty } else { &gradients },
        (derivatives == SegmentedDerivatives::Hessian).then_some(hessians.as_slice()),
        dimension,
    );
    for (&position, &posterior) in evaluated.iter().zip(&mixture.posterior) {
        configurations[position].posterior = posterior;
    }
    Ok(SubjectSegmentedClosure {
        subject: subject.subject.clone(),
        nll: -mixture.log_marginal,
        gradient: mixture.gradient,
        hessian: mixture.hessian,
        configurations,
        segmentations,
    })
}

/// The population's objective under `support` at the plan's parameters (the count law's
/// probabilities included), with the derivatives asked for.
pub fn population_segmented_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    support: &SegmentationSupport,
    policy: &RuntimePolicy,
    derivatives: SegmentedDerivatives,
    seeds: Option<&SegmentationModeCache>,
) -> Result<SegmentedPopulationClosure> {
    population_closure_over(model, population, support, policy, derivatives, seeds, None)
}

/// Each subject's term at the one segmentation `selection` names for it (by subject id, the
/// segmentation's fingerprint), under that segmentation's own prior weight: the profile analysis's
/// objective `sum_i [nll_{S_i} - ln p(S_i)]` at a fixed selection (`SegmentedIovProfileMap`'s
/// inner fit, issue #293). A subject the selection does not name, or names a segmentation it does
/// not admit, is refused by name.
pub fn population_selected_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    support: &SegmentationSupport,
    policy: &RuntimePolicy,
    derivatives: SegmentedDerivatives,
    seeds: Option<&SegmentationModeCache>,
    selection: &BTreeMap<String, String>,
) -> Result<SegmentedPopulationClosure> {
    population_closure_over(
        model,
        population,
        support,
        policy,
        derivatives,
        seeds,
        Some(selection),
    )
}

#[allow(clippy::too_many_arguments)]
fn population_closure_over(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    support: &SegmentationSupport,
    policy: &RuntimePolicy,
    derivatives: SegmentedDerivatives,
    seeds: Option<&SegmentationModeCache>,
    selection: Option<&BTreeMap<String, String>>,
) -> Result<SegmentedPopulationClosure> {
    const ENTRY: &str = "the SegmentedIovMixtureLaplace objective";
    let process = inferred_process(model, ENTRY)?;
    let probabilities = process.count_law.probabilities().to_vec();
    let count_law_fitted = process.count_law.is_fitted();
    let evaluate_one = |subject: &SubjectEvents| -> Result<SubjectSegmentedClosure> {
        let mut segmentations = enumerate_segmentations(subject, process, support)?;
        // The prior is the whole admissible set's, whatever the selection keeps.
        let prior = SegmentationPrior::new(
            &subject.subject.0,
            &probabilities,
            &segmentations.admissible_by_count,
            process.inadmissible_count,
        )?;
        if let Some(selection) = selection {
            let fingerprint = selection.get(&subject.subject.0).ok_or_else(|| {
                MantraError::Validation(format!(
                    "the selection names no segmentation for subject {}",
                    subject.subject.0
                ))
            })?;
            segmentations
                .segmentations
                .retain(|segmentation| segmentation.fingerprint() == *fingerprint);
            if segmentations.segmentations.is_empty() {
                return Err(MantraError::Validation(format!(
                    "subject {} admits no segmentation {fingerprint}",
                    subject.subject.0
                )));
            }
        }
        subject_segmented_closure(
            model,
            subject,
            segmentations,
            &prior,
            count_law_fitted,
            policy,
            derivatives,
            seeds,
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            mantra_exec::map(
                mantra_exec::Axis::Subject,
                &population.subjects,
                evaluate_one,
            )
        })?;
    let subjects: Vec<SubjectSegmentedClosure> = results.into_iter().collect::<Result<_>>()?;
    let dimension = subjects.first().map_or(0, |subject| subject.gradient.len());
    let theta_dimension = if dimension == 0 {
        0
    } else {
        dimension
            - if count_law_fitted {
                probabilities.len()
            } else {
                0
            }
    };
    let reduction = policy.execution.reduction();
    let mut objective = Accumulator::scalar(reduction);
    let mut gradient = Accumulator::vector(reduction, dimension);
    let with_hessian = derivatives == SegmentedDerivatives::Hessian;
    let hessian_dimension = if with_hessian { dimension } else { 0 };
    let mut hessian = Accumulator::matrix(reduction, hessian_dimension, hessian_dimension);
    for subject in &subjects {
        objective.add(&subject.nll);
        if dimension > 0 {
            gradient.add_slice(&subject.gradient);
        }
        if with_hessian {
            hessian.add_rows(&subject.hessian);
        }
    }
    Ok(SegmentedPopulationClosure {
        objective: objective.finish(),
        gradient: if dimension > 0 {
            gradient.finish()
        } else {
            Vec::new()
        },
        hessian: if with_hessian {
            hessian.finish()
        } else {
            Vec::new()
        },
        subjects,
        theta_dimension,
        count_law_fitted,
    })
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord};
    use mantra_engine::segmentation::{CandidateRecordKind, CandidateRule};
    use mantra_model::load_model_package;
    use serde_json::json;

    /// One-compartment IV, `CL_i = CL exp(ETA_CL + KAPPA_CL)`, with `level` for the KAPPA block.
    fn plan(level: serde_json::Value) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "segmented-closure-test",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": 0.3, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.16]], "level": level}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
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

    fn inferred(k_max: u32, law: serde_json::Value) -> ExecutableModelPlan {
        plan(json!({"inferred_occasion": {
            "max_breakpoints": k_max,
            "count_law": law,
            "location_law": {"kind": "uniform_over_admissible_cut_sets"},
            "inadmissible_count": "renormalize"
        }}))
    }

    /// Three subjects, a dose at 0 and at 24 h and six samples; clearance doubles after 24 h in
    /// the second subject.
    fn population() -> SegmentedPopulation {
        let samples = [1.0, 4.0, 10.0, 25.0, 28.0, 34.0];
        let mut records = Vec::new();
        for (subject, scale) in [(0usize, 1.0), (1, 2.0), (2, 0.7)] {
            let id = mantra_types::SubjectId(format!("s{subject}"));
            let mut push = |time: f64, event: EventKind| {
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: id.clone(),
                    time,
                    order: None,
                    source_row: records.len(),
                    event,
                });
            };
            for dose in [0.0, 24.0] {
                push(
                    dose,
                    EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(100.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: Default::default(),
                    },
                );
                for &t in samples.iter().filter(|&&t| t > dose && t < dose + 24.0) {
                    let k = if t > 24.0 { 0.2 * scale } else { 0.2 };
                    let value =
                        5.0 * mantra_types::math::exp(-k * (t - dose)) + 0.05 * (t % 3.0 - 1.0);
                    push(t, EventKind::Observation { value });
                }
            }
        }
        compile_events(&records).unwrap()
    }

    fn support(cap: u64) -> SegmentationSupport {
        SegmentationSupport {
            candidates: CandidateRule::BeforeRecords {
                kinds: vec![CandidateRecordKind::Dose, CandidateRecordKind::Observation],
            },
            min_records_per_segment: 2,
            min_included_observations_per_segment: 1,
            min_cut_separation: None,
            window: None,
            max_configurations: cap,
        }
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-11,
            eta_max_iterations: 400,
            ..RuntimePolicy::default()
        }
    }

    /// The value is the log-sum-exp of every positive-mass segmentation's own Laplace term plus
    /// its prior weight, evaluated one by one: `K = 0` included, each weight `p_K / (N_K sum_A p)`
    /// included, the sum (not the largest term) taken.
    #[test]
    fn the_value_is_the_log_sum_exp_of_each_segmentation_s_weighted_laplace_term() {
        let model = inferred(
            2,
            json!({"kind": "fixed", "probabilities": [0.5, 0.3, 0.2]}),
        );
        let population = population();
        let closure = population_segmented_closure(
            &model,
            &population,
            &support(1000),
            &policy(),
            SegmentedDerivatives::Value,
            None,
        )
        .unwrap();
        let process = inferred_process(&model, "test").unwrap();
        let mut total = 0.0;
        for (subject, evaluated) in population.subjects.iter().zip(&closure.subjects) {
            let found = enumerate_segmentations(subject, process, &support(1000)).unwrap();
            assert!(found.admissible_by_count[0] == 1 && found.admissible_by_count[2] > 0);
            let n: Vec<f64> = found
                .admissible_by_count
                .iter()
                .map(|&n| n as f64)
                .collect();
            let mass: f64 = [0.5, 0.3, 0.2]
                .iter()
                .zip(&n)
                .filter(|(_, &n)| n > 0.0)
                .map(|(p, _)| p)
                .sum();
            let mut terms = Vec::new();
            for segmentation in &found.segmentations {
                let schedule =
                    SubjectOccasionSchedule::from_cuts(subject, &segmentation.cuts).unwrap();
                let laplace = evaluate_subject_occasion_aware_laplace_detailed_and_period(
                    &model,
                    subject,
                    &schedule,
                    None,
                    1e-11,
                    400,
                    policy().generic_ode_solver,
                    None,
                )
                .unwrap()
                .result
                .laplace_nll;
                let k = segmentation.count();
                let weight = [0.5, 0.3, 0.2][k] / (n[k] * mass);
                terms.push(mantra_types::math::ln(weight) - laplace);
            }
            let expected = -mantra_types::math::log_sum_exp(&terms);
            assert!(
                (evaluated.nll - expected).abs() < 1e-9 * expected.abs().max(1.0),
                "{:?}: {} vs {expected}",
                subject.subject,
                evaluated.nll
            );
            // Not the largest term alone.
            let largest = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            assert!((evaluated.nll + largest).abs() > 1e-6);
            let posterior: f64 = evaluated.configurations.iter().map(|c| c.posterior).sum();
            assert!((posterior - 1.0).abs() < 1e-12);
            total += expected;
        }
        assert!((closure.objective - total).abs() < 1e-9 * total.abs().max(1.0));
    }

    /// The gradient and Hessian over theta and the fitted count probabilities, chained through
    /// the additive-log-ratio chart a fit steps the count law in, are central differences of the
    /// objective and of the gradient there: a Hessian without the dispersion term, or a gradient
    /// without the count law's own derivative, fails here.
    #[test]
    fn the_derivatives_are_differences_of_the_objective_and_its_gradient() {
        use mantra_manifolds::ProbabilitySimplexPoint;
        let law = |p: &[f64]| json!({"kind": "truncated_categorical", "initial": p});
        let population = population();
        let start = ProbabilitySimplexPoint::new(vec![0.5, 0.3, 0.2]).unwrap();
        let xi0 = start.coordinates().unwrap();
        let base = inferred(2, law(&[0.5, 0.3, 0.2]));
        let theta0 = crate::occasion_theta_coordinates(&base).unwrap();
        let d = theta0.len();
        // The objective and its derivative over `[theta; xi]`, the count block chained.
        let chained = |point: &[f64], derivatives| {
            let simplex = ProbabilitySimplexPoint::from_coordinates(3, &point[d..]).unwrap();
            let p = simplex.probabilities.clone();
            let model = crate::occasion_model_at_theta(&inferred(2, law(&p)), &point[..d]).unwrap();
            let closure = population_segmented_closure(
                &model,
                &population,
                &support(1000),
                &policy(),
                derivatives,
                None,
            )
            .unwrap();
            let jacobian = simplex.coordinate_jacobian().unwrap();
            let second = simplex.second_coordinate_derivatives().unwrap();
            let n = d + 2;
            let natural = |a: usize| -> Vec<f64> {
                // Row `a` of the natural block's chain to xi (columns xi_0, xi_1).
                (0..2)
                    .map(|j| {
                        (0..3)
                            .map(|i| closure.hessian[a][d + i] * jacobian[i][j])
                            .sum()
                    })
                    .collect()
            };
            let mut gradient = closure.gradient[..d].to_vec();
            gradient.extend((0..2).map(|j| {
                (0..3)
                    .map(|i| closure.gradient[d + i] * jacobian[i][j])
                    .sum::<f64>()
            }));
            let mut hessian = vec![vec![0.0; n]; n];
            if !closure.hessian.is_empty() {
                for a in 0..d {
                    hessian[a][..d].copy_from_slice(&closure.hessian[a][..d]);
                    let cross = natural(a);
                    for j in 0..2 {
                        hessian[a][d + j] = cross[j];
                        hessian[d + j][a] = cross[j];
                    }
                }
                for j in 0..2 {
                    for l in 0..2 {
                        let mut value = 0.0;
                        for i in 0..3 {
                            for m in 0..3 {
                                value +=
                                    jacobian[i][j] * closure.hessian[d + i][d + m] * jacobian[m][l];
                            }
                            value += closure.gradient[d + i] * second[i][j][l];
                        }
                        hessian[d + j][d + l] = value;
                    }
                }
            }
            (closure.objective, gradient, hessian)
        };
        let mut point = theta0.clone();
        point.extend(&xi0);
        let (_, gradient, hessian) = chained(&point, SegmentedDerivatives::Hessian);
        let step = 1e-4;
        for c in 0..point.len() {
            let mut up = point.clone();
            up[c] += step;
            let mut down = point.clone();
            down[c] -= step;
            let (f_up, g_up, _) = chained(&up, SegmentedDerivatives::Gradient);
            let (f_down, g_down, _) = chained(&down, SegmentedDerivatives::Gradient);
            let fd = (f_up - f_down) / (2.0 * step);
            assert!(
                (gradient[c] - fd).abs() < 1e-6 * gradient[c].abs().max(1.0),
                "gradient[{c}] {} vs {fd}",
                gradient[c]
            );
            for a in 0..point.len() {
                let fd = (g_up[a] - g_down[a]) / (2.0 * step);
                assert!(
                    (hessian[a][c] - fd).abs() < 1e-5 * hessian[a][c].abs().max(1.0),
                    "hessian[{a}][{c}] {} vs {fd}",
                    hessian[a][c]
                );
            }
        }
    }

    /// With all prior mass on one segmentation, the objective, its gradient and Hessian are the
    /// observed-rule occasion objective's at the same boundaries: every dose starts an occasion,
    /// and the one admissible cut is the second dose.
    #[test]
    fn one_positive_mass_segmentation_is_the_observed_rule_occasion_objective() {
        let observed = plan(json!({"occasion": {
            "trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
            "before_first_boundary": "own_occasion"
        }}));
        let model = inferred(1, json!({"kind": "fixed", "probabilities": [0.0, 1.0]}));
        let population = population();
        let support = SegmentationSupport {
            candidates: CandidateRule::BeforeRecords {
                kinds: vec![CandidateRecordKind::Dose],
            },
            ..support(1000)
        };
        let segmented = population_segmented_closure(
            &model,
            &population,
            &support,
            &policy(),
            SegmentedDerivatives::Hessian,
            None,
        )
        .unwrap();
        let mut objective = 0.0;
        let mut gradient = vec![0.0; segmented.theta_dimension];
        let mut hessian = vec![vec![0.0; segmented.theta_dimension]; segmented.theta_dimension];
        let rule = observed
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        for subject in &population.subjects {
            let schedule = mantra_engine::occasions::build_subject_schedule(rule, subject).unwrap();
            let closure = subject_occasion_exact_laplace_closure(
                &observed,
                subject,
                &schedule,
                &policy(),
                true,
                None,
            )
            .unwrap();
            objective += closure.laplace_nll;
            for (total, value) in gradient.iter_mut().zip(closure.laplace_gradient()) {
                *total += value;
            }
            let h = closure.laplace_hessian().unwrap();
            for a in 0..gradient.len() {
                for b in 0..gradient.len() {
                    hessian[a][b] += h[a][b];
                }
            }
        }
        assert!((segmented.objective - objective).abs() < 1e-10 * objective.abs().max(1.0));
        for a in 0..gradient.len() {
            assert!(
                (segmented.gradient[a] - gradient[a]).abs() < 1e-9 * gradient[a].abs().max(1.0)
            );
            for b in 0..gradient.len() {
                assert!(
                    (segmented.hessian[a][b] - hessian[a][b]).abs()
                        < 1e-9 * hessian[a][b].abs().max(1.0)
                );
            }
        }
    }

    /// One, two and seven threads give the same bits.
    #[test]
    fn the_objective_is_bitwise_invariant_to_threads() {
        let model = inferred(
            2,
            json!({"kind": "truncated_categorical", "initial": [0.5, 0.3, 0.2]}),
        );
        let population = population();
        let at = |threads: usize| {
            population_segmented_closure(
                &model,
                &population,
                &support(1000),
                &RuntimePolicy {
                    num_threads: Some(threads),
                    ..policy()
                },
                SegmentedDerivatives::Hessian,
                None,
            )
            .unwrap()
        };
        let one = at(1);
        for threads in [2, 7] {
            let other = at(threads);
            assert_eq!(one.objective.to_bits(), other.objective.to_bits());
            assert_eq!(one.gradient, other.gradient);
            assert_eq!(one.hessian, other.hessian);
        }
    }

    /// A subject past the configuration cap is refused, not truncated.
    #[test]
    fn a_subject_past_the_cap_refuses_the_objective() {
        let model = inferred(
            2,
            json!({"kind": "fixed", "probabilities": [0.5, 0.3, 0.2]}),
        );
        let error = population_segmented_closure(
            &model,
            &population(),
            &support(5),
            &policy(),
            SegmentedDerivatives::Value,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("max_configurations of 5"), "{error}");
    }
}
