//! `mantra evaluate-point` (issue #248, `docs/cli-output.md`): the `LaplaceContinuous` objective
//! of a single-level model at a declared point, with each subject's conditional term and its exact
//! eta derivatives, and the population objective's exact gradient and observed Hessian in a chart
//! the caller names. A comparison with another engine reads one point at a time; nothing here
//! moves a parameter.

use super::{decomposition_stamp, read_json, Ctx};
use anyhow::{bail, Context as _, Result};
use mantra_api::{data, engine, information, model};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// The point document `mantra evaluate-point --point` reads.
pub const EVALUATION_POINT_SCHEMA: &str = "mantra.evaluation-point/v1alpha1";
/// The report `mantra evaluate-point` writes.
pub const POINT_EVALUATION_SCHEMA: &str = "mantra.point-evaluation/v1alpha1";

/// A point of a single-level model: values that replace the package's own, and where each
/// subject's conditional term is evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra evaluation point")]
pub struct EvaluationPoint {
    /// Always `mantra.evaluation-point/v1alpha1`.
    pub schema_version: String,
    /// Natural values of population parameters, by id, replacing the package's. Every id must be
    /// a free structural or residual parameter of the compiled model: an unknown id, or one the
    /// model determines from others, is refused by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, f64>,
    /// The subject-level random-effect block's covariance, in its `effects` order, replacing the
    /// package's (and any factor it declares). Only for a model with one subject-level block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance: Option<Vec<Vec<f64>>>,
    /// Where each subject's conditional term is evaluated: `zero`, `mode` (its conditional mode at
    /// this point), or a vector per subject id in the model's declared eta order. A subject the
    /// map does not name is an error.
    pub eta: EtaPoint,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum EtaPoint {
    Named(EtaWord),
    Given(BTreeMap<String, Vec<f64>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EtaWord {
    Zero,
    Mode,
}

/// The chart the population gradient and Hessian are reported in. Never defaulted.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, clap::ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum PointChart {
    /// Natural values: each structural and residual parameter as declared, and each free cell of
    /// the random-effect covariance.
    Natural,
    /// The fitting chart: each parameter on its domain's coordinate (`log_CL`, ...) and the
    /// covariance on its log-Cholesky coordinates.
    Fit,
}

/// `mantra evaluate-point`'s report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra point evaluation")]
pub struct PointEvaluation {
    /// Always `mantra.point-evaluation/v1alpha1`.
    pub schema_version: String,
    /// The population objective's name: `LaplaceContinuous`.
    pub objective: String,
    /// The chart of `population.gradient` and `population.hessian`.
    pub chart: PointChart,
    /// The model and events evaluated.
    pub source: engine::EvaluationSource,
    /// The point as read.
    pub point: EvaluationPoint,
    /// The coordinates of every subject's `eta`, `eta_score` and `eta_hessian`: the model's
    /// declared random effects, in order, on their own scale (`declared_eta`).
    pub eta_chart: String,
    pub eta_ids: Vec<String>,
    pub subjects: Vec<SubjectPoint>,
    pub population: PopulationPoint,
}

/// One subject's conditional term at the point's eta.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectPoint {
    pub subject: String,
    /// `Q_i(eta)`: the records' negative log-likelihood plus the normalized Gaussian prior of eta.
    pub conditional_nll: f64,
    /// The eta evaluated: zero, the conditional mode, or the point's own.
    pub eta: Vec<f64>,
    /// `dQ_i/d eta`, exact.
    pub eta_score: Vec<f64>,
    /// `d2 Q_i/d eta2`, exact.
    pub eta_hessian: Vec<Vec<f64>>,
}

/// The population objective at the point's parameters. Its value, gradient and Hessian place each
/// subject at its conditional mode, whatever the point's `eta` says.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationPoint {
    /// The `LaplaceContinuous` objective, summed over subjects.
    pub objective: f64,
    /// The coordinates of `gradient` and `hessian`, each named in the report's chart.
    pub coordinates: Vec<String>,
    /// The exact gradient by the implicit adjoint at each subject's conditional mode.
    pub gradient: Vec<f64>,
    /// The exact observed Hessian by the implicit function theorem at the conditional modes.
    pub hessian: Vec<Vec<f64>>,
    /// Subjects whose conditional-mode search did not converge: the derivatives assume it did.
    pub unconverged_subjects: Vec<String>,
    /// Subjects whose eta Hessian needed damping to factor at its mode.
    pub damped_subjects: Vec<String>,
}

/// The package with the point's values in place, refused by name where the point names what the
/// model does not let it set.
fn apply_point(
    package: &model::ModelPackage,
    point: &EvaluationPoint,
) -> Result<model::ModelPackage> {
    let plan = package.compile().map_err(anyhow::Error::msg)?;
    let free: Vec<model::SemanticId> = plan
        .free_fixed_parameter_ids()
        .into_iter()
        .chain(plan.free_residual_parameter_ids())
        .collect();
    let mut package = package.clone();
    let scientific = &mut package.scientific_model;
    for (id, value) in &point.parameters {
        let Some(parameter) = scientific.parameters.iter_mut().find(|p| p.id.0 == *id) else {
            bail!("the point names parameter `{id}`, which the model does not declare");
        };
        if !free.contains(&parameter.id) {
            bail!(
                "the point names parameter `{id}`, which is not a free coordinate of the model (it \
                 is held or determined by the model); evaluate-point sets only free structural and \
                 residual parameters"
            );
        }
        parameter.value = *value;
    }
    if let Some(covariance) = &point.covariance {
        let subject_blocks: Vec<usize> = scientific
            .random_effects
            .iter()
            .enumerate()
            .filter(|(_, block)| block.level.is_subject())
            .map(|(index, _)| index)
            .collect();
        let [index] = subject_blocks[..] else {
            bail!(
                "the point declares a covariance, which needs exactly one subject-level \
                 random-effect block; the model has {}",
                subject_blocks.len()
            );
        };
        let block = &mut scientific.random_effects[index];
        anyhow::ensure!(
            covariance.len() == block.effects.len()
                && covariance
                    .iter()
                    .all(|row| row.len() == block.effects.len()),
            "the point's covariance is not {n} x {n}, the size of block `{}`",
            block.id.0,
            n = block.effects.len()
        );
        block.covariance = covariance.clone();
        block.covariance_cholesky = None;
    }
    Ok(package)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    ctx: &Ctx<'_>,
    generic_ode_solver: model::GenericOdeSolverPolicy,
    source: &Path,
    events: &Path,
    point_path: &Path,
    chart: PointChart,
    output: Option<&Path>,
) -> Result<()> {
    let point: EvaluationPoint = read_json(point_path)?;
    anyhow::ensure!(
        point.schema_version == EVALUATION_POINT_SCHEMA,
        "{} is `{}`, not `{EVALUATION_POINT_SCHEMA}`",
        point_path.display(),
        point.schema_version
    );
    let (package, population) = ctx.load(source, events)?;
    let package = apply_point(&package, &point)
        .with_context(|| format!("apply the point {}", point_path.display()))?;
    let plan = ctx.compile_checked(&package, &population)?;
    // Refused by name before any work: what the eta derivatives and the closures are not taught.
    let entry = "mantra evaluate-point";
    engine::reject_fixed_effects_model(&plan, entry).map_err(anyhow::Error::msg)?;
    engine::reject_occasion_level_random_effects(&plan, entry).map_err(anyhow::Error::msg)?;
    engine::reject_group_level_random_effects(&plan, entry).map_err(anyhow::Error::msg)?;
    engine::reject_non_subject_residual_effect_bindings(&plan, entry)
        .map_err(anyhow::Error::msg)?;
    engine::reject_population_mixture_for_laplace_derivatives(&plan, entry)
        .map_err(anyhow::Error::msg)?;
    let eta_ids: Vec<String> = plan.eta_ids.iter().map(|id| id.0.clone()).collect();
    if let EtaPoint::Given(given) = &point.eta {
        for subject in &population.subjects {
            let Some(eta) = given.get(&subject.subject.0) else {
                bail!(
                    "the point's eta names no vector for subject `{}`",
                    subject.subject.0
                );
            };
            anyhow::ensure!(
                eta.len() == eta_ids.len(),
                "the point's eta for subject `{}` has {} entries; the model declares {} ({})",
                subject.subject.0,
                eta.len(),
                eta_ids.len(),
                eta_ids.join(", ")
            );
        }
        if let Some(extra) = given
            .keys()
            .find(|id| !population.subjects.iter().any(|s| s.subject.0 == **id))
        {
            bail!("the point's eta names subject `{extra}`, which the events do not hold");
        }
    }
    let policy = model::RuntimePolicy {
        generic_ode_solver,
        ..model::RuntimePolicy::default()
    };
    let _phase = ctx.progress.phase("evaluation");
    let evaluation =
        engine::evaluate_population(&plan, &population, &policy).map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        evaluation.objective_name == model::LAPLACE_CONTINUOUS_NAME,
        "the evaluation is `{}`, not `{}`",
        evaluation.objective_name,
        model::LAPLACE_CONTINUOUS_NAME
    );
    let Some(objective) = evaluation.objective else {
        bail!(
            "the population objective has no value at this point: {}",
            evaluation
                .population_failure
                .as_deref()
                .unwrap_or("a subject failed")
        );
    };
    let subjects = subject_points(&plan, &population, &evaluation, &point.eta, &policy)?;
    let population_point = population_point(&plan, &population, &policy, chart, objective)?;
    let (stamp, _) = decomposition_stamp(&package, events, &plan, &population)?;
    let report = PointEvaluation {
        schema_version: POINT_EVALUATION_SCHEMA.into(),
        objective: model::LAPLACE_CONTINUOUS_NAME.into(),
        chart,
        source: stamp,
        point,
        eta_chart: "declared_eta".into(),
        eta_ids,
        subjects,
        population: population_point,
    };
    ctx.write_json(&report, output)
}

fn subject_points(
    plan: &model::ExecutableModelPlan,
    population: &data::SegmentedPopulation,
    evaluation: &engine::PopulationEvaluation,
    eta: &EtaPoint,
    policy: &model::RuntimePolicy,
) -> Result<Vec<SubjectPoint>> {
    population
        .subjects
        .iter()
        .map(|subject| {
            let id = &subject.subject.0;
            let at: Vec<f64> = match eta {
                EtaPoint::Named(EtaWord::Zero) => vec![0.0; plan.eta_ids.len()],
                EtaPoint::Named(EtaWord::Mode) => evaluation
                    .subjects
                    .iter()
                    .find(|evaluated| evaluated.subject == subject.subject)
                    .map(|evaluated| evaluated.eta.clone())
                    .with_context(|| format!("subject `{id}` has no conditional mode"))?,
                EtaPoint::Given(given) => given[id].clone(),
            };
            // The subject's own covariates: a model reading one is otherwise evaluated unbound.
            let bound = engine::covariates::bind_subject_covariates(plan, subject)
                .map_err(anyhow::Error::msg)?;
            let (q, score, hessian) = engine::conditional_nll_gradient_hessian(
                bound.as_ref().unwrap_or(plan),
                subject,
                &at,
                policy.generic_ode_solver,
            )
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("subject `{id}`"))?;
            Ok(SubjectPoint {
                subject: id.clone(),
                conditional_nll: q,
                eta: at,
                eta_score: score,
                eta_hessian: hessian,
            })
        })
        .collect()
}

fn population_point(
    plan: &model::ExecutableModelPlan,
    population: &data::SegmentedPopulation,
    policy: &model::RuntimePolicy,
    chart: PointChart,
    objective: f64,
) -> Result<PopulationPoint> {
    let adjoint =
        information::population_laplace_nll_implicit_adjoint_gradient(plan, population, policy)
            .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        adjoint.failed_subjects.is_empty(),
        "the gradient failed for subjects {}",
        names(&adjoint.failed_subjects).join(", ")
    );
    let (_, closure, unconverged, damped) = information::population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
        plan, population, policy, None,
    )
    .map_err(anyhow::Error::msg)?;
    let fit_names = adjoint.gradient.gradient.parameters.clone();
    anyhow::ensure!(
        closure.information.parameters == fit_names,
        "the gradient's coordinates ({}) are not the Hessian's ({})",
        fit_names.join(", "),
        closure.information.parameters.join(", ")
    );
    anyhow::ensure!(
        closure.information.regularization == 0.0,
        "the observed Hessian was regularized ({}); evaluate-point reports only the exact one",
        closure.information.regularization
    );
    let gradient = adjoint.gradient.gradient.values.clone();
    let hessian = closure.information.values.clone();
    let mut unconverged_subjects = names(&unconverged);
    unconverged_subjects.extend(
        names(&adjoint.unconverged_subjects)
            .into_iter()
            .filter(|id| !names(&unconverged).contains(id)),
    );
    let damped_subjects = names(&damped);
    let (coordinates, gradient, hessian) = match chart {
        PointChart::Fit => (fit_names, gradient, hessian),
        PointChart::Natural => {
            let change = NaturalChart::of(plan)?;
            anyhow::ensure!(
                change.names.len() == fit_names.len(),
                "the natural chart has {} coordinates ({}) and the fitting chart {} ({})",
                change.names.len(),
                change.names.join(", "),
                fit_names.len(),
                fit_names.join(", ")
            );
            let (gradient, hessian) = change.pull_back(&gradient, &hessian)?;
            (change.names, gradient, hessian)
        }
    };
    Ok(PopulationPoint {
        objective,
        coordinates,
        gradient,
        hessian,
        unconverged_subjects,
        damped_subjects,
    })
}

fn names(ids: &[mantra_api::types::SubjectId]) -> Vec<String> {
    ids.iter().map(|id| id.0.clone()).collect()
}

/// The map from the fitting chart's coordinates `c` to natural values `x = phi(c)`, at the
/// point: its Jacobian `J = dx/dc` and each natural value's second derivatives in `c`. Block
/// diagonal: each structural and residual parameter on its own chart, then the covariance's free
/// cells on its log-Cholesky coordinates. In the row-major order both use, `J` is lower
/// triangular, which is what [`Self::pull_back`] solves by.
struct NaturalChart {
    names: Vec<String>,
    jacobian: Vec<Vec<f64>>,
    second: Vec<Vec<Vec<f64>>>,
}

impl NaturalChart {
    fn of(plan: &model::ExecutableModelPlan) -> Result<Self> {
        use mantra_api::manifolds::CovarianceChart;
        let parameter = |id: &model::SemanticId| {
            plan.model
                .parameters
                .iter()
                .find(|p| p.id == *id)
                .with_context(|| format!("parameter `{}` is not declared", id.0))
        };
        // Each scalar coordinate: (name, d x/d c, d2 x/d c2).
        let mut scalars: Vec<(String, f64, f64)> = Vec::new();
        for id in plan.free_fixed_parameter_ids() {
            let declared = parameter(&id)?;
            let (d1, d2, _, _) = declared.domain.coordinate_derivatives(declared.value);
            scalars.push((id.0.clone(), d1, d2));
        }
        for id in plan.free_residual_parameter_ids() {
            let declared = parameter(&id)?;
            let (d1, d2, _, _) = plan
                .residual_coordinate_domain(&id)
                .coordinate_derivatives(declared.value);
            scalars.push((id.0.clone(), d1, d2));
        }
        let entries = plan.omega_free_coordinate_entries();
        let n = scalars.len() + entries.len();
        let mut names: Vec<String> = Vec::with_capacity(n);
        let mut jacobian = vec![vec![0.0; n]; n];
        let mut second = vec![vec![vec![0.0; n]; n]; n];
        for (k, (name, d1, d2)) in scalars.iter().enumerate() {
            names.push(name.clone());
            jacobian[k][k] = *d1;
            second[k][k][k] = *d2;
        }
        if !entries.is_empty() {
            let point = plan.free_omega_chart_point().map_err(anyhow::Error::msg)?;
            let (_, omega_jacobian) = point
                .natural_lower_triangle_and_coordinate_jacobian()
                .map_err(anyhow::Error::msg)?;
            let (_, omega_second) = point
                .natural_lower_triangle_second_coordinate_derivatives()
                .map_err(anyhow::Error::msg)?;
            let free = plan.omega_free_indices();
            let offset = scalars.len();
            for (row, &(a, b)) in entries.iter().enumerate() {
                names.push(format!(
                    "omega[{},{}]",
                    plan.eta_ids[free[a]].0, plan.eta_ids[free[b]].0
                ));
                let cell = a * (a + 1) / 2 + b;
                for column in 0..entries.len() {
                    jacobian[offset + row][offset + column] = omega_jacobian[cell][column];
                    for other in 0..entries.len() {
                        second[offset + row][offset + column][offset + other] =
                            omega_second[cell][column][other];
                    }
                }
            }
        }
        for (row, values) in jacobian.iter().enumerate() {
            if values[row + 1..].iter().any(|value| *value != 0.0) {
                bail!(
                    "the natural chart's Jacobian is not triangular at `{}`; evaluate-point does \
                     not change chart there",
                    names[row]
                );
            }
            if values[row] == 0.0 || !values[row].is_finite() {
                bail!(
                    "the natural chart is singular at `{}` (d{}/dc = {}): its gradient in natural \
                     values does not exist at this point",
                    names[row],
                    names[row],
                    values[row]
                );
            }
        }
        Ok(Self {
            names,
            jacobian,
            second,
        })
    }

    /// `y` with `J^T y = v`: back substitution on the upper-triangular `J^T`.
    fn solve_transpose(&self, v: &[f64]) -> Vec<f64> {
        let n = v.len();
        let mut y = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = v[i];
            for (k, value) in y.iter().enumerate().skip(i + 1) {
                sum -= self.jacobian[k][i] * value;
            }
            y[i] = sum / self.jacobian[i][i];
        }
        y
    }

    /// The gradient and Hessian in natural values from those in the fitting chart, by the full
    /// chain rule: `g_x = J^-T g_c` and `H_x = J^-T (H_c - sum_k g_x,k d2 x_k/dc2) J^-1`, the
    /// second term being the gradient times the map's second derivative.
    fn pull_back(
        &self,
        gradient: &[f64],
        hessian: &[Vec<f64>],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let n = gradient.len();
        anyhow::ensure!(
            hessian.len() == n && hessian.iter().all(|row| row.len() == n),
            "the Hessian is not {n} x {n}"
        );
        let natural_gradient = self.solve_transpose(gradient);
        let mut middle: Vec<Vec<f64>> = hessian.to_vec();
        for (k, g) in natural_gradient.iter().enumerate() {
            for (row, second) in middle.iter_mut().zip(&self.second[k]) {
                for (value, d2) in row.iter_mut().zip(second) {
                    *value -= g * d2;
                }
            }
        }
        // A = J^-T M, column by column. For symmetric M, M J^-1 = A^T, so H = J^-T A^T: its
        // column j is J^-T applied to row j of A.
        let columns: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                let column: Vec<f64> = (0..n).map(|i| middle[i][j]).collect();
                self.solve_transpose(&column)
            })
            .collect();
        let natural: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                let row: Vec<f64> = (0..n).map(|i| columns[i][j]).collect();
                self.solve_transpose(&row)
            })
            .collect();
        // `natural[j]` is column j of H: symmetrize away rounding.
        let hessian = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| 0.5 * (natural[j][i] + natural[i][j]))
                    .collect()
            })
            .collect();
        Ok((natural_gradient, hessian))
    }
}
