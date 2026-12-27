//! The exact backend of the methods on a bank (`docs/postre.md` section 7, "Exact LASSO"): the
//! production objective, `LaplaceContinuous`, of a structure's package at any coefficients and
//! any value of every other free parameter, with its exact gradient and Hessian. It is the
//! bank's objectives' counterpart with a model evaluation at every point, so the same LASSO and
//! AALASSO code, with the same penalty, grid, folds and rule, runs as the conventional
//! fit-and-refit methods: the **exact LASSO** and the **exact AALASSO**, what the draw LASSO and
//! draw AALASSO are compared with.
//!
//! The argument is `x = [coefficients; every other free chart coordinate]` (fixed effects,
//! residual parameters and Omega, in `mantra_fit::geometric_uncertainty`'s order): nothing is
//! held that the base fit did not hold. The objective is `mantra_fit::group_lasso`'s
//! `ProductionObjective` (the population evaluation's value, each subject seeded from its
//! base-fit mode, with the implicit-function-theorem closure's exact gradient and Hessian), whose
//! per-subject terms also give a fold's training objective and each held-out subject's term from
//! one evaluation. A point at which any subject has no term has no value.

use mantra_data::SegmentedPopulation;
use mantra_engine::SubjectModeCache;
use mantra_fit::group_lasso::ProductionObjective;
use mantra_fit::FitResult;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::bank::{AxisKind, BankAxis};
use crate::candidates::{Column, Dictionary};
use crate::objective::{structure_package, BankObjective, RecycledEvaluation, SupportExit};

/// The Newton decrement at or below which an exact fit is stationary: each evaluation's
/// conditional modes are solved to the engine's tolerance, which leaves the objective this much
/// evaluation error.
pub const EXACT_STATIONARITY_TOLERANCE: f64 = 1e-4;

/// The full structure's plan and what maps the methods' argument onto its coordinates.
pub struct ExactBackend {
    /// The production objective of the full structure's plan (`mantra_fit::group_lasso`).
    objective: ProductionObjective,
    /// The coordinate of each column of the full structure.
    coefficient_index: Vec<usize>,
    /// Every other coordinate, in the plan's order.
    nuisance_index: Vec<usize>,
    /// The nuisance coordinates as axes (label, chart and base value), for the methods' reports.
    pub axes: Vec<BankAxis>,
}

impl ExactBackend {
    pub fn new(
        package: &ModelPackage,
        fit: &FitResult,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        dictionary: &Dictionary,
    ) -> Result<Self> {
        let full = dictionary.full();
        let columns = dictionary.columns(&full);
        let structure = structure_package(
            package,
            &fit.model,
            dictionary,
            &full,
            &vec![0.0; columns.len()],
        )?;
        let plan =
            mantra_fit::uncertainty::compile_with_held(&structure, fit.held.as_ref(), population)?;
        crate::bank::refuse_mixture(&plan, "the exact backend (`--exact`)")?;
        let mut seeds = SubjectModeCache::new();
        for subject in &fit.population_evaluation.subjects {
            seeds.record(subject.subject.clone(), subject.eta.clone());
        }
        let objective = ProductionObjective::new(plan, population, policy, seeds)?;
        let (labels, base) = (objective.labels().to_vec(), objective.base().to_vec());
        // A coefficient's coordinate is its parameter id (a real-domain parameter on the
        // identity chart).
        let coefficient_index = columns
            .iter()
            .map(|c| {
                let id = &dictionary.groups[c.group].forms[c.form].coefficients[c.function];
                labels.iter().position(|label| label == id).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "the coefficient `{id}` is not a free coordinate of the full structure"
                    ))
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        let nuisance_index: Vec<usize> = (0..base.len())
            .filter(|k| !coefficient_index.contains(k))
            .collect();
        let axes = nuisance_index
            .iter()
            .map(|&k| {
                let label = &labels[k];
                let chart = if let Some(rest) = label.strip_prefix("omega_log_cholesky_") {
                    match rest.split_once('_') {
                        Some((a, b)) if a == b => "log_cholesky_diagonal",
                        _ => "log_cholesky_lower",
                    }
                } else if label.starts_with("log_") {
                    "log"
                } else {
                    "identity"
                };
                BankAxis {
                    kind: AxisKind::Shared,
                    population: label.clone(),
                    individual_parameter: String::new(),
                    effect: None,
                    moves_with: Vec::new(),
                    coordinate: label.clone(),
                    chart: chart.into(),
                    base: base[k],
                }
            })
            .collect();
        Ok(Self {
            objective,
            coefficient_index,
            nuisance_index,
            axes,
        })
    }
}

/// The exact objective over one structure, summed over some subjects.
pub struct ExactObjective<'a> {
    backend: &'a ExactBackend,
    dictionary: &'a Dictionary,
    columns: Vec<Column>,
    /// The plan coordinate of each of the structure's coefficients.
    index: Vec<usize>,
    subjects: Option<Vec<usize>>,
    /// The production objective as this iteration follows it: mode searches seeded from the
    /// last adopted point's modes.
    followed: mantra_fit::group_lasso::FollowedObjective<'a>,
}

impl<'a> ExactObjective<'a> {
    pub fn new(backend: &'a ExactBackend, dictionary: &'a Dictionary, structure: &[usize]) -> Self {
        let columns = dictionary.columns(structure);
        let full = dictionary.columns(&dictionary.full());
        // A structure's column is the full structure's column of its group and function (a
        // group's simpler form shares its first coefficients with none of the richer one's, so
        // only the richest form's are free coordinates).
        let index = columns
            .iter()
            .map(|c| {
                let k = full
                    .iter()
                    .position(|f| (f.group, f.form, f.function) == (c.group, c.form, c.function))
                    .expect("the exact objective reads each group at its richest form");
                backend.coefficient_index[k]
            })
            .collect();
        Self {
            backend,
            dictionary,
            columns,
            index,
            subjects: None,
            followed: mantra_fit::group_lasso::FollowedObjective::new(&backend.objective),
        }
    }

    pub fn over(mut self, subjects: Vec<usize>) -> Self {
        self.subjects = Some(subjects);
        self
    }

    /// The plan's coordinates and this argument's index of each.
    fn theta(&self, x: &[f64]) -> (Vec<f64>, Vec<usize>) {
        let mut theta = self.backend.objective.base().to_vec();
        let mut order = self.index.clone();
        order.extend(&self.backend.nuisance_index);
        for (value, &k) in x.iter().zip(&order) {
            theta[k] = *value;
        }
        (theta, order)
    }

    fn exit(&self) -> SupportExit {
        SupportExit {
            augmentation_required: 0,
            refit_required: self.backend.objective.subjects().len(),
            first_subject: 0,
        }
    }

    fn list(&self) -> Vec<usize> {
        self.subjects
            .clone()
            .unwrap_or_else(|| (0..self.backend.objective.subjects().len()).collect())
    }
}

impl BankObjective for ExactObjective<'_> {
    fn dimension(&self) -> usize {
        self.index.len() + self.backend.nuisance_index.len()
    }

    fn coefficients(&self) -> usize {
        self.index.len()
    }

    fn evaluate(&self, x: &[f64]) -> std::result::Result<RecycledEvaluation, SupportExit> {
        let (theta, order) = self.theta(x);
        let at = self.followed.terms(&theta, true).map_err(|_| self.exit())?;
        let n = order.len();
        let mut value = 0.0;
        let mut gradient = vec![0.0; n];
        let mut hessian = vec![vec![0.0; n]; n];
        for i in self.list() {
            value += at.values[i];
            for (a, &ka) in order.iter().enumerate() {
                gradient[a] += at.gradients[i][ka];
                for (b, &kb) in order.iter().enumerate() {
                    hessian[a][b] += at.hessians[i][ka][kb];
                }
            }
        }
        Ok(RecycledEvaluation {
            value,
            gradient,
            hessian,
        })
    }

    fn value(&self, x: &[f64]) -> std::result::Result<f64, SupportExit> {
        let (theta, _) = self.theta(x);
        let at = self
            .followed
            .terms(&theta, false)
            .map_err(|_| self.exit())?;
        Ok(self.list().into_iter().map(|i| at.values[i]).sum())
    }

    fn held_out(&self, x: &[f64], i: usize) -> Option<f64> {
        let (theta, _) = self.theta(x);
        self.followed
            .terms(&theta, false)
            .ok()
            .map(|at| at.values[i])
    }

    fn stationarity_tolerance(&self) -> f64 {
        EXACT_STATIONARITY_TOLERANCE
    }

    fn columns(&self) -> &[Column] {
        &self.columns
    }

    fn dictionary(&self) -> &Dictionary {
        self.dictionary
    }
}
