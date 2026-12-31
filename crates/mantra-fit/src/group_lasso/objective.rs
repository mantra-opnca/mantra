//! The production population objective as a function of the plan's free chart coordinates, with
//! each subject's term, gradient and Hessian (issue #318): what a penalized fit, a fold's training
//! objective and a held-out subject's score are all read from.
//!
//! The value is the population evaluation's (`LaplaceContinuous`), each subject seeded from a
//! mode the caller supplies; the gradient and Hessian are
//! `mantra_information::population_laplace_nll_implicit_function_theorem_closure`'s per-subject
//! contributions. The coordinates are `geometric_uncertainty`'s (`coordinates_of`: fixed effects,
//! residual parameters, Omega). The last point evaluated is kept, so a value asked for after its
//! derivatives costs nothing. A point at which any subject has no term has no value.
//!
//! Under a population mixture a subject's term is the class-marginalized one, its derivatives the
//! class-marginalized closure's with the fitted class weights' coordinates last (issue #494). Each
//! class's mode search then starts at the prior mean: the seeds hold one mode per subject, which
//! is another class's mode for every class but one.

use std::sync::{Arc, Mutex};

use mantra_data::SegmentedPopulation;
use mantra_engine::{evaluate_population_with_cache, SubjectModeCache};
use mantra_information::{
    mixture_hessian_with_weight_coordinates, mixture_weight_coordinate_names,
    population_laplace_nll_implicit_function_theorem_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
};
use mantra_model::chart_coordinate::ChartCoordinate;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::geometric_uncertainty::{apply_coordinates_of, chart_coordinates_of, coordinates_of};

/// Each subject's term at one point, in sorted subject order; the derivatives are empty unless
/// they were asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectTerms {
    key: Vec<u64>,
    pub values: Vec<f64>,
    pub gradients: Vec<Vec<f64>>,
    pub hessians: Vec<Vec<Vec<f64>>>,
}

impl SubjectTerms {
    pub fn has_derivatives(&self) -> bool {
        !self.gradients.is_empty()
    }
}

/// The derivatives' coordinate labels, and each subject's gradient and Hessian contributions.
struct Derivatives {
    labels: Vec<String>,
    gradients: Vec<(String, Vec<f64>)>,
    hessians: Vec<(String, Vec<Vec<f64>>)>,
}

fn derivatives(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    seeds: Option<&SubjectModeCache>,
) -> Result<Derivatives> {
    if plan.population_mixture.is_none() {
        let (gradient, hessian) = population_laplace_nll_implicit_function_theorem_closure_cached(
            plan, population, policy, seeds,
        )?;
        return Ok(Derivatives {
            labels: gradient.gradient.parameters,
            gradients: gradient
                .subjects
                .into_iter()
                .map(|share| (share.subject.0, share.values))
                .collect(),
            hessians: hessian
                .subjects
                .into_iter()
                .map(|share| (share.subject.0, share.values))
                .collect(),
        });
    }
    let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
        plan, population, policy, None,
    )?;
    let hessian = mixture_hessian_with_weight_coordinates(plan, population, &closure)?;
    let mut labels = closure.gradient.gradient.parameters;
    let mut gradients: Vec<(String, Vec<f64>)> = closure
        .gradient
        .subjects
        .into_iter()
        .map(|share| (share.subject.0, share.values))
        .collect();
    if let Some(weight) = closure.weight {
        labels.extend(mixture_weight_coordinate_names(plan));
        let scores: std::collections::BTreeMap<String, Vec<f64>> = weight
            .subject_scores
            .into_iter()
            .map(|share| (share.subject.0, share.values))
            .collect();
        for (subject, values) in &mut gradients {
            values.extend(scores.get(subject).ok_or_else(|| {
                MantraError::Numerical(format!("subject {subject} has no class-weight score"))
            })?);
        }
    }
    Ok(Derivatives {
        labels,
        gradients,
        hessians: hessian
            .subjects
            .into_iter()
            .map(|share| (share.subject.0, share.values))
            .collect(),
    })
}

/// The production objective of one plan on one population.
pub struct ProductionObjective {
    plan: ExecutableModelPlan,
    population: SegmentedPopulation,
    policy: RuntimePolicy,
    seeds: SubjectModeCache,
    labels: Vec<String>,
    coordinates: Vec<ChartCoordinate>,
    base: Vec<f64>,
    subjects: Vec<String>,
    last: Mutex<Option<Arc<SubjectTerms>>>,
}

impl ProductionObjective {
    /// The objective of `plan`; `seeds` holds the conditional modes each evaluation starts from.
    pub fn new(
        plan: ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
        seeds: SubjectModeCache,
    ) -> Result<Self> {
        let base = coordinates_of(&plan)?;
        // The closure names its coordinates, in the order `coordinates_of` writes them.
        let labels = derivatives(&plan, population, policy, Some(&seeds))?.labels;
        let coordinates = chart_coordinates_of(&plan);
        if labels.len() != base.len() || coordinates.len() != base.len() {
            return Err(MantraError::Validation(format!(
                "the production objective's {} derivative coordinates are not the plan's {} free \
                 ones",
                labels.len(),
                base.len()
            )));
        }
        let mut subjects: Vec<String> = population
            .subjects
            .iter()
            .map(|subject| subject.subject.0.clone())
            .collect();
        subjects.sort();
        Ok(Self {
            plan,
            population: population.clone(),
            policy: policy.clone(),
            seeds,
            labels,
            coordinates,
            base,
            subjects,
            last: Mutex::new(None),
        })
    }

    /// What each coordinate moves, and how.
    pub fn coordinates(&self) -> &[ChartCoordinate] {
        &self.coordinates
    }

    /// The coordinates' labels, for a report.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The plan's coordinates as it was given.
    pub fn base(&self) -> &[f64] {
        &self.base
    }

    /// Subject ids, sorted: the order of every per-subject list.
    pub fn subjects(&self) -> &[String] {
        &self.subjects
    }

    /// Every subject's term at the coordinates `theta`, with its derivatives when asked, each
    /// mode search started from the seeds the objective was built with: a function of `theta`
    /// alone, which callers on several threads may share.
    pub fn terms(
        &self,
        theta: &[f64],
        derivatives: bool,
    ) -> std::result::Result<Arc<SubjectTerms>, String> {
        let key: Vec<u64> = theta.iter().map(|v| v.to_bits()).collect();
        if let Some(last) = self.last.lock().expect("the last evaluation").as_ref() {
            if last.key == key && (last.has_derivatives() || !derivatives) {
                return Ok(last.clone());
            }
        }
        let (terms, _) = self.compute(key, theta, derivatives, &self.seeds)?;
        let terms = Arc::new(terms);
        *self.last.lock().expect("the last evaluation") = Some(terms.clone());
        Ok(terms)
    }

    /// The terms at `theta` with every mode search started from `seeds`, and the modes found.
    /// Far from the point the seeds were solved at, a search from them can end where a subject's
    /// conditional Hessian has no factor, and so no Laplace term (issue #276); such a point is
    /// searched once more from the prior mean before it is refused.
    fn compute(
        &self,
        key: Vec<u64>,
        theta: &[f64],
        derivatives: bool,
        seeds: &SubjectModeCache,
    ) -> std::result::Result<(SubjectTerms, SubjectModeCache), String> {
        let plan = apply_coordinates_of(&self.plan, theta).map_err(|e| e.to_string())?;
        let seeds = plan.population_mixture.is_none().then_some(seeds);
        let from_seeds =
            evaluate_population_with_cache(&plan, &self.population, &self.policy, seeds);
        let (evaluation, seeds) = match from_seeds {
            Ok(evaluation) => (evaluation, seeds),
            Err(seeded) => (
                evaluate_population_with_cache(&plan, &self.population, &self.policy, None)
                    .map_err(|_| seeded.to_string())?,
                None,
            ),
        };
        let mut modes = SubjectModeCache::new();
        for subject in &evaluation.subjects {
            modes.record(subject.subject.clone(), subject.eta.clone());
        }
        let position = |id: &str| self.subjects.iter().position(|s| s == id);
        let n = self.subjects.len();
        let mut values = vec![f64::NAN; n];
        for subject in &evaluation.subjects {
            if let Some(i) = position(&subject.subject.0) {
                values[i] = subject.laplace_nll;
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("a subject has no finite term".into());
        }
        let (mut gradients, mut hessians) = (Vec::new(), Vec::new());
        if derivatives {
            let shares = self::derivatives(&plan, &self.population, &self.policy, seeds)
                .map_err(|e| e.to_string())?;
            gradients = vec![Vec::new(); n];
            hessians = vec![Vec::new(); n];
            for (subject, values) in shares.gradients {
                if let Some(i) = position(&subject) {
                    gradients[i] = values;
                }
            }
            for (subject, values) in shares.hessians {
                if let Some(i) = position(&subject) {
                    hessians[i] = values;
                }
            }
            if gradients.iter().any(Vec::is_empty) || hessians.iter().any(Vec::is_empty) {
                return Err("a subject has no derivative contribution".into());
            }
        }
        Ok((
            SubjectTerms {
                key,
                values,
                gradients,
                hessians,
            },
            modes,
        ))
    }
}

/// The objective read along one iteration (a penalized fit, or a path of them warm-started in
/// turn): every mode search starts from the modes of the last point evaluated with derivatives,
/// which is the point a solver adopted, as every fitter's searches do. A trial read for its value
/// alone moves no seed, so a trial and its adoption are the same evaluation. From the objective's
/// own seeds alone, a path that had moved far from them lost its line search to subjects whose
/// search ended where the conditional Hessian has no factor (`validation/covariates_bayesian`).
/// One iteration owns one of these, so its terms are a function of the points it adopted and of
/// nothing another thread does.
pub struct FollowedObjective<'a> {
    objective: &'a ProductionObjective,
    seeds: Mutex<SubjectModeCache>,
    last: Mutex<Option<Arc<SubjectTerms>>>,
}

impl<'a> FollowedObjective<'a> {
    pub fn new(objective: &'a ProductionObjective) -> Self {
        Self {
            objective,
            seeds: Mutex::new(objective.seeds.clone()),
            last: Mutex::new(None),
        }
    }

    /// The objective followed.
    pub fn objective(&self) -> &'a ProductionObjective {
        self.objective
    }

    /// Every subject's term at `theta`, with its derivatives when asked.
    pub fn terms(
        &self,
        theta: &[f64],
        derivatives: bool,
    ) -> std::result::Result<Arc<SubjectTerms>, String> {
        let key: Vec<u64> = theta.iter().map(|v| v.to_bits()).collect();
        if let Some(last) = self.last.lock().expect("the last evaluation").as_ref() {
            if last.key == key && (last.has_derivatives() || !derivatives) {
                return Ok(last.clone());
            }
        }
        let seeds = self.seeds.lock().expect("the seeds").clone();
        let (terms, modes) = self.objective.compute(key, theta, derivatives, &seeds)?;
        if derivatives {
            *self.seeds.lock().expect("the seeds") = modes;
        }
        let terms = Arc::new(terms);
        *self.last.lock().expect("the last evaluation") = Some(terms.clone());
        Ok(terms)
    }
}
