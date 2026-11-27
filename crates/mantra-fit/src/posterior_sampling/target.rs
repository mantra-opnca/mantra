//! The joint posterior on the non-centred state (issue #304, `docs/extended-inference.md`
//! section 5, "Target and state").
//!
//! The state is the population chart coordinates `c` in the closures' theta order (free fixed
//! effects, free residual parameters, Omega's free log-Cholesky coordinates) followed by each
//! subject's latent vector `w_i ~ N(0, I)`, with `eta_i = B(c) w_i` in the basis that moves with
//! Omega's chart (`mantra_information::MovingBasis`). The potential is
//!
//! ```text
//! U(c, w) = sum_i [ obs_i(theta(c), B(c) w_i) + 1/2 w_i'w_i ] - ln pi_c(c)
//! ```
//!
//! up to a constant, with no `ln|Omega|`: `eta = B w` is a change of variable with `w`'s density
//! fixed. `-ln pi_c` is the population prior written on the chart as a distribution
//! (`population_prior::sampling`): each natural-measure factor with its Jacobian.
//!
//! A subject refused for zero residual variance where its density is zero (a proportional or power
//! error far in the tail; `mantra_engine::zero_variance::is_zero_density`, gate GB) gives an
//! infinite potential, not a failure. Every other evaluation failure stays one.
//!
//! Every population sum goes through `mantra_exec::reduce::Accumulator` in subject order, and the
//! subjects run through `mantra_exec::try_map`, so the potential and its gradient are the same
//! bits at any thread count.

use crate::expectation_maximization::{refuse_unsupported_for, Consumer};
use crate::geometric_uncertainty::{apply_coordinates_of, coordinates_of};
use crate::population_prior::{
    BoundPopulationPrior, PopulationPriorDocument, ResolvedPopulationPrior, VectorOrder,
};
use mantra_data::SegmentedPopulation;
use mantra_engine::zero_variance::{is_zero_density, observation_nll_at_eta_or_zero_density};
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_information::{
    subject_moving_joint_gradient_at, subjects_moving_joint_gradients_at, MovingBasis,
    SubjectJointGradient,
};
use mantra_model::parameter_relations::RelationTarget;
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use std::sync::Arc;

/// The posterior's negative log density at a state, by part (each up to its own constant).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PotentialParts {
    /// `sum_i obs_i`: the observation terms at `eta_i = B(c) w_i`.
    pub likelihood: f64,
    /// `sum_i 1/2 w_i'w_i`: the latent vectors' standard normal density. On the centred state
    /// (Metropolis-within-Gibbs), the effects' Gaussian density
    /// `sum_i 1/2 eta_i' Omega^-1 eta_i + (N/2) ln|Omega|` instead.
    pub latent: f64,
    /// Each prior factor's own `-ln pi_f` at its values: the MAP fit's prior term.
    pub prior: f64,
    /// `-sum ln|det dv/dc|` over the natural-measure factors.
    pub jacobian: f64,
}

impl PotentialParts {
    /// The potential `U`: the four parts, summed in the order listed.
    pub fn total(&self) -> f64 {
        self.likelihood + self.latent + self.prior + self.jacobian
    }
}

/// [`PotentialParts`] and the gradient of `U` over the whole state.
#[derive(Debug, Clone, PartialEq)]
pub struct PotentialWithGradient {
    pub parts: PotentialParts,
    pub gradient: Vec<f64>,
}

/// The joint posterior of a single-level plan under a declared population prior, on the
/// non-centred state (see the module documentation).
#[derive(Debug, Clone)]
pub struct PosteriorTarget<'a> {
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    prior: BoundPopulationPrior,
    labels: Vec<String>,
    population_dimension: usize,
    latent_dimension: usize,
    /// The lane count the runtime policy asks for (issue #362): every subject's first-order
    /// engine pass at a state is then taken in one batch, those that can share a lane pass in
    /// one. One asks for none.
    lanes: usize,
    /// The engine passes offered to lane passes, and those a lane pass computed, over every
    /// gradient this target and its clones evaluated.
    lane_passes: Arc<[std::sync::atomic::AtomicU64; 2]>,
}

impl<'a> PosteriorTarget<'a> {
    /// The posterior of `plan` on `population` under `prior`. `what` names the sampler for its
    /// refusals: every plan the shared M-step is not derived for (said in a sampler's words),
    /// model-triggered events, an Omega relation, a fixed effect on the two-to-one square chart, a
    /// prior that leaves a coordinate without a density, and a prior a sampler cannot write on
    /// its chart (`docs/extended-inference.md` section 1).
    pub fn new(
        plan: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        prior: &PopulationPriorDocument,
        what: &str,
    ) -> Result<Self> {
        refuse_unsupported_for(plan, population, what, Consumer::PosteriorSampling)?;
        if !plan.model_events.is_empty() {
            return Err(MantraError::Unsupported(format!(
                "{what}: a plan with model-triggered events is not part of the posterior \
                 sampler's target: every state would decide the model's events again"
            )));
        }
        if let Some(relation) = plan
            .parameter_relations
            .iter()
            .find(|relation| matches!(relation.target, RelationTarget::Effects { .. }))
        {
            return Err(MantraError::Unsupported(format!(
                "{what}: Omega relation {} (issue #98) is not part of the posterior sampler's \
                 target",
                relation.id.0
            )));
        }
        let domain_of = |id: &mantra_model::SemanticId| {
            plan.model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .map(|parameter| parameter.domain)
        };
        if let Some(id) = plan
            .free_fixed_parameter_ids()
            .iter()
            .find(|id| domain_of(id) == Some(ParameterDomain::Nonnegative))
        {
            return Err(MantraError::Unsupported(format!(
                "{what}: `{}` is a nonnegative parameter on the square chart, which is \
                 two-to-one and whose Jacobian vanishes at zero: a sampler stepping in it would \
                 sample a different distribution",
                id.0
            )));
        }
        let resolved = Arc::new(ResolvedPopulationPrior::resolve(prior, plan)?);
        resolved.refuse_for_sampling(what)?;
        let layout = crate::read_coordinates(plan)?.layout().clone();
        let bound = BoundPopulationPrior::bind(resolved, &layout, VectorOrder::Theta)?;
        let labels = mantra_information::theta_parameter_names(plan);
        let population_dimension = coordinates_of(plan)?.len();
        if bound.dimension() != population_dimension || labels.len() != population_dimension {
            return Err(MantraError::Validation(format!(
                "{what}: the prior is bound to {} coordinates and the plan has {} ({} labels)",
                bound.dimension(),
                population_dimension,
                labels.len()
            )));
        }
        let uncovered = bound.uncovered();
        if !uncovered.is_empty() {
            let names: Vec<&str> = uncovered.iter().map(|&i| labels[i].as_str()).collect();
            return Err(MantraError::Unsupported(format!(
                "{what}: no prior factor covers {}; a sampler has no default density, so every \
                 population coordinate needs one (`docs/population-priors.md`)",
                names.join(", ")
            )));
        }
        let latent_dimension = MovingBasis::for_omega(plan)?.latent_dimension();
        Ok(Self {
            plan,
            population,
            policy,
            prior: bound,
            labels,
            population_dimension,
            latent_dimension,
            lanes: mantra_engine::lane_passes::requested(policy)?,
            lane_passes: Default::default(),
        })
    }

    /// What the runtime policy's request for lanes amounted to over every gradient this target
    /// evaluated (issue #362); `None` where no lanes were asked for.
    pub fn lane_use(&self) -> Option<crate::result::LaneUse> {
        (self.lanes > 1).then(|| crate::result::LaneUse {
            requested: self.lanes,
            passes_offered: self.lane_passes[0].load(std::sync::atomic::Ordering::Relaxed),
            passes_in_lanes: self.lane_passes[1].load(std::sync::atomic::Ordering::Relaxed),
        })
    }

    /// The population coordinates' labels, in the state's order.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The number of population coordinates, which lead the state.
    pub fn population_dimension(&self) -> usize {
        self.population_dimension
    }

    /// The number of latent coordinates per subject (more than the effects under a `same`
    /// replica, whose source's rows the basis writes in columns of their own).
    pub fn latent_dimension(&self) -> usize {
        self.latent_dimension
    }

    /// The number of subjects.
    pub fn subjects(&self) -> usize {
        self.population.subjects.len()
    }

    /// The state's length.
    pub fn dimension(&self) -> usize {
        self.population_dimension + self.subjects() * self.latent_dimension
    }

    /// The plan's own point with every latent vector at zero.
    pub fn start(&self) -> Result<Vec<f64>> {
        let mut state = coordinates_of(self.plan)?;
        state.resize(self.dimension(), 0.0);
        Ok(state)
    }

    /// The plan at the state's population coordinates.
    pub fn plan_at(&self, state: &[f64]) -> Result<ExecutableModelPlan> {
        self.check(state)?;
        apply_coordinates_of(self.plan, &state[..self.population_dimension])
    }

    /// The plan at population coordinates alone (a centred sampler's).
    pub fn plan_at_population(&self, population: &[f64]) -> Result<ExecutableModelPlan> {
        if population.len() != self.population_dimension {
            return Err(MantraError::Validation(format!(
                "{} population coordinates where {} were expected",
                population.len(),
                self.population_dimension
            )));
        }
        apply_coordinates_of(self.plan, population)
    }

    pub(crate) fn plan(&self) -> &ExecutableModelPlan {
        self.plan
    }

    pub(crate) fn population(&self) -> &SegmentedPopulation {
        self.population
    }

    pub(crate) fn policy(&self) -> &RuntimePolicy {
        self.policy
    }

    pub(crate) fn prior(&self) -> &BoundPopulationPrior {
        &self.prior
    }

    fn check(&self, state: &[f64]) -> Result<()> {
        if state.len() != self.dimension() {
            return Err(MantraError::Validation(format!(
                "a posterior state of {} coordinates where {} were expected",
                state.len(),
                self.dimension()
            )));
        }
        Ok(())
    }

    fn latent<'s>(&self, state: &'s [f64], subject: usize) -> &'s [f64] {
        let start = self.population_dimension + subject * self.latent_dimension;
        &state[start..start + self.latent_dimension]
    }

    fn latent_part(&self, state: &[f64]) -> f64 {
        let order = self.policy.execution.reduction();
        let mut sum = Accumulator::scalar(order);
        for i in 0..self.subjects() {
            sum.add(&(0.5 * self.latent(state, i).iter().map(|v| v * v).sum::<f64>()));
        }
        sum.finish()
    }

    fn failed(&self, subject: usize, error: MantraError) -> MantraError {
        MantraError::Numerical(format!(
            "posterior potential: subject {} could not be evaluated: {error}",
            self.population.subjects[subject].subject.0
        ))
    }

    /// Every subject's random effects `eta_i = B(c) w_i` at `state`.
    pub fn effects_at(&self, state: &[f64]) -> Result<Vec<Vec<f64>>> {
        let plan = self.plan_at(state)?;
        let basis = MovingBasis::for_omega(&plan)?;
        Ok((0..self.subjects())
            .map(|i| basis.eta(self.latent(state, i)))
            .collect())
    }

    /// The potential at `state`, from value-only evaluations.
    pub fn potential(&self, state: &[f64]) -> Result<PotentialParts> {
        let plan = self.plan_at(state)?;
        let basis = MovingBasis::for_omega(&plan)?;
        let indices: Vec<usize> = (0..self.subjects()).collect();
        let solver = self.policy.generic_ode_solver;
        let terms = mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            let eta = basis.eta(self.latent(state, i));
            observation_nll_at_eta_or_zero_density(
                &plan,
                &self.population.subjects[i],
                &eta,
                solver,
            )
            .map_err(|error| self.failed(i, error))
        })?;
        let order = self.policy.execution.reduction();
        let mut likelihood = Accumulator::scalar(order);
        for term in &terms {
            likelihood.add(term);
        }
        let prior = self
            .prior
            .chart_density(&state[..self.population_dimension])?;
        Ok(PotentialParts {
            likelihood: likelihood.finish(),
            latent: self.latent_part(state),
            prior: prior.prior,
            jacobian: prior.jacobian,
        })
    }

    /// The potential at `state` and its gradient over the whole state, from one first-order pass
    /// per subject (`mantra_information::subject_moving_joint_gradient_at`).
    pub fn potential_with_gradient(&self, state: &[f64]) -> Result<PotentialWithGradient> {
        let plan = self.plan_at(state)?;
        let basis = MovingBasis::for_omega(&plan)?;
        let indices: Vec<usize> = (0..self.subjects()).collect();
        let solver = self.policy.generic_ode_solver;
        // A subject of zero density has no term; any other failure stops the evaluation with the
        // first failing subject's error, in population order.
        let term = |i: usize, result: Result<SubjectJointGradient>| {
            let subject = &self.population.subjects[i];
            let w = self.latent(state, i);
            match result {
                Ok(term) => Ok(Some(term)),
                Err(error) if is_zero_density(&plan, subject, &basis.eta(w), solver, &error) => {
                    Ok(None)
                }
                Err(error) => Err(self.failed(i, error)),
            }
        };
        let terms = if self.lanes == 1 {
            mantra_exec::try_map(Axis::Subject, &indices, |&i| {
                let subject = &self.population.subjects[i];
                let w = self.latent(state, i);
                term(
                    i,
                    subject_moving_joint_gradient_at(&plan, subject, w, &basis, solver),
                )
            })?
        } else {
            // Every subject's engine pass in one batch (issue #362): the same results, each
            // subject's error included.
            let ws: Vec<&[f64]> = indices.iter().map(|&i| self.latent(state, i)).collect();
            let (results, offered, in_lanes) = subjects_moving_joint_gradients_at(
                &plan,
                &self.population.subjects,
                &ws,
                &basis,
                self.lanes,
                solver,
            );
            self.lane_passes[0].fetch_add(offered as u64, std::sync::atomic::Ordering::Relaxed);
            self.lane_passes[1].fetch_add(in_lanes as u64, std::sync::atomic::Ordering::Relaxed);
            results
                .into_iter()
                .enumerate()
                .map(|(i, result)| term(i, result))
                .collect::<Result<Vec<_>>>()?
        };
        let order = self.policy.execution.reduction();
        let p = self.population_dimension;
        let k = self.latent_dimension;
        // A subject of zero density makes the state's: an infinite potential, which NUTS ends
        // as a divergence, as Stan ends one at a log density of minus infinity. Its gradient is
        // never read.
        let Some(terms) = terms.into_iter().collect::<Option<Vec<_>>>() else {
            let prior = self.prior.chart_density(&state[..p])?;
            return Ok(PotentialWithGradient {
                parts: PotentialParts {
                    likelihood: f64::INFINITY,
                    latent: self.latent_part(state),
                    prior: prior.prior,
                    jacobian: prior.jacobian,
                },
                gradient: vec![0.0; self.dimension()],
            });
        };
        let mut joint = Accumulator::scalar(order);
        let mut population_gradient = Accumulator::vector(order, p);
        let mut gradient = vec![0.0; self.dimension()];
        for (i, term) in terms.iter().enumerate() {
            joint.add(&term.conditional_nll);
            population_gradient.add_slice(&term.theta_gradient);
            gradient[p + i * k..p + (i + 1) * k].copy_from_slice(&term.latent_gradient);
        }
        let latent = self.latent_part(state);
        let prior = self.prior.chart_density(&state[..p])?;
        for (g, (data, prior)) in gradient
            .iter_mut()
            .zip(population_gradient.finish().iter().zip(&prior.gradient))
        {
            *g = data + prior;
        }
        Ok(PotentialWithGradient {
            parts: PotentialParts {
                // The subjects' joint terms carry `1/2 w'w`; the observation part is what is left.
                likelihood: joint.finish() - latent,
                latent,
                prior: prior.prior,
                jacobian: prior.jacobian,
            },
            gradient,
        })
    }
}

impl crate::posterior_sampling::nuts::Potential for PosteriorTarget<'_> {
    fn dimension(&self) -> usize {
        PosteriorTarget::dimension(self)
    }

    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        let evaluated = PosteriorTarget::potential_with_gradient(self, q)?;
        Ok((evaluated.parts.total(), evaluated.gradient))
    }
}
