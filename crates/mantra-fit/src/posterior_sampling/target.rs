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
//! `obs_i` is the subject's data given `w_i` (issue #494): on a FREM plan with the density of its
//! observed covariates, and under a population mixture the classes together, `-ln sum_k pi_k
//! exp(-obs_ik)`, the class summed out rather than sampled. The fitted class weights' coordinates end
//! `c`.
//!
//! A subject refused for zero residual variance where its density is zero (a proportional or power
//! error far in the tail; `mantra_engine::zero_variance::is_zero_density`, gate GB) gives an
//! infinite potential, not a failure. Every other evaluation failure stays one.
//!
//! A prior with a hierarchical factor (issue #379: a regularized horseshoe, a Bayesian group
//! LASSO) adds its hyperparameters `a` as a trailing block, `[c; w_1..w_N; a]`, and the slots of
//! the coefficients it covers hold the standardized `z_k` with `beta_k = z_k s_g(a) / u_k`: the
//! non-centred form, in which `z ~ N(0, I)` whatever the scales are. [`PosteriorTarget::
//! population_at`] maps a state to the chart coordinates, and every reader of a state's
//! population coordinates goes through it. The potential is the centred density's with the
//! change of variable's `-sum_k ln(s_g / u_k)`, reported in `jacobian`.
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
use mantra_information::subject_gradient::{PopulationPoint, SubjectGradientRoute};
use mantra_information::{
    subject_moving_joint_gradient_in_program, subjects_moving_joint_gradients_at, MovingBasis,
    SubjectJointGradient,
};
use mantra_model::parameter_relations::RelationTarget;
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, OdeGradientRealization, Result};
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
    /// The package's own plan, whose chart, prior and labels the population coordinates are:
    /// `plan` itself but for an occasion plan sampled in its single-level form (issue #494).
    named: &'a ExecutableModelPlan,
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    prior: BoundPopulationPrior,
    labels: Vec<String>,
    population_dimension: usize,
    latent_dimension: usize,
    /// The length of the prior's auxiliary block, which ends the state.
    auxiliary_dimension: usize,
    auxiliary_labels: Vec<String>,
    /// Whether a subject's data are more than its records' term at `B(c) w` through the plan's own
    /// pass (issue #494): a mixture's classes together, or records that read a free cell of Omega.
    /// Every evaluation then goes through [`PopulationPoint`].
    layered: bool,
    /// The lane count the runtime policy asks for (issue #362): every subject's first-order
    /// engine pass at a state is then taken in one batch, those that can share a lane pass in
    /// one. One asks for none.
    lanes: usize,
    /// The engine passes offered to lane passes, and those a lane pass computed, over every
    /// gradient this target and its clones evaluated.
    lane_passes: Arc<[std::sync::atomic::AtomicU64; 2]>,
    /// Each subject's kernel program (issue #425), kept across the gradients of this target:
    /// the plan's structure does not change between states. A clone has its own.
    programs: SubjectPrograms,
    /// What this target and its clones (a sampler's chains) ask of an installed back end at
    /// once (issue #480).
    shared: Arc<mantra_information::subject_gradient::SharedGradients<'a>>,
}

/// One kernel-program slot per subject. A gradient's subject axis takes each subject's slot on
/// one worker, so a lock is never waited on; a clone of the target (a chain) copies the slots.
#[derive(Debug, Default)]
struct SubjectPrograms(Vec<std::sync::Mutex<mantra_information::SubjectGradientProgram>>);

impl SubjectPrograms {
    fn new(subjects: usize) -> Self {
        Self((0..subjects).map(|_| Default::default()).collect())
    }
}

impl Clone for SubjectPrograms {
    fn clone(&self) -> Self {
        Self(
            self.0
                .iter()
                .map(|slot| {
                    std::sync::Mutex::new(slot.lock().expect("a subject's program").clone())
                })
                .collect(),
        )
    }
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
        Self::named_by(plan, plan, population, policy, prior, what)
    }

    /// [`Self::new`] of `plan`, the form in which `named`'s posterior is sampled: another plan of
    /// the same likelihood whose population chart coordinates are `named`'s, one for one. The
    /// prior is `named`'s, and so are the coordinates' labels.
    pub(crate) fn named_by(
        named: &'a ExecutableModelPlan,
        plan: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        prior: &PopulationPriorDocument,
        what: &str,
    ) -> Result<Self> {
        refuse_unsupported_for(plan, population, what, Consumer::PosteriorSampling)?;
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
        let resolved = Arc::new(ResolvedPopulationPrior::resolve(prior, named)?);
        resolved.refuse_for_sampling(what)?;
        let layout = crate::geometric_uncertainty::layout_of(named)?;
        let bound = BoundPopulationPrior::bind(resolved, &layout, VectorOrder::Theta)?;
        let labels = crate::geometric_uncertainty::coordinate_labels_of(named)?;
        let coordinates = coordinates_of(plan)?;
        let own = coordinates_of(named)?;
        let one_chart = own.len() == coordinates.len()
            && (own.iter().zip(&coordinates))
                .all(|(a, b)| (a - b).abs() <= 1e-12 * a.abs().max(1.0));
        if !one_chart {
            return Err(MantraError::Validation(format!(
                "{what}: the plan's population coordinates {own:?} are {coordinates:?} in the \
                 form it is sampled in"
            )));
        }
        let population_dimension = coordinates.len();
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
        let auxiliary_labels = bound.resolved_auxiliary_labels();
        Ok(Self {
            named,
            auxiliary_dimension: auxiliary_labels.len(),
            auxiliary_labels,
            plan,
            population,
            policy,
            prior: bound,
            labels,
            population_dimension,
            latent_dimension,
            layered: plan.population_mixture.is_some() || !plan.free_omega_cell_reads().is_empty(),
            lanes: mantra_engine::lane_passes::requested(policy)?,
            lane_passes: Default::default(),
            programs: SubjectPrograms::new(population.subjects.len()),
            shared: Default::default(),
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

    /// Whether a subject's data are more than its records' own term: a mixture's classes, an Omega
    /// read or a FREM block's covariates.
    pub(crate) fn has_layers(&self) -> bool {
        self.layered || self.plan.frem().is_some()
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
        self.auxiliary_offset() + self.auxiliary_dimension
    }

    /// The number of hyperparameters the prior's hierarchical factors carry, which end the state.
    pub fn auxiliary_dimension(&self) -> usize {
        self.auxiliary_dimension
    }

    /// Their labels, in the state's order.
    pub fn auxiliary_labels(&self) -> &[String] {
        &self.auxiliary_labels
    }

    fn auxiliary_offset(&self) -> usize {
        self.population_dimension + self.subjects() * self.latent_dimension
    }

    /// The state's auxiliary block.
    pub fn auxiliary_at<'s>(&self, state: &'s [f64]) -> &'s [f64] {
        &state[self.auxiliary_offset()..]
    }

    /// The state of population chart coordinates `population`, hyperparameters `auxiliary` and
    /// every latent vector at zero: the coefficients a hierarchical factor covers standardized
    /// by their scales.
    pub fn state_at(&self, population: &[f64], auxiliary: &[f64]) -> Result<Vec<f64>> {
        if population.len() != self.population_dimension
            || auxiliary.len() != self.auxiliary_dimension
        {
            return Err(MantraError::Validation(format!(
                "a posterior start of {} population coordinates and {} hyperparameters where {} \
                 and {} were expected",
                population.len(),
                auxiliary.len(),
                self.population_dimension,
                self.auxiliary_dimension
            )));
        }
        let mut state = population.to_vec();
        for (f, prior, range) in self.prior.shrinkage_factors() {
            let sd = prior.standard_deviations(&auxiliary[range])?;
            for (&i, sd) in self.prior.factor_indices(f).iter().zip(sd) {
                state[i] /= sd;
            }
        }
        state.resize(self.auxiliary_offset(), 0.0);
        state.extend_from_slice(auxiliary);
        Ok(state)
    }

    /// The hyperparameters a start takes when it has none of its own
    /// (`ShrinkagePrior::reference_auxiliary` of each hierarchical factor).
    pub fn reference_auxiliary(&self) -> Vec<f64> {
        self.prior
            .shrinkage_factors()
            .into_iter()
            .flat_map(|(_, prior, _)| prior.reference_auxiliary())
            .collect()
    }

    /// The plan's own point with every latent vector at zero.
    pub fn start(&self) -> Result<Vec<f64>> {
        self.state_at(&coordinates_of(self.plan)?, &self.reference_auxiliary())
    }

    /// The population chart coordinates of `state`.
    pub fn population_at(&self, state: &[f64]) -> Result<Vec<f64>> {
        self.check(state)?;
        let mut population = state[..self.population_dimension].to_vec();
        let auxiliary = self.auxiliary_at(state);
        for (f, prior, range) in self.prior.shrinkage_factors() {
            let sd = prior.standard_deviations(&auxiliary[range])?;
            for (&i, sd) in self.prior.factor_indices(f).iter().zip(sd) {
                population[i] *= sd;
            }
        }
        Ok(population)
    }

    /// The plan at the state's population coordinates.
    pub fn plan_at(&self, state: &[f64]) -> Result<ExecutableModelPlan> {
        apply_coordinates_of(self.plan, &self.population_at(state)?)
    }

    /// The prior's density at `state` on the state's own coordinates, and the gradient of it and
    /// of `data` (the likelihood's gradient over the chart coordinates) over the population slots
    /// and the auxiliary block.
    fn prior_at(
        &self,
        state: &[f64],
        population: &[f64],
        data: Option<&[f64]>,
    ) -> Result<(f64, f64, Vec<f64>, Vec<f64>)> {
        if self.auxiliary_dimension() == 0 {
            let (density, _) = self.prior.chart_density_with(population, &[])?;
            let mut gradient = density.gradient;
            if let Some(data) = data {
                for (g, d) in gradient.iter_mut().zip(data) {
                    *g += d;
                }
            }
            return Ok((density.prior, density.jacobian, gradient, Vec::new()));
        }
        let auxiliary = self.auxiliary_at(state);
        let (density, mut auxiliary_gradient) =
            self.prior.chart_density_with(population, auxiliary)?;
        let mut gradient = density.gradient;
        if let Some(data) = data {
            for (g, d) in gradient.iter_mut().zip(data) {
                *g += d;
            }
        }
        let mut jacobian = density.jacobian;
        for (f, prior, range) in self.prior.shrinkage_factors() {
            let scales = prior.scales(&auxiliary[range.clone()])?;
            for ((&i, &g), unit) in self
                .prior
                .factor_indices(f)
                .iter()
                .zip(prior.group_of())
                .zip(prior.units())
            {
                let sd = scales.scale[g] / unit;
                jacobian -= mantra_types::math::ln(sd);
                // d beta_k / d a_j = beta_k d ln s_g / d a_j; the change of variable adds
                // -d ln s_g / d a_j.
                let through = gradient[i] * population[i] - 1.0;
                for &(j, derivative) in &scales.log_derivatives[g] {
                    auxiliary_gradient[range.start + j] += through * derivative;
                }
                gradient[i] *= sd;
            }
        }
        Ok((density.prior, jacobian, gradient, auxiliary_gradient))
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

    /// The package's own plan: what a draw's natural values are read from.
    pub(crate) fn named(&self) -> &ExecutableModelPlan {
        self.named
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

    /// Every subject's random effects `eta_i = B(c) w_i` at `state`, by the plan's own Omega: a
    /// mixture class with a covariance of its own has others, and a stage that keeps the effects
    /// refuses such a plan.
    pub fn effects_at(&self, state: &[f64]) -> Result<Vec<Vec<f64>>> {
        let plan = self.plan_at(state)?;
        let basis = MovingBasis::for_omega(&plan)?;
        Ok((0..self.subjects())
            .map(|i| basis.eta(self.latent(state, i)))
            .collect())
    }

    /// The potential at `state`, from value-only evaluations.
    pub fn potential(&self, state: &[f64]) -> Result<PotentialParts> {
        let population = self.population_at(state)?;
        let plan = apply_coordinates_of(self.plan, &population)?;
        let indices: Vec<usize> = (0..self.subjects()).collect();
        let solver = self.policy.generic_ode_solver;
        let terms = if self.has_layers() {
            let point = PopulationPoint::new(&plan, Some(SubjectGradientRoute::Forward), solver)?;
            mantra_exec::try_map(Axis::Subject, &indices, |&i| {
                let w = self.latent(state, i);
                point
                    .subject(&self.population.subjects[i])
                    .and_then(|at| match at.observation_value(w) {
                        Err(error) if at.is_zero_density(w, &error) => Ok(f64::INFINITY),
                        other => other,
                    })
                    .map_err(|error| self.failed(i, error))
            })?
        } else {
            let basis = MovingBasis::for_omega(&plan)?;
            mantra_exec::try_map(Axis::Subject, &indices, |&i| {
                let eta = basis.eta(self.latent(state, i));
                observation_nll_at_eta_or_zero_density(
                    &plan,
                    &self.population.subjects[i],
                    &eta,
                    solver,
                )
                .map_err(|error| self.failed(i, error))
            })?
        };
        let order = self.policy.execution.reduction();
        let mut likelihood = Accumulator::scalar(order);
        for term in &terms {
            likelihood.add(term);
        }
        let (prior, jacobian, _, _) = self.prior_at(state, &population, None)?;
        Ok(PotentialParts {
            likelihood: likelihood.finish(),
            latent: self.latent_part(state),
            prior,
            jacobian,
        })
    }

    /// The potential at `state` and its gradient over the whole state, from one first-order pass
    /// per subject (`mantra_information::subject_moving_joint_gradient_in_program`).
    pub fn potential_with_gradient(&self, state: &[f64]) -> Result<PotentialWithGradient> {
        let adjoint =
            self.policy.execution.ode_gradient == OdeGradientRealization::CheckpointedAdjoint;
        if adjoint && self.latent_dimension == 0 {
            return self.potential_with_adjoint_gradient(state);
        }
        // With no hierarchical factor the state's population slots are the chart coordinates:
        // read in place, as before the auxiliary block existed (the allocation count of issue
        // #341 holds this).
        let population: std::borrow::Cow<'_, [f64]> = if self.auxiliary_dimension() == 0 {
            self.check(state)?;
            std::borrow::Cow::Borrowed(&state[..self.population_dimension])
        } else {
            std::borrow::Cow::Owned(self.population_at(state)?)
        };
        let plan = apply_coordinates_of(self.plan, &population)?;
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
        let terms = if adjoint || self.layered {
            self.point_terms(state, &plan, adjoint)?
        } else if self.lanes == 1 {
            mantra_exec::try_map(Axis::Subject, &indices, |&i| {
                let subject = &self.population.subjects[i];
                let w = self.latent(state, i);
                // The engine pass through the subject's kernel program where it has one: the
                // same bits and the same error.
                let mut program = self.programs.0[i].lock().expect("a subject's program");
                term(
                    i,
                    subject_moving_joint_gradient_in_program(
                        &plan,
                        subject,
                        w,
                        &basis,
                        solver,
                        &mut program,
                    ),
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
        // A subject of zero density makes the state's: an infinite potential, which NUTS ends
        // as a divergence, as Stan ends one at a log density of minus infinity. Its gradient is
        // never read.
        let Some(terms) = terms.into_iter().collect::<Option<Vec<_>>>() else {
            let (prior, jacobian, _, _) = self.prior_at(state, &population, None)?;
            return Ok(PotentialWithGradient {
                parts: PotentialParts {
                    likelihood: f64::INFINITY,
                    latent: self.latent_part(state),
                    prior,
                    jacobian,
                },
                gradient: vec![0.0; self.dimension()],
            });
        };
        let p = self.population_dimension;
        let k = self.latent_dimension;
        let mut joint = Accumulator::scalar(order);
        let mut population_gradient = Accumulator::vector(order, p);
        let mut gradient = vec![0.0; self.dimension()];
        for (i, term) in terms.iter().enumerate() {
            joint.add(&term.conditional_nll);
            population_gradient.add_slice(&term.theta_gradient);
            gradient[p + i * k..p + (i + 1) * k].copy_from_slice(&term.latent_gradient);
        }
        let latent = self.latent_part(state);
        let (prior, jacobian, population_gradient, auxiliary_gradient) =
            self.prior_at(state, &population, Some(&population_gradient.finish()))?;
        gradient[..p].copy_from_slice(&population_gradient);
        let offset = self.auxiliary_offset();
        gradient[offset..].copy_from_slice(&auxiliary_gradient);
        Ok(PotentialWithGradient {
            parts: PotentialParts {
                // The subjects' joint terms carry `1/2 w'w`; the observation part is what is left.
                likelihood: joint.finish() - latent,
                latent,
                prior,
                jacobian,
            },
            gradient,
        })
    }
}

impl PosteriorTarget<'_> {
    /// Refuses by name, before any draw, a run whose gradients cannot be taken as declared: a
    /// plan the checkpointed adjoint's subject gradient does not cover, and, where a back end is
    /// installed, a run whose gradients it does not take. It takes each subject's by the
    /// checkpointed adjoint on an explicit stepper, and a run that asked for a device and left
    /// its gradients on the threads would end as if it had used one (issue #480).
    pub(crate) fn check_gradients(&self, what: &str) -> Result<()> {
        let adjoint =
            self.policy.execution.ode_gradient == OdeGradientRealization::CheckpointedAdjoint;
        let installed = mantra_engine::ode_batch::is_installed();
        if installed && (self.latent_dimension == 0 || !adjoint) {
            return Err(MantraError::Unsupported(format!(
                "{what}: a device takes the gradients of a plan with random effects by \
                 `--ode-gradient checkpointed_adjoint` with the first-order method `tsit45_jet` \
                 or `vern7_jet`; this run's are not those"
            )));
        }
        if !adjoint || self.latent_dimension == 0 {
            return Ok(());
        }
        let solver = self.policy.generic_ode_solver;
        let route = Some(SubjectGradientRoute::CheckpointedAdjoint);
        PopulationPoint::new(self.plan, route, solver)?.check_batches()
    }

    /// Every subject's joint term and gradient at `state` through a [`PopulationPoint`], `None`
    /// where its data have no density there: a layered plan's, or, with `adjoint`, any plan's by the
    /// checkpointed adjoint (issue #480), one backward sweep per subject whatever the number of
    /// coordinates, on the threads or, where a back end is installed, there with the other chains'
    /// subjects. The adjoint's is the forward pass's to the solver's tolerance, not its bits, so it
    /// is taken only where it is declared.
    fn point_terms(
        &self,
        state: &[f64],
        plan: &ExecutableModelPlan,
        adjoint: bool,
    ) -> Result<Vec<Option<SubjectJointGradient>>> {
        let solver = self.policy.generic_ode_solver;
        let route = if adjoint {
            SubjectGradientRoute::CheckpointedAdjoint
        } else {
            SubjectGradientRoute::Forward
        };
        let point = PopulationPoint::new(plan, Some(route), solver)?;
        let indices: Vec<usize> = (0..self.subjects()).collect();
        let subjects = mantra_exec::try_map(Axis::Subject, &indices, |&i| {
            point
                .subject(&self.population.subjects[i])
                .map_err(|error| self.failed(i, error))
        })?;
        let results = if mantra_engine::ode_batch::is_installed() {
            let items: Vec<_> = indices
                .iter()
                .map(|&i| {
                    let subject = &self.population.subjects[i];
                    (&subjects[i], subject, self.latent(state, i))
                })
                .collect();
            point.gradients_among(&self.shared, &items)?
        } else {
            mantra_exec::map(Axis::Subject, &indices, |&i| {
                // The forward route alone reads the kernel program.
                let mut program = self.programs.0[i].lock().expect("a subject's program");
                subjects[i].joint_gradient(self.latent(state, i), &mut program)
            })
        };
        // As the plan's own pass: the first failing subject's error, in population order.
        results
            .into_iter()
            .enumerate()
            .map(|(i, result)| match result {
                Ok(term) => Ok(Some(term)),
                Err(error) if subjects[i].is_zero_density(self.latent(state, i), &error) => {
                    Ok(None)
                }
                Err(error) => Err(self.failed(i, error)),
            })
            .collect()
    }

    /// The potential of a plan with no random effect, its value from [`Self::potential`] and its
    /// records' gradient by one backward solve per subject (the checkpointed adjoint, issue #329
    /// slice 5): the forward gradient to the solver's tolerance, at a cost that does not grow with
    /// the number of coordinates. The entry point refused every other plan.
    fn potential_with_adjoint_gradient(&self, state: &[f64]) -> Result<PotentialWithGradient> {
        let parts = self.potential(state)?;
        if !parts.likelihood.is_finite() {
            return Ok(PotentialWithGradient {
                parts,
                gradient: vec![0.0; self.dimension()],
            });
        }
        let population = self.population_at(state)?;
        let plan = apply_coordinates_of(self.plan, &population)?;
        let data =
            mantra_information::checkpointed_adjoint::population_checkpointed_adjoint_gradient(
                &plan,
                self.population,
                self.policy,
            )?;
        if let Some(subject) = data.failed_subjects.first() {
            return Err(MantraError::Numerical(format!(
                "posterior potential: subject {} has no gradient",
                subject.0
            )));
        }
        let (_, _, mut gradient, auxiliary) =
            self.prior_at(state, &population, Some(&data.values))?;
        gradient.extend(auxiliary);
        Ok(PotentialWithGradient { parts, gradient })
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
