//! One subject's joint-density gradient by a named route (issues #55 and #177).
//!
//! An EM, a variational or an alternating update of the shared parameters needs only the first
//! order of `J(theta, c, w) = f(theta, B(c) w) + 0.5 w'w` at given latent vectors, never a mode's
//! or a log-determinant's derivatives. Three exact passes give it, and which one ran is part of the
//! result that used it:
//!
//! - `forward`: the engine's first-order joint pass, one tangent per coordinate, through the
//!   subject's kernel program where it has one ([`subject_moving_joint_gradient_in_program`]);
//! - `network_reverse`: the same pass on the plan's network reduction, whose carrier holds each
//!   call output's perturbation instead of the weights, and one reverse sweep per output for the
//!   weights. It exists where every call is evaluated once per subject;
//! - `checkpointed_adjoint`: one backward solve of a `generic_ode` whatever the number of
//!   coordinates: over `bdf`'s checkpoints, or, where the first-order method is `tsit45_jet` or
//!   `vern7_jet`, the transpose of that stepper's accepted steps. It agrees with the forward pass
//!   to the solver's tolerance, not to its bits, so it is taken only where it is asked for.
//!
//! `f` is the subject's observation term, and three kinds of plan add to it (issue #494), on every
//! route:
//!
//! - a **FREM** plan, the density of the subject's observed covariates given `w` (`frem_term`);
//! - a **population mixture**, the classes together: `f = -ln sum_k pi_k exp(-f_k(theta, B_k w))`,
//!   the class summed out and not drawn. The classes share `w ~ N(0, I)`, so a class with a
//!   covariance of its own reads it through its own factor. The fitted class weights' chart
//!   coordinates follow `(theta, c)`. A class under which the records have no density adds nothing;
//! - a plan that **reads a free cell of Omega**, whose records' derivative with respect to the cell is
//!   folded onto Omega's chart (`omega_cell_fold`).
//!
//! [`subject_moving_joint_gradient_in_program`]: crate::subject_moving_joint_gradient_in_program

use mantra_data::SubjectEvents;
use mantra_engine::contracted_adjoint::ExplicitAdjoint;
use mantra_model::networks::{output_slot_derivatives, NetworkReduction, WeightSlot};
use mantra_model::{
    DualNumber, ExecutableModelPlan, GenericOdeSolverPolicy, MixtureWeights, SecondOrderDual,
};
use mantra_types::{math, MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;

use crate::log_sum_exp_mixture::log_sum_exp_mixture;
use crate::mixture_information::{mask_theta_vector, mixture_class_omega_override_segment};
use crate::omega_cell_fold::OmegaCellFold;
use crate::population_conditional_nll_closure::{
    compose_moving_gradient, OmegaPrecomputedDerivatives, SubjectGradientProgram,
    SubjectJointGradient,
};
use crate::MovingBasis;

/// The pass a subject's joint gradient is taken by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubjectGradientRoute {
    Forward,
    NetworkReverse,
    CheckpointedAdjoint,
}

impl SubjectGradientRoute {
    pub fn name(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::NetworkReverse => "network_reverse",
            Self::CheckpointedAdjoint => "checkpointed_adjoint",
        }
    }
}

/// One term of a subject's density at a [`PopulationPoint`]: the plan's, or one class's of its
/// population mixture.
struct Part<'a> {
    model: Cow<'a, ExecutableModelPlan>,
    /// Where the plan reads a free cell of Omega: the plan with the cells as coordinates, and the
    /// fold of their derivatives.
    fold: Option<OmegaCellFold>,
    basis: MovingBasis,
    reduction: Option<NetworkReduction>,
    /// The checkpointed adjoint's sweep where the first-order method is an explicit stepper.
    explicit: Option<ExplicitAdjoint>,
    /// Every parameter's value, for the reverse sweep's weights; empty on the other routes.
    values: BTreeMap<SemanticId, f64>,
    /// `ln pi_k`; zero without a mixture.
    log_weight: f64,
    /// Omega's chart coordinates where the class has a covariance of its own: they do not move it.
    omega_override: Option<Range<usize>>,
}

impl<'a> Part<'a> {
    fn new(model: Cow<'a, ExecutableModelPlan>) -> Result<Self> {
        let fold = if model.free_omega_cell_reads().is_empty() {
            None
        } else {
            OmegaCellFold::new(&model, &OmegaPrecomputedDerivatives::for_omega(&model)?)?
        };
        Ok(Self {
            basis: MovingBasis::for_omega(&model)?,
            model,
            fold,
            reduction: None,
            explicit: None,
            values: BTreeMap::new(),
            log_weight: 0.0,
            omega_override: None,
        })
    }

    /// The plan the passes run on.
    fn plan(&self) -> &ExecutableModelPlan {
        self.fold.as_ref().map_or(&*self.model, |fold| &fold.plan)
    }
}

/// The classes of a mixture at a [`PopulationPoint`].
struct Classes {
    /// `pi_k`.
    weights: Vec<f64>,
    /// `d pi_k / d a_j` over the fitted weights' chart coordinates; empty rows where the weights
    /// are declared.
    chart: Vec<Vec<f64>>,
}

/// A plan's joint-gradient pass at one point of its shared parameters: the route, and what the
/// route reads of the whole population (the network reduction, the moving basis).
pub struct PopulationPoint<'a> {
    model: &'a ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
    route: SubjectGradientRoute,
    /// One, or one a class.
    parts: Vec<Part<'a>>,
    classes: Option<Classes>,
}

impl<'a> PopulationPoint<'a> {
    /// `model` under `route`, or, with none given, under the structural choice: `network_reverse`
    /// where the plan has a network reduction, `forward` otherwise. A route the plan cannot take
    /// is refused by name; nothing falls back.
    pub fn new(
        model: &'a ExecutableModelPlan,
        route: Option<SubjectGradientRoute>,
        solver: GenericOdeSolverPolicy,
    ) -> Result<Self> {
        let (mut parts, classes) = Self::parts(model)?;
        let mut reductions = Vec::with_capacity(parts.len());
        for part in &parts {
            reductions.push(match route {
                Some(SubjectGradientRoute::NetworkReverse) => {
                    Some(part.plan().network_reduction()?.map_err(|why| {
                        MantraError::Unsupported(format!(
                            "the network_reverse subject gradient does not apply to this plan: {}",
                            why.0
                        ))
                    })?)
                }
                None if part.plan().has_network_weights() => part.plan().network_reduction()?.ok(),
                _ => None,
            });
        }
        let reduced = reductions.iter().all(Option::is_some);
        let route = route.unwrap_or(if reduced {
            SubjectGradientRoute::NetworkReverse
        } else {
            SubjectGradientRoute::Forward
        });
        for (part, reduction) in parts.iter_mut().zip(reductions) {
            if route == SubjectGradientRoute::CheckpointedAdjoint
                && ExplicitAdjoint::is_declared(solver)
            {
                part.explicit = Some(ExplicitAdjoint::new(part.plan(), solver)?);
            }
            if reduced {
                part.values = part
                    .plan()
                    .model
                    .parameters
                    .iter()
                    .map(|p| (p.id.clone(), p.value))
                    .collect();
                part.reduction = reduction;
            }
        }
        Ok(Self {
            model,
            solver,
            route,
            parts,
            classes,
        })
    }

    fn parts(model: &'a ExecutableModelPlan) -> Result<(Vec<Part<'a>>, Option<Classes>)> {
        let mixture = model
            .population_mixture
            .as_ref()
            .filter(|_| model.binding.resolved_mixture_class.is_empty());
        let Some(mixture) = mixture else {
            return Ok((vec![Part::new(Cow::Borrowed(model))?], None));
        };
        let weights = mixture.weights.values().to_vec();
        let chart = if matches!(mixture.weights, MixtureWeights::Fit { .. }) {
            mantra_manifolds::ProbabilitySimplexPoint::new(weights.clone())?
                .coordinate_jacobian()?
        } else {
            vec![Vec::new(); weights.len()]
        };
        let mut parts = Vec::with_capacity(weights.len());
        for (class, weight) in mixture.classes.iter().zip(&weights) {
            let mut part = Part::new(Cow::Owned(mantra_engine::bind_mixture_class(model, class)?))?;
            part.log_weight = math::ln(*weight);
            part.omega_override = mixture_class_omega_override_segment(model, class);
            parts.push(part);
        }
        let dimension = parts[0].basis.latent_dimension();
        if let Some(at) = (parts.iter()).position(|part| part.basis.latent_dimension() != dimension)
        {
            return Err(MantraError::Unsupported(format!(
                "mixture class {} has a covariance of its own written over {} latent coordinates \
                 where class {} has {dimension}; the classes of a subject share one latent vector",
                mixture.classes[at].id.0,
                parts[at].basis.latent_dimension(),
                mixture.classes[0].id.0,
            )));
        }
        Ok((parts, Some(Classes { weights, chart })))
    }

    /// Refuses by name, before any work, a point whose gradients the installed back end does not
    /// take ([`Self::gradients_together`]). Nothing is refused where none is installed.
    pub fn check_batches(&self) -> Result<()> {
        if !mantra_engine::ode_batch::is_installed() {
            return Ok(());
        }
        if self.classes.is_some() {
            return Err(MantraError::Unsupported(
                "a device takes a batch of subject gradients of one plan, and each class of a \
                 population mixture is a plan of its own; `--device cpu` takes them"
                    .into(),
            ));
        }
        if self.parts[0].explicit.is_none() {
            return Err(MantraError::Unsupported(format!(
                "a device takes subject gradients by the `checkpointed_adjoint` route with the \
                 first-order method `tsit45_jet` or `vern7_jet`; this run's are by `{}`",
                self.route.name()
            )));
        }
        mantra_engine::contracted_adjoint::batch::check(self.parts[0].plan(), self.solver)
    }

    /// [`SubjectPoint::joint_gradient`] of every item in order, taken together at the installed
    /// back end, or `None` where none is installed.
    pub fn gradients_together(
        &self,
        items: &[(&SubjectPoint<'_>, Vec<f64>)],
    ) -> Result<Option<Vec<Result<SubjectJointGradient>>>> {
        self.check_batches()?;
        let part = &self.parts[0];
        let etas: Vec<Vec<f64>> = items.iter().map(|(_, w)| part.basis.eta(w)).collect();
        let asked: Vec<_> = items
            .iter()
            .zip(&etas)
            .map(|((at, _), eta)| (at.plan(), at.subject, eta.as_slice()))
            .collect();
        let Some(found) =
            mantra_engine::contracted_adjoint::batch::gradients(part.plan(), self.solver, &asked)
        else {
            return Ok(None);
        };
        let composed = found?.into_iter().zip(items).map(|(found, (at, w))| {
            let (value, gradient) = found?;
            at.seats[0].compose(w, value, &gradient)
        });
        Ok(Some(composed.collect()))
    }

    /// [`Self::gradients_together`] for a caller that is one of several asking at once, each at a
    /// point of its own (a sampler's chains): `shared` sends what they ask to the back end
    /// together. Each item names its subject once more, for as long as `shared` may hold it. The
    /// same results whoever asks beside it.
    pub fn gradients_among<'p>(
        &self,
        shared: &SharedGradients<'p>,
        items: &[(&SubjectPoint<'_>, &'p SubjectEvents, &[f64])],
    ) -> Result<Vec<Result<SubjectJointGradient>>> {
        self.check_batches()?;
        let part = &self.parts[0];
        let asked = items
            .iter()
            .map(|(at, subject, w)| (at.plan().clone(), *subject, part.basis.eta(w)))
            .collect();
        let found = shared.ask(part.plan(), self.solver, asked)?;
        let composed = found.into_iter().zip(items).map(|(found, (at, _, w))| {
            let (value, gradient) = found?;
            at.seats[0].compose(w, value, &gradient)
        });
        Ok(composed.collect())
    }

    pub fn route(&self) -> SubjectGradientRoute {
        self.route
    }

    /// The basis of the plan's Omega; a mixture class with a covariance of its own has another.
    pub fn basis(&self) -> &MovingBasis {
        &self.parts[0].basis
    }

    /// `subject` at this point, its covariates bound once for every latent vector asked of it.
    /// Under a mixture it has the classes it can be of (`mantra_engine::frem::admissible_classes`).
    pub fn subject<'s>(&'s self, subject: &'s SubjectEvents) -> Result<SubjectPoint<'s>> {
        let bind = |plan| mantra_engine::covariates::bind_subject_covariates(plan, subject);
        let admissible = match &self.classes {
            Some(_) => mantra_engine::frem::admissible_classes(self.model, subject)?,
            None => vec![0],
        };
        let seats = admissible
            .into_iter()
            .map(|class| {
                let part = &self.parts[class];
                Ok(Seat {
                    class,
                    part,
                    bound: bind(part.plan())?,
                    reduced: match &part.reduction {
                        Some(reduction) => bind(&reduction.plan)?,
                        None => None,
                    },
                })
            })
            .collect::<Result<_>>()?;
        Ok(SubjectPoint {
            point: self,
            subject,
            seats,
        })
    }
}

/// An item of [`SharedGradients`]: a subject under its bound plan at its random effects.
type Asked<'p> = (ExecutableModelPlan, &'p SubjectEvents, Vec<f64>);

type Found = Vec<Result<(f64, Vec<f64>)>>;

#[derive(Default)]
struct Waiting<'p> {
    next: u64,
    asked: Vec<(u64, Vec<Asked<'p>>)>,
    found: BTreeMap<u64, Result<Found>>,
    /// Whether a caller is at the back end with what was asked before it went.
    running: bool,
}

/// What several callers ask of the installed back end at once, sent to it together
/// ([`PopulationPoint::gradients_among`]): whoever finds the back end free takes everything asked
/// so far, and those who asked meanwhile go next, together. An item's gradient is its lane's own
/// whatever shares its batch, so who went with whom moves no result.
#[derive(Default)]
pub struct SharedGradients<'p> {
    waiting: std::sync::Mutex<Waiting<'p>>,
    done: std::sync::Condvar,
}

impl std::fmt::Debug for SharedGradients<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("SharedGradients")
    }
}

impl<'p> SharedGradients<'p> {
    fn ask(
        &self,
        model: &ExecutableModelPlan,
        solver: GenericOdeSolverPolicy,
        asked: Vec<Asked<'p>>,
    ) -> Result<Found> {
        /// Frees the back end for the callers that wait, on a panic as well.
        struct Running<'a, 'p>(&'a SharedGradients<'p>, Vec<u64>);
        impl Drop for Running<'_, '_> {
            fn drop(&mut self) {
                let lock = self.0.waiting.lock();
                let mut waiting = lock.unwrap_or_else(std::sync::PoisonError::into_inner);
                waiting.running = false;
                for ticket in &self.1 {
                    waiting.found.entry(*ticket).or_insert_with(|| {
                        Err(MantraError::Numerical(
                            "the batch these gradients went in did not end".into(),
                        ))
                    });
                }
                self.0.done.notify_all();
            }
        }
        let mut waiting = self.waiting.lock().expect("the gradients asked");
        let ticket = waiting.next;
        waiting.next += 1;
        waiting.asked.push((ticket, asked));
        loop {
            if let Some(found) = waiting.found.remove(&ticket) {
                return found;
            }
            if waiting.running {
                waiting = self.done.wait(waiting).expect("the gradients asked");
                continue;
            }
            waiting.running = true;
            let batch = std::mem::take(&mut waiting.asked);
            drop(waiting);
            let running = Running(self, batch.iter().map(|(ticket, _)| *ticket).collect());
            let items: Vec<_> = batch
                .iter()
                .flat_map(|(_, asked)| asked)
                .map(|(plan, subject, eta)| (plan, *subject, eta.as_slice()))
                .collect();
            let found = mantra_engine::contracted_adjoint::batch::gradients(model, solver, &items)
                .unwrap_or_else(|| {
                    Err(MantraError::Unsupported(
                        "no back end is installed for these gradients".into(),
                    ))
                });
            {
                let mut waiting = self.waiting.lock().expect("the gradients asked");
                match found {
                    Ok(found) => {
                        let mut found = found.into_iter();
                        for (ticket, asked) in &batch {
                            let own = found.by_ref().take(asked.len()).collect();
                            waiting.found.insert(*ticket, Ok(own));
                        }
                    }
                    Err(error) => {
                        for (ticket, _) in &batch {
                            waiting.found.insert(*ticket, Err(error.clone()));
                        }
                    }
                }
            }
            drop(running);
            waiting = self.waiting.lock().expect("the gradients asked");
        }
    }
}

/// A subject under one part of a [`PopulationPoint`].
struct Seat<'a> {
    /// The class's position in the mixture; zero without one.
    class: usize,
    part: &'a Part<'a>,
    bound: Option<ExecutableModelPlan>,
    reduced: Option<ExecutableModelPlan>,
}

/// One subject at a [`PopulationPoint`].
pub struct SubjectPoint<'a> {
    point: &'a PopulationPoint<'a>,
    subject: &'a SubjectEvents,
    seats: Vec<Seat<'a>>,
}

impl Seat<'_> {
    fn plan(&self) -> &ExecutableModelPlan {
        self.bound.as_ref().unwrap_or(self.part.plan())
    }

    /// The joint gradient over the plan's own coordinates from a pass's value and gradient.
    fn compose(&self, w: &[f64], value: f64, gradient: &[f64]) -> Result<SubjectJointGradient> {
        self.settled(compose_moving_gradient(
            self.plan(),
            w,
            &self.part.basis,
            value,
            gradient,
        )?)
    }

    fn settled(&self, mut joint: SubjectJointGradient) -> Result<SubjectJointGradient> {
        if let Some(fold) = &self.part.fold {
            joint.theta_gradient = fold.fold_vector(&joint.theta_gradient)?;
        }
        if let Some(segment) = &self.part.omega_override {
            mask_theta_vector(&mut joint.theta_gradient, segment);
        }
        Ok(joint)
    }

    fn joint_gradient(
        &self,
        point: &PopulationPoint<'_>,
        subject: &SubjectEvents,
        w: &[f64],
        program: &mut SubjectGradientProgram,
    ) -> Result<SubjectJointGradient> {
        let plan = self.plan();
        if point.route == SubjectGradientRoute::Forward {
            return self.settled(crate::subject_moving_joint_gradient_in_program(
                plan,
                subject,
                w,
                &self.part.basis,
                point.solver,
                program,
            )?);
        }
        let eta = self.part.basis.eta(w);
        let (value, gradient) = match (&self.part.reduction, &self.part.explicit) {
            (Some(reduction), _) => self.reverse(point, subject, reduction, &eta)?,
            (None, Some(explicit)) => {
                explicit.observation_gradient(plan, subject, &eta, point.solver)?
            }
            (None, None) => {
                mantra_engine::observation_nll_adjoint_gradient(plan, subject, &eta, point.solver)?
            }
        };
        self.compose(w, value, &gradient)
    }

    fn latent_gradient(
        &self,
        point: &PopulationPoint<'_>,
        subject: &SubjectEvents,
        w: &[f64],
    ) -> Result<SubjectJointGradient> {
        let plan = self.plan();
        let (value, by_eta) = mantra_engine::observation_nll_eta_gradient(
            plan,
            subject,
            &self.part.basis.eta(w),
            point.solver,
        )?;
        let mut gradient =
            vec![0.0; plan.fixed_parameter_ids.len() + plan.residual_parameter_count()];
        gradient.extend(by_eta);
        let mut joint = compose_moving_gradient(plan, w, &self.part.basis, value, &gradient)?;
        joint.theta_gradient.clear();
        Ok(joint)
    }

    /// The observation term's value and gradient over the part's own plan's `[fixed; residual;
    /// eta]`, from the reduced plan's pass and one reverse sweep per network output.
    fn reverse(
        &self,
        point: &PopulationPoint<'_>,
        subject: &SubjectEvents,
        reduction: &NetworkReduction,
        eta: &[f64],
    ) -> Result<(f64, Vec<f64>)> {
        let reduced = self.reduced.as_ref().unwrap_or(&reduction.plan);
        let (value, inner) =
            mantra_engine::observation_nll_joint_gradient(reduced, subject, eta, point.solver)?;
        let mut gradient: Vec<f64> = reduction
            .kept
            .iter()
            .map(|kept| kept.map_or(0.0, |k| inner[k]))
            .collect();
        let slot_value = |slot: &WeightSlot| match slot {
            WeightSlot::Parameter(id) => self.part.values[id],
            WeightSlot::Constant(value) => *value,
        };
        for call in &reduction.calls {
            let coordinates: Vec<SecondOrderDual> = reduced
                .individual_eta_jets(&call.coordinates, eta)?
                .iter()
                .map(|jet| SecondOrderDual::constant(jet.value, 0))
                .collect();
            let (_, derivatives) = output_slot_derivatives(
                &self.part.plan().model.networks[call.network],
                slot_value,
                &coordinates,
            )?;
            for (&delta, by_slot) in call.deltas.iter().zip(&derivatives) {
                for (slot, slope) in call.slots.iter().zip(by_slot) {
                    if let Some(weight) = slot {
                        gradient[*weight] += inner[delta] * slope.value;
                    }
                }
            }
        }
        gradient.extend_from_slice(&inner[reduced.fixed_parameter_ids.len()..]);
        Ok((value, gradient))
    }
}

impl SubjectPoint<'_> {
    /// The plan with the subject's covariates bound: under a mixture, its first class's.
    pub fn plan(&self) -> &ExecutableModelPlan {
        self.seats[0].plan()
    }

    /// `J` and its gradient over `(theta, c)`, in the closures' theta order with a mixture's fitted
    /// weights' coordinates after it, and over `w`. `program` is this subject's, kept by the caller
    /// from one point to the next; the `forward` route alone reads it.
    pub fn joint_gradient(
        &self,
        w: &[f64],
        program: &mut SubjectGradientProgram,
    ) -> Result<SubjectJointGradient> {
        if self.point.classes.is_none() {
            return self.seats[0].joint_gradient(self.point, self.subject, w, program);
        }
        self.classes_together(w, true, |seat| {
            let program = program.of_class(seat.class);
            seat.joint_gradient(self.point, self.subject, w, program)
        })
    }

    /// Whether [`Self::latent_gradient`] has a pass of its own here: the kernel is integrated and
    /// the second-order pass over the `q` random effects carries fewer columns, `q (q + 3) / 2`,
    /// than the joint first-order one's fixed effects and random effects. Decided from the plan
    /// and the solver policy, never from a solve.
    pub fn has_latent_pass(&self) -> bool {
        let plan = self.plan();
        let q = plan.eta_ids.len();
        mantra_engine::factored_joint::integrates(plan, self.point.solver)
            && q * (q + 3) / 2 < plan.fixed_parameter_ids.len() + q
    }

    /// `J` and its gradient over `w` alone, by the engine's eta pass, for a search that holds the
    /// shared parameters. [`Self::joint_gradient`]'s to the solver's tolerance, not its bits.
    pub fn latent_gradient(&self, w: &[f64]) -> Result<(f64, Vec<f64>)> {
        let of_seat = |seat: &Seat<'_>| seat.latent_gradient(self.point, self.subject, w);
        let joint = match self.point.classes {
            None => of_seat(&self.seats[0])?,
            Some(_) => self.classes_together(w, false, of_seat)?,
        };
        Ok((joint.conditional_nll, joint.latent_gradient))
    }

    /// The classes' joint terms as one: `-ln sum_k pi_k exp(-J_k)` and its gradient
    /// `sum_k P_k dJ_k`, the fitted weights' coordinates after the population's `with_weights`.
    fn classes_together(
        &self,
        w: &[f64],
        with_weights: bool,
        mut term: impl FnMut(&Seat<'_>) -> Result<SubjectJointGradient>,
    ) -> Result<SubjectJointGradient> {
        let classes = self.point.classes.as_ref().expect("a mixture's point");
        let mut ln_terms = Vec::with_capacity(self.seats.len());
        let mut gradients = Vec::with_capacity(self.seats.len());
        let mut of_class = Vec::with_capacity(self.seats.len());
        let mut refused = None;
        for seat in &self.seats {
            match term(seat) {
                Ok(joint) => {
                    ln_terms.push(seat.part.log_weight - joint.conditional_nll);
                    let mut gradient = joint.theta_gradient;
                    gradient.extend(joint.latent_gradient);
                    gradients.push(gradient);
                    of_class.push(seat.class);
                }
                Err(error) if self.has_no_density(seat, w, &error) => {
                    refused.get_or_insert(error);
                }
                Err(error) => return Err(error),
            }
        }
        if let (true, Some(error)) = (ln_terms.is_empty(), refused) {
            return Err(error);
        }
        let dimension = gradients[0].len();
        let mixed = log_sum_exp_mixture(&ln_terms, &gradients, None, dimension);
        let mut theta_gradient = mixed.gradient;
        let latent_gradient = theta_gradient.split_off(dimension - w.len());
        if with_weights {
            let free = classes.chart[0].len();
            theta_gradient.extend((0..free).map(|j| {
                -of_class
                    .iter()
                    .zip(&mixed.posterior)
                    .map(|(&k, p)| p / classes.weights[k] * classes.chart[k][j])
                    .sum::<f64>()
            }));
        }
        Ok(SubjectJointGradient {
            conditional_nll: -mixed.log_marginal,
            theta_gradient,
            latent_gradient,
        })
    }

    fn has_no_density(&self, seat: &Seat<'_>, w: &[f64], error: &MantraError) -> bool {
        mantra_engine::zero_variance::is_zero_density(
            seat.plan(),
            self.subject,
            &seat.part.basis.eta(w),
            self.point.solver,
            error,
        )
    }

    /// Whether `error`, this subject's at `w`, is a density of zero
    /// ([`mantra_engine::zero_variance::is_zero_density`]): under a mixture, every class's.
    pub fn is_zero_density(&self, w: &[f64], error: &MantraError) -> bool {
        self.seats
            .iter()
            .all(|seat| self.has_no_density(seat, w, error))
    }

    /// The value of the subject's data given `w` from `records`, the observation term of each of
    /// its parts: with a FREM subject's observed covariates, and a mixture's classes together.
    fn data_value(
        &self,
        w: &[f64],
        mut records: impl FnMut(usize, &Seat<'_>) -> Result<f64>,
    ) -> Result<f64> {
        let mut of_seat = |at: usize, seat: &Seat<'_>| -> Result<f64> {
            let value = records(at, seat)?;
            Ok(match seat.plan().frem() {
                Some(_) => value + crate::frem_term::covariate_value(seat.plan(), w)?,
                None => value,
            })
        };
        if self.point.classes.is_none() {
            return of_seat(0, &self.seats[0]);
        }
        let mut ln_terms = Vec::with_capacity(self.seats.len());
        let mut refused = None;
        for (at, seat) in self.seats.iter().enumerate() {
            match of_seat(at, seat) {
                Ok(value) => ln_terms.push(seat.part.log_weight - value),
                Err(error) if self.has_no_density(seat, w, &error) => {
                    refused.get_or_insert(error);
                }
                Err(error) => return Err(error),
            }
        }
        match (ln_terms.is_empty(), refused) {
            (true, Some(error)) => Err(error),
            _ => Ok(-math::log_sum_exp(&ln_terms)),
        }
    }

    /// The data's value at `w`, `J` without the latent vector's `0.5 w'w`, by a solve of its own,
    /// which a batch back end takes ([`mantra_engine::ode_batch::batched`]):
    /// [`Self::observation_values`]'s bits.
    pub fn observation_value(&self, w: &[f64]) -> Result<f64> {
        self.data_value(w, |_, seat| {
            let eta = seat.part.basis.eta(w);
            mantra_engine::observation_nll_at_eta(
                seat.plan(),
                self.subject,
                &eta,
                self.point.solver,
            )
        })
    }

    /// [`Self::observation_value`] on the engine's value-only pass: a function of `w` for a caller
    /// that evaluates many, whose plan and subject are prepared once (issue #425).
    pub fn observation_values(&self) -> impl FnMut(&[f64]) -> Result<f64> + '_ {
        let mut values: Vec<_> = self
            .seats
            .iter()
            .map(|seat| {
                mantra_engine::kernel_program::SubjectValue::of_bound_plan(
                    seat.plan(),
                    self.subject,
                    self.point.solver,
                )
            })
            .collect();
        move |w| {
            self.data_value(w, |at, seat| {
                values[at].observation_nll(&seat.part.basis.eta(w))
            })
        }
    }
}
