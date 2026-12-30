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
//! [`subject_moving_joint_gradient_in_program`]: crate::subject_moving_joint_gradient_in_program

use mantra_data::SubjectEvents;
use mantra_engine::contracted_adjoint::ExplicitAdjoint;
use mantra_model::networks::{output_slot_derivatives, NetworkReduction, WeightSlot};
use mantra_model::{DualNumber, ExecutableModelPlan, GenericOdeSolverPolicy, SecondOrderDual};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::population_conditional_nll_closure::{
    compose_moving_gradient, SubjectGradientProgram, SubjectJointGradient,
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

/// A plan's joint-gradient pass at one point of its shared parameters: the route, and what the
/// route reads of the whole population (the network reduction, the moving basis).
pub struct PopulationPoint<'a> {
    model: &'a ExecutableModelPlan,
    basis: MovingBasis,
    solver: GenericOdeSolverPolicy,
    route: SubjectGradientRoute,
    reduction: Option<NetworkReduction>,
    /// The checkpointed adjoint's sweep where the first-order method is an explicit stepper.
    explicit: Option<ExplicitAdjoint>,
    /// Every parameter's value, for the reverse sweep's weights; empty on the other routes.
    values: BTreeMap<SemanticId, f64>,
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
        if model.frem().is_some() {
            return Err(MantraError::Validation(
                "a subject's joint gradient has no FREM covariate term (issue #212); a FREM plan \
                 is refused here"
                    .into(),
            ));
        }
        let basis = MovingBasis::for_omega(model)?;
        let reduction = match route {
            Some(SubjectGradientRoute::NetworkReverse) => {
                Some(model.network_reduction()?.map_err(|why| {
                    MantraError::Unsupported(format!(
                        "the network_reverse subject gradient does not apply to this plan: {}",
                        why.0
                    ))
                })?)
            }
            None if model.has_network_weights() => model.network_reduction()?.ok(),
            _ => None,
        };
        let route = route.unwrap_or(if reduction.is_some() {
            SubjectGradientRoute::NetworkReverse
        } else {
            SubjectGradientRoute::Forward
        });
        let explicit = (route == SubjectGradientRoute::CheckpointedAdjoint
            && ExplicitAdjoint::is_declared(solver))
        .then(|| ExplicitAdjoint::new(model, solver))
        .transpose()?;
        let values = if reduction.is_some() {
            model
                .model
                .parameters
                .iter()
                .map(|p| (p.id.clone(), p.value))
                .collect()
        } else {
            BTreeMap::new()
        };
        Ok(Self {
            model,
            basis,
            solver,
            route,
            reduction,
            explicit,
            values,
        })
    }

    /// Refuses by name, before any work, a point whose gradients the installed back end does not
    /// take ([`Self::gradients_together`]). Nothing is refused where none is installed.
    pub fn check_batches(&self) -> Result<()> {
        if !mantra_engine::ode_batch::is_installed() {
            return Ok(());
        }
        if self.explicit.is_none() {
            return Err(MantraError::Unsupported(format!(
                "a device takes subject gradients by the `checkpointed_adjoint` route with the \
                 first-order method `tsit45_jet` or `vern7_jet`; this run's are by `{}`",
                self.route.name()
            )));
        }
        mantra_engine::contracted_adjoint::batch::check(self.model, self.solver)
    }

    /// [`SubjectPoint::joint_gradient`] of every item in order, taken together at the installed
    /// back end, or `None` where none is installed.
    pub fn gradients_together(
        &self,
        items: &[(&SubjectPoint<'_>, Vec<f64>)],
    ) -> Result<Option<Vec<Result<SubjectJointGradient>>>> {
        self.check_batches()?;
        let etas: Vec<Vec<f64>> = items.iter().map(|(_, w)| self.basis.eta(w)).collect();
        let asked: Vec<_> = items
            .iter()
            .zip(&etas)
            .map(|((at, _), eta)| (at.plan(), at.subject, eta.as_slice()))
            .collect();
        let Some(found) =
            mantra_engine::contracted_adjoint::batch::gradients(self.model, self.solver, &asked)
        else {
            return Ok(None);
        };
        let composed = found?.into_iter().zip(items).map(|(found, (at, w))| {
            let (value, gradient) = found?;
            compose_moving_gradient(at.plan(), w, &self.basis, value, &gradient)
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
        let asked = items
            .iter()
            .map(|(at, subject, w)| (at.plan().clone(), *subject, self.basis.eta(w)))
            .collect();
        let found = shared.ask(self.model, self.solver, asked)?;
        let composed = found.into_iter().zip(items).map(|(found, (at, _, w))| {
            let (value, gradient) = found?;
            compose_moving_gradient(at.plan(), w, &self.basis, value, &gradient)
        });
        Ok(composed.collect())
    }

    pub fn route(&self) -> SubjectGradientRoute {
        self.route
    }

    pub fn basis(&self) -> &MovingBasis {
        &self.basis
    }

    /// `subject` at this point, its covariates bound once for every latent vector asked of it.
    pub fn subject<'s>(&'s self, subject: &'s SubjectEvents) -> Result<SubjectPoint<'s>> {
        let bind = |plan| mantra_engine::covariates::bind_subject_covariates(plan, subject);
        Ok(SubjectPoint {
            point: self,
            subject,
            bound: bind(self.model)?,
            reduced: match &self.reduction {
                Some(reduction) => bind(&reduction.plan)?,
                None => None,
            },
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

/// One subject at a [`PopulationPoint`].
pub struct SubjectPoint<'a> {
    point: &'a PopulationPoint<'a>,
    subject: &'a SubjectEvents,
    bound: Option<ExecutableModelPlan>,
    reduced: Option<ExecutableModelPlan>,
}

impl SubjectPoint<'_> {
    /// The plan with the subject's covariates bound.
    pub fn plan(&self) -> &ExecutableModelPlan {
        self.bound.as_ref().unwrap_or(self.point.model)
    }

    /// `J` and its gradient over `(theta, c)`, in the closures' theta order, and over `w`.
    /// `program` is this subject's, kept by the caller from one point to the next; the `forward`
    /// route alone reads it.
    pub fn joint_gradient(
        &self,
        w: &[f64],
        program: &mut SubjectGradientProgram,
    ) -> Result<SubjectJointGradient> {
        let point = self.point;
        let plan = self.plan();
        if point.route == SubjectGradientRoute::Forward {
            return crate::subject_moving_joint_gradient_in_program(
                plan,
                self.subject,
                w,
                &point.basis,
                point.solver,
                program,
            );
        }
        let eta = point.basis.eta(w);
        let (value, gradient) = match (&point.reduction, &point.explicit) {
            (Some(reduction), _) => self.reverse(reduction, &eta)?,
            (None, Some(explicit)) => {
                explicit.observation_gradient(plan, self.subject, &eta, point.solver)?
            }
            (None, None) => mantra_engine::observation_nll_adjoint_gradient(
                plan,
                self.subject,
                &eta,
                point.solver,
            )?,
        };
        compose_moving_gradient(plan, w, &point.basis, value, &gradient)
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
        let point = self.point;
        let plan = self.plan();
        let (value, by_eta) = mantra_engine::observation_nll_eta_gradient(
            plan,
            self.subject,
            &point.basis.eta(w),
            point.solver,
        )?;
        let mut gradient =
            vec![0.0; plan.fixed_parameter_ids.len() + plan.residual_parameter_count()];
        gradient.extend(by_eta);
        let joint = compose_moving_gradient(plan, w, &point.basis, value, &gradient)?;
        Ok((joint.conditional_nll, joint.latent_gradient))
    }

    /// The observation term's value at `w` by a solve of its own, which a batch back end takes
    /// ([`mantra_engine::ode_batch::batched`]): [`Self::observation_values`]'s bits.
    pub fn observation_value(&self, w: &[f64]) -> Result<f64> {
        let eta = self.point.basis.eta(w);
        mantra_engine::observation_nll_at_eta(self.plan(), self.subject, &eta, self.point.solver)
    }

    /// The observation term's value alone, on the engine's value-only pass: a function of `w` for
    /// a caller that evaluates many, whose plan and subject are prepared once (issue #425).
    pub fn observation_values(&self) -> impl FnMut(&[f64]) -> Result<f64> + '_ {
        let mut value = mantra_engine::kernel_program::SubjectValue::of_bound_plan(
            self.plan(),
            self.subject,
            self.point.solver,
        );
        move |w| value.observation_nll(&self.point.basis.eta(w))
    }

    /// The observation term's value and gradient over the original plan's `[fixed; residual;
    /// eta]`, from the reduced plan's pass and one reverse sweep per network output.
    fn reverse(&self, reduction: &NetworkReduction, eta: &[f64]) -> Result<(f64, Vec<f64>)> {
        let point = self.point;
        let reduced = self.reduced.as_ref().unwrap_or(&reduction.plan);
        let (value, inner) = mantra_engine::observation_nll_joint_gradient(
            reduced,
            self.subject,
            eta,
            point.solver,
        )?;
        let mut gradient: Vec<f64> = reduction
            .kept
            .iter()
            .map(|kept| kept.map_or(0.0, |k| inner[k]))
            .collect();
        let slot_value = |slot: &WeightSlot| match slot {
            WeightSlot::Parameter(id) => point.values[id],
            WeightSlot::Constant(value) => *value,
        };
        for call in &reduction.calls {
            let coordinates: Vec<SecondOrderDual> = reduced
                .individual_eta_jets(&call.coordinates, eta)?
                .iter()
                .map(|jet| SecondOrderDual::constant(jet.value, 0))
                .collect();
            let (_, derivatives) = output_slot_derivatives(
                &point.model.model.networks[call.network],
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
