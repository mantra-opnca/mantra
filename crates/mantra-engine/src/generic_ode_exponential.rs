//! Matrix-exponential execution of a `generic_ode` component proved affine in its state (issue
//! #139).
//!
//! Compilation proves `y' = A y + b` from the derivative expressions, with `A` and `b` free of the
//! state and constant between the breakpoints the engine segments on, and keeps `A` and `b` as a
//! tape over the derivatives' own leaves (`mantra_model::AffineStateForm`). This module is that
//! system as a [`LinearSystem`]: the generator is the tape evaluated at the seeding's carrier, so
//! every derivative order comes from the carrier as in every other loop. The event loop and the
//! step are the authored `matrix_exponential` component's own
//! ([`crate::matrix_exponential::simulate_linear_system`],
//! `kernel_steps::matrix_exponential::advance`), and what is `generic_ode`'s is kept: where each
//! dose shape lands, the rule for a recorded infusion stop, and the endpoint read-out (a
//! compartment or a declared output of the state).

use std::collections::BTreeMap;

use mantra_data::{DoseAdministration, SubjectEvents};
use mantra_model::{
    CompiledGenericOdeBackend, CompiledOdeComponent, DoseShape, DualNumber, ExecutableModelPlan,
    SemanticId,
};
use mantra_types::{MantraError, Result};

use crate::matrix_exponential::{simulate_linear_system, Generator, LinearSystem};
use crate::ode::{self, OdeDoseEffect};
use crate::Prediction;

/// Whether `model` is a `generic_ode` plan that executes on the matrix-exponential backend.
pub(crate) fn selected(model: &ExecutableModelPlan) -> bool {
    ode::generic_ode_kernel(model)
        .is_ok_and(|kernel| kernel.backend == CompiledGenericOdeBackend::MatrixExponential)
}

/// A `generic_ode` component proved affine in its state.
struct AffineOde<'a> {
    ode: &'a CompiledOdeComponent,
}

impl LinearSystem for AffineOde<'_> {
    fn compartments<'a>(&self, model: &'a ExecutableModelPlan) -> Result<&'a [SemanticId]> {
        Ok(&ode::generic_ode_kernel(model)?.compartments)
    }

    fn generator<T: DualNumber>(
        &self,
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Result<Generator<T>> {
        let (rates, constant) = model.generic_ode_affine_forward(fixed, random, &mut Vec::new())?;
        let constant_terms = self
            .ode
            .affine_state
            .form()
            .map_or(0, |form| form.constant_terms());
        Ok(Generator {
            rates,
            constant: (constant_terms > 0).then_some(constant),
        })
    }

    fn instantaneous_target(
        &self,
        _model: &ExecutableModelPlan,
        shape: DoseShape,
    ) -> Result<usize> {
        match ode::instantaneous_effect(self.ode, shape, ())? {
            OdeDoseEffect::Jump { index, .. } => Ok(index),
            _ => Err(transit_unsupported()),
        }
    }

    fn finite_target(
        &self,
        _model: &ExecutableModelPlan,
        administration: DoseAdministration,
    ) -> Result<usize> {
        ode::finite_dose_index(self.ode, administration)
    }

    fn stopped_rate(&self, active: f64, rate: f64) -> Result<f64> {
        let mut rates = [active];
        ode::stop_inflow(&mut rates, 0, rate)?;
        Ok(rates[0])
    }

    fn read<T: DualNumber>(
        &self,
        model: &ExecutableModelPlan,
        endpoint: usize,
        amounts: &[T],
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Result<T> {
        ode::endpoint_prediction(model, endpoint, amounts, fixed, random)
    }
}

/// Compilation refuses a transit input from the affine proof, so a component on this backend never
/// has one; defensive only.
fn transit_unsupported() -> MantraError {
    MantraError::Unsupported(
        "a transit-dosed generic_ode is not affine in its state and has no matrix-exponential \
execution"
            .into(),
    )
}

/// One subject at the derivative order `T` carries: `fixed`/`random` are seeded exactly as the
/// integrator's own loops seed them (`ode::seed_fixed_and_random` and its siblings), covariates
/// included.
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    let ode = ode::generic_ode_kernel(model)?;
    if ode.affine_state.form().is_none() {
        return Err(MantraError::Unsupported(format!(
            "generic_ode `{}` is not affine in its state and has no matrix-exponential execution",
            ode.id.0
        )));
    }
    ode::require_bound_covariates(model, fixed)?;
    ode::check_endpoint_readouts(model)?;
    let dimension = fixed
        .values()
        .chain(random.values())
        .next()
        .map_or(0, DualNumber::dimension);
    // As the integrator's loops do: the covariate values in force at t = 0 are in `fixed` before
    // the dose context is seeded from it.
    let mut fixed = fixed.clone();
    let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    crate::covariates::apply_due_series_breakpoints(&mut breakpoints, &mut fixed, 0.0, dimension);
    let dose_context = crate::dose_events::styles::seeded(model, &fixed, random);
    simulate_linear_system(
        model,
        &AffineOde { ode },
        subject,
        &fixed,
        random,
        dose_context.as_ref(),
        probes,
        None,
        breakpoints,
    )
}
