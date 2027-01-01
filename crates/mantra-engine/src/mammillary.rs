//! Closed-form event-propagation kernel for `StructuralComponent::MammillaryLinear` (issue #32):
//! a central compartment, distributional peripheral compartments connected only to central
//! (reversible exchange; 0-3 on the analytical backend below, more on the matrix-exponential
//! backend compilation infers for them — see "Backends"), and any number of depot (absorption)
//! compartments each connected only
//! to central by a *one-directional* edge — no depot-to-depot chaining (that would be transit
//! absorption, which is a different closed form entirely, not a compartment-graph extension; see
//! "Capability boundary"). Generic over `DualNumber` exactly like `propagate`/
//! `simulate_subject_forward` in `lib.rs` — one propagation kernel instantiated at every
//! sensitivity order, never hand-differentiated per order.
//!
//! # Math
//!
//! Between events, the central+peripheral amounts `x = [central, peripheral_1..n]` evolve as
//! `dx/dt = A x` (homogeneous decay/transfer) plus central's own directly-dosed constant infusion
//! forcing, exactly as in the predecessor of this module (see git history for the derivation) —
//! `A` unaffected by depots:
//!
//! ```text
//! A[0][0] = -(k10 + sum_i k1i),  A[0][i] = ki1,  A[i][0] = k1i,  A[i][i] = -ki1
//! ```
//!
//! Each depot's own amount is tracked *outside* `x` and evolves independently, `d(depot)/dt =
//! -rate*depot + forcing`, receiving its own instantaneous (bolus) and/or constant-rate
//! (zero-order) dosing and decaying at its own first-order `rate` into central — this is
//! deliberately **not** folded into the same matrix `A` the way a peripheral is. A depot's edge
//! into central is one-directional (unlike a peripheral's reversible exchange), so the augmented
//! `[central+peripherals; depot_1; depot_2; ...]` system is block-triangular in that ordering:
//! its true spectrum is exactly the central+peripheral block's eigenvalues (solved below, bounded
//! by the Abel-Ruffini degree-4 ceiling) *union* each depot's own `-rate` (trivially an eigenvalue
//! already — no root-finding needed, and no contribution to that ceiling). Multiple depots are
//! therefore unbounded in count, not subject to the peripheral-count restriction; see
//! `StructuralComponent::MammillaryLinear`'s doc comment. This is the direct multi-depot
//! generalization of the single-first-order-absorption predecessor of this module, which
//! special-cased one decoupled `gut` scalar the same way.
//!
//! Each depot's contribution to central over a segment is two convolutions of its own decay
//! against each central eigenmode `exp(lambda*t)`, both expressed via the shared
//! `segment_convolution(lambda, mu, dt, exp_lambda_dt) = (exp(lambda*dt)-exp(-mu*dt))/(lambda+mu)`
//! helper (already used for central's own infusion forcing, `mu = 0`):
//!
//! - The depot's *initial amount* decaying at `mu = rate` contributes
//!   `rate * depot(0) * segment_convolution(lambda, rate, dt, exp_lambda_dt)` — algebraically
//!   identical to the predecessor's `gut_term`.
//! - The depot's *constant forcing* `F` (zero-order dosing) ramping the depot toward `F/rate`
//!   contributes `F * (segment_convolution(lambda, 0, dt, exp_lambda_dt) -
//!   segment_convolution(lambda, rate, dt, exp_lambda_dt))` — derived by direct integration of
//!   `depot(s) = depot(0)*exp(-rate*s) + (F/rate)*(1-exp(-rate*s))` against `exp(lambda*(dt-s))`;
//!   reuses the same two convolution evaluations already needed for the first term, no new
//!   special function.
//!
//! `A` is a compartmental matrix with strictly negative real eigenvalues (the central+peripheral
//! block is similar, via `D = diag(1, sqrt(V0/V1), ...)`, to a symmetric matrix, since `k1i * V0 =
//! ki1 * Vi` — the shared inter-compartmental clearance — so its eigenvalues are real; central
//! clearance `k10 > 0` makes them strictly negative). This module:
//!
//! 1. Builds `A`'s characteristic polynomial coefficients via the dimension-generic
//!    Faddeev-LeVerrier recursion (`faddeev_leverrier_coefficients`) — no degree-specific code.
//! 2. Solves for the roots (the only genuinely degree-specific step, since by the Abel-Ruffini
//!    theorem degree > 4 has no general radical solution): closed-form quadratic
//!    (`quadratic_roots`), Cardano/trigonometric cubic (`real_cubic_roots`, handling both the
//!    three-real-root and one-real-root cases, since the Ferrari resolvent cubic below is not
//!    guaranteed three real roots even though the physical mammillary eigenproblem always is), and
//!    Ferrari quartic (`quartic_roots`, itself calling `real_cubic_roots` for its resolvent).
//! 3. Propagates state via Sylvester's (Lagrange-interpolation) matrix-function formula
//!    `exp(At) = sum_i exp(lambda_i t) * L_i`, `L_i = prod_{j!=i} (A - lambda_j I) / (lambda_i -
//!    lambda_j)` — dimension-generic again, so only step 2 branches on peripheral count.
//! 4. Superposes central's own infusion forcing and every depot's two convolution terms via
//!    variation-of-parameters against the same central+peripheral spectral decomposition, using
//!    the numerically stable `one_minus_exp_neg_over` helper from `lib.rs` (shared, not
//!    duplicated) for the removable `lambda_i -> 0` / `lambda_i + rate -> 0` singularities.
//!
//! All four steps were verified numerically against `scipy.linalg.expm` and `numpy.roots` (random
//! mammillary matrices, 1-3 peripherals, both forcing terms) before this file was written; see the
//! independent `mantra-reference::ode::expm`-based oracle in `validation/mammillary/` for the
//! checked-in, ongoing version of that check, extended to depot topologies alongside it.
//!
//! # Capability boundary
//!
//! Two *distinct* eigenvalues that happen to be very close (or, more severely, exactly repeated)
//! are not specially handled: the Sylvester projector formula divides by `lambda_i - lambda_j`,
//! and the root-max selection in `quartic_roots`'s resolvent step uses `DualNumber::max`, which is
//! only mildly non-smooth exactly at a crossover. This module accepts that gap rather than adding
//! confluent/generalized-eigenvector machinery; `validation/mammillary/README.md` documents it and
//! the checked-in fixtures use well-separated rate constants so it is never exercised there. A
//! depot or absorption `rate` near `-lambda` for some central eigenvalue is a removable
//! singularity of the convolution, not of the decomposition: `segment_convolution` takes its
//! series within `|(lambda + rate) t| <= kernel_steps::PHI_SERIES_BAND`, where the quotient's
//! `k`-th derivative would lose `eps / x^k` of its digits, so every order stays exact to rounding
//! (issue #285; `validation/mammillary/README.md`, `backend_near_resonance`). A `rate` equal to
//! another depot's is harmless — depots don't interact with each other at all, each is an
//! independent 1-D system. Central-direct and depot dosing within one dose is out of scope
//! (`compile()` rejects it); a route set chooses between them per dose event (issue #259).
//! Transit absorption (Savic-style continuous-shape or fixed-N Erlang) is not a compartment-graph
//! extension: it is the closed-form transit submodel (issue #171), a Gamma(`n`, `ktr`) input
//! density convolved with each disposition mode ([`Propagator::transit`], the convolution
//! `transit_absorption_linear` uses), so it runs on the spectral backend only and has no carried
//! form across a change of disposition.
//!
//! # Complex administration and depot release (issue #171)
//!
//! A complex administration splits each instantaneous extravascular dose when it arrives (after
//! its dose-level lag): the submodel's share joins the absorption history, and each depot's share
//! enters its depot ([`deliver_extravascular`]). A depot `release` turns its share into a constant
//! forcing on the depot over a window whose edges are event times carrying the derivatives of the
//! release's lag and duration; the loop drains those edges between scheduled records, and each
//! stop removes exactly the rate its start added.
//!
//! # Backends
//!
//! Everything above is the analytical spectral backend. The compiled kernel names its backend
//! (`CompiledMammillaryLinear::backend`, resolved from the peripheral count at compile time; issue
//! #92), and the one place it is read is [`Disposition::propagator`]: the segment step and the
//! absorption-history responses ask the propagator, which is either the modes above or the rate
//! matrix whose exponential [`crate::mammillary_exponential`] takes. Nothing else in this module —
//! events, routes, depots, reset, re-evaluation points, histories, read-out — knows which.

#[cfg(test)]
use crate::kernel_steps::mammillary::segment_convolution;
#[cfg(test)]
use crate::one_minus_exp_neg_over;
use crate::Prediction;
use mantra_data::{DoseAdministration, EventKind, SubjectEvents};
use mantra_model::{
    AbsorptionModel, CompiledComponent, CompiledMammillaryBackend, CompiledMammillaryLinear,
    DepotDosing, DoseShape, DoseValueSource, DualNumber, ExecutableModelPlan, MammillaryDosing,
    ParallelAbsorptionPathway,
};
use mantra_types::{MantraError, Result};
use std::f64::consts::{FRAC_PI_2, PI};

type Matrix<T> = Vec<Vec<T>>;

/// The event-recorded values of one dose (the slots a model may leave to the event, issue #99).
#[derive(Clone)]
struct EventValues<T: DualNumber> {
    amount: Option<T>,
    rate: Option<T>,
    duration: Option<T>,
    lag: Option<T>,
    bioavailability: Option<T>,
}

/// One pathway of a resolved `parallel` dose.
enum ResolvedPathway<T: DualNumber> {
    First { fraction: T, rate: T, lag: T },
    Zero { fraction: T, duration: T, lag: T },
}

/// One absorption input of a [`ResolvedModel::Carried`] dose: `stage` is the absorption stage
/// (`AbsorptionModel::stage_names` order) the amount is reported under, and `lag` is measured from
/// the carried dose's own time (the boundary).
struct CarriedPart<T: DualNumber> {
    stage: usize,
    input: CarriedInput<T>,
}

enum CarriedInput<T: DualNumber> {
    /// First-order input of `amount` at `rate`. Committed from `lag`, it starts to decay only
    /// `hold` later (the first-order share of a sequential dose waits for the zero-order phase).
    First {
        amount: T,
        rate: T,
        lag: T,
        hold: T,
    },
    Zero {
        amount: T,
        duration: T,
        lag: T,
    },
}

/// A dose's absorption quantities, resolved **once at its nominal time** (issue #99 Part B): an
/// event-supplied value as a constant, a literal, the shared individual value, or — for an
/// event-scoped source — the value evaluated from the pre-dose amounts. Every quantity is a
/// derivative-carrying `T`, so sensitivities flow through a state-dependent value exactly.
enum ResolvedModel<T: DualNumber> {
    FirstOrder {
        amount: T,
        rate: T,
        lag: T,
        bio: T,
    },
    /// `duration` is already derived from `rate` where the model declares a rate.
    ZeroOrder {
        amount: T,
        duration: T,
        lag: T,
        bio: T,
    },
    Parallel {
        amount: T,
        bio: T,
        pathways: Vec<ResolvedPathway<T>>,
    },
    /// The part of an in-flight dose that remains at an occasion boundary, re-expressed as inputs
    /// that start at the boundary with the dose's own frozen kinetics (issue #100): see
    /// [`carry_dose`].
    Carried {
        parts: Vec<CarriedPart<T>>,
    },
    /// `k0ka` and `k0ka_star` (whose first-order `rate` is derived at resolve time).
    Sequential {
        amount: T,
        fraction: T,
        duration: T,
        rate: T,
        lag: T,
        bio: T,
    },
    /// A Gamma(`n`, `ktr`) input density into `Central` (issue #171): the transit submodel of
    /// `transit_absorption_linear`, convolved with the mammillary disposition mode by mode.
    Transit {
        amount: T,
        ktr: T,
        n: T,
        lag: T,
        bio: T,
    },
}

impl<T: DualNumber> ResolvedModel<T> {
    /// Adds `shift` to every lag. A decision that moves a dose's nominal time by `d` moves the
    /// whole absorption response by `d`, exactly as a lag of `lag + d` does, so the time seed
    /// (issue #66) enters the response history through the lag duals; `shift` has value zero.
    fn shift_lags(&mut self, shift: &T) {
        match self {
            Self::FirstOrder { lag, .. }
            | Self::ZeroOrder { lag, .. }
            | Self::Sequential { lag, .. }
            | Self::Transit { lag, .. } => *lag = lag.add(shift),
            Self::Parallel { pathways, .. } => {
                for pathway in pathways {
                    match pathway {
                        ResolvedPathway::First { lag, .. } | ResolvedPathway::Zero { lag, .. } => {
                            *lag = lag.add(shift)
                        }
                    }
                }
            }
            Self::Carried { parts } => {
                for part in parts {
                    match &mut part.input {
                        CarriedInput::First { lag, .. } | CarriedInput::Zero { lag, .. } => {
                            *lag = lag.add(shift)
                        }
                    }
                }
            }
        }
    }
}

impl<T: DualNumber> ResolvedModel<T> {
    /// Offsets from the dose's nominal time at which the response's dynamics change: each
    /// pathway's lag and, where a zero-order phase runs, the end of that phase.
    fn phase_offsets(&self) -> Vec<f64> {
        match self {
            Self::FirstOrder { lag, .. } | Self::Transit { lag, .. } => vec![lag.value()],
            Self::ZeroOrder { duration, lag, .. } | Self::Sequential { duration, lag, .. } => {
                vec![lag.value(), lag.value() + duration.value()]
            }
            Self::Parallel { pathways, .. } => pathways
                .iter()
                .flat_map(|pathway| match pathway {
                    ResolvedPathway::First { lag, .. } => vec![lag.value()],
                    ResolvedPathway::Zero { lag, duration, .. } => {
                        vec![lag.value(), lag.value() + duration.value()]
                    }
                })
                .collect(),
            Self::Carried { parts } => parts
                .iter()
                .flat_map(|part| match &part.input {
                    CarriedInput::First { lag, hold, .. } => {
                        vec![lag.value(), lag.value() + hold.value()]
                    }
                    CarriedInput::Zero { lag, duration, .. } => {
                        vec![lag.value(), lag.value() + duration.value()]
                    }
                })
                .collect(),
        }
    }
}

/// Times at which an absorption-model `mammillary_linear` response changes dynamics: each dose's
/// nominal time plus its lag and zero-order phase ends (issue #66). The response is continuous
/// there but its dose-time/lag sensitivity jumps, so a gradient quadrature must cut at them.
/// Event-scoped (state-dependent) dose sources cannot be resolved without running the kernel and
/// are an explicit error; decision sensitivities reject such models before reaching this.
pub(crate) fn absorption_phase_times(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
    absorption_values: &[mantra_model::ForwardValue],
    context: Option<&crate::dose_events::DoseContext<mantra_model::ForwardValue>>,
) -> Result<Vec<f64>> {
    let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
        return Ok(Vec::new());
    };
    let MammillaryDosing::Absorption { model: absorption } = &kernel.dosing else {
        return Ok(Vec::new());
    };
    let block = model
        .model
        .dose_sources_for(mantra_model::DoseRoute::Extravascular);
    let mut times = Vec::new();
    for record in &scenario.events {
        let EventKind::Dose {
            administration: DoseAdministration::Extravascular,
            amount,
            rate,
            duration,
            lag,
            bioavailability,
            ..
        } = &record.event
        else {
            continue;
        };
        let dimension = 0;
        let event = EventValues {
            amount: amount.map(|v| mantra_model::ForwardValue::constant(v, dimension)),
            rate: rate.map(|v| mantra_model::ForwardValue::constant(v, dimension)),
            duration: duration.map(|v| mantra_model::ForwardValue::constant(v, dimension)),
            lag: lag.map(|v| mantra_model::ForwardValue::constant(v, dimension)),
            bioavailability: bioavailability
                .map(|v| mantra_model::ForwardValue::constant(v, dimension)),
        };
        let mut evaluate = |id: &mantra_model::SemanticId| -> Result<mantra_model::ForwardValue> {
            // A parameter the `dose_values` block names (issue #197) is resolved through the
            // dose context; one that reads the state is not known without running the kernel.
            match context {
                Some(context) if !model.event_scoped_parameters.contains(id) => {
                    crate::dose_events::DoseContext::<mantra_model::ForwardValue>::refuse_clocks(
                        model,
                        "the absorption phase-time cut list",
                    )?;
                    context.evaluate(
                        model,
                        id,
                        &std::collections::BTreeMap::new(),
                        record.time,
                        &std::collections::BTreeMap::new(),
                    )
                }
                _ => Err(MantraError::Unsupported(
                    "an event-scoped absorption dose source has no known phase times without \
running the kernel"
                        .into(),
                )),
            }
        };
        let mut cursor = SourceCursor {
            individual: absorption_values,
            index: 0,
            dimension,
            event_scoped: &kernel.event_scoped_absorption,
            evaluate: &mut evaluate,
            recorded_row: Some(record.source_row),
        };
        let resolved = resolve_dose(absorption, &mut cursor, &event, record.time, &block)?;
        times.push(record.time);
        times.extend(
            resolved
                .model
                .phase_offsets()
                .into_iter()
                .map(|offset| record.time + offset),
        );
    }
    Ok(times)
}

struct ResolvedDose<T: DualNumber> {
    time: f64,
    model: ResolvedModel<T>,
}

struct SourceCursor<'a, T: DualNumber> {
    individual: &'a [T],
    index: usize,
    dimension: usize,
    /// Sources read from the pre-dose amounts at this dose (issue #99 Part B): never part of
    /// `individual`, resolved through `evaluate`.
    event_scoped: &'a std::collections::BTreeSet<mantra_model::SemanticId>,
    evaluate: &'a mut dyn FnMut(&mantra_model::SemanticId) -> Result<T>,
    /// The dose record's source row when `event` holds what the record itself carries: a slot
    /// the submodel sources from a literal or a parameter is then refused where the record also
    /// carries a value, as the top-level block's are (issue #197; a quantity has one source and
    /// no precedence). `None` for the synthetic event a complex administration's split hands its
    /// submodel share.
    recorded_row: Option<usize>,
}

impl<T: DualNumber> SourceCursor<'_, T> {
    fn refuse_recorded(
        &self,
        source: &DoseValueSource,
        event: Option<&T>,
        name: &str,
    ) -> Result<()> {
        if let (
            Some(row),
            Some(_),
            DoseValueSource::Individual { .. } | DoseValueSource::Literal { .. },
        ) = (self.recorded_row, event, source)
        {
            return Err(MantraError::Validation(format!(
                "dose at source row {row} carries a recorded {name}, but the absorption model \
declares its own {name} source; a quantity has exactly one source and there is no override \
precedence"
            )));
        }
        Ok(())
    }

    /// A slot sourced by the model's `dose_values` block rather than by the submodel (the
    /// transit submodel's amount and lag, issue #197): a parameter is evaluated through the dose
    /// context, never read from the submodel's own layout.
    fn resolve_block(
        &mut self,
        source: Option<&DoseValueSource>,
        event: Option<&T>,
        name: &str,
    ) -> Result<Option<T>> {
        let value = match source {
            None | Some(DoseValueSource::Event) => return Ok(event.cloned()),
            Some(source) => {
                if let (Some(row), Some(_)) = (self.recorded_row, event) {
                    return Err(MantraError::Validation(format!(
                        "dose at source row {row} carries a recorded {name}, but the model \
declares dose_values.{name}; a quantity has exactly one source and there is no override precedence"
                    )));
                }
                match source {
                    DoseValueSource::Individual { id } => (self.evaluate)(id)?,
                    DoseValueSource::Literal { value } => T::constant(*value, self.dimension),
                    DoseValueSource::Event => unreachable!("handled above"),
                }
            }
        };
        Ok(Some(value))
    }

    fn resolve(&mut self, source: &DoseValueSource, event: Option<&T>, name: &str) -> Result<T> {
        self.refuse_recorded(source, event, name)?;
        let value = match source {
            DoseValueSource::Event => event.cloned().ok_or_else(|| {
                MantraError::Validation(format!(
                    "dose field {name} is declared event-supplied but is missing"
                ))
            })?,
            DoseValueSource::Individual { id } if self.event_scoped.contains(id) => {
                (self.evaluate)(id)?
            }
            DoseValueSource::Individual { .. } => {
                let value = self.individual.get(self.index).cloned().ok_or_else(|| {
                    MantraError::Validation(
                        "absorption individual-value layout does not match compiled sources".into(),
                    )
                })?;
                self.index += 1;
                value
            }
            DoseValueSource::Literal { value } => T::constant(*value, self.dimension),
        };
        if !value.is_finite() {
            return Err(MantraError::Numerical(format!(
                "resolved dose {name} is not finite"
            )));
        }
        let valid = match name {
            "amount" | "rate" | "duration" => value.value() > 0.0,
            "lag" => value.value() >= 0.0,
            "bioavailability" => value.value() > 0.0 && value.value() <= 1.0,
            "fraction" | "zero_order_fraction" => value.value() > 0.0 && value.value() < 1.0,
            _ => true,
        };
        if !valid {
            return Err(MantraError::Validation(format!(
                "resolved dose {name} is outside its admissible domain"
            )));
        }
        Ok(value)
    }
}

/// Resolves one dose's quantities from `cursor`, in the fixed order the individual-value layout
/// (`AbsorptionModel::dose_value_sources`) is written in.
fn resolve_dose<T: DualNumber>(
    absorption: &AbsorptionModel,
    cursor: &mut SourceCursor<'_, T>,
    event: &EventValues<T>,
    time: f64,
    block: &mantra_model::DoseValueSources,
) -> Result<ResolvedDose<T>> {
    let dimension = cursor.dimension;
    let model = match absorption {
        AbsorptionModel::Transit {
            rate,
            n,
            bioavailability,
        } => {
            // The transit submodel declares no amount or lag (issue #171): the dose's own record
            // supplies them, or the model's `dose_values` block does (issue #197), exactly as for
            // `transit_absorption_linear`; a transit input has no rate or duration of a dose.
            if event.rate.is_some() || event.duration.is_some() {
                return Err(MantraError::Validation(
                    "a transit absorption input has no finite-duration form: the dose records a \
rate or duration"
                        .into(),
                ));
            }
            let amount = cursor
                .resolve_block(block.amount.as_ref(), event.amount.as_ref(), "amount")?
                .ok_or_else(|| {
                    MantraError::Validation(
                        "dose field amount is declared event-supplied but is missing".into(),
                    )
                })?;
            let lag = cursor
                .resolve_block(block.lag.as_ref(), event.lag.as_ref(), "lag")?
                .unwrap_or_else(|| T::constant(0.0, dimension));
            for (name, value) in [("amount", &amount), ("lag", &lag)] {
                let admissible = value.value().is_finite()
                    && if name == "amount" {
                        value.value() > 0.0
                    } else {
                        value.value() >= 0.0
                    };
                if !admissible {
                    return Err(MantraError::Validation(format!(
                        "resolved dose {name} is outside its admissible domain"
                    )));
                }
            }
            let individual =
                |id: &mantra_model::SemanticId| DoseValueSource::Individual { id: id.clone() };
            let ktr = cursor.resolve(&individual(rate), None, "rate")?;
            let n = match n {
                mantra_model::TransitShape::Fixed(value) => T::constant(*value, dimension),
                mantra_model::TransitShape::Parameter(id) => {
                    cursor.resolve(&individual(id), None, "n")?
                }
            };
            if n.value() <= 0.0 {
                return Err(MantraError::Validation(
                    "resolved transit shape n is outside its admissible domain".into(),
                ));
            }
            let bio = match bioavailability {
                Some(id) => {
                    if event.bioavailability.is_some() {
                        return Err(MantraError::Validation(
                            "the dose records a bioavailability while the transit submodel \
declares its own"
                                .into(),
                        ));
                    }
                    cursor.resolve(&individual(id), None, "bioavailability")?
                }
                None => match &event.bioavailability {
                    Some(bio) => {
                        cursor.resolve(&DoseValueSource::Event, Some(bio), "bioavailability")?
                    }
                    None => T::constant(1.0, dimension),
                },
            };
            ResolvedModel::Transit {
                amount,
                ktr,
                n,
                lag,
                bio,
            }
        }
        AbsorptionModel::FirstOrder {
            amount,
            rate,
            lag,
            bioavailability,
        } => {
            let amount = cursor.resolve(amount, event.amount.as_ref(), "amount")?;
            let rate = cursor.resolve(rate, event.rate.as_ref(), "rate")?;
            let lag = cursor.resolve(lag, event.lag.as_ref(), "lag")?;
            let bio = cursor.resolve(
                bioavailability,
                event.bioavailability.as_ref(),
                "bioavailability",
            )?;
            if rate.value() <= 0.0
                || lag.value() < 0.0
                || !(0.0 < bio.value() && bio.value() <= 1.0)
            {
                return Err(MantraError::Validation(
                    "invalid first-order dose parameters".into(),
                ));
            }
            ResolvedModel::FirstOrder {
                amount,
                rate,
                lag,
                bio,
            }
        }
        AbsorptionModel::ZeroOrder {
            amount,
            rate,
            duration,
            lag,
            bioavailability,
        } => {
            let nominal_amount = cursor.resolve(amount, event.amount.as_ref(), "amount")?;
            let resolved_rate = rate
                .as_ref()
                .map(|source| cursor.resolve(source, event.rate.as_ref(), "rate"))
                .transpose()?;
            let resolved_duration = duration
                .as_ref()
                .map(|source| cursor.resolve(source, event.duration.as_ref(), "duration"))
                .transpose()?;
            let lag = cursor.resolve(lag, event.lag.as_ref(), "lag")?;
            let bio = cursor.resolve(
                bioavailability,
                event.bioavailability.as_ref(),
                "bioavailability",
            )?;
            let duration = match (resolved_rate, resolved_duration) {
                (Some(rate), None) if rate.value() > 0.0 => nominal_amount.divide(&rate),
                (None, Some(duration)) => duration,
                _ => {
                    return Err(MantraError::Validation(
                        "zero-order input needs rate or duration".into(),
                    ))
                }
            };
            ResolvedModel::ZeroOrder {
                amount: nominal_amount,
                duration,
                lag,
                bio,
            }
        }
        AbsorptionModel::Parallel {
            amount,
            pathways,
            bioavailability,
        } => {
            let amount = cursor.resolve(amount, event.amount.as_ref(), "amount")?;
            let bio = cursor.resolve(
                bioavailability,
                event.bioavailability.as_ref(),
                "bioavailability",
            )?;
            let mut resolved = Vec::with_capacity(pathways.len());
            let mut fraction_sum = 0.0;
            for pathway in pathways {
                match pathway {
                    ParallelAbsorptionPathway::FirstOrder {
                        fraction,
                        rate,
                        lag,
                    } => {
                        let fraction = cursor.resolve(fraction, None, "fraction")?;
                        let rate = cursor.resolve(rate, event.rate.as_ref(), "rate")?;
                        let lag = cursor.resolve(lag, event.lag.as_ref(), "lag")?;
                        fraction_sum += fraction.value();
                        resolved.push(ResolvedPathway::First {
                            fraction,
                            rate,
                            lag,
                        });
                    }
                    ParallelAbsorptionPathway::ZeroOrder {
                        fraction,
                        duration,
                        lag,
                    } => {
                        let fraction = cursor.resolve(fraction, None, "fraction")?;
                        let duration =
                            cursor.resolve(duration, event.duration.as_ref(), "duration")?;
                        let lag = cursor.resolve(lag, event.lag.as_ref(), "lag")?;
                        fraction_sum += fraction.value();
                        resolved.push(ResolvedPathway::Zero {
                            fraction,
                            duration,
                            lag,
                        });
                    }
                }
            }
            if (fraction_sum - 1.0).abs() > 1e-9 {
                return Err(MantraError::Validation(format!(
                    "parallel absorption fractions sum to {fraction_sum}, not 1"
                )));
            }
            ResolvedModel::Parallel {
                amount,
                bio,
                pathways: resolved,
            }
        }
        AbsorptionModel::SequentialZeroThenFirstOrder {
            amount,
            zero_order_fraction,
            duration,
            rate,
            lag,
            bioavailability,
        } => {
            let amount = cursor.resolve(amount, event.amount.as_ref(), "amount")?;
            let fraction = cursor.resolve(zero_order_fraction, None, "zero_order_fraction")?;
            let duration = cursor.resolve(duration, event.duration.as_ref(), "duration")?;
            let rate = cursor.resolve(rate, event.rate.as_ref(), "rate")?;
            let lag = cursor.resolve(lag, event.lag.as_ref(), "lag")?;
            let bio = cursor.resolve(
                bioavailability,
                event.bioavailability.as_ref(),
                "bioavailability",
            )?;
            check_sequential(&fraction, &duration, &rate, &lag, &bio)?;
            ResolvedModel::Sequential {
                amount,
                fraction,
                duration,
                rate,
                lag,
                bio,
            }
        }
        AbsorptionModel::SequentialLinkedZeroThenFirstOrder {
            amount,
            zero_order_fraction,
            duration,
            lag,
            bioavailability,
        } => {
            let amount = cursor.resolve(amount, event.amount.as_ref(), "amount")?;
            let fraction = cursor.resolve(zero_order_fraction, None, "zero_order_fraction")?;
            let duration = cursor.resolve(duration, event.duration.as_ref(), "duration")?;
            let lag = cursor.resolve(lag, event.lag.as_ref(), "lag")?;
            let bio = cursor.resolve(
                bioavailability,
                event.bioavailability.as_ref(),
                "bioavailability",
            )?;
            let one = T::constant(1.0, dimension);
            let rate = fraction.divide(&one.subtract(&fraction).multiply(&duration));
            check_sequential(&fraction, &duration, &rate, &lag, &bio)?;
            ResolvedModel::Sequential {
                amount,
                fraction,
                duration,
                rate,
                lag,
                bio,
            }
        }
    };
    Ok(ResolvedDose { time, model })
}

fn check_sequential<T: DualNumber>(
    fraction: &T,
    duration: &T,
    rate: &T,
    lag: &T,
    bio: &T,
) -> Result<()> {
    if !(0.0 < fraction.value() && fraction.value() < 1.0)
        || duration.value() <= 0.0
        || rate.value() <= 0.0
        || lag.value() < 0.0
        || !(0.0 < bio.value() && bio.value() <= 1.0)
    {
        return Err(MantraError::Validation(
            "invalid sequential absorption parameters".into(),
        ));
    }
    Ok(())
}

/// The first-order part of a dose at `boundary`: what is left in the depot if it has started
/// absorbing, else the whole amount with its start measured from the boundary.
fn carry_first<T: DualNumber>(
    stage: usize,
    time: f64,
    boundary: f64,
    delivered: T,
    rate: &T,
    lag: &T,
    hold: Option<&T>,
) -> CarriedPart<T> {
    let dimension = lag.dimension();
    let zero = T::constant(0.0, dimension);
    let input = match started_elapsed(boundary, time, lag) {
        Some(elapsed) => match hold {
            // A sequential dose still in its zero-order phase keeps its first-order share whole
            // and waits out the rest of the phase; past it, the share has begun to decay.
            Some(duration) if elapsed.value() < duration.value() => CarriedInput::First {
                amount: delivered,
                rate: rate.clone(),
                lag: zero,
                hold: duration.subtract(&elapsed),
            },
            _ => {
                let waited = hold.map_or(elapsed.clone(), |duration| elapsed.subtract(duration));
                CarriedInput::First {
                    amount: delivered.multiply(&rate.multiply(&waited).scale(-1.0).exp()),
                    rate: rate.clone(),
                    lag: zero.clone(),
                    hold: zero,
                }
            }
        },
        None => CarriedInput::First {
            amount: delivered,
            rate: rate.clone(),
            lag: lag.clone().add_scalar_owned(time - boundary),
            hold: hold.cloned().unwrap_or(zero),
        },
    };
    CarriedPart { stage, input }
}

/// The zero-order part of a dose at `boundary`: the remaining reservoir over the remaining
/// duration (nothing once the phase is over), else the whole input with its start from the boundary.
fn carry_zero<T: DualNumber>(
    stage: usize,
    time: f64,
    boundary: f64,
    delivered: T,
    duration: &T,
    lag: &T,
) -> Option<CarriedPart<T>> {
    let dimension = lag.dimension();
    let input = match started_elapsed(boundary, time, lag) {
        Some(elapsed) if elapsed.value() < duration.value() => CarriedInput::Zero {
            amount: delivered
                .multiply(&T::constant(1.0, dimension).subtract(&elapsed.divide(duration))),
            duration: duration.subtract(&elapsed),
            lag: T::constant(0.0, dimension),
        },
        Some(_) => return None,
        None => CarriedInput::Zero {
            amount: delivered,
            duration: duration.clone(),
            lag: lag.clone().add_scalar_owned(time - boundary),
        },
    };
    Some(CarriedPart { stage, input })
}

/// Re-expresses a dose as the inputs that remain at an occasion boundary. Each keeps the rate,
/// duration and start the dose resolved at its own nominal time (a dose's kinetics are frozen at
/// the occasion it was given in); only the disposition they feed changes at the boundary. A
/// first-order depot's remaining content is a fresh first-order input at the boundary, a zero-order
/// reservoir a shorter one at the same rate, and a sequential dose its two phases, so the carried
/// dose reproduces the original's input after the boundary exactly, and its amounts carry the
/// original's derivatives through the elapsed time.
fn carry_dose<T: DualNumber>(dose: &ResolvedDose<T>, boundary: f64) -> Result<ResolvedDose<T>> {
    let (time, one) = (dose.time, |t: &T| T::constant(1.0, t.dimension()));
    let mut parts = Vec::new();
    match &dose.model {
        // Compilation refuses a transit submodel under occasions (issue #171): a Gamma-density
        // input has no state to carry.
        ResolvedModel::Transit { .. } => {
            return Err(MantraError::Unsupported(
                "a transit absorption dose has no carried form across a change of disposition (an \
occasion boundary or a series-covariate breakpoint; issue #171)"
                    .into(),
            ))
        }
        ResolvedModel::FirstOrder {
            amount,
            rate,
            lag,
            bio,
        } => parts.push(carry_first(
            0,
            time,
            boundary,
            amount.multiply(bio),
            rate,
            lag,
            None,
        )),
        ResolvedModel::ZeroOrder {
            amount,
            duration,
            lag,
            bio,
        } => parts.extend(carry_zero(
            0,
            time,
            boundary,
            amount.multiply(bio),
            duration,
            lag,
        )),
        ResolvedModel::Parallel {
            amount,
            bio,
            pathways,
        } => {
            let delivered = amount.multiply(bio);
            for (index, pathway) in pathways.iter().enumerate() {
                match pathway {
                    ResolvedPathway::First {
                        fraction,
                        rate,
                        lag,
                    } => parts.push(carry_first(
                        index,
                        time,
                        boundary,
                        delivered.multiply(fraction),
                        rate,
                        lag,
                        None,
                    )),
                    ResolvedPathway::Zero {
                        fraction,
                        duration,
                        lag,
                    } => parts.extend(carry_zero(
                        index,
                        time,
                        boundary,
                        delivered.multiply(fraction),
                        duration,
                        lag,
                    )),
                }
            }
        }
        ResolvedModel::Sequential {
            amount,
            fraction,
            duration,
            rate,
            lag,
            bio,
        } => {
            let delivered = amount.multiply(bio);
            parts.extend(carry_zero(
                0,
                time,
                boundary,
                delivered.multiply(fraction),
                duration,
                lag,
            ));
            parts.push(carry_first(
                1,
                time,
                boundary,
                delivered.multiply(&one(fraction).subtract(fraction)),
                rate,
                lag,
                Some(duration),
            ));
        }
        // Already carried across an earlier boundary: carry what remains of its parts.
        ResolvedModel::Carried { parts: earlier } => {
            for part in earlier {
                match &part.input {
                    CarriedInput::First {
                        amount,
                        rate,
                        lag,
                        hold,
                    } => parts.push(carry_first(
                        part.stage,
                        time,
                        boundary,
                        amount.clone(),
                        rate,
                        lag,
                        (hold.value() > 0.0).then_some(hold),
                    )),
                    CarriedInput::Zero {
                        amount,
                        duration,
                        lag,
                    } => parts.extend(carry_zero(
                        part.stage,
                        time,
                        boundary,
                        amount.clone(),
                        duration,
                        lag,
                    )),
                }
            }
        }
    }
    Ok(ResolvedDose {
        time: boundary,
        model: ResolvedModel::Carried { parts },
    })
}

fn positive_elapsed<T: DualNumber>(time: f64, dose_time: f64, lag: &T) -> Option<T> {
    let elapsed = T::constant(time - dose_time, lag.dimension()).subtract_owned(lag);
    (elapsed.value() > 0.0).then_some(elapsed)
}

/// `time − dose_time − lag` when the dose has started absorbing by `time` (`≥ 0`), else `None`:
/// the elapsed time a stage read uses. A dose still in its lag is not yet in any stage, like a
/// lagged dose entering a depot at nominal + lag (issue #99 Part B).
fn started_elapsed<T: DualNumber>(time: f64, dose_time: f64, lag: &T) -> Option<T> {
    // The start `dose_time + lag` is formed first, exactly as a lagged dose's start is elsewhere,
    // so a stage that starts at an instant is visible at that very instant.
    let start = lag.clone().add_scalar_owned(dose_time);
    let elapsed = T::constant(time, lag.dimension()).subtract_owned(&start);
    (elapsed.value() >= 0.0).then_some(elapsed)
}

fn modal_first_order<T: DualNumber>(lambda: &T, elapsed: &T, amount: &T, rate: &T) -> T {
    let exp_lambda = lambda.multiply(elapsed).exp_owned();
    let convolution = crate::kernel_steps::mammillary::segment_convolution(
        lambda,
        rate,
        &crate::kernel_steps::Elapsed::Dual(elapsed.clone()),
        &exp_lambda,
    );
    amount.multiply(rate).multiply_owned(&convolution)
}

fn modal_zero_order<T: DualNumber>(lambda: &T, elapsed: &T, amount: &T, duration: &T) -> Result<T> {
    if duration.value() <= 0.0 {
        return Err(MantraError::Validation(
            "zero-order duration must be positive".into(),
        ));
    }
    let rate = amount.divide(duration);
    let end = if elapsed.value() < duration.value() {
        T::constant(0.0, elapsed.dimension())
    } else {
        elapsed.subtract(duration)
    };
    let numerator = lambda
        .multiply(elapsed)
        .exp()
        .subtract(&lambda.multiply(&end).exp());
    Ok(rate.multiply(&numerator.divide(lambda)))
}

/// `total[i] += part[i]` for each row.
fn add_rows<T: DualNumber>(total: &mut [T], part: Vec<T>) {
    for (sum, part) in total.iter_mut().zip(part) {
        *sum = sum.add(&part);
    }
}

/// One dose's contribution to each disposition compartment of `rows` (`0` is central) at
/// `observation_time`: the convolution of the dose's absorption input with the disposition, on
/// the compiled backend ([`Propagator`]); on the spectral one it is `Σ_j P_j[row][0]·modal_j`.
/// Row `0` is the amount every prediction is built from, so a read of any compartment and an
/// observation of it can never disagree.
fn absorption_response<T: DualNumber>(
    dose: &ResolvedDose<T>,
    observation_time: f64,
    propagator: &Propagator<'_, T>,
    rows: std::ops::Range<usize>,
    dimension: usize,
) -> Result<Vec<T>> {
    let zero = T::constant(0.0, dimension);
    let zeros = || vec![zero.clone(); rows.len()];
    match &dose.model {
        ResolvedModel::FirstOrder {
            amount,
            rate,
            lag,
            bio,
        } => {
            let Some(elapsed) = positive_elapsed(observation_time, dose.time, lag) else {
                return Ok(zeros());
            };
            let delivered = amount.multiply(bio);
            propagator.first_order(rows, &elapsed, &delivered, rate)
        }
        ResolvedModel::ZeroOrder {
            amount,
            duration,
            lag,
            bio,
        } => {
            let Some(elapsed) = positive_elapsed(observation_time, dose.time, lag) else {
                return Ok(zeros());
            };
            let delivered = amount.multiply(bio);
            propagator.zero_order(rows, &elapsed, &delivered, duration)
        }
        ResolvedModel::Transit {
            amount,
            ktr,
            n,
            lag,
            bio,
        } => {
            let Some(elapsed) = positive_elapsed(observation_time, dose.time, lag) else {
                return Ok(zeros());
            };
            let delivered = amount.multiply(bio);
            propagator.transit(rows, &elapsed, &delivered, ktr, n)
        }
        ResolvedModel::Carried { parts } => {
            let mut total = zeros();
            for part in parts {
                match &part.input {
                    CarriedInput::First {
                        amount,
                        rate,
                        lag,
                        hold,
                    } => {
                        if let Some(elapsed) = positive_elapsed(observation_time, dose.time, lag) {
                            let first_elapsed = elapsed.subtract(hold);
                            if first_elapsed.value() > 0.0 {
                                add_rows(
                                    &mut total,
                                    propagator.first_order(
                                        rows.clone(),
                                        &first_elapsed,
                                        amount,
                                        rate,
                                    )?,
                                );
                            }
                        }
                    }
                    CarriedInput::Zero {
                        amount,
                        duration,
                        lag,
                    } => {
                        if let Some(elapsed) = positive_elapsed(observation_time, dose.time, lag) {
                            add_rows(
                                &mut total,
                                propagator.zero_order(rows.clone(), &elapsed, amount, duration)?,
                            );
                        }
                    }
                }
            }
            Ok(total)
        }
        ResolvedModel::Parallel {
            amount,
            bio,
            pathways,
        } => {
            let delivered = amount.multiply(bio);
            let mut total = zeros();
            for pathway in pathways {
                match pathway {
                    ResolvedPathway::First {
                        fraction,
                        rate,
                        lag,
                    } => {
                        if let Some(elapsed) = positive_elapsed(observation_time, dose.time, lag) {
                            let pathway_amount = delivered.multiply(fraction);
                            add_rows(
                                &mut total,
                                propagator.first_order(
                                    rows.clone(),
                                    &elapsed,
                                    &pathway_amount,
                                    rate,
                                )?,
                            );
                        }
                    }
                    ResolvedPathway::Zero {
                        fraction,
                        duration,
                        lag,
                    } => {
                        if let Some(elapsed) = positive_elapsed(observation_time, dose.time, lag) {
                            let pathway_amount = delivered.multiply(fraction);
                            add_rows(
                                &mut total,
                                propagator.zero_order(
                                    rows.clone(),
                                    &elapsed,
                                    &pathway_amount,
                                    duration,
                                )?,
                            );
                        }
                    }
                }
            }
            Ok(total)
        }
        ResolvedModel::Sequential {
            amount,
            fraction,
            duration,
            rate,
            lag,
            bio,
        } => {
            let Some(elapsed) = positive_elapsed(observation_time, dose.time, lag) else {
                return Ok(zeros());
            };
            let delivered = amount.multiply(bio);
            let zero_amount = delivered.multiply(fraction);
            let mut total =
                propagator.zero_order(rows.clone(), &elapsed, &zero_amount, duration)?;
            let first_elapsed = elapsed.subtract(duration);
            if first_elapsed.value() > 0.0 {
                let first_amount =
                    delivered.multiply(&T::constant(1.0, dimension).subtract(fraction));
                add_rows(
                    &mut total,
                    propagator.first_order(rows, &first_elapsed, &first_amount, rate)?,
                );
            }
            Ok(total)
        }
    }
}

/// `amount·(1 − elapsed/duration)` while `elapsed < duration`, else zero: what is left in a
/// zero-order input's reservoir.
fn zero_order_remaining<T: DualNumber>(amount: &T, elapsed: &T, duration: &T, zero: &T) -> T {
    if elapsed.value() < duration.value() {
        amount.multiply(&T::constant(1.0, zero.dimension()).subtract(&elapsed.divide(duration)))
    } else {
        zero.clone()
    }
}

/// The absorption-stage amounts still unabsorbed at `time`, one per name of
/// `AbsorptionModel::stage_names` (without the trailing `unabsorbed` aggregate), summed over every
/// dose that has started absorbing (issue #99 Part B), and what is unabsorbed outside any named
/// stage: a continuous-shape transit input has no stages, only the aggregate (issue #171).
fn absorption_stage_amounts<T: DualNumber>(
    absorption: &AbsorptionModel,
    doses: &[ResolvedDose<T>],
    time: f64,
    dimension: usize,
) -> Result<(Vec<T>, T)> {
    let zero = T::constant(0.0, dimension);
    let one = T::constant(1.0, dimension);
    let width = absorption.stage_names().len() - 1;
    let mut stages = vec![zero.clone(); width];
    let mut unstaged = zero.clone();
    for dose in doses {
        match &dose.model {
            ResolvedModel::Transit {
                amount,
                ktr,
                n,
                lag,
                bio,
            } => {
                if let Some(elapsed) = started_elapsed(time, dose.time, lag) {
                    let delivered = amount.multiply(bio);
                    let x = ktr.multiply(&elapsed);
                    if width > 0 {
                        // An integer chain: stage_j = Δ e^{-x} x^{j−1}/(j−1)!.
                        let mut stage = delivered.multiply(&x.scale(-1.0).exp());
                        for (j, sum) in stages.iter_mut().enumerate() {
                            *sum = sum.add(&stage);
                            stage = stage.multiply(&x).scale(1.0 / (j as f64 + 1.0));
                        }
                    } else {
                        let survival =
                            crate::transit_absorption::upper_incomplete_gamma_regularized(n, &x)?;
                        unstaged = unstaged.add(&delivered.multiply(&survival));
                    }
                }
            }
            ResolvedModel::FirstOrder {
                amount,
                rate,
                lag,
                bio,
            } => {
                if let Some(elapsed) = started_elapsed(time, dose.time, lag) {
                    let delivered = amount.multiply(bio);
                    stages[0] = stages[0]
                        .add(&delivered.multiply(&rate.multiply(&elapsed).scale(-1.0).exp()));
                }
            }
            ResolvedModel::ZeroOrder {
                amount,
                duration,
                lag,
                bio,
            } => {
                if let Some(elapsed) = started_elapsed(time, dose.time, lag) {
                    let delivered = amount.multiply(bio);
                    stages[0] =
                        stages[0].add(&zero_order_remaining(&delivered, &elapsed, duration, &zero));
                }
            }
            ResolvedModel::Parallel {
                amount,
                bio,
                pathways,
            } => {
                let delivered = amount.multiply(bio);
                for (index, pathway) in pathways.iter().enumerate() {
                    match pathway {
                        ResolvedPathway::First {
                            fraction,
                            rate,
                            lag,
                        } => {
                            if let Some(elapsed) = started_elapsed(time, dose.time, lag) {
                                let path = delivered.multiply(fraction);
                                stages[index] = stages[index].add(
                                    &path.multiply(&rate.multiply(&elapsed).scale(-1.0).exp()),
                                );
                            }
                        }
                        ResolvedPathway::Zero {
                            fraction,
                            duration,
                            lag,
                        } => {
                            if let Some(elapsed) = started_elapsed(time, dose.time, lag) {
                                let path = delivered.multiply(fraction);
                                stages[index] = stages[index]
                                    .add(&zero_order_remaining(&path, &elapsed, duration, &zero));
                            }
                        }
                    }
                }
            }
            ResolvedModel::Carried { parts } => {
                for part in parts {
                    match &part.input {
                        CarriedInput::First {
                            amount,
                            rate,
                            lag,
                            hold,
                        } => {
                            if let Some(elapsed) = started_elapsed(time, dose.time, lag) {
                                // Committed from the start, decaying only after the hold.
                                let left = if elapsed.value() <= hold.value() {
                                    amount.clone()
                                } else {
                                    amount.multiply(
                                        &rate.multiply(&elapsed.subtract(hold)).scale(-1.0).exp(),
                                    )
                                };
                                stages[part.stage] = stages[part.stage].add(&left);
                            }
                        }
                        CarriedInput::Zero {
                            amount,
                            duration,
                            lag,
                        } => {
                            if let Some(elapsed) = started_elapsed(time, dose.time, lag) {
                                stages[part.stage] = stages[part.stage]
                                    .add(&zero_order_remaining(amount, &elapsed, duration, &zero));
                            }
                        }
                    }
                }
            }
            ResolvedModel::Sequential {
                amount,
                fraction,
                duration,
                rate,
                lag,
                bio,
            } => {
                if let Some(elapsed) = started_elapsed(time, dose.time, lag) {
                    let delivered = amount.multiply(bio);
                    let zero_part = delivered.multiply(fraction);
                    stages[0] =
                        stages[0].add(&zero_order_remaining(&zero_part, &elapsed, duration, &zero));
                    // The first-order share is committed from the start but does not decay until
                    // the zero-order phase has ended.
                    let first_part = delivered.multiply(&one.subtract(fraction));
                    let first = if elapsed.value() <= duration.value() {
                        first_part
                    } else {
                        first_part
                            .multiply(&rate.multiply(&elapsed.subtract(duration)).scale(-1.0).exp())
                    };
                    stages[1] = stages[1].add(&first);
                }
            }
        }
    }
    Ok((stages, unstaged))
}

/// Every amount an event-scoped parameter may read at `time`, before the dose being resolved:
/// each disposition compartment (`central`, `peripheral_1..P`) as the propagated baseline plus
/// every earlier dose's contribution — the same sum a prediction is built from — then the
/// absorption stages and their `unabsorbed` sum (issue #99 Part B).
#[allow(clippy::too_many_arguments)]
fn pre_dose_amounts<T: DualNumber>(
    absorption: &AbsorptionModel,
    state: &MammillaryState<T>,
    doses: &[ResolvedDose<T>],
    time: f64,
    disposition: &Disposition<T>,
    compartment_names: &[String],
) -> Result<std::collections::BTreeMap<mantra_model::SemanticId, T>> {
    let dimension = disposition.central_clearance.dimension();
    let propagator = disposition.propagator()?;
    let mut amounts = std::collections::BTreeMap::new();
    let mut disposed = state.compartments.clone();
    let rows = 0..disposed.len();
    for dose in doses {
        add_rows(
            &mut disposed,
            absorption_response(dose, time, &propagator, rows.clone(), dimension)?,
        );
    }
    let size = disposed.len();
    for (name, amount) in compartment_names.iter().zip(disposed) {
        amounts.insert(mantra_model::SemanticId(name.clone()), amount);
    }
    // A complex administration's depots (issue #171) are state beside the history.
    for (name, amount) in compartment_names[size..].iter().zip(&state.depot_amounts) {
        amounts.insert(mantra_model::SemanticId(name.clone()), amount.clone());
    }
    let names = absorption.stage_names();
    let (stages, mut unabsorbed) = absorption_stage_amounts(absorption, doses, time, dimension)?;
    for (name, stage) in names.iter().zip(&stages) {
        unabsorbed = unabsorbed.add(stage);
        amounts.insert(mantra_model::SemanticId(name.clone()), stage.clone());
    }
    amounts.insert(mantra_model::SemanticId("unabsorbed".into()), unabsorbed);
    Ok(amounts)
}

#[allow(clippy::too_many_arguments)]
/// The linear system of a mammillary component without an absorption model (issue #237), in the
/// probe state order `[central, peripherals, depots]`: the disposition's rate matrix, each depot
/// absorbed into central at its rate, the central infusion and the depots' zero-order forcing as
/// inputs, and the concentration `central / V`.
fn linear_generator<T: DualNumber>(
    disposition: &Disposition<T>,
    depots: &[DepotSpec<T>],
    state: &MammillaryState<T>,
) -> crate::derived_metrics::probe::LinearGenerator {
    let disposition_rates = mammillary_rate_matrix(
        &disposition.central_clearance,
        &disposition.central_volume,
        &disposition.peripherals,
    );
    let n = disposition_rates.len();
    let size = n + depots.len();
    let mut rates = vec![vec![0.0; size]; size];
    for (to, row) in disposition_rates.iter().enumerate() {
        for (from, rate) in row.iter().enumerate() {
            rates[to][from] = rate.value();
        }
    }
    for (index, depot) in depots.iter().enumerate() {
        let rate = depot.rate_constant.value();
        rates[0][n + index] = rate;
        rates[n + index][n + index] = -rate;
    }
    let mut inflow = vec![0.0; size];
    inflow[0] = state.infusion_rate.value();
    for (index, forcing) in state.depot_forcing_rate.iter().enumerate() {
        inflow[n + index] = forcing.value();
    }
    let mut output = vec![0.0; size];
    output[0] = 1.0 / disposition.central_volume.value();
    crate::derived_metrics::probe::LinearGenerator {
        rates,
        inflow,
        output,
        offset: 0.0,
    }
}

fn concentration_with_absorption<T: DualNumber>(
    state: &MammillaryState<T>,
    absorption: Option<&AbsorptionModel>,
    histories: &[ResolvedDose<T>],
    time: f64,
    disposition: &Disposition<T>,
) -> Result<T> {
    let mut central = state.compartments[0].clone();
    if absorption.is_some() {
        let propagator = disposition.propagator()?;
        let dimension = disposition.central_clearance.dimension();
        for dose in histories {
            let [response] = absorption_response(dose, time, &propagator, 0..1, dimension)?
                .try_into()
                .map_err(|_| MantraError::Numerical("one central response expected".into()))?;
            central = central.add(&response);
        }
    }
    Ok(central.divide(&disposition.central_volume))
}

fn identity<T: DualNumber>(size: usize, dimension: usize) -> Matrix<T> {
    let mut m = vec![vec![T::constant(0.0, dimension); size]; size];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = T::constant(1.0, dimension);
    }
    m
}

fn mat_mul<T: DualNumber>(a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
    let n = a.len();
    let dimension = a[0][0].dimension();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let mut sum = T::constant(0.0, dimension);
                    for k in 0..n {
                        sum = sum.add_owned(&a[i][k].multiply(&b[k][j]));
                    }
                    sum
                })
                .collect()
        })
        .collect()
}

/// `A - lambda * I`.
fn shifted<T: DualNumber>(a: &Matrix<T>, lambda: &T) -> Matrix<T> {
    let mut result = a.clone();
    for (i, row) in result.iter_mut().enumerate() {
        row[i] = row[i].clone().subtract_owned(lambda);
    }
    result
}

/// Faddeev-LeVerrier: the monic characteristic polynomial coefficients `[c_{n-1}, ..., c_0]` of
/// `det(lambda*I - a) = lambda^n + c_{n-1} lambda^{n-1} + ... + c_0`, for any square `a` — no
/// degree-specific code, only `add`/`subtract`/`multiply`/`scale`.
fn faddeev_leverrier_coefficients<T: DualNumber>(a: &Matrix<T>) -> Vec<T> {
    let n = a.len();
    let dimension = a[0][0].dimension();
    let mut m = identity::<T>(n, dimension);
    let mut coefficients = Vec::with_capacity(n);
    for k in 1..=n {
        let am = mat_mul(a, &m);
        let mut trace = T::constant(0.0, dimension);
        for (i, row) in am.iter().enumerate() {
            trace = trace.add_owned(&row[i]);
        }
        let c = trace.scale_owned(-1.0 / k as f64);
        coefficients.push(c.clone());
        let mut next = am;
        for (i, row) in next.iter_mut().enumerate() {
            row[i] = row[i].clone().add_owned(&c);
        }
        m = next;
    }
    coefficients
}

fn acos<T: DualNumber>(x: &T) -> Result<T> {
    Ok(T::constant(FRAC_PI_2, x.dimension()).subtract(&x.asin()?))
}

fn cosh<T: DualNumber>(x: &T) -> T {
    x.exp().add(&x.scale(-1.0).exp()).scale(0.5)
}

fn sinh<T: DualNumber>(x: &T) -> T {
    x.exp().subtract(&x.scale(-1.0).exp()).scale(0.5)
}

fn acosh<T: DualNumber>(x: &T) -> Result<T> {
    let inner = x
        .multiply(x)
        .subtract(&T::constant(1.0, x.dimension()))
        .sqrt()?;
    x.add(&inner).log()
}

fn asinh<T: DualNumber>(x: &T) -> Result<T> {
    let inner = x.multiply(x).add(&T::constant(1.0, x.dimension())).sqrt()?;
    x.add(&inner).log()
}

/// The two real roots of the monic quadratic `t^2 + b*t + c = 0`, clamping a tiny negative
/// discriminant (floating-point-error-scale only) to zero.
fn quadratic_roots<T: DualNumber>(b: &T, c: &T) -> Result<[T; 2]> {
    let dimension = b.dimension();
    let discriminant = b.multiply(b).subtract(&c.scale(4.0));
    let clamped = discriminant.max(&T::constant(0.0, dimension));
    let root = clamped.sqrt()?;
    let negative_b = b.scale(-1.0);
    Ok([
        negative_b.subtract(&root).scale(0.5),
        negative_b.add(&root).scale(0.5),
    ])
}

/// The real root(s) of the monic cubic `t^3 + b*t^2 + c*t + d = 0`: three real roots via the
/// trigonometric method when the (depressed) discriminant is nonnegative, otherwise the single
/// real root via the hyperbolic Cardano formula (both `p < 0` and `p >= 0` branches, since the
/// depressed coefficient's sign is not fixed for an arbitrary cubic — only the *physical*
/// mammillary eigenproblem is guaranteed `p < 0` with three real roots; this general solver is
/// also used for `quartic_roots`'s resolvent cubic, which is not guaranteed either).
fn real_cubic_roots<T: DualNumber>(b: &T, c: &T, d: &T) -> Result<Vec<T>> {
    let dimension = b.dimension();
    let one_third = 1.0 / 3.0;
    let p = c.subtract(&b.multiply(b).scale(one_third));
    let q = b
        .multiply(b)
        .multiply(b)
        .scale(2.0 / 27.0)
        .subtract(&b.multiply(c).scale(one_third))
        .add(d);
    let shift = b.scale(-one_third);
    let discriminant = p
        .multiply(&p)
        .multiply(&p)
        .scale(-4.0)
        .subtract(&q.multiply(&q).scale(27.0));

    if discriminant.value() >= -1e-9 && p.value() < 0.0 {
        let sqrt_neg_p_over_3 = p.scale(-one_third).sqrt()?;
        let m = sqrt_neg_p_over_3.scale(2.0);
        let arg = q.scale(3.0).divide(&p.multiply(&m));
        let clamped = arg
            .max(&T::constant(-1.0, dimension))
            .min(&T::constant(1.0, dimension));
        let theta = acos(&clamped)?;
        Ok((0..3)
            .map(|k| {
                let angle = theta
                    .scale(one_third)
                    .subtract(&T::constant(2.0 * PI * k as f64 / 3.0, dimension));
                m.multiply(&angle.cos()).add(&shift)
            })
            .collect())
    } else if p.value() < 0.0 {
        let sqrt_neg_p_over_3 = p.scale(-one_third).sqrt()?;
        let reciprocal = T::constant(1.0, dimension).divide(&sqrt_neg_p_over_3);
        let sign = if q.value() >= 0.0 { 1.0 } else { -1.0 };
        let inner = q
            .abs()
            .scale(-3.0)
            .divide(&p.scale(2.0))
            .multiply(&reciprocal)
            .max(&T::constant(1.0, dimension));
        let magnitude = sqrt_neg_p_over_3
            .scale(2.0)
            .multiply(&cosh(&acosh(&inner)?.scale(one_third)));
        Ok(vec![magnitude.scale(-sign).add(&shift)])
    } else {
        let sqrt_p_over_3 = p.scale(one_third).sqrt()?;
        let reciprocal = T::constant(1.0, dimension).divide(&sqrt_p_over_3);
        let inner = q.scale(3.0).divide(&p.scale(2.0)).multiply(&reciprocal);
        let magnitude = sqrt_p_over_3
            .scale(-2.0)
            .multiply(&sinh(&asinh(&inner)?.scale(one_third)));
        Ok(vec![magnitude.add(&shift)])
    }
}

/// The four roots of the monic quartic `t^4 + b*t^3 + c*t^2 + d*t + e = 0` via Ferrari's method:
/// depress, solve the resolvent cubic (via `real_cubic_roots`) for a root `y0`, then factor into
/// two quadratics. Handles the `q == 0` (biquadratic) special case directly, since Ferrari's
/// construction divides by `q`.
fn quartic_roots<T: DualNumber>(b: &T, c: &T, d: &T, e: &T) -> Result<Vec<T>> {
    let dimension = b.dimension();
    let p = c.subtract(&b.multiply(b).scale(3.0 / 8.0));
    let q = b
        .multiply(b)
        .multiply(b)
        .scale(1.0 / 8.0)
        .subtract(&b.multiply(c).scale(0.5))
        .add(d);
    let r = b
        .multiply(b)
        .multiply(b)
        .multiply(b)
        .scale(-3.0 / 256.0)
        .add(&b.multiply(b).multiply(c).scale(1.0 / 16.0))
        .subtract(&b.multiply(d).scale(0.25))
        .add(e);
    let shift = b.scale(-0.25);

    if q.value().abs() <= 1e-9 {
        let u_roots = quadratic_roots(&p, &r)?;
        let mut roots = Vec::with_capacity(4);
        for u in &u_roots {
            let clamped = u.max(&T::constant(0.0, dimension));
            let s = clamped.sqrt()?;
            roots.push(s.add(&shift));
            roots.push(s.scale(-1.0).add(&shift));
        }
        return Ok(roots);
    }

    let resolvent_c = p.multiply(&p).scale(0.25).subtract(&r);
    let resolvent_d = q.multiply(&q).scale(-0.125);
    let y_roots = real_cubic_roots(&p, &resolvent_c, &resolvent_d)?;
    let mut y0 = y_roots[0].clone();
    for y in &y_roots[1..] {
        y0 = y0.max(y);
    }
    let m = y0.scale(2.0).max(&T::constant(1e-12, dimension)).sqrt()?;
    let half_q_over_m = q.scale(0.5).divide(&m);
    let base = p.scale(0.5).add(&y0);
    let c_a = base.add(&half_q_over_m);
    let c_b = base.subtract(&half_q_over_m);
    let roots_a = quadratic_roots(&m.scale(-1.0), &c_a)?;
    let roots_b = quadratic_roots(&m, &c_b)?;
    Ok(vec![
        roots_a[0].add(&shift),
        roots_a[1].add(&shift),
        roots_b[0].add(&shift),
        roots_b[1].add(&shift),
    ])
}

/// The root of smallest magnitude, recomputed from the others by Vieta's product: the product of
/// a matrix's eigenvalues is its determinant. The closed forms above compute the smallest root as
/// the difference of two nearly equal numbers (the quadratic's `(-b + sqrt(b^2 - 4c)) / 2`, the
/// cubic's `m cos(theta) - b/3`), which loses `|b| / |root|` of its relative precision, and the
/// Faddeev-LeVerrier constant term loses as much to the same cancellation, so the determinant
/// must come from the parameters themselves: for a mammillary matrix it is `(-1)^n (CL/V)
/// prod_i (Q_i/VP_i)`, a product of positive factors (`mammillary_spectral_decomposition`). A
/// two-compartment disposition with an inter-compartmental clearance a hundred times the
/// elimination clearance kept six digits of its elimination eigenvalue through the closed form,
/// and a fit that walks `Q` toward infinity (a one-compartment truth screened against a
/// two-compartment candidate, issue #50) evaluated a kernel whose slow eigenvalue had none, so
/// every conditional-mode search failed and the objective was noise the fit descended. The
/// division carries the derivatives with the same precision. Returned unchanged where the solver
/// gave fewer roots than the degree (the cubic's single-real-root branch, which the physical
/// eigenproblem never takes) or the product of the others is not a finite nonzero number.
fn polish_smallest_root_by_vieta<T: DualNumber>(mut roots: Vec<T>, determinant: &T) -> Vec<T> {
    let degree = roots.len();
    if degree < 2 {
        return roots;
    }
    let smallest = (0..degree)
        .min_by(|&i, &j| roots[i].value().abs().total_cmp(&roots[j].value().abs()))
        .unwrap();
    let mut product_of_others = T::constant(1.0, determinant.dimension());
    for (j, root) in roots.iter().enumerate() {
        if j != smallest {
            product_of_others = product_of_others.multiply_owned(root);
        }
    }
    let product = product_of_others.value();
    if product == 0.0 || !product.is_finite() {
        return roots;
    }
    roots[smallest] = determinant.divide(&product_of_others);
    roots
}

/// The eigenvalues of a compartmental mammillary rate matrix of size 2-4 — the only place this
/// module branches on peripheral count, per the Abel-Ruffini bound (see module doc). Given the
/// matrix's determinant formed without cancellation, the root of smallest magnitude (the
/// elimination eigenvalue) is taken from Vieta's product (`polish_smallest_root_by_vieta`), never
/// from the closed form's cancellation; without one, the closed forms stand.
fn eigenvalues<T: DualNumber>(a: &Matrix<T>, determinant: Option<&T>) -> Result<Vec<T>> {
    let coefficients = faddeev_leverrier_coefficients(a);
    let roots = match coefficients.as_slice() {
        [c0] => vec![c0.scale(-1.0)],
        [b, c] => quadratic_roots(b, c)?.to_vec(),
        [b, c, d] => real_cubic_roots(b, c, d)?,
        [b, c, d, e] => quartic_roots(b, c, d, e)?,
        // Compilation resolves more peripherals to the matrix-exponential backend (issue #92);
        // only a spectral decomposition asked of such a matrix arrives here.
        _ => {
            return Err(MantraError::Unsupported(
                "the analytical spectral kernel solves at most 3 peripheral compartments (a \
quartic characteristic polynomial); a mammillary_linear component with more executes on the \
matrix-exponential backend"
                    .into(),
            ))
        }
    };
    Ok(match determinant {
        Some(determinant) if roots.len() == a.len() => {
            polish_smallest_root_by_vieta(roots, determinant)
        }
        _ => roots,
    })
}

/// Sylvester's (Lagrange-interpolation) spectral projectors `L_i = prod_{j!=i} (A - lambda_j I) /
/// (lambda_i - lambda_j)`, so that `f(A) = sum_i f(lambda_i) L_i` for any scalar function `f`.
fn projectors<T: DualNumber>(a: &Matrix<T>, eigenvalues: &[T]) -> Vec<Matrix<T>> {
    let n = a.len();
    let dimension = a[0][0].dimension();
    eigenvalues
        .iter()
        .enumerate()
        .map(|(i, lambda_i)| {
            let mut projector = identity::<T>(n, dimension);
            let mut denominator = T::constant(1.0, dimension);
            for (j, lambda_j) in eigenvalues.iter().enumerate() {
                if i == j {
                    continue;
                }
                projector = mat_mul(&projector, &shifted(a, lambda_j));
                denominator = denominator.multiply_owned(&lambda_i.subtract(lambda_j));
            }
            projector
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|v| v.divide_owned(&denominator))
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// One depot's engine-side individual values: the first-order rate constant into central, plus
/// the metadata (`dosing`, `dose_fraction`) `simulate_subject_forward` needs to route dosing
/// events. `unpack` builds this from `CompiledDepotCompartment` plus the flat individual-value
/// order `ExecutableModelPlan::mammillary_component_ids` defines.
pub(crate) struct DepotSpec<T: DualNumber> {
    rate_constant: T,
    dosing: DepotDosing,
    dose_fraction: Option<T>,
    /// The event-scoped individual parameter that supplies this depot's dose fraction at each
    /// dose's nominal time (issue #99); `dose_fraction` is `None` then.
    event_scoped_fraction: Option<mantra_model::SemanticId>,
    /// The depot's release (issue #171): its share of an instantaneous dose enters over a window.
    release: Option<ReleaseSpec<T>>,
}

/// A depot release's resolved duration and lag (issue #171). `fixed` when both are literals, so a
/// window opened at a data time stays at data times.
#[derive(Clone)]
pub(crate) struct ReleaseSpec<T: DualNumber> {
    duration: T,
    lag: T,
    fixed: bool,
}

/// One edge of a depot release window (issue #171): at `time`, the depot's forcing rate gains
/// (`start`) or loses `rate`. The stop carries the rate its start added, so a window closes exactly
/// what it opened whatever the parameters in force by then.
struct ReleaseEdge<T: DualNumber> {
    time: crate::dose_events::EventTime<T>,
    depot: usize,
    rate: T,
    start: bool,
}

/// `time + by`, at a data time when both are data.
fn event_time_after<T: DualNumber>(
    time: &crate::dose_events::EventTime<T>,
    by: &T,
    fixed: bool,
) -> crate::dose_events::EventTime<T> {
    if fixed && time.dual.is_none() {
        return crate::dose_events::EventTime::fixed(time.value + by.value());
    }
    let dual = time
        .dual
        .clone()
        .unwrap_or_else(|| T::constant(time.value, by.dimension()))
        .add(by);
    crate::dose_events::EventTime {
        value: dual.value(),
        dual: Some(dual),
    }
}

/// The fraction of a dose a depot receives: the event-scoped value fixed at the dose's nominal
/// time when the depot declares one, the seeded individual value otherwise (issue #99).
fn resolved_depot_fraction<T: DualNumber>(
    depot: &DepotSpec<T>,
    seeded: &T,
    extras: &std::collections::BTreeMap<mantra_model::SemanticId, T>,
) -> Result<T> {
    match &depot.event_scoped_fraction {
        Some(id) => extras.get(id).cloned().ok_or_else(|| {
            MantraError::Validation(format!("unresolved event-scoped dose fraction {}", id.0))
        }),
        None => Ok(seeded.clone()),
    }
}

/// Where one instantaneous extravascular dose goes once it arrives (after its dose-level lag):
/// each bolus depot's share into the depot at once or through its release window, and, for a
/// complex administration (issue #171), the submodel's share into the absorption history. A
/// complex dose's fractions must sum to one.
#[allow(clippy::too_many_arguments)]
fn deliver_extravascular<T: DualNumber>(
    kernel: &CompiledMammillaryLinear,
    amount: &T,
    arrival: &crate::dose_events::EventTime<T>,
    source_row: usize,
    extras: &std::collections::BTreeMap<mantra_model::SemanticId, T>,
    depots: &[DepotSpec<T>],
    bolus_targets: &[(usize, T)],
    absorption_values: &[T],
    state: &mut MammillaryState<T>,
    releases: &mut Vec<ReleaseEdge<T>>,
    histories: &mut Vec<ResolvedDose<T>>,
) -> Result<()> {
    debug_assert!(!bolus_targets.is_empty());
    let dimension = amount.dimension();
    let mut shares = Vec::with_capacity(bolus_targets.len());
    for (index, seeded) in bolus_targets {
        shares.push((
            *index,
            resolved_depot_fraction(&depots[*index], seeded, extras)?,
        ));
    }
    if let (Some(share), Some(submodel)) = (
        kernel.dosing.complex_share(),
        kernel.dosing.absorption_model(),
    ) {
        let event_scoped = kernel.event_scoped_fractions.contains(&share.dose_fraction);
        let (fraction, submodel_values) = if event_scoped {
            let fraction = extras.get(&share.dose_fraction).cloned().ok_or_else(|| {
                MantraError::Validation(format!(
                    "unresolved event-scoped dose fraction {}",
                    share.dose_fraction.0
                ))
            })?;
            (fraction, absorption_values)
        } else {
            let (fraction, rest) = absorption_values.split_first().ok_or_else(|| {
                MantraError::Validation(
                    "complex administration individual-value layout does not match compiled \
sources"
                        .into(),
                )
            })?;
            (fraction.clone(), rest)
        };
        let mut sum = fraction.value();
        let mut listed = vec![format!("absorption {}", fraction.value())];
        let in_domain = |value: f64| value > 0.0 && value < 1.0;
        let mut admissible = in_domain(fraction.value());
        for (index, depot_fraction) in &shares {
            sum += depot_fraction.value();
            admissible &= in_domain(depot_fraction.value());
            listed.push(format!("depot_{} {}", index + 1, depot_fraction.value()));
        }
        if !admissible || (sum - 1.0).abs() > COMPLEX_FRACTION_TOLERANCE {
            return Err(MantraError::Validation(format!(
                "complex administration fractions sum to {sum} at the dose of source row \
{source_row} ({}), not 1 with each in (0, 1) (issue #171)",
                listed.join(", ")
            )));
        }
        // The submodel's share arrives with the dose: its event slots receive the share (amount,
        // a bioavailability of one, no further lag); its own sources come from the layout.
        let event = EventValues {
            amount: Some(amount.multiply(&fraction)),
            rate: None,
            duration: None,
            lag: Some(T::constant(0.0, dimension)),
            bioavailability: Some(T::constant(1.0, dimension)),
        };
        let mut evaluate = |id: &mantra_model::SemanticId| -> Result<T> {
            Err(MantraError::Unsupported(format!(
                "the complex submodel's event-scoped source {} was not refused at compile time",
                id.0
            )))
        };
        let no_event_scoped = std::collections::BTreeSet::new();
        let mut cursor = SourceCursor {
            individual: submodel_values,
            index: 0,
            dimension,
            event_scoped: &no_event_scoped,
            evaluate: &mut evaluate,
            recorded_row: None,
        };
        // The dose's own `dose_values` were resolved before the split; the share has none.
        let mut dose = resolve_dose(
            submodel,
            &mut cursor,
            &event,
            arrival.value,
            &mantra_model::DoseValueSources::default(),
        )?;
        if let Some(moved) = &arrival.dual {
            dose.model
                .shift_lags(&moved.subtract(&T::constant(moved.value(), dimension)));
        }
        histories.push(dose);
    }
    for (index, fraction) in shares {
        let share = amount.multiply(&fraction);
        match &depots[index].release {
            None => state.depot_amounts[index] = state.depot_amounts[index].add(&share),
            Some(release) => {
                let opens = event_time_after(arrival, &release.lag, release.fixed);
                let closes = event_time_after(&opens, &release.duration, release.fixed);
                let rate = share.divide(&release.duration);
                releases.push(ReleaseEdge {
                    time: opens,
                    depot: index,
                    rate: rate.clone(),
                    start: true,
                });
                releases.push(ReleaseEdge {
                    time: closes,
                    depot: index,
                    rate,
                    start: false,
                });
            }
        }
    }
    Ok(())
}

/// How far a complex administration's fractions may sum from one (issue #171), as the parallel
/// absorption pathways' own.
const COMPLEX_FRACTION_TOLERANCE: f64 = 1e-9;

struct MammillaryState<T: DualNumber> {
    /// `[central, peripheral_1..n]` only — depots are tracked separately below; see the module
    /// doc comment for why folding them into this matrix would needlessly cost peripheral-count
    /// budget for a one-directional edge that doesn't need root-finding at all.
    compartments: Vec<T>,
    /// Central's own directly-dosed constant forcing rate (IV infusion only).
    infusion_rate: T,
    /// Each depot's own amount and active constant forcing rate (zero-order dosing), in
    /// declaration order — parallel to the `depots: &[DepotSpec<T>]` argument `propagate` and
    /// `simulate_subject_forward` are called with.
    depot_amounts: Vec<T>,
    depot_forcing_rate: Vec<T>,
    time: f64,
    /// The derivative carrier of `time` when it depends on a model parameter (issue #99).
    dual_time: Option<T>,
}

pub(crate) fn mammillary_rate_matrix<T: DualNumber>(
    central_clearance: &T,
    central_volume: &T,
    peripherals: &[(T, T)],
) -> Matrix<T> {
    let dimension = central_clearance.dimension();
    let size = peripherals.len() + 1;
    let k10 = central_clearance.divide(central_volume);
    let outflows: Vec<T> = peripherals
        .iter()
        .map(|(q, _)| q.divide(central_volume))
        .collect();
    let inflows: Vec<T> = peripherals.iter().map(|(q, v)| q.divide(v)).collect();

    let mut a = vec![vec![T::constant(0.0, dimension); size]; size];
    let mut central_outflow = k10;
    for outflow in &outflows {
        central_outflow = central_outflow.add_owned(outflow);
    }
    a[0][0] = central_outflow.scale_owned(-1.0);
    for i in 0..peripherals.len() {
        a[0][i + 1] = inflows[i].clone();
        a[i + 1][0] = outflows[i].clone();
        a[i + 1][i + 1] = inflows[i].scale(-1.0);
    }
    a
}

pub(crate) fn mammillary_spectral_decomposition<T: DualNumber>(
    central_clearance: &T,
    central_volume: &T,
    peripherals: &[(T, T)],
) -> Result<(Vec<T>, Vec<Matrix<T>>)> {
    let a = mammillary_rate_matrix(central_clearance, central_volume, peripherals);
    // The determinant from the parameters, a product of positive factors with the sign of
    // `(-1)^n`: what Vieta's product needs where the closed forms and the characteristic
    // polynomial's constant term cancel (`polish_smallest_root_by_vieta`).
    let mut determinant = central_clearance.divide(central_volume);
    for (q, v) in peripherals {
        determinant = determinant.multiply_owned(&q.divide(v));
    }
    if a.len() % 2 == 1 {
        determinant = determinant.scale_owned(-1.0);
    }
    if let Some(decomposition) =
        arrowhead_decomposition(central_clearance, central_volume, peripherals)
    {
        return Ok(decomposition);
    }
    let e = eigenvalues(&a, Some(&determinant))?;
    let p = projectors(&a, &e);
    Ok((e, p))
}

/// The coefficients, by ascending power, of the product of two polynomials.
fn polynomial_product<T: DualNumber>(a: &[T], b: &[T]) -> Vec<T> {
    let dimension = a[0].dimension();
    let mut out = vec![T::constant(0.0, dimension); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] = out[i + j].clone().add_owned(&x.multiply(y));
        }
    }
    out
}

/// The value and the first derivative of a polynomial (ascending powers) at `x`, by Horner.
fn polynomial_and_derivative<T: DualNumber>(coefficients: &[T], x: &T) -> (T, T) {
    let dimension = x.dimension();
    let mut value = T::constant(0.0, dimension);
    let mut derivative = T::constant(0.0, dimension);
    for c in coefficients.iter().rev() {
        derivative = derivative.multiply(x).add_owned(&value);
        value = value.multiply(x).add_owned(c);
    }
    (value, derivative)
}

/// The spectral decomposition of a mammillary rate matrix from its structure, with no
/// cancellation that grows with the rates (issue #50).
///
/// The matrix is an arrowhead: central `-(k10 + sum_i k1i)`, peripheral `-ki1`, couplings `ki1`
/// into central and `k1i` out of it, with `k10 = CL/V`, `k1i = Q_i/V`, `ki1 = Q_i/VP_i`. Its
/// characteristic polynomial is `(l + k10) prod_i (l + ki1) + sum_i k1i l prod_(j!=i) (l + kj1)`,
/// whose coefficients are sums of positive products, where the trace-and-minor coefficients
/// (Faddeev-LeVerrier) cancel the `k1i ki1` products of a fast peripheral against each other. Its
/// roots `-mu` satisfy the secular equation `k10 + sum_i k1i - mu = sum_i k1i ki1 / (ki1 - mu)`,
/// strictly decreasing in `mu` between consecutive peripheral rates, so exactly one root lies in
/// `(0, d_1)`, one in each `(d_i, d_(i+1))` and one above `d_n` (the rates `d` sorted): each is
/// found by a bracketed Newton iteration on the polynomial, and the brackets keep them distinct,
/// where the closed forms (the cubic's `m cos(theta / 3) - b / 3` near `|arg| = 1`) lost both
/// small eigenvalues of a three-compartment disposition whose second peripheral exchanged at
/// `Q2 = 1.8e8 L/h` to `1e-3` relative and a fit on one-compartment data descended that error.
/// The projector of an eigenvalue `l` is `x y^T / (y^T x)` with the right eigenvector `x = (1,
/// k1i / (l + ki1))` and the left `y = (1, ki1 / (l + ki1))`, whose normalizer `1 + sum_i k1i ki1
/// / (l + ki1)^2` is a sum of positive terms, where the Sylvester product of `A - l_j I` cancels
/// in proportion to the fast rate. The derivatives are carried by three Newton steps from the
/// converged value in the derivative arithmetic (each doubles the order it carries exactly).
/// `None` where the structure gives no bracket (no peripheral, a nonpositive or non-finite rate,
/// two peripheral rates within `1e-8` of each other, whose root sits on the shared pole), and the
/// caller keeps the closed forms.
fn arrowhead_decomposition<T: DualNumber>(
    central_clearance: &T,
    central_volume: &T,
    peripherals: &[(T, T)],
) -> Option<(Vec<T>, Vec<Matrix<T>>)> {
    if peripherals.is_empty() {
        return None;
    }
    let dimension = central_clearance.dimension();
    let k10 = central_clearance.divide(central_volume);
    let outflows: Vec<T> = peripherals
        .iter()
        .map(|(q, _)| q.divide(central_volume))
        .collect();
    let inflows: Vec<T> = peripherals.iter().map(|(q, v)| q.divide(v)).collect();
    let positive = |x: &T| x.value().is_finite() && x.value() > 0.0;
    if !positive(&k10) || !outflows.iter().all(positive) || !inflows.iter().all(positive) {
        return None;
    }
    let mut rates: Vec<f64> = inflows.iter().map(DualNumber::value).collect();
    rates.sort_by(f64::total_cmp);
    if rates.windows(2).any(|w| w[1] - w[0] <= 1e-8 * w[1]) {
        return None;
    }
    // The characteristic polynomial in `l`, ascending powers, from positive products.
    let one = T::constant(1.0, dimension);
    let linear = |c: &T| vec![c.clone(), one.clone()];
    let mut polynomial = linear(&k10);
    for inflow in &inflows {
        polynomial = polynomial_product(&polynomial, &linear(inflow));
    }
    for (i, outflow) in outflows.iter().enumerate() {
        let mut term = vec![T::constant(0.0, dimension), outflow.clone()];
        for (j, inflow) in inflows.iter().enumerate() {
            if j != i {
                term = polynomial_product(&term, &linear(inflow));
            }
        }
        for (k, c) in term.into_iter().enumerate() {
            polynomial[k] = polynomial[k].clone().add_owned(&c);
        }
    }
    let values: Vec<f64> = polynomial.iter().map(DualNumber::value).collect();
    let at = |mu: f64| -> (f64, f64) {
        let l = -mu;
        let (mut p, mut dp) = (0.0, 0.0);
        for c in values.iter().rev() {
            dp = dp * l + p;
            p = p * l + c;
        }
        (p, dp)
    };
    let bound = 2.0
        * (k10.value()
            + outflows.iter().map(DualNumber::value).sum::<f64>()
            + inflows.iter().map(DualNumber::value).sum::<f64>());
    let mut edges = vec![0.0];
    edges.extend(rates.iter().copied());
    edges.push(bound);
    let mut roots = Vec::with_capacity(edges.len() - 1);
    for bracket in edges.windows(2) {
        let (mut lo, mut hi) = (bracket[0], bracket[1]);
        let (p_lo, _) = at(lo);
        let (p_hi, _) = at(hi);
        if p_lo == 0.0 || p_hi == 0.0 || p_lo.signum() == p_hi.signum() {
            return None;
        }
        let rising = p_hi > p_lo;
        let mut mu = 0.5 * (lo + hi);
        for _ in 0..400 {
            let (p, dp) = at(mu);
            if p == 0.0 {
                break;
            }
            if (p > 0.0) == rising {
                hi = mu;
            } else {
                lo = mu;
            }
            // `p` is in `l = -mu`, so `dp/dmu = -dp`.
            let newton = mu + p / dp;
            let next = if dp != 0.0 && newton > lo && newton < hi {
                newton
            } else {
                0.5 * (lo + hi)
            };
            let converged = (next - mu).abs() <= 4.0 * f64::EPSILON * mu.abs();
            mu = next;
            if converged || hi - lo <= 4.0 * f64::EPSILON * hi {
                break;
            }
        }
        roots.push(-mu);
    }
    // The roots in the derivative arithmetic, by Newton steps from the converged values.
    let mut eigenvalues = Vec::with_capacity(roots.len());
    for root in roots {
        let mut l = T::constant(root, dimension);
        for _ in 0..3 {
            let (p, dp) = polynomial_and_derivative(&polynomial, &l);
            if dp.value() == 0.0 || !dp.value().is_finite() {
                return None;
            }
            l = l.subtract(&p.divide(&dp));
        }
        if !l.value().is_finite() {
            return None;
        }
        eigenvalues.push(l);
    }
    let n = peripherals.len() + 1;
    let mut projectors = Vec::with_capacity(n);
    for l in &eigenvalues {
        let shifted: Vec<T> = inflows.iter().map(|k| l.add(k)).collect();
        let mut right = vec![one.clone()];
        let mut left = vec![one.clone()];
        let mut normalizer = one.clone();
        for ((outflow, inflow), s) in outflows.iter().zip(&inflows).zip(&shifted) {
            if s.value() == 0.0 {
                return None;
            }
            right.push(outflow.divide(s));
            left.push(inflow.divide(s));
            normalizer = normalizer.add_owned(&outflow.multiply(inflow).divide(&s.multiply(s)));
        }
        let projector: Matrix<T> = right
            .iter()
            .map(|r| {
                left.iter()
                    .map(|c| r.multiply(c).divide(&normalizer))
                    .collect()
            })
            .collect();
        projectors.push(projector);
    }
    Some((eigenvalues, projectors))
}

/// The disposition parameters of a mammillary kernel with their spectral decomposition.
///
/// The eigenvalues and projectors depend on the parameters alone, and a loop takes many steps
/// and reads many observations between two changes of them (a covariate breakpoint, an occasion
/// or period switch). They are formed on first use and kept, by the function a step used to
/// call every time, so a step reads the values it used to compute (issue #17). On first use
/// rather than on construction: the decomposition can fail, and it fails where it used to, for
/// the caller that used to see it.
pub(crate) struct Disposition<T: DualNumber> {
    pub central_clearance: T,
    pub central_volume: T,
    pub peripherals: Vec<(T, T)>,
    backend: CompiledMammillaryBackend,
    spectral: std::cell::OnceCell<(Vec<T>, Vec<Matrix<T>>)>,
    /// The rate matrix, for the matrix-exponential backend, formed on first use like `spectral`.
    rates: std::cell::OnceCell<Matrix<T>>,
}

/// How a disposition is propagated: by its modes, or by the exponential of its rate matrix
/// (issue #92). The two operations the kernel asks of it — a segment step and an absorption input
/// convolved with it — are each written once per variant.
pub(crate) enum Propagator<'a, T: DualNumber> {
    Spectral {
        eigenvalues: &'a [T],
        projectors: &'a [Matrix<T>],
    },
    Exponential {
        rates: &'a Matrix<T>,
    },
}

impl<T: DualNumber> Propagator<'_, T> {
    /// What a first-order input of `amount` at `rate`, started `elapsed` ago, has put into each
    /// disposition compartment of `rows`.
    fn first_order(
        &self,
        rows: std::ops::Range<usize>,
        elapsed: &T,
        amount: &T,
        rate: &T,
    ) -> Result<Vec<T>> {
        match self {
            Self::Spectral {
                eigenvalues,
                projectors,
            } => {
                let modal: Vec<T> = eigenvalues
                    .iter()
                    .map(|lambda| modal_first_order(lambda, elapsed, amount, rate))
                    .collect();
                Ok(modal_rows(rows, &modal, projectors))
            }
            Self::Exponential { rates } => {
                let mut column =
                    crate::mammillary_exponential::first_order_input(rates, elapsed, amount, rate)?;
                column.truncate(rows.end);
                Ok(column.split_off(rows.start))
            }
        }
    }

    /// What a constant input of `amount` over `duration`, started `elapsed` ago, has put into
    /// each disposition compartment of `rows`.
    fn zero_order(
        &self,
        rows: std::ops::Range<usize>,
        elapsed: &T,
        amount: &T,
        duration: &T,
    ) -> Result<Vec<T>> {
        match self {
            Self::Spectral {
                eigenvalues,
                projectors,
            } => {
                let modal = eigenvalues
                    .iter()
                    .map(|lambda| modal_zero_order(lambda, elapsed, amount, duration))
                    .collect::<Result<Vec<T>>>()?;
                Ok(modal_rows(rows, &modal, projectors))
            }
            Self::Exponential { rates } => {
                let mut column = crate::mammillary_exponential::zero_order_input(
                    rates, elapsed, amount, duration,
                )?;
                column.truncate(rows.end);
                Ok(column.split_off(rows.start))
            }
        }
    }
}

impl<T: DualNumber> Propagator<'_, T> {
    /// What a transit input of `amount` (a Gamma(`n`, `ktr`) density), started `elapsed` ago,
    /// has put into each disposition compartment of `rows` (issue #171): the convolution with
    /// each mode, `transit_absorption_linear`'s own, on the spectral backend. Compilation refuses
    /// a transit submodel on the matrix-exponential backend, which has no such form.
    fn transit(
        &self,
        rows: std::ops::Range<usize>,
        elapsed: &T,
        amount: &T,
        ktr: &T,
        n: &T,
    ) -> Result<Vec<T>> {
        match self {
            Self::Spectral {
                eigenvalues,
                projectors,
            } => {
                let modal = eigenvalues
                    .iter()
                    .map(|lambda| {
                        crate::transit_absorption::transit_mode_convolution_with_time(
                            ktr,
                            n,
                            &lambda.scale(-1.0),
                            elapsed,
                        )
                        .map(|mode| mode.multiply(amount))
                    })
                    .collect::<Result<Vec<T>>>()?;
                Ok(modal_rows(rows, &modal, projectors))
            }
            Self::Exponential { .. } => Err(MantraError::Unsupported(
                "transit absorption has no matrix-exponential form (issue #171)".into(),
            )),
        }
    }
}

/// `Σ_j P_j[row][0]·modal_j` for each row of `rows`, summed in mode order.
fn modal_rows<T: DualNumber>(
    rows: std::ops::Range<usize>,
    modal: &[T],
    projectors: &[Matrix<T>],
) -> Vec<T> {
    rows.map(|row| {
        let mut total = T::constant(0.0, modal[0].dimension());
        for (value, projector) in modal.iter().zip(projectors) {
            total = total.add_owned(&projector[row][0].multiply(value));
        }
        total
    })
    .collect()
}

impl<T: DualNumber> Disposition<T> {
    pub(crate) fn new(
        backend: CompiledMammillaryBackend,
        central_clearance: T,
        central_volume: T,
        peripherals: Vec<(T, T)>,
    ) -> Self {
        Self {
            central_clearance,
            central_volume,
            peripherals,
            backend,
            spectral: std::cell::OnceCell::new(),
            rates: std::cell::OnceCell::new(),
        }
    }

    /// The propagator of these parameters on the compiled backend.
    pub(crate) fn propagator(&self) -> Result<Propagator<'_, T>> {
        match self.backend {
            CompiledMammillaryBackend::AnalyticalSpectral => {
                let (eigenvalues, projectors) = self.spectral()?;
                Ok(Propagator::Spectral {
                    eigenvalues,
                    projectors,
                })
            }
            CompiledMammillaryBackend::MatrixExponential => Ok(Propagator::Exponential {
                rates: self.rates.get_or_init(|| {
                    mammillary_rate_matrix(
                        &self.central_clearance,
                        &self.central_volume,
                        &self.peripherals,
                    )
                }),
            }),
        }
    }

    /// `(eigenvalues, projectors)` of these parameters' rate matrix.
    pub(crate) fn spectral(&self) -> Result<&(Vec<T>, Vec<Matrix<T>>)> {
        if let Some(spectral) = self.spectral.get() {
            return Ok(spectral);
        }
        #[cfg(test)]
        spectral_count::record();
        let spectral = mammillary_spectral_decomposition(
            &self.central_clearance,
            &self.central_volume,
            &self.peripherals,
        )?;
        Ok(self.spectral.get_or_init(|| spectral))
    }
}

/// How many spectral decompositions this thread has formed, for the test that a pass forms one
/// per parameter set and not one per step.
#[cfg(test)]
pub(crate) mod spectral_count {
    use std::cell::Cell;

    thread_local! {
        static FORMED: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn record() {
        FORMED.with(|formed| formed.set(formed.get() + 1));
    }

    /// The decompositions `body` formed on this thread.
    pub(crate) fn during<R>(body: impl FnOnce() -> R) -> (R, usize) {
        let before = FORMED.with(Cell::get);
        let out = body();
        (out, FORMED.with(Cell::get) - before)
    }
}

#[cfg(test)]
fn propagate<T: DualNumber>(
    state: &mut MammillaryState<T>,
    target: f64,
    disposition: &Disposition<T>,
    depots: &[DepotSpec<T>],
) -> Result<()> {
    propagate_to(
        state,
        &crate::dose_events::EventTime::fixed(target),
        disposition,
        depots,
    )
}

/// Advances `state` to `target` under `disposition`, by the step that is written once for one
/// lane and for several (`kernel_steps::mammillary::advance`).
/// The spectral step by [`crate::kernel_program::higher_order_steps::advance`] where `T` is the
/// higher-order carrier and the interval is fixed: `true` with the amounts written, `false` where
/// the engine's step must take it.
fn compiled_spectral_step<T: DualNumber>(
    compartments: &mut [T],
    depot_amounts: &mut [T],
    inputs: &crate::kernel_steps::mammillary::Inputs<'_, T>,
    eigenvalues: &[T],
    projectors: &[Vec<Vec<T>>],
    elapsed: &crate::kernel_steps::Elapsed<T>,
) -> bool {
    let crate::kernel_steps::Elapsed::Fixed(interval) = elapsed else {
        return false;
    };
    let size = compartments.len();
    let carriers = || {
        let mut carriers = Vec::new();
        for value in eigenvalues
            .iter()
            .chain(projectors.iter().flatten().flatten())
            .chain(compartments.iter())
            .chain(depot_amounts.iter())
            .chain(std::iter::once(inputs.infusion_rate))
            .chain(inputs.depot_rates.iter().copied())
            .chain(inputs.depot_forcing_rate.iter())
        {
            carriers.push(value.as_higher_order()?);
        }
        Some(carriers)
    };
    if eigenvalues.len() != size
        || inputs.depot_rates.len() != depot_amounts.len()
        || inputs.depot_forcing_rate.len() != depot_amounts.len()
        || projectors.len() != size
        || projectors.iter().any(|projector| {
            projector.len() != size || projector.iter().any(|row| row.len() != size)
        })
    {
        return false;
    }
    let Some(carriers) = carriers() else {
        return false;
    };
    let kernel = crate::kernel_program::higher_order_steps::HigherOrderKernel::Mammillary {
        compartments: size,
        depots: depot_amounts.len(),
    };
    let Some(out) =
        crate::kernel_program::higher_order_steps::advance(kernel, *interval, &carriers)
    else {
        return false;
    };
    for (amount, advanced) in compartments
        .iter_mut()
        .chain(depot_amounts.iter_mut())
        .zip(out)
    {
        match amount.as_higher_order_mut() {
            Some(amount) => *amount = advanced,
            None => return false,
        }
    }
    true
}

fn propagate_to<T: DualNumber>(
    state: &mut MammillaryState<T>,
    target: &crate::dose_events::EventTime<T>,
    disposition: &Disposition<T>,
    depots: &[DepotSpec<T>],
) -> Result<()> {
    #[cfg(test)]
    if crate::reference_step::in_force() {
        return reference_step::propagate_to(state, target, disposition, depots);
    }
    let from = crate::dose_events::EventTime {
        value: state.time,
        dual: state.dual_time.clone(),
    };
    let elapsed = from.until(target)?;
    if elapsed.is_exactly_zero() {
        return Ok(());
    }
    let depot_rates: Vec<&T> = depots.iter().map(|depot| &depot.rate_constant).collect();
    let inputs = crate::kernel_steps::mammillary::Inputs {
        infusion_rate: &state.infusion_rate,
        depot_rates: &depot_rates,
        depot_forcing_rate: &state.depot_forcing_rate,
    };
    match disposition.propagator()? {
        // Issue #425: a step of the higher-order carrier runs as a compiled program where one
        // holds its arm, with the engine's bits; otherwise the engine's step.
        Propagator::Spectral {
            eigenvalues,
            projectors,
        } if crate::kernel_program::higher_order_steps::in_force()
            && compiled_spectral_step(
                &mut state.compartments,
                &mut state.depot_amounts,
                &inputs,
                eigenvalues,
                projectors,
                &elapsed,
            ) => {}
        Propagator::Spectral {
            eigenvalues,
            projectors,
        } => crate::kernel_steps::mammillary::advance(
            &mut state.compartments,
            &mut state.depot_amounts,
            &inputs,
            &crate::kernel_steps::mammillary::Modes {
                eigenvalues,
                projectors,
            },
            &elapsed,
        ),
        Propagator::Exponential { rates } => crate::mammillary_exponential::advance(
            &mut state.compartments,
            &mut state.depot_amounts,
            &inputs,
            rates,
            &elapsed,
        )?,
    }
    state.time = target.value;
    state.dual_time = target.dual.clone();
    Ok(())
}

/// The mammillary step as it was before issue #17: every convolution formed for every row and
/// every term computed and added. Tests switch it in (`crate::reference_step::with`) to hold
/// the step above to its bits.
#[cfg(test)]
mod reference_step {
    use super::*;

    pub(super) fn propagate_to<T: DualNumber>(
        state: &mut MammillaryState<T>,
        target: &crate::dose_events::EventTime<T>,
        disposition: &Disposition<T>,
        depots: &[DepotSpec<T>],
    ) -> Result<()> {
        let from = crate::dose_events::EventTime {
            value: state.time,
            dual: state.dual_time.clone(),
        };
        let elapsed = from.until(target)?;
        if elapsed.is_exactly_zero() {
            return Ok(());
        }
        let dimension = disposition.central_clearance.dimension();
        let size = disposition.peripherals.len() + 1;
        let (eigenvalues, projectors) = disposition.spectral()?;
        let zero = T::constant(0.0, dimension);
        let mut new_state = vec![zero.clone(); size];
        for (lambda, projector) in eigenvalues.iter().zip(projectors.iter()) {
            let exp_lambda_dt = elapsed.grow(lambda);
            let infusion_convolution = segment_convolution(lambda, &zero, &elapsed, &exp_lambda_dt);
            for (k, row) in projector.iter().enumerate() {
                let mut homogeneous = zero.clone();
                for (j, entry) in row.iter().enumerate() {
                    homogeneous = homogeneous.add_owned(&entry.multiply(&state.compartments[j]));
                }
                new_state[k] = new_state[k]
                    .clone()
                    .add_owned(&homogeneous.multiply(&exp_lambda_dt));

                let infusion_term = row[0]
                    .multiply(&state.infusion_rate)
                    .multiply_owned(&infusion_convolution);
                new_state[k] = new_state[k].clone().add_owned(&infusion_term);

                for (i, depot) in depots.iter().enumerate() {
                    let depot_convolution =
                        segment_convolution(lambda, &depot.rate_constant, &elapsed, &exp_lambda_dt);
                    let bolus_term = row[0]
                        .multiply(&depot.rate_constant)
                        .multiply_owned(&state.depot_amounts[i])
                        .multiply_owned(&depot_convolution);
                    new_state[k] = new_state[k].clone().add_owned(&bolus_term);

                    let forcing_diff = infusion_convolution.subtract(&depot_convolution);
                    let forcing_term = row[0]
                        .multiply(&state.depot_forcing_rate[i])
                        .multiply_owned(&forcing_diff);
                    new_state[k] = new_state[k].clone().add_owned(&forcing_term);
                }
            }
        }
        state.compartments = new_state;

        // Each depot's own amount evolves independently of everything above (a 1-D system: bolus
        // decays at `rate`, constant forcing `F` ramps it toward `F/rate`).
        for (i, depot) in depots.iter().enumerate() {
            let decay = elapsed.decay(&depot.rate_constant);
            let steady_state = elapsed.times_owned(state.depot_forcing_rate[i].multiply(
                &one_minus_exp_neg_over(&elapsed.times(&depot.rate_constant)),
            ));
            state.depot_amounts[i] = state.depot_amounts[i]
                .clone()
                .multiply_owned(&decay)
                .add_owned(&steady_state);
        }
        state.time = target.value;
        state.dual_time = target.dual.clone();
        Ok(())
    }
}

/// Ends an absorption history's reading under `disposition` at `boundary`, where the disposition
/// is about to change (an occasion boundary, issue #100, or a series-covariate breakpoint): what
/// every dose has put into the disposition so far is folded into the state vector, and each live
/// dose is re-expressed as the inputs that remain under its frozen kinetics ([`carry_dose`]), so
/// the incoming disposition continues from exactly here. A no-op without a history.
fn fold_histories<T: DualNumber>(
    state: &mut MammillaryState<T>,
    histories: &mut Vec<ResolvedDose<T>>,
    boundary: f64,
    disposition: &Disposition<T>,
) -> Result<()> {
    if histories.is_empty() {
        return Ok(());
    }
    let dimension = disposition.central_clearance.dimension();
    let propagator = disposition.propagator()?;
    let rows = 0..state.compartments.len();
    for dose in histories.iter() {
        add_rows(
            &mut state.compartments,
            absorption_response(dose, boundary, &propagator, rows.clone(), dimension)?,
        );
    }
    *histories = histories
        .iter()
        .map(|dose| carry_dose(dose, boundary))
        .collect::<Result<_>>()?;
    Ok(())
}

/// Resolves one `Dose` record of an `absorption` model into its history entry, at the dose's
/// nominal time (issue #99 Part B). Event-scoped sources read the pre-dose amounts, computed once
/// and only if a source needs them.
#[allow(clippy::too_many_arguments)]
fn resolve_history_entry<T: DualNumber>(
    model: &ExecutableModelPlan,
    absorption: &AbsorptionModel,
    kernel: &CompiledMammillaryLinear,
    context: Option<&crate::dose_events::DoseContext<T>>,
    shared: &[T],
    record: &mantra_data::EventRecord,
    dose_time: &crate::dose_events::EventTime<T>,
    state: &MammillaryState<T>,
    histories: &[ResolvedDose<T>],
    compartment_names: &[String],
    disposition: &Disposition<T>,
) -> Result<ResolvedDose<T>> {
    let EventKind::Dose {
        administration,
        amount,
        rate,
        duration,
        lag,
        bioavailability,
        ..
    } = &record.event
    else {
        return Err(MantraError::Validation(
            "a non-dose record reached the mammillary absorption-model dose resolver".into(),
        ));
    };
    if *administration == DoseAdministration::Iv {
        // The submodel owns the extravascular route; an intravenous dose is admitted only by a
        // declaration that names an intravenous route, which this kernel mode does not.
        let shape = if rate.is_some() || duration.is_some() {
            DoseShape::IvInfusion
        } else {
            DoseShape::IvBolus
        };
        model.kernel.route_table().admit(shape)?;
        return Err(MantraError::Unsupported(
            "the mammillary absorption model does not execute an intravenous dose".into(),
        ));
    }
    // Event-supplied quantities carry the decision seed of their (source row, field), or an
    // explicit error when a seed names a field the record does not carry (issue #66).
    let dimension = disposition.central_clearance.dimension();
    let supplied = |name: &str, recorded: Option<f64>| {
        crate::dose_events::event_supplied::<T>(model, record, name, recorded, dimension)
    };
    let event = EventValues {
        amount: supplied("amount", *amount)?,
        rate: supplied("rate", *rate)?,
        duration: supplied("duration", *duration)?,
        lag: supplied("lag", *lag)?,
        bioavailability: supplied("bioavailability", *bioavailability)?,
    };
    let mut amounts: Option<std::collections::BTreeMap<mantra_model::SemanticId, T>> = None;
    let mut evaluate = |id: &mantra_model::SemanticId| -> Result<T> {
        let context = context.ok_or_else(|| {
            MantraError::Unsupported("dose resolution requires a dose context".into())
        })?;
        crate::dose_events::DoseContext::<T>::refuse_clocks(
            model,
            "the mammillary complex-dosing split",
        )?;
        // Only a parameter that reads the state needs the pre-dose amounts; a `dose_values`
        // source that does not (issue #197) evaluates against none.
        if !model.event_scoped_parameters.contains(id) {
            return context.evaluate(
                model,
                id,
                &std::collections::BTreeMap::new(),
                record.time,
                &std::collections::BTreeMap::new(),
            );
        }
        if amounts.is_none() {
            amounts = Some(pre_dose_amounts(
                absorption,
                state,
                histories,
                record.time,
                disposition,
                compartment_names,
            )?);
        }
        context.evaluate(
            model,
            id,
            amounts.as_ref().expect("computed above"),
            record.time,
            &std::collections::BTreeMap::new(),
        )
    };
    let mut cursor = SourceCursor {
        individual: shared,
        index: 0,
        dimension: disposition.central_clearance.dimension(),
        event_scoped: &kernel.event_scoped_absorption,
        evaluate: &mut evaluate,
        recorded_row: Some(record.source_row),
    };
    let block = model
        .model
        .dose_sources_for(mantra_model::DoseRoute::Extravascular);
    let mut dose = resolve_dose(absorption, &mut cursor, &event, record.time, &block)?;
    if let Some(moved) = &dose_time.dual {
        dose.model
            .shift_lags(&moved.subtract(&T::constant(moved.value(), dimension)));
    }
    Ok(dose)
}

/// The history entry of a dose a model event rule gives an absorption submodel at `arrival`
/// (issue #332): `amount` holds the rule's own bioavailability, every other quantity is the
/// submodel's (`mantra_model::model_events::compile` refuses one a record would have to give), and
/// an instant that moves enters through the lag, as a decision's dose time does.
fn generated_history_entry<T: DualNumber>(
    absorption: &AbsorptionModel,
    shared: &[T],
    amount: T,
    arrival: &crate::dose_events::EventTime<T>,
) -> Result<ResolvedDose<T>> {
    let dimension = amount.dimension();
    let event = EventValues {
        amount: Some(amount),
        rate: None,
        duration: None,
        lag: None,
        // The transit submodel takes one, or has its own and refuses another.
        bioavailability: match absorption {
            AbsorptionModel::Transit { .. } => None,
            _ => Some(T::constant(1.0, dimension)),
        },
    };
    let mut evaluate = |id: &mantra_model::SemanticId| -> Result<T> {
        Err(MantraError::Unsupported(format!(
            "a generated dose of an absorption submodel reads {} at its instant (issue #332)",
            id.0
        )))
    };
    let mut cursor = SourceCursor {
        individual: shared,
        index: 0,
        dimension,
        event_scoped: &std::collections::BTreeSet::new(),
        evaluate: &mut evaluate,
        recorded_row: None,
    };
    let mut dose = resolve_dose(
        absorption,
        &mut cursor,
        &event,
        arrival.value,
        &mantra_model::DoseValueSources::default(),
    )?;
    if let Some(moved) = &arrival.dual {
        dose.model
            .shift_lags(&moved.subtract(&T::constant(moved.value(), dimension)));
    }
    Ok(dose)
}

/// Recomputes `(central_clearance, central_volume, peripherals, depots, absorption_values)` at a
/// series-covariate breakpoint (issue #60, Stage 2) — the `mammillary_linear` sibling of
/// `crate::RecomputeClearanceVolume`, in the flat-vector-plus-`unpack` shape
/// `ExecutableModelPlan::mammillary_values` and its siblings already return. Each `KernelDispatch`
/// method builds this from the exact same `model.*_mammillary_values(eta)` call it already uses
/// once at subject entry, re-run against an updated covariate map and unpacked with the same
/// `kernel` structure — a subject with no series-backed covariate never invokes it.
#[allow(clippy::type_complexity)]
type RecomputeMammillaryValues<'a, T> =
    dyn Fn(&crate::ActiveCovariates) -> Result<(T, T, Vec<(T, T)>, Vec<DepotSpec<T>>, Vec<T>)> + 'a;

/// The `mammillary_linear` analogue of `crate::simulate_subject_forward`: the same event-loop
/// shape (bolus/extravascular dosing into central or a depot, infusion accumulation, five
/// observation-like event kinds all reading `central / central_volume`), generic over
/// `T: DualNumber` so every sensitivity order reuses this one function.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    central_clearance: T,
    central_volume: T,
    peripherals: Vec<(T, T)>,
    depots: Vec<DepotSpec<T>>,
    absorption_values: Vec<T>,
    initial: &crate::initial_state::InitialState<T>,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    breakpoints: Vec<crate::covariates::SeriesCovariateBreakpoint>,
    categorical_breakpoints: Vec<crate::covariates::CategoricalCovariateBreakpoint>,
    active_covariates: crate::ActiveCovariates,
    recompute: &RecomputeMammillaryValues<'_, T>,
    // Issue #64 stage 1: see `crate::simulate_subject_forward`'s doc comment on this parameter.
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    simulate_subject_forward_with_occasion(
        model,
        subject,
        central_clearance,
        central_volume,
        peripherals,
        depots,
        absorption_values,
        initial,
        dose_context,
        breakpoints,
        categorical_breakpoints,
        active_covariates,
        recompute,
        probes,
        None,
    )
}

/// `(bolus targets, zero-order targets)`: each eligible depot with its fraction of the dose.
type DepotTargets<T> = (Vec<(usize, T)>, Vec<(usize, T)>);

/// Each depot's first-order rate, for a depot whose dose enters at once or at a constant rate
/// (issue #495); one that releases its share over a window is refused by name.
pub(crate) fn depot_rate_constants<T: DualNumber>(depots: &[DepotSpec<T>]) -> Result<Vec<T>> {
    depots
        .iter()
        .map(|depot| {
            if depot.release.is_some() {
                return Err(MantraError::Unsupported(
                    "a steady-state reset is not computed for a depot with a release window \
                     (issue #495): write the model as a generic_ode"
                        .into(),
                ));
            }
            Ok(depot.rate_constant.clone())
        })
        .collect()
}

/// The share of an extravascular dose each depot takes, instantaneous or `finite` (issue #495).
/// A share the model reads from the state at each dose is refused by name.
pub(crate) fn depot_shares<T: DualNumber>(
    depots: &[DepotSpec<T>],
    finite: bool,
    dimension: usize,
) -> Result<Vec<(usize, T)>> {
    if depots
        .iter()
        .any(|depot| depot.event_scoped_fraction.is_some())
    {
        return Err(MantraError::Unsupported(
            "a steady-state reset is refused where a depot's dose fraction is read at each dose \
             (issue #495)"
                .into(),
        ));
    }
    let (instantaneous, constant_rate) = depot_targets(depots, dimension);
    Ok(if finite { constant_rate } else { instantaneous })
}

/// The depots an instantaneous extravascular dose enters and the depots a constant-rate one
/// does, each as `(depot index, fraction of the event's amount or rate)`.
fn depot_targets<T: DualNumber>(depots: &[DepotSpec<T>], dimension: usize) -> DepotTargets<T> {
    let one = T::constant(1.0, dimension);
    let pick = |wanted: fn(&DepotDosing) -> bool| -> Vec<(usize, T)> {
        depots
            .iter()
            .enumerate()
            .filter(|(_, d)| wanted(&d.dosing))
            .map(|(i, d)| (i, d.dose_fraction.clone().unwrap_or_else(|| one.clone())))
            .collect()
    };
    (
        pick(|d| matches!(d, DepotDosing::Bolus | DepotDosing::Both)),
        pick(|d| matches!(d, DepotDosing::ZeroOrder | DepotDosing::Both)),
    )
}

/// The amounts a mammillary state starts from: `size` compartments (central, then the
/// peripherals) and each depot's, in `CompiledComponent::compartment_names` order (issue #105).
fn initial_amounts<T: DualNumber>(
    initial: &[Option<T>],
    size: usize,
    depots: usize,
    dimension: usize,
) -> (Vec<T>, Vec<T>) {
    let amount = |index| crate::initial_state::amount_or_zero(initial, index, dimension);
    (
        (0..size).map(amount).collect(),
        (size..size + depots).map(amount).collect(),
    )
}

/// What a lane pass seeds one subject's lane with (issue #17): the parameters, spectral
/// decomposition and state [`simulate_subject_forward`] holds for the subject before its first
/// record, under `values` (in `mammillary_component_ids` order) and `initial`.
///
/// `None` for a kernel whose doses are not stepped through its state (an absorption model reads
/// them back from a history), one whose dose fractions are resolved at each dose, and where the
/// decomposition fails, which the scalar loop reports where it meets it. `None` too for the
/// matrix-exponential backend (issue #92): the lane step sums modes, and such a subject runs the
/// scalar loop, which gives the same result.
pub(crate) fn lane_seed<T: DualNumber>(
    values: Vec<T>,
    kernel: &CompiledMammillaryLinear,
    initial: &[Option<T>],
) -> Option<crate::kernel_steps::mammillary::MammillaryLanes<T>> {
    if !lane_steppable(kernel) || kernel.backend != CompiledMammillaryBackend::AnalyticalSpectral {
        return None;
    }
    let (central_clearance, central_volume, peripherals, depots, _) = unpack(values, kernel);
    if depots
        .iter()
        .any(|depot| depot.event_scoped_fraction.is_some())
    {
        return None;
    }
    let dimension = central_clearance.dimension();
    let size = peripherals.len() + 1;
    let disposition = Disposition::new(
        kernel.backend,
        central_clearance,
        central_volume,
        peripherals,
    );
    let (eigenvalues, projectors) = disposition.spectral().ok()?.clone();
    let (bolus_targets, zero_order_targets) = depot_targets(&depots, dimension);
    let (compartments, depot_amounts) = initial_amounts(initial, size, depots.len(), dimension);
    Some(crate::kernel_steps::mammillary::MammillaryLanes {
        central_volume: disposition.central_volume,
        eigenvalues,
        projectors,
        bolus_targets,
        zero_order_targets,
        compartments,
        infusion_rate: T::constant(0.0, dimension),
        depot_amounts,
        depot_forcing_rate: vec![T::constant(0.0, dimension); depots.len()],
        depot_rates: depots
            .into_iter()
            .map(|depot| depot.rate_constant)
            .collect(),
    })
}

/// Whether every dose of this kernel is stepped through its state as the lane step does it:
/// direct or depot dosing with no depot release. An absorption history, a complex
/// administration's split and a release window (issue #171) are the scalar loop's.
pub(crate) fn lane_steppable(kernel: &CompiledMammillaryLinear) -> bool {
    matches!(
        kernel.dosing,
        MammillaryDosing::Direct { .. } | MammillaryDosing::Depot { .. }
    ) && kernel
        .dosing
        .depots()
        .iter()
        .all(|depot| depot.release.is_none())
}

/// Everything a `mammillary_linear` seeding yields, in `mammillary::unpack`'s order.
pub(crate) type MammillaryParams<T> = (T, T, Vec<(T, T)>, Vec<DepotSpec<T>>, Vec<T>);

/// [`simulate_subject_forward`] that can also run under occasion and period draws (issue #100):
/// with `occasion` set, the structural values and baseline are the drive's own for the (occasion
/// group, period group) in force, reseeded at every boundary after the outgoing interval has been
/// integrated under the outgoing parameters. Absorption-model dosing keeps a dose history as its
/// state: at a boundary every dose's contribution so far is folded into the state and each live
/// dose is carried as the inputs that remain under its frozen kinetics ([`carry_dose`]); a transit
/// submodel has no carried form and compilation refuses it under a drive (issue #171).
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_forward_with_occasion<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    central_clearance: T,
    central_volume: T,
    peripherals: Vec<(T, T)>,
    depots: Vec<DepotSpec<T>>,
    absorption_values: Vec<T>,
    initial: &crate::initial_state::InitialState<T>,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    mut breakpoints: Vec<crate::covariates::SeriesCovariateBreakpoint>,
    mut categorical_breakpoints: Vec<crate::covariates::CategoricalCovariateBreakpoint>,
    mut active_covariates: crate::ActiveCovariates,
    recompute: &RecomputeMammillaryValues<'_, T>,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    mut occasion: Option<&mut crate::occasions::OccasionDrive<'_, T, MammillaryParams<T>>>,
) -> Result<Vec<(Prediction, T)>> {
    let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
        return Err(MantraError::Unsupported(
            "mammillary::simulate_subject_forward requires a mammillary_linear component".into(),
        ));
    };
    // The compiled backend, read here once: every disposition this loop forms propagates on it.
    let backend = kernel.backend;
    let mut disposition = Disposition::new(backend, central_clearance, central_volume, peripherals);
    let mut depots = depots;
    let mut absorption_values = absorption_values;
    let compartment_names = model.kernel.compartment_names();
    // The closed-form submodel whose doses this loop keeps as a history: alone (`absorption`), or
    // the submodel share of a complex administration (issue #171), whose doses the scheduler
    // resolves like any depot dose and whose arrival splits each one.
    let absorption = kernel.dosing.absorption_model();
    let history_stream = matches!(kernel.dosing, MammillaryDosing::Absorption { .. });
    let table = model.kernel.route_table();
    let lowered = if history_stream {
        // Absorption histories consume the unified dose record directly; a route set's
        // intravenous doses go to the central compartment as state actions (issue #259).
        crate::dose_events::absorption_history_events(model, subject, table.iv.is_some())?
    } else {
        // A model with `dose_values` resolves each dose against the pre-dose amounts (issue #99).
        crate::dose_events::events_for_execution(model, subject)?
    };
    let mut source = crate::occasions::KernelEvents::new(
        model,
        &lowered,
        subject,
        dose_context,
        occasion.as_deref(),
    )?;
    let mut active = source.first_keys()?;
    let mut initial_store;
    let mut initial = initial;
    if let Some(drive) = occasion.as_mut() {
        let (new_cl, new_v, new_peripherals, new_depots, new_absorption) =
            (drive.params)(active.0, active.1, &active_covariates)?;
        disposition = Disposition::new(backend, new_cl, new_v, new_peripherals);
        depots = new_depots;
        absorption_values = new_absorption;
        initial_store = crate::initial_state::InitialState::evaluate(model, subject, |time| {
            (drive.baseline)(active.0, active.1, time)
        })?;
        initial = &initial_store;
    }
    let dimension = disposition.central_clearance.dimension();
    let size = disposition.peripherals.len() + 1;
    // Compartment order is `CompiledComponent::compartment_names` (issue #105): `central`,
    // `peripheral_1..P`, then `depot_1..M` for `Depot` dosing. Absorption-model dosing keeps no
    // persistent depot state (dose histories are the state), so it has no depot slots.
    let (compartments, depot_amounts) =
        initial_amounts(initial.at_start(), size, depots.len(), dimension);
    let mut state = MammillaryState {
        compartments,
        infusion_rate: T::constant(0.0, dimension),
        depot_amounts,
        depot_forcing_rate: vec![T::constant(0.0, dimension); depots.len()],
        time: subject.state_start(),
        dual_time: None,
    };
    // Depots eligible for an instantaneous (`ExtravascularDose`) dose, and depots eligible for a
    // constant-rate (`InfusionStart`/`InfusionStop`) dose, each as `(depot index, fraction of the
    // event's amount/rate)` — a lone eligible target with no declared `dose_fraction` implicitly
    // takes the whole event (`compile()` requires an explicit fraction whenever more than one
    // target is eligible for the same event kind). Central is its own zero-order target when
    // `administration == Infusion` and there are no depots (`compile()` forbids central-direct
    // and depot dosing together, so `central_is_zero_order_target` and a nonempty
    // `zero_order_depot_targets` never coexist).
    let (mut bolus_depot_targets, mut zero_order_depot_targets) = depot_targets(&depots, dimension);
    let mut predictions = Vec::new();
    let mut dose_histories: Vec<ResolvedDose<T>> = Vec::new();
    // The edges of every depot release window opened so far and not yet passed (issue #171).
    let mut releases: Vec<ReleaseEdge<T>> = Vec::new();
    source.request_extras(kernel.event_scoped_fractions.iter().cloned());
    loop {
        // A release window edge before the next scheduled record (and before any series-covariate
        // breakpoint) changes a depot's forcing rate there. A rate change moves no amount at its
        // instant, so its order against a record at the same time is immaterial.
        if let Some(position) = releases
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.time.value.total_cmp(&b.time.value))
            .map(|(position, _)| position)
        {
            let at = releases[position].time.value;
            let before_record = source.peek_time().is_some_and(|next| at <= next);
            let before_breakpoint =
                crate::next_breakpoint_time(&breakpoints, &categorical_breakpoints)
                    .is_none_or(|bp_time| at < bp_time);
            if before_record && before_breakpoint {
                let edge = releases.swap_remove(position);
                propagate_to(&mut state, &edge.time, &disposition, &depots)?;
                let forcing = &mut state.depot_forcing_rate[edge.depot];
                *forcing = if edge.start {
                    forcing.add(&edge.rate)
                } else {
                    forcing.subtract(&edge.rate)
                };
                continue;
            }
        }
        // A pending series-covariate breakpoint at or before the next scheduled record's time ends
        // the current segment early (issue #60, Stage 2), mirroring `crate::simulate_subject_forward`
        // exactly: propagate up to the breakpoint on the still-active coefficients, recompute every
        // structural value against the newly-updated covariate map, and re-check before touching
        // the scheduler at all. A model with no series-backed covariate never enters this branch.
        if let Some(bp_time) = crate::next_breakpoint_time(&breakpoints, &categorical_breakpoints) {
            if source.changes_due_by().is_none_or(|next| bp_time <= next) {
                propagate_to(
                    &mut state,
                    &crate::dose_events::EventTime::fixed(bp_time),
                    &disposition,
                    &depots,
                )?;
                // The disposition changes here: what the histories have delivered so far joins the
                // state, as at an occasion boundary (found under issue #171: the history was
                // otherwise read back through the new disposition from each dose's own time).
                fold_histories(&mut state, &mut dose_histories, bp_time, &disposition)?;
                crate::apply_due_series_breakpoints_map(
                    &mut breakpoints,
                    &mut categorical_breakpoints,
                    &mut active_covariates,
                    bp_time,
                );
                let (new_cl, new_v, new_peripherals, new_depots, new_absorption) =
                    match occasion.as_mut() {
                        // The pair in force reseeds under the new covariates (issue #245).
                        Some(drive) => (drive.params)(active.0, active.1, &active_covariates)?,
                        None => recompute(&active_covariates)?,
                    };
                disposition = Disposition::new(backend, new_cl, new_v, new_peripherals);
                depots = new_depots;
                absorption_values = new_absorption;
                // The dose-fraction targets are built from the depots just replaced.
                (bolus_depot_targets, zero_order_depot_targets) = depot_targets(&depots, dimension);
                continue;
            }
        }
        let Some((step, group, period)) = source.pop()? else {
            break;
        };
        propagate_to(&mut state, &step.time, &disposition, &depots)?;
        if (group, period) != active {
            // The interval ending at the boundary was integrated under the outgoing pair; reseed
            // the structural values and baseline for the incoming one.
            active = (group, period);
            if occasion.is_some() {
                // The histories are folded into the state at a data time; a boundary the model
                // moves (a lagged dose landing in another pair, issue #197) would need the fold's
                // derivative in the instant, which this kernel's closed-form responses do not
                // give: refused by name rather than folded at the instant's value.
                if crate::dose_events::moves(&step.time) && !dose_histories.is_empty() {
                    return Err(MantraError::Unsupported(format!(
                        "the dose of source row {} lands at an instant the model moves, on an \
occasion or period boundary of a mammillary_linear component that carries an absorption history \
(issue #197): the history is folded into the state at that boundary, which this kernel does not \
differentiate in the instant",
                        step.source_row
                    )));
                }
                fold_histories(
                    &mut state,
                    &mut dose_histories,
                    step.time.value,
                    &disposition,
                )?;
            }
            if let Some(drive) = occasion.as_mut() {
                let (new_cl, new_v, new_peripherals, new_depots, new_absorption) =
                    (drive.params)(group, period, &active_covariates)?;
                disposition = Disposition::new(backend, new_cl, new_v, new_peripherals);
                depots = new_depots;
                absorption_values = new_absorption;
                initial_store =
                    crate::initial_state::InitialState::evaluate(model, subject, |time| {
                        (drive.baseline)(group, period, time)
                    })?;
                initial = &initial_store;
                (bolus_depot_targets, zero_order_depot_targets) = depot_targets(&depots, dimension);
            }
        }
        // The fraction of a dose a depot receives (issue #99), read from the current `depots`, so
        // a series-covariate breakpoint's freshly recomputed values (issue #60) are what it sees.
        let depot_fraction =
            |depot: usize,
             seeded: &T,
             extras: &std::collections::BTreeMap<mantra_model::SemanticId, T>|
             -> Result<T> { resolved_depot_fraction(&depots[depot], seeded, extras) };
        // An absorption model keeps the dose in its history with the lag as part of the response,
        // so a dose it must resolve at execution time is never lag-shifted or queued by the
        // scheduler: its quantities are resolved here, against the pre-dose amounts (issue #99).
        let step_slot = match (absorption.filter(|_| history_stream), step.slot) {
            (Some(absorption), crate::dose_events::Slot::Deferred(record))
                if matches!(
                    record.event,
                    EventKind::Dose {
                        administration: DoseAdministration::Extravascular,
                        ..
                    }
                ) =>
            {
                // Under a drive the dose's own (occasion, period) context resolves it, as the
                // scheduler resolves every other kernel's doses (issue #197).
                let context = match occasion.as_ref() {
                    Some(drive) => drive.contexts.of(group, period),
                    None => dose_context,
                };
                let entry = resolve_history_entry(
                    model,
                    absorption,
                    kernel,
                    context,
                    &absorption_values,
                    record,
                    &step.time,
                    &state,
                    &dose_histories,
                    &compartment_names,
                    &disposition,
                )?;
                dose_histories.push(entry);
                continue;
            }
            (_, slot) => slot,
        };
        let contexts = occasion.as_ref().map(|drive| &drive.contexts);
        let Some(slot) = source.settle(
            (group, period),
            contexts,
            step_slot,
            &step.time,
            &mut || {
                if let Some(absorption) = absorption {
                    // An absorption model's amounts include its dose history: each disposition
                    // compartment as a prediction sees it, plus the absorption stages (issue #99).
                    // A failure leaves the map empty, so the reading parameter reports an
                    // unresolved `State` reference.
                    return pre_dose_amounts(
                        absorption,
                        &state,
                        &dose_histories,
                        step.time.value,
                        &disposition,
                        &compartment_names,
                    )
                    .unwrap_or_default();
                }
                let mut amounts = std::collections::BTreeMap::new();
                for (name, amount) in compartment_names
                    .iter()
                    .zip(state.compartments.iter().chain(state.depot_amounts.iter()))
                {
                    amounts.insert(mantra_model::SemanticId(name.clone()), amount.clone());
                }
                amounts
            },
        )?
        else {
            continue;
        };
        let record = match slot {
            crate::dose_events::Slot::Action(action) => {
                crate::dose_route::admit_action(&table, &action)?;
                match action {
                    crate::dose_events::Action::Bolus { amount } => {
                        state.compartments[0] = state.compartments[0].add(&amount);
                    }
                    // Only a model event rule gives an absorption history a dose that is no record
                    // (issue #332).
                    crate::dose_events::Action::Extravascular { amount, .. } if history_stream => {
                        dose_histories.push(generated_history_entry(
                            absorption.expect("a history has a submodel"),
                            &absorption_values,
                            amount,
                            &step.time,
                        )?);
                    }
                    crate::dose_events::Action::Extravascular { amount, extras } => {
                        deliver_extravascular(
                            kernel,
                            &amount,
                            &step.time,
                            step.source_row,
                            &extras,
                            &depots,
                            &bolus_depot_targets,
                            &absorption_values,
                            &mut state,
                            &mut releases,
                            &mut dose_histories,
                        )?;
                    }
                    crate::dose_events::Action::InfusionStart {
                        rate,
                        administration: event_administration,
                        extras,
                    } => match event_administration {
                        DoseAdministration::Iv => {
                            state.infusion_rate = state.infusion_rate.add(&rate);
                        }
                        DoseAdministration::Extravascular => {
                            debug_assert!(!zero_order_depot_targets.is_empty());
                            for (index, fraction) in &zero_order_depot_targets {
                                let fraction = depot_fraction(*index, fraction, &extras)?;
                                state.depot_forcing_rate[*index] =
                                    state.depot_forcing_rate[*index].add(&rate.multiply(&fraction));
                            }
                        }
                    },
                    crate::dose_events::Action::InfusionStop {
                        rate,
                        administration: event_administration,
                        extras,
                    } => match event_administration {
                        DoseAdministration::Iv => {
                            if state.infusion_rate.value() + 1e-12 < rate.value() {
                                return Err(MantraError::Validation(
                                    "infusion stop exceeds active rate".into(),
                                ));
                            }
                            state.infusion_rate = state.infusion_rate.subtract(&rate);
                        }
                        DoseAdministration::Extravascular => {
                            for (index, fraction) in &zero_order_depot_targets {
                                let fraction = depot_fraction(*index, fraction, &extras)?;
                                let stop_rate = rate.multiply(&fraction);
                                if state.depot_forcing_rate[*index].value() + 1e-12
                                    < stop_rate.value()
                                {
                                    return Err(MantraError::Validation(
                                        "infusion stop exceeds active rate".into(),
                                    ));
                                }
                                state.depot_forcing_rate[*index] =
                                    state.depot_forcing_rate[*index].subtract(&stop_rate);
                            }
                        }
                    },
                    // A reset during a release window is refused as a supplied one is (issue
                    // #171). Beside an absorption history it is of every compartment
                    // (`model_events::compile`), and the doses in flight go with them.
                    crate::dose_events::Action::Reset { to } => {
                        if let Some(edge) = releases.first() {
                            return Err(MantraError::Validation(format!(
                                "a generated reset at time {} falls during depot_{}'s release \
window, which has no declared reset semantics (issues #171, #332)",
                                step.time.value,
                                edge.depot + 1
                            )));
                        }
                        let disposition = state.compartments.len();
                        if absorption.is_some() {
                            if to.len() != disposition + state.depot_amounts.len() {
                                return Err(crate::dose_events::generated_reset_refused(
                                    "absorption history's partial",
                                ));
                            }
                            dose_histories.clear();
                        }
                        for (index, amount) in to {
                            if index < disposition {
                                state.compartments[index] = amount;
                            } else {
                                state.depot_amounts[index - disposition] = amount;
                            }
                        }
                    }
                }
                continue;
            }
            crate::dose_events::Slot::Record(record) => record,
            crate::dose_events::Slot::Deferred(_) => {
                unreachable!("deferred doses are settled before the record match")
            }
        };
        match record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart { .. } => {}
            EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                ..
            } if history_stream => {
                let entry = resolve_history_entry(
                    model,
                    absorption.expect("guarded above"),
                    kernel,
                    dose_context,
                    &absorption_values,
                    record,
                    &crate::dose_events::EventTime::fixed(record.time),
                    &state,
                    &dose_histories,
                    &compartment_names,
                    &disposition,
                )?;
                dose_histories.push(entry);
            }
            EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("series events and occasion switches are removed before execution")
            }
            // Issue #64 stage 1: the exact same readout `EventKind::Observation` uses below.
            EventKind::AnalysisProbe { side } => {
                let ratio = concentration_with_absorption(
                    &state,
                    absorption,
                    &dose_histories,
                    record.time,
                    &disposition,
                )?;
                if let Some(sink) = probes.as_mut() {
                    sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        value: ratio.value(),
                        gradient: ratio.gradient_vector(),
                        side,
                        amounts: absorption.and_then(|absorption| {
                            pre_dose_amounts(
                                absorption,
                                &state,
                                &dose_histories,
                                record.time,
                                &disposition,
                                &compartment_names,
                            )
                            .ok()
                            .map(|amounts| {
                                amounts
                                    .into_iter()
                                    .map(|(id, amount)| (id.0, amount.value()))
                                    .collect()
                            })
                        }),
                        state: absorption.is_none().then(|| {
                            state
                                .compartments
                                .iter()
                                .chain(state.depot_amounts.iter())
                                .map(|amount| amount.value())
                                .collect()
                        }),
                        generator: absorption
                            .is_none()
                            .then(|| linear_generator(&disposition, &depots, &state)),
                    });
                }
            }
            EventKind::Dose {
                administration,
                rate,
                duration,
                ..
            } => {
                // An intravenous dose of a route set was lowered above, so a unified dose record
                // reaching here is one the component does not accept.
                let shape = match (administration, rate.is_some() || duration.is_some()) {
                    (DoseAdministration::Iv, false) => DoseShape::IvBolus,
                    (DoseAdministration::Iv, true) => DoseShape::IvInfusion,
                    (DoseAdministration::Extravascular, false) => {
                        DoseShape::ExtravascularInstantaneous
                    }
                    (DoseAdministration::Extravascular, true) => DoseShape::ExtravascularFinite,
                };
                return Err(crate::dose_route::rejection(&table, shape));
            }
            EventKind::Reset {
                ref compartments,
                ref assignment,
                ref steady_state,
            } => {
                // A release window is an input in flight (issue #171): a reset during it has no
                // declared meaning (does it stop the window, or empty the depot it feeds?).
                if let Some(edge) = releases.first() {
                    return Err(MantraError::Validation(format!(
                        "reset at source row {} falls during depot_{}'s release window, which has \
no declared reset semantics (issue #171)",
                        record.source_row,
                        edge.depot + 1
                    )));
                }
                for index in
                    crate::initial_state::reset_indices(model, compartments, assignment.as_deref())?
                {
                    let amount = crate::initial_state::amount_or_zero(
                        initial.at_record(record),
                        index,
                        dimension,
                    );
                    let held = if index < size {
                        &mut state.compartments[index]
                    } else {
                        &mut state.depot_amounts[index - size]
                    };
                    *held = crate::steady_state::after_reset(steady_state.as_deref(), held, amount);
                }
                // Absorption-model dose histories are that model's state and are not addressable
                // compartments: a reset of *every* compartment (no names) discards the history of
                // doses before it; a reset naming specific compartments leaves it in place.
                if compartments.is_empty() {
                    dose_histories.clear();
                }
            }
            EventKind::BolusDose { amount } => {
                table.admit(DoseShape::IvBolus)?;
                state.compartments[0] = state.compartments[0].add(&T::constant(amount, dimension));
            }
            EventKind::ExtravascularDose { amount } => {
                table.admit(DoseShape::ExtravascularInstantaneous)?;
                deliver_extravascular(
                    kernel,
                    &T::constant(amount, dimension),
                    &crate::dose_events::EventTime::fixed(record.time),
                    record.source_row,
                    &std::collections::BTreeMap::new(),
                    &depots,
                    &bolus_depot_targets,
                    &absorption_values,
                    &mut state,
                    &mut releases,
                    &mut dose_histories,
                )?;
            }
            EventKind::InfusionStart {
                rate,
                administration: event_administration,
            } => match event_administration {
                DoseAdministration::Iv => {
                    table.admit(DoseShape::IvInfusion)?;
                    state.infusion_rate = state.infusion_rate.add(&T::constant(rate, dimension));
                }
                DoseAdministration::Extravascular => {
                    table.admit(DoseShape::ExtravascularFinite)?;
                    debug_assert!(!zero_order_depot_targets.is_empty());
                    for (index, fraction) in &zero_order_depot_targets {
                        state.depot_forcing_rate[*index] = state.depot_forcing_rate[*index]
                            .add(&T::constant(rate, dimension).multiply(fraction));
                    }
                }
            },
            EventKind::InfusionStop {
                rate,
                administration: event_administration,
            } => match event_administration {
                DoseAdministration::Iv => {
                    if state.infusion_rate.value() + 1e-12 < rate {
                        return Err(MantraError::Validation(
                            "infusion stop exceeds active rate".into(),
                        ));
                    }
                    state.infusion_rate =
                        T::constant((state.infusion_rate.value() - rate).max(0.0), dimension);
                }
                DoseAdministration::Extravascular => {
                    for (index, fraction) in &zero_order_depot_targets {
                        // The stop removes what its start added, derivative included: another
                        // infusion still running keeps its own (found under issue #171).
                        let stop_rate = T::constant(rate, dimension).multiply(fraction);
                        if state.depot_forcing_rate[*index].value() + 1e-12 < stop_rate.value() {
                            return Err(MantraError::Validation(
                                "infusion stop exceeds active rate".into(),
                            ));
                        }
                        state.depot_forcing_rate[*index] =
                            state.depot_forcing_rate[*index].subtract(&stop_rate);
                    }
                }
            },
            // The rows the one-compartment loop and every lane pass build (issue #17).
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => {
                let ratio = concentration_with_absorption(
                    &state,
                    absorption,
                    &dose_histories,
                    record.time,
                    &disposition,
                )?;
                let prediction =
                    crate::observation_class_prediction(model, subject, record, ratio.value())?
                        .expect("an observation-class record");
                predictions.push((prediction, ratio));
            }
        }
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

/// Splits a `*_mammillary_values`-family result (see `ExecutableModelPlan::mammillary_values`'s
/// doc comment for the fixed field order) into `(central_clearance, central_volume, peripherals,
/// depots, absorption_values)`: central clearance and volume, each peripheral's clearance and
/// volume, then each depot's rate constant, its dose fraction (if declared and not event-scoped)
/// and its release's individual duration and lag (issue #171), and last the absorption values
/// (a complex administration's submodel fraction first, then the submodel's own sources).
#[allow(clippy::type_complexity)]
pub(crate) fn unpack<T: DualNumber>(
    values: Vec<T>,
    kernel: &CompiledMammillaryLinear,
) -> (T, T, Vec<(T, T)>, Vec<DepotSpec<T>>, Vec<T>) {
    let mut values = values.into_iter();
    let mut next = || {
        values
            .next()
            .expect("mammillary_component_ids/unpack order mismatch")
    };
    let central_clearance = next();
    let central_volume = next();
    let dimension = central_clearance.dimension();
    let peripherals: Vec<(T, T)> = kernel
        .peripherals
        .iter()
        .map(|_| (next(), next()))
        .collect();
    let mut depots = Vec::with_capacity(kernel.dosing.depots().len());
    for depot in kernel.dosing.depots() {
        let rate_constant = next();
        let event_scoped_fraction = depot
            .dose_fraction
            .clone()
            .filter(|id| kernel.event_scoped_fractions.contains(id));
        let dose_fraction = if depot.dose_fraction.is_some() && event_scoped_fraction.is_none() {
            Some(next())
        } else {
            None
        };
        let release = depot.release.as_ref().map(|release| {
            let mut source = |source: Option<&DoseValueSource>| match source {
                Some(DoseValueSource::Individual { .. }) => next(),
                Some(DoseValueSource::Literal { value }) => T::constant(*value, dimension),
                // Compilation refuses an event-supplied release slot; an omitted lag is zero.
                Some(DoseValueSource::Event) | None => T::constant(0.0, dimension),
            };
            let duration = source(Some(&release.duration));
            let lag = source(release.lag.as_ref());
            ReleaseSpec {
                duration,
                lag,
                fixed: depot.release_ids().is_empty(),
            }
        });
        depots.push(DepotSpec {
            rate_constant,
            dosing: depot.dosing,
            dose_fraction,
            event_scoped_fraction,
            release,
        });
    }
    let absorption_values = values.collect();
    (
        central_clearance,
        central_volume,
        peripherals,
        depots,
        absorption_values,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, load_event_document};
    use mantra_model::{
        load_model_package, AbsorptionModel, DoseValueSource, ForwardValue, GenericOdeSolverPolicy,
        ParallelAbsorptionPathway, StructuralComponent,
    };
    use mantra_types::math;
    use mantra_types::SemanticId;

    fn value(x: f64) -> ForwardValue {
        ForwardValue::constant(x, 0)
    }

    fn k0ka_fixture(linked: bool) -> (ExecutableModelPlan, SubjectEvents) {
        let model = if linked {
            load_model_package(include_bytes!(
                "../../../fixtures/mammillary_k0ka_linked.model.json"
            ))
        } else {
            load_model_package(include_bytes!(
                "../../../fixtures/mammillary_k0ka.model.json"
            ))
        }
        .unwrap()
        .package
        .compile()
        .unwrap();
        let events = load_event_document(include_bytes!(
            "../../../fixtures/mammillary_k0ka.events.json"
        ))
        .unwrap();
        let population = compile_events(&events.document.records).unwrap();
        (model, population.subjects[0].clone())
    }

    /// Issue #92: the matrix-exponential backend forms one exponential per segment step — not one
    /// per row, per observation or per derivative order — and, for an absorption history, one per
    /// input part a read-out convolves, which is what the closed form costs mode by mode.
    #[test]
    fn the_matrix_exponential_backend_forms_one_exponential_per_step_and_input_part() {
        use crate::mammillary_exponential::exponential_count;
        let plan = load_model_package(include_bytes!(
            "../../../fixtures/mammillary_five_compartment.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        assert_eq!(
            plan.kernel.resolved_backend(),
            Some(CompiledMammillaryBackend::MatrixExponential.into())
        );
        let events = load_event_document(include_bytes!(
            "../../../fixtures/mammillary_five_compartment.events.json"
        ))
        .unwrap();
        let population = compile_events(&events.document.records).unwrap();
        let subject = &population.subjects[0];
        // Every distinct record time after the first dose ends a step, the infusion's end too.
        let mut times: Vec<f64> = events
            .document
            .records
            .iter()
            .filter(|record| record.subject == subject.subject)
            .map(|record| record.time)
            .chain([26.0])
            .filter(|time| *time > 0.0)
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        let eta = vec![0.0; plan.eta_dimension()];
        let solver = GenericOdeSolverPolicy::default();
        let (_, segments, responses) = exponential_count::during(|| {
            crate::simulate_subject(&plan, subject, &eta, solver).unwrap()
        });
        assert_eq!((segments, responses), (times.len(), 0));
        let (_, segments, responses) = exponential_count::during(|| {
            crate::simulate_subject_with_joint_second_order_sensitivities(
                &plan, subject, &eta, solver,
            )
            .unwrap()
        });
        assert_eq!((segments, responses), (times.len(), 0));

        // K0KA with a lag of 0.6 and a zero-order phase of 2.5: a read `e` after a dose's start
        // convolves the zero-order part once while it runs and twice after it, and the first-order
        // part once after it.
        let (plan, subject) = k0ka_fixture(false);
        let plan = plan
            .with_mammillary_backend(CompiledMammillaryBackend::MatrixExponential)
            .unwrap();
        let eta = vec![0.0; plan.eta_dimension()];
        let (predictions, segments, responses) = exponential_count::during(|| {
            crate::simulate_subject(&plan, &subject, &eta, solver).unwrap()
        });
        let (doses, observed) = ([0.0, 10.0], [0.25, 1.0, 2.0, 3.0, 4.0, 8.0, 12.0, 18.0]);
        assert_eq!(predictions.len(), observed.len());
        let expected: usize = observed
            .iter()
            .flat_map(|time| doses.iter().map(move |dose| time - dose - 0.6))
            .map(|elapsed| match elapsed {
                e if e <= 0.0 => 0,
                e if e < 2.5 => 1,
                _ => 3,
            })
            .sum();
        assert_eq!(responses, expected);
        assert_eq!(segments, 9);
    }

    fn one_compartment_k0ka_dose_formula(
        time: f64,
        dose_time: f64,
        dose: f64,
        linked: bool,
    ) -> f64 {
        let (bio, fraction, duration, lag) = (0.8, 0.65, 2.5, 0.6);
        let elimination = 1.4 / 12.0;
        let elapsed = time - dose_time - lag;
        if elapsed <= 0.0 {
            return 0.0;
        }
        let zero_rate = dose * bio * fraction / duration;
        let zero = if elapsed <= duration {
            zero_rate * (1.0 - math::exp(-elimination * elapsed)) / elimination
        } else {
            zero_rate
                * (math::exp(-elimination * (elapsed - duration))
                    - math::exp(-elimination * elapsed))
                / elimination
        };
        let first_elapsed = elapsed - duration;
        let first = if first_elapsed > 0.0 {
            let ka = if linked {
                fraction / ((1.0 - fraction) * duration)
            } else {
                0.45
            };
            dose * bio
                * (1.0 - fraction)
                * ka
                * (math::exp(-elimination * first_elapsed) - math::exp(-ka * first_elapsed))
                / (ka - elimination)
        } else {
            0.0
        };
        (zero + first) / 12.0
    }

    fn one_compartment_k0ka_formula(time: f64, linked: bool) -> f64 {
        one_compartment_k0ka_dose_formula(time, 0.0, 100.0, linked)
            + one_compartment_k0ka_dose_formula(time, 10.0, 60.0, linked)
    }

    #[test]
    fn k0ka_matches_independently_derived_sequential_formula() {
        let (model, subject) = k0ka_fixture(false);
        let predictions = crate::simulate_subject(
            &model,
            &subject,
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for prediction in &predictions {
            let expected = one_compartment_k0ka_formula(prediction.time, false);
            assert!(
                (prediction.prediction - expected).abs() < 2e-12,
                "time {}: production {} vs independent formula {}",
                prediction.time,
                prediction.prediction,
                expected
            );
        }
        // At t=2 the first-order remainder must not have started: an incorrect parallel
        // implementation produces a materially larger concentration, so this cannot pass merely
        // because both paths return finite numbers.
        let at_two = predictions_at(&model, &subject, &[0.0, 0.0, 0.0], 2.0);
        let elapsed = 2.0 - 0.6;
        let wrong_parallel_first = 100.0
            * 0.8
            * 0.35
            * 0.45
            * (math::exp(-(1.4_f64 / 12.0) * elapsed) - math::exp(-0.45_f64 * elapsed))
            / (0.45 - 1.4 / 12.0)
            / 12.0;
        assert!(wrong_parallel_first > 0.5);
        assert!((at_two - one_compartment_k0ka_formula(2.0, false)).abs() < 2e-12);
    }

    fn predictions_at(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        time: f64,
    ) -> f64 {
        crate::simulate_subject(model, subject, eta, GenericOdeSolverPolicy::default())
            .unwrap()
            .into_iter()
            .find(|prediction| prediction.time == time)
            .unwrap()
            .prediction
    }

    #[test]
    fn k0ka_linked_derives_transition_matched_rate_and_differs_from_independent_model() {
        let (linked, subject) = k0ka_fixture(true);
        let linked_at_four = predictions_at(&linked, &subject, &[0.0, 0.0], 4.0);
        let expected = one_compartment_k0ka_formula(4.0, true);
        assert!((linked_at_four - expected).abs() < 2e-12);
        let (independent, independent_subject) = k0ka_fixture(false);
        let independent_at_four =
            predictions_at(&independent, &independent_subject, &[0.0, 0.0, 0.0], 4.0);
        assert!(
            (linked_at_four - independent_at_four).abs() > 0.3,
            "test parameters must distinguish derived and independent ka"
        );
    }

    /// Issue #102: a single K0KA dose must produce a smooth unimodal profile —
    /// an approximation to Michaelis-Menten absorption that should never exhibit
    /// double peaks.  The `mammillary_k0ka_single.events.json` fixture supplies
    /// one 100 mg dose with 14 dense observations spanning lag, zero-order,
    /// transition, first-order, and elimination phases.
    #[test]
    fn k0ka_single_dose_has_exactly_one_peak() {
        let (model, _) = k0ka_fixture(false);
        let events = load_event_document(include_bytes!(
            "../../../fixtures/mammillary_k0ka_single.events.json"
        ))
        .unwrap();
        let population = compile_events(&events.document.records).unwrap();
        let subject = &population.subjects[0];
        let predictions = crate::simulate_subject(
            &model,
            subject,
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        // Formula agreement at every observation.
        for p in &predictions {
            let expected = one_compartment_k0ka_dose_formula(p.time, 0.0, 100.0, false);
            assert!(
                (p.prediction - expected).abs() < 2e-12,
                "time {}: production {} vs independent formula {}",
                p.time,
                p.prediction,
                expected
            );
        }
        // Unimodal check: after the global peak the profile must not rise again.
        // Observations are in time order; find the index of the maximum.
        let concs: Vec<f64> = predictions.iter().map(|p| p.prediction).collect();
        let times: Vec<f64> = predictions.iter().map(|p| p.time).collect();
        let peak_idx = concs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        // Confirm the peak is in the post-transition window (not at t=0).
        assert!(
            times[peak_idx] > 3.1,
            "K0KA single-dose peak must be after Tlag + TK0 = 3.1 h, got t = {}",
            times[peak_idx]
        );
        // Every observation after the peak must be strictly lower (no second hump).
        for (i, window) in concs[peak_idx..].windows(2).enumerate() {
            assert!(
                window[1] <= window[0],
                "K0KA single dose must decline after peak: found rise from t={} to t={} \
                 (concentrations {:.6} → {:.6})",
                times[peak_idx + i],
                times[peak_idx + i + 1],
                window[0],
                window[1],
            );
        }
    }

    #[test]
    fn fitted_duration_iiv_sensitivity_matches_nontrivial_finite_difference() {
        let (model, subject) = k0ka_fixture(false);

        let exact = crate::simulate_subject_with_sensitivities(
            &model,
            &subject,
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .into_iter()
        .find(|prediction| prediction.prediction.time == 4.0)
        .unwrap()
        .eta_derivatives[0];
        let step = 1e-5;
        let plus = predictions_at(&model, &subject, &[step, 0.0, 0.0], 4.0);
        let minus = predictions_at(&model, &subject, &[-step, 0.0, 0.0], 4.0);
        let finite_difference = (plus - minus) / (2.0 * step);
        assert!(
            exact.abs() > 0.1,
            "duration sensitivity must be informative"
        );
        assert!((exact - finite_difference).abs() < 1e-8);
    }

    #[test]
    fn model_resolved_amount_does_not_require_an_event_amount() {
        let mut package = load_model_package(include_bytes!(
            "../../../fixtures/mammillary_k0ka.model.json"
        ))
        .unwrap()
        .package;
        let StructuralComponent::MammillaryLinear {
            dosing:
                MammillaryDosing::Absorption {
                    model:
                        AbsorptionModel::SequentialZeroThenFirstOrder {
                            amount,
                            bioavailability,
                            ..
                        },
                },
            ..
        } = &mut package.scientific_model.components[0]
        else {
            panic!("K0KA fixture structure changed")
        };
        *amount = DoseValueSource::Individual {
            id: SemanticId("F_i".into()),
        };
        *bioavailability = DoseValueSource::Literal { value: 1.0 };
        let model = package.compile().unwrap();
        let mut events = load_event_document(include_bytes!(
            "../../../fixtures/mammillary_k0ka.events.json"
        ))
        .unwrap()
        .document;
        for record in &mut events.records {
            if let EventKind::Dose { amount, .. } = &mut record.event {
                *amount = None;
            }
        }
        let population = compile_events(&events.records).unwrap();
        let prediction = predictions_at(&model, &population.subjects[0], &[0.0, 0.0, 0.0], 4.0);
        let expected = one_compartment_k0ka_dose_formula(4.0, 0.0, 1.0, false);
        assert!((prediction - expected).abs() < 2e-12);
        assert!(
            prediction > 0.04,
            "model-resolved fitted amount must affect output"
        );
    }

    #[test]
    fn parallel_absorption_splits_one_dose_across_distinct_lagged_paths() {
        let mut package = load_model_package(include_bytes!(
            "../../../fixtures/mammillary_k0ka.model.json"
        ))
        .unwrap()
        .package;
        let StructuralComponent::MammillaryLinear { dosing, .. } =
            &mut package.scientific_model.components[0]
        else {
            panic!("K0KA fixture structure changed")
        };
        *dosing = MammillaryDosing::Absorption {
            model: AbsorptionModel::Parallel {
                amount: DoseValueSource::Event,
                bioavailability: DoseValueSource::Individual {
                    id: SemanticId("F_i".into()),
                },
                pathways: vec![
                    ParallelAbsorptionPathway::ZeroOrder {
                        fraction: DoseValueSource::Individual {
                            id: SemanticId("FK0_i".into()),
                        },
                        duration: DoseValueSource::Individual {
                            id: SemanticId("TK0_i".into()),
                        },
                        lag: DoseValueSource::Individual {
                            id: SemanticId("TLAG_i".into()),
                        },
                    },
                    ParallelAbsorptionPathway::FirstOrder {
                        fraction: DoseValueSource::Literal { value: 0.35 },
                        rate: DoseValueSource::Individual {
                            id: SemanticId("KA_i".into()),
                        },
                        lag: DoseValueSource::Literal { value: 1.2 },
                    },
                ],
            },
        };
        let model = package.compile().unwrap();
        let events = load_event_document(include_bytes!(
            "../../../fixtures/mammillary_k0ka.events.json"
        ))
        .unwrap();
        let population = compile_events(&events.document.records).unwrap();
        let actual = predictions_at(&model, &population.subjects[0], &[0.0, 0.0, 0.0], 4.0);
        let elimination = 1.4_f64 / 12.0;
        let zero_elapsed = 4.0 - 0.6;
        let zero_rate = 100.0 * 0.8 * 0.65 / 2.5;
        let zero_amount = zero_rate
            * (math::exp(-elimination * (zero_elapsed - 2.5))
                - math::exp(-elimination * zero_elapsed))
            / elimination;
        let first_elapsed = 4.0 - 1.2;
        let first_amount = 100.0
            * 0.8
            * 0.35
            * 0.45
            * (math::exp(-elimination * first_elapsed) - math::exp(-0.45 * first_elapsed))
            / (0.45 - elimination);
        let expected = (zero_amount + first_amount) / 12.0;
        assert!((actual - expected).abs() < 2e-12);
        assert!(
            (actual - one_compartment_k0ka_formula(4.0, false)).abs() > 0.5,
            "parallel and sequential paths must not collapse to the same curve"
        );
    }

    /// `mammillary_matrix(0.3, [(0.5, 0.2)])` from the Python verification harness used to derive
    /// this module's math: `A[0][0] = -(k10+k1i)`, `A[0][1] = ki1`, `A[1][0] = k1i`, `A[1][1] = -ki1`.
    #[test]
    fn faddeev_leverrier_matches_known_two_compartment_characteristic_polynomial() {
        let a = vec![vec![value(-0.8), value(0.2)], vec![value(0.5), value(-0.2)]];
        let coefficients = faddeev_leverrier_coefficients(&a);
        assert_eq!(coefficients.len(), 2);
        assert!((coefficients[0].value() - 1.0).abs() < 1e-10);
        assert!((coefficients[1].value() - 0.06).abs() < 1e-10);
    }

    /// Eigenvalues of the same three `mammillary_matrix`-shaped matrices (1, 2, and 3 peripherals)
    /// verified against `numpy.linalg.eigvals` before this module was written, exercising the
    /// quadratic, cubic (three-real-root branch), and Ferrari-quartic root solvers respectively.
    #[test]
    fn eigenvalues_match_known_spectra_at_each_supported_degree() {
        let a2 = vec![vec![value(-0.8), value(0.2)], vec![value(0.5), value(-0.2)]];
        let mut eigenvalues2: Vec<f64> = eigenvalues(&a2, None)
            .unwrap()
            .iter()
            .map(DualNumber::value)
            .collect();
        eigenvalues2.sort_by(f64::total_cmp);
        let expected2 = [-0.9358898943540674, -0.06411010564593267];
        for (got, want) in eigenvalues2.iter().zip(expected2.iter()) {
            assert!((got - want).abs() < 1e-8, "{got} vs {want}");
        }

        let a3 = vec![
            vec![value(-0.95), value(0.2), value(0.4)],
            vec![value(0.5), value(-0.2), value(0.0)],
            vec![value(0.15), value(0.0), value(-0.4)],
        ];
        let mut eigenvalues3: Vec<f64> = eigenvalues(&a3, None)
            .unwrap()
            .iter()
            .map(DualNumber::value)
            .collect();
        eigenvalues3.sort_by(f64::total_cmp);
        let expected3 = [
            -1.1379269684829023,
            -0.3521873329773839,
            -0.0598856985397139,
        ];
        for (got, want) in eigenvalues3.iter().zip(expected3.iter()) {
            assert!((got - want).abs() < 1e-7, "{got} vs {want}");
        }

        let a4 = vec![
            vec![value(-1.2), value(0.2), value(0.4), value(0.1)],
            vec![value(0.5), value(-0.2), value(0.0), value(0.0)],
            vec![value(0.15), value(0.0), value(-0.4), value(0.0)],
            vec![value(0.25), value(0.0), value(0.0), value(-0.1)],
        ];
        let mut eigenvalues4: Vec<f64> = eigenvalues(&a4, None)
            .unwrap()
            .iter()
            .map(DualNumber::value)
            .collect();
        eigenvalues4.sort_by(f64::total_cmp);
        let expected4 = [
            -1.3674067460469448,
            -0.36138709684695364,
            -0.1353141587179333,
            -0.03589199838816884,
        ];
        for (got, want) in eigenvalues4.iter().zip(expected4.iter()) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    /// A two-compartment disposition whose inter-compartmental clearance is a million times the
    /// elimination clearance: the quadratic formula's smaller root cancels to a few digits, Vieta's
    /// keeps them all. The expected value is the algebraically equal, cancellation-free form
    /// `2c / (b + sqrt(b^2 - 4c))`, computed here independently of the kernel.
    #[test]
    fn the_elimination_eigenvalue_keeps_its_digits_when_the_intercompartmental_rate_is_huge() {
        let (cl, v, q, vp) = (4.0_f64, 18.0_f64, 1.0e8_f64, 1.5_f64);
        let (e, _) =
            mammillary_spectral_decomposition(&value(cl), &value(v), &[(value(q), value(vp))])
                .unwrap();
        let mut got: Vec<f64> = e.iter().map(DualNumber::value).collect();
        got.sort_by(f64::total_cmp);
        // Monic t^2 + b t + c with b = -trace, c = det.
        let b = (cl + q) / v + q / vp;
        let c = cl * q / (v * vp);
        let fast = -(b + (b * b - 4.0 * c).sqrt()) / 2.0;
        let slow = -2.0 * c / (b + (b * b - 4.0 * c).sqrt());
        let cancelled = (-b + (b * b - 4.0 * c).sqrt()) / 2.0;
        assert!(
            (cancelled - slow).abs() / slow.abs() > 1e-10,
            "the direct formula must be the plausible wrong implementation here: {cancelled} vs {slow}"
        );
        assert!(
            (got[0] - fast).abs() / fast.abs() < 1e-14,
            "{} vs {fast}",
            got[0]
        );
        assert!(
            (got[1] - slow).abs() / slow.abs() < 1e-13,
            "{} vs {slow}",
            got[1]
        );
        // The product of the eigenvalues is the determinant, to rounding.
        assert!((got[0] * got[1] - c).abs() / c < 1e-13);
    }

    /// Issue #50: a three-compartment disposition whose second peripheral exchanges at
    /// `Q2 = 1.8e8 L/h` (a fit of the screening campaign's negative challenge walked there).
    /// The closed forms' small eigenvalues were off by `1e-3` relative and the typical
    /// concentration by `1.4e-2`; the structural decomposition matches a 60-digit `mpmath`
    /// eigen-solution and matrix exponential, computed independently for this test.
    #[test]
    fn a_three_compartment_disposition_with_a_huge_exchange_rate_keeps_its_digits() {
        let (cl, v, q, vp, q2, vp2) = (
            4.016413692533447_f64,
            12.552839890008206_f64,
            25.44694885639496_f64,
            5.516096893301427_f64,
            177162072.6967212_f64,
            2.0774083833320582_f64,
        );
        let (e, p) = mammillary_spectral_decomposition(
            &value(cl),
            &value(v),
            &[(value(q), value(vp)), (value(q2), value(vp2))],
        )
        .unwrap();
        let mut got: Vec<f64> = e.iter().map(DualNumber::value).collect();
        got.sort_by(|a, b| b.total_cmp(a));
        // mpmath, 60 digits.
        let expected = [-0.1969568568937345, -6.430125763683748, -99393636.61192945];
        for (g, x) in got.iter().zip(expected) {
            assert!((g - x).abs() / x.abs() < 1e-13, "{g} vs {x}");
        }
        // The plausible wrong implementation: the closed forms on the same matrix.
        let a = mammillary_rate_matrix(
            &value(cl),
            &value(v),
            &[(value(q), value(vp)), (value(q2), value(vp2))],
        );
        let mut closed: Vec<f64> = eigenvalues(&a, None)
            .unwrap()
            .iter()
            .map(DualNumber::value)
            .collect();
        closed.sort_by(|a, b| b.total_cmp(a));
        assert!(
            (closed[1] - expected[1]).abs() / expected[1].abs() > 1e-6,
            "the closed form must be the wrong implementation here: {}",
            closed[1]
        );
        // The central amount after a 100 mg bolus, `sum_i exp(l_i t) P_i[0][0] 100`, against the
        // 60-digit matrix exponential at 0.5, 5 and 24 h.
        for (t, exact) in [
            (0.5_f64, 56.093_536_222_030_56),
            (5.0, 22.706_469_220_141_32),
            (24.0, 0.538_197_110_555_048_6),
        ] {
            let amount: f64 = e
                .iter()
                .zip(&p)
                .map(|(l, pr)| mantra_types::math::exp(l.value() * t) * pr[0][0].value() * 100.0)
                .sum();
            assert!(
                (amount - exact).abs() / exact < 1e-10,
                "t = {t}: {amount} vs {exact}"
            );
        }
        // The projectors sum to the identity.
        for r in 0..3 {
            for c in 0..3 {
                let sum: f64 = p.iter().map(|pr| pr[r][c].value()).sum();
                let identity = if r == c { 1.0 } else { 0.0 };
                assert!((sum - identity).abs() < 1e-12, "({r}, {c}): {sum}");
            }
        }
    }

    /// Each `propagate` case below was cross-checked against an independent
    /// `scipy.linalg.expm`-based oracle (the same technique `validation/mammillary/` uses for the
    /// checked-in evidence) before being hardcoded here as a fast regression test.
    #[test]
    fn propagate_two_compartment_bolus_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            compartments: vec![value(100.0), value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![],
            depot_forcing_rate: vec![],
            time: 0.0,
            dual_time: None,
        };
        let central_clearance = value(1.0);
        let central_volume = value(10.0);
        let peripherals = vec![(value(2.0), value(5.0))];
        propagate(
            &mut state,
            3.0,
            &Disposition::new(
                CompiledMammillaryBackend::AnalyticalSpectral,
                central_clearance.clone(),
                central_volume.clone(),
                peripherals.clone(),
            ),
            &[],
        )
        .unwrap();
        assert!((state.compartments[0].value() - 54.732_404_57).abs() < 1e-5);
        assert!((state.compartments[1].value() - 23.692_737_17).abs() < 1e-5);
    }

    #[test]
    fn propagate_two_compartment_infusion_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            compartments: vec![value(0.0), value(0.0)],
            infusion_rate: value(5.0),
            depot_amounts: vec![],
            depot_forcing_rate: vec![],
            time: 0.0,
            dual_time: None,
        };
        let central_clearance = value(1.0);
        let central_volume = value(10.0);
        let peripherals = vec![(value(2.0), value(5.0))];
        propagate(
            &mut state,
            3.0,
            &Disposition::new(
                CompiledMammillaryBackend::AnalyticalSpectral,
                central_clearance.clone(),
                central_volume.clone(),
                peripherals.clone(),
            ),
            &[],
        )
        .unwrap();
        assert!((state.compartments[0].value() - 10.787_429_13).abs() < 1e-5);
        assert!((state.compartments[1].value() - 2.432_122_42).abs() < 1e-5);
    }

    /// A depot decaying first-order into central, tracked off the shared central+peripheral
    /// matrix (see module doc comment), should reproduce the same golden central/peripheral
    /// values the predecessor of this module computed via a hand-special-cased decoupled `gut`
    /// scalar with its own `exp(-Ka*dt)` decay — this is the *same* system, generalized to any
    /// number of depots without folding them into the root-solved matrix.
    #[test]
    fn propagate_two_compartment_extravascular_depot_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            compartments: vec![value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![value(100.0)],
            depot_forcing_rate: vec![value(0.0)],
            time: 0.0,
            dual_time: None,
        };
        let central_clearance = value(1.0);
        let central_volume = value(10.0);
        let peripherals = vec![(value(2.0), value(5.0))];
        let depots = vec![DepotSpec {
            event_scoped_fraction: None,
            release: None,
            rate_constant: value(0.8),
            dosing: DepotDosing::Bolus,
            dose_fraction: None,
        }];
        propagate(
            &mut state,
            3.0,
            &Disposition::new(
                CompiledMammillaryBackend::AnalyticalSpectral,
                central_clearance.clone(),
                central_volume.clone(),
                peripherals.clone(),
            ),
            &depots,
        )
        .unwrap();
        assert!((state.compartments[0].value() - 58.580_992_19).abs() < 1e-5);
        assert!((state.compartments[1].value() - 18.094_978_25).abs() < 1e-5);
        let expected_depot = 100.0 * math::exp(-0.8_f64 * 3.0);
        assert!((state.depot_amounts[0].value() - expected_depot).abs() < 1e-6);
    }

    /// The zero-order (constant-forcing) depot term is new math this module's predecessor never
    /// had (the old `gut` scalar was bolus-only) — cross-checked here against the closed form
    /// derived by direct integration in the module doc comment,
    /// `Central(t) = F*[(1-exp(-k10*t))/k10 - (exp(-k10*t)-exp(-rate*t))/(rate-k10)]` and
    /// `Depot(t) = (F/rate)*(1-exp(-rate*t))`, for a plain one-compartment central (no
    /// peripherals) with `k10=1.0`, `rate=0.8`, `F=5.0`, computed independently in Python.
    #[test]
    fn propagate_one_compartment_zero_order_depot_matches_hand_derived_closed_form() {
        let mut state = MammillaryState {
            compartments: vec![value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![value(0.0)],
            depot_forcing_rate: vec![value(5.0)],
            time: 0.0,
            dual_time: None,
        };
        let central_clearance = value(1.0);
        let central_volume = value(1.0);
        let depots = vec![DepotSpec {
            event_scoped_fraction: None,
            release: None,
            rate_constant: value(0.8),
            dosing: DepotDosing::ZeroOrder,
            dose_fraction: None,
        }];
        propagate(
            &mut state,
            3.0,
            &Disposition::new(
                CompiledMammillaryBackend::AnalyticalSpectral,
                central_clearance.clone(),
                central_volume.clone(),
                Vec::new(),
            ),
            &depots,
        )
        .unwrap();
        assert!((state.compartments[0].value() - 3.727_792_535_121_967).abs() < 1e-9);
        assert!((state.depot_amounts[0].value() - 5.683_012_791_941_172).abs() < 1e-9);
    }

    #[test]
    fn propagate_three_compartment_bolus_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            compartments: vec![value(50.0), value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![],
            depot_forcing_rate: vec![],
            time: 0.0,
            dual_time: None,
        };
        let central_clearance = value(2.0);
        let central_volume = value(15.0);
        let peripherals = vec![(value(3.0), value(8.0)), (value(1.5), value(25.0))];
        propagate(
            &mut state,
            2.0,
            &Disposition::new(
                CompiledMammillaryBackend::AnalyticalSpectral,
                central_clearance.clone(),
                central_volume.clone(),
                peripherals.clone(),
            ),
            &[],
        )
        .unwrap();
        let expected = [24.724_565_09, 9.412_950_93, 6.541_351_8];
        for (got, want) in state.compartments.iter().zip(expected.iter()) {
            assert!(
                (got.value() - want).abs() < 1e-4,
                "{} vs {want}",
                got.value()
            );
        }
    }

    #[test]
    fn propagate_four_compartment_bolus_matches_independent_expm_oracle() {
        let mut state = MammillaryState {
            compartments: vec![value(80.0), value(0.0), value(0.0), value(0.0)],
            infusion_rate: value(0.0),
            depot_amounts: vec![],
            depot_forcing_rate: vec![],
            time: 0.0,
            dual_time: None,
        };
        let central_clearance = value(1.5);
        let central_volume = value(12.0);
        let peripherals = vec![
            (value(4.0), value(6.0)),
            (value(2.0), value(20.0)),
            (value(0.8), value(30.0)),
        ];
        propagate(
            &mut state,
            1.5,
            &Disposition::new(
                CompiledMammillaryBackend::AnalyticalSpectral,
                central_clearance.clone(),
                central_volume.clone(),
                peripherals.clone(),
            ),
            &[],
        )
        .unwrap();
        let expected = [36.704_703_49, 15.808_669_34, 12.266_041_55, 5.216_571_75];
        for (got, want) in state.compartments.iter().zip(expected.iter()) {
            assert!(
                (got.value() - want).abs() < 1e-4,
                "{} vs {want}",
                got.value()
            );
        }
    }

    /// Diagnostic sweep (not a fixed-oracle check): scans a wide grid of central/peripheral
    /// clearance and volume values at each supported peripheral count and asserts the propagated
    /// state stays finite and nonnegative, to catch domain violations (e.g. an unguarded `sqrt`/
    /// `asin`) that only manifest away from this file's specific golden-value parameter sets —
    /// exactly the kind of excursion a fitting optimizer's line search can produce.
    #[test]
    fn propagate_stays_finite_across_a_wide_parameter_grid() {
        let scales = [0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0];
        for &central_clearance_scale in &scales {
            for &central_volume_scale in &scales {
                for peripheral_count in 1..=3 {
                    let peripherals: Vec<(ForwardValue, ForwardValue)> = (0..peripheral_count)
                        .map(|i| {
                            let scale = scales[(i * 2) % scales.len()];
                            let volume_scale = scales[(i * 2 + 1) % scales.len()];
                            (value(scale), value(volume_scale * 10.0))
                        })
                        .collect();
                    let mut state = MammillaryState {
                        compartments: {
                            let mut c = vec![value(100.0)];
                            c.extend(vec![value(0.0); peripheral_count]);
                            c
                        },
                        infusion_rate: value(0.0),
                        depot_amounts: vec![],
                        depot_forcing_rate: vec![],
                        time: 0.0,
                        dual_time: None,
                    };
                    let central_clearance = value(central_clearance_scale);
                    let central_volume = value(central_volume_scale * 10.0);
                    for &dt in &[0.01, 0.1, 1.0, 10.0, 100.0] {
                        let target = state.time + dt;
                        let result = propagate(
                            &mut state,
                            target,
                            &Disposition::new(
                                CompiledMammillaryBackend::AnalyticalSpectral,
                                central_clearance.clone(),
                                central_volume.clone(),
                                peripherals.clone(),
                            ),
                            &[],
                        );
                        assert!(
                            result.is_ok(),
                            "propagate failed for cl={central_clearance_scale} v={central_volume_scale} \
peripherals={peripherals:?} dt={dt}: {result:?}"
                        );
                        for (index, compartment) in state.compartments.iter().enumerate() {
                            assert!(
                                compartment.value().is_finite(),
                                "compartment {index} nonfinite for cl={central_clearance_scale} \
v={central_volume_scale} peripherals={peripherals:?} dt={dt}"
                            );
                            assert!(
                                compartment.value() >= -1e-6,
                                "compartment {index} negative ({}) for cl={central_clearance_scale} \
v={central_volume_scale} peripherals={peripherals:?} dt={dt}",
                                compartment.value()
                            );
                        }
                    }
                }
            }
        }
    }

    /// Issue #17: a pass forms the spectral decomposition of its disposition once per parameter
    /// set, where it formed one on every propagation step, at every observation of an
    /// absorption model and for every dose resolved at execution. One per pass with fixed
    /// parameters, one more per covariate breakpoint, and one per occasion under an occasion
    /// drive. That the cached decomposition is the one the parameters in force give is held by
    /// the oracles of these passes (the series-covariate and occasion tests compare them with
    /// independent solutions); this holds how often it is formed.
    #[test]
    fn a_pass_forms_one_spectral_decomposition_per_parameter_set() {
        macro_rules! case {
            ($model:literal, $events:literal) => {
                (
                    $model,
                    include_bytes!(concat!("../../../", $model)).as_slice(),
                    include_bytes!(concat!("../../../", $events)).as_slice(),
                )
            };
        }
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let mut counts = Vec::new();
        for (name, model, events) in [
            case!(
                "fixtures/mammillary_three_compartment.model.json",
                "fixtures/mammillary_three_compartment.events.json"
            ),
            case!(
                "fixtures/mammillary_dual_absorption.model.json",
                "fixtures/mammillary_dual_absorption.events.json"
            ),
            case!(
                "validation/covariates_time_varying/fixtures/oracle_mammillary_linear.model.json",
                "validation/covariates_time_varying/fixtures/oracle_series.events.json"
            ),
            case!(
                "validation/output_traces/fixtures/mammillary_occasion.model.json",
                "validation/output_traces/fixtures/kernels.events.json"
            ),
        ] {
            let plan = mantra_model::load_model_package(model)
                .unwrap()
                .package
                .compile()
                .unwrap();
            let population = mantra_data::compile_event_document(
                &mantra_data::load_event_document(events).unwrap().document,
            )
            .unwrap();
            let plan =
                crate::covariates::bind_series_backed_covariates(plan, &population.declarations)
                    .unwrap();
            let subject = &population.subjects[0];
            let records = subject.events.len();
            let (predictions, formed) = spectral_count::during(|| {
                if let Some(block) = &plan.occasion_block {
                    let schedule = crate::occasions::build_subject_schedule(
                        block.observed_rule("test").unwrap(),
                        subject,
                    )
                    .unwrap();
                    let latent = vec![
                        0.05;
                        plan.eta_dimension()
                            + plan.kappa_dimension() * schedule.group_count()
                    ];
                    crate::occasion_execution::simulate_subject_occasion_aware(
                        &plan, subject, &schedule, &latent, solver,
                    )
                    .unwrap()
                    .len()
                } else {
                    let eta = vec![0.05; plan.eta_dimension()];
                    crate::simulate_subject(&plan, subject, &eta, solver)
                        .unwrap()
                        .len()
                }
            });
            assert!(predictions > 0, "{name}");
            counts.push((name, records, formed));
        }
        // (model, records of the subject, decompositions formed). A count of one per record is
        // what forming it on every step gives; a count of one where the parameters change is
        // what never forming it again gives.
        assert_eq!(
            counts,
            [
                ("fixtures/mammillary_three_compartment.model.json", 8, 1),
                // An absorption model: every observation read the decomposition as well.
                ("fixtures/mammillary_dual_absorption.model.json", 8, 1),
                // One covariate breakpoint inside the subject's records: two parameter sets.
                (
                    "validation/covariates_time_varying/fixtures/oracle_mammillary_linear.model.json",
                    99,
                    2
                ),
                // Three doses open three occasions.
                (
                    "validation/output_traces/fixtures/mammillary_occasion.model.json",
                    6,
                    3
                ),
            ]
        );
    }

    /// Issue #17: the mammillary step forms a depot's convolution once per mode and leaves out
    /// an infusion or forcing term whose rate is zero. Every pass over every carrier gives the
    /// bits of the step that formed each convolution for each row and computed every term
    /// (`reference_step`). The cases reach each branch: direct dosing with one to three
    /// peripheral compartments, an infusion running, stopped and started again, depots with
    /// first-order and with zero-order input (forcing running and not), several routes,
    /// absorption models, a covariate that changes the disposition mid-stream, and the occasion
    /// loop.
    #[test]
    fn the_mammillary_step_gives_the_bits_of_the_step_that_computed_every_term() {
        use crate::step_test_support::pass_bits;
        macro_rules! fixture {
            ($model:literal, $events:literal) => {{
                let plan = load_model_package(include_bytes!(concat!("../../../", $model)))
                    .unwrap()
                    .package
                    .compile()
                    .unwrap();
                let population = mantra_data::compile_event_document(
                    &load_event_document(include_bytes!(concat!("../../../", $events)))
                        .unwrap()
                        .document,
                )
                .unwrap();
                let plan = crate::covariates::bind_series_backed_covariates(
                    plan,
                    &population.declarations,
                )
                .unwrap();
                let subject = population.subjects[0].clone();
                let plan = crate::covariates::bind_subject_covariates(&plan, &subject)
                    .unwrap()
                    .unwrap_or(plan);
                ($model.to_string(), plan, subject)
            }};
        }
        let mut cases = vec![
            fixture!(
                "fixtures/mammillary_two_compartment.model.json",
                "fixtures/mammillary_two_compartment.events.json"
            ),
            fixture!(
                "fixtures/mammillary_three_compartment.model.json",
                "fixtures/mammillary_three_compartment.events.json"
            ),
            fixture!(
                "fixtures/mammillary_four_compartment_extravascular.model.json",
                "fixtures/mammillary_four_compartment_extravascular.events.json"
            ),
            fixture!(
                "fixtures/mammillary_dual_absorption.model.json",
                "fixtures/mammillary_dual_absorption.events.json"
            ),
            fixture!(
                "fixtures/mammillary_multi_depot_absorption.model.json",
                "fixtures/mammillary_multi_depot_absorption.events.json"
            ),
            fixture!(
                "fixtures/mammillary_k0ka_linked.model.json",
                "fixtures/mammillary_k0ka.events.json"
            ),
            fixture!(
                "fixtures/mammillary_multi_route_absorption.model.json",
                "fixtures/mammillary_multi_route.events.json"
            ),
            fixture!(
                "validation/covariates_time_varying/fixtures/oracle_mammillary_linear.model.json",
                "validation/covariates_time_varying/fixtures/oracle_series.events.json"
            ),
        ];
        // The two-compartment model with its route made an infusion: running, stopped, started
        // again and stopped, with observations in each state.
        let mut infusion: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/mammillary_two_compartment.model.json"
        ))
        .unwrap();
        infusion["scientific_model"]["components"][0]["dosing"]["route"] = "infusion".into();
        let infusion = load_model_package(&serde_json::to_vec(&infusion).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let record =
            |row: usize, time: f64, order: i32, event: EventKind| mantra_data::EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: mantra_types::SubjectId("s1".into()),
                time,
                order: Some(order),
                source_row: row,
                event,
            };
        let start = |rate| EventKind::InfusionStart {
            rate,
            administration: mantra_data::DoseAdministration::Iv,
        };
        let stop = |rate| EventKind::InfusionStop {
            rate,
            administration: mantra_data::DoseAdministration::Iv,
        };
        let observe = EventKind::Observation { value: 1.0 };
        let infusion_subject = compile_events(&[
            record(0, 0.0, 0, start(10.0)),
            record(1, 1.0, 0, observe.clone()),
            record(2, 2.0, 0, observe.clone()),
            record(3, 2.0, 1, stop(10.0)),
            record(4, 3.0, 0, observe.clone()),
            record(5, 5.0, 0, observe.clone()),
            record(6, 6.0, 0, start(4.0)),
            record(7, 7.0, 0, observe.clone()),
            record(8, 8.0, 1, stop(4.0)),
            record(9, 9.0, 0, observe),
        ])
        .unwrap()
        .subjects[0]
            .clone();
        cases.push(("infusion".to_string(), infusion, infusion_subject));

        let mut compared = 0usize;
        for (name, plan, subject) in &cases {
            let eta: Vec<f64> = (0..plan.eta_dimension())
                .map(|i| 0.07 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let production = pass_bits(plan, subject, &eta);
            let reference = crate::reference_step::with(|| pass_bits(plan, subject, &eta));
            assert_eq!(production.len(), reference.len(), "{name}");
            for (row, (production, reference)) in production.iter().zip(&reference).enumerate() {
                assert_eq!(
                    production, reference,
                    "{name}, row {row} ({})",
                    production.0
                );
            }
            // Control: no pass is all zeros, which would agree whatever the step did.
            let mut with_derivatives = std::collections::BTreeMap::new();
            for (label, entries) in &production {
                *with_derivatives.entry(label.as_str()).or_insert(false) |=
                    entries[1..].iter().any(|entry| *entry != 0);
            }
            assert!(
                with_derivatives.values().all(|any| *any),
                "{name}: {with_derivatives:?}"
            );
            compared += production.len();
        }
        assert!(compared > 800, "only {compared} rows compared");

        // The occasion loop takes the same step.
        let (_, plan, subject) = fixture!(
            "validation/output_traces/fixtures/mammillary_occasion.model.json",
            "validation/output_traces/fixtures/kernels.events.json"
        );
        let schedule = crate::occasions::build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let latent: Vec<f64> = (0..plan.eta_dimension()
            + plan.kappa_dimension() * schedule.group_count())
            .map(|i| 0.09 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let occasion_bits = || -> Vec<Vec<u64>> {
            let mut out = Vec::new();
            for fixed_dim in [0, plan.fixed_parameter_ids.len()] {
                let pass = crate::occasion_execution::occasion_aware_second_order_pass_over(
                    &plan,
                    &subject,
                    &schedule,
                    None,
                    &latent,
                    &[],
                    mantra_model::GenericOdeSolverPolicy::default(),
                    crate::ode::DerivativeScope::Full,
                    fixed_dim,
                    None,
                    crate::carrier::CarrierChoice::ByWidth,
                )
                .unwrap();
                for record in &pass.records {
                    out.push(
                        std::iter::once(&record.dual.value)
                            .chain(&record.dual.gradient)
                            .chain(record.dual.hessian.as_flat())
                            .map(|entry| entry.to_bits())
                            .collect(),
                    );
                }
            }
            out
        };
        let production = occasion_bits();
        assert_eq!(production, crate::reference_step::with(occasion_bits));
        assert!(production.len() >= 6);
    }

    /// One step of a two-compartment disposition from a hand-built state, by the production
    /// step and by the reference: `(production, reference)` compartment and depot entries.
    fn one_step<T: crate::step_test_support::StepEntries>(
        disposition: &Disposition<T>,
        depots: &[DepotSpec<T>],
        state: &MammillaryState<T>,
    ) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        let step = || {
            let mut state = MammillaryState {
                compartments: state.compartments.clone(),
                infusion_rate: state.infusion_rate.clone(),
                depot_amounts: state.depot_amounts.clone(),
                depot_forcing_rate: state.depot_forcing_rate.clone(),
                time: state.time,
                dual_time: state.dual_time.clone(),
            };
            propagate(&mut state, 1.5, disposition, depots).unwrap();
            state
                .compartments
                .iter()
                .chain(&state.depot_amounts)
                .map(|amount| amount.entry_bits())
                .collect::<Vec<_>>()
        };
        (step(), crate::reference_step::with(step))
    }

    /// Issue #17: the sign of a zero in the mammillary step. A term whose rate is zero is left
    /// out, which is the bits of adding it only because the amount it is added to is never
    /// `-0.0`. Held from states built to make negative zeros wherever the arithmetic can: every
    /// sign pattern of the zero derivatives of the four parameters and of the amounts, with and
    /// without a depot whose zero-order input is not running.
    #[test]
    fn a_mammillary_step_from_negative_zero_derivatives_gives_the_reference_steps_bits() {
        fn check<T: crate::step_test_support::StepEntries>(name: &str) {
            let negative_zero = (-0.0_f64).to_bits();
            let mut terms_with_a_negative_zero = 0;
            // Coordinates 0 and 2 move no parameter and coordinate 1 moves all of them.
            for signs in 0..64u32 {
                let zero = |bit: u32| if signs >> bit & 1 == 1 { -0.0 } else { 0.0 };
                let jet = |value: f64, slope: f64, bit: u32| {
                    T::with_first_derivatives(value, &[zero(bit), slope, zero(bit)])
                };
                for with_depot in [false, true] {
                    let disposition = Disposition::new(
                        CompiledMammillaryBackend::AnalyticalSpectral,
                        jet(2.0, 0.4, 0),
                        jet(10.0, -0.7, 1),
                        vec![(jet(1.5, 0.3, 2), jet(20.0, 0.5, 3))],
                    );
                    let depots: Vec<DepotSpec<T>> = with_depot
                        .then(|| DepotSpec {
                            rate_constant: jet(0.8, 0.2, 5),
                            dosing: DepotDosing::Both,
                            dose_fraction: None,
                            event_scoped_fraction: None,
                            release: None,
                        })
                        .into_iter()
                        .collect();
                    let state = MammillaryState {
                        compartments: vec![jet(5.0, 1.5, 4), jet(3.0, -0.5, 5)],
                        infusion_rate: T::constant(0.0, 3),
                        depot_amounts: depots.iter().map(|_| jet(40.0, 3.0, 4)).collect(),
                        depot_forcing_rate: depots.iter().map(|_| T::constant(0.0, 3)).collect(),
                        time: 0.0,
                        dual_time: None,
                    };
                    let (production, reference) = one_step(&disposition, &depots, &state);
                    assert_eq!(
                        production, reference,
                        "{name}, depot {with_depot}, signs {signs:06b}"
                    );
                    // The infusion term the step left out, as the reference computed it.
                    let (eigenvalues, projectors) = disposition.spectral().unwrap();
                    let elapsed = crate::dose_events::Elapsed::<T>::Fixed(1.5);
                    for (lambda, projector) in eigenvalues.iter().zip(projectors) {
                        let exp_lambda_dt = elapsed.grow(lambda);
                        let convolution = segment_convolution(
                            lambda,
                            &T::constant(0.0, 3),
                            &elapsed,
                            &exp_lambda_dt,
                        );
                        for row in projector {
                            let term = row[0]
                                .multiply(&state.infusion_rate)
                                .multiply_owned(&convolution);
                            assert!(
                                term.entry_bits()
                                    .iter()
                                    .all(|bits| f64::from_bits(*bits) == 0.0),
                                "{name}: the term left out is not a zero"
                            );
                            if term.entry_bits().contains(&negative_zero) {
                                terms_with_a_negative_zero += 1;
                            }
                        }
                    }
                }
            }
            // Control: the terms left out are zeros of both signs (a projector entry is negative
            // for one of the modes), so "adds nothing" is not "adds `+0.0`" here, and the equality
            // above rests on the amount never being `-0.0`.
            assert!(terms_with_a_negative_zero > 0, "{name}");
        }
        check::<ForwardValue>("ForwardValue");
        check::<mantra_model::SecondOrderDual>("SecondOrderDual");
        check::<mantra_model::SecondOrderFixed<3>>("SecondOrderFixed");
        check::<mantra_model::HigherOrderDual>("HigherOrderDual");
    }

    /// Issue #17: a zero-rate term is a zero only where what it multiplies is finite. Here one
    /// derivative entry of a projector entry is infinite. The amount the term is added to is then
    /// an infinity there (the infinite entry times an amount), and the term is a NaN (the
    /// infinite entry times the zero rate), so the step that computes the term returns a NaN
    /// where one that left it out would return an infinity. The step computes it. NaNs are
    /// compared as one value: the sign a NaN carries out of an operation on two NaNs is not fixed
    /// between two compilations of the same expression.
    #[test]
    fn a_mammillary_step_with_an_entry_that_is_not_finite_computes_its_zero_rate_terms() {
        fn check<T: crate::step_test_support::StepEntries>(name: &str) {
            let jet = |value: f64, slope: f64| T::with_first_derivatives(value, &[0.0, slope, 0.0]);
            let parameters = || {
                (
                    jet(2.0, 0.4),
                    jet(10.0, -0.7),
                    vec![(jet(1.5, 0.3), jet(20.0, 0.5))],
                )
            };
            // The decomposition of finite parameters, with one entry made infinite by hand: an
            // infinite parameter entry would make the whole decomposition NaN there, and a NaN
            // amount hides whether the term was added.
            let (cl, v, peripherals) = parameters();
            let (eigenvalues, mut projectors) = Disposition::new(
                CompiledMammillaryBackend::AnalyticalSpectral,
                cl,
                v,
                peripherals,
            )
            .spectral()
            .unwrap()
            .clone();
            let entry = projectors[0][0][0].entry_bits();
            projectors[0][0][0] = T::with_first_derivatives(
                f64::from_bits(entry[0]),
                &[
                    f64::from_bits(entry[1]),
                    f64::from_bits(entry[2]),
                    f64::INFINITY,
                ],
            );
            let (cl, v, peripherals) = parameters();
            let disposition = Disposition {
                central_clearance: cl,
                central_volume: v,
                peripherals,
                backend: CompiledMammillaryBackend::AnalyticalSpectral,
                spectral: std::cell::OnceCell::from((eigenvalues, projectors)),
                rates: std::cell::OnceCell::new(),
            };
            let state = MammillaryState {
                compartments: vec![jet(5.0, 1.5), jet(3.0, -0.5)],
                infusion_rate: T::constant(0.0, 3),
                depot_amounts: Vec::new(),
                depot_forcing_rate: Vec::new(),
                time: 0.0,
                dual_time: None,
            };
            let (production, reference) = one_step(&disposition, &[], &state);
            let is_nan = |bits: &u64| f64::from_bits(*bits).is_nan();
            let one_nan = |rows: &[Vec<u64>]| -> Vec<Vec<u64>> {
                rows.iter()
                    .map(|row| {
                        row.iter()
                            .map(|entry| {
                                if is_nan(entry) {
                                    f64::NAN.to_bits()
                                } else {
                                    *entry
                                }
                            })
                            .collect()
                    })
                    .collect()
            };
            assert_eq!(one_nan(&production), one_nan(&reference), "{name}");
            // Control: the reference's central amount holds a NaN, which only the term gives it.
            assert!(
                reference[0].iter().any(is_nan),
                "{name}: {:?}",
                reference[0]
            );
        }
        check::<ForwardValue>("ForwardValue");
        check::<mantra_model::SecondOrderDual>("SecondOrderDual");
        check::<mantra_model::SecondOrderFixed<3>>("SecondOrderFixed");
        check::<mantra_model::HigherOrderDual>("HigherOrderDual");
    }
}
