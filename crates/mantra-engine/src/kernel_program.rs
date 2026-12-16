//! Kernel programs: one subject's pass with everything that does not depend on the point worked
//! out once (issue #425).
//!
//! The per-subject functions ([`crate::observation_nll_joint_gradient`] and its siblings) build,
//! at every point, a row per record with the record's identity and data, and carry the kernel on
//! heap carriers. For a latent-draw method the subject and the plan's structure are the same at
//! every point: only the random effects move. A program holds what is fixed (the subject's
//! lowered columns, one row per observation-class record with its data attached) and a pass
//! through it runs the kernel on a fixed-width carrier, scoring each read-out as it is made.
//!
//! **One source.** The step is `kernel_steps`' step, the individual parameters are the plan's
//! own, and a read-out is scored by [`crate::FirstOrderFrame`]'s row scoring, which the
//! per-subject function scores with. Nothing here is a second implementation of a kernel or of a
//! likelihood, and a pass returns the per-subject function's bits.
//!
//! **Refused by name, and counted.** A plan or subject outside a program's reach has a
//! [`ProgramRefusal`]; a point a program cannot complete goes through the per-subject function,
//! which computes its result or reports its error, and the pass says so ([`Pass::in_program`]).
//!
//! This is runtime machinery: nothing of it is in a model package, a hash or a result.
//!
//! `JetAlgebra` is named by path here and not imported (see `mantra_model::lanes`).

use mantra_data::SubjectEvents;
use mantra_model::{CompiledComponent, ExecutableModelPlan, ForwardValue, GenericOdeSolverPolicy};
use mantra_types::Result;

use crate::carrier::{with_fixed_first_order_width, FirstOrderCarrier};
use crate::kernel_steps::one_compartment::{Amounts, OneCompartmentLanes, OneCompartmentRates};
use crate::kernel_steps::{is_observation_class, lane_pass};
use crate::one_compartment_lanes::{one_compartment_lane_eligible, LaneSeeds};
use crate::prepared::{PreparedPopulation, StreamColumns};
use crate::{
    dose_events, hidden_markov, initial_state, observation_class_prediction, telemetry,
    FirstOrderFrame, Prediction,
};

/// Why a plan or a subject has no program. Each is a reason the per-subject function is the one
/// to run, never an approximation taken in its place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgramRefusal {
    /// The plan's kernel has no program yet; the name is the component kind's.
    Kernel(&'static str),
    /// The per-subject function refuses the plan before its kernel pass, in its own words.
    Plan(String),
    /// A residual parameter is read by the structural model (`sigma` leaf, issue #97).
    StructuralSigma,
    /// An endpoint sits behind a hidden chain, whose likelihood is not a sum over records.
    HiddenChain,
    /// More derivative coordinates than the widest fixed-width carrier holds.
    Width(usize),
    /// The subject's stream is one the lane loop does not execute: a series-backed covariate, a
    /// dose resolved at execution, a reset, an undeclared route.
    Stream,
    /// The subject's records could not be lowered or read; the per-subject function reports why.
    Records(String),
}

impl std::fmt::Display for ProgramRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Kernel(kind) => write!(formatter, "no kernel program for `{kind}`"),
            Self::Plan(reason) => formatter.write_str(reason),
            Self::StructuralSigma => {
                formatter.write_str("the structural model reads a residual parameter")
            }
            Self::HiddenChain => formatter.write_str("an endpoint is behind a hidden chain"),
            Self::Width(width) => write!(
                formatter,
                "{width} derivative coordinates exceed the widest fixed-width carrier"
            ),
            Self::Stream => {
                formatter.write_str("the subject's stream is not one the lane loop executes")
            }
            Self::Records(reason) => formatter.write_str(reason),
        }
    }
}

/// One pass's result, and whether the program computed it (the per-subject function did
/// otherwise). The result is the per-subject function's either way.
#[derive(Debug)]
pub struct Pass<T> {
    pub result: Result<T>,
    pub in_program: bool,
}

/// What a first-order program holds of a plan: the per-subject function's frame, made once.
pub struct FirstOrderProgram<'a> {
    model: &'a ExecutableModelPlan,
    frame: FirstOrderFrame<'a>,
    width: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
}

/// What a program holds of one subject: its lowered columns and one row per observation-class
/// record, in step order, with the record's data attached and no prediction yet.
///
/// A pass writes each prediction into its row before scoring it, so a pass takes the subject's
/// program by `&mut`; passes on several threads each take a clone.
#[derive(Debug, Clone)]
pub struct SubjectProgram {
    columns: StreamColumns,
    rows: Vec<Prediction>,
    /// The plan bound to the subject's covariates, where a value program bound one.
    bound: Option<Box<ExecutableModelPlan>>,
}

impl SubjectProgram {
    /// The program of `subject` under `model`, the plan the kernel pass runs on.
    fn new(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
    ) -> std::result::Result<Self, ProgramRefusal> {
        if !one_compartment_lane_eligible(model, subject) {
            return Err(ProgramRefusal::Stream);
        }
        let records = |error: mantra_types::MantraError| ProgramRefusal::Records(error.to_string());
        let columns = PreparedPopulation::new(std::slice::from_ref(subject))
            .lowered_columns()
            .map_err(records)?;
        let stream = dose_events::lowered_events(subject).map_err(records)?;
        let mut rows = Vec::new();
        let first = columns.rows(0).start;
        for step in columns.rows(0) {
            let record = columns.step_order[step] as usize;
            if !is_observation_class(columns.kind[first + record]) {
                continue;
            }
            rows.push(
                observation_class_prediction(model, subject, &stream.events[record], 0.0)
                    .map_err(records)?
                    .expect("an observation-class record"),
            );
        }
        crate::record_data::attach_record_data(model, subject, rows.iter_mut()).map_err(records)?;
        Ok(Self {
            columns,
            rows,
            bound: None,
        })
    }

    /// One row per observation-class record, in the per-subject function's order: the record's
    /// identity and data. A row's `prediction` is the last pass's.
    pub fn rows(&self) -> &[Prediction] {
        &self.rows
    }
}

impl<'a> FirstOrderProgram<'a> {
    /// The first-order program of `model` at random effects of dimension `q`.
    pub fn new(
        model: &'a ExecutableModelPlan,
        q: usize,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, ProgramRefusal> {
        if !matches!(model.kernel, CompiledComponent::OneCompartmentLinear(_)) {
            return Err(ProgramRefusal::Kernel(model.kernel.kind_name()));
        }
        let frame = FirstOrderFrame::for_passes(model, q)
            .map_err(|error| ProgramRefusal::Plan(error.to_string()))?;
        if !std::ptr::eq(frame.kernel_model(), model) {
            return Err(ProgramRefusal::StructuralSigma);
        }
        if hidden_markov::has_units(model)
            || model
                .endpoints
                .iter()
                .any(|endpoint| hidden_markov::is_hidden_markov(&endpoint.residual))
        {
            return Err(ProgramRefusal::HiddenChain);
        }
        if !model.iov_lumped.is_empty() {
            return Err(ProgramRefusal::Plan(
                "the plan declares lumped occasion effects".into(),
            ));
        }
        let width = model.fixed_parameter_ids.len() + q;
        if with_fixed_first_order_width!(width, const N => N == 0, otherwise true) {
            return Err(ProgramRefusal::Width(width));
        }
        Ok(Self {
            model,
            frame,
            width,
            generic_ode_solver,
        })
    }

    /// The program of `subject` under this plan.
    pub fn subject(
        &self,
        subject: &SubjectEvents,
    ) -> std::result::Result<SubjectProgram, ProgramRefusal> {
        SubjectProgram::new(self.model, subject)
    }

    /// [`crate::observation_nll_joint_gradient`] of `subject` at `eta`, bit for bit.
    /// `program` is [`Self::subject`]'s for that subject.
    pub fn observation_nll_joint_gradient(
        &self,
        program: &mut SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Pass<(f64, Vec<f64>)> {
        let computed = with_fixed_first_order_width!(
            self.width,
            Carrier => self.pass::<Carrier>(program, subject, eta),
            otherwise None
        );
        match computed {
            Some(result) => Pass {
                result: Ok(result),
                in_program: true,
            },
            // Whatever stopped the program, the per-subject function computes the point or
            // reports its error.
            None => Pass {
                result: crate::observation_nll_joint_gradient(
                    self.model,
                    subject,
                    eta,
                    self.generic_ode_solver,
                ),
                in_program: false,
            },
        }
    }

    /// One pass over the carrier `C`, or `None` where the program does not complete it.
    fn pass<C: FirstOrderCarrier + AsDerivatives>(
        &self,
        program: &mut SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Option<(f64, Vec<f64>)> {
        let model = self.model;
        // The seeds of `OneCompartmentLinearDispatch::simulate_subject_with_joint_gradients_probing`
        // for a stream with no series-backed covariate, as the lane pass takes them.
        if dose_events::styles::first_order(model, eta).is_some() {
            return None;
        }
        let values = model.differentiated_individual_values(eta).ok()?;
        let initial = initial_state::first_order(model, subject, eta).ok()?;
        let SubjectProgram { columns, rows, .. } = program;
        let mut score = self.frame.begin(eta);
        let mut next = 0;
        let mut failed = false;
        let completed = run_kernel(
            columns,
            (values.clearance, values.volume, values.absorption_rate),
            initial.at_start(),
            |read_out: &C| {
                let row = &mut rows[next];
                next += 1;
                row.prediction = mantra_model::DualNumber::value(read_out);
                failed = failed || score.add(row, read_out.derivatives()).is_err();
            },
        );
        if !completed || failed {
            return None;
        }
        let result = score.finish(&[]).ok()?;
        telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::Joint);
        Some(result)
    }
}

/// The one-compartment kernel over `columns`' one subject on the carrier `C`, from the seeds the
/// per-subject pass takes: `read` sees each observation-class record's read-out in step order.
/// `false` where a lane faulted, which the per-subject pass reports as its error.
fn run_kernel<C: FirstOrderCarrier>(
    columns: &StreamColumns,
    values: (ForwardValue, ForwardValue, Option<ForwardValue>),
    initial: &[Option<ForwardValue>],
    mut read: impl FnMut(&C),
) -> bool {
    let seeds = LaneSeeds::new(values, initial);
    let dimension = mantra_model::DualNumber::dimension(&seeds.clearance);
    let rates = OneCompartmentRates::new((
        C::lower(&seeds.clearance),
        C::lower(&seeds.volume),
        seeds.absorption_rate.as_ref().map(C::lower),
    ));
    let kernel = OneCompartmentLanes {
        rates: &rates,
        amounts: Amounts {
            central: C::lower(&seeds.central),
            gut: C::lower(&seeds.gut),
            infusion_rate: <C as mantra_model::lanes::JetAlgebra>::constant(0.0, dimension),
        },
    };
    let (faulted, _) = lane_pass(columns, &[0], kernel, |_, _, read_out: &C| read(read_out));
    !faulted
}

/// What a value program holds of a plan: [`crate::observation_nll_at_eta`] and
/// [`crate::simulate_subject`] with the subject's covariates bound once and no row rebuilt.
pub struct ValueProgram<'a> {
    model: &'a ExecutableModelPlan,
    generic_ode_solver: GenericOdeSolverPolicy,
}

impl<'a> ValueProgram<'a> {
    /// The value program of `model`.
    pub fn new(
        model: &'a ExecutableModelPlan,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, ProgramRefusal> {
        const WHO: &str = "conditional_nll";
        if !matches!(model.kernel, CompiledComponent::OneCompartmentLinear(_)) {
            return Err(ProgramRefusal::Kernel(model.kernel.kind_name()));
        }
        crate::reject_occasion_level_random_effects(model, WHO)
            .and_then(|()| crate::reject_group_level_random_effects(model, WHO))
            .and_then(|()| crate::reject_non_subject_residual_effect_bindings(model, WHO))
            .map_err(|error| ProgramRefusal::Plan(error.to_string()))?;
        if !model.iov_lumped.is_empty() {
            return Err(ProgramRefusal::Plan(
                "the plan declares lumped occasion effects".into(),
            ));
        }
        Ok(Self {
            model,
            generic_ode_solver,
        })
    }

    /// The program of `subject` under this plan, its covariates bound.
    pub fn subject(
        &self,
        subject: &SubjectEvents,
    ) -> std::result::Result<SubjectProgram, ProgramRefusal> {
        let bound = crate::covariates::bind_subject_covariates(self.model, subject)
            .map_err(|error| ProgramRefusal::Records(error.to_string()))?
            .map(Box::new);
        let mut program = SubjectProgram::new(bound.as_deref().unwrap_or(self.model), subject)?;
        program.bound = bound;
        Ok(program)
    }

    /// [`crate::observation_nll_at_eta`] of `subject` at `eta`, bit for bit.
    pub fn observation_nll(
        &self,
        program: &mut SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Pass<f64> {
        let computed = self.predict(program, subject, eta).and_then(|()| {
            crate::observation_nll_for_plan_with_eta(&program.rows, self.model, eta).ok()
        });
        match computed {
            Some(nll) => {
                telemetry::record_conditional_nll_call(telemetry::ConditionalOrder::Value);
                Pass {
                    result: Ok(nll),
                    in_program: true,
                }
            }
            None => Pass {
                result: crate::observation_nll_at_eta(
                    self.model,
                    subject,
                    eta,
                    self.generic_ode_solver,
                ),
                in_program: false,
            },
        }
    }

    /// [`crate::simulate_subject`]'s predictions of `subject` at `eta`, bit for bit, written to
    /// `predictions` in the order of [`SubjectProgram::rows`], which hold each record's identity.
    pub fn simulate(
        &self,
        program: &mut SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
        predictions: &mut Vec<f64>,
    ) -> Pass<()> {
        predictions.clear();
        if self.model.residual_effect_bindings.is_empty()
            && self.predict(program, subject, eta).is_some()
        {
            predictions.extend(program.rows.iter().map(|row| row.prediction));
            return Pass {
                result: Ok(()),
                in_program: true,
            };
        }
        Pass {
            result: crate::simulate_subject(self.model, subject, eta, self.generic_ode_solver)
                .map(|rows| predictions.extend(rows.iter().map(|row| row.prediction))),
            in_program: false,
        }
    }

    /// Writes each row's prediction at `eta`, or `None` where the program does not complete.
    fn predict(
        &self,
        program: &mut SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Option<()> {
        let SubjectProgram {
            columns,
            rows,
            bound,
        } = program;
        // The seeds of `OneCompartmentLinearDispatch::simulate_subject` on the bound plan.
        let model = bound.as_deref().unwrap_or(self.model);
        if dose_events::styles::value_style(model, eta).is_some() {
            return None;
        }
        let values = model.individual_values(eta).ok()?;
        if mantra_model::DualNumber::dimension(&values.clearance) != 0 {
            // Decision seeds: a value pass that carries derivatives.
            return None;
        }
        let initial = initial_state::value_style(model, subject, eta).ok()?;
        let mut next = 0;
        run_kernel(
            columns,
            (values.clearance, values.volume, values.absorption_rate),
            initial.at_start(),
            |read_out: &mantra_model::FirstOrderFixed<0>| {
                rows[next].prediction = mantra_model::DualNumber::value(read_out);
                next += 1;
            },
        )
        .then_some(())
    }
}

/// A first-order carrier's derivative entries in place.
pub(crate) trait AsDerivatives {
    fn derivatives(&self) -> &[f64];
}

impl<const N: usize> AsDerivatives for mantra_model::FirstOrderFixed<N> {
    fn derivatives(&self) -> &[f64] {
        &self.derivatives
    }
}
