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

pub mod compiled;
pub mod higher_order_steps;
pub mod higher_order_tapes;
#[cfg(test)]
mod model_event_gates;
pub mod staging;
pub mod step_program;
pub(crate) mod stepped;
pub mod tape_program;

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, ExecutableModelPlan, ForwardValue, GenericOdeSolverPolicy, SecondOrderDual,
};
use mantra_types::Result;
use mantra_types::SemanticId;

use self::compiled::{CompiledOneCompartment, CompiledSteps};
use crate::bolus_only_lanes::bolus_only_lane_eligible;
use crate::carrier::{
    with_fixed_first_order_width, with_fixed_second_order_width, FirstOrderCarrier,
    SecondOrderCarrier,
};
use crate::kernel_steps::one_compartment::{Amounts, OneCompartmentLanes, OneCompartmentRates};
use crate::kernel_steps::{is_observation_class, lane_pass};
use crate::mammillary_lanes::mammillary_lane_eligible;
use crate::matrix_exponential_lanes::matrix_exponential_lane_eligible;
use crate::one_compartment_lanes::{one_compartment_lane_eligible, LaneSeeds};
use crate::prepared::StreamColumns;
use crate::{
    dose_events, hidden_markov, initial_state, observation_class_prediction, telemetry,
    FirstOrderFrame, Prediction, SecondOrderJoint,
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
    /// The subject's stream is one the lane loop does not execute: a series-backed covariate, a
    /// dose resolved at execution, a reset, an undeclared route.
    Stream,
    /// The subject's records could not be lowered or read; the per-subject function reports why.
    Records(String),
}

impl ProgramRefusal {
    /// The refusal's kind without its detail, for a count of refusals by reason.
    pub fn category(&self) -> &'static str {
        match self {
            Self::Kernel(kind) => kind,
            Self::Plan(_) => "a plan the per-subject function refuses or runs another way",
            Self::StructuralSigma => "the structural model reads a residual parameter",
            Self::HiddenChain => "a hidden chain",
            Self::Stream => "a stream the lane loop does not execute",
            Self::Records(_) => "records that cannot be lowered or read",
        }
    }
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
    kernel: Kernel,
    frame: FirstOrderFrame<'a>,
    width: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
    steps: Option<&'a CompiledSteps<'a>>,
}

/// What a program holds of one subject: its lowered columns and one row per observation-class
/// record, in step order, with the record's data attached and no prediction yet.
///
/// A pass writes each prediction into its row before scoring it, so a pass takes the subject's
/// program by `&mut`; passes on several threads each take a clone.
#[derive(Debug, Clone)]
pub struct SubjectProgram {
    /// Shared by the clones: a pass reads them.
    columns: std::sync::Arc<StreamColumns>,
    rows: Vec<Prediction>,
    /// The plan bound to the subject's covariates, where a value program bound one.
    bound: Option<std::sync::Arc<ExecutableModelPlan>>,
}

impl SubjectProgram {
    /// The program of `subject` under `model`, the plan the kernel pass runs on.
    fn new(
        kernel: Kernel,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
    ) -> std::result::Result<Self, ProgramRefusal> {
        if !kernel.executes(model, subject) {
            return Err(ProgramRefusal::Stream);
        }
        let records = |error: mantra_types::MantraError| ProgramRefusal::Records(error.to_string());
        // The stream a region over the subject's population already holds, where there is one:
        // a program lowers nothing a fit has lowered (`fit_lowers_once`).
        let stream = dose_events::lowered_events(subject).map_err(records)?;
        let columns = StreamColumns::of_stream(&stream);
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
            columns: std::sync::Arc::new(columns),
            rows,
            bound: None,
        })
    }

    /// One row per observation-class record, in the per-subject function's order: the record's
    /// identity and data. A row's `prediction` is the last pass's.
    pub fn rows(&self) -> &[Prediction] {
        &self.rows
    }

    /// The subject's lowered stream, the program's one subject.
    pub(crate) fn columns(&self) -> &StreamColumns {
        &self.columns
    }
}

impl<'a> FirstOrderProgram<'a> {
    /// The first-order program of `model` at random effects of dimension `q`.
    pub fn new(
        model: &'a ExecutableModelPlan,
        q: usize,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, ProgramRefusal> {
        let kernel = Kernel::of(model)?;
        let frame = FirstOrderFrame::for_passes(model, q)
            .map_err(|error| ProgramRefusal::Plan(error.to_string()))?;
        if !std::ptr::eq(frame.kernel_model(), model) {
            return Err(ProgramRefusal::StructuralSigma);
        }
        refuse_chains_and_lumped_effects(model)?;
        let width = model.fixed_parameter_ids.len() + q;
        Ok(Self {
            model,
            kernel,
            frame,
            width,
            generic_ode_solver,
            steps: None,
        })
    }

    /// The program with its one-compartment steps run through `steps`
    /// ([`compiled`]). Every result is unchanged to the bit; a plan of another kernel is
    /// stepped as before.
    pub fn with_compiled_steps(mut self, steps: &'a CompiledSteps<'a>) -> Self {
        self.steps = Some(steps);
        self
    }

    /// The program of `subject` under this plan.
    pub fn subject(
        &self,
        subject: &SubjectEvents,
    ) -> std::result::Result<SubjectProgram, ProgramRefusal> {
        SubjectProgram::new(self.kernel, self.model, subject)
    }

    /// [`crate::observation_nll_joint_gradient`] of `subject` at `eta`, bit for bit.
    /// `program` is [`Self::subject`]'s for that subject.
    pub fn observation_nll_joint_gradient(
        &self,
        program: &mut SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Pass<(f64, Vec<f64>)> {
        // Past the widest fixed-width carrier the pass runs over the heap carrier, as the
        // per-subject function does there.
        let computed = with_fixed_first_order_width!(
            self.width,
            Carrier => self.pass::<Carrier>(program, subject, eta),
            otherwise self.pass::<mantra_model::ForwardValue>(program, subject, eta)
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
    fn pass<C: FirstOrderCarrier + AsDerivatives + ProgramCarrier>(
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
        let (leaves, values, initial);
        let seeds = if self.kernel.takes_leaves() {
            // `MatrixExponentialDispatch::simulate_subject_with_joint_gradients_probing`'s.
            leaves = crate::ode::seed_fixed_and_random(model, eta);
            Seeds::Leaves(&leaves)
        } else {
            values = self.kernel.values(model, eta, true).ok()?;
            initial = initial_state::first_order(model, subject, eta).ok()?;
            Seeds::Values {
                values: &values,
                initial: initial.at_start(),
            }
        };
        let SubjectProgram { columns, rows, .. } = program;
        let mut score = self.frame.begin(eta);
        let mut next = 0;
        let mut failed = false;
        let completed = self.kernel.run(
            columns,
            model,
            seeds,
            C::lower,
            self.steps,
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

/// The stepped closed-form kernels a program runs: the ones whose lane step is generic over its
/// carrier (`kernel_steps`), seeded as the per-subject pass seeds them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kernel {
    OneCompartment,
    Mammillary,
    MichaelisMenten,
    ZeroOrderElimination,
    /// Seeded from the plan's leaves ([`Seeds::Leaves`]): the kernel evaluates its own rate
    /// matrix and initial state.
    MatrixExponential,
}

/// The leaves of a plan, fixed and random, as a pass seeds them.
type Leaves<V> = (BTreeMap<SemanticId, V>, BTreeMap<SemanticId, V>);

/// What a kernel pass starts from.
enum Seeds<'s, V> {
    /// The kernel's individual values in its own order and its amounts at the start.
    Values {
        values: &'s [V],
        initial: &'s [Option<V>],
    },
    /// The plan's seeded leaves.
    Leaves(&'s Leaves<V>),
}

impl Kernel {
    fn of(model: &ExecutableModelPlan) -> std::result::Result<Self, ProgramRefusal> {
        let kernel = match &model.kernel {
            CompiledComponent::OneCompartmentLinear(_) => Self::OneCompartment,
            CompiledComponent::MammillaryLinear(_) => Self::Mammillary,
            CompiledComponent::OneCompartmentMichaelisMenten(_) => Self::MichaelisMenten,
            CompiledComponent::OneCompartmentZeroOrderElimination(_) => Self::ZeroOrderElimination,
            CompiledComponent::MatrixExponential(_) => Self::MatrixExponential,
            other => return Err(ProgramRefusal::Kernel(other.kind_name())),
        };
        if crate::subject_unit::of(model).is_some() {
            return Err(ProgramRefusal::Plan(
                "each subject is a group whose members are scored one by one".into(),
            ));
        }
        // Every program, compiled step and device batch asks here first. A program runs the
        // subject's recorded stream, which holds no generated event (issue #332).
        if !model.model_events.is_empty() {
            return Err(ProgramRefusal::Plan(
                "the plan's model event rules generate events the recorded stream does not hold"
                    .into(),
            ));
        }
        Ok(kernel)
    }

    /// Whether a pass seeds this kernel from the plan's leaves.
    fn takes_leaves(self) -> bool {
        self == Self::MatrixExponential
    }

    /// Whether the kernel's lane loop executes `subject`'s stream under `model`.
    fn executes(self, model: &ExecutableModelPlan, subject: &SubjectEvents) -> bool {
        match self {
            Self::OneCompartment => one_compartment_lane_eligible(model, subject),
            Self::Mammillary => mammillary_lane_eligible(model, subject),
            Self::MichaelisMenten | Self::ZeroOrderElimination => {
                bolus_only_lane_eligible(model, subject)
            }
            Self::MatrixExponential => matrix_exponential_lane_eligible(model, subject),
        }
    }

    /// The kernel's individual values at `eta` in its own order: seeded in the joint
    /// `[fixed_log; eta]` coordinate where `differentiated`, values alone otherwise.
    fn values(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
        differentiated: bool,
    ) -> Result<Vec<ForwardValue>> {
        match (self, differentiated) {
            (Self::OneCompartment, _) => {
                let values = if differentiated {
                    model.differentiated_individual_values(eta)?
                } else {
                    model.individual_values(eta)?
                };
                Ok([values.clearance, values.volume]
                    .into_iter()
                    .chain(values.absorption_rate)
                    .collect())
            }
            (Self::Mammillary, true) => model.differentiated_mammillary_values(eta),
            (Self::Mammillary, false) => model.mammillary_values(eta),
            (Self::MichaelisMenten, true) => model.differentiated_michaelis_menten_values(eta),
            (Self::MichaelisMenten, false) => model.michaelis_menten_values(eta),
            (Self::ZeroOrderElimination, true) => {
                model.differentiated_zero_order_elimination_values(eta)
            }
            (Self::ZeroOrderElimination, false) => model.zero_order_elimination_values(eta),
            (Self::MatrixExponential, _) => Err(leaves_not_values()),
        }
    }

    /// The kernel's individual values at `eta` seeded to second order in `eta` alone.
    fn eta_second_order_values(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<Vec<SecondOrderDual>> {
        match self {
            Self::OneCompartment => {
                let values = model.second_order_individual_values(eta)?;
                Ok([values.clearance, values.volume]
                    .into_iter()
                    .chain(values.absorption_rate)
                    .collect())
            }
            Self::Mammillary => model.second_order_mammillary_values(eta),
            Self::MichaelisMenten => model.second_order_michaelis_menten_values(eta),
            Self::ZeroOrderElimination => model.second_order_zero_order_elimination_values(eta),
            Self::MatrixExponential => Err(leaves_not_values()),
        }
    }

    /// The kernel's individual values at `eta` seeded to second order in the joint
    /// `[fixed_log; eta]` coordinate.
    fn joint_second_order_values(
        self,
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Result<Vec<SecondOrderDual>> {
        match self {
            Self::OneCompartment => {
                let values = model.joint_second_order_individual_values(eta)?;
                Ok([values.clearance, values.volume]
                    .into_iter()
                    .chain(values.absorption_rate)
                    .collect())
            }
            Self::Mammillary => model.joint_second_order_mammillary_values(eta),
            Self::MichaelisMenten => model.joint_second_order_michaelis_menten_values(eta),
            Self::ZeroOrderElimination => {
                model.joint_second_order_zero_order_elimination_values(eta)
            }
            Self::MatrixExponential => Err(leaves_not_values()),
        }
    }

    /// The kernel over `columns`' one subject on the carrier `C`, from the seeds the per-subject
    /// pass takes: `read` sees each observation-class record's read-out in step order. `false`
    /// where the kernel has no lane seed or a lane faulted, which the per-subject pass computes
    /// or reports as its error.
    #[allow(clippy::too_many_arguments)]
    fn run<V: Clone, C: ProgramCarrier>(
        self,
        columns: &StreamColumns,
        model: &ExecutableModelPlan,
        seeds: Seeds<'_, V>,
        lower: impl Fn(&V) -> C,
        steps: Option<&CompiledSteps<'_>>,
        mut read: impl FnMut(&C),
    ) -> bool {
        let read = |_: &[usize], _, read_out: &C| read(read_out);
        let (values, initial) = match seeds {
            Seeds::Values { values, initial } => (values, initial),
            Seeds::Leaves((fixed, random)) => {
                let lowered = |leaves: &BTreeMap<SemanticId, V>| -> BTreeMap<SemanticId, C> {
                    leaves
                        .iter()
                        .map(|(id, value)| (id.clone(), lower(value)))
                        .collect()
                };
                return self.takes_leaves()
                    && crate::matrix_exponential::lane_seed(
                        model,
                        &lowered(fixed),
                        &lowered(random),
                        &columns.endpoints,
                    )
                    .is_some_and(|kernel| !lane_pass(columns, &[0], kernel, read).0);
            }
        };
        let lowered = || values.iter().map(&lower).collect::<Vec<C>>();
        let amounts: Vec<Option<C>> = initial
            .iter()
            .map(|amount| amount.as_ref().map(&lower))
            .collect();
        match self {
            Self::OneCompartment => {
                let mut values = values.iter().map(&lower);
                let (Some(clearance), Some(volume)) = (values.next(), values.next()) else {
                    return false;
                };
                let dimension = mantra_model::DualNumber::dimension(&clearance);
                let seeds = LaneSeeds::new((clearance, volume, values.next()), &amounts);
                let rates = OneCompartmentRates::new((
                    seeds.clearance,
                    seeds.volume,
                    seeds.absorption_rate,
                ));
                let kernel = OneCompartmentLanes {
                    rates: &rates,
                    amounts: Amounts {
                        central: seeds.central,
                        gut: seeds.gut,
                        infusion_rate: <C as mantra_model::lanes::JetAlgebra>::constant(
                            0.0, dimension,
                        ),
                    },
                };
                C::one_compartment(columns, kernel, steps, read)
            }
            Self::Mammillary => {
                let CompiledComponent::MammillaryLinear(kernel) = &model.kernel else {
                    return false;
                };
                crate::mammillary::lane_seed(lowered(), kernel, &amounts)
                    .is_some_and(|kernel| !lane_pass(columns, &[0], kernel, read).0)
            }
            Self::MichaelisMenten | Self::ZeroOrderElimination => {
                crate::bolus_only_lanes::lane_seed(model, lowered(), &amounts)
                    .is_some_and(|kernel| !lane_pass(columns, &[0], kernel, read).0)
            }
            Self::MatrixExponential => false,
        }
    }
}

/// What a second-order program holds of a plan: the per-subject function's composition, made
/// once.
pub struct SecondOrderProgram<'a> {
    model: &'a ExecutableModelPlan,
    kernel: Kernel,
    joint: SecondOrderJoint<'a>,
    width: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
    steps: Option<&'a CompiledSteps<'a>>,
}

/// An observation term with its joint gradient and Hessian, as
/// [`crate::observation_nll_joint_gradient_hessian`] returns them.
pub type GradientHessian = (f64, Vec<f64>, Vec<Vec<f64>>);

impl<'a> SecondOrderProgram<'a> {
    /// The second-order program of `model` at random effects of dimension `q`.
    pub fn new(
        model: &'a ExecutableModelPlan,
        q: usize,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, ProgramRefusal> {
        let kernel = Kernel::of(model)?;
        let joint = SecondOrderJoint::for_passes(model)
            .map_err(|error| ProgramRefusal::Plan(error.to_string()))?;
        if !std::ptr::eq(joint.structural_model(), model) {
            return Err(ProgramRefusal::StructuralSigma);
        }
        refuse_chains_and_lumped_effects(model)?;
        let width = model.fixed_parameter_ids.len() + q;
        Ok(Self {
            model,
            kernel,
            joint,
            width,
            generic_ode_solver,
            steps: None,
        })
    }

    /// The program with its one-compartment steps run through `steps`
    /// ([`compiled`]). Every result is unchanged to the bit; a plan of another kernel is
    /// stepped as before.
    pub fn with_compiled_steps(mut self, steps: &'a CompiledSteps<'a>) -> Self {
        self.steps = Some(steps);
        self
    }

    /// The program of `subject` under this plan.
    pub fn subject(
        &self,
        subject: &SubjectEvents,
    ) -> std::result::Result<SubjectProgram, ProgramRefusal> {
        SubjectProgram::new(self.kernel, self.model, subject)
    }

    /// [`crate::observation_nll_joint_gradient_hessian`] of `subject` at `eta`, bit for bit.
    /// `program` is [`Self::subject`]'s for that subject.
    pub fn observation_nll_joint_gradient_hessian(
        &self,
        program: &mut SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Pass<GradientHessian> {
        // Past the widest fixed-width carrier the pass runs over the dynamic carrier, as the
        // per-subject function does there.
        let computed = with_fixed_second_order_width!(
            self.width,
            Carrier => self.pass::<Carrier>(program, subject, eta),
            otherwise self.pass::<SecondOrderDual>(program, subject, eta)
        );
        match computed {
            Some(result) => Pass {
                result: Ok(result),
                in_program: true,
            },
            None => Pass {
                result: crate::observation_nll_joint_gradient_hessian(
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
    fn pass<C: SecondOrderCarrier + ProgramCarrier>(
        &self,
        program: &mut SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Option<GradientHessian> {
        let model = self.model;
        // The seeds of the kernels' second-order pass under `SecondOrderSeeding::Joint` for a
        // stream with no series-backed covariate.
        if dose_events::styles::joint_second_order(model, eta).is_some() {
            return None;
        }
        let (leaves, values, initial);
        let seeds = if self.kernel.takes_leaves() {
            // `second_order_pass::matrix_exponential`'s under `SecondOrderSeeding::Joint`.
            leaves = crate::ode::seed_joint_second_order(model, eta);
            Seeds::Leaves(&leaves)
        } else {
            values = self.kernel.joint_second_order_values(model, eta).ok()?;
            initial = initial_state::joint_second_order(model, subject, eta).ok()?;
            Seeds::Values {
                values: &values,
                initial: initial.at_start(),
            }
        };
        let SubjectProgram { columns, rows, .. } = program;
        let mut score = self.joint.begin(eta);
        // The read-out's Hessian rows, as the composition reads a row's.
        let mut hessian = vec![vec![0.0; self.width]; self.width];
        let mut next = 0;
        let mut failed = false;
        let completed = self.kernel.run(
            columns,
            model,
            seeds,
            |value: &SecondOrderDual| C::lower(value.clone()),
            self.steps,
            |read_out: &C| {
                let row = &mut rows[next];
                next += 1;
                row.prediction = mantra_model::DualNumber::value(read_out);
                for (index, entries) in hessian.iter_mut().enumerate() {
                    entries.copy_from_slice(read_out.hessian_row(index));
                }
                failed = failed
                    || score
                        .add(
                            row,
                            read_out.gradient_entries(),
                            &hessian,
                            read_out.binary_units(),
                        )
                        .is_err();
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

/// The plans whose likelihood is not a sum over one subject's records at one latent vector.
fn refuse_chains_and_lumped_effects(
    model: &ExecutableModelPlan,
) -> std::result::Result<(), ProgramRefusal> {
    if hidden_markov::has_units(model)
        || model
            .endpoints
            .iter()
            .any(|endpoint| hidden_markov::is_subject_scored(&endpoint.residual))
    {
        return Err(ProgramRefusal::HiddenChain);
    }
    if !model.iov_lumped.is_empty() {
        return Err(ProgramRefusal::Plan(
            "the plan declares lumped occasion effects".into(),
        ));
    }
    Ok(())
}

/// [`crate::simulate_subject_with_sensitivities`], bit for bit and error for error, through the
/// subject's program where the plan and subject have one and through that function otherwise
/// (issue #425): the joint first-order pass an expected-information metric reads once per
/// subject. The plan is the one the per-subject function takes.
pub fn simulate_subject_with_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<crate::PredictionSensitivity>> {
    sensitivities_pass(model, subject, eta, generic_ode_solver).result
}

/// [`simulate_subject_with_sensitivities`] with whether the program computed it.
pub fn sensitivities_pass(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Pass<Vec<crate::PredictionSensitivity>> {
    let computed = first_order_sensitivities_program(model, subject)
        .ok()
        .and_then(|(kernel, mut program)| {
            let width = model.fixed_parameter_ids.len() + eta.len();
            with_fixed_first_order_width!(
                width,
                Carrier => first_order_sensitivities::<Carrier>(kernel, &mut program, model, subject, eta),
                otherwise first_order_sensitivities::<mantra_model::ForwardValue>(
                    kernel, &mut program, model, subject, eta
                )
            )
        });
    match computed {
        Some(sensitivities) => Pass {
            result: Ok(sensitivities),
            in_program: true,
        },
        None => Pass {
            result: crate::simulate_subject_with_sensitivities(
                model,
                subject,
                eta,
                generic_ode_solver,
            ),
            in_program: false,
        },
    }
}

/// The program [`simulate_subject_with_sensitivities`] runs, or why there is none.
fn first_order_sensitivities_program(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> std::result::Result<(Kernel, SubjectProgram), ProgramRefusal> {
    const WHO: &str = "simulate_subject_with_sensitivities";
    let kernel = Kernel::of(model)?;
    crate::reject_occasion_level_random_effects(model, WHO)
        .and_then(|()| crate::reject_group_level_random_effects(model, WHO))
        .and_then(|()| crate::reject_non_subject_residual_effect_bindings(model, WHO))
        .map_err(|error| ProgramRefusal::Plan(error.to_string()))?;
    refuse_chains_and_lumped_effects(model)?;
    Ok((kernel, SubjectProgram::new(kernel, model, subject)?))
}

/// One joint first-order pass over the carrier `C`, or `None` where the program does not
/// complete it: the seeds of `FirstOrderProgram`'s pass, each read-out's derivatives split at
/// the fixed coordinates as the per-subject function splits them.
fn first_order_sensitivities<C: FirstOrderCarrier + AsDerivatives + ProgramCarrier>(
    kernel: Kernel,
    program: &mut SubjectProgram,
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Option<Vec<crate::PredictionSensitivity>> {
    if dose_events::styles::first_order(model, eta).is_some() {
        return None;
    }
    let (leaves, values, initial);
    let seeds = if kernel.takes_leaves() {
        leaves = crate::ode::seed_fixed_and_random(model, eta);
        Seeds::Leaves(&leaves)
    } else {
        values = kernel.values(model, eta, true).ok()?;
        initial = initial_state::first_order(model, subject, eta).ok()?;
        Seeds::Values {
            values: &values,
            initial: initial.at_start(),
        }
    };
    let p = model.fixed_parameter_ids.len();
    let SubjectProgram { columns, rows, .. } = program;
    let mut out = Vec::with_capacity(rows.len());
    let mut next = 0;
    let completed = kernel.run(columns, model, seeds, C::lower, None, |read_out: &C| {
        let mut prediction = rows[next].clone();
        next += 1;
        prediction.prediction = mantra_model::DualNumber::value(read_out);
        let derivatives = read_out.derivatives();
        out.push(crate::PredictionSensitivity {
            prediction,
            fixed_log_derivatives: derivatives[..p].to_vec(),
            eta_derivatives: derivatives[p..].to_vec(),
        });
    });
    (completed && next == rows.len()).then_some(out)
}

/// One subject's second-order eta sensitivities at many latent vectors under one plan (issue
/// #425): what a conditional-mode search reads at each of its iterates.
/// [`Self::at`] is [`crate::simulate_subject_with_second_order_sensitivities`], bit for bit,
/// through the subject's program where the plan and subject have one and through that function
/// otherwise. The plan is the one the per-subject function takes: bound to the subject's
/// covariates.
pub struct SubjectModeSensitivities<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    generic_ode_solver: GenericOdeSolverPolicy,
    program: Option<(Kernel, SubjectProgram)>,
    in_program: u64,
}

impl<'a> SubjectModeSensitivities<'a> {
    pub fn new(
        model: &'a ExecutableModelPlan,
        subject: &'a SubjectEvents,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Self {
        let program = Self::program(model, subject).ok();
        Self {
            model,
            subject,
            generic_ode_solver,
            program,
            in_program: 0,
        }
    }

    fn program(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
    ) -> std::result::Result<(Kernel, SubjectProgram), ProgramRefusal> {
        const WHO: &str = "simulate_subject_with_second_order_sensitivities";
        let kernel = Kernel::of(model)?;
        crate::reject_occasion_level_random_effects(model, WHO)
            .and_then(|()| crate::reject_group_level_random_effects(model, WHO))
            .and_then(|()| crate::reject_non_subject_residual_effect_bindings(model, WHO))
            .map_err(|error| ProgramRefusal::Plan(error.to_string()))?;
        if !model.held_zero_omega_indices().is_empty() {
            return Err(ProgramRefusal::Plan(
                "the plan holds a random effect at zero variance".into(),
            ));
        }
        refuse_chains_and_lumped_effects(model)?;
        // Bound to the subject's covariates, as a value program's subject is.
        let bound = crate::covariates::bind_subject_covariates(model, subject)
            .map_err(|error| ProgramRefusal::Records(error.to_string()))?
            .map(std::sync::Arc::new);
        let mut program = SubjectProgram::new(kernel, bound.as_deref().unwrap_or(model), subject)?;
        program.bound = bound;
        Ok((kernel, program))
    }

    /// Whether the subject's passes run in a program.
    pub fn in_program(&self) -> bool {
        self.program.is_some()
    }

    /// How many passes the program computed.
    pub fn passes_in_program(&self) -> u64 {
        self.in_program
    }

    /// [`crate::simulate_subject_with_second_order_sensitivities`] at `eta`.
    pub fn at(&mut self, eta: &[f64]) -> Result<Vec<crate::PredictionSecondOrderSensitivity>> {
        let (model, subject) = (self.model, self.subject);
        let computed = self.program.as_mut().and_then(|(kernel, program)| {
            with_fixed_second_order_width!(
                eta.len(),
                Carrier => Self::pass::<Carrier>(*kernel, program, model, subject, eta),
                otherwise Self::pass::<SecondOrderDual>(*kernel, program, model, subject, eta)
            )
        });
        match computed {
            Some(sensitivities) => {
                self.in_program += 1;
                Ok(sensitivities)
            }
            None => crate::simulate_subject_with_second_order_sensitivities(
                self.model,
                self.subject,
                eta,
                self.generic_ode_solver,
            ),
        }
    }

    /// One pass over the carrier `C`, or `None` where the program does not complete it.
    fn pass<C: SecondOrderCarrier + ProgramCarrier>(
        kernel: Kernel,
        program: &mut SubjectProgram,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Option<Vec<crate::PredictionSecondOrderSensitivity>> {
        // The seeds of the kernels' second-order pass under `SecondOrderSeeding::Eta` for a
        // stream with no dose resolved at execution.
        if dose_events::styles::second_order(model, eta).is_some() {
            return None;
        }
        let q = eta.len();
        let SubjectProgram { columns, rows, .. } = program;
        let mut out = Vec::with_capacity(rows.len());
        let mut next = 0;
        let read = |read_out: &C| {
            let mut prediction = rows[next].clone();
            next += 1;
            prediction.prediction = mantra_model::DualNumber::value(read_out);
            out.push(crate::PredictionSecondOrderSensitivity {
                prediction,
                eta_gradient: read_out.gradient_entries().to_vec(),
                eta_hessian: (0..q)
                    .map(|index| read_out.hessian_row(index).to_vec())
                    .collect(),
            });
        };
        let lower = |value: &SecondOrderDual| C::lower(value.clone());
        let completed = if kernel.takes_leaves() {
            let leaves = crate::ode::seed_eta_second_order(model, eta);
            kernel.run(columns, model, Seeds::Leaves(&leaves), lower, None, read)
        } else {
            // Issue #434: the individual values from slots on the pass's own carrier, the
            // expressions walked on the dynamic one only where they do not lower; the same
            // entries either way.
            let seed = |value: f64, index: usize| {
                let mut seed = <C as mantra_model::DualNumber>::constant(value, q);
                seed.gradient_entries_mut()[index] = 1.0;
                seed
            };
            let on_slots = model.eta_second_order_kernel_values(eta, seed).ok()?;
            let initial = initial_state::second_order(model, subject, eta).ok()?;
            match on_slots {
                Some(values) => {
                    let initial: Vec<Option<C>> = initial
                        .at_start()
                        .iter()
                        .map(|amount| amount.as_ref().map(lower))
                        .collect();
                    let seeds = Seeds::Values {
                        values: &values,
                        initial: &initial,
                    };
                    kernel.run(columns, model, seeds, C::clone, None, read)
                }
                None => {
                    let values = kernel.eta_second_order_values(model, eta).ok()?;
                    let seeds = Seeds::Values {
                        values: &values,
                        initial: initial.at_start(),
                    };
                    kernel.run(columns, model, seeds, lower, None, read)
                }
            }
        };
        (completed && next == rows.len()).then_some(out)
    }
}

/// What a value program holds of a plan: [`crate::observation_nll_at_eta`] and
/// [`crate::simulate_subject`] with the subject's covariates bound once and no row rebuilt.
pub struct ValueProgram<'a> {
    model: &'a ExecutableModelPlan,
    kernel: Kernel,
    generic_ode_solver: GenericOdeSolverPolicy,
    steps: Option<&'a CompiledSteps<'a>>,
}

impl<'a> ValueProgram<'a> {
    /// The value program of `model`.
    pub fn new(
        model: &'a ExecutableModelPlan,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, ProgramRefusal> {
        const WHO: &str = "conditional_nll";
        let kernel = Kernel::of(model)?;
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
            kernel,
            generic_ode_solver,
            steps: None,
        })
    }

    /// The program with its one-compartment steps run through `steps`
    /// ([`compiled`]). Every result is unchanged to the bit; a plan of another kernel is
    /// stepped as before.
    pub fn with_compiled_steps(mut self, steps: &'a CompiledSteps<'a>) -> Self {
        self.steps = Some(steps);
        self
    }

    /// The program of `subject` under this plan, its covariates bound.
    pub fn subject(
        &self,
        subject: &SubjectEvents,
    ) -> std::result::Result<SubjectProgram, ProgramRefusal> {
        let bound = crate::covariates::bind_subject_covariates(self.model, subject)
            .map_err(|error| ProgramRefusal::Records(error.to_string()))?
            .map(std::sync::Arc::new);
        let mut program =
            SubjectProgram::new(self.kernel, bound.as_deref().unwrap_or(self.model), subject)?;
        program.bound = bound;
        Ok(program)
    }

    /// The program of `subject` under this plan where the plan is already bound to the
    /// subject's covariates, as the per-subject function takes it: nothing is bound again.
    pub fn subject_of_bound_plan(
        &self,
        subject: &SubjectEvents,
    ) -> std::result::Result<SubjectProgram, ProgramRefusal> {
        SubjectProgram::new(self.kernel, self.model, subject)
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

    /// The predictions [`crate::simulate_subject_predictions`] returns for `subject` at `eta`, bit
    /// for bit, or `None` where the program does not complete and that function is the caller's to
    /// run. `program` is one of `subject`'s that nothing has run, read and left as it is: passes on
    /// several threads share it.
    pub(crate) fn predictions(
        &self,
        program: &SubjectProgram,
        subject: &SubjectEvents,
        eta: &[f64],
    ) -> Option<Vec<Prediction>> {
        let mut program = program.clone();
        self.predict(&mut program, subject, eta)?;
        Some(program.rows)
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
        type Value = mantra_model::FirstOrderFixed<0>;
        let lower = <Value as FirstOrderCarrier>::lower;
        let (leaves, values, initial, on_slots, initial_on_slots);
        let seeds = if self.kernel.takes_leaves() {
            // `MatrixExponentialDispatch::simulate_subject` seeds every leaf's derivative and
            // returns the predictions alone; a carrier's value does not read its derivatives,
            // so the leaves' values alone give the same predictions.
            let (fixed, random) = crate::ode::seed_fixed_and_random(model, eta);
            let value_of = |leaves: BTreeMap<SemanticId, ForwardValue>| {
                leaves
                    .into_iter()
                    .map(|(id, leaf)| {
                        let value = ForwardValue {
                            value: leaf.value,
                            derivatives: Vec::new(),
                        };
                        (id, value)
                    })
                    .collect()
            };
            leaves = (value_of(fixed), value_of(random));
            Seeds::Leaves(&leaves)
        } else {
            initial = initial_state::value_style(model, subject, eta).ok()?;
            // Issue #434: the individual values from slots on the pass's own carrier, the
            // expressions walked only where they do not lower; the same values either way.
            on_slots = model.value_kernel_values::<Value>(eta).ok()?;
            if let Some(slots) = &on_slots {
                initial_on_slots = initial
                    .at_start()
                    .iter()
                    .map(|amount| amount.as_ref().map(lower))
                    .collect::<Vec<Option<Value>>>();
                let mut next = 0;
                return self
                    .kernel
                    .run(
                        columns,
                        model,
                        Seeds::Values {
                            values: slots,
                            initial: &initial_on_slots,
                        },
                        Value::clone,
                        self.steps,
                        |read_out: &Value| {
                            rows[next].prediction = mantra_model::DualNumber::value(read_out);
                            next += 1;
                        },
                    )
                    .then_some(());
            }
            values = self.kernel.values(model, eta, false).ok()?;
            if values
                .iter()
                .any(|value| mantra_model::DualNumber::dimension(value) != 0)
            {
                // Decision seeds: a value pass that carries derivatives.
                return None;
            }
            Seeds::Values {
                values: &values,
                initial: initial.at_start(),
            }
        };
        let mut next = 0;
        self.kernel
            .run(
                columns,
                model,
                seeds,
                lower,
                self.steps,
                |read_out: &Value| {
                    rows[next].prediction = mantra_model::DualNumber::value(read_out);
                    next += 1;
                },
            )
            .then_some(())
    }
}

/// What a value pass ([`ValueProgram::predictions`]) seeds `model`'s kernel with for `subject` at
/// `eta`, as the stepped kernel a whole-item batch starts an item from and records (issue #480):
/// the same values, the same amounts and the same seeding function. `None` where that pass does
/// not complete, which the per-subject function computes or reports as its error, and for a
/// kernel seeded from the plan's leaves.
pub(crate) fn stepped_seed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Option<Box<dyn stepped::Stepped>> {
    use stepped::{Seeded, Value};
    let kernel = Kernel::of(model).ok()?;
    if dose_events::styles::value_style(model, eta).is_some() {
        return None;
    }
    let lower = <Value as FirstOrderCarrier>::lower;
    if kernel.takes_leaves() {
        // As `ValueProgram::predict` seeds the kernel: the leaves' values alone.
        let (fixed, random) = crate::ode::seed_fixed_and_random(model, eta);
        let value_of = |leaves: BTreeMap<SemanticId, ForwardValue>| {
            leaves
                .into_iter()
                .map(|(id, leaf)| {
                    (
                        id,
                        <Value as mantra_model::DualNumber>::constant(leaf.value, 0),
                    )
                })
                .collect::<BTreeMap<SemanticId, Value>>()
        };
        let endpoints: Vec<SemanticId> = model
            .endpoints
            .iter()
            .map(|endpoint| endpoint.id.clone())
            .collect();
        let mut seed = crate::matrix_exponential::lane_seed(
            model,
            &value_of(fixed),
            &value_of(random),
            &endpoints,
        )?;
        // A record's endpoint is the plan's here, with no place for a record that names none.
        seed.read[0].remove(0);
        let mut seeded = Seeded::new(seed, |seed| {
            [
                seed.inflows.get(seed.intravenous),
                seed.inflows.get(seed.extravascular),
            ]
        });
        // The approximant's scaling power and its solve's pivot rows are its numbers'.
        seeded.one_path = true;
        return Some(Box::new(seeded));
    }
    let initial = initial_state::value_style(model, subject, eta).ok()?;
    let values: Vec<Value> = match model.value_kernel_values::<Value>(eta).ok()? {
        Some(slots) => slots,
        None => {
            let values = kernel.values(model, eta, false).ok()?;
            if values
                .iter()
                .any(|value| mantra_model::DualNumber::dimension(value) != 0)
            {
                return None;
            }
            values.iter().map(lower).collect()
        }
    };
    let amounts: Vec<Option<Value>> = initial
        .at_start()
        .iter()
        .map(|amount| amount.as_ref().map(lower))
        .collect();
    Some(match kernel {
        Kernel::OneCompartment => {
            let mut values = values.into_iter();
            let (clearance, volume) = (values.next()?, values.next()?);
            let seeds = LaneSeeds::new((clearance, volume, values.next()), &amounts);
            Box::new(stepped::OneCompartment::seeded(
                (seeds.clearance, seeds.volume, seeds.absorption_rate),
                [seeds.central, seeds.gut],
            ))
        }
        Kernel::Mammillary => {
            let CompiledComponent::MammillaryLinear(compiled) = &model.kernel else {
                return None;
            };
            let seed = crate::mammillary::lane_seed(values, compiled, &amounts)?;
            Box::new(Seeded::new(seed, |seed| [Some(&seed.infusion_rate), None]))
        }
        Kernel::MichaelisMenten | Kernel::ZeroOrderElimination => {
            let seed = crate::bolus_only_lanes::lane_seed(model, values, &amounts)?;
            Box::new(Seeded::new(seed, |_| [None, None]))
        }
        Kernel::MatrixExponential => return None,
    })
}

/// Whether [`stepped_seed`] has a seed for a plan of `model`'s kernel.
pub(crate) fn has_stepped_seed(model: &ExecutableModelPlan) -> bool {
    Kernel::of(model).is_ok()
}

/// One subject's observation term at many latent vectors under one plan: what a method that
/// draws or tabulates latent vectors (an importance sample, a quadrature grid) evaluates.
/// [`Self::observation_nll`] is [`crate::observation_nll_at_eta`], bit for bit, through the
/// subject's program where the plan and subject have one and through that function otherwise.
pub struct SubjectValue<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    generic_ode_solver: GenericOdeSolverPolicy,
    program: Option<(ValueProgram<'a>, SubjectProgram)>,
}

impl<'a> SubjectValue<'a> {
    pub fn new(
        model: &'a ExecutableModelPlan,
        subject: &'a SubjectEvents,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Self {
        let program = ValueProgram::new(model, generic_ode_solver)
            .ok()
            .and_then(|program| {
                let subject = program.subject(subject).ok()?;
                Some((program, subject))
            });
        Self {
            model,
            subject,
            generic_ode_solver,
            program,
        }
    }

    /// [`Self::new`] for a `model` already bound to `subject`'s covariates (a caller that holds
    /// each subject's bound plan, as the conditional sampler does): the plan is not bound, and
    /// so not copied, again.
    pub fn of_bound_plan(
        model: &'a ExecutableModelPlan,
        subject: &'a SubjectEvents,
        generic_ode_solver: GenericOdeSolverPolicy,
    ) -> Self {
        let program = ValueProgram::new(model, generic_ode_solver)
            .ok()
            .and_then(|program| {
                let subject = program.subject_of_bound_plan(subject).ok()?;
                Some((program, subject))
            });
        Self {
            model,
            subject,
            generic_ode_solver,
            program,
        }
    }

    /// Whether the subject's evaluations run in a program.
    pub fn in_program(&self) -> bool {
        self.program.is_some()
    }

    /// [`crate::observation_nll_at_eta`] at `eta`.
    pub fn observation_nll(&mut self, eta: &[f64]) -> Result<f64> {
        match &mut self.program {
            Some((program, subject)) => program.observation_nll(subject, self.subject, eta).result,
            None => crate::observation_nll_at_eta(
                self.model,
                self.subject,
                eta,
                self.generic_ode_solver,
            ),
        }
    }
}

/// A first-order carrier's derivative entries in place.
pub(crate) trait AsDerivatives {
    fn derivatives(&self) -> &[f64];
}

impl AsDerivatives for mantra_model::ForwardValue {
    fn derivatives(&self) -> &[f64] {
        &self.derivatives
    }
}

/// A carrier a program's kernel pass runs over: how its one-compartment pass is stepped.
pub(crate) trait ProgramCarrier: mantra_model::DualNumber {
    /// The one-compartment lane pass of `kernel` over `columns`' one subject; `false` where a
    /// lane faulted. A fixed-width carrier runs its steps through `steps` where given; a heap
    /// carrier has no recorded step and runs the kernel's own.
    fn one_compartment<'a>(
        columns: &StreamColumns,
        kernel: OneCompartmentLanes<'a, Self>,
        steps: Option<&'a CompiledSteps<'a>>,
        read: impl FnMut(&[usize], bool, &Self),
    ) -> bool;
}

macro_rules! fixed_program_carrier {
    ($carrier:ident) => {
        impl<const N: usize> ProgramCarrier for mantra_model::$carrier<N> {
            fn one_compartment<'a>(
                columns: &StreamColumns,
                kernel: OneCompartmentLanes<'a, Self>,
                steps: Option<&'a CompiledSteps<'a>>,
                read: impl FnMut(&[usize], bool, &Self),
            ) -> bool {
                match steps {
                    Some(steps) => {
                        let kernel = CompiledOneCompartment::new(kernel, steps);
                        !lane_pass(columns, &[0], kernel, read).0
                    }
                    None => !lane_pass(columns, &[0], kernel, read).0,
                }
            }
        }
    };
}

fixed_program_carrier!(FirstOrderFixed);
fixed_program_carrier!(SecondOrderFixed);

macro_rules! heap_program_carrier {
    ($carrier:ty) => {
        impl ProgramCarrier for $carrier {
            fn one_compartment<'a>(
                columns: &StreamColumns,
                kernel: OneCompartmentLanes<'a, Self>,
                _: Option<&'a CompiledSteps<'a>>,
                read: impl FnMut(&[usize], bool, &Self),
            ) -> bool {
                !lane_pass(columns, &[0], kernel, read).0
            }
        }
    };
}

heap_program_carrier!(mantra_model::ForwardValue);
heap_program_carrier!(SecondOrderDual);

impl<const N: usize> AsDerivatives for mantra_model::FirstOrderFixed<N> {
    fn derivatives(&self) -> &[f64] {
        &self.derivatives
    }
}

/// The error of asking a leaf-seeded kernel for individual values: no pass does.
fn leaves_not_values() -> mantra_types::MantraError {
    mantra_types::MantraError::Unsupported(
        "the matrix-exponential kernel is seeded from the plan's leaves".into(),
    )
}
