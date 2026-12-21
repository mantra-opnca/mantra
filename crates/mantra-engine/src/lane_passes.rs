//! Kernel passes over several subjects at once (issue #17).
//!
//! A population-level operation that needs one pass per subject at known random effects asks for
//! all of them here, and gets, for every subject, exactly what the per-subject function returns.
//! How they are computed is this module's business: subjects whose lowered streams have the same
//! number of records, under a kernel with a lane form, go through one lane pass
//! (`one_compartment_lanes`); every other subject goes through the per-subject function. That
//! makes this the one place a wider lane, another kernel's lane form, or a device backend is
//! added.
//!
//! Lanes are an execution choice. They change no result, and whether they are used is the
//! caller's runtime policy, never part of a model.

use crate::bolus_only_lanes::{self, bolus_only_lane_eligible};
use crate::first_order_lanes::{self, FirstOrderRow};
use crate::lane_seats::{LaneSeat, SeatPass};
use crate::mammillary_lanes::{self, mammillary_lane_eligible};
use crate::matrix_exponential_lanes::{self, matrix_exponential_lane_eligible};
use crate::one_compartment_lanes::{self, one_compartment_lane_eligible};
use crate::prepared::{self, StreamColumns};
use crate::second_order_pass::lanes::{
    bolus_only_in_lanes, mammillary_in_lanes, matrix_exponential_in_lanes, one_compartment_in_lanes,
};
use crate::second_order_pass::SecondOrderSeeding;
use crate::{
    reject_group_level_random_effects, reject_non_subject_residual_effect_bindings,
    reject_occasion_level_random_effects,
    simulate_subject_with_joint_derivatives_through_order_directed,
    simulate_subject_with_joint_second_order_sensitivities, ConditionalJoint, FirstOrderFrame,
    JointFirstOrderRow, PredictionJointHigherOrderSensitivity,
    PredictionJointSecondOrderSensitivity,
};
use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy, HigherOrderDual,
    RuntimePolicy,
};
use mantra_types::{MantraError, Result};
use std::collections::BTreeMap;

/// The lane counts a lane pass is instantiated for.
pub const LANE_COUNTS: [usize; 3] = [2, 4, 8];

/// The kernels with a lane form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LaneForm {
    OneCompartment,
    Mammillary,
    /// Michaelis-Menten and zero-order elimination: one amount, dosed by bolus only.
    BolusOnly,
    /// A linear compartmental system stepped by the exponential of its generator.
    MatrixExponential,
}

/// How a kernel stands with lane passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LaneReadiness {
    /// Its state is stepped record by record: it runs on the shared lane loop.
    Stepped,
    /// Each read-out sums the responses of a dose history. A lane form needs a history per lane
    /// and series whose length each lane decides; none is built.
    History,
    /// An adaptive integrator (stage 5 of issue #17): no record-by-record lane form. Under
    /// `tsit45_jet` or `vern7_jet` the second-order passes at one subject's points are stepped
    /// as lanes of the explicit pairs' own lane drive instead (issue #437,
    /// `crate::explicit_flat::drive_lanes`), which `joint_gradient_hessians_at` tries before
    /// it reads this table.
    Integrator,
    /// A backend compilation inferred for a kernel whose lane form is another backend's or none
    /// (issue #92's mammillary matrix exponential, issue #139's proved-affine `generic_ode`): its
    /// subjects run the scalar loop, which gives the same result.
    InferredBackend,
}

/// One row of the capability table: a kernel, or the part of a kernel's dosing declarations that
/// shares a loop, and how it stands with lane passes.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct LaneCapability {
    /// The structural component kind.
    pub kernel: &'static str,
    /// Which plans of that kind the row is for.
    pub plans: &'static str,
    pub readiness: LaneReadiness,
    /// The dose records a lane pass of this kernel executes; observation-class records are
    /// executed by every lane pass.
    pub doses_in_lanes: &'static [&'static str],
    /// Whether a closure takes this kernel's second-order passes in lanes (the nodes of one
    /// subject's quadrature grid). Not where the kernel's second-order lane pass was measured
    /// slower than its per-subject pass at every lane count: the pass exists and is timed
    /// ([`joint_second_order_sensitivities`]), and no closure asks for it.
    pub second_order_in_lanes: bool,
    /// Whether this kernel's first-order passes run in lanes where a caller asks for them
    /// ([`observation_nll_joint_gradients`], issue #362).
    pub first_order_in_lanes: bool,
    #[serde(skip)]
    form: Option<LaneForm>,
}

const CENTRAL_DOSES: &[&str] = &[
    "bolus_dose",
    "extravascular_dose",
    "infusion_start",
    "infusion_stop",
];

/// Every statically lowered dose, by either route.
const EVERY_DOSE: &[&str] = &[
    "bolus_dose",
    "extravascular_dose",
    "infusion_start",
    "infusion_stop",
    "extravascular_infusion_start",
    "extravascular_infusion_stop",
];

/// The capability table: every kernel a plan can compile to. A plan's row is
/// [`lane_capability`]'s, and whether its kernel has a lane form is read from the row, so the
/// table and the dispatch cannot disagree. The integrated `generic_ode`'s row has no such form;
/// its explicit pairs' lane drive (issue #437) is a loop of its own, named under
/// [`LaneReadiness::Integrator`].
pub static LANE_CAPABILITIES: [LaneCapability; 10] = [
    LaneCapability {
        kernel: "one_compartment_linear",
        plans: "all",
        readiness: LaneReadiness::Stepped,
        doses_in_lanes: CENTRAL_DOSES,
        second_order_in_lanes: true,
        first_order_in_lanes: true,
        form: Some(LaneForm::OneCompartment),
    },
    LaneCapability {
        kernel: "mammillary_linear",
        plans: "central dosing, depots, and route sets of those",
        readiness: LaneReadiness::Stepped,
        doses_in_lanes: EVERY_DOSE,
        second_order_in_lanes: true,
        first_order_in_lanes: true,
        form: Some(LaneForm::Mammillary),
    },
    LaneCapability {
        kernel: "mammillary_linear",
        plans: "an absorption model",
        readiness: LaneReadiness::History,
        doses_in_lanes: &[],
        second_order_in_lanes: false,
        first_order_in_lanes: false,
        form: None,
    },
    LaneCapability {
        kernel: "mammillary_linear",
        plans:
            "more peripherals than the analytical kernel solves (the matrix-exponential backend)",
        readiness: LaneReadiness::InferredBackend,
        doses_in_lanes: &[],
        second_order_in_lanes: false,
        first_order_in_lanes: false,
        form: None,
    },
    LaneCapability {
        kernel: "one_compartment_michaelis_menten",
        plans: "all",
        readiness: LaneReadiness::Stepped,
        doses_in_lanes: &["bolus_dose"],
        second_order_in_lanes: true,
        first_order_in_lanes: true,
        form: Some(LaneForm::BolusOnly),
    },
    LaneCapability {
        kernel: "one_compartment_zero_order_elimination",
        plans: "all",
        readiness: LaneReadiness::Stepped,
        doses_in_lanes: &["bolus_dose"],
        second_order_in_lanes: true,
        first_order_in_lanes: true,
        form: Some(LaneForm::BolusOnly),
    },
    LaneCapability {
        kernel: "transit_absorption_linear",
        plans: "all",
        readiness: LaneReadiness::History,
        doses_in_lanes: &[],
        second_order_in_lanes: false,
        first_order_in_lanes: false,
        form: None,
    },
    LaneCapability {
        kernel: "matrix_exponential",
        plans: "all",
        readiness: LaneReadiness::Stepped,
        doses_in_lanes: EVERY_DOSE,
        second_order_in_lanes: false,
        first_order_in_lanes: true,
        form: Some(LaneForm::MatrixExponential),
    },
    LaneCapability {
        kernel: "generic_ode",
        plans: "integrated (not proved affine in its state, or kept on the integrator)",
        readiness: LaneReadiness::Integrator,
        doses_in_lanes: &[],
        second_order_in_lanes: false,
        first_order_in_lanes: false,
        form: None,
    },
    LaneCapability {
        kernel: "generic_ode",
        plans: "proved affine in its state (the matrix-exponential backend, issue #139)",
        readiness: LaneReadiness::InferredBackend,
        doses_in_lanes: &[],
        second_order_in_lanes: false,
        first_order_in_lanes: false,
        form: None,
    },
];

/// The row of [`LANE_CAPABILITIES`] `model`'s kernel falls in.
pub fn lane_capability(model: &ExecutableModelPlan) -> &'static LaneCapability {
    let row = match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => 0,
        CompiledComponent::MammillaryLinear(kernel) => {
            if kernel.backend != mantra_model::CompiledMammillaryBackend::AnalyticalSpectral {
                3
            } else if !crate::mammillary::lane_steppable(kernel) {
                2
            } else {
                1
            }
        }
        CompiledComponent::OneCompartmentMichaelisMenten(_) => 4,
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => 5,
        CompiledComponent::TransitAbsorptionLinear(_) => 6,
        CompiledComponent::MatrixExponential(_) => 7,
        CompiledComponent::GenericOde(_) => {
            if model.generic_ode_backend(mantra_model::GenericOdeBackendChoice::Auto)
                == Some(mantra_model::CompiledGenericOdeBackend::MatrixExponential)
            {
                9
            } else {
                8
            }
        }
    };
    &LANE_CAPABILITIES[row]
}

/// The passes a kernel with a lane form takes in lanes, and the ones it does not.
pub const LANE_PASSES: [(&str, &str); 4] = [
    (
        "joint second order",
        "in lanes where the pass is at most nine coordinates wide: the fixed-width carriers have \
         a lane form and no wider one is instantiated",
    ),
    (
        "joint third and fourth order, under any grading, with or without a direction column",
        "in lanes at any width: the fourth-order carrier has a lane form",
    ),
    (
        "joint first order (the observation term's gradient)",
        "in lanes where the pass is at most twelve coordinates wide and a caller asks for it (the \
         posterior sampler's gradient, the quadrature objective's gradient at its nodes): the \
         fixed-width first-order carrier has a lane form and no wider one is instantiated",
    ),
    ("value", "per subject: no caller takes it in lanes"),
];

/// What keeps a pass of a kernel with a lane form on the per-subject function, and why. Every
/// entry is a fall back to the code that ran before, and none is silent: the count of passes
/// computed in lanes is returned.
pub const LANE_FALLBACKS: [(&str, &str); 14] = [
    (
        "the plan reads a series-backed covariate",
        "its parameters change inside the stream, at times that differ by subject",
    ),
    (
        "the plan resolves doses at execution",
        "what a dose becomes depends on the state it meets",
    ),
    (
        "the stream holds a reset or an analysis probe",
        "neither is a column",
    ),
    (
        "a dose is of a route the plan does not declare, or of a kind the kernel has no place for",
        "the per-subject loop reports the error",
    ),
    (
        "the lane meets records out of time order, or a constant rate stopped at more than is \
         running",
        "the per-subject loop reports the error; the lane's numbers are discarded and the \
         subject is run again there",
    ),
    (
        "a subject's mammillary spectral decomposition fails",
        "the per-subject loop reports it where it meets it",
    ),
    (
        "a Michaelis-Menten lane takes the logarithm of a value that is not positive",
        "the per-subject loop reports it; the subject is run again there",
    ),
    (
        "seeding the subject fails, or the plan seeds a dose context",
        "the per-subject pass reports the error, or resolves its doses with the context",
    ),
    (
        "the subject's plan stores a kernel seed another way than the first subject of its lane \
         pass does: a categorical level or a mixture class binds an individual parameter to a \
         literal in one plan and to a fixed effect in the other",
        "the fourth-order carrier stores a literal another way than a seeded parameter, and a \
         lane carrier has one shape for all its lanes",
    ),
    (
        "the plan has occasion-level or group-level random effects, residual effects bound \
         above the subject, or lumped occasion effects",
        "those passes run other loops",
    ),
    (
        "the plan reads a residual parameter structurally (a `sigma` leaf)",
        "its conditional derivative takes its kernel pass on a shadow plan built for the call",
    ),
    (
        "a second-order pass is wider than nine coordinates",
        "no fixed-width carrier is instantiated past nine; the fourth-order carrier has no such \
         limit",
    ),
    (
        "a first-order pass is wider than twelve coordinates",
        "no fixed-width first-order carrier is instantiated past twelve",
    ),
    (
        "the lane count is not 2, 4 or 8, no region over the population is open, or a full lane \
         pass would leave a thread without a task",
        "there are no columns to read, or a thread is worth more than a lane",
    ),
];

/// The lane form of `model`'s kernel, if it has one: the one place a plan is asked.
fn lane_form(model: &ExecutableModelPlan) -> Option<LaneForm> {
    lane_capability(model).form
}

/// The lane form `subject`'s stream can run in under `model`: its kernel's, where that kernel's
/// lane pass can run this stream.
fn lane_form_for(model: &ExecutableModelPlan, subject: &SubjectEvents) -> Option<LaneForm> {
    lane_form(model).filter(|form| match form {
        LaneForm::OneCompartment => one_compartment_lane_eligible(model, subject),
        LaneForm::Mammillary => mammillary_lane_eligible(model, subject),
        LaneForm::BolusOnly => bolus_only_lane_eligible(model, subject),
        LaneForm::MatrixExponential => matrix_exponential_lane_eligible(model, subject),
    })
}

/// One subject's pass in a batch: the plan with that subject's covariates bound, the subject, and
/// the random effects the pass is taken at.
#[derive(Debug, Clone, Copy)]
pub struct SubjectPass<'a> {
    pub model: &'a ExecutableModelPlan,
    pub subject: &'a SubjectEvents,
    pub eta: &'a [f64],
}

/// A batch of passes: each pass's result, in the order asked, and how many of them a lane pass
/// computed. The rest went through the per-subject function, so a caller can report what its
/// request for lanes amounted to.
#[derive(Debug)]
pub struct Batch<T> {
    pub results: Vec<Result<T>>,
    pub in_lanes: usize,
}

/// What one task of a batch computes.
enum Work {
    /// The passes at these indices in one lane pass, each with its subject's column.
    Lanes(Vec<(usize, usize)>),
    /// The pass at this index through the per-subject function.
    Single(usize),
}

/// Every pass of `passes`, in that order: through `single`, the per-subject function, or, for
/// passes that can share one, through a lane pass of `lanes` lanes run by `group`. Both are told
/// which passes they compute, by index in `passes`.
///
/// A lane pass reads the lowered columns of `subjects`, so it is used only inside a region over
/// `subjects` ([`prepared::region`]) and for a subject that is one of them, under a kernel with a
/// lane form, and where `guarded` says the per-subject function would go on to its kernel pass
/// (a pass it rejects, or sends to another loop, is its to report). Any other pass, and a `lanes`
/// that is not one of [`LANE_COUNTS`], is `single`'s. The tasks run on the enclosing region's
/// threads, and a lane pass carries fewer lanes than asked, down to a pass per subject, where
/// the full count would leave one of them without a task
/// ([`width_that_leaves_no_thread_idle`]); `group` is told the count it runs at.
fn in_batches<Rows: Send>(
    subjects: &[SubjectEvents],
    passes: &[SubjectPass<'_>],
    lanes: usize,
    guarded: impl Fn(usize, &SubjectPass<'_>) -> bool,
    single: impl Fn(usize, &SubjectPass<'_>) -> Result<Rows> + Sync + Send,
    group: impl Fn(usize, &StreamColumns, &[usize], &[LaneSeat<'_>]) -> Vec<SeatPass<Rows>>
        + Sync
        + Send,
) -> Batch<Rows> {
    let columns = LANE_COUNTS
        .contains(&lanes)
        .then(|| prepared::columns_in_force(subjects))
        .flatten();
    let Some(columns) = columns else {
        return Batch {
            results: mantra_exec::map_indexed(mantra_exec::Axis::Subject, passes.len(), |index| {
                single(index, &passes[index])
            }),
            in_lanes: 0,
        };
    };
    let column_of = |subject: &SubjectEvents| {
        let offset =
            (std::ptr::from_ref(subject) as usize).checked_sub(subjects.as_ptr() as usize)?;
        let stride = std::mem::size_of::<SubjectEvents>();
        (offset % stride == 0 && offset / stride < subjects.len()).then_some(offset / stride)
    };

    // Passes that can share a lane pass, by lane form and record count, in the order they were
    // asked for.
    let mut by_length: BTreeMap<(LaneForm, usize), Vec<(usize, usize)>> = BTreeMap::new();
    let mut work = Vec::new();
    for (index, pass) in passes.iter().enumerate() {
        let form = guarded(index, pass)
            .then(|| lane_form_for(pass.model, pass.subject))
            .flatten();
        match form.zip(column_of(pass.subject)) {
            Some((form, column)) => by_length
                .entry((form, columns.rows(column).len()))
                .or_default()
                .push((index, column)),
            None => work.push(Work::Single(index)),
        }
    }
    let sharing: Vec<usize> = by_length.values().map(Vec::len).collect();
    let width = width_that_leaves_no_thread_idle(
        lanes,
        work.len(),
        &sharing,
        mantra_exec::current_threads(),
    );
    for seats in by_length.into_values() {
        if width == 1 {
            work.extend(seats.iter().map(|&(index, _)| Work::Single(index)));
        } else {
            work.extend(seats.chunks(width).map(|seats| Work::Lanes(seats.to_vec())));
        }
    }

    let computed = mantra_exec::map(mantra_exec::Axis::Subject, &work, |work| match work {
        Work::Single(index) => vec![(*index, single(*index, &passes[*index]), false)],
        Work::Lanes(seats) => {
            let indices: Vec<usize> = seats.iter().map(|&(index, _)| index).collect();
            let seated: Vec<LaneSeat<'_>> = seats
                .iter()
                .map(|&(index, column)| LaneSeat {
                    model: passes[index].model,
                    subject: passes[index].subject,
                    eta: passes[index].eta,
                    column,
                })
                .collect();
            indices
                .iter()
                .zip(group(width, &columns, &indices, &seated))
                .map(|(&index, pass)| (index, pass.rows, pass.in_lane))
                .collect()
        }
    });
    let mut results: Vec<Option<Result<Rows>>> = passes.iter().map(|_| None).collect();
    let mut in_lanes = 0;
    for (index, result, in_lane) in computed.into_iter().flatten() {
        results[index] = Some(result);
        in_lanes += usize::from(in_lane);
    }
    Batch {
        results: results
            .into_iter()
            .map(|result| result.expect("every pass is in exactly one task"))
            .collect(),
        in_lanes,
    }
}

/// The lanes a lane pass of a batch carries: the most, up to the `lanes` asked for, that still
/// gives every one of `threads` threads a task, and one (a pass per subject) where no lane count
/// does or no pass can share one. `single` passes are a task each and `sharing` holds how many
/// passes share each record count, which a lane pass of `width` lanes takes `width` at a time.
///
/// A lane group is one task, so on a population small against the thread count lanes would take
/// work off threads that are otherwise idle, and a thread is worth more than a lane.
fn width_that_leaves_no_thread_idle(
    lanes: usize,
    single: usize,
    sharing: &[usize],
    threads: usize,
) -> usize {
    let tasks = |width: usize| {
        single
            + sharing
                .iter()
                .map(|passes| passes.div_ceil(width))
                .sum::<usize>()
    };
    if sharing.is_empty() {
        return 1;
    }
    LANE_COUNTS
        .into_iter()
        .rev()
        .filter(|&width| width <= lanes)
        .find(|&width| tasks(width) >= threads)
        .unwrap_or(1)
}

/// Whether the per-subject functions' shared guards pass `pass` on to a plain kernel pass.
fn reaches_the_kernel_pass(pass: &SubjectPass<'_>, name: &str) -> bool {
    reject_occasion_level_random_effects(pass.model, name).is_ok()
        && reject_group_level_random_effects(pass.model, name).is_ok()
        && reject_non_subject_residual_effect_bindings(pass.model, name).is_ok()
        && pass.model.iov_lumped.is_empty()
}

/// [`simulate_subject_with_joint_second_order_sensitivities`] for every pass of `passes`, in
/// that order and bit for bit, the passes that can share a lane pass of `lanes` lanes run in one.
///
/// `subjects` is the population the passes' subjects belong to; see [`in_batches`] for which
/// passes a lane pass computes.
pub fn joint_second_order_sensitivities(
    subjects: &[SubjectEvents],
    passes: &[SubjectPass<'_>],
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Batch<Vec<PredictionJointSecondOrderSensitivity>> {
    let rows = |pass: SeatPass<Vec<crate::carrier::SecondOrderPrediction>>| SeatPass {
        rows: pass
            .rows
            .map(|rows| rows.into_iter().map(Into::into).collect()),
        in_lane: pass.in_lane,
    };
    in_batches(
        subjects,
        passes,
        lanes,
        |_, pass| {
            reaches_the_kernel_pass(
                pass,
                "simulate_subject_with_joint_second_order_sensitivities",
            )
        },
        |_, pass| {
            simulate_subject_with_joint_second_order_sensitivities(
                pass.model,
                pass.subject,
                pass.eta,
                generic_ode_solver,
            )
        },
        |lanes, columns, _, seats| {
            joint_second_order_in_lanes(lanes, columns, seats)
                .into_iter()
                .map(rows)
                .collect()
        },
    )
}

/// One lane group's joint second-order pass at `lanes` lanes, one of [`LANE_COUNTS`].
fn joint_second_order_in_lanes(
    lanes: usize,
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
) -> Vec<SeatPass<Vec<crate::carrier::SecondOrderPrediction>>> {
    let joint = SecondOrderSeeding::Joint;
    match (lane_form(seats[0].model), lanes) {
        (Some(LaneForm::Mammillary), 2) => mammillary_in_lanes::<2>(columns, seats, joint),
        (Some(LaneForm::Mammillary), 4) => mammillary_in_lanes::<4>(columns, seats, joint),
        (Some(LaneForm::Mammillary), _) => mammillary_in_lanes::<8>(columns, seats, joint),
        (Some(LaneForm::BolusOnly), 2) => bolus_only_in_lanes::<2>(columns, seats, joint),
        (Some(LaneForm::BolusOnly), 4) => bolus_only_in_lanes::<4>(columns, seats, joint),
        (Some(LaneForm::BolusOnly), _) => bolus_only_in_lanes::<8>(columns, seats, joint),
        (Some(LaneForm::MatrixExponential), 2) => {
            matrix_exponential_in_lanes::<2>(columns, seats, joint)
        }
        (Some(LaneForm::MatrixExponential), 4) => {
            matrix_exponential_in_lanes::<4>(columns, seats, joint)
        }
        (Some(LaneForm::MatrixExponential), _) => {
            matrix_exponential_in_lanes::<8>(columns, seats, joint)
        }
        (_, 2) => one_compartment_in_lanes::<2>(columns, seats, joint),
        (_, 4) => one_compartment_in_lanes::<4>(columns, seats, joint),
        (_, _) => one_compartment_in_lanes::<8>(columns, seats, joint),
    }
}

/// A subject's observation term and its joint gradient, as
/// [`crate::observation_nll_joint_gradient`] returns them.
pub type ObservationGradient = (f64, Vec<f64>);

/// [`crate::observation_nll_joint_gradient`] of every pass of `passes`, in that order and bit
/// for bit, the kernel passes that can share a lane pass of `lanes` lanes run in one (issue
/// #362). Each subject's rows are scored in its own task by the source the per-subject function
/// scores with ([`crate::FirstOrderFrame`]).
///
/// `subjects` is the population the passes' subjects belong to; see [`in_batches`] for which
/// passes a lane pass computes. The refusals of the per-subject function are its own: a pass it
/// refuses before its kernel pass goes through it.
pub fn observation_nll_joint_gradients(
    subjects: &[SubjectEvents],
    passes: &[SubjectPass<'_>],
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Batch<ObservationGradient> {
    let frames: Vec<Option<FirstOrderFrame<'_>>> = passes
        .iter()
        .map(|pass| FirstOrderFrame::new(pass.model, pass.eta.len()).ok())
        .collect();
    // The kernel pass of each subject runs on its frame's plan.
    let kernel_passes: Vec<SubjectPass<'_>> = passes
        .iter()
        .zip(&frames)
        .map(|(pass, frame)| SubjectPass {
            model: frame
                .as_ref()
                .map_or(pass.model, FirstOrderFrame::kernel_model),
            ..*pass
        })
        .collect();
    in_batches(
        subjects,
        &kernel_passes,
        lanes,
        |index, pass| {
            frames[index].is_some()
                && reaches_the_kernel_pass(pass, "simulate_subject_with_sensitivities")
                && lane_capability(pass.model).first_order_in_lanes
        },
        |index, _| first_order_single(frames[index].as_ref(), &passes[index], generic_ode_solver),
        |lanes, columns, indices, seats| {
            let group_frames: Vec<&FirstOrderFrame<'_>> = indices
                .iter()
                .map(|&index| {
                    frames[index]
                        .as_ref()
                        .expect("a pass in a lane group has a frame")
                })
                .collect();
            let etas: Vec<&[f64]> = indices.iter().map(|&index| passes[index].eta).collect();
            scored(
                joint_first_order_in_lanes(lanes, columns, seats, generic_ode_solver),
                &group_frames,
                &etas,
                |seat| {
                    let index = indices[seat];
                    first_order_single(frames[index].as_ref(), &passes[index], generic_ode_solver)
                },
            )
        },
    )
}

/// [`crate::observation_nll_joint_gradient`] of `pass` from its frame, made once for the pass:
/// the per-subject function where the frame was refused, which refuses it again.
fn first_order_single(
    frame: Option<&FirstOrderFrame<'_>>,
    pass: &SubjectPass<'_>,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>)> {
    match frame {
        Some(frame) => frame.pass_and_score(pass.subject, pass.eta, generic_ode_solver),
        None => crate::observation_nll_joint_gradient(
            pass.model,
            pass.subject,
            pass.eta,
            generic_ode_solver,
        ),
    }
}

/// A lane group's kernel rows scored by each seat's frame. A seat whose scoring fails at a
/// prediction below `f64`'s range read by a logarithm is `single(seat)`'s, the per-subject
/// function's, which takes it again in log space (issue #357) or refuses it naming the issue.
fn scored(
    passes: Vec<SeatPass<Vec<FirstOrderRow>>>,
    frames: &[&FirstOrderFrame<'_>],
    etas: &[&[f64]],
    single: impl Fn(usize) -> Result<(f64, Vec<f64>)>,
) -> Vec<SeatPass<(f64, Vec<f64>)>> {
    passes
        .into_iter()
        .zip(frames.iter().zip(etas))
        .enumerate()
        .map(|(seat, (pass, (frame, eta)))| SeatPass {
            rows: pass.rows.and_then(|rows| {
                let rows: Vec<JointFirstOrderRow> = rows
                    .into_iter()
                    .map(|(prediction, gradient)| JointFirstOrderRow {
                        prediction,
                        gradient,
                    })
                    .collect();
                frame.score(eta, &rows).or_else(|error| {
                    if crate::log_space::has_underflowed(
                        frame.kernel_model(),
                        rows.iter().map(|row| &row.prediction),
                    ) {
                        single(seat)
                    } else {
                        Err(error)
                    }
                })
            }),
            in_lane: pass.in_lane,
        })
        .collect()
}

/// [`crate::observation_nll_joint_gradient`] of one subject at each of `etas`, in that order and
/// bit for bit, and how many of them a lane pass computed (issue #362): the gradient-only node
/// passes of the quadrature objective, as [`observation_nll_joint_gradient_hessians_at`] takes
/// its second-order ones. The subject's stream is the same in every lane and each lane has its
/// own random effects. A last group smaller than `lanes` runs at the smallest lane count that
/// holds it, and a point on its own through the per-subject function.
///
/// The points are the per-subject function's wherever a pass of the subject would be
/// ([`in_batches`]), and where no population-level lane pass of the region in force has built
/// the columns (`prepared::columns_of`).
pub fn observation_nll_joint_gradients_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    etas: &[&[f64]],
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> (Vec<Result<ObservationGradient>>, usize) {
    // One frame per point, as the per-subject function makes one per call.
    let frames: Vec<Option<FirstOrderFrame<'_>>> = etas
        .iter()
        .map(|eta| FirstOrderFrame::new(model, eta.len()).ok())
        .collect();
    let single = |at: usize| {
        let pass = SubjectPass {
            model,
            subject,
            eta: etas[at],
        };
        first_order_single(frames[at].as_ref(), &pass, generic_ode_solver)
    };
    let kernel_model = frames
        .first()
        .and_then(Option::as_ref)
        .map(FirstOrderFrame::kernel_model);
    let columns = (LANE_COUNTS.contains(&lanes) && etas.len() > 1)
        .then(|| prepared::columns_of(subject))
        .flatten()
        .filter(|_| {
            frames.iter().all(Option::is_some)
                && kernel_model.is_some_and(|kernel_model| {
                    let pass = SubjectPass {
                        model: kernel_model,
                        subject,
                        eta: &[],
                    };
                    reaches_the_kernel_pass(&pass, "simulate_subject_with_sensitivities")
                        && lane_capability(kernel_model).first_order_in_lanes
                        && lane_form_for(kernel_model, subject).is_some()
                })
        });
    let (Some((columns, column)), Some(kernel_model)) = (columns, kernel_model) else {
        return ((0..etas.len()).map(single).collect(), 0);
    };
    let mut results = Vec::with_capacity(etas.len());
    let mut in_lanes = 0;
    for (start, group) in etas
        .chunks(lanes)
        .enumerate()
        .map(|(g, group)| (g * lanes, group))
    {
        if group.len() == 1 {
            results.push(single(start));
            continue;
        }
        let width = LANE_COUNTS
            .into_iter()
            .find(|&width| width >= group.len())
            .expect("a group holds at most the widest lane count");
        let seats: Vec<LaneSeat<'_>> = group
            .iter()
            .map(|eta| LaneSeat {
                model: kernel_model,
                subject,
                eta,
                column,
            })
            .collect();
        let group_frames: Vec<&FirstOrderFrame<'_>> = frames[start..start + group.len()]
            .iter()
            .map(|frame| frame.as_ref().expect("every point has a frame"))
            .collect();
        for pass in scored(
            joint_first_order_in_lanes(width, &columns, &seats, generic_ode_solver),
            &group_frames,
            group,
            |seat| single(start + seat),
        ) {
            in_lanes += usize::from(pass.in_lane);
            results.push(pass.rows);
        }
    }
    (results, in_lanes)
}

/// One lane group's first-order kernel pass at `lanes` lanes, one of [`LANE_COUNTS`].
fn joint_first_order_in_lanes(
    lanes: usize,
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Vec<SeatPass<Vec<FirstOrderRow>>> {
    let per_subject =
        |seat: &LaneSeat<'_>| first_order_lanes::per_subject(seat, generic_ode_solver);
    let form = lane_form(seats[0].model).expect("a lane group's kernel has a lane form");
    match (form, lanes) {
        (LaneForm::OneCompartment, 2) => {
            first_order_lanes::one_compartment_in_lanes::<2>(columns, seats, &per_subject)
        }
        (LaneForm::OneCompartment, 4) => {
            first_order_lanes::one_compartment_in_lanes::<4>(columns, seats, &per_subject)
        }
        (LaneForm::OneCompartment, _) => {
            first_order_lanes::one_compartment_in_lanes::<8>(columns, seats, &per_subject)
        }
        (LaneForm::Mammillary, 2) => {
            first_order_lanes::mammillary_in_lanes::<2>(columns, seats, &per_subject)
        }
        (LaneForm::Mammillary, 4) => {
            first_order_lanes::mammillary_in_lanes::<4>(columns, seats, &per_subject)
        }
        (LaneForm::Mammillary, _) => {
            first_order_lanes::mammillary_in_lanes::<8>(columns, seats, &per_subject)
        }
        (LaneForm::BolusOnly, 2) => {
            first_order_lanes::bolus_only_in_lanes::<2>(columns, seats, &per_subject)
        }
        (LaneForm::BolusOnly, 4) => {
            first_order_lanes::bolus_only_in_lanes::<4>(columns, seats, &per_subject)
        }
        (LaneForm::BolusOnly, _) => {
            first_order_lanes::bolus_only_in_lanes::<8>(columns, seats, &per_subject)
        }
        (LaneForm::MatrixExponential, 2) => {
            first_order_lanes::matrix_exponential_in_lanes::<2>(columns, seats, &per_subject)
        }
        (LaneForm::MatrixExponential, 4) => {
            first_order_lanes::matrix_exponential_in_lanes::<4>(columns, seats, &per_subject)
        }
        (LaneForm::MatrixExponential, _) => {
            first_order_lanes::matrix_exponential_in_lanes::<8>(columns, seats, &per_subject)
        }
    }
}

/// Builds the lowered columns of `subjects`, the population of the region in force, so that a
/// pass taken inside one subject's task can read them ([`conditional_nll_joint_derivatives_at`],
/// [`conditional_nll_joint_gradient_hessians_at`]). A population-level batch builds them on its
/// own; a caller that takes no such batch asks here. Returns whether there are columns to read.
pub fn build_columns(subjects: &[SubjectEvents]) -> bool {
    prepared::columns_in_force(subjects).is_some()
}

/// [`crate::conditional_nll_joint_derivatives`] of one subject under each of `seats`, a plan and
/// the random effects the derivative is taken at, in that order and bit for bit, and how many
/// of them a lane pass computed. The classes of a population mixture are taken this way: each
/// class has its own plan and its own mode, and the subject's records are the same in all.
///
/// Up to `lanes` seats share one lane pass, in the calling task, as the points of
/// [`conditional_nll_joint_gradient_hessians_at`] do, and under the same conditions; every seat
/// is the per-subject function's unless a pass of the subject under every seat's plan would be
/// in lanes and the plans' kernels have one lane form.
pub fn conditional_nll_joint_derivatives_at(
    subject: &SubjectEvents,
    seats: &[(&ExecutableModelPlan, &[f64])],
    max_order: u8,
    policy: GradingPolicy,
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> (Vec<Result<HigherOrderDual>>, usize) {
    let name = if max_order >= 4 {
        "conditional_nll_joint_higher_order_derivatives"
    } else {
        "conditional_nll_joint_third_order_derivatives"
    };
    let single = |&(model, eta): &(&ExecutableModelPlan, &[f64])| {
        crate::conditional_nll_joint_derivatives(
            model,
            subject,
            eta,
            max_order,
            policy,
            generic_ode_solver,
        )
    };
    let form = |model: &ExecutableModelPlan| {
        let pass = SubjectPass {
            model,
            subject,
            eta: &[],
        };
        (reaches_the_kernel_pass(&pass, name) && ConditionalJoint::runs_on_the_model(model))
            .then(|| lane_form_for(model, subject))
            .flatten()
    };
    let columns = (LANE_COUNTS.contains(&lanes) && seats.len() > 1)
        .then(|| prepared::columns_of(subject))
        .flatten()
        .filter(|_| {
            let first = form(seats[0].0);
            first.is_some() && seats.iter().all(|&(model, _)| form(model) == first)
        });
    let Some((columns, column)) = columns else {
        return (seats.iter().map(single).collect(), 0);
    };
    let mut results = Vec::with_capacity(seats.len());
    let mut in_lanes = 0;
    for group in seats.chunks(lanes) {
        if group.len() == 1 {
            results.push(single(&group[0]));
            continue;
        }
        let width = LANE_COUNTS
            .into_iter()
            .find(|&width| width >= group.len())
            .expect("a group holds at most the widest lane count");
        let seated: Vec<LaneSeat<'_>> = group
            .iter()
            .map(|&(model, eta)| LaneSeat {
                model,
                subject,
                eta,
                column,
            })
            .collect();
        let per_subject = |seat: &LaneSeat<'_>| {
            per_subject_pass(seat, max_order, policy, None, generic_ode_solver)
        };
        for (seat, pass) in seated.iter().zip(higher_order_in_lanes(
            width,
            &columns,
            &seated,
            max_order,
            policy,
            None,
            &per_subject,
        )) {
            in_lanes += usize::from(pass.in_lane);
            results.push(pass.rows.and_then(|rows| {
                composed_or_single(seat.model, seat.eta, max_order, &rows, || {
                    single(&(seat.model, seat.eta))
                })
            }));
        }
    }
    (results, in_lanes)
}

/// `(nll, gradient, Hessian)` of the conditional objective, as
/// [`crate::conditional_nll_joint_gradient_hessian`] returns it.
pub type JointGradientHessian = (f64, Vec<f64>, Vec<Vec<f64>>);

/// [`crate::conditional_nll_joint_gradient_hessian`] of one subject at each of `etas`, in that
/// order and bit for bit, and how many of them a lane pass computed: the random effects are the
/// lanes. The points of a subject's quadrature grid are taken this way.
///
/// Up to `lanes` points share one lane pass, in the calling task: nothing is dispatched, so a
/// subject's task may call this, and the thread rule of [`in_batches`] does not apply (the task
/// is one thread's work already). The subject's stream is the same in every lane, and each lane
/// has its own parameters. A last group smaller than `lanes` runs at the smallest lane count
/// that holds it, and a point on its own through the per-subject function.
///
/// The points are the per-subject function's wherever a pass of the subject would be
/// ([`in_batches`]), and where no population-level lane pass of the region in force has built
/// the columns (`prepared::columns_of`).
pub fn conditional_nll_joint_gradient_hessians_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    etas: &[&[f64]],
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> (Vec<Result<JointGradientHessian>>, usize) {
    joint_gradient_hessians_at(model, subject, etas, lanes, generic_ode_solver, true)
}

/// [`conditional_nll_joint_gradient_hessians_at`] for the observation term alone:
/// [`crate::observation_nll_joint_gradient_hessian`] at each of `etas`, bit for bit, the eta
/// prior left to the caller (issue #280).
pub fn observation_nll_joint_gradient_hessians_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    etas: &[&[f64]],
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> (Vec<Result<JointGradientHessian>>, usize) {
    joint_gradient_hessians_at(model, subject, etas, lanes, generic_ode_solver, false)
}

fn joint_gradient_hessians_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    etas: &[&[f64]],
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
    with_prior: bool,
) -> (Vec<Result<JointGradientHessian>>, usize) {
    let name = "conditional_nll_joint_gradient_hessian";
    let single = |eta: &[f64]| {
        if with_prior {
            crate::conditional_nll_joint_gradient_hessian(model, subject, eta, generic_ode_solver)
        } else {
            crate::observation_nll_joint_gradient_hessian(model, subject, eta, generic_ode_solver)
        }
    };
    if LANE_COUNTS.contains(&lanes) && etas.len() > 1 {
        if let Some(found) = ode_lanes_at(
            model,
            subject,
            etas,
            lanes,
            generic_ode_solver,
            with_prior,
            &single,
        ) {
            return found;
        }
    }
    let columns = (LANE_COUNTS.contains(&lanes) && etas.len() > 1)
        .then(|| prepared::columns_of(subject))
        .flatten()
        .filter(|_| {
            let pass = SubjectPass {
                model,
                subject,
                eta: &[],
            };
            reaches_the_kernel_pass(&pass, name)
                && ConditionalJoint::runs_on_the_model(model)
                && lane_capability(model).second_order_in_lanes
                && lane_form_for(model, subject).is_some()
        });
    let Some((columns, column)) = columns else {
        return (etas.iter().map(|eta| single(eta)).collect(), 0);
    };
    let mut results = Vec::with_capacity(etas.len());
    let mut in_lanes = 0;
    for group in etas.chunks(lanes) {
        if group.len() == 1 {
            results.push(single(group[0]));
            continue;
        }
        let width = LANE_COUNTS
            .into_iter()
            .find(|&width| width >= group.len())
            .expect("a group holds at most the widest lane count");
        let seats: Vec<LaneSeat<'_>> = group
            .iter()
            .map(|eta| LaneSeat {
                model,
                subject,
                eta,
                column,
            })
            .collect();
        for (seat, pass) in seats
            .iter()
            .zip(joint_second_order_in_lanes(width, &columns, &seats))
        {
            in_lanes += usize::from(pass.in_lane);
            let mut underflowed = false;
            let result = pass.rows.and_then(|rows| {
                let rows: Vec<PredictionJointSecondOrderSensitivity> =
                    rows.into_iter().map(Into::into).collect();
                underflowed =
                    crate::log_space::has_underflowed(model, rows.iter().map(|r| &r.prediction));
                let joint = crate::SecondOrderJoint::new(model)?;
                if with_prior {
                    joint.compose(seat.eta, &rows)
                } else {
                    joint.compose_observation_term(seat.eta, &rows)
                }
            });
            // A lane that failed at a prediction below `f64`'s range read by a logarithm is the
            // per-subject function's to take again, which reruns it in log space (issue #357)
            // or refuses it naming the issue.
            results.push(match result {
                Err(_) if underflowed => single(seat.eta),
                result => result,
            });
        }
    }
    (results, in_lanes)
}

/// [`joint_gradient_hessians_at`] for an integrated `generic_ode` (issue #437): up to `lanes`
/// points share one run of the second-order lane loop
/// ([`crate::joint_second_order_sensitivities_in_ode_lanes`]), each point on its own steps, and
/// each point's sensitivities are composed as the per-subject function composes them. `None`
/// where the loop does not take the subject's first group; a later group it does not take runs
/// its points through `single`.
fn ode_lanes_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    etas: &[&[f64]],
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
    with_prior: bool,
    single: &dyn Fn(&[f64]) -> Result<JointGradientHessian>,
) -> Option<(Vec<Result<JointGradientHessian>>, usize)> {
    let joint = crate::SecondOrderJoint::new(model).ok()?;
    let structural = joint.structural_model();
    let mut results = Vec::with_capacity(etas.len());
    let mut in_lanes = 0;
    for (index, group) in etas.chunks(lanes).enumerate() {
        let passes = (group.len() > 1)
            .then(|| {
                crate::joint_second_order_sensitivities_in_ode_lanes(
                    structural,
                    subject,
                    group,
                    generic_ode_solver,
                )
            })
            .flatten();
        let Some(passes) = passes else {
            if index == 0 {
                return None;
            }
            results.extend(group.iter().map(|eta| single(eta)));
            continue;
        };
        in_lanes += group.len();
        for (eta, pass) in group.iter().zip(passes) {
            let compose = |rows: &[PredictionJointSecondOrderSensitivity]| {
                if with_prior {
                    joint.compose(eta, rows)
                } else {
                    joint.compose_observation_term(eta, rows)
                }
            };
            // The per-subject function's composition, its log-space rerun included (issue #357).
            results.push(pass.and_then(|rows| {
                compose(&rows).or_else(|error| {
                    crate::log_space::joint_rerun(
                        model,
                        structural,
                        subject,
                        eta,
                        &rows,
                        generic_ode_solver,
                        error,
                        compose,
                    )
                })
            }));
        }
    }
    Some((results, in_lanes))
}

/// The joint pass through `max_order` (three or four) of every pass of `passes`, in that order
/// and bit for bit what the per-subject pass behind
/// [`crate::simulate_subject_with_joint_higher_order_sensitivities`] and its third-order and
/// directed siblings returns, the passes that can share a lane pass of `lanes` lanes run in one.
///
/// `subjects` is the population the passes' subjects belong to; see [`in_batches`] for which
/// passes a lane pass computes. The guards of the public per-subject functions are the caller's,
/// as they are for the per-subject pass.
#[allow(clippy::too_many_arguments)]
pub fn joint_higher_order_sensitivities(
    subjects: &[SubjectEvents],
    passes: &[SubjectPass<'_>],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Batch<Vec<PredictionJointHigherOrderSensitivity>> {
    let seat = |seat: &LaneSeat<'_>| {
        per_subject_pass(seat, max_order, policy, fixed_direction, generic_ode_solver)
    };
    in_batches(
        subjects,
        passes,
        lanes,
        |_, pass| pass.model.iov_lumped.is_empty(),
        |_, pass| {
            simulate_subject_with_joint_derivatives_through_order_directed(
                pass.model,
                pass.subject,
                pass.eta,
                max_order,
                policy,
                fixed_direction,
                generic_ode_solver,
            )
        },
        |lanes, columns, _, seats| {
            higher_order_in_lanes(
                lanes,
                columns,
                seats,
                max_order,
                policy,
                fixed_direction,
                &seat,
            )
        },
    )
}

/// The per-subject pass of one seat of a lane group: what a lane that cannot be computed in its
/// lane pass is computed by.
fn per_subject_pass(
    seat: &LaneSeat<'_>,
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
    simulate_subject_with_joint_derivatives_through_order_directed(
        seat.model,
        seat.subject,
        seat.eta,
        max_order,
        policy,
        fixed_direction,
        generic_ode_solver,
    )
}

/// One lane group's higher-order pass at `lanes` lanes, one of [`LANE_COUNTS`].
///
/// A kernel's lane pass is compiled once per lane count and is the same code whoever calls it:
/// `per_subject`, the fall back for a seat no lane computes, is a dynamic call, so that the pass
/// is not generic over its caller, and the pass is never inlined into one. Both were measured
/// (`validation/execution/README.md`, section 10). Generic over the fall back, the two-lane
/// mammillary pass was compiled again for a second caller and cost a fit 16% to 29% more time;
/// compiled once but inlined into its callers, the one-compartment pass at two and four lanes
/// cost a fit 11% and 8% more. What the optimizer makes of the pass in a caller's context is
/// not what it makes of it alone.
fn higher_order_in_lanes(
    lanes: usize,
    columns: &StreamColumns,
    seats: &[LaneSeat<'_>],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
    per_subject: &dyn Fn(&LaneSeat<'_>) -> Result<Vec<PredictionJointHigherOrderSensitivity>>,
) -> Vec<SeatPass<Vec<PredictionJointHigherOrderSensitivity>>> {
    macro_rules! pass {
        ($kernel:ident, $lanes:literal) => {
            $kernel::higher_order::<$lanes>(
                columns,
                seats,
                max_order,
                policy,
                fixed_direction,
                per_subject,
            )
        };
    }
    match (lane_form(seats[0].model), lanes) {
        (Some(LaneForm::Mammillary), 2) => pass!(mammillary_lanes, 2),
        (Some(LaneForm::Mammillary), 4) => pass!(mammillary_lanes, 4),
        (Some(LaneForm::Mammillary), _) => pass!(mammillary_lanes, 8),
        (Some(LaneForm::BolusOnly), 2) => pass!(bolus_only_lanes, 2),
        (Some(LaneForm::BolusOnly), 4) => pass!(bolus_only_lanes, 4),
        (Some(LaneForm::BolusOnly), _) => pass!(bolus_only_lanes, 8),
        (Some(LaneForm::MatrixExponential), 2) => pass!(matrix_exponential_lanes, 2),
        (Some(LaneForm::MatrixExponential), 4) => pass!(matrix_exponential_lanes, 4),
        (Some(LaneForm::MatrixExponential), _) => pass!(matrix_exponential_lanes, 8),
        (_, 2) => pass!(one_compartment_lanes, 2),
        (_, 4) => pass!(one_compartment_lanes, 4),
        (_, _) => pass!(one_compartment_lanes, 8),
    }
}

/// The lane count a runtime policy asks for: one where it asks for none, which takes every
/// subject's pass on its own. A count no lane pass is instantiated for is an error and not a
/// fall back, so a request is never quietly ignored.
pub fn requested(policy: &RuntimePolicy) -> Result<usize> {
    match policy.lanes {
        None | Some(1) => Ok(1),
        Some(lanes) if LANE_COUNTS.contains(&lanes) => Ok(lanes),
        Some(lanes) => Err(MantraError::Validation(format!(
            "runtime policy lanes must be 1, 2, 4 or 8, got {lanes}"
        ))),
    }
}

/// [`crate::conditional_nll_joint_derivatives`] of every pass of `passes`, bit for bit, each
/// handed to `then` with its index in `passes` as soon as it is computed; the results are
/// `then`'s, in the order asked. The kernel passes that can share a lane pass of `lanes` lanes
/// run in one, and each subject's derivative is composed from its own lane's rows by the source
/// the per-subject function composes with ([`ConditionalJoint`]).
///
/// `then` runs in the task that computed the derivative, so no more of them are alive at once
/// than there are tasks running times `lanes`; a fourth-order derivative is large, and a caller
/// that reduces each to what it keeps holds a population's worth of none.
///
/// `subjects` is the population the passes' subjects belong to; see [`in_batches`] for which
/// passes a lane pass computes. A pass the per-subject function rejects, and a plan whose kernel
/// pass runs on a shadow plan (a residual parameter read structurally, issue #97), are the
/// per-subject function's.
#[allow(clippy::too_many_arguments)]
pub fn conditional_nll_joint_derivatives<Out: Send>(
    subjects: &[SubjectEvents],
    passes: &[SubjectPass<'_>],
    max_order: u8,
    policy: GradingPolicy,
    lanes: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
    then: impl Fn(usize, HigherOrderDual) -> Result<Out> + Sync + Send,
) -> Batch<Out> {
    let name = if max_order >= 4 {
        "conditional_nll_joint_higher_order_derivatives"
    } else {
        "conditional_nll_joint_third_order_derivatives"
    };
    let seat =
        |seat: &LaneSeat<'_>| per_subject_pass(seat, max_order, policy, None, generic_ode_solver);
    in_batches(
        subjects,
        passes,
        lanes,
        |_, pass| {
            reaches_the_kernel_pass(pass, name) && ConditionalJoint::runs_on_the_model(pass.model)
        },
        |index, pass| {
            crate::conditional_nll_joint_derivatives(
                pass.model,
                pass.subject,
                pass.eta,
                max_order,
                policy,
                generic_ode_solver,
            )
            .and_then(|derivative| then(index, derivative))
        },
        |lanes, columns, indices, seats| {
            higher_order_in_lanes(lanes, columns, seats, max_order, policy, None, &seat)
                .into_iter()
                .zip(indices.iter().zip(seats))
                .map(|(pass, (&index, seat))| SeatPass {
                    rows: pass
                        .rows
                        .and_then(|rows| {
                            composed_or_single(seat.model, seat.eta, max_order, &rows, || {
                                crate::conditional_nll_joint_derivatives(
                                    seat.model,
                                    seat.subject,
                                    seat.eta,
                                    max_order,
                                    policy,
                                    generic_ode_solver,
                                )
                            })
                        })
                        .and_then(|derivative| then(index, derivative)),
                    in_lane: pass.in_lane,
                })
                .collect()
        },
    )
}

/// A lane's higher-order rows composed into the conditional derivative, as the per-subject
/// function composes them; a lane whose composition fails at a prediction below `f64`'s range
/// read by a logarithm is `single()`'s, the per-subject function's, which takes it again in log
/// space (issue #357) or refuses it naming the issue.
fn composed_or_single(
    model: &ExecutableModelPlan,
    eta: &[f64],
    max_order: u8,
    rows: &[PredictionJointHigherOrderSensitivity],
    single: impl FnOnce() -> Result<HigherOrderDual>,
) -> Result<HigherOrderDual> {
    ConditionalJoint::new(model)?
        .compose(eta, max_order, rows)
        .or_else(|error| {
            if crate::log_space::has_underflowed(model, rows.iter().map(|row| &row.prediction)) {
                single()
            } else {
                Err(error)
            }
        })
}

/// Whether a batch of [`conditional_nll_joint_derivatives`] over `subjects`, each under `model`
/// with its own values bound, would take any pass in lanes at `lanes` lanes on the calling
/// region's threads. Where it would not, a caller that has work of its own around each pass
/// loses nothing by running a subject's work as one task, and need not arrange it around a
/// batch.
///
/// It is decided on what a subject's binding and random effects do not change: the kernel, the
/// subject's stream, the guards of the per-subject function and the thread rule of
/// [`in_batches`], with every subject counted as offered. An `omega` cell read is not held
/// against `model`, since the pass of such a plan is offered on the plan with the cell promoted
/// to a coordinate (issue #97).
pub fn conditional_passes_would_share_lanes(
    model: &ExecutableModelPlan,
    subjects: &[SubjectEvents],
    lanes: usize,
) -> bool {
    let columns = LANE_COUNTS
        .contains(&lanes)
        .then(|| prepared::columns_in_force(subjects))
        .flatten();
    let Some(columns) = columns else {
        return false;
    };
    let name = "conditional_nll_joint_higher_order_derivatives";
    let mut sharing: BTreeMap<usize, usize> = BTreeMap::new();
    let mut single = 0;
    for (column, subject) in subjects.iter().enumerate() {
        let pass = SubjectPass {
            model,
            subject,
            eta: &[],
        };
        if reaches_the_kernel_pass(&pass, name)
            && model.structural_sigma_reads().is_empty()
            && lane_form_for(model, subject).is_some()
        {
            *sharing.entry(columns.rows(column).len()).or_default() += 1;
        } else {
            single += 1;
        }
    }
    let sharing: Vec<usize> = sharing.into_values().collect();
    width_that_leaves_no_thread_idle(lanes, single, &sharing, mantra_exec::current_threads()) > 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::covariates;
    use mantra_data::SegmentedPopulation;
    use mantra_model::load_model_package;
    use std::collections::BTreeSet;

    macro_rules! fixture {
        ($model:literal, $events:literal) => {{
            let plan = load_model_package(include_bytes!(concat!("../../../", $model)))
                .unwrap()
                .package
                .compile()
                .unwrap();
            let population = mantra_data::compile_event_document(
                &mantra_data::load_event_document(include_bytes!(concat!("../../../", $events)))
                    .unwrap()
                    .document,
            )
            .unwrap();
            let plan =
                covariates::bind_series_backed_covariates(plan, &population.declarations).unwrap();
            (plan, population)
        }};
    }

    /// Each subject's plan with its covariates bound, and random effects that differ by subject.
    fn bound(
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
    ) -> (Vec<ExecutableModelPlan>, Vec<Vec<f64>>) {
        let plans = population
            .subjects
            .iter()
            .map(|subject| {
                covariates::bind_subject_covariates(plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let etas = (0..population.subjects.len())
            .map(|subject| {
                (0..plan.eta_dimension())
                    .map(|i| 0.02 * (subject % 7) as f64 - 0.05 * (i as f64 + 1.0))
                    .collect()
            })
            .collect();
        (plans, etas)
    }

    /// A NaN is one value: its sign and payload are not a property of the computation.
    fn shown(result: &Result<Vec<PredictionJointSecondOrderSensitivity>>) -> Vec<String> {
        let bits = |value: f64| {
            if value.is_nan() {
                f64::NAN.to_bits()
            } else {
                value.to_bits()
            }
        };
        match result {
            Err(error) => vec![format!("error: {error}")],
            Ok(rows) => rows
                .iter()
                .map(|row| {
                    let entries: Vec<u64> = std::iter::once(row.prediction.prediction)
                        .chain(row.gradient.iter().copied())
                        .chain(row.hessian.iter().flatten().copied())
                        .map(bits)
                        .collect();
                    format!("{:?} {entries:?}", row.prediction)
                })
                .collect(),
        }
    }

    /// The observation term and its joint gradient, bit for bit (a NaN is one value).
    fn shown_first_order(result: &Result<(f64, Vec<f64>)>) -> Vec<String> {
        let bits = |value: f64| {
            if value.is_nan() {
                f64::NAN.to_bits()
            } else {
                value.to_bits()
            }
        };
        match result {
            Err(error) => vec![format!("error: {error}")],
            Ok((value, gradient)) => std::iter::once(*value)
                .chain(gradient.iter().copied())
                .map(|value| format!("{:016x}", bits(value)))
                .collect(),
        }
    }

    /// Issue #362: [`observation_nll_joint_gradients`] at every lane count and at 1, 2 and 8
    /// threads against the per-subject function, and the number of passes a lane pass computed.
    /// A kernel whose first-order passes run in lanes takes `expected_in_lanes`, where its
    /// first-order width has a fixed-width carrier; every other kernel takes none.
    fn check_first_order(
        name: &str,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        passes: &[SubjectPass<'_>],
        expected_in_lanes: &dyn Fn(usize) -> bool,
    ) {
        let solver = GenericOdeSolverPolicy::default();
        let single: Vec<Vec<String>> = passes
            .iter()
            .map(|pass| {
                shown_first_order(&crate::observation_nll_joint_gradient(
                    pass.model,
                    pass.subject,
                    pass.eta,
                    solver,
                ))
            })
            .collect();
        let distinct: BTreeSet<&Vec<String>> = single.iter().collect();
        assert!(distinct.len() > single.len() / 2, "{name}");
        let laned = lane_capability(plan).first_order_in_lanes
            && plan.fixed_parameter_ids.len() + plan.eta_dimension()
                <= crate::carrier::FIRST_ORDER_FIXED_MAX;
        for threads in [1, 2, 8] {
            for lanes in [2, 4, 8] {
                let batch = prepared::region(&population.subjects, Some(threads), || {
                    observation_nll_joint_gradients(&population.subjects, passes, lanes, solver)
                })
                .unwrap();
                // At eight threads a small population runs a pass per subject rather than leave a
                // thread without a task (`width_that_leaves_no_thread_idle`).
                let in_lanes_as_expected = if laned {
                    expected_in_lanes(batch.in_lanes) || (threads == 8 && batch.in_lanes == 0)
                } else {
                    batch.in_lanes == 0
                };
                assert!(
                    in_lanes_as_expected,
                    "{name}: first order, {} in lanes at {lanes} lanes, {threads} threads",
                    batch.in_lanes
                );
                for (subject, (batched, single)) in batch.results.iter().zip(&single).enumerate() {
                    assert_eq!(
                        &shown_first_order(batched),
                        single,
                        "{name}: first order, subject {subject}, {lanes} lanes, {threads} threads"
                    );
                }
            }
        }
        // Not asked for lanes, or asked outside a region over the population.
        for batch in [
            prepared::region(&population.subjects, Some(2), || {
                observation_nll_joint_gradients(&population.subjects, passes, 1, solver)
            })
            .unwrap(),
            observation_nll_joint_gradients(&population.subjects, passes, 4, solver),
        ] {
            assert_eq!(batch.in_lanes, 0, "{name}: first order");
            for (batched, single) in batch.results.iter().zip(&single) {
                assert_eq!(&shown_first_order(batched), single, "{name}: first order");
            }
        }
    }

    /// The batch at every lane count and thread count against the per-subject function, and the
    /// number of passes a lane pass computed at each lane count.
    fn check(
        name: &str,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        expected_in_lanes: usize,
    ) {
        check_passes(name, plan, population, expected_in_lanes, expected_in_lanes);
    }

    /// [`check`] where the second-order pass and the fourth-order pass take different numbers of
    /// passes in lanes: a second-order pass wider than the widest fixed-width carrier has no
    /// lane carrier.
    fn check_passes(
        name: &str,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        expected_second_order_in_lanes: usize,
        expected_in_lanes: usize,
    ) {
        check_counts(
            name,
            plan,
            population,
            expected_second_order_in_lanes,
            &|in_lanes| in_lanes == expected_in_lanes,
        );
    }

    /// [`check_passes`] with the fourth-order count held to a condition, for a population whose
    /// count depends on how its subjects fall into groups.
    fn check_counts(
        name: &str,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        expected_second_order_in_lanes: usize,
        expected_in_lanes: &dyn Fn(usize) -> bool,
    ) {
        let solver = GenericOdeSolverPolicy::default();
        let (plans, etas) = bound(plan, population);
        let passes: Vec<SubjectPass<'_>> = population
            .subjects
            .iter()
            .zip(&plans)
            .zip(&etas)
            .map(|((subject, model), eta)| SubjectPass {
                model,
                subject,
                eta,
            })
            .collect();
        let single: Vec<Vec<String>> = passes
            .iter()
            .map(|pass| {
                shown(&simulate_subject_with_joint_second_order_sensitivities(
                    pass.model,
                    pass.subject,
                    pass.eta,
                    solver,
                ))
            })
            .collect();
        // Control: the subjects' passes differ, so a batch that returned them in another order,
        // or one subject's for another, would not match.
        let distinct: BTreeSet<&Vec<String>> = single.iter().collect();
        assert!(distinct.len() > single.len() / 2, "{name}");

        for threads in [1, 4] {
            for lanes in [2, 4, 8] {
                let batch = prepared::region(&population.subjects, Some(threads), || {
                    joint_second_order_sensitivities(&population.subjects, &passes, lanes, solver)
                })
                .unwrap();
                assert_eq!(
                    batch.in_lanes, expected_second_order_in_lanes,
                    "{name}: {lanes} lanes, {threads} threads"
                );
                for (subject, (batched, single)) in batch.results.iter().zip(&single).enumerate() {
                    assert_eq!(
                        &shown(batched),
                        single,
                        "{name}: subject {subject}, {lanes} lanes, {threads} threads"
                    );
                }
            }
        }
        // Not asked for lanes, asked for a count that is not instantiated, or asked outside a
        // region over the population: every pass is the per-subject function's.
        let unlaned = [
            prepared::region(&population.subjects, Some(2), || {
                joint_second_order_sensitivities(&population.subjects, &passes, 1, solver)
            })
            .unwrap(),
            prepared::region(&population.subjects, Some(2), || {
                joint_second_order_sensitivities(&population.subjects, &passes, 3, solver)
            })
            .unwrap(),
            joint_second_order_sensitivities(&population.subjects, &passes, 4, solver),
        ];
        for batch in unlaned {
            assert_eq!(batch.in_lanes, 0, "{name}");
            for (batched, single) in batch.results.iter().zip(&single) {
                assert_eq!(&shown(batched), single, "{name}");
            }
        }

        // The first-order carrier is a fixed-width one, which stores a literal as a seeded
        // parameter is stored: where the second-order pass has a lane carrier the first-order
        // pass takes what it takes, and elsewhere what the fourth-order pass takes.
        let second_order_laned = plan.fixed_parameter_ids.len() + plan.eta_dimension()
            <= crate::carrier::SECOND_ORDER_FIXED_MAX;
        let expected_first_order = |in_lanes: usize| {
            if second_order_laned {
                in_lanes == expected_second_order_in_lanes
            } else {
                expected_in_lanes(in_lanes)
            }
        };
        check_first_order(name, plan, population, &passes, &expected_first_order);

        // The fourth-order pass the same way, as the closures ask for it: to fourth order under
        // the Hessian grading, to third order, and with a fixed-effect direction column.
        let direction: Vec<f64> = (0..plan.fixed_parameter_ids.len())
            .map(|i| 0.3 - 0.2 * i as f64)
            .collect();
        for (max_order, policy, direction) in [
            (4, GradingPolicy::Hessian, None),
            (3, GradingPolicy::Gradient, None),
            (4, GradingPolicy::HessianVector, Some(direction.as_slice())),
        ] {
            let single: Vec<Vec<String>> = passes
                .iter()
                .map(|pass| {
                    shown_higher(
                        &simulate_subject_with_joint_derivatives_through_order_directed(
                            pass.model,
                            pass.subject,
                            pass.eta,
                            max_order,
                            policy,
                            direction,
                            solver,
                        ),
                    )
                })
                .collect();
            let distinct: BTreeSet<&Vec<String>> = single.iter().collect();
            assert!(distinct.len() > single.len() / 2, "{name}");
            for (threads, lanes) in [(1, 2), (4, 4), (1, 8), (2, 1)] {
                let batch = prepared::region(&population.subjects, Some(threads), || {
                    joint_higher_order_sensitivities(
                        &population.subjects,
                        &passes,
                        max_order,
                        policy,
                        direction,
                        lanes,
                        solver,
                    )
                })
                .unwrap();
                assert!(
                    if lanes == 1 {
                        batch.in_lanes == 0
                    } else {
                        expected_in_lanes(batch.in_lanes)
                    },
                    "{name}: order {max_order}, {policy:?}, {lanes} lanes: {} in lanes",
                    batch.in_lanes
                );
                for (subject, (batched, single)) in batch.results.iter().zip(&single).enumerate() {
                    assert_eq!(
                        &shown_higher(batched),
                        single,
                        "{name}: subject {subject}, order {max_order}, {policy:?}, {lanes} lanes"
                    );
                }
            }
        }

        // The conditional objective's joint derivative composed from those passes, each handed
        // on with the index of its own pass.
        for (max_order, policy) in [(4, GradingPolicy::Hessian), (3, GradingPolicy::Gradient)] {
            let single: Vec<String> = passes
                .iter()
                .map(|pass| {
                    crate::conditional_nll_joint_derivatives(
                        pass.model,
                        pass.subject,
                        pass.eta,
                        max_order,
                        policy,
                        solver,
                    )
                    .map_or_else(|error| format!("error: {error}"), |dual| shown_dual(&dual))
                })
                .collect();
            let distinct: BTreeSet<&String> = single.iter().collect();
            assert!(distinct.len() > single.len() / 2, "{name}");
            for (threads, lanes) in [(1, 2), (4, 4), (1, 8), (2, 1)] {
                let batch = prepared::region(&population.subjects, Some(threads), || {
                    conditional_nll_joint_derivatives(
                        &population.subjects,
                        &passes,
                        max_order,
                        policy,
                        lanes,
                        solver,
                        |index, dual| Ok((index, shown_dual(&dual))),
                    )
                })
                .unwrap();
                assert!(
                    if lanes == 1 {
                        batch.in_lanes == 0
                    } else {
                        expected_in_lanes(batch.in_lanes)
                    },
                    "{name}: derivative of order {max_order}, {lanes} lanes: {} in lanes",
                    batch.in_lanes
                );
                for (subject, (batched, single)) in batch.results.iter().zip(&single).enumerate() {
                    let batched = match batched {
                        Ok((index, shown)) => {
                            assert_eq!(*index, subject, "{name}");
                            shown.clone()
                        }
                        Err(error) => format!("error: {error}"),
                    };
                    assert_eq!(
                        &batched, single,
                        "{name}: subject {subject}, derivative of order {max_order}, {lanes} lanes"
                    );
                }
            }
        }
    }

    /// A carrier's shape and every stored entry.
    fn shown_dual(dual: &HigherOrderDual) -> String {
        let entries: Vec<u64> = std::iter::once(dual.value)
            .chain(dual.d1.iter().copied())
            .chain(dual.d2.as_flat_slice().iter().copied())
            .chain(dual.d3.as_packed_slice().iter().copied())
            .chain(dual.d4.as_packed_slice().iter().copied())
            .map(|value| {
                if value.is_nan() {
                    f64::NAN.to_bits()
                } else {
                    value.to_bits()
                }
            })
            .collect();
        format!(
            "order {} {:?} {:?} {entries:?}",
            dual.max_order,
            dual.d3.grading(),
            dual.d4.grading()
        )
    }

    /// A fourth-order row: its prediction, its carrier's shape and every stored entry.
    fn shown_higher(result: &Result<Vec<PredictionJointHigherOrderSensitivity>>) -> Vec<String> {
        match result {
            Err(error) => vec![format!("error: {error}")],
            Ok(rows) => rows
                .iter()
                .map(|row| format!("{:?} {}", row.prediction, shown_dual(&row.dual)))
                .collect(),
        }
    }

    #[test]
    fn a_batch_returns_each_subjects_own_pass_whatever_the_lanes_and_threads() {
        let (plan, population) = fixture!(
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json"
        );
        check("eight subjects of one shape", &plan, &population, 8);

        // Subjects of several record counts, so that groups are formed by length and the last
        // group of a length is short of a full lane pass.
        let (plan, mut population) = fixture!(
            "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
            "validation/large_scale/fixtures/sparse_multidose_study.events.json"
        );
        population.subjects = population
            .subjects
            .into_iter()
            .step_by(13)
            .take(23)
            .collect();
        let lengths: BTreeSet<usize> = population
            .subjects
            .iter()
            .map(|subject| subject.events.len())
            .collect();
        assert!(lengths.len() >= 3, "{lengths:?}");
        check("subjects of several lengths", &plan, &population, 23);

        // A covariate bound per subject: every lane has its own plan.
        let (plan, population) = fixture!(
            "validation/covariates/fixtures/initial_covariate.model.json",
            "validation/covariates/fixtures/population.events.json"
        );
        check(
            "a covariate per subject",
            &plan,
            &population,
            population.subjects.len(),
        );

        // The mammillary kernel with a depot, two compartments and three.
        let (plan, population) = fixture!(
            "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary_initial.model.json",
            "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary.events.json"
        );
        check(
            "two compartments",
            &plan,
            &population,
            population.subjects.len(),
        );
        let (plan, population) = fixture!(
            "validation/optimizer_scaling/fixtures/tier5_3cmt_mammillary_initial.model.json",
            "validation/optimizer_scaling/fixtures/tier5_3cmt_mammillary.events.json"
        );
        // Its joint second-order pass is wider than the widest fixed-width carrier, so only the
        // fourth-order pass has a lane carrier.
        assert!(
            plan.fixed_parameter_ids.len() + plan.eta_dimension()
                > crate::carrier::SECOND_ORDER_FIXED_MAX
        );
        check_passes(
            "three compartments",
            &plan,
            &population,
            0,
            population.subjects.len(),
        );

        // The bolus-only kernels: their fixtures hold one subject, so a population is that
        // subject at twelve dose levels.
        for (model, events) in [
            (
                &include_bytes!(
                    "../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
                )[..],
                &include_bytes!(
                    "../../../fixtures/one_compartment_michaelis_menten_multi_dose.events.json"
                )[..],
            ),
            (
                &include_bytes!(
                    "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
                )[..],
                &include_bytes!(
                    "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.events.json"
                )[..],
            ),
        ] {
            let plan = load_model_package(model)
                .unwrap()
                .package
                .compile()
                .unwrap();
            let mut document = mantra_data::load_event_document(events).unwrap().document;
            let once = std::mem::take(&mut document.records);
            for copy in 0..12 {
                for record in &once {
                    let mut record = record.clone();
                    record.subject = mantra_types::SubjectId(format!("subject-{copy:02}"));
                    record.source_row = document.records.len();
                    // A loaded document's doses are unified records, whatever it was written as.
                    if let mantra_data::EventKind::Dose {
                        amount: Some(amount),
                        ..
                    } = &mut record.event
                    {
                        *amount *= 1.0 + 0.1 * copy as f64;
                    }
                    document.records.push(record);
                }
            }
            let population = mantra_data::compile_event_document(&document).unwrap();
            assert_eq!(population.subjects.len(), 12);
            check("a bolus-only kernel", &plan, &population, 12);
        }

        // A linear compartmental system stepped by its matrix exponential: seven compartments,
        // and two endpoints that read two of them. Its joint second-order pass is wider than the
        // widest fixed-width carrier.
        let (plan, mut population) = fixture!(
            "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json",
            "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json"
        );
        assert_eq!(plan.endpoints.len(), 2);
        population.subjects.truncate(8);
        check_passes(
            "a matrix exponential with two endpoints",
            &plan,
            &population,
            0,
            population.subjects.len(),
        );
        // A record that names no endpoint is an error under a plan with two. Its subject is the
        // per-subject function's, which reports it; the lane pass reads no compartment for it.
        let record = population.subjects[3]
            .events
            .iter_mut()
            .find(|record| record.endpoint.is_some())
            .unwrap();
        record.endpoint = None;
        let solver = GenericOdeSolverPolicy::default();
        let (plans, etas) = bound(&plan, &population);
        let passes: Vec<SubjectPass<'_>> = population
            .subjects
            .iter()
            .zip(&plans)
            .zip(&etas)
            .map(|((subject, model), eta)| SubjectPass {
                model,
                subject,
                eta,
            })
            .collect();
        let per_subject = |pass: &SubjectPass<'_>| {
            shown_higher(
                &simulate_subject_with_joint_derivatives_through_order_directed(
                    pass.model,
                    pass.subject,
                    pass.eta,
                    4,
                    GradingPolicy::Hessian,
                    None,
                    solver,
                ),
            )
        };
        assert!(per_subject(&passes[3])[0].contains("omits its endpoint"));
        let batch = prepared::region(&population.subjects, Some(1), || {
            joint_higher_order_sensitivities(
                &population.subjects,
                &passes,
                4,
                GradingPolicy::Hessian,
                None,
                4,
                solver,
            )
        })
        .unwrap();
        assert_eq!(batch.in_lanes, passes.len() - 1);
        for (batched, pass) in batch.results.iter().zip(&passes) {
            assert_eq!(shown_higher(batched), per_subject(pass));
        }

        // A mammillary kernel with an absorption model reads its doses back from a history and
        // has no lane form: every pass is the per-subject function's.
        let (plan, population) = fixture!(
            "fixtures/mammillary_k0ka.model.json",
            "fixtures/mammillary_k0ka.events.json"
        );
        check("a kernel without a lane form", &plan, &population, 0);
    }

    /// A subject that reads out before it has moved returns its amount as it was seeded, in a
    /// lane as from the scalar loop. Here every subject's volume is a literal and every subject
    /// is sampled before its first dose, half of them an hour after the others: at the first
    /// step half the lanes have moved, the kernel's amounts are stored as theirs, and the other
    /// half read an amount no step has touched, over a volume no parameter seeds. The scalar
    /// loop returns that read-out stored as a literal is.
    #[test]
    fn a_lane_that_has_not_moved_reads_out_what_the_scalar_loop_does() {
        let model: serde_json::Value = serde_json::from_str(include_str!(
            "../../../validation/categorical_covariates/fixtures/initial_sex_categorical_ocl.model.json"
        ))
        .unwrap();
        let compact = |json: &str| {
            serde_json::to_string(&serde_json::from_str::<serde_json::Value>(json).unwrap())
                .unwrap()
        };
        let text = serde_json::to_string(&model).unwrap();
        let volume = compact(r#"{"op": "fixed", "id": "V"}"#);
        assert_eq!(text.matches(&volume).count(), 1);
        let plan = load_model_package(
            text.replace(&volume, &compact(r#"{"op": "constant", "value": 21.0}"#))
                .as_bytes(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap();

        let mut document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/categorical_covariates/fixtures/population_sex.events.json"
        ))
        .unwrap()
        .document;
        let subjects: Vec<mantra_types::SubjectId> = document
            .records
            .iter()
            .map(|record| record.subject.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let rows = document.records.len();
        for (at, subject) in subjects.iter().enumerate() {
            let late = if at % 2 == 0 { 0.0 } else { 1.0 };
            for record in &mut document.records {
                if record.subject == *subject {
                    record.time += late;
                }
            }
            // A sample before the dose, which is at the subject's first time.
            document.records.push(mantra_data::EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: late,
                order: Some(-1),
                source_row: rows + at,
                event: mantra_data::EventKind::Observation { value: 0.0 },
            });
        }
        let population = mantra_data::compile_event_document(&document).unwrap();
        let plan =
            covariates::bind_series_backed_covariates(plan, &population.declarations).unwrap();

        // Control: the read-out before the dose is stored as a literal by the scalar loop, and
        // the read-outs after it are not.
        let (plans, etas) = bound(&plan, &population);
        let rows = simulate_subject_with_joint_derivatives_through_order_directed(
            &plans[0],
            &population.subjects[0],
            &etas[0],
            4,
            GradingPolicy::Hessian,
            None,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let shape = |row: &PredictionJointHigherOrderSensitivity| {
            mantra_model::DualNumber::lane_shape(&row.dual)
        };
        assert_eq!(rows[0].prediction.prediction, 0.0);
        assert_ne!(shape(&rows[0]), shape(&rows[1]));

        // The passes, and the conditional objective composed on them, which did not return for
        // such a row until issue #269.
        check(
            "a sample before the first dose, under a literal volume",
            &plan,
            &population,
            population.subjects.len(),
        );
    }

    /// One subject at several random effects, as the points of a quadrature grid are: each
    /// point's derivative is the per-subject function's, with the points in the lanes of one
    /// pass.
    #[test]
    fn one_subject_at_several_points_or_under_several_plans_shares_a_lane_pass() {
        let solver = GenericOdeSolverPolicy::default();
        let shown = |result: &Result<JointGradientHessian>| match result {
            Err(error) => format!("error: {error}"),
            Ok((value, gradient, hessian)) => {
                let entries: Vec<u64> = std::iter::once(*value)
                    .chain(gradient.iter().copied())
                    .chain(hessian.iter().flatten().copied())
                    .map(f64::to_bits)
                    .collect();
                format!("{entries:?}")
            }
        };
        // (name, plan and population, how many of seven points a pass of 2, 4 and 8 lanes
        // computes). Seven points are three pairs and one, a four and a three, or one seven.
        let basic = fixture!(
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json"
        );
        let covariate = fixture!(
            "validation/covariates/fixtures/initial_covariate.model.json",
            "validation/covariates/fixtures/population.events.json"
        );
        let two = fixture!(
            "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary_initial.model.json",
            "validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary.events.json"
        );
        // Its joint second-order pass is wider than the widest fixed-width carrier.
        let three = fixture!(
            "validation/optimizer_scaling/fixtures/tier5_3cmt_mammillary_initial.model.json",
            "validation/optimizer_scaling/fixtures/tier5_3cmt_mammillary.events.json"
        );
        // A matrix exponential of two compartments, its one subject four times over. Its joint
        // second-order pass has a lane carrier, and a lane pass of it was measured slower than
        // the per-subject pass at every lane count, so no point of it is taken in lanes
        // (`LaneCapability::second_order_in_lanes`).
        let matrix = {
            let plan = load_model_package(include_bytes!(
                "../../../fixtures/two_compartment_matrix_exponential.model.json"
            ))
            .unwrap()
            .package
            .compile()
            .unwrap();
            let mut document = mantra_data::load_event_document(include_bytes!(
                "../../../fixtures/two_compartment_matrix_exponential.events.json"
            ))
            .unwrap()
            .document;
            let once = std::mem::take(&mut document.records);
            for copy in 0..4 {
                for record in &once {
                    let mut record = record.clone();
                    record.subject = mantra_types::SubjectId(format!("subject-{copy}"));
                    record.source_row = document.records.len();
                    document.records.push(record);
                }
            }
            (
                plan,
                mantra_data::compile_event_document(&document).unwrap(),
            )
        };
        assert!(
            matrix.0.fixed_parameter_ids.len() + matrix.0.eta_dimension()
                <= crate::carrier::SECOND_ORDER_FIXED_MAX
        );
        assert!(lane_form(&matrix.0).is_some());
        for (name, (plan, population), in_lanes) in [
            ("one compartment", &basic, [6, 7, 7]),
            ("a covariate-bound plan", &covariate, [6, 7, 7]),
            ("two compartments", &two, [6, 7, 7]),
            ("three compartments", &three, [0, 0, 0]),
            ("a matrix exponential", &matrix, [0, 0, 0]),
        ] {
            let (plans, _) = bound(plan, population);
            let (subject, model) = (&population.subjects[1], &plans[1]);
            let points: Vec<Vec<f64>> = (0..7)
                .map(|point| {
                    (0..plan.eta_dimension())
                        .map(|i| 0.11 * point as f64 - 0.07 * (i as f64 + 1.0))
                        .collect()
                })
                .collect();
            let etas: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
            let single: Vec<String> = etas
                .iter()
                .map(|eta| {
                    shown(&crate::conditional_nll_joint_gradient_hessian(
                        model, subject, eta, solver,
                    ))
                })
                .collect();
            // Control: the points differ, so a point given its neighbour's lane would show.
            let distinct: BTreeSet<&String> = single.iter().collect();
            assert_eq!(distinct.len(), single.len(), "{name}");
            assert!(!single[0].starts_with("error"), "{name}: {}", single[0]);

            for (lanes, expected) in [2, 4, 8].into_iter().zip(in_lanes) {
                let (laned, computed) = prepared::region(&population.subjects, Some(1), || {
                    // A population-level lane pass builds the columns a point's pass reads.
                    prepared::columns_in_force(&population.subjects);
                    conditional_nll_joint_gradient_hessians_at(model, subject, &etas, lanes, solver)
                })
                .unwrap();
                assert_eq!(computed, expected, "{name}: {lanes} lanes");
                let laned: Vec<String> = laned.iter().map(shown).collect();
                assert_eq!(laned, single, "{name}: {lanes} lanes");
            }
            // With no columns built, with no lanes asked for and with one point, every point is
            // the per-subject function's.
            let unlaned = [
                conditional_nll_joint_gradient_hessians_at(model, subject, &etas, 4, solver),
                prepared::region(&population.subjects, Some(1), || {
                    conditional_nll_joint_gradient_hessians_at(model, subject, &etas, 4, solver)
                })
                .unwrap(),
                prepared::region(&population.subjects, Some(1), || {
                    prepared::columns_in_force(&population.subjects);
                    conditional_nll_joint_gradient_hessians_at(model, subject, &etas, 1, solver)
                })
                .unwrap(),
            ];
            for (laned, computed) in unlaned {
                assert_eq!(computed, 0, "{name}");
                assert_eq!(
                    laned.iter().map(shown).collect::<Vec<_>>(),
                    single,
                    "{name}"
                );
            }
            let (one, computed) = prepared::region(&population.subjects, Some(1), || {
                prepared::columns_in_force(&population.subjects);
                conditional_nll_joint_gradient_hessians_at(model, subject, &etas[..1], 8, solver)
            })
            .unwrap();
            assert_eq!((shown(&one[0]), computed), (single[0].clone(), 0), "{name}");

            // The same subject under several plans, as the classes of a mixture are: here the
            // plans other subjects' covariates bind, each at its own point, to fourth order and
            // to third. The fourth-order carrier has a lane form at every width.
            // Each seat's plan also has residual parameters of its own, which the composition
            // of a derivative reads from the seat's plan and not from the kernel pass.
            let seat_plans: Vec<ExecutableModelPlan> = plans
                .iter()
                .cycle()
                .skip(2)
                .take(5)
                .enumerate()
                .map(|(seat, plan)| {
                    let shifted: Vec<f64> = plan
                        .residual_log_coordinates()
                        .iter()
                        .map(|coordinate| coordinate + 0.05 * seat as f64)
                        .collect();
                    plan.with_residual_log_coordinates(&shifted).unwrap()
                })
                .collect();
            let seats: Vec<(&ExecutableModelPlan, &[f64])> = seat_plans
                .iter()
                .zip(&etas)
                .map(|(plan, eta)| (plan, *eta))
                .collect();
            for (max_order, grading) in [(4, GradingPolicy::Hessian), (3, GradingPolicy::Gradient)]
            {
                let single: Vec<String> = seats
                    .iter()
                    .map(|&(plan, eta)| {
                        crate::conditional_nll_joint_derivatives(
                            plan, subject, eta, max_order, grading, solver,
                        )
                        .map_or_else(|error| format!("error: {error}"), |dual| shown_dual(&dual))
                    })
                    .collect();
                let distinct: BTreeSet<&String> = single.iter().collect();
                assert_eq!(distinct.len(), single.len(), "{name}");
                assert!(!single[0].starts_with("error"), "{name}: {}", single[0]);
                // Five seats are two pairs and one, a four and one, or one five.
                for (lanes, expected) in [(2, 4), (4, 4), (8, 5), (1, 0)] {
                    let (laned, computed) = prepared::region(&population.subjects, Some(1), || {
                        assert!(build_columns(&population.subjects));
                        conditional_nll_joint_derivatives_at(
                            subject, &seats, max_order, grading, lanes, solver,
                        )
                    })
                    .unwrap();
                    assert_eq!(
                        computed, expected,
                        "{name}: order {max_order}, {lanes} lanes"
                    );
                    let laned: Vec<String> = laned
                        .iter()
                        .map(|result| match result {
                            Ok(dual) => shown_dual(dual),
                            Err(error) => format!("error: {error}"),
                        })
                        .collect();
                    assert_eq!(laned, single, "{name}: order {max_order}, {lanes} lanes");
                }
            }
        }
    }

    /// The capability table says what the kernels do: a row has a lane form exactly when its
    /// kernel is stepped, the dose records it lists are the ones its lane pass executes, and a
    /// fixture of every kernel lands in the row for its kind.
    #[test]
    fn the_capability_table_is_what_the_kernels_execute() {
        use crate::kernel_steps::{bolus_only, mammillary, matrix_exponential, one_compartment};
        use crate::prepared::RecordKind;
        let kinds = [
            RecordKind::Dose,
            RecordKind::Reset,
            RecordKind::AnalysisProbe,
            RecordKind::BolusDose,
            RecordKind::ExtravascularDose,
            RecordKind::InfusionStart,
            RecordKind::InfusionStop,
            RecordKind::ExtravascularInfusionStart,
            RecordKind::ExtravascularInfusionStop,
        ];
        for row in &LANE_CAPABILITIES {
            assert_eq!(
                row.form.is_some(),
                row.readiness == LaneReadiness::Stepped,
                "{} ({})",
                row.kernel,
                row.plans
            );
            let executes: fn(RecordKind) -> bool = match row.form {
                Some(LaneForm::OneCompartment) => one_compartment::lane_executable,
                Some(LaneForm::Mammillary) => mammillary::lane_executable,
                Some(LaneForm::BolusOnly) => bolus_only::lane_executable,
                Some(LaneForm::MatrixExponential) => matrix_exponential::lane_executable,
                None => |_| false,
            };
            for kind in kinds {
                assert_eq!(
                    executes(kind),
                    row.doses_in_lanes.contains(&kind.name()),
                    "{} ({}): {}",
                    row.kernel,
                    row.plans,
                    kind.name()
                );
            }
            // Every lane pass reads out at an observation.
            assert_eq!(executes(RecordKind::Observation), row.form.is_some());
        }

        let row_of = |model: &[u8]| {
            let plan = load_model_package(model)
                .unwrap()
                .package
                .compile()
                .unwrap();
            let row = lane_capability(&plan);
            (row.kernel, row.plans, lane_form(&plan).is_some())
        };
        let fixture =
            |name: &str| std::fs::read(format!("../../fixtures/{name}.model.json")).unwrap();
        for (name, kernel, plans, in_lanes) in [
            (
                "one_compartment_oral",
                "one_compartment_linear",
                "all",
                true,
            ),
            (
                "mammillary_two_compartment",
                "mammillary_linear",
                "central dosing, depots, and route sets of those",
                true,
            ),
            (
                "mammillary_multi_route_depot",
                "mammillary_linear",
                "central dosing, depots, and route sets of those",
                true,
            ),
            (
                "mammillary_k0ka",
                "mammillary_linear",
                "an absorption model",
                false,
            ),
            (
                "mammillary_multi_route_absorption",
                "mammillary_linear",
                "an absorption model",
                false,
            ),
            (
                "one_compartment_michaelis_menten_multi_dose",
                "one_compartment_michaelis_menten",
                "all",
                true,
            ),
            (
                "one_compartment_zero_order_elimination_multi_dose",
                "one_compartment_zero_order_elimination",
                "all",
                true,
            ),
            (
                "one_compartment_transit_fixed_n",
                "transit_absorption_linear",
                "all",
                false,
            ),
            (
                "two_compartment_matrix_exponential",
                "matrix_exponential",
                "all",
                true,
            ),
            (
                "parent_metabolite_multi_route",
                "matrix_exponential",
                "all",
                true,
            ),
            (
                "generic_ode_multi_route",
                "generic_ode",
                "proved affine in its state (the matrix-exponential backend, issue #139)",
                false,
            ),
            (
                "one_compartment_iv_bolus_michaelis_menten",
                "generic_ode",
                "integrated (not proved affine in its state, or kept on the integrator)",
                false,
            ),
        ] {
            assert_eq!(row_of(&fixture(name)), (kernel, plans, in_lanes), "{name}");
        }
    }

    /// Subjects whose bound plans store one kernel seed differently do not share a lane pass.
    /// A categorical level can bind an individual parameter to a literal in one subject and to a
    /// fixed effect in another. The fourth-order carrier stores a literal another way than a
    /// seeded parameter, and a lane carrier has one shape for all its lanes: such subjects in
    /// one lane pass used to stop the run on that carrier's assertion. Each lane pass now takes
    /// the subjects stored as its first, and the others run per subject.
    #[test]
    fn subjects_whose_plans_store_a_seed_differently_are_not_laned_together() {
        let model: serde_json::Value = serde_json::from_str(include_str!(
            "../../../validation/categorical_covariates/fixtures/initial_sex_categorical_ocl.model.json"
        ))
        .unwrap();
        let compact = |json: &str| {
            serde_json::to_string(&serde_json::from_str::<serde_json::Value>(json).unwrap())
                .unwrap()
        };
        // The volume is the fixed effect for one sex and a literal for the other.
        let volume = compact(r#"{"op": "fixed", "id": "V"}"#);
        let by_level = compact(
            r#"{"op": "categorical_condition", "covariate": "SEX", "equal_to": "F",
                "then": {"op": "constant", "value": 21.0},
                "otherwise": {"op": "fixed", "id": "V"}}"#,
        );
        let text = serde_json::to_string(&model).unwrap();
        assert_eq!(text.matches(&volume).count(), 1);
        let plan = load_model_package(text.replace(&volume, &by_level).as_bytes())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let population = mantra_data::compile_event_document(
            &mantra_data::load_event_document(include_bytes!(
                "../../../validation/categorical_covariates/fixtures/population_sex.events.json"
            ))
            .unwrap()
            .document,
        )
        .unwrap();
        let plan =
            covariates::bind_series_backed_covariates(plan, &population.declarations).unwrap();

        // Control: the two sexes do store the volume differently at fourth order, and alike in
        // the fixed-width carriers of the second-order pass, which all 60 subjects share.
        let (plans, etas) = bound(&plan, &population);
        let shapes: BTreeSet<String> = plans
            .iter()
            .zip(&etas)
            .map(|(plan, eta)| {
                let seeding = mantra_model::JointJetSeeding {
                    policy: GradingPolicy::Hessian,
                    fixed_direction: None,
                    max_order: 4,
                };
                let values = plan
                    .joint_higher_order_individual_values_seeded(eta, &seeding)
                    .unwrap();
                format!("{:?}", mantra_model::DualNumber::lane_shape(&values.volume))
            })
            .collect();
        assert_eq!(shapes.len(), 2);

        let subjects = population.subjects.len();
        check_counts(
            "a volume that is a literal at one level",
            &plan,
            &population,
            subjects,
            // Some subjects share lane passes and some do not: neither all nor none.
            &|in_lanes| 0 < in_lanes && in_lanes < subjects,
        );
    }

    /// Issue #362: a pass the per-subject first-order function refuses before its kernel pass
    /// (here a plan with group-level random effects) is refused the same way in a batch and among
    /// one subject's points, and none is taken in lanes.
    #[test]
    fn a_first_order_pass_the_per_subject_function_refuses_is_refused_the_same() {
        let (plan, population) = fixture!(
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json"
        );
        let solver = GenericOdeSolverPolicy::default();
        let (plans, etas) = bound(&plan, &population);
        let passes: Vec<SubjectPass<'_>> = population
            .subjects
            .iter()
            .zip(&plans)
            .zip(&etas)
            .map(|((subject, model), eta)| SubjectPass {
                model,
                subject,
                eta,
            })
            .collect();
        assert!(passes.len() > 1);
        let single: Vec<Vec<String>> = passes
            .iter()
            .map(|pass| {
                shown_first_order(&crate::observation_nll_joint_gradient(
                    pass.model,
                    pass.subject,
                    pass.eta,
                    solver,
                ))
            })
            .collect();
        // Control: every pass is refused.
        assert!(single.iter().all(|shown| shown[0].starts_with("error")));
        let batch = prepared::region(&population.subjects, Some(1), || {
            observation_nll_joint_gradients(&population.subjects, &passes, 2, solver)
        })
        .unwrap();
        assert_eq!(batch.in_lanes, 0);
        for (batched, single) in batch.results.iter().zip(&single) {
            assert_eq!(&shown_first_order(batched), single);
        }
        let points: Vec<&[f64]> = etas.iter().map(Vec::as_slice).collect();
        let (results, in_lanes) = prepared::region(&population.subjects, Some(1), || {
            build_columns(&population.subjects);
            observation_nll_joint_gradients_at(
                &plans[0],
                &population.subjects[0],
                &points,
                2,
                solver,
            )
        })
        .unwrap();
        assert_eq!(in_lanes, 0);
        for (result, eta) in results.iter().zip(&etas) {
            assert_eq!(
                shown_first_order(result),
                shown_first_order(&crate::observation_nll_joint_gradient(
                    &plans[0],
                    &population.subjects[0],
                    eta,
                    solver,
                ))
            );
        }
    }

    #[test]
    fn a_lane_pass_carries_no_more_lanes_than_leave_every_thread_a_task() {
        // (lanes asked, passes on their own, passes sharing each record count, threads) -> lanes.
        for (lanes, single, sharing, threads, expected) in [
            // One thread always has a task, so it gets what was asked.
            (8, 0, &[8][..], 1, 8),
            (2, 0, &[8], 1, 2),
            // Eight passes on four threads: two lanes make four tasks, four lanes only two.
            (8, 0, &[8], 4, 2),
            (8, 0, &[8], 5, 1),
            (8, 0, &[8], 8, 1),
            // Never more than asked, however many passes there are.
            (4, 0, &[300], 8, 4),
            (8, 0, &[300], 8, 8),
            (8, 0, &[60], 8, 8),
            (8, 0, &[48], 8, 4),
            // Record counts do not share a pass, and a pass on its own is a task.
            (8, 0, &[3, 3, 3], 3, 8),
            (8, 0, &[3, 3, 3], 4, 2),
            (8, 6, &[8], 8, 4),
            // Nothing to share is a pass per subject, however many tasks that is.
            (8, 0, &[], 8, 1),
            (8, 40, &[], 1, 1),
        ] {
            assert_eq!(
                width_that_leaves_no_thread_idle(lanes, single, sharing, threads),
                expected,
                "{lanes} lanes, {single} single, {sharing:?}, {threads} threads"
            );
        }

        // In a batch: eight subjects of one record count on eight threads are eight tasks, on
        // four threads four lane passes of two, and the passes are the same either way.
        let (plan, population) = fixture!(
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json"
        );
        assert_eq!(population.subjects.len(), 8);
        let solver = GenericOdeSolverPolicy::default();
        let (plans, etas) = bound(&plan, &population);
        let passes: Vec<SubjectPass<'_>> = population
            .subjects
            .iter()
            .zip(&plans)
            .zip(&etas)
            .map(|((subject, model), eta)| SubjectPass {
                model,
                subject,
                eta,
            })
            .collect();
        let batch = |threads: usize| {
            prepared::region(&population.subjects, Some(threads), || {
                joint_higher_order_sensitivities(
                    &population.subjects,
                    &passes,
                    4,
                    GradingPolicy::Hessian,
                    None,
                    8,
                    solver,
                )
            })
            .unwrap()
        };
        let (one, four, eight) = (batch(1), batch(4), batch(8));
        assert_eq!((one.in_lanes, four.in_lanes, eight.in_lanes), (8, 8, 0));
        for ((one, four), eight) in one.results.iter().zip(&four.results).zip(&eight.results) {
            assert!(one.is_ok());
            assert_eq!(shown_higher(one), shown_higher(four));
            assert_eq!(shown_higher(one), shown_higher(eight));
        }
    }
}
