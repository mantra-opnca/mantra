//! A native Tsitouras 5(4) stepper over a jet-valued state (issue #434):
//! `GenericOdeSolverMethod::Tsit45Jet`, a declared method of a `generic_ode`'s integrator.
//!
//! The explicit seven-stage method diffsol's `tsit45` runs (Tsitouras 2011, with its fourth-order
//! continuous extension), written over [`mantra_model::DualNumber`]'s own arithmetic on a state
//! held at the physical width, one jet per compartment, as [`crate::rodas4_jet`] holds its own.
//! Every decision reads the state's value alone: the step's error test, the starting step and the
//! budget. A derivative is then carried along the steps the value chose, and is the derivative of
//! the computed solution: the steps do not depend on what a jet carries, so the value, first-,
//! second-, third- and fourth-order passes take the same steps, and a pass over a subject's
//! individual values (`crate::factored_joint`) takes the steps the pass over the joint coordinate
//! takes. diffsol's steppers test the derivative slots too, so their steps follow a carrier's
//! width (issue #435's finding, and the reason the factored pass refused them).
//!
//! An explicit method has no Jacobian and no linear solve: a step is seven right-hand-side
//! evaluations (six after the first, the last stage being the next step's first) and a few
//! linear combinations, straight-line code over the carrier, which a fixed-width stack jet and a
//! recorded program take as they are. On a stiff system it takes many steps or exhausts its
//! budget, and fails by name; it is never switched to another method.
//!
//! The derivative slots' own accuracy is not controlled: a derivative is as good as the value's
//! steps make it, as under `rodas4_jet` and under `--generic-ode-sensitivity-error excluded`.
use std::collections::BTreeMap;
use std::sync::LazyLock;

use mantra_model::{
    DualNumber, ExecutableModelPlan, FirstOrderFixed, FlatCarrier, SecondOrderFixed,
};
use mantra_types::{math, MantraError, OdeSolverFailureKind, Result, SemanticId};

use crate::explicit_flat::{ExplicitTableau, FlatJet, FlatOutcome, FlatRhs};
use crate::kernel_program::tape_program::TapeProgram;
use crate::rodas4::MIN_RELATIVE_STEP;
use crate::rodas4_jet::{
    evaluate_jet_rhs_into, HigherOrderProgram, JetRhsLeaves, LeafCursor, LeafProgram, RhsProgram,
};
use crate::telemetry;

/// The method's stages, the last at the step's end (first same as last).
const STAGES: usize = 7;

/// `1 / (q + 1)` for the embedded fourth-order estimate's error, the exponent of the step-size
/// controller and of the starting step.
const ERROR_EXPONENT: f64 = 0.2;

/// The controller's bounds on one step's change of size (Hairer, Norsett and Wanner, *Solving
/// ODEs I*, II.4: `dopri5`'s `facmin`, `facmax` and `safe`).
const SHRINK_LIMIT: f64 = 0.2;
const GROWTH_LIMIT: f64 = 10.0;
const SAFETY: f64 = 0.9;

/// The Tsitouras 5(4) tableau with its continuous extension, the coefficients diffsol's
/// `Tableau::tsit45` holds, the first column of `a` formed as it forms it (`c_i` less the rest of
/// the row, summed in column order).
struct Tableau {
    c: [f64; STAGES],
    /// The last row is the fifth-order weights `b` (the last stage's zero), so the last stage's
    /// point is the step's new state.
    a: [[f64; STAGES]; STAGES],
    /// The weights of the error estimate, the fifth- less the fourth-order solution.
    d: [f64; STAGES],
    /// The continuous extension: stage `i`'s weight at `theta` is `sum_p beta[i][p] theta^(p+1)`.
    beta: [[f64; 4]; STAGES],
}

static TSIT5: LazyLock<Tableau> = LazyLock::new(|| {
    let c = [0.0, 0.161, 0.327, 0.9, 0.980_025_540_904_509_7, 1.0, 1.0];
    let b = [
        0.096_460_766_818_065_23,
        0.01,
        0.479_889_650_414_499_6,
        1.379_008_574_103_742,
        -3.290_069_515_436_081,
        2.324_710_524_099_774,
        0.0,
    ];
    let d = [
        -0.001_780_011_052_225_777,
        -0.000_816_434_459_656_746_9,
        0.007_880_878_010_261_995,
        -0.144_711_007_173_262_9,
        0.582_357_165_452_555_2,
        -0.458_082_105_929_186_97,
        0.015_151_515_151_515_152,
    ];
    let mut a = [[0.0; STAGES]; STAGES];
    a[2][1] = 0.335_480_655_492_357;
    a[3][1] = -6.359_448_489_975_075;
    a[4][1] = -11.748_883_564_062_83;
    a[5][1] = -12.920_969_317_847_11;
    a[3][2] = 4.362_295_432_869_581;
    a[4][2] = 7.495_539_342_889_836;
    a[5][2] = 8.159_367_898_576_159;
    a[4][3] = -0.092_495_066_361_755_25;
    a[5][3] = -0.071_584_973_281_401;
    a[5][4] = -0.028_269_050_394_068_38;
    for i in 1..STAGES {
        let mut rest = 0.0;
        for entry in &a[i][1..i] {
            rest += entry;
        }
        a[i][0] = c[i] - rest;
    }
    a[STAGES - 1][..(STAGES - 1)].copy_from_slice(&b[..(STAGES - 1)]);
    let beta = [
        [
            1.0,
            -2.763_706_197_274_83,
            2.913_255_461_821_91,
            -1.053_088_497_729_02,
        ],
        [0.0, 0.1317, -0.2234, 0.1017],
        [
            0.0,
            3.930_296_236_894_75,
            -5.941_033_872_131_5,
            2.490_627_285_651_25,
        ],
        [
            0.0,
            -12.411_077_166_933_7,
            30.338_188_630_282_3,
            -16.548_102_889_244_9,
        ],
        [
            0.0,
            37.509_313_416_511,
            -88.178_904_894_766_4,
            47.379_521_962_819_3,
        ],
        [
            0.0,
            -27.896_526_289_197_3,
            65.091_894_674_793_7,
            -34.870_657_861_496_6,
        ],
        [0.0, 1.5, -4.0, 2.5],
    ];
    Tableau { c, a, d, beta }
});

/// The tableau as [`crate::explicit_flat`]'s drive steps it: the same numbers.
static TSIT5_FLAT: LazyLock<ExplicitTableau> = LazyLock::new(|| ExplicitTableau {
    stages: STAGES,
    c: TSIT5.c.to_vec(),
    a: (0..STAGES).map(|i| TSIT5.a[i][..i].to_vec()).collect(),
    b: TSIT5.a[STAGES - 1][..STAGES - 1].to_vec(),
    first_same_as_last: true,
    d: TSIT5.d.to_vec(),
    error_exponent: ERROR_EXPONENT,
    beta: Some(TSIT5.beta.iter().map(|row| row.to_vec()).collect()),
    name: "tsit45_jet",
});

/// `y + sum_j (h w_j) k_j` over the stages whose weight is not zero, in stage order.
fn combine<T: DualNumber>(y: &[T], stages: &[Vec<T>], weights: &[f64], h: f64) -> Vec<T> {
    let mut out = Vec::new();
    combine_into(&mut out, &mut Vec::new(), y, stages, weights, h, &mut None);
    out
}

/// [`combine`] written into `out`. Its jets, which `spare` holds while they are rewritten, and
/// `term`, which holds each scaled term, are reused where they have the shape of the jets written
/// (`duplicate_into` then `scale_owned`, the arithmetic `scale` runs on a copy): the same values,
/// with no allocation once the buffers hold jets of the drive's shape.
fn combine_into<T: DualNumber>(
    out: &mut Vec<T>,
    spare: &mut Vec<T>,
    y: &[T],
    stages: &[Vec<T>],
    weights: &[f64],
    h: f64,
    term: &mut Option<T>,
) {
    std::mem::swap(out, spare);
    out.clear();
    let mut held = spare.drain(..);
    for (i, start) in y.iter().enumerate() {
        let mut sum = match held.next() {
            Some(buffer) => start.duplicate_into(buffer),
            None => start.clone(),
        };
        for (stage, weight) in stages.iter().zip(weights) {
            if *weight != 0.0 {
                let scaled = match term.take() {
                    Some(buffer) => stage[i].duplicate_into(buffer),
                    None => stage[i].clone(),
                }
                .scale_owned(h * weight);
                sum = sum.add_owned(&scaled);
                *term = Some(scaled);
            }
        }
        out.push(sum);
    }
}

/// One accepted step, read for the continuous extension at the targets inside it.
struct AcceptedStep<'a, T> {
    start: f64,
    h: f64,
    y_start: &'a [T],
    stages: &'a [Vec<T>],
}

impl<T: DualNumber> AcceptedStep<'_, T> {
    /// The state at `t` inside the step: `y0 + sum_i (h b_i(theta)) k_i`.
    fn interpolate(&self, t: f64) -> Vec<T> {
        let theta = (t - self.start) / self.h;
        let weights: Vec<f64> = TSIT5
            .beta
            .iter()
            .map(|row| {
                let mut power = theta;
                let mut weight = 0.0;
                for coefficient in row {
                    weight += coefficient * power;
                    power *= theta;
                }
                weight
            })
            .collect();
        combine(self.y_start, self.stages, &weights, self.h)
    }

    /// The value at `t` inside the step, by the continuous extension's own arithmetic.
    fn interpolate_value(&self, t: f64) -> Vec<f64> {
        self.interpolate(t).iter().map(DualNumber::value).collect()
    }
}

/// The weighted root-mean-square norm of the step's error estimate, from the values alone.
fn error_norm<T: DualNumber>(
    y: &[T],
    y_new: &[T],
    stages: &[Vec<T>],
    h: f64,
    rtol: f64,
    atol: &[f64],
) -> f64 {
    let n = y.len();
    if n == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0;
    for i in 0..n {
        let mut estimate = 0.0;
        for (stage, weight) in stages.iter().zip(&TSIT5.d) {
            estimate += h * weight * stage[i].value();
        }
        let scale = atol[i] + rtol * y[i].value().abs().max(y_new[i].value().abs());
        let e = estimate / scale;
        sum_sq += e * e;
    }
    (sum_sq / n as f64).sqrt()
}

/// The explicit pair a jet drive steps (issue #437): `Tsit45Jet`'s Tsitouras 5(4), or
/// `Vern7Jet`'s Verner 7(6), which has no carrier drive of its own and runs over entries only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExplicitPair {
    Tsit5,
    Vern7,
}

impl ExplicitPair {
    /// The pair of an explicit jet method; `None` for every other method.
    pub(crate) fn of(method: mantra_model::GenericOdeSolverMethod) -> Option<Self> {
        use mantra_model::GenericOdeSolverMethod as M;
        match method {
            M::Tsit45Jet => Some(Self::Tsit5),
            M::Vern7Jet => Some(Self::Vern7),
            M::Bdf | M::Auto | M::Tsit45 | M::Esdirk34 | M::Rodas4 | M::Rodas4Jet => None,
        }
    }

    pub(crate) fn tableau(self) -> &'static ExplicitTableau {
        match self {
            Self::Tsit5 => &TSIT5_FLAT,
            Self::Vern7 => &crate::explicit_flat::VERN7,
        }
    }

    pub(crate) fn method_name(self) -> &'static str {
        match self {
            Self::Tsit5 => "GenericOdeSolverMethod::Tsit45Jet",
            Self::Vern7 => "GenericOdeSolverMethod::Vern7Jet",
        }
    }
}

/// Advances a physical-width jet-valued state from `y0` at `base_time` through every one of
/// `targets` (absolute, ascending, none before `base_time`), one state per target. Its signature
/// is [`crate::rodas4_jet::drive_rodas4_jet_run`]'s with the value-only solve's watcher: `dense`,
/// when given, is shown every accepted step with its continuous extension (the segment's `begin`
/// is the caller's).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_tsit45_jet_run<T: FlatJet>(
    pair: ExplicitPair,
    split: bool,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<T>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<Vec<T>>> {
    if pair == ExplicitPair::Vern7 || split {
        return drive_flat_first(
            pair,
            split,
            plan,
            compartments,
            fixed,
            random,
            continuous,
            infusion_rates,
            y0,
            base_time,
            targets,
            rtol,
            atol,
            solve_order,
            budget,
            dense,
            None,
        );
    }
    drive_with_program(
        plan,
        compartments,
        fixed,
        random,
        continuous,
        infusion_rates,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
        dense,
        None,
    )
}

/// [`drive_tsit45_jet_run`] with the right-hand-side tape's recorded program, where one is in
/// force, tried before each walk.
#[allow(clippy::too_many_arguments)]
fn drive_with_program<T: DualNumber>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<T>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    mut dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
    program: Option<Box<dyn RhsProgram<T>>>,
) -> Result<Vec<Vec<T>>> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    // The jet right-hand side carries no transit input: an explicit error, never a solve that
    // leaves it out.
    if let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel {
        if matches!(
            ode.dosing,
            mantra_model::CompiledGenericOdeDosing::Transit { .. }
        ) {
            return Err(MantraError::Unsupported(
                "GenericOdeSolverMethod::Tsit45Jet does not support transit dosing: its jet \
right-hand side carries no transit input; select Bdf, Esdirk34, or Tsit45 instead"
                    .into(),
            ));
        }
    }
    let watched = crate::explicit_watch::WatchedDrive::begin(budget)?;
    let t_stop = *targets.last().expect("non-empty targets");
    let n = compartments.len();
    let dimension = crate::rodas4_jet::jet_dimension(&y0, fixed, random);
    let fixed_at_start;
    let fixed = if continuous.is_empty() {
        fixed
    } else {
        let mut map = fixed.clone();
        for (id, interpolator) in continuous {
            map.insert(
                id.clone(),
                T::constant(interpolator.value_at(base_time), dimension),
            );
        }
        fixed_at_start = map;
        &fixed_at_start
    };

    let leaves = JetRhsLeaves::resolve(plan, compartments, fixed, random, continuous)
        .map(|leaves| leaves.with_program(program));
    let mut scratch: Vec<T> = Vec::new();
    let mut rhs_evaluations: u64 = 0;
    let mut rhs = |y: &[T], t: f64, out: &mut Vec<T>| {
        rhs_evaluations += 1;
        evaluate_jet_rhs_into(
            plan,
            compartments,
            fixed,
            random,
            continuous,
            leaves.as_ref(),
            &mut scratch,
            infusion_rates,
            dimension,
            y,
            t,
            out,
        );
    };

    let tableau = &*TSIT5;
    let mut accepted_steps: u64 = 0;
    let mut rejected_attempts: u64 = 0;
    let steps = || -> Result<Vec<Vec<T>>> {
        let mut results = Vec::with_capacity(targets.len());
        let mut y = y0;
        let mut t = base_time;
        let mut next_target = 0usize;
        // Every buffer a step writes, kept across steps: the stages (the first is the last
        // step's last, the method being first-same-as-last), the point a stage is evaluated at,
        // the new state, and `combine_into`'s.
        let mut stages: Vec<Vec<T>> = (0..STAGES).map(|_| Vec::new()).collect();
        let mut point: Vec<T> = Vec::new();
        let mut y_new: Vec<T> = Vec::new();
        let mut spare: Vec<T> = Vec::new();
        let mut term: Option<T> = None;
        rhs(&y, t, &mut stages[0]);
        let value = |v: &[T]| -> Vec<f64> { v.iter().map(DualNumber::value).collect() };
        let mut h = crate::rodas4::starting_step_of_order(
            &value(&y),
            &value(&stages[0]),
            |h| {
                let y1: Vec<T> = y
                    .iter()
                    .zip(&stages[0])
                    .map(|(a, b)| a.add(&b.scale(h)))
                    .collect();
                let mut f1 = Vec::new();
                rhs(&y1, t + h, &mut f1);
                value(&f1)
            },
            t_stop - base_time,
            rtol,
            atol,
            ERROR_EXPONENT,
        );
        let mut covered = crate::step_trace::is_tracing().then(Vec::new);
        let mut paced_from = 0.0;

        while t < t_stop {
            accepted_steps += 1;
            if accepted_steps as usize > budget {
                return Err(MantraError::OdeSolverFailure {
                    kind: OdeSolverFailureKind::StepBudgetExceeded,
                    message: format!(
                        "tsit45_jet solve exceeded the {budget}-step budget without reaching \
                         the target time{}",
                        crate::ode::algebraic_note()
                    ),
                });
            }
            let min_h = (t_stop - t) * MIN_RELATIVE_STEP;
            let mut rejects_left = budget;
            let mut rejected_here = false;
            h = h.min(t_stop - t);
            let (step_h, next_h) = loop {
                if h < min_h {
                    return Err(MantraError::OdeSolverFailure {
                        kind: OdeSolverFailureKind::MinimumStepSizeReached,
                        message: format!(
                            "tsit45_jet step size underflowed below {min_h:e} at t={t} without \
                             an acceptable local error{}",
                            crate::ode::algebraic_note()
                        ),
                    });
                }
                for stage in 1..STAGES {
                    combine_into(
                        &mut point,
                        &mut spare,
                        &y,
                        &stages[..stage],
                        &tableau.a[stage][..stage],
                        h,
                        &mut term,
                    );
                    rhs(&point, t + tableau.c[stage] * h, &mut stages[stage]);
                }
                // The last stage's point is the new state: its row of `a` is `b`, whose last
                // weight is zero, so the same terms in the same order.
                std::mem::swap(&mut y_new, &mut point);
                let norm =
                    crate::step_trace::error_norm(error_norm(&y, &y_new, &stages, h, rtol, atol));
                // A non-finite norm is a rejection at the largest shrink.
                let factor = if !norm.is_finite() {
                    SHRINK_LIMIT
                } else if norm == 0.0 {
                    GROWTH_LIMIT
                } else {
                    (SAFETY * math::powf(norm, -ERROR_EXPONENT)).clamp(SHRINK_LIMIT, GROWTH_LIMIT)
                };
                if norm <= 1.0 {
                    // No growth on the step after a rejection (`dopri5`).
                    let factor = if rejected_here {
                        factor.min(1.0)
                    } else {
                        factor
                    };
                    break (h, h * factor);
                }
                rejected_attempts += 1;
                rejected_here = true;
                crate::step_trace::record_rejected_trial(y_new.len(), |i| y_new[i].value());
                if rejects_left == 0 {
                    return Err(MantraError::OdeSolverFailure {
                        kind: OdeSolverFailureKind::NonlinearSolverDiverged,
                        message: format!(
                            "tsit45_jet exceeded its per-solve rejected-step budget at t={t} \
                             (last weighted error norm {norm:e}){}",
                            crate::ode::algebraic_note()
                        ),
                    });
                }
                rejects_left -= 1;
                h *= factor;
            };
            let step = AcceptedStep {
                start: t,
                h: step_h,
                y_start: &y,
                stages: &stages,
            };
            let end = if step_h == t_stop - t {
                t_stop
            } else {
                t + step_h
            };
            crate::step_trace::record_accepted_state(end, n, |i| y_new[i].value());
            if let Some(watch) = dense.as_mut() {
                watch.step(step.start, end, &mut |at| Ok(step.interpolate_value(at)))?;
            }
            while next_target < targets.len() && targets[next_target] <= end {
                let target = targets[next_target];
                let state = if target == end {
                    y_new.clone()
                } else {
                    step.interpolate(target)
                };
                crate::step_trace::record_output_state(target, n, |i| state[i].value());
                results.push(state);
                if let Some(covered) = covered.as_mut() {
                    covered.push(accepted_steps + rejected_attempts);
                }
                next_target += 1;
            }
            stages.swap(0, STAGES - 1);
            std::mem::swap(&mut y, &mut y_new);
            t = end;
            h = next_h;
            watched.look(
                &mut paced_from,
                accepted_steps,
                t - base_time,
                t_stop - base_time,
            )?;
        }

        if let Some(attempts_at_target) = covered {
            crate::step_trace::record(crate::step_trace::RunTrace {
                order: solve_order,
                base_time,
                targets: targets.to_vec(),
                attempts_at_target,
                accepted: accepted_steps,
                rejected: rejected_attempts,
            });
        }
        debug_assert_eq!(next_target, targets.len());
        Ok(results)
    };
    let result = steps();
    watched.end(&result);

    telemetry::record_segment_solve(
        solve_order,
        n,
        targets.len(),
        telemetry::SegmentSolveStatistics {
            steps: accepted_steps,
            error_test_failures: rejected_attempts,
            newton_iterations: 0,
            newton_failures: 0,
            linear_solver_setups: 0,
            linear_solver_setups_from_convergence_fail: 0,
            linear_solver_setups_from_error_test_fail: 0,
            rhs_evaluations,
            jacobian_evaluations: 0,
            jacobian_products: 0,
            back_solves: 0,
            domain_rollbacks: 0,
            failure: result.as_ref().err().map(crate::ode::failure_kind),
        },
        0,
    );
    result
}

/// Whether the component's doses enter by a transit input, which no jet right-hand side carries.
fn has_transit(plan: &ExecutableModelPlan) -> bool {
    matches!(
        &plan.kernel,
        mantra_model::CompiledComponent::GenericOde(ode)
            if matches!(ode.dosing, mantra_model::CompiledGenericOdeDosing::Transit { .. })
    )
}

/// The Tsitouras drive over the state's entries, where the right-hand side's recorded program
/// is in force and takes the leaves that vary in time (`crate::explicit_flat`, issue #437): the same steps
/// and the same bits, with every stage combination a loop over contiguous entries. Where a
/// derivative takes another layout than the state's, the carrier drive solves from the start.
/// Reads its leaves by `fixed` and `random`, so that a caller on another carrier converts what the
/// tape reads and not two whole maps per segment (issue #448). `Err` holds the program, for the
/// caller's own drive, where this one does not apply.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn drive_entries<T: FlatJet>(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    mut fixed: impl FnMut(&SemanticId) -> Option<T>,
    random: impl FnMut(&SemanticId) -> Option<T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: &[T],
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
    program: Option<Box<dyn RhsProgram<T>>>,
) -> std::result::Result<Result<Vec<Vec<T>>>, Option<Box<dyn RhsProgram<T>>>> {
    let Some(dimension) = y0.first().map(DualNumber::dimension) else {
        return Err(program);
    };
    if program.is_none() || targets.is_empty() || has_transit(plan) {
        return Err(program);
    }
    // A leaf that varies in time takes its value at the solve's start, as the carrier drive has
    // it; the leaves read it at each stage's time.
    let fixed = |id: &SemanticId| match continuous.get(id) {
        Some(interpolator) => Some(T::constant(interpolator.value_at(base_time), dimension)),
        None => fixed(id),
    };
    let Some(leaves) =
        JetRhsLeaves::resolve_from(plan, compartments, fixed, random, continuous, dimension)
    else {
        return Err(program);
    };
    let leaves = leaves.with_program(program);
    if leaves.takes_entries() {
        // The drive reads its leaves, and the maps nowhere, where they take entries.
        let unread = BTreeMap::new();
        let problem = FlatRhs {
            plan,
            compartments,
            fixed: &unread,
            random: &unread,
            continuous,
            leaves: Some(&leaves),
            infusion_rates,
            dimension,
            split: None,
        };
        if let FlatOutcome::Solved(result) = crate::explicit_flat::drive(
            &TSIT5_FLAT,
            &problem,
            y0,
            base_time,
            targets,
            rtol,
            atol,
            solve_order,
            budget,
            dense,
        ) {
            return Ok(result);
        }
    }
    Err(leaves.into_program())
}

/// [`drive_entries`] where it applies, and otherwise [`drive_on_maps`], for jets already on the
/// carrier the drive runs on.
#[allow(clippy::too_many_arguments)]
fn drive_flat_first<T: FlatJet>(
    pair: ExplicitPair,
    split: bool,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<T>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    mut dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
    mut program: Option<Box<dyn RhsProgram<T>>>,
) -> Result<Vec<Vec<T>>> {
    if pair == ExplicitPair::Tsit5 && !split {
        match drive_entries(
            plan,
            compartments,
            LeafCursor::new(fixed).reading(T::clone),
            LeafCursor::new(random).reading(T::clone),
            continuous,
            infusion_rates,
            &y0,
            base_time,
            targets,
            rtol,
            atol,
            solve_order,
            budget,
            crate::model_events_detect::again(&mut dense),
            program,
        ) {
            Ok(result) => return result,
            Err(unused) => program = unused,
        }
    }
    drive_on_maps(
        pair,
        split,
        plan,
        compartments,
        fixed,
        random,
        continuous,
        infusion_rates,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
        dense,
        program,
    )
}

/// The drives over whole maps: [`drive_flat_only`] for `Vern7Jet` and the affine split, and
/// otherwise [`drive_with_program`] on the carriers, for a solve [`drive_entries`] does not take.
#[allow(clippy::too_many_arguments)]
fn drive_on_maps<T: FlatJet>(
    pair: ExplicitPair,
    split: bool,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<T>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
    program: Option<Box<dyn RhsProgram<T>>>,
) -> Result<Vec<Vec<T>>> {
    let transit = has_transit(plan);
    if pair == ExplicitPair::Vern7 || split {
        return drive_flat_only(
            pair,
            split,
            plan,
            compartments,
            fixed,
            random,
            continuous,
            infusion_rates,
            &y0,
            base_time,
            targets,
            rtol,
            atol,
            solve_order,
            budget,
            dense.is_some(),
            transit,
            program,
        );
    }
    drive_with_program(
        plan,
        compartments,
        fixed,
        random,
        continuous,
        infusion_rates,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
        dense,
        program,
    )
}

/// The flat drive alone (issue #437): `Vern7Jet`'s, and either pair's under the declared affine
/// split, whose block the drive solves in closed form ([`crate::explicit_flat::SplitForcing`]).
/// Every right-hand side is the recorded program's where one is in force and the carriers' walk
/// otherwise. Refused by name: a dense watcher (`Vern7Jet` has no continuous extension, and a
/// split refuses model events), transit dosing (the jet right-hand side carries no transit input,
/// and a transit input has no split), and a derivative whose layout differs from the state's.
#[allow(clippy::too_many_arguments)]
fn drive_flat_only<T: FlatJet>(
    pair: ExplicitPair,
    split: bool,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: &[T],
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    dense: bool,
    transit: bool,
    program: Option<Box<dyn RhsProgram<T>>>,
) -> Result<Vec<Vec<T>>> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    if split && (transit || dense) {
        return Err(MantraError::Unsupported(if transit {
            "the affine_split backend (`--generic-ode-backend affine_split`) does not run transit \
dosing: a transit input has no feed-forward affine block"
                .into()
        } else {
            "the affine_split backend (`--generic-ode-backend affine_split`) does not run a plan \
with model events; select `--generic-ode-backend auto` or `integrator`"
                .into()
        }));
    }
    if transit {
        return Err(MantraError::Unsupported(
            "GenericOdeSolverMethod::Vern7Jet does not support transit dosing: its jet \
right-hand side carries no transit input; select Bdf, Esdirk34, or Tsit45 instead"
                .into(),
        ));
    }
    if dense {
        return Err(MantraError::Unsupported(
            "GenericOdeSolverMethod::Vern7Jet has no continuous extension, so it cannot locate a \
model event's threshold or decide a guard inside a step; select tsit45_jet or bdf for the \
value-only solve of a plan with model events"
                .into(),
        ));
    }
    let dimension = crate::rodas4_jet::jet_dimension(y0, fixed, random);
    // A leaf that varies in time enters the maps at the solve's start, as the carrier drive has it;
    // the leaves read it at each stage's time.
    let fixed_at_start;
    let fixed = if continuous.is_empty() {
        fixed
    } else {
        let mut map = fixed.clone();
        for (id, interpolator) in continuous {
            map.insert(
                id.clone(),
                T::constant(interpolator.value_at(base_time), dimension),
            );
        }
        fixed_at_start = map;
        &fixed_at_start
    };
    let forcing = if split {
        Some(crate::explicit_flat::SplitForcing::new(
            plan,
            fixed,
            random,
            infusion_rates,
            compartments.len(),
            dimension,
        )?)
    } else {
        None
    };
    let leaves = JetRhsLeaves::resolve(plan, compartments, fixed, random, continuous)
        .map(|leaves| leaves.with_program(program));
    let problem = FlatRhs {
        plan,
        compartments,
        fixed,
        random,
        continuous,
        leaves: leaves.as_ref(),
        infusion_rates,
        dimension,
        split: forcing.as_ref(),
    };
    let tableau: &ExplicitTableau = pair.tableau();
    match crate::explicit_flat::drive(
        tableau,
        &problem,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
        None,
    ) {
        FlatOutcome::Solved(result) => result,
        FlatOutcome::OtherShape => Err(MantraError::Unsupported(format!(
            "{} steps the state's jets as one layout of entries, and this right-hand side returns \
derivatives of another (a third- or fourth-order carrier whose gradings differ from the state's); \
select {} for this order",
            if split {
                "the affine_split backend"
            } else {
                "GenericOdeSolverMethod::Vern7Jet"
            },
            if split {
                "`--generic-ode-backend auto` or `integrator`"
            } else {
                "tsit45_jet or bdf"
            }
        ))),
    }
}

/// The third- and fourth-order drive, with the right-hand-side tape's compiled program over the
/// carrier where one is installed (`kernel_program::higher_order_tapes`, the `mantra` binary),
/// the walk's bits wherever its guards hold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_higher_order(
    pair: ExplicitPair,
    split: bool,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, mantra_model::HigherOrderDual>,
    random: &BTreeMap<SemanticId, mantra_model::HigherOrderDual>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<mantra_model::HigherOrderDual>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
) -> Result<Vec<Vec<mantra_model::HigherOrderDual>>> {
    let program = HigherOrderProgram::for_plan(plan, fixed, random, continuous)
        .map(|program| -> Box<dyn RhsProgram<_>> { Box::new(program) });
    drive_flat_first(
        pair,
        split,
        plan,
        compartments,
        fixed,
        random,
        continuous,
        infusion_rates,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
        None,
        program,
    )
}

/// [`drive_tsit45_jet_run`] on a heap carrier `T`, run on the stack carrier `F` its jets convert
/// to. `F`'s every operation evaluates `T`'s floating-point expressions in the same order
/// (`FirstOrderFixed`'s and `SecondOrderFixed`'s contract and tests), so the results are the heap
/// drive's bits; only where the jets live changes. `program` is the right-hand-side tape's
/// recorded program over `F` (issue #425), where one is in force (the `mantra` binary), the walk's
/// bits wherever its guards hold.
#[allow(clippy::too_many_arguments)]
fn drive_converted<T: DualNumber, F: FlatJet + FlatCarrier<f64> + 'static>(
    pair: ExplicitPair,
    split: bool,
    to: impl Fn(&T) -> F,
    back: impl Fn(&F) -> T,
    program: Option<TapeProgram>,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<T>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
    mut dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<Vec<T>>> {
    let mut program = program.map(|program| -> Box<dyn RhsProgram<F>> {
        Box::new(LeafProgram {
            program,
            push: <F as FlatCarrier<f64>>::push_entries,
            from: <F as FlatCarrier<f64>>::from_entries,
            head: None,
        })
    });
    let start: Vec<F> = y0.iter().map(&to).collect();
    let finish = |raw: Vec<Vec<F>>| -> Vec<Vec<T>> {
        raw.iter()
            .map(|state| state.iter().map(&back).collect())
            .collect()
    };
    if pair == ExplicitPair::Tsit5 && !split {
        match drive_entries(
            plan,
            compartments,
            LeafCursor::new(fixed).reading(&to),
            LeafCursor::new(random).reading(&to),
            continuous,
            infusion_rates,
            &start,
            base_time,
            targets,
            rtol,
            atol,
            solve_order,
            budget,
            crate::model_events_detect::again(&mut dense),
            program,
        ) {
            Ok(result) => return result.map(finish),
            Err(unused) => program = unused,
        }
    }
    let convert = |map: &BTreeMap<SemanticId, T>| -> BTreeMap<SemanticId, F> {
        map.iter()
            .map(|(id, value)| (id.clone(), to(value)))
            .collect()
    };
    let raw = drive_on_maps(
        pair,
        split,
        plan,
        compartments,
        &convert(fixed),
        &convert(random),
        continuous,
        infusion_rates,
        start,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
        dense,
        program,
    )?;
    Ok(finish(raw))
}

/// The value drive on a heap carrier's values alone: [`drive_first_order`] at width 0, whatever
/// derivatives `fixed`, `random` and `y0` carry, which it does not read or copy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_values(
    pair: ExplicitPair,
    split: bool,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, mantra_model::ForwardValue>,
    random: &BTreeMap<SemanticId, mantra_model::ForwardValue>,
    continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    infusion_rates: &[f64],
    y0: Vec<mantra_model::ForwardValue>,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    budget: usize,
    dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<Vec<mantra_model::ForwardValue>>> {
    drive_converted::<mantra_model::ForwardValue, FirstOrderFixed<0>>(
        pair,
        split,
        |jet| FirstOrderFixed {
            value: jet.value,
            derivatives: [],
        },
        FirstOrderFixed::<0>::to_forward,
        TapeProgram::for_plan(plan, 0),
        plan,
        compartments,
        fixed,
        random,
        continuous,
        infusion_rates,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        telemetry::SolveOrder::Value,
        budget,
        dense,
    )
}

/// The width every jet of a drive carries, if they share one.
fn shared_width<'a, T: 'a>(
    jets: impl IntoIterator<Item = &'a T>,
    width: impl Fn(&T) -> usize,
) -> Option<usize> {
    let mut jets = jets.into_iter();
    let first = width(jets.next()?);
    jets.all(|jet| width(jet) == first).then_some(first)
}

/// Generates a heap carrier's entry point: the drive on the stack carrier of the jets' width
/// where they share one of the listed widths, and on the heap carrier otherwise.
macro_rules! stack_entry {
    ($(#[$doc:meta])* $name:ident, $heap:ty, $width:expr, $program:path,
     [$(($n:literal, $stack:ty, $to:expr, $back:expr)),* $(,)?]) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(
            pair: ExplicitPair,
            split: bool,
            plan: &ExecutableModelPlan,
            compartments: &[SemanticId],
            fixed: &BTreeMap<SemanticId, $heap>,
            random: &BTreeMap<SemanticId, $heap>,
            continuous: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
            infusion_rates: &[f64],
            y0: Vec<$heap>,
            base_time: f64,
            targets: &[f64],
            rtol: f64,
            atol: &[f64],
            solve_order: telemetry::SolveOrder,
            budget: usize,
            dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
        ) -> Result<Vec<Vec<$heap>>> {
            match shared_width(fixed.values().chain(random.values()).chain(&y0), $width) {
                $(Some($n) => drive_converted::<$heap, $stack>(
                    pair, split, $to, $back, $program(plan, $n), plan, compartments, fixed, random,
                    continuous, infusion_rates, y0, base_time, targets, rtol, atol, solve_order,
                    budget, dense,
                ),)*
                _ => drive_tsit45_jet_run(
                    pair, split, plan, compartments, fixed, random, continuous, infusion_rates, y0, base_time,
                    targets, rtol, atol, solve_order, budget, dense,
                ),
            }
        }
    };
}

stack_entry!(
    /// The value and first-order drive, on `FirstOrderFixed<N>` up to eight coordinates (a value
    /// pass is width 0).
    drive_first_order,
    mantra_model::ForwardValue,
    |jet: &mantra_model::ForwardValue| jet.derivatives.len(),
    TapeProgram::for_plan,
    [
        (0, FirstOrderFixed<0>, FirstOrderFixed::<0>::from_forward, FirstOrderFixed::<0>::to_forward),
        (1, FirstOrderFixed<1>, FirstOrderFixed::<1>::from_forward, FirstOrderFixed::<1>::to_forward),
        (2, FirstOrderFixed<2>, FirstOrderFixed::<2>::from_forward, FirstOrderFixed::<2>::to_forward),
        (3, FirstOrderFixed<3>, FirstOrderFixed::<3>::from_forward, FirstOrderFixed::<3>::to_forward),
        (4, FirstOrderFixed<4>, FirstOrderFixed::<4>::from_forward, FirstOrderFixed::<4>::to_forward),
        (5, FirstOrderFixed<5>, FirstOrderFixed::<5>::from_forward, FirstOrderFixed::<5>::to_forward),
        (6, FirstOrderFixed<6>, FirstOrderFixed::<6>::from_forward, FirstOrderFixed::<6>::to_forward),
        (7, FirstOrderFixed<7>, FirstOrderFixed::<7>::from_forward, FirstOrderFixed::<7>::to_forward),
        (8, FirstOrderFixed<8>, FirstOrderFixed::<8>::from_forward, FirstOrderFixed::<8>::to_forward),
    ]
);

stack_entry!(
    /// The second-order drive (a mode search's pass), on `SecondOrderFixed<N>` up to eight
    /// coordinates.
    drive_second_order,
    mantra_model::SecondOrderDual,
    |jet: &mantra_model::SecondOrderDual| jet.gradient.len(),
    TapeProgram::second_order,
    [
        (1, SecondOrderFixed<1>, SecondOrderFixed::<1>::from_dynamic, SecondOrderFixed::<1>::to_dynamic),
        (2, SecondOrderFixed<2>, SecondOrderFixed::<2>::from_dynamic, SecondOrderFixed::<2>::to_dynamic),
        (3, SecondOrderFixed<3>, SecondOrderFixed::<3>::from_dynamic, SecondOrderFixed::<3>::to_dynamic),
        (4, SecondOrderFixed<4>, SecondOrderFixed::<4>::from_dynamic, SecondOrderFixed::<4>::to_dynamic),
        (5, SecondOrderFixed<5>, SecondOrderFixed::<5>::from_dynamic, SecondOrderFixed::<5>::to_dynamic),
        (6, SecondOrderFixed<6>, SecondOrderFixed::<6>::from_dynamic, SecondOrderFixed::<6>::to_dynamic),
        (7, SecondOrderFixed<7>, SecondOrderFixed::<7>::from_dynamic, SecondOrderFixed::<7>::to_dynamic),
        (8, SecondOrderFixed<8>, SecondOrderFixed::<8>::from_dynamic, SecondOrderFixed::<8>::to_dynamic),
    ]
);

/// A point's `(fixed, random)` maps.
type PointMaps<'a, T> = (&'a BTreeMap<SemanticId, T>, &'a BTreeMap<SemanticId, T>);

/// [`drive_converted`] for several points of one subject at once (issue #437): each lane's
/// maps and state on the stack carrier `F`, each lane with the program handle its own drive
/// would take, every lane through [`crate::explicit_flat::drive_lanes`] on the flat drive.
/// `None` where a lane's derivative comes back in another layout than its state's, or the lane
/// drive does not run (a step trace): the caller then runs each point through its own drive.
#[allow(clippy::too_many_arguments)]
fn lanes_converted<T: DualNumber, F: FlatJet + FlatCarrier<f64> + 'static>(
    pair: ExplicitPair,
    to: impl Fn(&T) -> F,
    back: impl Fn(&F) -> T,
    program: impl Fn() -> Option<TapeProgram>,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    points: &[PointMaps<'_, T>],
    infusion_rates: &[&[f64]],
    y0s: &[Vec<T>],
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    solve_order: telemetry::SolveOrder,
    budget: usize,
) -> Option<Vec<Result<Vec<Vec<T>>>>> {
    let convert = |map: &BTreeMap<SemanticId, T>| -> BTreeMap<SemanticId, F> {
        map.iter()
            .map(|(id, value)| (id.clone(), to(value)))
            .collect()
    };
    let none = BTreeMap::new();
    let maps: Vec<(BTreeMap<SemanticId, F>, BTreeMap<SemanticId, F>)> = points
        .iter()
        .map(|(fixed, random)| (convert(fixed), convert(random)))
        .collect();
    let starts: Vec<Vec<F>> = y0s.iter().map(|y0| y0.iter().map(&to).collect()).collect();
    let leaves: Vec<Option<JetRhsLeaves<F>>> = maps
        .iter()
        .map(|(fixed, random)| {
            JetRhsLeaves::resolve(plan, compartments, fixed, random, &none).map(|leaves| {
                leaves.with_program(program().map(|program| -> Box<dyn RhsProgram<F>> {
                    Box::new(LeafProgram {
                        program,
                        push: <F as FlatCarrier<f64>>::push_entries,
                        from: <F as FlatCarrier<f64>>::from_entries,
                        head: None,
                    })
                }))
            })
        })
        .collect();
    // `Tsit5`'s scalar drive takes the flat drive where the recorded program takes entries, and
    // the carrier drive otherwise: the lanes run only where every lane's would be the flat one.
    if pair == ExplicitPair::Tsit5
        && !leaves
            .iter()
            .all(|leaves| leaves.as_ref().is_some_and(JetRhsLeaves::takes_entries))
    {
        return None;
    }
    let problems: Vec<FlatRhs<'_, F>> = maps
        .iter()
        .zip(&leaves)
        .zip(infusion_rates)
        .zip(&starts)
        .map(
            |((((fixed, random), leaves), infusion_rates), y0)| FlatRhs {
                plan,
                compartments,
                fixed,
                random,
                continuous: &none,
                leaves: leaves.as_ref(),
                infusion_rates,
                dimension: crate::rodas4_jet::jet_dimension(y0, fixed, random),
                split: None,
            },
        )
        .collect();
    let tableau: &ExplicitTableau = pair.tableau();
    let outcomes = crate::explicit_flat::drive_lanes(
        tableau,
        &problems,
        &starts,
        base_time,
        targets,
        rtol,
        atol,
        solve_order,
        budget,
    )?;
    outcomes
        .into_iter()
        .map(|outcome| match outcome {
            FlatOutcome::Solved(result) => Some(result.map(|states| {
                states
                    .iter()
                    .map(|state| state.iter().map(&back).collect())
                    .collect()
            })),
            FlatOutcome::OtherShape => None,
        })
        .collect()
}

macro_rules! lane_entry {
    ($(#[$doc:meta])* $name:ident, $heap:ty, $width:expr, $program:path,
     [$(($n:literal, $stack:ty, $to:expr, $back:expr)),* $(,)?]) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(
            pair: ExplicitPair,
            plan: &ExecutableModelPlan,
            compartments: &[SemanticId],
            points: &[(&BTreeMap<SemanticId, $heap>, &BTreeMap<SemanticId, $heap>)],
            infusion_rates: &[&[f64]],
            y0s: &[Vec<$heap>],
            base_time: f64,
            targets: &[f64],
            rtol: f64,
            atol: &[f64],
            solve_order: telemetry::SolveOrder,
            budget: usize,
        ) -> Option<Vec<Result<Vec<Vec<$heap>>>>> {
            let jets = points
                .iter()
                .flat_map(|(fixed, random)| fixed.values().chain(random.values()))
                .chain(y0s.iter().flatten());
            match shared_width(jets, $width) {
                $(Some($n) => lanes_converted::<$heap, $stack>(
                    pair, $to, $back, || $program(plan, $n), plan, compartments, points,
                    infusion_rates, y0s, base_time, targets, rtol, atol, solve_order, budget,
                ),)*
                _ => None,
            }
        }
    };
}

lane_entry!(
    /// [`drive_second_order`] at several points of one subject, each lane on its own steps
    /// (issue #437): `SecondOrderFixed<N>` up to eight coordinates, every point of one width.
    drive_second_order_lanes,
    mantra_model::SecondOrderDual,
    |jet: &mantra_model::SecondOrderDual| jet.gradient.len(),
    TapeProgram::second_order,
    [
        (1, SecondOrderFixed<1>, SecondOrderFixed::<1>::from_dynamic, SecondOrderFixed::<1>::to_dynamic),
        (2, SecondOrderFixed<2>, SecondOrderFixed::<2>::from_dynamic, SecondOrderFixed::<2>::to_dynamic),
        (3, SecondOrderFixed<3>, SecondOrderFixed::<3>::from_dynamic, SecondOrderFixed::<3>::to_dynamic),
        (4, SecondOrderFixed<4>, SecondOrderFixed::<4>::from_dynamic, SecondOrderFixed::<4>::to_dynamic),
        (5, SecondOrderFixed<5>, SecondOrderFixed::<5>::from_dynamic, SecondOrderFixed::<5>::to_dynamic),
        (6, SecondOrderFixed<6>, SecondOrderFixed::<6>::from_dynamic, SecondOrderFixed::<6>::to_dynamic),
        (7, SecondOrderFixed<7>, SecondOrderFixed::<7>::from_dynamic, SecondOrderFixed::<7>::to_dynamic),
        (8, SecondOrderFixed<8>, SecondOrderFixed::<8>::from_dynamic, SecondOrderFixed::<8>::to_dynamic),
    ]
);

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::{FlatSquare, ForwardValue, SecondOrderDual};

    /// The stack drive is the heap drive to the bit at every width a stack carrier takes and at
    /// one it does not, at value, first and second order, on the Michaelis-Menten `generic_ode`
    /// fixture, with the tape walked and inside recorded tape programs (issue #425): an operation
    /// of a fixed carrier or a program that rounded otherwise moves a value or an entry.
    #[test]
    fn the_stack_drive_is_the_heap_drive_to_the_bit() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"
        );
        let plan = mantra_model::load_model_package(&std::fs::read(path).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel else {
            panic!("a generic_ode fixture");
        };
        let compartments = ode.compartments.clone();
        let atol = vec![1e-9; compartments.len()];
        let targets = [0.5, 2.0, 6.0, 12.0];
        let eta: Vec<f64> = (0..plan.eta_dimension())
            .map(|k| 0.2 - 0.15 * k as f64)
            .collect();
        let state = |width: usize| -> Vec<ForwardValue> {
            (0..compartments.len())
                .map(|i| ForwardValue {
                    value: 100.0 / (1.0 + i as f64),
                    derivatives: (0..width)
                        .map(|k| 0.3 * (k as f64 + 1.0) - 0.1 * i as f64)
                        .collect(),
                })
                .collect()
        };
        let same = |a: &[f64], b: &[f64]| {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        };
        let programs = crate::kernel_program::tape_program::TapePrograms::new(std::sync::Arc::new(
            crate::kernel_program::compiled::Interpreter,
        ));
        let flat_before = crate::explicit_flat::flat_solves();
        for width in [0, 1, 3, 8, 9] {
            let directions: Vec<Vec<f64>> = (0..width)
                .map(|k| {
                    (0..plan.fixed_parameter_ids.len() + plan.eta_dimension())
                        .map(|j| if j % (width.max(1)) == k { 1.0 } else { 0.1 })
                        .collect()
                })
                .collect();
            let (fixed, random) = plan.seed_fixed_and_random_directional(&eta, &directions);
            let run = |stack: bool| {
                let order = telemetry::SolveOrder::First;
                if stack {
                    drive_first_order(
                        ExplicitPair::Tsit5,
                        false,
                        &plan,
                        &compartments,
                        &fixed,
                        &random,
                        &BTreeMap::new(),
                        &[0.0],
                        state(width),
                        0.0,
                        &targets,
                        1e-6,
                        &atol,
                        order,
                        5000,
                        None,
                    )
                } else {
                    drive_tsit45_jet_run(
                        ExplicitPair::Tsit5,
                        false,
                        &plan,
                        &compartments,
                        &fixed,
                        &random,
                        &BTreeMap::new(),
                        &[0.0],
                        state(width),
                        0.0,
                        &targets,
                        1e-6,
                        &atol,
                        order,
                        5000,
                        None,
                    )
                }
                .unwrap()
            };
            let heap = run(false);
            for stack in [run(true), programs.run(|| run(true))] {
                assert_eq!(stack.len(), targets.len());
                for (a, b) in stack.iter().flatten().zip(heap.iter().flatten()) {
                    same(&[a.value], &[b.value]);
                    same(&a.derivatives, &b.derivatives);
                }
            }
            if width == 0 {
                continue;
            }
            // A second-order jet with an off-diagonal curvature in every leaf and state.
            let second = |value: &ForwardValue| -> SecondOrderDual {
                let mut hessian = FlatSquare::zeros(width);
                for i in 0..width {
                    for j in 0..width {
                        hessian[i][j] = 0.01 * value.value.abs().min(3.0) / (1.0 + (i + j) as f64);
                    }
                }
                SecondOrderDual {
                    value: value.value,
                    gradient: value.derivatives.clone(),
                    hessian,
                }
            };
            let lift = |map: &BTreeMap<SemanticId, ForwardValue>| -> BTreeMap<SemanticId, SecondOrderDual> {
                map.iter().map(|(id, value)| (id.clone(), second(value))).collect()
            };
            let (fixed, random) = (lift(&fixed), lift(&random));
            let y0: Vec<SecondOrderDual> = state(width).iter().map(second).collect();
            let run = |stack: bool| {
                let order = telemetry::SolveOrder::Second;
                if stack {
                    drive_second_order(
                        ExplicitPair::Tsit5,
                        false,
                        &plan,
                        &compartments,
                        &fixed,
                        &random,
                        &BTreeMap::new(),
                        &[0.0],
                        y0.clone(),
                        0.0,
                        &targets,
                        1e-6,
                        &atol,
                        order,
                        5000,
                        None,
                    )
                } else {
                    drive_tsit45_jet_run(
                        ExplicitPair::Tsit5,
                        false,
                        &plan,
                        &compartments,
                        &fixed,
                        &random,
                        &BTreeMap::new(),
                        &[0.0],
                        y0.clone(),
                        0.0,
                        &targets,
                        1e-6,
                        &atol,
                        order,
                        5000,
                        None,
                    )
                }
                .unwrap()
            };
            let heap = run(false);
            for stack in [run(true), programs.run(|| run(true))] {
                for (a, b) in stack.iter().flatten().zip(heap.iter().flatten()) {
                    same(&[a.value], &[b.value]);
                    same(&a.gradient, &b.gradient);
                    for i in 0..width {
                        same(&a.hessian[i], &b.hessian[i]);
                    }
                }
            }
        }
        // The programs answered: a drive that never reached them compared the walk with itself.
        let statistics = programs.statistics();
        assert!(statistics.in_program > 1000, "{statistics:?}");
        assert!(statistics.second_order_in_program > 100, "{statistics:?}");
        // The programs' solves ran over entries (issue #437), at every width a stack carrier takes
        // (four first-order, three second-order): the stack drive above compared the drive over
        // entries with the heap carriers' drive.
        assert!(crate::explicit_flat::flat_solves() >= flat_before + 7);
    }
}
