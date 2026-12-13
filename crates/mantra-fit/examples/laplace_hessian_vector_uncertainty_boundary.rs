//! Issue #129 research question 5: measured cost of composing the fixed-effect-block Laplace
//! Hessian-vector operator (`PopulationLaplaceHessianVectorOperator`,
//! `crates/mantra-information/src/laplace_hessian_vector.rs`) with the small residual/Omega
//! ("nuisance") block into an exact Schur-complement action, for recovering fixed-effect standard
//! errors/covariance without ever assembling the full dense joint Hessian.
//!
//! **Headline finding, measured below**: it does not currently avoid that dense assembly at all.
//! `FixedEffectSchurComplementOperator::new` needs the joint `theta_dim x theta_dim` Hessian's
//! small nuisance rows/columns as an input, and this round built no cheaper (independent of the
//! dense closure's own `O(p^2)` tensor) route to obtain them — a nuisance-direction analogue of
//! research question 2's `conditional_nll_eta_theta_fixed_cross_directional` would be needed for
//! that, and is an explicit, disclosed follow-up, not delivered this round (see the round's README
//! section). So the realistic total cost of matrix-free fixed-effect uncertainty recovery today is
//! `dense_closure_construction (mandatory, to get H_fn/H_nn) + schur_setup + k * iterations *
//! apply_cost` — strictly *more* expensive than the dense closure alone, for any `k`. This
//! benchmark measures each term so the round's README can state that plainly with real numbers
//! rather than an estimate.
//!
//! Uses `support::synthetic_generic_ode`'s chain family (the same fixture
//! `laplace_hessian_vector_benchmark.rs` sweeps for research question 3), wrapped as a one-subject
//! population (the same pattern `laplace_hessian_vector.rs`'s own
//! `population_operator_to_explicit_matrix_matches_dense_closure` test uses) since the joint
//! `[fixed; residual; omega_log_cholesky]` Hessian this round needs is only exposed at the
//! population-level closure.
//!
//! This sweep only times individual primitive calls — it never runs
//! `matrix_free_conjugate_gradient_solve` to convergence — so, unlike a real fixed-effect
//! uncertainty recovery, it does not require this fixture's fixed-effect block to be well
//! identified (the `synthetic_chain` decoy fixed effects are, by design, perfectly confounded with
//! each other; see `support/synthetic_generic_ode.rs`'s own doc). Research question 5's
//! correctness claim — that the Schur-complement composition and
//! `matrix_free_conjugate_gradient_solve` are exact, and that plain/Jacobi-preconditioned CG
//! against this operator needs a trust-region safeguard once the fixed-effect block is realistically
//! correlated — is validated separately in `crates/mantra-information/src/laplace_hessian_vector.rs`'s
//! own test module, on fixtures chosen specifically for that purpose.
//!
//! Run with `cargo run --release -p mantra-fit --example laplace_hessian_vector_uncertainty_boundary`.
//! Commit the regenerated
//! `validation/laplace_hessian_vector_spike/reports/laplace_hessian_vector_uncertainty_boundary.json`.
use mantra_types::math;

use std::fs;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::simulate_subject;
use mantra_information::{
    population_laplace_nll_implicit_function_theorem_closure, FixedEffectSchurComplementOperator,
    MatrixFreeOperator, PopulationLaplaceHessianVectorOperator,
};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy};
use mantra_types::SubjectId;
use serde::Serialize;

#[path = "support/synthetic_generic_ode.rs"]
mod synthetic_generic_ode;
use synthetic_generic_ode::{synthetic_chain_model, SyntheticChainSpec};

const REPEATS: usize = 5;
const OBS_TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];

/// A self-consistent single subject (noiseless model prediction at a small nonzero eta, plus a
/// small deterministic perturbation), the same technique
/// `crates/mantra-information/src/laplace_hessian_vector.rs`'s own `self_consistent_population`
/// test helper uses and for the same reason: `FixedEffectSchurComplementOperator::new` factors the
/// small residual/Omega ("nuisance") block, which (like the fixed-fixed block) is not guaranteed
/// positive definite away from a self-consistent generating point -- `synthetic_chain_subject`'s
/// own placeholder-zero observations (fine for `laplace_hessian_vector_benchmark.rs`'s dense/
/// adjoint/operator timings, none of which invert anything) are not self-consistent.
fn self_consistent_subject(model: &ExecutableModelPlan, dose: f64) -> SubjectEvents {
    let subject_id = SubjectId("s1".into());
    let q = model.eta_dimension();
    let eta: Vec<f64> = (0..q)
        .map(|k| 0.6 * model.omega[k][k].sqrt() * math::sin((k + 1) as f64))
        .collect();
    let placeholder_records: Vec<EventRecord> = std::iter::once(EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: subject_id.clone(),
        time: 0.0,
        order: Some(0),
        source_row: 0,
        event: EventKind::BolusDose { amount: dose },
    })
    .chain(OBS_TIMES.iter().enumerate().map(|(k, &t)| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: subject_id.clone(),
        time: t,
        order: None,
        source_row: k + 1,
        event: EventKind::Observation { value: 0.0 },
    }))
    .collect();
    let placeholder_subject = compile_events(&placeholder_records)
        .unwrap()
        .subjects
        .remove(0);
    let predictions = simulate_subject(
        model,
        &placeholder_subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("simulate self-consistent subject");
    let records: Vec<EventRecord> = std::iter::once(EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: subject_id.clone(),
        time: 0.0,
        order: Some(0),
        source_row: 0,
        event: EventKind::BolusDose { amount: dose },
    })
    .chain(
        OBS_TIMES
            .iter()
            .zip(&predictions)
            .enumerate()
            .map(|(k, (&t, prediction))| {
                let perturbation = 1.0 + 0.03 * math::sin((k * 7 + 3) as f64);
                EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject_id.clone(),
                    time: t,
                    order: None,
                    source_row: k + 1,
                    event: EventKind::Observation {
                        value: prediction.prediction * perturbation,
                    },
                }
            }),
    )
    .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

#[derive(Serialize)]
struct SweepPoint {
    n_states: usize,
    n_fixed: usize,
    n_eta: usize,
    dense_closure_wall_time_us: f64,
    operator_construction_wall_time_us: f64,
    schur_setup_wall_time_us: f64,
    schur_apply_wall_time_us: f64,
    /// `dense_closure_wall_time_us` is a lower bound on the total matrix-free cost, not an
    /// alternative to it -- see the module doc. This ratio is `(schur_setup + schur_apply) /
    /// dense_closure`, i.e. how much *extra*, on top of the mandatory dense closure, one
    /// Schur-complement CG iteration currently costs.
    extra_cost_fraction_of_dense: f64,
}

fn time_repeated<F: FnMut()>(mut f: F, repeats: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..repeats {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / repeats as f64
}

fn measure_point(spec: SyntheticChainSpec) -> SweepPoint {
    let plan = synthetic_chain_model(spec);
    let subject = self_consistent_subject(&plan, 100.0);
    let population = SegmentedPopulation {
        declarations: Default::default(),
        subjects: vec![subject],
        total_records: 0,
    };
    let policy = RuntimePolicy::default();
    let p = plan.fixed_parameter_ids.len();

    let dense_closure_wall_time_us = time_repeated(
        || {
            population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
                .expect("dense joint closure");
        },
        REPEATS,
    );
    let (_, hessian_decomp) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
            .expect("dense joint closure");
    let joint = hessian_decomp.information.values;

    let operator_construction_wall_time_us = time_repeated(
        || {
            PopulationLaplaceHessianVectorOperator::new(&plan, &population, &policy, None)
                .expect("operator construction");
        },
        REPEATS,
    );
    let operator = PopulationLaplaceHessianVectorOperator::new(&plan, &population, &policy, None)
        .expect("operator construction");

    let schur_setup_wall_time_us = time_repeated(
        || {
            FixedEffectSchurComplementOperator::new(&operator, &joint).expect("schur setup");
        },
        REPEATS,
    );
    let schur = FixedEffectSchurComplementOperator::new(&operator, &joint).expect("schur setup");

    let direction: Vec<f64> = (0..p).map(|i| 1.0 + 0.1 * i as f64).collect();
    let schur_apply_wall_time_us = time_repeated(
        || {
            schur.apply(&direction).expect("schur apply");
        },
        REPEATS,
    );

    let extra_cost_fraction_of_dense =
        (schur_setup_wall_time_us + schur_apply_wall_time_us) / dense_closure_wall_time_us;

    println!(
        "n_states={} n_fixed={p} n_eta={} dense={dense_closure_wall_time_us:.1}us op_new={operator_construction_wall_time_us:.1}us schur_setup={schur_setup_wall_time_us:.1}us schur_apply={schur_apply_wall_time_us:.1}us extra_fraction={extra_cost_fraction_of_dense:.4}",
        spec.n_states, spec.n_eta
    );

    SweepPoint {
        n_states: spec.n_states,
        n_fixed: p,
        n_eta: spec.n_eta,
        dense_closure_wall_time_us,
        operator_construction_wall_time_us,
        schur_setup_wall_time_us,
        schur_apply_wall_time_us,
        extra_cost_fraction_of_dense,
    }
}

fn main() {
    let dimension_points: &[usize] = &[2, 4, 6, 9, 12, 16, 20, 24];
    let mut dimension_axis = Vec::new();
    for &n_fixed in dimension_points {
        let spec = SyntheticChainSpec {
            n_states: 3,
            n_fixed,
            n_eta: 1,
            stiff: false,
        };
        dimension_axis.push(measure_point(spec));
    }

    let report = serde_json::json!({
        "description": "issue #129 research question 5: wall time for FixedEffectSchurComplementOperator's setup and per-direction apply() against the mandatory dense joint closure (population_laplace_nll_implicit_function_theorem_closure) they are built from, sweeping n_fixed at n_states=3/n_eta=1 -- the same axis laplace_hessian_vector_benchmark.rs uses for research question 3. Unlike that benchmark, there is no crossover in the matrix-free path's favor here: schur setup takes the dense closure's own output as an input, so total matrix-free cost is dense_closure + extra, always >= dense_closure.",
        "repeats_per_measurement": REPEATS,
        "dimension_axis_fixed_n_states": dimension_axis,
    });
    let path = "validation/laplace_hessian_vector_spike/reports/laplace_hessian_vector_uncertainty_boundary.json";
    fs::create_dir_all("validation/laplace_hessian_vector_spike/reports")
        .expect("create report directory");
    fs::write(
        path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("wrote {path}");
}
