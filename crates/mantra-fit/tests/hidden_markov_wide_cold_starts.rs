//! Issue #404: a cold conditional-mode search of a subject in a plan with a hidden chain starts at
//! one, two and three prior standard deviations either way along each whitened axis, and keeps the
//! lowest joint objective (`mantra_engine::HIDDEN_CHAIN_START_RADII`).
//!
//! The point is where the shared-chain study's fit of data set 2 stalled
//! (`validation/multimodal_conditionals`, `shared_chain_seed_2`). There s056's and s096's lower
//! modes lie two to three prior SDs from the prior mean. Searches from the prior mean and from one
//! SD all stop at a mode 7.7 and 11.2 nats of joint objective above it, which put their Laplace
//! terms 7.9 and 11.1 nats above a brute-force integral.

#[path = "support/shared_chain.rs"]
mod shared_chain;

use mantra_engine::{evaluate_subject_detailed_seeded, joint_objective_gap, SubjectEvaluation};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use shared_chain::*;

/// The stalled fit's parameter values, as the slice study recorded them.
const STALL: [(&str, f64); 12] = [
    ("FEV1R", 2.0043999754379316),
    ("PROR", 2.471022046061356),
    ("TRE", -2.9071355506608922),
    ("SLP", 0.3908474849590799),
    ("SHIFT_F", -0.24378922384179433),
    ("SHIFT_P", 0.48795136862538185),
    ("SIG_F", 0.12256277296794667),
    ("SIG_P", 0.22105802977042976),
    ("PI_E", -1.8914907154881422),
    ("T_ER", -1.9780474591580126),
    ("RHO_R", -0.2944158206538954),
    ("RHO_E", -0.33714572226903416),
];
/// The stalled fit's Omega, by its Cholesky factor (lower triangle, rows).
const STALL_FACTOR: [[f64; 2]; 2] = [
    [0.16651356151610505, 0.0],
    [0.009648743234787946, 0.2753316683955855],
];

fn stall(truth: &ExecutableModelPlan) -> ExecutableModelPlan {
    let mut model = truth.model.clone();
    for parameter in &mut model.parameters {
        parameter.value = STALL
            .iter()
            .find(|(id, _)| *id == parameter.id.0)
            .unwrap()
            .1;
    }
    let factor: Vec<Vec<f64>> = STALL_FACTOR.iter().map(|row| row.to_vec()).collect();
    let covariance = (0..2)
        .map(|i| {
            (0..2)
                .map(|j| (0..2).map(|k| factor[i][k] * factor[j][k]).sum())
                .collect()
        })
        .collect();
    let block = &mut model.random_effects[0];
    block.covariance = covariance;
    block.covariance_cholesky = Some(factor);
    truth.with_model_values(model).unwrap()
}

/// `L w`: the eta at whitened coordinates `w` of the stall's prior.
fn eta(w: [f64; 2]) -> [f64; 2] {
    let l = STALL_FACTOR;
    [l[0][0] * w[0], l[1][0] * w[0] + l[1][1] * w[1]]
}

/// Fails under starts at one SD alone: for both subjects every such search stops at the upper
/// mode (seeded here at the slice study's grid minimum), well above the one kept. A search started
/// at the kept mode stays there, so it is a mode.
#[test]
fn a_cold_search_reaches_a_lower_mode_three_prior_sds_out() {
    let truth = plan(true);
    let population = simulated(&truth, 120, 2);
    let stall = stall(&truth);
    let policy = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let search = |subject: &str, seed: Option<&[f64]>| -> SubjectEvaluation {
        let subject = population
            .subjects
            .iter()
            .find(|s| s.subject.0 == subject)
            .unwrap();
        let evaluation = evaluate_subject_detailed_seeded(&stall, subject, &policy, seed).unwrap();
        assert!(evaluation.converged, "{}", subject.subject.0);
        evaluation
    };
    // Each subject's upper mode in whitened coordinates, and the least joint-objective gap the
    // slice study found between it and the lower one.
    for (subject, upper, gap) in [
        ("s056", [-1.09, -0.73], 7.0),
        ("s096", [-1.89, -0.79], 10.0),
    ] {
        let cold = search(subject, None);
        let upper = search(subject, Some(&eta(upper)));
        assert!(
            cold.conditional_nll < upper.conditional_nll - gap,
            "{subject}: cold {} against the upper mode's {}",
            cold.conditional_nll,
            upper.conditional_nll
        );
        let again = search(subject, Some(&cold.eta));
        assert!(
            (again.conditional_nll - cold.conditional_nll).abs()
                <= joint_objective_gap(cold.conditional_nll),
            "{subject}: {} against {}",
            again.conditional_nll,
            cold.conditional_nll
        );
    }
}
