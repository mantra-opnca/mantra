//! Issue #271: a fit result names the subject whose conditional Hessian is nearly singular
//! against the random-effect prior.
//!
//! The population is six ordinary subjects and one built so that, at the model the fit starts
//! from, its conditional mode is `eta* = 1` and its prior-whitened Hessian is 0.2 there (the
//! closed form is in `crates/mantra-engine/tests/prior_whitened_curvature.rs`). With no
//! iterations the fit reports that model, so the audit's numbers are known exactly.

use mantra_data::{
    compile_event_document, compile_events, load_event_document, DoseAdministration, EventKind,
    EventRecord, SegmentedPopulation,
};
use mantra_fit::{
    fit_with_optimizer, BlockFinding, BlockKind, FitConfig, FitResult, NotAuditedReason,
    OptimizerKind,
};
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::path::PathBuf;

const DOSE: f64 = 10.0;
const SIGMA: f64 = 2.0;
const OMEGA: f64 = 0.25;
const ETA_STAR: f64 = 1.0;
const EIGENVALUE: f64 = 0.2;

/// `g = R exp(eta*) t` at `t = 1` such that `1 - eta* + omega g^2 / sigma^2` is `EIGENVALUE`.
fn slope_at_the_mode() -> f64 {
    ((EIGENVALUE - 1.0 + ETA_STAR) * SIGMA * SIGMA / OMEGA).sqrt()
}

fn rate() -> f64 {
    slope_at_the_mode() / math::exp(ETA_STAR)
}

/// `Central' = R exp(ETA)`, additive-normal residual; `R` is three times larger in class `FAST`
/// of the mixture when there is one.
fn plan(mixture: bool) -> ExecutableModelPlan {
    let rate_expression = if mixture {
        json!({"op": "mixture_condition", "mixture": "COHORT", "equal_to": "SLOW",
               "then": {"op": "fixed", "id": "R"},
               "otherwise": {"op": "multiply", "args": [
                   {"op": "constant", "value": 3.0}, {"op": "fixed", "id": "R"}]}})
    } else {
        json!({"op": "fixed", "id": "R"})
    };
    let mut document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "conditional-hessian-audit",
            "parameters": [
                {"id": "R", "value": rate(), "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "SIG", "value": SIGMA, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[OMEGA]]}],
            "individual_parameters": [
                {"id": "r_i", "unit": {"symbol": "1"}, "expression": {"op": "multiply", "args": [
                    rate_expression,
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "individual", "id": "r_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    if mixture {
        document["scientific_model"]["population_mixture"] = json!({
            "id": "COHORT", "classes": [{"id": "SLOW"}, {"id": "FAST"}],
            "weights": {"kind": "fixed", "values": [0.5, 0.5]}});
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut subject = |name: &str, observations: &[(f64, f64)]| {
        let record = |row: usize, time: f64, event: EventKind| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.into()),
            time,
            order: None,
            source_row: row,
            event,
        };
        records.push(record(
            0,
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(DOSE),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ));
        for (row, (time, value)) in observations.iter().enumerate() {
            records.push(record(
                row + 1,
                *time,
                EventKind::Observation { value: *value },
            ));
        }
    };
    for (index, factor) in [0.8, 0.9, 1.0, 1.1, 1.2, 0.95].iter().enumerate() {
        let slope = rate() * factor;
        subject(
            &format!("s{}", index + 1),
            &[(1.0, DOSE + slope), (2.0, DOSE + 2.0 * slope)],
        );
    }
    let g = slope_at_the_mode();
    subject(
        "odd",
        &[(1.0, DOSE + g + ETA_STAR * SIGMA * SIGMA / (OMEGA * g))],
    );
    compile_events(&records).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn fit_at_start(plan: &ExecutableModelPlan, config: FitConfig) -> FitResult {
    fit_with_optimizer(
        OptimizerKind::Rtr,
        plan,
        &population(),
        &policy(),
        &FitConfig {
            max_iterations: 0,
            ..config
        },
    )
    .unwrap()
}

fn flagging_below(threshold: f64) -> FitConfig {
    FitConfig {
        conditional_hessian_flag_below: Some(threshold),
        ..FitConfig::default()
    }
}

/// The result as JSON without the audit and without the audit's line among the boundary
/// diagnostics, to compare two fits in everything else.
fn without_audit(fit: &FitResult) -> Value {
    let mut value = serde_json::to_value(fit).unwrap();
    let audit = value
        .as_object_mut()
        .unwrap()
        .remove("conditional_hessian_audit");
    if let Some(audit) = audit {
        value["boundary_diagnostics"]
            .as_array_mut()
            .unwrap()
            .retain(|line| line != &audit["message"]);
    }
    value
}

#[test]
fn a_fit_names_the_subject_whose_conditional_hessian_is_nearly_singular() {
    let plan = plan(false);
    let fit = fit_at_start(&plan, flagging_below(0.5));
    let audit = fit.conditional_hessian_audit.as_ref().unwrap();
    assert_eq!(audit.objective, "LaplaceContinuous");
    assert_eq!(audit.nodes_per_dimension, None);
    assert_eq!(audit.block_kind, BlockKind::Subject);
    assert_eq!(audit.flag_below, 0.5);
    assert_eq!(
        (
            audit.total_blocks,
            audit.audited_blocks,
            audit.blocks_without_evaluation
        ),
        (7, 7, 0)
    );
    assert!(audit.not_audited.is_empty());
    assert_eq!(audit.flagged.len(), 1);
    let flagged = &audit.flagged[0];
    assert_eq!(flagged.block, "odd");
    assert_eq!(flagged.finding, BlockFinding::NearlySingular);
    assert!(
        (flagged.smallest_prior_whitened_eigenvalue - EIGENVALUE).abs() < 1e-6,
        "{}",
        flagged.smallest_prior_whitened_eigenvalue
    );
    assert!((flagged.variance_ratio_to_prior.unwrap() - 1.0 / EIGENVALUE).abs() < 1e-4);
    assert_eq!(flagged.widest_direction[0].coordinate, "ETA");
    assert!((flagged.widest_direction[0].value - OMEGA.sqrt()).abs() < 1e-9);
    assert_eq!(
        flagged.hessian_log_determinant,
        flagged.reported_hessian_log_determinant
    );
    assert!(audit.message.starts_with(
        "1 of 7 subjects has a conditional Hessian that is nearly singular against the \
         random-effect prior at the fitted point: odd (smallest prior-whitened eigenvalue 0.200: \
         the approximating Gaussian has 5.00 times the prior's variance along its widest \
         direction)"
    ));
    assert!(audit
        .message
        .contains("LaplaceContinuous adds half the log-determinant"));
    assert!(audit.message.contains("refit with `--agq-nodes N`"));
    // The finding is a boundary diagnostic of the fit: what every uncertainty report reads to
    // decide whether the fit it was computed at is qualified.
    assert_eq!(fit.boundary_diagnostics.last(), Some(&audit.message));

    // A fit that asks for nothing is audited at the default threshold, which this subject (0.2)
    // is under.
    let default = fit_at_start(&plan, FitConfig::default());
    let by_default = default.conditional_hessian_audit.as_ref().unwrap();
    assert_eq!(
        by_default.flag_below,
        mantra_fit::PRIOR_WHITENED_EIGENVALUE_FLAG_BELOW
    );
    assert_eq!(by_default.flag_below, 0.3);
    assert_eq!(by_default.flagged, audit.flagged);
    assert!(default.boundary_diagnostics.contains(&by_default.message));

    // The threshold changes what is reported and nothing else, and a threshold below every
    // block reports nothing: the key is not in the result at all.
    let silent = fit_at_start(&plan, flagging_below(0.1));
    assert!(silent.conditional_hessian_audit.is_none());
    assert!(!serde_json::to_string(&silent)
        .unwrap()
        .contains("conditional_hessian_audit"));
    assert!(!silent
        .boundary_diagnostics
        .iter()
        .any(|line| line.contains("nearly singular")));
    assert_eq!(without_audit(&fit), without_audit(&silent));

    // Every block can be listed, most nearly singular first.
    let listed = fit_at_start(&plan, flagging_below(1e300));
    let all = &listed.conditional_hessian_audit.as_ref().unwrap().flagged;
    assert_eq!(all.len(), 7);
    assert_eq!(all[0].block, "odd");
    assert!(all[1..]
        .iter()
        .all(|block| block.smallest_prior_whitened_eigenvalue > 1.0));
    assert!(all.windows(2).all(|pair| {
        pair[0].smallest_prior_whitened_eigenvalue <= pair[1].smallest_prior_whitened_eigenvalue
    }));
}

/// Under adaptive Gauss-Hermite quadrature the audited Hessian is the grid's anchor, the
/// finding carries the objective's own name and node count, and the remedy is more nodes.
#[test]
fn an_adaptive_quadrature_fit_is_audited_under_its_own_name() {
    let fit = fit_at_start(
        &plan(false),
        FitConfig {
            marginal_approximation: MarginalApproximation::from_nodes(3).unwrap(),
            ..flagging_below(0.5)
        },
    );
    let audit = fit.conditional_hessian_audit.as_ref().unwrap();
    assert_eq!(audit.objective, "AdaptiveGaussHermiteContinuous");
    assert_eq!(audit.nodes_per_dimension, Some(3));
    assert_eq!(audit.flagged.len(), 1);
    assert_eq!(audit.flagged[0].block, "odd");
    assert!((audit.flagged[0].smallest_prior_whitened_eigenvalue - EIGENVALUE).abs() < 1e-6);
    assert!(audit
        .message
        .contains("AdaptiveGaussHermiteContinuous with 3 nodes per dimension places and scales"));
    assert!(audit.message.contains("a higher `--agq-nodes` than 3"));
    assert!(!audit.message.contains("Laplace"));
}

/// Every class of a mixture is its own Laplace term. Here the subject's most probable class is
/// an ordinary one and the nearly singular Hessian is the other class's: an audit of the
/// reported (most probable class) evaluation alone would miss it.
#[test]
fn a_mixture_is_audited_class_by_class() {
    let fit = fit_at_start(&plan(true), flagging_below(0.5));
    let odd = fit
        .population_evaluation
        .subjects
        .iter()
        .find(|subject| subject.subject.0 == "odd")
        .unwrap();
    let mixture = odd.mixture.as_ref().unwrap();
    assert_eq!(mixture.map_class.0, "FAST");
    let audit = fit.conditional_hessian_audit.as_ref().unwrap();
    assert_eq!(audit.block_kind, BlockKind::SubjectMixtureClass);
    assert_eq!((audit.total_blocks, audit.audited_blocks), (14, 14));
    assert_eq!(audit.flagged.len(), 1);
    let flagged = &audit.flagged[0];
    assert_eq!(
        (flagged.block.as_str(), flagged.class.as_deref()),
        ("odd", Some("SLOW"))
    );
    assert!((flagged.smallest_prior_whitened_eigenvalue - EIGENVALUE).abs() < 1e-6);
    let slow = mixture
        .classes
        .iter()
        .find(|class| class.class.0 == "SLOW")
        .unwrap();
    assert_eq!(
        flagged.class_posterior_probability,
        Some(slow.posterior_probability)
    );
    assert!(slow.posterior_probability < 0.5);
    assert!(audit.message.contains("1 of 14 subject-class terms has"));
    assert!(audit.message.contains("odd (class SLOW)"));
}

/// A threshold that is not a finite, non-negative number is refused before the fit runs.
#[test]
fn an_unusable_threshold_is_refused() {
    for threshold in [-0.1, f64::NAN, f64::INFINITY] {
        let error = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan(false),
            &population(),
            &policy(),
            &flagging_below(threshold),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("conditional_hessian_flag_below"),
            "{error}"
        );
    }
}

/// Subjects the closing evaluation failed have no mode to audit a Hessian at. They stay in the
/// audit's denominator.
#[test]
fn subjects_without_an_evaluation_stay_in_the_denominator() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures = root.join("validation/error-handling/fixtures");
    let plan = load_model_package(
        &std::fs::read(fixtures.join("oral_1eta_lognormal.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document =
        load_event_document(&std::fs::read(fixtures.join("mixed_population.events.json")).unwrap())
            .unwrap();
    let population = compile_event_document(&document.document).unwrap();
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        },
        &FitConfig {
            max_iterations: 6,
            ..flagging_below(1e300)
        },
    )
    .unwrap();
    let failed = fit.population_evaluation.failed_subjects;
    assert!(failed > 0);
    let audit = fit.conditional_hessian_audit.as_ref().unwrap();
    assert_eq!(audit.blocks_without_evaluation, failed);
    assert_eq!(audit.total_blocks, population.subjects.len());
    assert_eq!(audit.audited_blocks + failed, population.subjects.len());
    assert!(audit
        .not_audited
        .iter()
        .all(|block| block.reason != NotAuditedReason::LogDeterminantMismatch));
}

/// The opt-in stop: with it declared, every optimizer ends at the first point that has a block
/// under the stop (here the start), not converged, with the block in its trace; without it the
/// same fit iterates.
#[test]
fn every_optimizer_stops_on_a_nearly_singular_block_when_asked() {
    use mantra_fit::{IterationRejectionReason, StoppingPolicy};
    let plan = plan(false);
    let population = population();
    let stopping = StoppingPolicy {
        conditional_hessian_stop_below: Some(0.5),
        ..StoppingPolicy::default()
    };
    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        // A population search has no step for the audit's stop to refuse; its result carries
        // the audit at the point it reports (`finalize_result`), as `tests/global_search_fit.rs`
        // reads.
        if optimizer.is_population_search() {
            continue;
        }
        let fit = |stopping: StoppingPolicy| {
            fit_with_optimizer(
                optimizer,
                &plan,
                &population,
                &policy(),
                &FitConfig {
                    max_iterations: 4,
                    stopping,
                    ..FitConfig::default()
                },
            )
            .unwrap()
        };
        let stopped = fit(stopping.clone());
        let name = optimizer.spec().name;
        assert!(!stopped.converged, "{name}");
        assert_eq!(stopped.iterations.len(), 1, "{name}");
        let entry = &stopped.iterations[0];
        assert_eq!(
            entry.rejection_reason,
            Some(IterationRejectionReason::ConditionalHessianNearlySingular),
            "{name}"
        );
        assert_eq!(entry.step, 0.0);
        let detail = entry.rejection_detail.as_deref().unwrap();
        assert!(
            detail
                .starts_with("odd: smallest prior-whitened eigenvalue of its conditional Hessian")
                && detail.ends_with("under the declared stop at 0.500"),
            "{name}: {detail}"
        );
        assert_eq!(stopped.model, plan.model, "{name}: the fit moved");
        assert_eq!(stopped.stopping_policy, Some(stopping.clone()), "{name}");
        // The closing audit still names the block.
        assert_eq!(
            stopped.conditional_hessian_audit.as_ref().unwrap().flagged[0].block,
            "odd"
        );

        // Not asked, the same fit takes steps; asked to stop only under a value no block is
        // under, it runs exactly as it does when not asked.
        let free = fit(StoppingPolicy::default());
        assert!(free.iterations.len() > 1, "{name}");
        assert!(free.iterations.iter().all(|entry| entry.rejection_reason
            != Some(IterationRejectionReason::ConditionalHessianNearlySingular)));
        let mut unreached = fit(StoppingPolicy {
            conditional_hessian_stop_below: Some(1e-6),
            ..StoppingPolicy::default()
        });
        unreached.stopping_policy = None;
        assert_eq!(
            serde_json::to_value(&unreached).unwrap(),
            serde_json::to_value(&free).unwrap(),
            "{name}: a stop that is never reached changed the fit"
        );
    }
}

/// A stop threshold that is not a finite, non-negative number is refused.
#[test]
fn an_unusable_stop_is_refused() {
    use mantra_fit::StoppingPolicy;
    for threshold in [-1.0, f64::NAN, f64::INFINITY] {
        let error = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan(false),
            &population(),
            &policy(),
            &FitConfig {
                stopping: StoppingPolicy {
                    conditional_hessian_stop_below: Some(threshold),
                    ..StoppingPolicy::default()
                },
                ..FitConfig::default()
            },
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("conditional_hessian_stop_below"),
            "{error}"
        );
    }
}

/// The reproduction of the issue: the stiff binding model at 64 times the binding speed on the
/// simulated data set (seed 11) whose default fit follows subject `s20` toward a singular
/// conditional Hessian. The default fit does not converge and now names `s20`; the fit by five
/// quadrature nodes per dimension converges and carries no finding.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_issues_fit_names_its_subject_and_the_five_node_fit_has_no_finding() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let plan = load_model_package(
        &std::fs::read(root.join("validation/execution/fixtures/stiff_binding_64x.model.json"))
            .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = load_event_document(
        &std::fs::read(
            root.join("validation/laplace_curvature/fixtures/stiff_binding_64x_seed11.events.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let population = compile_event_document(&document.document).unwrap();
    let fit = |config: FitConfig| {
        fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap()
    };

    let laplace = fit(FitConfig::default());
    assert!(!laplace.converged);
    let audit = laplace.conditional_hessian_audit.as_ref().unwrap();
    assert_eq!(audit.objective, "LaplaceContinuous");
    assert_eq!((audit.total_blocks, audit.audited_blocks), (36, 36));
    assert_eq!(audit.flagged.len(), 1);
    assert_eq!(audit.flagged[0].block, "s20");
    assert_eq!(audit.flagged[0].finding, BlockFinding::NearlySingular);
    assert!(audit.flagged[0].smallest_prior_whitened_eigenvalue < 0.05);
    assert!(audit.flagged[0].variance_ratio_to_prior.unwrap() > 20.0);
    assert!(audit.message.contains("1 of 36 subjects has"));
    assert!(audit.message.contains("s20"));
    assert!(audit.message.contains("refit with `--agq-nodes N`"));
    assert!(laplace.boundary_diagnostics.contains(&audit.message));

    let quadrature = fit(FitConfig {
        marginal_approximation: MarginalApproximation::from_nodes(5).unwrap(),
        ..FitConfig::default()
    });
    assert!(quadrature.converged);
    assert!(quadrature.conditional_hessian_audit.is_none());
    assert!(!quadrature
        .boundary_diagnostics
        .iter()
        .any(|line| line.contains("nearly singular")));
}
