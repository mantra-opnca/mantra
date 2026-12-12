//! Comparisons and decisions (issue #290) against the exit criteria: mismatched data cuts,
//! objectives, likelihood treatments and uncertainty definitions stay visible and never enter a
//! common ranking; failed and indeterminate candidates remain in counts; conditional-Hessian
//! audit findings are preserved; a decision freezes its candidate universe and rationale and
//! deletes nothing. Every mismatched candidate is a rewritten copy of the golden bundle with
//! one input changed, re-hashed so the standalone verifier accepts it and ingested as its own
//! attempt.

use mantra_jobs::{JobId, JobState};
use mantra_model::ParameterDomain;
use mantra_project::comparison::*;
use mantra_project::decision::*;
use mantra_project::fixtures::{tree_files, BundleEdit, GOLDEN_BUNDLE};
use mantra_project::*;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

const EXPLORE_BUNDLE: &str = "validation/explore/reports/cl_profile.bundle";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-comparison-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "test".into(),
            user: None,
        },
        recorded_at: "2026-10-18T12:00:00Z".into(),
    }
}

fn init(dir: &Path) -> Store {
    Store::init(
        dir,
        Project {
            schema_version: PROJECT_SCHEMA.into(),
            project_id: "proj-20261018-120000-0001".into(),
            name: "comparison-test".into(),
            created_at: "2026-10-18T12:00:00Z".into(),
            layout_version: layout::LAYOUT_VERSION,
            store: StoreDeclaration::Local,
        },
    )
    .unwrap()
}

fn rewrite_bundle(dst: &Path, bundle_id: &str, edits: &[BundleEdit<'_>]) {
    mantra_project::fixtures::rewrite_bundle(&root().join(GOLDEN_BUNDLE), dst, bundle_id, edits)
        .unwrap();
}

fn ingest(store: &Store, bundle: &Path, attempt: &str) -> Attempt {
    ingest_bundle(store, bundle, &JobId::parse(attempt).unwrap(), &recorder())
        .unwrap()
        .attempt
}

/// The golden bundle as the reference attempt.
fn with_reference(dir: &Path) -> (Store, String) {
    let store = init(dir);
    let reference = "import-20261018-120000-0001";
    ingest(&store, &root().join(GOLDEN_BUNDLE), reference);
    (store, reference.to_string())
}

fn check(comparison: &Comparison, rule: CheckRule) -> &Check {
    comparison.checks.iter().find(|c| c.rule == rule).unwrap()
}

#[test]
fn a_commensurate_pair_reports_every_subject_with_failed_ones_in_the_denominator() {
    let dir = scratch("commensurate");
    let (store, reference) = with_reference(&dir);
    // The same fit with subject simple-03 failed at its mode search and the objective moved.
    let candidate = "import-20261018-120000-0002";
    let bundle = dir.join("candidate");
    let fail_subject = |estimates: &mut Value| {
        let evaluation = &mut estimates["population_evaluation"];
        let subjects = evaluation["subjects"].as_array_mut().unwrap();
        let dropped = subjects
            .iter()
            .position(|s| s["subject"] == "simple-03")
            .unwrap();
        subjects.remove(dropped);
        evaluation["evaluated_subjects"] = json!(7);
        evaluation["failed_subjects"] = json!(1);
        evaluation["status"] = json!("partial_success");
        evaluation["failures"] = json!([{
            "subject": "simple-03",
            "stage": "conditional_mode_search",
            "error_kind": "numerical_divergence",
            "message": "the mode search diverged",
        }]);
        estimates["objective"] = json!(estimates["objective"].as_f64().unwrap() + 1.5);
        estimates["converged"] = json!(false);
    };
    rewrite_bundle(&bundle, candidate, &[("estimates.json", &fail_subject)]);
    ingest(&store, &bundle, candidate);

    let comparison = compare(&store, &reference, &[candidate.into()], None, &recorder()).unwrap();
    assert!(comparison.validate().is_ok());
    assert_eq!(comparison.ranking, RankingVerdict::Commensurate);
    assert_eq!(comparison.uncertainty, UncertaintyVerdict::Commensurate);
    assert!(
        comparison.checks.iter().all(|c| c.holds),
        "{:?}",
        comparison.checks
    );
    assert_eq!(comparison.checks.len(), CheckRule::ALL.len());
    assert_eq!(
        comparison.counts,
        Counts {
            candidates: 2,
            compared: 2,
            failed: 0,
            indeterminate: 0
        }
    );
    let objective = check(&comparison, CheckRule::ObjectiveDeclaration);
    assert_eq!(objective.reference, "LaplaceContinuous");
    assert_eq!(objective.gates, vec![Gate::Ranking, Gate::Uncertainty]);
    let observations = check(&comparison, CheckRule::EffectiveObservations);
    assert!(
        observations
            .reference
            .starts_with("observed 64, censored 0, aggregate 0, excluded 0, missing 0; subjects 8"),
        "{}",
        observations.reference
    );

    // The reference's estimates are the fit result's own, with the uncertainty it declares.
    let golden: mantra_fit::FitResult = serde_json::from_slice(
        &fs::read(root().join(GOLDEN_BUNDLE).join("estimates.json")).unwrap(),
    )
    .unwrap();
    let result = comparison.result(&reference).unwrap();
    let report = golden.uncertainty.as_ref().unwrap();
    assert_eq!(result.parameters.len(), report.parameter_summaries.len());
    for (estimate, summary) in result.parameters.iter().zip(&report.parameter_summaries) {
        assert_eq!(estimate.id, summary.descriptor.parameter);
        assert_eq!(estimate.chart, summary.descriptor.chart);
        assert_eq!(estimate.estimate, summary.natural.estimate);
        assert_eq!(
            estimate.standard_deviation,
            summary.natural.standard_deviation
        );
        assert_eq!(
            estimate.rse_percent,
            summary.relative_standard_error_percent
        );
        // No draws were taken: no interval is declared, and none is made up.
        assert!(estimate.interval.is_none());
    }
    let cl = result.parameters.iter().find(|p| p.id == "CL").unwrap();
    assert_eq!(cl.kind, "fixed_positive");
    assert_eq!(result.objective, golden.objective);
    assert!(result.converged);
    let spectrum = result.spectrum.as_ref().unwrap();
    assert_eq!(spectrum.operator, "full observed Laplace Hessian");
    assert_eq!(
        spectrum.eigenvalues.len(),
        report.metric_spectrum.directions.len()
    );
    assert_eq!(
        spectrum.rank_tolerance,
        report.metric_spectrum.rank_tolerance
    );
    assert_eq!(spectrum.outcome, "positive_definite");
    assert!(spectrum.qualified);
    assert!(result.audit.is_none());
    assert_eq!(result.settings.numerical_mode, "strict");
    assert_eq!(result.settings.latent_coordinates, "centered");
    assert!(!result.settings.held);

    // Every subject of the data cut is a row; the failed one stays in the denominator.
    let differences = comparison.subject_differences.as_ref().unwrap();
    assert_eq!(differences.objective_name, "LaplaceContinuous");
    assert_eq!(differences.rows.len(), 8);
    assert_eq!(
        differences.totals,
        SubjectTotals {
            subjects: 8,
            compared: 7,
            failed_in_any: 1,
            without_observations: 0
        }
    );
    let failed = differences
        .rows
        .iter()
        .find(|r| r.subject == "simple-03")
        .unwrap();
    assert_eq!(failed.reference_status, SubjectStatus::Evaluated);
    let term = &failed.candidates[candidate];
    assert_eq!(
        term.status,
        SubjectStatus::Failed {
            stage: "conditional_mode_search".into(),
            error_kind: "numerical_divergence".into()
        }
    );
    assert!(term.term.is_none() && term.difference.is_none());
    let evaluated = differences
        .rows
        .iter()
        .find(|r| r.subject == "simple-01")
        .unwrap();
    let term = &evaluated.candidates[candidate];
    assert_eq!(term.difference, Some(0.0));
    assert_eq!(term.term, evaluated.reference_term);
    let candidate_result = comparison.result(candidate).unwrap();
    assert!(!candidate_result.converged);
    assert_eq!(
        candidate_result
            .subjects
            .iter()
            .filter(|s| matches!(s.status, SubjectStatus::Failed { .. }))
            .count(),
        1
    );

    // Recorded once, read back, found by id and by the verifier.
    assert_eq!(
        store.record_comparison(&comparison).unwrap(),
        ManifestWrite::Written
    );
    assert_eq!(
        store.record_comparison(&comparison).unwrap(),
        ManifestWrite::Identical
    );
    assert_eq!(
        store.comparison(&comparison.comparison_id).unwrap(),
        comparison
    );
    let (kind, _) = store.manifest_by_id(&comparison.comparison_id).unwrap();
    assert_eq!(kind, "comparison");
    let verification = store.verify().unwrap();
    assert!(verification.valid, "{verification:?}");
    assert_eq!(verification.counts["comparisons"], 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn each_mismatched_input_is_named_and_never_enters_a_common_ranking() {
    let dir = scratch("mismatched");
    let (store, reference) = with_reference(&dir);
    let drop_subject = |events: &mut Value| {
        events["records"]
            .as_array_mut()
            .unwrap()
            .retain(|r| r["subject"] != "simple-08");
    };
    let agq = |estimates: &mut Value| {
        estimates["population_evaluation"]["objective_name"] =
            json!("AdaptiveGaussHermiteContinuous");
        estimates["marginal_approximation"] = json!({
            "objective_name": "AdaptiveGaussHermiteContinuous",
            "nodes_per_dimension": 3,
            "random_effect_dimension": 3,
            "nodes_per_subject": 27,
            "max_quadrature_points_per_subject": 100000,
            "centering_rule": "conditional mode",
            "scale": "exact conditional Hessian",
            "chart": "eta",
            "likelihood_normalization": "normalized",
        });
    };
    let proportional = |model: &mut Value| {
        model["scientific_model"]["endpoints"][0]["likelihood"] =
            json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"});
        model["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "SIGMA_ADD");
    };
    let expected_operator = |report: &mut Value| {
        report["request"]["metric_operator"] = json!("expected_block_product_information");
    };
    let expected_operator_in_estimates = |estimates: &mut Value| {
        estimates["uncertainty"]["request"]["metric_operator"] =
            json!("expected_block_product_information");
    };
    let relaxed = |policy: &mut Value| {
        policy["execution"] = json!({"numerical_mode": "relaxed"});
    };
    // A log-normal law scores the observation on another scale: another treatment class.
    let log_normal = |model: &mut Value| {
        model["scientific_model"]["endpoints"][0]["likelihood"] =
            json!({"kind": "log_normal", "sigma_log": "SIGMA_PROP"});
        model["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != "SIGMA_ADD");
    };
    let candidates: Vec<(&str, Vec<BundleEdit<'_>>)> = vec![
        (
            "import-20261018-120000-0002",
            vec![("events.json", &drop_subject)],
        ),
        (
            "import-20261018-120000-0003",
            vec![("estimates.json", &agq)],
        ),
        (
            "import-20261018-120000-0004",
            vec![("model/package.json", &proportional)],
        ),
        (
            "import-20261018-120000-0005",
            vec![
                ("parameter-uncertainty.json", &expected_operator),
                ("estimates.json", &expected_operator_in_estimates),
            ],
        ),
        (
            "import-20261018-120000-0006",
            vec![("runtime-policy.json", &relaxed)],
        ),
        (
            "import-20261018-120000-0008",
            vec![("model/package.json", &log_normal)],
        ),
    ];
    for (attempt, edits) in &candidates {
        let bundle = dir.join(attempt);
        rewrite_bundle(&bundle, attempt, edits);
        ingest(&store, &bundle, attempt);
    }
    let ids: Vec<String> = candidates.iter().map(|(a, _)| a.to_string()).collect();
    let comparison = compare(&store, &reference, &ids, None, &recorder()).unwrap();
    assert_eq!(comparison.counts.compared, 7);
    assert!(comparison.subject_differences.is_none());

    let failing = |rule: CheckRule| -> Vec<String> {
        let check = check(&comparison, rule);
        assert!(!check.holds, "{rule:?}");
        check
            .candidates
            .iter()
            .filter(|(_, value)| **value != check.reference)
            .map(|(attempt, _)| attempt.clone())
            .collect()
    };
    assert_eq!(failing(CheckRule::DataCut), vec![ids[0].clone()]);
    assert_eq!(
        failing(CheckRule::EffectiveObservations),
        vec![ids[0].clone()]
    );
    assert_eq!(
        failing(CheckRule::ObjectiveDeclaration),
        vec![ids[1].clone()]
    );
    // The proportional model is another declaration of the same class, `normal_family`: its
    // recorded value differs and the rule holds for it; the log-normal model is another class.
    assert_eq!(
        failing(CheckRule::LikelihoodTreatment),
        vec![ids[2].clone(), ids[5].clone()]
    );
    assert_eq!(
        failing(CheckRule::UncertaintyDefinition),
        vec![ids[3].clone()]
    );
    assert_eq!(failing(CheckRule::NumericalMode), vec![ids[4].clone()]);
    // The proportional model lost SIGMA_ADD, which is not shared; the shared charts agree.
    assert!(check(&comparison, CheckRule::ParameterCharts).holds);
    let objective = check(&comparison, CheckRule::ObjectiveDeclaration);
    assert_eq!(
        objective.candidates[&ids[1]],
        "AdaptiveGaussHermiteContinuous (3 nodes per dimension)"
    );
    assert_eq!(
        comparison.result(&ids[1]).unwrap().quadrature,
        Some(Quadrature {
            nodes_per_dimension: 3,
            grid_factor: "lower_cholesky_of_inverse".into()
        })
    );
    let likelihood = check(&comparison, CheckRule::LikelihoodTreatment);
    assert!(likelihood.reference.starts_with("DV: combined_normal "));
    assert!(likelihood.reference.ends_with("; class normal_family"));
    assert!(likelihood.candidates[&ids[2]].starts_with("DV: proportional_normal "));
    assert!(likelihood.candidates[&ids[2]].ends_with("; class normal_family"));
    assert!(likelihood.candidates[&ids[5]].starts_with("DV: log_normal "));
    assert!(likelihood.candidates[&ids[5]].ends_with("; class declaration"));
    let uncertainty = check(&comparison, CheckRule::UncertaintyDefinition);
    assert_eq!(uncertainty.gates, vec![Gate::Uncertainty]);
    assert!(uncertainty
        .reference
        .starts_with("metric operator full_observed_laplace_hessian"));

    let RankingVerdict::Incompatible { reasons } = &comparison.ranking else {
        panic!("{:?}", comparison.ranking);
    };
    // The uncertainty operator does not touch the ranking; the four other inputs do, the data
    // cut twice (the cut and the observations it holds).
    assert_eq!(reasons.len(), 5, "{reasons:?}");
    assert!(
        reasons
            .iter()
            .all(|r| !r.contains(&ids[3]) && !r.contains(&ids[2])),
        "{reasons:?}"
    );
    for (attempt, rule) in [
        (&ids[0], "data cut differs"),
        (&ids[1], "objective declaration differs"),
        (&ids[5], "likelihood treatment differs"),
        (&ids[4], "numerical mode differs"),
    ] {
        assert!(
            reasons
                .iter()
                .any(|r| r.starts_with(rule) && r.contains(attempt.as_str())),
            "{rule} for {attempt}: {reasons:?}"
        );
    }
    let UncertaintyVerdict::Incompatible { reasons } = &comparison.uncertainty else {
        panic!("{:?}", comparison.uncertainty);
    };
    assert_eq!(reasons.len(), 6, "{reasons:?}");
    assert!(reasons
        .iter()
        .any(|r| r.starts_with("uncertainty definition differs") && r.contains(&ids[3])));

    // The operator alone leaves the ranking commensurate and the uncertainty not.
    let operator_only = compare(&store, &reference, &[ids[3].clone()], None, &recorder()).unwrap();
    assert_eq!(operator_only.ranking, RankingVerdict::Commensurate);
    assert!(matches!(
        operator_only.uncertainty,
        UncertaintyVerdict::Incompatible { .. }
    ));
    assert!(operator_only.subject_differences.is_some());

    // The residual structure alone leaves the ranking commensurate: proportional against
    // combined error is a comparison of models, not of treatments.
    let residual_only = compare(&store, &reference, &[ids[2].clone()], None, &recorder()).unwrap();
    assert_eq!(residual_only.ranking, RankingVerdict::Commensurate);
    assert!(residual_only.subject_differences.is_some());
    let log_normal_only =
        compare(&store, &reference, &[ids[5].clone()], None, &recorder()).unwrap();
    assert!(matches!(
        log_normal_only.ranking,
        RankingVerdict::Incompatible { .. }
    ));

    // A candidate without an uncertainty report leaves the uncertainty unavailable, by name.
    let no_report = |estimates: &mut Value| {
        estimates["uncertainty"] = Value::Null;
    };
    let bundle = dir.join("no-report");
    rewrite_bundle(
        &bundle,
        "import-20261018-120000-0007",
        &[("estimates.json", &no_report)],
    );
    ingest(&store, &bundle, "import-20261018-120000-0007");
    let unavailable = compare(
        &store,
        &reference,
        &["import-20261018-120000-0007".into()],
        None,
        &recorder(),
    )
    .unwrap();
    assert_eq!(unavailable.ranking, RankingVerdict::Commensurate);
    assert_eq!(
        unavailable.uncertainty,
        UncertaintyVerdict::Unavailable {
            attempts: vec!["import-20261018-120000-0007".into()]
        }
    );
    let result = unavailable.result("import-20261018-120000-0007").unwrap();
    assert!(result.spectrum.is_none());
    // Without a report the estimates come from the fitted model with their domains' charts.
    let cl = result.parameters.iter().find(|p| p.id == "CL").unwrap();
    assert_eq!(
        (cl.kind.as_str(), cl.chart.as_str()),
        ("fixed", "log_positive")
    );
    assert!(cl.standard_deviation.is_none() && cl.rse_percent.is_none());
    assert!(result
        .parameters
        .iter()
        .any(|p| p.id == "omega_variance[ETA_CL]" && p.kind == "omega_variance"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn failed_and_indeterminate_candidates_stay_in_the_counts_and_an_audit_is_carried() {
    let dir = scratch("standing");
    let (store, reference) = with_reference(&dir);
    // A surface exploration on the same model and data: not a fit.
    let explore = "import-20261018-120000-0002";
    ingest(&store, &root().join(EXPLORE_BUNDLE), explore);
    // A failed attempt of the reference's analysis.
    let analysis = store.attempt(&reference).unwrap().analysis_id;
    let failed = Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: "fit-20261018-120000-0003".into(),
        analysis_id: analysis.clone(),
        fingerprint: store.analysis(&analysis).unwrap().fingerprint,
        job: None,
        execution: ExecutionRecord {
            state: JobState::Failed,
            started_at: Some("2026-10-18T12:00:00Z".into()),
            ended_at: Some("2026-10-18T12:01:00Z".into()),
            exit: None,
        },
        environment: store
            .run(&store.attempt(&reference).unwrap().run_id.unwrap())
            .unwrap()
            .environment,
        runtime: RuntimeRecord::default(),
        scientific_status: None,
        warnings_count: 0,
        failures_count: 0,
        run_id: None,
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    };
    store.record_attempt(&failed).unwrap();
    // A fit whose audit flagged a block.
    let audited = "import-20261018-120000-0004";
    let audit = |estimates: &mut Value| {
        estimates["conditional_hessian_audit"] = json!({
            "statistic": "smallest eigenvalue of the prior-whitened conditional Hessian",
            "objective": "LaplaceContinuous",
            "block_kind": "subject",
            "flag_below": 0.3,
            "total_blocks": 8,
            "audited_blocks": 8,
            "blocks_without_evaluation": 0,
            "flagged": [{
                "block": "simple-05",
                "finding": "nearly_singular",
                "smallest_prior_whitened_eigenvalue": 0.12,
                "variance_ratio_to_prior": 8.3,
                "widest_direction": [{"coordinate": "ETA_KA", "value": 0.99}],
            }],
            "not_audited": [{
                "block": "simple-06",
                "reason": "hessian_recompute_failed",
                "detail": "the Hessian could not be recomputed at the reported mode",
            }],
            "message": "1 of 8 subject blocks nearly singular against the prior; 1 not audited",
        });
    };
    let bundle = dir.join("audited");
    rewrite_bundle(&bundle, audited, &[("estimates.json", &audit)]);
    ingest(&store, &bundle, audited);

    let comparison = compare(
        &store,
        &reference,
        &[explore.into(), failed.attempt_id.clone(), audited.into()],
        Some("standing".into()),
        &recorder(),
    )
    .unwrap();
    assert_eq!(
        comparison.counts,
        Counts {
            candidates: 4,
            compared: 2,
            failed: 1,
            indeterminate: 1
        }
    );
    assert_eq!(
        comparison.candidate(explore).unwrap().standing,
        Standing::Indeterminate {
            reason: "command `surface-exploration` is not a fit".into()
        }
    );
    assert_eq!(
        comparison.candidate(&failed.attempt_id).unwrap().standing,
        Standing::Failed {
            reason: "attempt failed".into()
        }
    );
    assert_eq!(comparison.compared(), vec![reference.as_str(), audited]);
    assert_eq!(comparison.ranking, RankingVerdict::Commensurate);
    let carried = comparison.result(audited).unwrap().audit.as_ref().unwrap();
    assert_eq!(carried.flagged.len(), 1);
    assert_eq!(carried.flagged[0].block, "simple-05");
    assert_eq!(carried.flagged[0].finding, "nearly_singular");
    assert_eq!(carried.flagged[0].smallest_prior_whitened_eigenvalue, 0.12);
    assert_eq!(carried.not_audited[0].reason, "hessian_recompute_failed");
    assert!(carried.message.contains("nearly singular"));
    assert_eq!(carried.flag_below, 0.3);
    // A reference that cannot be compared is refused by name, not silently compared.
    let error = compare(
        &store,
        explore,
        std::slice::from_ref(&reference),
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("cannot be compared") && error.contains("not a fit"),
        "{error}"
    );
    let error = compare(&store, &reference, &[], None, &recorder())
        .unwrap_err()
        .to_string();
    assert!(error.contains("at least one candidate"), "{error}");
    let error = compare(
        &store,
        &reference,
        std::slice::from_ref(&reference),
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("is the reference"), "{error}");
    let error = compare(
        &store,
        &reference,
        &["fit-20261018-120000-9999".into()],
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("no attempt fit-20261018-120000-9999"),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_decision_freezes_its_universe_and_rationale_and_deletes_nothing() {
    let dir = scratch("decision");
    let (store, reference) = with_reference(&dir);
    let explore = "import-20261018-120000-0002";
    ingest(&store, &root().join(EXPLORE_BUNDLE), explore);
    let second = "import-20261018-120000-0003";
    let nudge = |estimates: &mut Value| {
        estimates["objective"] = json!(estimates["objective"].as_f64().unwrap() - 0.25);
    };
    let bundle = dir.join("second");
    rewrite_bundle(&bundle, second, &[("estimates.json", &nudge)]);
    ingest(&store, &bundle, second);
    let comparison = compare(
        &store,
        &reference,
        &[second.into(), explore.into()],
        None,
        &recorder(),
    )
    .unwrap();
    store.record_comparison(&comparison).unwrap();
    let _ = fs::remove_file(dir.join(layout::LOCK_FILE));
    let before = tree_files(&dir).unwrap();

    let input = |outcome: Outcome, exclusions: Vec<Exclusion>, rationale: &str| DecisionInput {
        comparison: comparison.comparison_id.clone(),
        exclusions,
        criteria: vec!["lower objective on the same data cut".into()],
        outcome,
        rationale: rationale.into(),
        supersedes: None,
    };
    // Refusals, by name.
    let refused =
        |input: DecisionInput| decide(&store, input, &recorder()).unwrap_err().to_string();
    let error = refused(input(
        Outcome::Selected {
            attempt_id: second.into(),
        },
        vec![],
        "   ",
    ));
    assert!(error.contains("rationale"), "{error}");
    let error = refused(input(
        Outcome::Selected {
            attempt_id: explore.into(),
        },
        vec![],
        "the exploration",
    ));
    assert!(
        error.contains("indeterminate") && error.contains("not a fit"),
        "{error}"
    );
    let error = refused(input(
        Outcome::Selected {
            attempt_id: "fit-20261018-120000-7777".into(),
        },
        vec![],
        "a stranger",
    ));
    assert!(error.contains("is not a candidate"), "{error}");
    let error = refused(input(
        Outcome::Selected {
            attempt_id: second.into(),
        },
        vec![Exclusion {
            attempt_id: second.into(),
            reason: "did not converge".into(),
        }],
        "excluded and selected",
    ));
    assert!(error.contains("is excluded"), "{error}");
    let error = refused(input(
        Outcome::Indeterminate,
        vec![Exclusion {
            attempt_id: "fit-20261018-120000-7777".into(),
            reason: "unknown".into(),
        }],
        "an exclusion of nothing",
    ));
    assert!(error.contains("names no candidate"), "{error}");
    let mut unknown_earlier = input(Outcome::Indeterminate, vec![], "supersedes nothing");
    unknown_earlier.supersedes = Some(format!("dec:{}", "0".repeat(64)));
    let error = refused(unknown_earlier);
    assert!(error.contains("no decision dec:"), "{error}");

    // The decision: the second fit, the exploration excluded for what it is.
    let decision = decide(
        &store,
        input(
            Outcome::Selected {
                attempt_id: second.into(),
            },
            vec![Exclusion {
                attempt_id: explore.into(),
                reason: "a surface exploration, not a fit".into(),
            }],
            "the lower objective on the same data cut and objective",
        ),
        &recorder(),
    )
    .unwrap();
    assert_eq!(
        decision.candidates,
        vec![reference.clone(), second.to_string(), explore.to_string()]
    );
    assert_eq!(
        decision.counts,
        DecisionCounts {
            candidates: 3,
            eligible: 2,
            failed: 0,
            indeterminate: 1,
            excluded: 1
        }
    );
    assert_eq!(
        store.record_decision(&decision).unwrap(),
        ManifestWrite::Written
    );
    assert_eq!(store.decision(&decision.decision_id).unwrap(), decision);
    let _ = fs::remove_file(dir.join(layout::LOCK_FILE));
    let after = tree_files(&dir).unwrap();
    let added: Vec<&String> = after.keys().filter(|k| !before.contains_key(*k)).collect();
    assert_eq!(
        added,
        vec![&layout::manifest_path(
            layout::DECISIONS_DIR,
            &decision.decision_id
        )]
    );
    assert!(before.iter().all(|(k, v)| after.get(k) == Some(v)));
    let verification = store.verify().unwrap();
    assert!(verification.valid, "{verification:?}");
    assert_eq!(verification.counts["decisions"], 1);

    // A later decision supersedes it; both stay, and the earlier is named.
    let mut revisited = input(
        Outcome::Indeterminate,
        vec![],
        "neither fit converged under the stricter stopping rule; decide after refitting",
    );
    revisited.supersedes = Some(decision.decision_id.clone());
    let later = decide(&store, revisited, &recorder()).unwrap();
    store.record_decision(&later).unwrap();
    assert_eq!(
        later.supersedes.as_deref(),
        Some(decision.decision_id.as_str())
    );
    assert!(store.decision(&decision.decision_id).is_ok());
    assert_eq!(store.list_ids(layout::DECISIONS_DIR).unwrap().len(), 2);
    assert!(store.verify().unwrap().valid);
    // A decision over a comparison the store does not hold is refused.
    let mut orphan = decision.clone();
    orphan.comparison = format!("cmp:{}", "1".repeat(64));
    let orphan = orphan.with_id().unwrap();
    let error = store.record_decision(&orphan).unwrap_err().to_string();
    assert!(error.contains("no comparison cmp:1"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}

/// A completed attempt of the reference's analysis, recorded by hand with the run it names.
fn completed_attempt(
    store: &Store,
    reference: &str,
    attempt_id: &str,
    run_id: Option<String>,
    scientific_status: Option<mantra_interop::bundle::RunBundleStatus>,
) -> Attempt {
    let origin = store.attempt(reference).unwrap();
    let attempt = Attempt {
        schema_version: ATTEMPT_SCHEMA.into(),
        attempt_id: attempt_id.into(),
        analysis_id: origin.analysis_id.clone(),
        fingerprint: origin.fingerprint.clone(),
        job: None,
        execution: ExecutionRecord {
            state: JobState::Completed,
            started_at: Some("2026-10-18T12:00:00Z".into()),
            ended_at: Some("2026-10-18T12:01:00Z".into()),
            exit: None,
        },
        environment: origin.environment.clone(),
        runtime: RuntimeRecord::default(),
        scientific_status,
        warnings_count: 0,
        failures_count: 0,
        run_id,
        reused_from: None,
        failure: None,
        external: None,
        activity: None,
    };
    store.record_attempt(&attempt).unwrap();
    attempt
}

/// The reference's run record under another bundle id, with `edit` applied, recorded.
fn derived_run(
    store: &Store,
    reference: &str,
    bundle_id: &str,
    attempt_id: &str,
    edit: &dyn Fn(&mut RunRecord),
) -> String {
    let origin_run = store.attempt(reference).unwrap().run_id.unwrap();
    let mut run = store.run(&origin_run).unwrap();
    run.bundle_id = bundle_id.into();
    run.run_id = format!("run-{bundle_id}");
    run.attempt_id = attempt_id.into();
    edit(&mut run);
    store.record_run(&run).unwrap();
    run.run_id
}

#[test]
fn every_standing_short_of_a_fit_result_is_named_and_kept_in_the_counts() {
    use mantra_interop::bundle::RunBundleStatus;
    let dir = scratch("short-of-a-result");
    let (store, reference) = with_reference(&dir);
    let reference_run = store.attempt(&reference).unwrap().run_id.unwrap();
    let garbage = |bytes: &[u8]| store.publish_object(bytes).unwrap();
    let not_events = garbage(b"{\"schema_version\": \"mantra.events/v1alpha5\", \"records\": 1}\n");
    let not_a_model = garbage(b"{\"schema_version\": \"mantra.model-package/v0\"}\n");
    let not_a_result = garbage(b"{\"objective\": \"none\"}\n");

    // The result's own status is failed, though the attempt completed.
    let status_failed = "fit-20261018-120000-0011";
    completed_attempt(
        &store,
        &reference,
        status_failed,
        Some(reference_run.clone()),
        Some(RunBundleStatus::Failed),
    );
    // Completed with no result recorded.
    let no_result = "fit-20261018-120000-0012";
    completed_attempt(&store, &reference, no_result, None, None);
    // A run record that is gone from the store after the attempt named it.
    let run_gone = "fit-20261018-120000-0013";
    let gone = derived_run(&store, &reference, "gone", run_gone, &|_| {});
    completed_attempt(
        &store,
        &reference,
        run_gone,
        Some(gone.clone()),
        Some(RunBundleStatus::Success),
    );
    fs::remove_file(dir.join(layout::manifest_path(layout::RUNS_DIR, &gone))).unwrap();
    // A run without the estimates artifact.
    let no_estimates = "fit-20261018-120000-0014";
    let run = derived_run(&store, &reference, "no-estimates", no_estimates, &|run| {
        run.artifacts.retain(|a| a.kind != "fit_estimates");
    });
    completed_attempt(
        &store,
        &reference,
        no_estimates,
        Some(run),
        Some(RunBundleStatus::Success),
    );
    // A run without the configuration artifact: compared, with the settings it cannot state
    // left unstated.
    let no_config = "fit-20261018-120000-0015";
    let run = derived_run(&store, &reference, "no-config", no_config, &|run| {
        run.artifacts.retain(|a| a.kind != "fit_configuration");
    });
    completed_attempt(
        &store,
        &reference,
        no_config,
        Some(run),
        Some(RunBundleStatus::Success),
    );
    // Payloads that are present but are not what the record says they are.
    let bad_events = "fit-20261018-120000-0016";
    let run = derived_run(&store, &reference, "bad-events", bad_events, &|run| {
        run.events.digest = not_events.clone();
    });
    completed_attempt(
        &store,
        &reference,
        bad_events,
        Some(run),
        Some(RunBundleStatus::Success),
    );
    let bad_model = "fit-20261018-120000-0017";
    let run = derived_run(&store, &reference, "bad-model", bad_model, &|run| {
        run.model.digest = not_a_model.clone();
    });
    completed_attempt(
        &store,
        &reference,
        bad_model,
        Some(run),
        Some(RunBundleStatus::Success),
    );
    let bad_estimates = "fit-20261018-120000-0018";
    let run = derived_run(&store, &reference, "bad-estimates", bad_estimates, &|run| {
        for artifact in &mut run.artifacts {
            if artifact.kind == "fit_estimates" {
                artifact.digest = not_a_result.clone();
            }
        }
    });
    completed_attempt(
        &store,
        &reference,
        bad_estimates,
        Some(run),
        Some(RunBundleStatus::Success),
    );

    let ids: Vec<String> = [
        status_failed,
        no_result,
        run_gone,
        no_estimates,
        no_config,
        bad_events,
        bad_model,
        bad_estimates,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let comparison = compare(&store, &reference, &ids, None, &recorder()).unwrap();
    assert!(comparison.validate().is_ok());
    assert_eq!(
        comparison.counts,
        Counts {
            candidates: 9,
            compared: 2,
            failed: 4,
            indeterminate: 3
        }
    );
    assert_eq!(comparison.compared(), vec![reference.as_str(), no_config]);
    let standing = |id: &str| comparison.candidate(id).unwrap().standing.clone();
    let failed = |reason: &str| Standing::Failed {
        reason: reason.into(),
    };
    let indeterminate = |reason: &str| Standing::Indeterminate {
        reason: reason.into(),
    };
    assert_eq!(
        standing(status_failed),
        failed("the result's status is failed")
    );
    assert_eq!(standing(no_result), indeterminate("no result was recorded"));
    assert_eq!(
        standing(run_gone),
        indeterminate(&format!("no run {gone} in the project"))
    );
    assert_eq!(
        standing(no_estimates),
        indeterminate(
            "the run holds no fit result (an artifact of kind `fit_estimates`, \
             `fit_stage_result` or `qsp_fit_result`)"
        )
    );
    let Standing::Failed { reason } = standing(bad_events) else {
        panic!("{:?}", standing(bad_events));
    };
    assert!(reason.starts_with("events.json does not load"), "{reason}");
    let Standing::Failed { reason } = standing(bad_model) else {
        panic!("{:?}", standing(bad_model));
    };
    assert!(
        reason.starts_with("model/package.json does not load"),
        "{reason}"
    );
    let Standing::Failed { reason } = standing(bad_estimates) else {
        panic!("{:?}", standing(bad_estimates));
    };
    assert!(
        reason.starts_with("estimates.json does not parse as a fit result"),
        "{reason}"
    );
    for id in [status_failed, bad_events, bad_model, bad_estimates] {
        assert_eq!(standing(id).word(), "failed", "{id}");
    }
    for id in [no_result, run_gone, no_estimates] {
        assert_eq!(standing(id).word(), "indeterminate", "{id}");
    }
    assert_eq!(standing(no_config).word(), "compared");
    assert_eq!(
        SubjectStatus::Failed {
            stage: "conditional_mode_search".into(),
            error_kind: "numerical_divergence".into()
        }
        .word(),
        "failed"
    );
    // Without its configuration the compared result states no iteration cap and the defaults
    // of what it cannot read; the reference states its own.
    let without = comparison.result(no_config).unwrap();
    assert!(without.settings.max_iterations.is_none());
    assert!(without.settings.conditional_hessian_flag_below.is_none());
    assert_eq!(without.settings.latent_coordinates, "centered");
    assert_eq!(without.settings.fixed_effect_metric, "auto");
    let with = comparison.result(&reference).unwrap();
    assert!(with.settings.max_iterations.is_some());
    assert_eq!(without.objective, with.objective);
    assert_eq!(comparison.ranking, RankingVerdict::Commensurate);

    // A candidate named twice is refused by name.
    let error = compare(
        &store,
        &reference,
        &[no_config.into(), no_config.into()],
        None,
        &recorder(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains(&format!("candidate {no_config} is named twice")),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn without_a_report_the_estimates_take_their_domains_charts_and_an_undeclared_covariance_is_not_made_up(
) {
    let dir = scratch("no-report-charts");
    let (store, reference) = with_reference(&dir);
    // No uncertainty report, and the additive residual scale declared on the real line.
    let candidate = "import-20261018-120000-0002";
    let real_scale = |estimates: &mut Value| {
        estimates["uncertainty"] = Value::Null;
        let parameters = estimates["model"]["parameters"].as_array_mut().unwrap();
        let sigma_add = parameters
            .iter_mut()
            .find(|p| p["id"] == "SIGMA_ADD")
            .unwrap();
        sigma_add["domain"] = json!("real");
    };
    let bundle = dir.join("candidate");
    rewrite_bundle(&bundle, candidate, &[("estimates.json", &real_scale)]);
    ingest(&store, &bundle, candidate);
    // A result whose fitted block declares neither its covariance nor its factor.
    let undeclared = "import-20261018-120000-0003";
    let no_covariance = |estimates: &mut Value| {
        estimates["uncertainty"] = Value::Null;
        let block = &mut estimates["model"]["random_effects"][0];
        block["covariance"] = json!([]);
        block.as_object_mut().unwrap().remove("covariance_cholesky");
    };
    let bundle = dir.join("undeclared");
    rewrite_bundle(&bundle, undeclared, &[("estimates.json", &no_covariance)]);
    ingest(&store, &bundle, undeclared);

    let comparison = compare(
        &store,
        &reference,
        &[candidate.into(), undeclared.into()],
        None,
        &recorder(),
    )
    .unwrap();
    assert!(comparison.validate().is_ok());
    assert_eq!(comparison.compared(), vec![reference.as_str(), candidate]);
    let result = comparison.result(candidate).unwrap();
    let chart = |id: &str| {
        result
            .parameters
            .iter()
            .find(|p| p.id == id)
            .unwrap()
            .chart
            .clone()
    };
    // A residual scale on the real line keeps its own chart; a nonnegative one is charted as
    // positive, as the fitters chart it.
    assert_eq!(chart("SIGMA_ADD"), ParameterDomain::Real.chart_name());
    assert_eq!(chart("SIGMA_PROP"), ParameterDomain::Positive.chart_name());
    assert_eq!(chart("CL"), "log_positive");
    let omega: Vec<&ParameterEstimate> = result
        .parameters
        .iter()
        .filter(|p| p.kind.starts_with("omega_"))
        .collect();
    assert_eq!(omega.len(), 6, "{omega:?}");
    assert!(omega.iter().all(|p| p.estimate.is_finite()), "{omega:?}");
    assert!(omega
        .iter()
        .any(|p| p.id == "omega_covariance[ETA_V,ETA_CL]"));
    // The changed chart is a difference in the shared parameters, which gates the uncertainty
    // and not the ranking; the missing report leaves the uncertainty unavailable.
    let charts = check(&comparison, CheckRule::ParameterCharts);
    assert!(!charts.holds);
    assert!(charts.candidates[candidate].contains("SIGMA_ADD: identity_euclidean"));
    assert_eq!(comparison.ranking, RankingVerdict::Commensurate);
    assert_eq!(
        comparison.uncertainty,
        UncertaintyVerdict::Unavailable {
            attempts: vec![candidate.into()]
        }
    );
    // The block without a covariance has no cell to report: the result is failed by name,
    // never carried with a number made up for its cells.
    assert_eq!(
        comparison.candidate(undeclared).unwrap().standing,
        Standing::Failed {
            reason: "estimates.json declares no 3 x 3 covariance for block IIV: neither the matrix nor its Cholesky factor".into()
        }
    );
    assert_eq!(comparison.counts.failed, 1);
    // Recorded and read back as it was computed.
    store.record_comparison(&comparison).unwrap();
    assert_eq!(
        store.comparison(&comparison.comparison_id).unwrap(),
        comparison
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_subject_without_observations_and_an_aggregate_record_are_counted_as_what_they_are() {
    let dir = scratch("without-observations");
    let store = init(&dir);
    // simple-08 keeps its records with every observation missing; simple-01's first observation
    // is a reported summary. The fit evaluated the seven subjects with something to evaluate.
    let events = |events: &mut Value| {
        for record in events["records"].as_array_mut().unwrap() {
            if record["kind"] != "observation" {
                continue;
            }
            if record["subject"] == "simple-08" {
                record["kind"] = json!("missing_observation");
                record.as_object_mut().unwrap().remove("value");
            } else if record["subject"] == "simple-01" && record["source_row"] == 1 {
                record["kind"] = json!("aggregate_observation");
            }
        }
    };
    let estimates = |estimates: &mut Value| {
        let evaluation = &mut estimates["population_evaluation"];
        evaluation["subjects"]
            .as_array_mut()
            .unwrap()
            .retain(|s| s["subject"] != "simple-08");
        evaluation["total_subjects"] = json!(7);
        evaluation["evaluated_subjects"] = json!(7);
    };
    let reference = "import-20261018-120000-0001";
    let candidate = "import-20261018-120000-0002";
    for attempt in [reference, candidate] {
        let bundle = dir.join(attempt);
        rewrite_bundle(
            &bundle,
            attempt,
            &[("events.json", &events), ("estimates.json", &estimates)],
        );
        ingest(&store, &bundle, attempt);
    }
    let comparison = compare(&store, reference, &[candidate.into()], None, &recorder()).unwrap();
    assert!(comparison.validate().is_ok());
    assert_eq!(comparison.ranking, RankingVerdict::Commensurate);
    let observations = check(&comparison, CheckRule::EffectiveObservations);
    assert!(observations.holds);
    assert_eq!(
        observations.reference,
        "observed 55, censored 0, aggregate 1, excluded 0, missing 8; subjects 8, with observations 7"
    );
    let differences = comparison.subject_differences.as_ref().unwrap();
    assert_eq!(differences.rows.len(), 8);
    assert_eq!(
        differences.totals,
        SubjectTotals {
            subjects: 8,
            compared: 7,
            failed_in_any: 0,
            without_observations: 1
        }
    );
    let row = differences
        .rows
        .iter()
        .find(|r| r.subject == "simple-08")
        .unwrap();
    assert_eq!(row.reference_status, SubjectStatus::NoObservations);
    assert!(row.reference_term.is_none());
    let term = &row.candidates[candidate];
    assert_eq!(term.status, SubjectStatus::NoObservations);
    assert_eq!(term.status.word(), "no observations");
    assert!(term.term.is_none() && term.difference.is_none());
    let result = comparison.result(reference).unwrap();
    assert_eq!(
        result
            .subjects
            .iter()
            .filter(|s| s.status == SubjectStatus::Evaluated)
            .count(),
        7
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn compare_loaded_over_in_memory_fits_equals_compare_over_the_store() {
    let dir = scratch("loaded");
    let (store, reference) = with_reference(&dir);
    let candidate = "import-20261018-120000-0002";
    let bundle = dir.join("candidate");
    let moved = |estimates: &mut Value| {
        estimates["objective"] = json!(estimates["objective"].as_f64().unwrap() - 2.0);
    };
    rewrite_bundle(&bundle, candidate, &[("estimates.json", &moved)]);
    ingest(&store, &bundle, candidate);
    let recorded = compare(&store, &reference, &[candidate.into()], None, &recorder()).unwrap();

    // The same fits, loaded by hand from the two bundles, under ids that are not attempt ids.
    let load = |dir: &Path, id: &str| -> Loaded {
        let read = |name: &str| fs::read(dir.join(name)).unwrap();
        let result: mantra_fit::FitResult =
            serde_json::from_slice(&read("estimates.json")).unwrap();
        let config: mantra_fit::FitConfig =
            serde_json::from_slice(&read("configuration.json")).unwrap();
        let policy = serde_json::from_slice(&read("runtime-policy.json")).unwrap();
        let events = mantra_data::load_event_document(&read("events.json"))
            .unwrap()
            .document;
        let model = mantra_model::load_model_package(&read("model/package.json"))
            .unwrap()
            .package
            .scientific_model;
        Loaded {
            candidate: Candidate {
                attempt_id: id.into(),
                analysis_id: String::new(),
                revision_id: String::new(),
                view_id: String::new(),
                run_id: None,
                execution_state: JobState::Completed,
                scientific_status: None,
                standing: Standing::Compared,
            },
            fit: Some(LoadedFit {
                result: result.into(),
                config: Some(config),
                policy,
                events,
                model,
                effective_digest: "cut".into(),
            }),
        }
    };
    let loaded = vec![
        load(&root().join(GOLDEN_BUNDLE), "cand:reference"),
        load(&bundle, "cand:moved"),
    ];
    let body = compare_loaded("cand:reference", &loaded).unwrap();
    assert_eq!(body.ranking, recorded.ranking);
    assert_eq!(body.uncertainty, recorded.uncertainty);
    assert_eq!(body.counts, recorded.counts);
    assert_eq!(body.results.len(), 2);
    assert_eq!(body.results[1].objective, recorded.results[1].objective);
    assert_eq!(body.results[1].parameters, recorded.results[1].parameters);
    assert_eq!(
        body.subject_differences.as_ref().map(|d| &d.totals),
        recorded.subject_differences.as_ref().map(|d| &d.totals)
    );
    // The only difference is the data-cut value, which the store takes from its view.
    for (ours, theirs) in body.checks.iter().zip(&recorded.checks) {
        assert_eq!(ours.rule, theirs.rule);
        assert_eq!(ours.holds, theirs.holds);
        if ours.rule != CheckRule::DataCut {
            assert_eq!(ours.reference, theirs.reference);
        }
    }
    // The record's own validation parses attempt ids; the body's does not.
    assert!(body.validate().is_ok());
    let record = Comparison::from_body(body, &recorder(), None)
        .with_id()
        .unwrap();
    let error = record.validate().unwrap_err();
    assert!(error.contains("cand:reference"), "{error}");
    assert_eq!(recorded.body().validate(), Ok(()));
    let _ = fs::remove_dir_all(&dir);
}
