//! Issue #237: the MIE design evaluator on the crossover analogue's smoke request (two
//! candidates, a null and an alternative truth, three studies each, the geometric arm).
//!
//! A study's outcome must be what the observed-study analysis gives the same simulated data (the
//! evaluator calls that analysis, never a proxy); every study stays in its denominator; the report
//! is bitwise the same on one and four threads, and a run resumed from a partial checkpoint
//! reports exactly what a fresh run does.

use mantra_data::{load_event_document, CanonicalEventDocument};
use mantra_design::mie_be::{
    evaluate_design, materialize, replicate_seed, simulate_study, CheckpointFile, DesignRun,
    MieBeDesignReport, MieBeDesignRequest, NoStore, OutcomeStore, StudySink, StudyStatus,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/mie_bioequivalence/fixtures"
);

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}")).unwrap()
}

fn package(name: &str) -> ModelPackage {
    load_model_package(&read(name)).unwrap().package
}

fn events(name: &str) -> CanonicalEventDocument {
    load_event_document(&read(name)).unwrap().document
}

struct Inputs {
    analysis: ModelPackage,
    template: CanonicalEventDocument,
    scenario: CanonicalEventDocument,
    truths: Vec<(mantra_design::mie_be::request::TruthSpec, ModelPackage)>,
    request: MieBeDesignRequest,
}

/// The smoke request cut to `candidates` candidates and `replicates` studies, so each test stays
/// within the per-change gate's budget.
fn inputs_cut(candidates: usize, replicates: usize) -> Inputs {
    let mut request: MieBeDesignRequest =
        serde_json::from_slice(&read("design_smoke.request.json")).unwrap();
    request.candidates.truncate(candidates);
    request.replicates = replicates;
    if let Some(screen) = request.identifiability.as_mut() {
        screen.virtual_subjects = 40;
    }
    Inputs {
        analysis: package("analysis.model.json"),
        template: events(&request.design_template),
        scenario: events(&request.analysis.scenario),
        truths: request
            .truths
            .iter()
            .map(|truth| (truth.clone(), package(&truth.model)))
            .collect(),
        request,
    }
}

/// Every study the evaluator simulated, as it wrote them.
#[derive(Default)]
struct Collected(std::sync::Mutex<Vec<(String, String, usize, CanonicalEventDocument)>>);

impl StudySink for Collected {
    fn simulated(
        &self,
        candidate: &str,
        truth: &str,
        replicate: usize,
        study: &CanonicalEventDocument,
    ) -> mantra_types::Result<()> {
        self.0
            .lock()
            .unwrap()
            .push((candidate.into(), truth.into(), replicate, study.clone()));
        Ok(())
    }
}

fn evaluate(inputs: &Inputs, threads: usize, store: &dyn OutcomeStore) -> MieBeDesignReport {
    evaluate_with(inputs, threads, store, None)
}

fn evaluate_with(
    inputs: &Inputs,
    threads: usize,
    store: &dyn OutcomeStore,
    studies: Option<&dyn StudySink>,
) -> MieBeDesignReport {
    evaluate_design(&DesignRun {
        analysis: &inputs.analysis,
        design_template: &inputs.template,
        scenario: &inputs.scenario,
        truths: &inputs.truths,
        request: &inputs.request,
        policy: &RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        },
        store,
        studies,
    })
    .unwrap()
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn every_study_is_in_its_denominator_and_the_report_is_thread_invariant() {
    let inputs = inputs_cut(2, 1);
    let report = evaluate(&inputs, 1, &NoStore);
    assert_eq!(
        report.outcomes.len(),
        2 * 2,
        "candidates x truths x replicates"
    );
    for characteristic in &report.characteristics {
        assert_eq!(characteristic.studies, 1);
        let counted: usize = characteristic.status_counts.values().sum();
        assert_eq!(counted, 1);
    }
    assert_eq!(report.assessments.len(), 2);
    assert_eq!(report.selections.len(), 1);
    assert_eq!(report.identifiability.len(), 4);
    let again = evaluate(&inputs, 4, &NoStore);
    assert!(
        serde_json::to_vec(&report).unwrap() == serde_json::to_vec(&again).unwrap(),
        "one and four threads"
    );
}

/// Each replicate's outcome is the observed-study analysis of its data with that replicate's
/// own random numbers: the uncertainty draws and the MIE kernel's streams keyed by the replicate
/// (`replicate_seed`). With the declared seeds reused, every study drew the same normals, and the
/// SIR arm's Monte Carlo error became one shift of every study's interval; two replicates are
/// checked so that a shared stream fails here.
#[test]
fn a_study_s_outcome_is_the_observed_study_analysis_of_its_data() {
    let mut inputs = inputs_cut(1, 2);
    inputs.request.identifiability = None;
    let written = Collected::default();
    let report = evaluate_with(&inputs, 1, &NoStore, Some(&written));
    let written = written.0.into_inner().unwrap();
    assert_eq!(
        written.len(),
        2 * inputs.truths.len(),
        "one study per truth and replicate"
    );
    let request = &inputs.request;
    let candidate = &request.candidates[0];
    let (truth, truth_package) = &inputs.truths[1];
    let population = mantra_data::compile_event_document(
        &materialize(&inputs.template, candidate, &request.analysis.mie).unwrap(),
    )
    .unwrap();
    let truth_plan = mantra_fit::compile_with_held(truth_package, None, &population).unwrap();
    let policy = RuntimePolicy::default();
    for replicate in 0..2 {
        let data = simulate_study(
            &truth_plan,
            &truth_package.semantic_hash().unwrap(),
            &population,
            request.seed,
            replicate,
            request.replicates,
            &policy,
        )
        .unwrap();
        // The study written for an external comparator is the data the evaluator analysed.
        let (_, _, _, document) = written
            .iter()
            .find(|(c, t, r, _)| c == &candidate.id && t == &truth.id && *r == replicate)
            .unwrap();
        assert_eq!(
            serde_json::to_value(mantra_data::compile_event_document(document).unwrap()).unwrap(),
            serde_json::to_value(&data).unwrap()
        );
        let plan =
            mantra_fit::compile_with_held(&inputs.analysis, request.analysis.held.as_ref(), &data)
                .unwrap();
        let mut fit = mantra_fit::fit_any(
            request.analysis.optimizer,
            &plan,
            &data,
            &policy,
            &mantra_fit::FitConfig {
                max_iterations: request.analysis.max_iterations,
                ..mantra_fit::FitConfig::default()
            },
            &mantra_fit::LatentStructureSettings::default(),
        )
        .unwrap();
        let mut uncertainty = mantra_fit::AnyUncertaintyRequest::parse(
            fit.latent_structure(),
            None,
            Some(100),
            false,
        )
        .unwrap();
        uncertainty.reseed_draws(|declared| {
            replicate_seed(request.seed, replicate, "geometric_draws", declared)
        });
        assert!(mantra_fit::record_uncertainty_for(
            &inputs.analysis,
            &mut fit,
            &data,
            &policy,
            &uncertainty
        )
        .is_none());
        let ensemble = mantra_fit::UncertaintyEnsemble::from_fit(
            &inputs.analysis,
            &fit,
            &data,
            mantra_fit::UncertaintySource::Recorded,
            true,
        )
        .unwrap();
        let outcome = report
            .outcomes
            .iter()
            .find(|o| {
                o.candidate == candidate.id && o.truth == truth.id && o.replicate == replicate
            })
            .unwrap();
        if !ensemble.provenance.qualified {
            // The provider's own record of why, which depends on the replicate's draws.
            assert_eq!(
                outcome.status,
                StudyStatus::UncertaintyUnqualified {
                    qualification: ensemble.provenance.qualification.clone()
                },
                "replicate {replicate}"
            );
            continue;
        }
        let mut mie = request.analysis.mie.clone();
        mie.seed = replicate_seed(request.seed, replicate, "mie_be", mie.seed);
        let direct = mantra_evidence::mie_be::analyse(&mantra_evidence::mie_be::MieBeInputs {
            package: &inputs.analysis,
            study: &data,
            fit: &fit,
            ensemble: &ensemble,
            scenario: &inputs.scenario,
            request: &mie,
            policy: &policy,
        })
        .unwrap();
        let StudyStatus::Analysed {
            verdict, metrics, ..
        } = &outcome.status
        else {
            panic!("the study was analysed: {:?}", outcome.status)
        };
        assert_eq!(*verdict, direct.decision.verdict, "replicate {replicate}");
        for (metric, decision) in metrics.iter().zip(&direct.metrics) {
            assert_eq!(metric.lower, decision.lower, "replicate {replicate}");
            assert_eq!(metric.upper, decision.upper, "replicate {replicate}");
        }
    }
}

/// A replicate's seed depends on the design seed, the replicate, the stream's purpose and the
/// seed the request declared, and on nothing else.
#[test]
fn every_replicate_draws_its_own_provider_streams() {
    let seed =
        |design, replicate, purpose, declared| replicate_seed(design, replicate, purpose, declared);
    let base = seed(23701, 0, "sir", 20260908);
    assert_eq!(base, seed(23701, 0, "sir", 20260908));
    for other in [
        seed(23701, 1, "sir", 20260908),
        seed(23702, 0, "sir", 20260908),
        seed(23701, 0, "geometric_draws", 20260908),
        seed(23701, 0, "sir", 1),
    ] {
        assert_ne!(base, other);
    }
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_resumed_evaluation_reports_what_a_fresh_one_does() {
    let inputs = inputs_cut(1, 2);
    let fresh = evaluate(&inputs, 2, &NoStore);
    let dir = std::env::temp_dir().join(format!("mantra-mie-design-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("checkpoint.ndjson");
    {
        let store = CheckpointFile::open(&path).unwrap();
        evaluate(&inputs, 2, &store);
    }
    // Keep the first two outcomes only, as an interrupted run would have.
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text.lines().count(), 4);
    let kept: Vec<&str> = text.lines().take(2).collect();
    std::fs::write(&path, kept.join("\n") + "\n").unwrap();
    let store = CheckpointFile::open(&path).unwrap();
    let resumed = evaluate(&inputs, 2, &store);
    assert!(serde_json::to_vec(&fresh).unwrap() == serde_json::to_vec(&resumed).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// One synthetic outcome of the smoke request's first candidate at its null truth.
fn outcome(replicate: usize, status: &str) -> mantra_design::mie_be::StudyOutcome {
    let metric = |verdict: &str| {
        serde_json::json!({"verdict": verdict, "lower": 0.75, "upper": 0.85, "median": 0.8,
                           "draws_failed": 0})
    };
    let mut value = serde_json::json!({
        "arm": "geometric", "candidate": "n12_rich", "truth": "low_080", "replicate": replicate,
    });
    match status {
        "pass" | "fail" => {
            value["status"] = "analysed".into();
            value["verdict"] = status.into();
            value["metrics"] = ["cmax", "auc_0_24", "auc_0_inf"]
                .iter()
                .map(|id| {
                    let mut m = metric(status);
                    m["metric"] = (*id).into();
                    m
                })
                .collect();
        }
        "unqualified" => {
            value["status"] = "uncertainty_unqualified".into();
            value["qualification"] = serde_json::json!({"qualified": false});
        }
        other => value["status"] = other.into(),
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn unqualified_studies_are_counted_as_not_be_by_default_or_declared_out_of_the_denominator() {
    use mantra_design::mie_be::report::{assess, characteristic};
    use mantra_design::mie_be::UnqualifiedStudies;
    let inputs = inputs_cut(1, 20);
    // 20 studies at the null truth: 2 pass, 12 fail, 5 unqualified, 1 fit not converged.
    let outcomes: Vec<_> = (0..20)
        .map(|i| {
            outcome(
                i,
                match i {
                    0 | 1 => "pass",
                    2..=13 => "fail",
                    14..=18 => "unqualified",
                    _ => "fit_not_converged",
                },
            )
        })
        .collect();
    let refs: Vec<_> = outcomes.iter().collect();
    let truth = &inputs.request.truths[0];
    let candidate = &inputs.request.candidates[0];
    let rate_of = |unqualified: UnqualifiedStudies| {
        let mut request = inputs.request.clone();
        request.gates.unqualified_studies = unqualified;
        let c = characteristic(&request, "geometric", "n12_rich", truth, &refs);
        let a = assess(&request, "geometric", candidate, &[&c], false);
        (c, a)
    };

    let (counted, counted_gates) = rate_of(UnqualifiedStudies::CountedNotBioequivalent);
    assert_eq!(counted.studies, 20);
    assert_eq!(counted.excluded_from_rate, 0);
    assert_eq!(counted.be_rate, 2.0 / 20.0);
    assert!(!serde_json::to_string(&counted)
        .unwrap()
        .contains("excluded_from_rate"));

    let (excluded, excluded_gates) = rate_of(UnqualifiedStudies::Excluded);
    // The unqualified studies leave the denominator; the unconverged fit stays in it.
    assert_eq!(excluded.studies, 20);
    assert_eq!(excluded.excluded_from_rate, 5);
    assert_eq!(excluded.status_counts["uncertainty_unqualified"], 5);
    assert_eq!(excluded.be_rate, 2.0 / 15.0);
    assert_ne!(excluded.be_interval, counted.be_interval);
    // The type-I region is the binomial region at the rate's own denominator.
    assert_ne!(
        excluded_gates.type_one_error[0].region,
        counted_gates.type_one_error[0].region
    );
    // Either way the unqualified studies are read by the uncertainty-failure gate.
    assert_eq!(excluded_gates.uncertainty_failure_rate, 5.0 / 20.0);
    assert_eq!(
        excluded_gates.uncertainty_failure_rate,
        counted_gates.uncertainty_failure_rate
    );
    // A request that never declared the option keeps its bytes.
    assert!(!serde_json::to_string(&inputs.request.gates)
        .unwrap()
        .contains("unqualified_studies"));
}

/// What the evaluator cannot define is refused by name before any study is simulated.
#[test]
fn a_design_request_that_cannot_be_evaluated_is_refused_by_name() {
    type Edit = fn(&mut MieBeDesignRequest);
    let cases: [(&str, Edit, &str); 13] = [
        (
            "schema",
            |r| r.schema_version = "x".into(),
            "schema_version",
        ),
        (
            "analysis",
            |r| r.analysis.mie.metrics.clear(),
            "primary metric",
        ),
        ("no arm", |r| r.arms.clear(), "needs an arm"),
        (
            "arm twice",
            |r| r.arms.push(r.arms[0].clone()),
            "arm `geometric` is named twice",
        ),
        (
            "truth twice",
            |r| r.truths.push(r.truths[0].clone()),
            "truth `low_080` is named twice",
        ),
        (
            "candidate twice",
            |r| r.candidates.push(r.candidates[0].clone()),
            "candidate `n12_rich` is named twice",
        ),
        (
            "empty sequence",
            |r| r.candidates[0].subjects_per_sequence[1] = 0,
            "empty sequence",
        ),
        (
            "empty schedule",
            |r| r.candidates[0].schedule.clear(),
            "ascending",
        ),
        (
            "descending schedule",
            |r| r.candidates[0].schedule = vec![2.0, 1.0],
            "ascending",
        ),
        (
            "zero GMR",
            |r| r.truths[0].true_gmr = 0.0,
            "a GMR is positive",
        ),
        (
            "no replicate",
            |r| r.replicates = 0,
            "at least one replicate",
        ),
        (
            "gate",
            |r| r.gates.power_target = 1.0,
            "gate power_target 1 is not in (0, 1)",
        ),
        (
            "no draws",
            |r| {
                if let mantra_design::mie_be::request::ArmProvider::Geometric { draws, .. } =
                    &mut r.arms[0].provider
                {
                    *draws = 0;
                }
            },
            "draws no uncertainty draw",
        ),
    ];
    let base = inputs_cut(2, 3).request;
    base.validate().unwrap();
    for (name, edit, expected) in cases {
        let mut request = base.clone();
        edit(&mut request);
        let error = request.validate().unwrap_err().to_string();
        assert!(error.contains(expected), "{name}: {error}");
    }
}

/// A checkpoint is read back line by line, and a line that is not an outcome is refused, never
/// skipped; a study directory refuses an id that would leave it or collide, and writes each study
/// it is given under the documented name.
#[test]
fn a_checkpoint_and_a_study_directory_refuse_what_they_cannot_hold() {
    use mantra_design::mie_be::StudyDirectory;
    let dir = std::env::temp_dir().join(format!("mantra-mie-be-stores-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let path = dir.join("checkpoint.ndjson");
    {
        let store = CheckpointFile::open(&path).unwrap();
        for (replicate, status) in [(0, "pass"), (1, "fit_not_converged"), (2, "unqualified")] {
            store.record(&outcome(replicate, status)).unwrap();
        }
    }
    let store = CheckpointFile::open(&path).unwrap();
    let back = store
        .completed("geometric", "n12_rich", "low_080", 1)
        .unwrap();
    assert_eq!(back, outcome(1, "fit_not_converged"));
    assert_eq!(back.status.key(), "fit_not_converged");
    assert!(store
        .completed("geometric", "n12_rich", "low_080", 3)
        .is_none());
    std::fs::write(dir.join("bad.ndjson"), "{\"arm\": 1}\n").unwrap();
    let error = CheckpointFile::open(&dir.join("bad.ndjson"))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("a line is not an outcome"), "{error}");

    let statuses = [
        (
            StudyStatus::SimulationFailed { reason: "r".into() },
            "simulation_failed",
        ),
        (StudyStatus::FitFailed { reason: "r".into() }, "fit_failed"),
        (
            StudyStatus::UncertaintyFailed { reason: "r".into() },
            "uncertainty_failed",
        ),
        (
            StudyStatus::AnalysisFailed { reason: "r".into() },
            "analysis_failed",
        ),
    ];
    for (status, key) in statuses {
        assert_eq!(status.key(), key);
        assert!(!status.passed());
    }

    let mut request = inputs_cut(1, 1).request;
    let not_a_dir = StudyDirectory::open(&path, &request)
        .err()
        .unwrap()
        .to_string();
    assert!(not_a_dir.contains("is not a directory"), "{not_a_dir}");
    let studies = dir.join("studies");
    std::fs::create_dir_all(&studies).unwrap();
    let sink = StudyDirectory::open(&studies, &request).unwrap();
    let template = events(&request.design_template);
    sink.simulated("n12_rich", "low_080", 7, &template).unwrap();
    assert!(studies.join("n12_rich.low_080.0007.events.json").is_file());
    request.truths[0].id = "../escape".into();
    let escape = StudyDirectory::open(&studies, &request)
        .err()
        .unwrap()
        .to_string();
    assert!(escape.contains("cannot name a study file"), "{escape}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Each gate of a candidate's assessment and each selection rule, on synthetic outcomes: a
/// type-I error above its region, a fit failure rate above its maximum, a power interval below
/// the target and one containing it, the pre-fit screen, and power that falls with more subjects
/// on one schedule.
#[test]
fn every_gate_and_selection_rule_reads_the_outcomes_it_names() {
    use mantra_design::mie_be::report::{assess, characteristic, select, GateOutcome};
    use mantra_design::mie_be::request::SelectionRule;
    let mut request = inputs_cut(2, 20).request;
    // One schedule for both candidates, so that the larger one's lower power is non-monotone.
    request.candidates[1].schedule = request.candidates[0].schedule.clone();
    let at = |candidate: &str, truth: &str, replicate: usize, status: &str| {
        let mut o = outcome(replicate, status);
        o.candidate = candidate.into();
        o.truth = truth.into();
        o
    };
    // (candidate, truth, passes, fit failures) of 20 studies, the rest failing BE.
    let plan = [
        ("n12_rich", "low_080", 10, 0),
        ("n12_rich", "low_090", 17, 3),
        ("n24_sparse", "low_080", 1, 0),
        ("n24_sparse", "low_090", 15, 0),
    ];
    let mut characteristics = Vec::new();
    for (candidate, truth, passes, fit_failures) in plan {
        let outcomes: Vec<_> = (0..20)
            .map(|i| {
                let status = if i < passes {
                    "pass"
                } else if i < passes + fit_failures {
                    "fit_failed_marker"
                } else {
                    "fail"
                };
                if status == "fit_failed_marker" {
                    let mut o = at(candidate, truth, i, "fail");
                    o.status = StudyStatus::FitFailed {
                        reason: "synthetic".into(),
                    };
                    o
                } else {
                    at(candidate, truth, i, status)
                }
            })
            .collect();
        let spec = request.truths.iter().find(|t| t.id == truth).unwrap();
        let refs: Vec<_> = outcomes.iter().collect();
        characteristics.push(characteristic(
            &request,
            "geometric",
            candidate,
            spec,
            &refs,
        ));
    }
    let of = |candidate: &str| -> Vec<_> {
        characteristics
            .iter()
            .filter(|c| c.candidate == candidate)
            .collect()
    };
    let rich = assess(
        &request,
        "geometric",
        &request.candidates[0],
        &of("n12_rich"),
        false,
    );
    assert_eq!(rich.verdict, GateOutcome::NotMet);
    assert_eq!(rich.type_one_error[0].outcome, GateOutcome::NotMet);
    assert!(
        rich.reasons
            .iter()
            .any(|r| r.contains("is above the region")),
        "{rich:?}"
    );
    assert!(
        rich.reasons
            .iter()
            .any(|r| r.contains("the fit failed in 0.0750")),
        "{rich:?}"
    );
    let sparse = assess(
        &request,
        "geometric",
        &request.candidates[1],
        &of("n24_sparse"),
        false,
    );
    assert_eq!(sparse.type_one_error[0].outcome, GateOutcome::Met);
    assert_eq!(sparse.power[0].outcome, GateOutcome::Indeterminate);
    assert_eq!(sparse.verdict, GateOutcome::Indeterminate);
    let screened = assess(
        &request,
        "geometric",
        &request.candidates[1],
        &of("n24_sparse"),
        true,
    );
    assert_eq!(screened.verdict, GateOutcome::NotMet);
    assert!(screened
        .reasons
        .iter()
        .any(|r| r.contains("null direction")));

    // Power of 5 in 20 is below the target with its whole interval.
    let low: Vec<_> = (0..20)
        .map(|i| {
            at(
                "n24_sparse",
                "low_090",
                i,
                if i < 5 { "pass" } else { "fail" },
            )
        })
        .collect();
    let refs: Vec<_> = low.iter().collect();
    let c = characteristic(
        &request,
        "geometric",
        "n24_sparse",
        &request.truths[1],
        &refs,
    );
    let below = assess(&request, "geometric", &request.candidates[1], &[&c], false);
    assert_eq!(below.power[0].outcome, GateOutcome::NotMet);
    assert!(below
        .reasons
        .iter()
        .any(|r| r.contains("is below the target")));

    // Power of 20 in 20 meets the target with its whole interval.
    let high: Vec<_> = (0..20)
        .map(|i| at("n24_sparse", "low_090", i, "pass"))
        .collect();
    let refs: Vec<_> = high.iter().collect();
    let c = characteristic(
        &request,
        "geometric",
        "n24_sparse",
        &request.truths[1],
        &refs,
    );
    let met = assess(&request, "geometric", &request.candidates[1], &[&c], false);
    assert_eq!(met.power[0].outcome, GateOutcome::Met);
    assert_eq!(met.verdict, GateOutcome::Met);

    // With both candidates adequate, each rule picks its own; the larger candidate's lower power
    // on the same schedule is named.
    let mut met_rich = rich.clone();
    met_rich.verdict = GateOutcome::Met;
    let mut met_sparse = sparse.clone();
    met_sparse.verdict = GateOutcome::Met;
    let assessments = [&met_rich, &met_sparse];
    for (rule, expected) in [
        (SelectionRule::ReportOnly, None),
        (SelectionRule::MinimumTotalSubjects, Some("n12_rich")),
        (SelectionRule::MinimumTotalSamples, Some("n12_rich")),
    ] {
        request.selection = rule;
        let selection = select(&request, "geometric", &assessments, &characteristics);
        assert_eq!(selection.selected.as_deref(), expected, "{rule:?}");
        assert_eq!(selection.nonmonotone, ["n24_sparse"]);
    }
}

/// What only the evaluation itself can find: a frozen analysis that is not the package given, a
/// truth without its package, a design template that does not hold one subject per sequence, and
/// a schedule that reaches the next period's dose are refused by name; a fit that stops short is
/// every arm's `fit_not_converged`; and a screen whose operator the plan does not support is
/// indeterminate with the operator's refusal, never silently replaced.
#[test]
fn what_only_the_evaluation_can_find_is_refused_or_reported_by_name() {
    let small = || {
        let mut inputs = inputs_cut(1, 1);
        inputs.request.truths.truncate(1);
        inputs.truths.truncate(1);
        inputs
    };
    let refusal = |inputs: &Inputs| {
        evaluate_design(&DesignRun {
            analysis: &inputs.analysis,
            design_template: &inputs.template,
            scenario: &inputs.scenario,
            truths: &inputs.truths,
            request: &inputs.request,
            policy: &RuntimePolicy::default(),
            store: &NoStore,
            studies: None,
        })
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default()
    };

    let mut frozen = small();
    frozen.request.analysis.model_hash = Some("0".repeat(64));
    assert!(
        refusal(&frozen).contains("the analysis is frozen"),
        "{}",
        refusal(&frozen)
    );

    let mut orphan = small();
    orphan.truths.clear();
    assert!(
        refusal(&orphan).contains("needs its package"),
        "{}",
        refusal(&orphan)
    );

    let mut doubled = small();
    let extra: Vec<_> = doubled
        .template
        .records
        .iter()
        .filter(|record| record.subject.0 == "seq0/000")
        .cloned()
        .map(|mut record| {
            record.subject.0 = "seq0/001".into();
            record
        })
        .collect();
    doubled.template.records.extend(extra);
    assert!(
        refusal(&doubled).contains("2 subjects of sequence 0"),
        "{}",
        refusal(&doubled)
    );

    let mut late = small();
    late.request.candidates[0].schedule.push(200.0);
    assert!(
        refusal(&late).contains("samples past the next period's dose"),
        "{}",
        refusal(&late)
    );

    let mut short = small();
    short.request.analysis.max_iterations = 1;
    if let Some(screen) = short.request.identifiability.as_mut() {
        screen.operator =
            mantra_design::mie_be::request::ScreenOperator::LaplaceExpectedScoreInformation;
    }
    let report = evaluate(&short, 1, &NoStore);
    assert_eq!(report.outcomes.len(), 1);
    assert_eq!(report.outcomes[0].status, StudyStatus::FitNotConverged);
    let screen = serde_json::to_value(&report.identifiability[0]).unwrap();
    assert_eq!(screen["state"], "Indeterminate", "{screen}");
    assert!(
        screen["reason"]
            .as_str()
            .is_some_and(|reason| reason.contains("does not support occasion-level random effects")),
        "{screen}"
    );
}

/// A study whose fit, uncertainty or analysis fails keeps its place with the failure named: an
/// optimizer the occasion fitter refuses fails every arm's fit; a geometric request the
/// structure cannot parse and a SIR schedule of one candidate fail that arm's uncertainty; a
/// counterfactual template with no period record fails the analysis.
#[test]
fn a_failed_fit_uncertainty_or_analysis_is_that_study_s_status() {
    use mantra_design::mie_be::request::{ArmProvider, ProviderArm};
    let small = || {
        let mut inputs = inputs_cut(1, 1);
        inputs.request.truths.truncate(1);
        inputs.truths.truncate(1);
        inputs.request.identifiability = None;
        inputs
    };
    let reason = |status: &StudyStatus| -> String {
        match status {
            StudyStatus::FitFailed { reason }
            | StudyStatus::UncertaintyFailed { reason }
            | StudyStatus::AnalysisFailed { reason } => reason.clone(),
            other => panic!("not a failure: {other:?}"),
        }
    };

    let mut refused = small();
    refused.request.analysis.optimizer = mantra_fit::OptimizerKind::Saem;
    let report = evaluate(&refused, 1, &NoStore);
    assert_eq!(report.outcomes[0].status.key(), "fit_failed");

    let mut arms = small();
    let sir: mantra_fit::SirRequest = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.sir-request/v1alpha1",
        "proposal_source": "expected_product_geometry",
        "schedule": [{"candidates": 1, "resamples": 1}]
    }))
    .unwrap();
    arms.request.arms = vec![
        ProviderArm {
            id: "geometric".into(),
            provider: ArmProvider::Geometric {
                draws: 10,
                request: Some(serde_json::json!({"not": "a request"})),
            },
        },
        ProviderArm {
            id: "sir".into(),
            provider: ArmProvider::Sir {
                request: Box::new(sir),
            },
        },
    ];
    let report = evaluate(&arms, 1, &NoStore);
    for outcome in &report.outcomes {
        assert_eq!(outcome.status.key(), "uncertainty_failed", "{outcome:?}");
        assert!(!reason(&outcome.status).is_empty());
    }

    let mut unset = small();
    unset.scenario.records.retain(|record| {
        !matches!(&record.event,
            mantra_data::EventKind::SeriesEvent { series, .. } if series == "PER")
    });
    let report = evaluate(&unset, 1, &NoStore);
    assert_eq!(report.outcomes[0].status.key(), "analysis_failed");
    assert!(
        reason(&report.outcomes[0].status).contains("has no period record"),
        "{:?}",
        report.outcomes[0].status
    );
}

/// One sample a period gives four distinct predicted means for nine fixed effects: the pre-fit
/// screen finds the null directions, names their parameters, and, with `prune_null`, the
/// candidate is simulated no further and is not adequate.
#[test]
fn a_candidate_the_screen_finds_a_null_in_is_pruned_with_its_directions_named() {
    let mut inputs = inputs_cut(1, 1);
    inputs.request.truths.truncate(1);
    inputs.truths.truncate(1);
    inputs.request.candidates[0].schedule = vec![24.0];
    assert!(inputs.request.identifiability.as_ref().unwrap().prune_null);
    let report = evaluate(&inputs, 1, &NoStore);
    assert!(
        report.outcomes.is_empty(),
        "a pruned candidate is not simulated"
    );
    let screen = &report.identifiability[0];
    assert!(screen.screened_out, "{screen:?}");
    assert!(screen.null_dimension.is_some_and(|n| n > 0), "{screen:?}");
    assert!(!screen.weak_or_null_directions.is_empty(), "{screen:?}");
    assert!(report
        .selections
        .iter()
        .all(|selection| selection.selected.is_none()));
}
