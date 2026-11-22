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
