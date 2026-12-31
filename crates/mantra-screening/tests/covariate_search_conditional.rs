//! Issue #365: an exact backend's conditional samples (`covariate_search::conditional`). On the
//! linear-Gaussian fixture each subject's conditional distribution is Gaussian in closed form
//! (`mantra-reference`'s `em.rs`): the samples' means are its mean, a sample is its location
//! plus the effect, the draws are a function of their key alone and the same at every thread
//! count.

#[path = "../../mantra-fit/tests/support/linear_gaussian.rs"]
mod linear_gaussian;

use std::collections::BTreeMap;

use linear_gaussian::{lmm_data, plan, LMM_MODEL};
use mantra_model::RuntimePolicy;
use mantra_reference::em::{reference_linear_gaussian_posterior, LinearGaussianPoint};
use mantra_screening::covariate_search::axes::{locate_axis, located_axes};
use mantra_screening::covariate_search::conditional::{draw, AxisBinding, SamplerSettings};
use mantra_screening::covariate_search::fitter::SampleKey;

fn settings() -> SamplerSettings {
    serde_json::from_value(serde_json::json!({"thinning": 2})).unwrap()
}

#[test]
fn the_samples_have_each_subjects_closed_form_conditional_mean() {
    let model = plan(LMM_MODEL);
    let (reference, population) = lmm_data(6);
    let located = located_axes(&model);
    assert_eq!(
        located
            .iter()
            .map(|axis| (axis.population.as_str(), axis.individual_parameter.as_str()))
            .collect::<Vec<_>>(),
        [("A", "A_i"), ("B", "B_i")]
    );
    assert_eq!(located[0].chart_name(), "identity");
    assert_eq!(locate_axis(&model, "B").unwrap(), located[1]);
    let error = locate_axis(&model, "SIGMA_ADD").unwrap_err().to_string();
    assert!(error.contains("axis_not_population_location"), "{error}");
    let axes: Vec<AxisBinding> = located
        .iter()
        .map(|axis| AxisBinding::of(&model, axis).unwrap())
        .collect();
    assert_eq!(axes[1].effect, Some(1));

    let point = LinearGaussianPoint {
        theta: vec![10.0, 0.5],
        omega: vec![vec![1.0, 0.05], vec![0.05, 0.04]],
        sigma2: 0.09,
    };
    let replicates = 600;
    let run = |seed: u64, iteration: usize, threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        draw(
            &model,
            &population,
            &BTreeMap::new(),
            &axes,
            &settings(),
            replicates,
            SampleKey { seed, iteration },
            &policy,
        )
        .unwrap()
    };
    let (samples, summary) = run(365, 1, 1);
    assert_eq!(samples.samples.len(), 6);
    assert!(samples
        .samples
        .iter()
        .all(|subject| subject.len() == replicates));
    assert_eq!(samples.fixed_axes, [false, false]);
    assert_eq!((summary.iteration, summary.replicates), (1, replicates));
    assert_eq!(summary.failed_proposals, 0);
    assert!(summary.subjects_with_failed_proposals.is_empty() && summary.first_failure.is_none());
    // Fifty adapted sweeps, then two per retained draw, for each of six subjects; each sweep
    // proposes twice from the prior, twice by the full walk and twice per coordinate.
    let sweeps = 6 * (50 + 2 * replicates);
    assert_eq!(summary.proposals["prior_independence"].proposed, 2 * sweeps);
    assert_eq!(summary.proposals["random_walk"].proposed, 2 * sweeps);
    assert_eq!(summary.proposals["coordinate_walk"].proposed, 4 * sweeps);
    assert!(summary.proposals["random_walk"].accepted > 0);

    for (i, subject) in reference.iter().enumerate() {
        let (mean, covariance) = reference_linear_gaussian_posterior(subject, &point);
        for j in 0..2 {
            // The location is the population value; a sample is the location plus the effect.
            assert_eq!(samples.location[i][j], point.theta[j]);
            let got = samples.mean_parameter(j)[i];
            assert_eq!(samples.mean_effect(j)[i], got - point.theta[j]);
            // Thinned draws keep at least a tenth of their number as an effective sample.
            let tolerance = 5.0 * (covariance[j][j] / (replicates as f64 / 10.0)).sqrt();
            assert!(
                (got - mean[j]).abs() < tolerance,
                "subject {i}, axis {j}: {got} against {}, tolerance {tolerance}",
                mean[j]
            );
        }
    }

    // A function of the key alone, at every thread count.
    for threads in [2, 8] {
        assert_eq!(run(365, 1, threads).0, samples);
    }
    assert_ne!(run(365, 2, 1).0.samples, samples.samples);
    assert_ne!(run(366, 1, 1).0.samples, samples.samples);
}

#[test]
fn settings_and_axes_the_sampler_cannot_read_are_refused_by_name() {
    let model = plan(LMM_MODEL);
    let zero: SamplerSettings = serde_json::from_value(serde_json::json!({"thinning": 0})).unwrap();
    assert!(zero
        .validate()
        .unwrap_err()
        .to_string()
        .contains("thinning"));
    let none: SamplerSettings = serde_json::from_value(serde_json::json!({
        "prior_independence": 0, "random_walk": 0, "coordinate_walk": 0
    }))
    .unwrap();
    assert!(none
        .validate()
        .unwrap_err()
        .to_string()
        .contains("no proposal"));
    assert_eq!(
        SamplerSettings::default(),
        serde_json::from_str("{}").unwrap()
    );

    let mut axis = located_axes(&model).remove(0);
    axis.effect = Some("ETA_MISSING".into());
    let error = AxisBinding::of(&model, &axis).unwrap_err().to_string();
    assert!(error.contains("no random effect `ETA_MISSING`"), "{error}");

    // An axis naming an individual parameter the plan lacks fails the samples by name.
    let (_, population) = lmm_data(2);
    let mut unknown = AxisBinding::of(&model, &located_axes(&model)[0]).unwrap();
    unknown.individual_parameter = "C_i".into();
    let error = draw(
        &model,
        &population,
        &BTreeMap::new(),
        &[unknown],
        &SamplerSettings::default(),
        1,
        SampleKey {
            seed: 1,
            iteration: 1,
        },
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("no individual parameter `C_i`"), "{error}");
}

/// The linear-Gaussian plan with its intercept moved to `value`.
fn with_intercept(value: f64) -> mantra_model::ExecutableModelPlan {
    let base = plan(LMM_MODEL);
    let mut coordinates = base.free_fixed_coordinates();
    coordinates[0] = value;
    base.with_free_fixed_coordinates(&coordinates).unwrap()
}

/// An intercept near zero: a proposal from the prior puts the individual intercept below zero
/// about a third of the time, where the model has no prediction (a negative initial amount).
/// Each such proposal is counted and named, never a draw, and the counts are the same at every
/// thread count. With the intercept below zero no chain can start at the prior mean, and the
/// samples fail naming the subject.
#[test]
fn failed_proposals_are_counted_and_a_chain_that_cannot_start_is_named() {
    let model = with_intercept(0.4);
    let (_, population) = lmm_data(10);
    let axes: Vec<AxisBinding> = located_axes(&model)
        .iter()
        .map(|axis| AxisBinding::of(&model, axis).unwrap())
        .collect();
    let run = |model: &mantra_model::ExecutableModelPlan, threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        // Every subject is handed a state where its intercept is positive.
        let modes: BTreeMap<_, _> = population
            .subjects
            .iter()
            .map(|subject| (subject.subject.clone(), vec![11.0, 0.0]))
            .collect();
        draw(
            model,
            &population,
            &modes,
            &axes,
            &SamplerSettings::default(),
            4,
            SampleKey {
                seed: 54,
                iteration: 3,
            },
            &policy,
        )
    };
    let (samples, summary) = run(&model, 1).unwrap();
    assert!(summary.failed_proposals > 0);
    assert_eq!(
        summary.failed_proposals,
        summary
            .proposals
            .values()
            .map(|counts| counts.failed)
            .sum::<usize>()
    );
    assert!(!summary.subjects_with_failed_proposals.is_empty());
    let first = summary.first_failure.as_deref().unwrap();
    assert!(
        first.starts_with("subject s") && first.contains("initial amount"),
        "{first}"
    );
    // No retained sample is a failed state: every sampled intercept is positive.
    assert!(samples.samples.iter().flatten().all(|phi| phi[0] > 0.0));
    assert_eq!(samples.sampler.as_ref(), Some(&summary));
    for threads in [2, 8] {
        assert_eq!(
            run(&model, threads).unwrap(),
            (samples.clone(), summary.clone())
        );
    }

    let policy = RuntimePolicy::default();
    let error = draw(
        &with_intercept(-1.0),
        &population,
        &BTreeMap::new(),
        &axes,
        &SamplerSettings::default(),
        1,
        SampleKey {
            seed: 54,
            iteration: 1,
        },
        &policy,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("subject s000") && error.contains("initial amount"),
        "{error}"
    );
}

/// A parameter tied to another is its source's function and locates nothing of its own, so it is no
/// covariate axis; the source of a relation stays one.
#[test]
fn a_parameter_tied_to_another_is_not_a_covariate_axis_and_its_source_is() {
    let related = |dependent: &str, source: &str, reference: f64| {
        let operations: Vec<mantra_authoring::TransformOperation> =
            serde_json::from_value(serde_json::json!([
                {"kind": "add_parameter", "id": "B_REF", "domain": "real", "value": reference,
                 "unit": "mg/h", "role": "structural"},
                {"kind": "relate_parameters", "id": "ABOVE", "relation": "gt",
                 "dependent": [dependent], "source": [source], "auxiliary": "GAP",
                 "form": "difference"}
            ]))
            .unwrap();
        let path = format!("{}/../../{LMM_MODEL}", env!("CARGO_MANIFEST_DIR"));
        let gate = mantra_authoring::Gate::Compile;
        let bytes = std::fs::read(path).unwrap();
        let edited = mantra_authoring::apply_operations(&bytes, &operations, gate).unwrap();
        let loaded = mantra_model::load_model_package(&edited.bytes).unwrap();
        loaded.package.compile().unwrap()
    };
    let axes = |plan: &_| -> Vec<String> {
        let located = located_axes(plan).into_iter();
        located.map(|axis| axis.population).collect()
    };
    assert_eq!(axes(&plan(LMM_MODEL)), ["A", "B"]);
    assert_eq!(axes(&related("B_REF", "B", 0.8)), ["A", "B"]);
    let tied = related("B", "B_REF", 0.2);
    assert_eq!(axes(&tied), ["A"]);
    let error = locate_axis(&tied, "B").unwrap_err().to_string();
    assert!(
        error.contains("axis_not_population_location: `B`"),
        "{error}"
    );
}
