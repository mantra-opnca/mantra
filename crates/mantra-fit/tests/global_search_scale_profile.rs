//! Proven scale profiling (issue #306, stage 6): a gage search that declares it scores every
//! sampled candidate at the closed-form `eta = 0` profile of a coordinate the compiler proves a
//! pure output scale, and refuses the declaration where the separation is not proven.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::global_search::*;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::json;

const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0];

fn plan() -> ExecutableModelPlan {
    let package = json!({
      "schema_version": "mantra.model-package/v1alpha5",
      "scientific_model": {
        "id": "one_compartment_k_v",
        "parameters": [
          {"id": "K", "value": 0.3, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
          {"id": "V", "value": 8.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
          {"id": "PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
        ],
        "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
        "individual_parameters": [
          {"id": "K_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "K"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}},
          {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
        ],
        "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                        "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [{"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}],
                        "dosing": {"mode": "direct", "dose_compartment": "A"}}],
        "interface": {"inputs": [], "outputs": [{"id": "CONC", "expression": {"op": "divide", "numerator": {"op": "state", "id": "A"}, "denominator": {"op": "individual", "id": "V_i"}}}]},
        "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "CONC"}}, "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"}}]
      },
      "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Twelve subjects simulated in closed form at `K = 0.2`, `V = 20`, with a deterministic
/// subject effect and proportional noise.
fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0usize;
    for subject in 0..12 {
        let eta = 0.3 * math::sin(1.7 * subject as f64 + 0.4);
        records.push(
            json!({"subject": subject.to_string(), "time": 0.0, "order": 0, "source_row": row,
                            "kind": "dose", "administration": "iv", "amount": 100.0}),
        );
        row += 1;
        for (k, t) in TIMES.iter().enumerate() {
            let concentration = 100.0 / 20.0 * math::exp(-0.2 * math::exp(eta) * t);
            let noise = 0.1 * math::sin(3.1 * (subject * 7 + k) as f64);
            records.push(
                json!({"subject": subject.to_string(), "time": t, "order": null,
                                "source_row": row, "kind": "observation",
                                "value": concentration * (1.0 + noise)}),
            );
            row += 1;
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5", "records": records});
    compile_event_document(
        &load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap()
}

fn request(profile: Option<&str>) -> GlobalSearchRequest {
    request_with(profile, ScaleProfileRule::LikelihoodProfile)
}

fn request_with(profile: Option<&str>, rule: ScaleProfileRule) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm: SearchAlgorithm::Gage(GageSpec {
            population: 10,
            elite_fraction: 0.2,
            max_parents: 6,
            archive_size: 3,
            initial_population: InitialPopulation::Uniform,
            include_package_start: false,
            crossover: Crossover::FixedFraction { split: 0.5 },
            mutation: Mutation::RandomReset {
                per_gene_probability: 0.2,
            },
            engineering: Engineering {
                scale_profile: profile.map(|id| ScaleProfileSpec {
                    target: CoordinateTarget::parameter(id),
                    rule,
                }),
                ..Engineering::default()
            },
        }),
        coordinates: vec![
            CoordinateBox {
                target: CoordinateTarget::parameter("K"),
                range: CoordinateRange::chart(math::ln(0.02), math::ln(2.0)),
                scale: None,
            },
            CoordinateBox {
                target: CoordinateTarget::parameter("V"),
                range: CoordinateRange::chart(math::ln(1.0), math::ln(200.0)),
                scale: None,
            },
        ],
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget { evaluations: 30 },
        seed: 6,
        stops: Some(SearchStops {
            sigma_tolerance: 1e-9,
            flat_window: 5,
            flat_resolution: 0.0,
            max_consecutive_refusals: 2,
        }),
        inventory: None,
        polish: None,
    }
}

fn fit(request: GlobalSearchRequest) -> Result<mantra_fit::FitResult, String> {
    fit_with_optimizer(
        OptimizerKind::Gage,
        &plan(),
        &population(),
        &RuntimePolicy::default(),
        &FitConfig {
            global_search: Some(Box::new(request)),
            ..FitConfig::default()
        },
    )
    .map_err(|error| error.to_string())
}

/// The pooled `eta = 0` maximizer of `V` at a given `K` for the proportional error at `PROP =
/// 0.1`, by a fine grid: what a profiled candidate's `V` must be.
fn pooled_optimum_v(k: f64, population: &SegmentedPopulation) -> f64 {
    let sigma = 0.1;
    let nll = |v: f64| -> f64 {
        let mut total = 0.0;
        for subject in &population.subjects {
            for record in &subject.events {
                if let mantra_data::EventKind::Observation { value, .. } = &record.event {
                    let mean = 100.0 / v * math::exp(-k * record.time);
                    let y = *value;
                    total += math::ln(sigma * mean)
                        + (y - mean).powi(2) / (2.0 * (sigma * mean).powi(2));
                }
            }
        }
        total
    };
    // A log grid well beyond the box: the optimum at a far `K` can lie outside it.
    (0..140_000)
        .map(|i| math::exp(-7.0 + i as f64 * 1e-4))
        .min_by(|a, b| nll(*a).total_cmp(&nll(*b)))
        .unwrap()
}

#[test]
fn every_sampled_candidate_is_scored_at_its_profiled_scale() {
    let fitted = fit(request(Some("V"))).unwrap();
    let report = fitted.global_search.as_deref().unwrap();
    let profiled: f64 = report
        .generations
        .iter()
        .filter_map(|g| g.operators.get("scale_profiled"))
        .sum();
    let sampled = report
        .archive_rows
        .iter()
        .filter(|c| matches!(c.origin, Origin::Initial | Origin::Offspring))
        .count();
    assert_eq!(profiled as usize, sampled);
    let population = population();
    for candidate in report
        .archive_rows
        .iter()
        .filter(|c| matches!(c.origin, Origin::Initial | Origin::Offspring))
        .take(3)
    {
        let k = math::exp(candidate.point[0]);
        let v = math::exp(candidate.point[1]);
        let optimum = pooled_optimum_v(k, &population);
        // A profile outside the box is mirrored into it, as any point is.
        let expected = reflect(math::ln(optimum), math::ln(1.0), math::ln(200.0));
        assert!(
            (math::ln(v) - expected).abs() < 2e-3,
            "K {k}: profiled V {v} vs the pooled optimum {optimum}, mirrored to {}",
            math::exp(expected)
        );
    }
}

#[test]
fn profiling_a_coordinate_that_is_not_a_proven_scale_is_refused_by_name() {
    let error = fit(request(Some("K"))).unwrap_err();
    assert!(error.contains("scale_profile_not_proven"), "{error}");
    let error = fit(request(Some("PROP"))).unwrap_err();
    assert!(
        error.contains("scale_profile, among the searched coordinates: PROP"),
        "{error}"
    );
}

/// The prototype's `vadj`: the median ratio of observation to prediction at `eta = 0`.
#[test]
fn the_median_ratio_rule_rescales_by_the_median_observed_to_predicted_ratio() {
    let fitted = fit(request_with(Some("V"), ScaleProfileRule::MedianRatio)).unwrap();
    let report = fitted.global_search.as_deref().unwrap();
    let population = population();
    for candidate in report
        .archive_rows
        .iter()
        .filter(|c| matches!(c.origin, Origin::Initial | Origin::Offspring))
        .take(3)
    {
        let k = math::exp(candidate.point[0]);
        let v = math::exp(candidate.point[1]);
        let mut ratios = Vec::new();
        for subject in &population.subjects {
            for record in &subject.events {
                if let mantra_data::EventKind::Observation { value } = &record.event {
                    let prediction = 100.0 / v * math::exp(-k * record.time);
                    ratios.push(value / prediction);
                }
            }
        }
        ratios.sort_by(f64::total_cmp);
        let median = 0.5 * (ratios[ratios.len() / 2 - 1] + ratios[ratios.len() / 2]);
        // At the profiled V the median ratio is one.
        assert!(
            (median - 1.0).abs() < 1e-6,
            "K {k}, V {v}: median ratio {median}"
        );
    }
}
