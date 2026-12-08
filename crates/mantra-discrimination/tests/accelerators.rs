//! Issue #238, Stages 2 to 4: the endpoint policies, the group-level unit, the mapped and
//! parametric accelerators and the geometry diagnostics, on the committed fixtures.

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantra_data::CanonicalEventDocument;
use mantra_discrimination::geometry::run_geometry;
use mantra_discrimination::mapped::{run_mapped, MappedInputs, MappedReport};
use mantra_discrimination::parametric::{fit_noncentrality, run_parametric};
use mantra_discrimination::study::{NoStore, StudyInputs};
use mantra_discrimination::{run_study, DiscriminationReport, DiscriminationRequest};
use mantra_model::chi_square::noncentral_sf;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_reference::discrimination as oracle;
use serde_json::{json, Value};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/model_discrimination/fixtures")
}

fn package(name: &str) -> ModelPackage {
    mantra_model::load_model_package(&std::fs::read(fixtures().join(name)).unwrap())
        .unwrap()
        .package
}

fn events(name: &str) -> CanonicalEventDocument {
    mantra_data::load_event_document(&std::fs::read(fixtures().join(name)).unwrap())
        .unwrap()
        .document
}

struct Case {
    a: ModelPackage,
    b: ModelPackage,
    externals: BTreeMap<String, ModelPackage>,
    template: CanonicalEventDocument,
    request: DiscriminationRequest,
    policy: RuntimePolicy,
}

impl Case {
    /// The pair `a`/`b` on `template` under the committed request `request`, changed by `edit`.
    fn new(a: &str, b: &str, template: &str, request: &str, edit: impl Fn(&mut Value)) -> Self {
        let mut document: Value =
            serde_json::from_slice(&std::fs::read(fixtures().join(request)).unwrap()).unwrap();
        edit(&mut document);
        let request: DiscriminationRequest = serde_json::from_value(document).unwrap();
        let externals = request
            .scenarios
            .iter()
            .filter_map(|scenario| match &scenario.generator {
                mantra_discrimination::request::Generator::External { model } => {
                    Some((model.clone(), package(model)))
                }
                _ => None,
            })
            .collect();
        Self {
            a: package(a),
            b: package(b),
            externals,
            template: events(template),
            request,
            policy: RuntimePolicy::default(),
        }
    }

    fn inputs(&self) -> StudyInputs<'_> {
        static NO_EVENTS: BTreeMap<String, CanonicalEventDocument> = BTreeMap::new();
        StudyInputs {
            a: &self.a,
            b: &self.b,
            externals: &self.externals,
            template: &self.template,
            design_events: &NO_EVENTS,
            request: &self.request,
            policy: &self.policy,
            store: &NoStore,
        }
    }

    fn study(&self) -> DiscriminationReport {
        run_study(&self.inputs()).unwrap()
    }

    fn mapped(&self) -> mantra_types::Result<MappedReport> {
        static NO_EVENTS: BTreeMap<String, CanonicalEventDocument> = BTreeMap::new();
        run_mapped(&MappedInputs {
            a: &self.a,
            b: &self.b,
            externals: &self.externals,
            template: &self.template,
            design_events: &NO_EVENTS,
            request: &self.request,
            policy: &self.policy,
            calibrated: None,
        })
    }
}

fn endpoint_case(edit: impl Fn(&mut Value)) -> Case {
    Case::new(
        "endpoint_a.model.json",
        "endpoint_b.model.json",
        "endpoint.events.json",
        "endpoint_smoke.request.json",
        |document| {
            document["replicates"]["evaluation"] = json!(3);
            edit(document);
        },
    )
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_preferred_model_changes_with_the_endpoint_policy() {
    // The generator has a feature each candidate lacks: A is wrong for the metabolite, B for the
    // parent. Jointly the parent decides; without it, or weighted to the metabolite, B is preferred.
    let cell = |report: &DiscriminationReport| report.designs[0].cells[0].clone();
    let joint = cell(&endpoint_case(|_| {}).study());
    assert_eq!(joint.counts.failed, 0);
    assert_eq!(joint.rates.prefer_a.count, 3);
    let evidence: BTreeMap<&str, f64> = joint
        .endpoints
        .iter()
        .map(|endpoint| (endpoint.endpoint.as_str(), endpoint.mean_delta))
        .collect();
    assert!(evidence["PARENT"] < -10.0 && evidence["METABOLITE"] > 10.0);
    assert_eq!(joint.endpoint_conflicts.as_ref().unwrap().count, 3);

    let without_parent = endpoint_case(|document| {
        document["leave_out_endpoints"] = json!(["PARENT"]);
        document["models"]["a"]["fit"] = json!({"max_iterations": 200});
    })
    .study();
    // The metabolite alone barely informs A's tissue parameters: a fit of A that stops short is
    // a counted failure, and no replicate prefers A.
    let left = cell(&without_parent);
    assert!(left.rates.prefer_b.count >= 2, "{:?}", left.counts);
    assert_eq!(left.rates.prefer_a.count, 0);
    assert_eq!(left.rates.prefer_b.count + left.counts.failed, 3);
    assert_eq!(
        left.failures
            .get("fit_not_converged_a")
            .copied()
            .unwrap_or(0),
        left.counts.failed
    );
    assert!(without_parent
        .notes
        .iter()
        .any(|note| note.contains("PARENT") && note.contains("SIGMA_PARENT")));
    let without_metabolite = endpoint_case(|document| {
        document["leave_out_endpoints"] = json!(["METABOLITE"]);
    })
    .study();
    let left = cell(&without_metabolite);
    assert!(left.rates.prefer_a.count >= 1, "{:?}", left.counts);
    assert_eq!(left.rates.prefer_b.count, 0);
    assert_eq!(left.rates.prefer_a.count + left.counts.failed, 3);

    // A declared utility: the metabolite alone, then the parent alone.
    let weighted = |parent: f64, metabolite: f64| {
        cell(
            &endpoint_case(|document| {
                document["statistic"] = json!({
                    "kind": "weighted_endpoint_utility",
                    "weights": {"PARENT": parent, "METABOLITE": metabolite},
                    "shared": 0.0,
                });
            })
            .study(),
        )
    };
    assert_eq!(weighted(0.0, 1.0).rates.prefer_b.count, 3);
    assert_eq!(weighted(1.0, 0.0).rates.prefer_a.count, 3);
    // An endpoint with no weight is a failed statistic, never a zero weight.
    let unweighted = cell(
        &endpoint_case(|document| {
            document["statistic"] = json!({
                "kind": "weighted_endpoint_utility",
                "weights": {"PARENT": 1.0},
                "shared": 0.0,
            });
        })
        .study(),
    );
    assert_eq!(unweighted.counts.failed, 3);
    // A constraint: B may not be preferred while it harms the parent.
    let constrained = cell(
        &endpoint_case(|document| {
            document["leave_out_endpoints"] = json!([]);
            document["statistic"] = json!({
                "kind": "weighted_endpoint_utility",
                "weights": {"PARENT": 0.0, "METABOLITE": 1.0},
                "shared": 0.0,
            });
            document["decision"]["endpoint_constraints"] =
                json!([{"endpoint": "PARENT", "max_harm_nll": 5.0}]);
        })
        .study(),
    );
    assert_eq!(constrained.rates.indeterminate.count, 3);
    assert!(constrained
        .indeterminate_reasons
        .contains_key("endpoint_constraint:PARENT"));
}

fn site_case(edit: impl Fn(&mut Value)) -> Case {
    Case::new(
        "site_restricted.model.json",
        "site_full.model.json",
        "site.events.json",
        "site_smoke.request.json",
        edit,
    )
}

#[test]
fn a_site_level_pair_s_unit_is_the_site_and_a_mapped_analysis_refuses_it() {
    let case = site_case(|document| {
        document["replicates"] = json!({"calibration": 0, "evaluation": 2});
        document["decision"]["reject_a_above"] = json!({"provider": "fixed", "value": 2.0});
        document["mapped"] = json!({"units": 72, "resamples": 50, "pools": 2});
    });
    let report = case.study();
    let effect = &report.designs[0].cells[1];
    // A fit that did not converge stays in the denominator under its own name.
    assert_eq!(effect.counts.statistic_valid + effect.counts.failed, 2);
    assert!(effect.counts.statistic_valid >= 1);
    assert_eq!(
        effect.failures.values().sum::<usize>(),
        effect.counts.failed
    );
    // Six sites of six subjects: the units a log-score difference is summed over are the sites.
    let scored = site_case(|document| {
        document["replicates"] = json!({"calibration": 0, "evaluation": 1});
        document["statistic"] = json!({"kind": "log_score_difference"});
        document["decision"]["reject_a_above"] = json!({"provider": "fixed", "value": 2.0});
    });
    let design = scored.request.designs().remove(0);
    let document =
        mantra_discrimination::study::materialize(&design, &scored.template, &BTreeMap::new())
            .unwrap();
    let population = mantra_data::compile_event_document(&document).unwrap();
    let scenario = &scored.request.scenarios[1];
    let pair = mantra_discrimination::dataset::Pair::new(
        &scored.a,
        &scored.b,
        &scored.request,
        &scored.policy,
    )
    .unwrap();
    let outcomes = mantra_discrimination::study::evaluation_outcomes(
        &scored.inputs(),
        &pair,
        &design,
        &document,
        &population,
        scenario,
        &scenario.points()[0],
        0..1,
    )
    .unwrap();
    let statistic = outcomes[0].status.statistic().expect("a statistic");
    let units = statistic.units.as_ref().expect("the units");
    assert_eq!((units.units, units.per_subject), (6, false));
    assert!(units.additive);
    let mapped = case.mapped().unwrap();
    let refused = &mapped.designs[0].cells[1];
    assert!(refused.rates.is_none());
    assert!(
        refused
            .not_assessed
            .as_ref()
            .unwrap()
            .contains("not the subject"),
        "{:?}",
        refused.not_assessed
    );
    // The null scenario is refused for its own reason.
    assert!(mapped.designs[0].cells[0]
        .not_assessed
        .as_ref()
        .unwrap()
        .contains("null scenario"));
}

#[test]
fn a_mapped_analysis_of_two_simple_hypotheses_has_the_closed_form_s_power() {
    // Nothing is estimated, so resampling the units' terms is resampling the statistic itself:
    // the mapped rate is the closed-form power up to the pool's size.
    let case = Case::new(
        "linear_a.model.json",
        "linear_b.model.json",
        "linear.events.json",
        "simple_smoke.request.json",
        |document| {
            document["scenarios"][0]["hypothesis"] = Value::Null;
            document["mapped"] = json!({"units": 2000, "resamples": 4000, "pools": 5});
        },
    );
    let expected = oracle::neyman_pearson_linear_gaussian(
        1.0,
        1.25,
        0.3,
        0.5,
        &[1.0, 2.0, 3.0, 4.0],
        10,
        0.05,
    );
    let mapped = case.mapped().unwrap();
    let serial = serde_json::to_string(&mapped).unwrap();
    let [under_a, under_b] = [&mapped.designs[0].cells[0], &mapped.designs[0].cells[1]];
    let power = under_b.power.as_ref().unwrap();
    let error = power.pool_standard_error.unwrap().max(0.01);
    assert!(
        (power.rate - expected.power).abs() < 4.0 * error,
        "{} against {}",
        power.rate,
        expected.power
    );
    let level = &under_a.rates.as_ref().unwrap().prefer_b;
    assert!((level.rate - 0.05).abs() < 4.0 * level.pool_standard_error.unwrap().max(0.01));
    // The pool's per-unit gap is the closed form's: half the squared distance, each direction.
    let gap = under_b.large.as_ref().unwrap().mean_difference;
    assert!(
        (gap - 0.5 * expected.distance_squared).abs() < 0.05,
        "{gap}"
    );
    assert_eq!(mapped.fits, 4);
    // The same at another thread count.
    let threaded = Case {
        policy: RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        },
        ..case
    };
    assert_eq!(
        serial,
        serde_json::to_string(&threaded.mapped().unwrap()).unwrap()
    );
}

#[test]
fn a_mapped_analysis_refuses_what_it_cannot_resample() {
    let unresolved = Case::new(
        "nested_restricted.model.json",
        "nested_full.model.json",
        "pk_weight.events.json",
        "nested_smoke.request.json",
        |_| {},
    );
    let error = unresolved.mapped().unwrap_err().to_string();
    assert!(error.contains("calibrates none"), "{error}");
    let endpoints = endpoint_case(|document| {
        document["statistic"] = json!({
            "kind": "weighted_endpoint_utility",
            "weights": {"PARENT": 1.0, "METABOLITE": 1.0},
            "shared": 1.0,
        });
    });
    let error = endpoints.mapped().unwrap_err().to_string();
    assert!(error.contains("endpoint"), "{error}");
}

#[test]
fn the_noncentrality_fit_recovers_a_noncentral_sample() {
    // The 200 equally spaced quantiles of a noncentral chi-square(1, 4): by bisection on the
    // survival function.
    let quantile = |p: f64| {
        let (mut low, mut high) = (0.0, 200.0);
        for _ in 0..100 {
            let middle = 0.5 * (low + high);
            if 1.0 - noncentral_sf(middle, 1, 4.0) < p {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    };
    let sample: Vec<f64> = (0..200)
        .map(|i| quantile((i as f64 + 0.5) / 200.0))
        .collect();
    let fitted = fit_noncentrality(&sample, 1);
    assert!((fitted - 4.0).abs() < 0.1, "{fitted}");
    // A central sample fits no noncentrality.
    let central: Vec<f64> = (0..200)
        .map(|i| mantra_model::chi_square::quantile((i as f64 + 0.5) / 200.0, 1).unwrap())
        .collect();
    assert!(fit_noncentrality(&central, 1) < 0.05);
    // One degree of freedom has a closed form: P(|Z + sqrt(lambda)| > sqrt(x)).
    let (x, lambda): (f64, f64) = (3.841_458_820_694_124, 2.5);
    let closed = mantra_reference::likelihood::reference_normal_cdf(-x.sqrt() - lambda.sqrt())
        + 1.0
        - mantra_reference::likelihood::reference_normal_cdf(x.sqrt() - lambda.sqrt());
    assert!((noncentral_sf(x, 1, lambda) - closed).abs() < 1e-9);
}

fn nested_case(edit: impl Fn(&mut Value)) -> Case {
    Case::new(
        "nested_restricted.model.json",
        "nested_full.model.json",
        "pk_weight.events.json",
        "nested_smoke.request.json",
        |document| {
            document["decision"]["reject_a_above"] = json!({
                "provider": "nominal", "reference": "chi_square", "level": 0.05, "regular": true,
            });
            document["replicates"] = json!({"evaluation": 12});
            document["gates"] = json!({});
            document["parametric"] = json!({"replicates": 12, "bootstrap": 20});
            edit(document);
        },
    )
}

#[test]
fn the_local_noncentrality_is_the_tested_direction_s_efficient_information() {
    let case = nested_case(|_| {});
    let geometry = run_geometry(&case.inputs()).unwrap();
    let parametric = run_parametric(&case.inputs(), None).unwrap();
    assert_eq!(parametric.degrees_of_freedom, 1);
    let mut by_design = Vec::new();
    for (shape, power) in geometry.designs.iter().zip(&parametric.designs) {
        let direction = shape.cells[0].tested_direction.as_ref().unwrap();
        let local = power.cells[0].local.as_ref().unwrap();
        assert_eq!(direction.tested, ["BETA_WT"]);
        assert!((local.noncentrality - direction.efficient_information).abs() < 1e-12);
        // Estimating the nuisance parameters costs information, never adds it.
        assert!(direction.efficient_information <= direction.information);
        assert!(direction.angle_degrees > 0.0 && direction.angle_degrees <= 90.0);
        assert!(
            (local.power - noncentral_sf(3.841_458_820_694_124, 1, local.noncentrality)).abs()
                < 1e-12
        );
        // A separation of the generator from the restricted model, which is not the generator.
        let separation = &shape.cells[0].separations[0];
        assert!(separation.population_under_generator.unwrap() > 0.0);
        assert!(separation.raw_prediction_distance.unwrap() > 0.0);
        // The full model has one coordinate more.
        assert_eq!(
            shape.cells[0].information[1].coordinates,
            shape.cells[0].information[0].coordinates + 1
        );
        // The estimated power reads the study's own first replicates.
        let estimated = power.cells[0].estimated.as_ref().unwrap();
        assert_eq!((estimated.replicates, estimated.fits), (12, 24));
        assert!(estimated.lower <= estimated.power && estimated.power <= estimated.upper);
        by_design.push(direction.efficient_information);
    }
    // The second design is the first twice over: information adds over subjects.
    assert!((by_design[1] / by_design[0] - 2.0).abs() < 1e-9);
    // Half the shift is a quarter of the noncentrality.
    let halved = nested_case(|document| {
        document["scenarios"][1]["truths"][0]["values"]["BETA_WT"] = json!(0.375);
    });
    let quarter = run_geometry(&halved.inputs()).unwrap().designs[0].cells[0]
        .tested_direction
        .as_ref()
        .unwrap()
        .efficient_information;
    assert!((quarter / by_design[0] - 0.25).abs() < 1e-9);
}

#[test]
fn the_parametric_accelerators_refuse_a_pair_that_is_not_a_nested_test() {
    let case = Case::new(
        "nested_restricted.model.json",
        "error_additive.model.json",
        "pk_weight.events.json",
        "error_smoke.request.json",
        |_| {},
    );
    let error = run_parametric(&case.inputs(), None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("no other statistic has that law"), "{error}");
    // The geometry report still separates the laws and says why it has no tested direction.
    let geometry = run_geometry(&case.inputs()).unwrap();
    let cell = &geometry.designs[0].cells[0];
    assert!(cell
        .tested_direction_unavailable
        .as_ref()
        .unwrap()
        .contains("not declared nested"));
    assert_eq!(cell.separations.len(), 1);
}

#[test]
fn the_tested_direction_s_information_ignores_a_block_it_shares_nothing_with() {
    use mantra_discrimination::parametric::tested_efficient_information;
    use mantra_information::efficient_information::efficient_information;
    // Coordinates 0 to 2 are coupled; 3 and 4 are a separate block.
    let matrix = |corner: f64| {
        vec![
            vec![4.0, 1.0, 0.5, 0.0, 0.0],
            vec![1.0, 3.0, 0.2, 0.0, 0.0],
            vec![0.5, 0.2, 2.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, corner],
            vec![0.0, 0.0, 0.0, corner, 1.0],
        ]
    };
    let whole = efficient_information(&matrix(0.3), &[1]).unwrap();
    let block = tested_efficient_information(&matrix(0.3), &[1]).unwrap();
    assert!((whole.schur[0][0] - block.schur[0][0]).abs() < 1e-14);
    // 3 - [1, 0.2] [[4, 0.5], [0.5, 2]]^-1 [1, 0.2]' by hand.
    let by_hand = 3.0 - (2.0 - 2.0 * 0.5 * 0.2 + 4.0 * 0.04) / (8.0 - 0.25);
    assert!((block.schur[0][0] - by_hand).abs() < 1e-14);
    // The separate block singular: the whole matrix has no Schur complement, the block has.
    assert!(efficient_information(&matrix(1.0), &[1]).is_err());
    let singular = tested_efficient_information(&matrix(1.0), &[1]).unwrap();
    assert!((singular.schur[0][0] - by_hand).abs() < 1e-14);
}
