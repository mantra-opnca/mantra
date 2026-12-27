//! Boundary reduction of a population predictive law (issue #446, `docs/nlme-model-reduction.md`).
//!
//! The first-order law, its score, its information and its divergence are held to the closed form
//! of a linear mixed model with irregular repeated samples and a correlated intercept and slope
//! (`mantra_reference::population_reduction`); the metric to `2 KL / h^2` where fixed and variance
//! coordinates mix; a model without random effects to #445's own trace; the variance boundary to
//! the merged child it is the limit of, never the dropped one; an effect the zero-point
//! linearization cannot see to the quadrature of the marginal law, which refuses the child the
//! first-order gates accept; an aliased design to no trace at all; and every result, stopped
//! paths included, to the same bytes at 1, 2 and 8 threads.

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_information::{
    first_order_fisher_rao_information, first_order_gaussian_evaluation,
    linearization::LinearizationPoint, FirstOrderInformationVariant, FirstOrderWant,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::reduction::limit::{QualificationStatus, RowStatus};
use mantra_qsp::reduction::population::{
    gate_population, population_laws, reduce_population, trace_population, MovementDirection,
    PopulationGates, PopulationLimit, PopulationReduction, PopulationReductionRequest,
    PopulationTrace, TemplateLaw,
};
use mantra_qsp::reduction::trace::{BranchOutcome, BranchSign, BranchStop};
use mantra_qsp::reduction::{trace, ReductionInputs};
use mantra_reference::population_reduction::{scalar_marginal, LinearMixedLaw};
use mantra_types::math;
use serde_json::{json, Value};

macro_rules! fixture {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../../validation/nlme_model_reduction/fixtures/",
            $name
        ))
    };
}

const LINEAR: &[u8] = fixture!("linear_mixed.model.json");
const LINEAR_EVENTS: &[u8] = fixture!("linear_mixed.events.json");
const SQUARED: &[u8] = fixture!("eta_squared.model.json");
const SQUARED_EVENTS: &[u8] = fixture!("eta_squared.events.json");
const PK: &[u8] = fixture!("two_compartment.model.json");
const PK_EVENTS: &[u8] = fixture!("two_compartment.discovery.events.json");
const PK_HELD_OUT: &[u8] = fixture!("two_compartment.validation.events.json");

fn package(bytes: &[u8]) -> ModelPackage {
    load_model_package(bytes).unwrap().package
}

fn events(bytes: &[u8]) -> SegmentedPopulation {
    compile_events(&load_event_document(bytes).unwrap().document.records).unwrap()
}

fn events_of(value: &Value) -> SegmentedPopulation {
    events(&serde_json::to_vec(value).unwrap())
}

fn policy(threads: usize) -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-11;
    policy.generic_ode_solver.tolerances.atol = 1e-13;
    policy
}

/// A request over `discovery`, with `held` parameters and the chart units of the real ones.
fn request(discovery: &[(&str, f64)], held: &[&str], scales: Value) -> Value {
    let mut request = json!({
        "discovery": discovery.iter()
            .map(|(subject, weight)| json!({"subject": subject, "weight": weight}))
            .collect::<Vec<_>>(),
        "real_scales": scales,
        "trace": {
            "rank_tolerance": 1e-6, "eigengap": 0.9, "max_time": 50.0, "initial_step": 0.02,
            "relative_tolerance": 1e-6, "absolute_tolerance": 1e-8, "max_steps": 2000,
            "min_step": 1e-9, "box_radius": 12.0,
            "boundary": {"singular_value_decline": 0.02, "separation": 0.2, "window": 5,
                         "plateau_tolerance": 0.05, "loading_stability": 0.99},
            "refinement_factor": 10.0, "loading_agreement": 0.99
        },
        "field": {"stencil_step": 0.01, "stencil_tolerance": 1e-3,
                  "covariance_pivot_floor": 1e-8, "max_speed_drift": 1e-3,
                  "minimum_movement": 1.0},
        "comparator": {"points_per_dimension": 5, "false_null_above": 0.05},
        "projection": {"max_iterations": 100, "gradient_tolerance": 1e-6},
        "approach_tolerance": 0.01
    });
    if !held.is_empty() {
        request["held"] = json!({
            "schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": held.iter().map(|id| json!({"kind": "parameter", "id": id}))
                .collect::<Vec<_>>()});
    }
    request
}

fn parsed(request: &Value) -> PopulationReductionRequest {
    serde_json::from_value(request.clone()).unwrap()
}

fn linear_request() -> Value {
    request(
        &[("irregular", 1.0), ("sparse", 2.0)],
        &[],
        json!({"A": 1.0, "B": 0.1}),
    )
}

fn gates(contexts: Value) -> PopulationGates {
    serde_json::from_value(json!({
        "contexts": contexts, "max_kl": 0.02, "max_mean_error": 0.1, "max_log_sd_ratio": 0.1,
        "max_correlation_error": 0.1
    }))
    .unwrap()
}

fn limit(value: Value) -> PopulationLimit {
    serde_json::from_value(value).unwrap()
}

fn branch(
    trace: &PopulationTrace,
    sign: BranchSign,
) -> &mantra_qsp::reduction::population::PopulationBranch {
    trace
        .branches
        .iter()
        .find(|b| b.branch.sign == sign)
        .unwrap()
}

/// The branch along which `label` vanishes.
fn vanishing(trace: &PopulationTrace, label: &str) -> BranchSign {
    trace
        .branches
        .iter()
        .find(|b| {
            b.movement
                .iter()
                .any(|m| m.label == label && m.direction == MovementDirection::Vanishing)
                && b.branch.outcome == BranchOutcome::BoundaryCandidate
        })
        .expect("a boundary branch along which it vanishes")
        .branch
        .sign
}

// The linear mixed model's anchor in the reference's coordinates.
const L11: f64 = 0.8;
const L21: f64 = 0.1;
const L22: f64 = 0.05;

fn linear_coordinates() -> [f64; 6] {
    [10.0, 0.3, math::ln(0.5), math::ln(L11), L21, math::ln(L22)]
}

const IRREGULAR: [f64; 5] = [0.3, 1.1, 1.7, 4.0, 6.5];
const SPARSE: [f64; 2] = [0.9, 5.2];

fn close(a: f64, b: f64, tolerance: f64, what: &str) {
    assert!(
        (a - b).abs() <= tolerance * (1.0 + b.abs()),
        "{what}: {a} {b}"
    );
}

#[test]
fn the_law_its_score_and_its_information_are_the_linear_mixed_models() {
    let parent = package(LINEAR);
    let plan = parent.compile().unwrap();
    let population = events(LINEAR_EVENTS);
    let evaluation = first_order_gaussian_evaluation(
        &plan,
        &population,
        LinearizationPoint::Zero,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::ValueScoreFisher,
        &policy(2),
    )
    .unwrap();
    let request = linear_request();
    let laws = population_laws(
        &parent,
        None,
        &parsed(&request).real_scales,
        &population,
        &parsed(&request).discovery,
        &policy(2),
    )
    .unwrap();
    // The chart units: one, but a tenth for B and the row's prior SD for the strict-lower entry.
    let units = [1.0, 0.1, 1.0, 1.0, (L21 * L21 + L22 * L22).sqrt(), 1.0];
    for (index, times) in [&IRREGULAR[..], &SPARSE[..]].into_iter().enumerate() {
        let exact = LinearMixedLaw::new(times, &linear_coordinates());
        let y = vec![1.0; times.len()];
        let contribution = evaluation
            .subjects
            .iter()
            .find(|s| s.subject.0 == laws[index].subject)
            .unwrap();
        // The production value leaves the Gaussian constant out or in; its difference from the
        // reference is that constant and nothing of the data.
        let constant = 0.5 * times.len() as f64 * math::ln(2.0 * std::f64::consts::PI);
        let gap = exact.negative_log_density(&y) - contribution.value;
        assert!(
            gap.abs() < 1e-8 || (gap - constant).abs() < 1e-8,
            "{gap} {constant}"
        );
        for (a, (score, reference)) in contribution.score.iter().zip(exact.score(&y)).enumerate() {
            close(*score, reference, 1e-8, &format!("score {a}"));
        }
        let information = exact.information();
        for a in 0..6 {
            for b in 0..6 {
                close(
                    laws[index].information[a][b],
                    information[a][b] * units[a] * units[b],
                    1e-8,
                    &format!("information {a} {b}"),
                );
            }
        }
        // The residual and random-effect blocks do mix, and the check sees it.
        assert!(information[2][3].abs() > 0.05, "{}", information[2][3]);
        for (row, exact) in laws[index].covariance.iter().zip(&exact.covariance) {
            for (value, exact) in row.iter().zip(exact) {
                close(*value, *exact, 1e-10, "covariance");
            }
        }
    }
}

/// `KL(a || b)` of two dense Gaussian laws, by elimination.
fn divergence(a: &TemplateLaw, b: &TemplateLaw) -> f64 {
    let n = a.mean.len();
    // Gauss-Jordan on `[V_b | V_a | d]` with the log determinants of both.
    let determinant = |m: &[Vec<f64>]| -> f64 {
        let mut m = m.to_vec();
        let mut log = 0.0;
        for k in 0..n {
            log += math::ln(m[k][k]);
            for i in k + 1..n {
                let f = m[i][k] / m[k][k];
                let pivot = m[k].clone();
                for (x, p) in m[i].iter_mut().zip(pivot) {
                    *x -= f * p;
                }
            }
        }
        log
    };
    let d: Vec<f64> = a.mean.iter().zip(&b.mean).map(|(x, y)| x - y).collect();
    let mut wide: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = b.covariance[i].clone();
            row.extend(&a.covariance[i]);
            row.push(d[i]);
            row
        })
        .collect();
    for k in 0..n {
        let pivot = wide[k][k];
        wide[k].iter_mut().for_each(|x| *x /= pivot);
        let reference = wide[k].clone();
        for (i, row) in wide.iter_mut().enumerate() {
            if i != k {
                let f = row[k];
                for (x, r) in row.iter_mut().zip(&reference) {
                    *x -= f * r;
                }
            }
        }
    }
    let trace: f64 = (0..n).map(|i| wide[i][n + i]).sum();
    let shift: f64 = (0..n).map(|i| d[i] * wide[i][2 * n]).sum();
    0.5 * (trace - n as f64 + shift + determinant(&b.covariance) - determinant(&a.covariance))
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x
}

fn moved(parent: &ModelPackage, x: &[f64]) -> ModelPackage {
    let plan = parent.compile().unwrap();
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    let at = plan
        .with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..])
        .unwrap();
    let mut out = parent.clone();
    out.scientific_model = at.model.clone();
    out
}

#[test]
fn twice_the_divergence_over_the_squared_step_is_the_full_metric_and_not_its_blocks() {
    let parent = package(PK);
    let plan = parent.compile().unwrap();
    let population = events(PK_EVENTS);
    let templates = &parsed(&request(&[("dose_500", 1.0)], &[], json!({}))).discovery;
    let law = |package: &ModelPackage| {
        population_laws(
            package,
            None,
            &Default::default(),
            &population,
            templates,
            &policy(2),
        )
        .unwrap()
        .remove(0)
    };
    let x = coordinates(&plan);
    // log CL, log V1, log Q, log V2, log sigma, then Omega: fixed and variance coordinates mix.
    let v = [0.6, -0.5, 0.2, 0.1, 0.4, -0.7, 0.05, 0.8];
    assert_eq!(x.len(), v.len());
    let quadratic = |variant: FirstOrderInformationVariant| -> f64 {
        let stored =
            first_order_fisher_rao_information(&plan, &population, variant, &policy(2)).unwrap();
        let g = &stored
            .subjects
            .iter()
            .find(|s| s.subject.0 == "dose_500")
            .unwrap()
            .values;
        (0..v.len())
            .map(|a| v[a] * (0..v.len()).map(|b| g[a][b] * v[b]).sum::<f64>())
            .sum()
    };
    let full = quadratic(FirstOrderInformationVariant::Full);
    let blocks = quadratic(FirstOrderInformationVariant::BlockDiagonal);
    let anchor = law(&parent);
    let curvature = |h: f64| -> f64 {
        let at = |h: f64| {
            let y: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + h * v).collect();
            2.0 * divergence(&anchor, &law(&moved(&parent, &y))) / (h * h)
        };
        0.5 * (at(h) + at(-h))
    };
    let errors: Vec<f64> = [0.04, 0.02, 0.01]
        .into_iter()
        .map(|h| (curvature(h) - full).abs())
        .collect();
    // Second order in the step once both signs are taken.
    assert!(
        errors[1] < errors[0] / 3.5 && errors[2] < errors[1] / 3.5,
        "{errors:?}"
    );
    assert!(errors[2] < 2e-3 * full, "{errors:?} {full}");
    assert!((blocks - full).abs() > 20.0 * errors[2], "{blocks} {full}");
}

#[test]
fn a_collapsing_conditional_variance_is_a_merged_effect_and_not_a_dropped_one() {
    let parent = package(LINEAR);
    let population = events(LINEAR_EVENTS);
    let request = parsed(&linear_request());
    let trace = trace_population(&parent, &population, &request, &policy(4)).unwrap();
    assert!(trace.gram_disagreement < 1e-12);
    // Linear with an additive residual: both laws are the exact one, and neither calls a null.
    let comparator = trace.comparator.as_ref().unwrap();
    assert!(comparator.unavailable.is_none() && !comparator.false_null);
    let weakest = &comparator.directions[0];
    close(weakest.comparator, weakest.first_order, 1e-7, "one law");
    let sign = vanishing(&trace, "log_L[ETA_B]");
    let candidate = branch(&trace, sign);
    assert_eq!(candidate.stop, BranchStop::BoundaryRule);
    assert!(candidate.branch.max_speed_drift < 1e-3);

    let reduce = |value: Value| -> PopulationReduction {
        reduce_population(
            &parent,
            &population,
            &request,
            &trace,
            &limit(value),
            &policy(4),
        )
        .unwrap()
    };
    let approach = json!({"parameters": [{"parameter": "ETA_B", "direction": "vanishing"}],
                          "factors": [10.0, 100.0, 1000.0]});
    // Dropping the slope effect reads `ln L_22` as its variance: the branch does not support it.
    let dropped = reduce(json!({"branch": sign, "description": "drop",
        "dropped_effects": ["ETA_B"], "approach": approach}));
    assert!(!dropped.candidate.valid && dropped.child.is_none());
    assert!(dropped.candidate.refusals[0].contains("merged"));
    let merged = reduce(json!({"branch": sign, "description": "merge",
        "merged_effects": [{"effect": "ETA_B", "into": "ETA_A", "loading": "SLOPE_LOADING",
                            "unit": "mg/h", "scale": 0.1}],
        "approach": approach}));
    assert!(merged.candidate.valid, "{:?}", merged.candidate.refusals);
    assert_eq!(merged.candidate.child_random_effects, Some(1));
    assert_eq!(merged.candidate.child.as_ref().unwrap().free_parameters, 5);
    assert!(merged.approach.as_ref().unwrap().converges);
    let projection = merged.projection.as_ref().unwrap();
    assert!(projection.converged);
    // At its start the child is the pair with `L_22 = 0`, the retained variance untouched.
    let mut at_limit = linear_coordinates();
    at_limit[5] = -60.0;
    let design = |coordinates: &[f64; 6]| -> f64 {
        [(&IRREGULAR[..], 1.0), (&SPARSE[..], 2.0)]
            .into_iter()
            .map(|(times, weight)| {
                weight
                    * LinearMixedLaw::new(times, &linear_coordinates())
                        .divergence(&LinearMixedLaw::new(times, coordinates))
            })
            .sum()
    };
    close(
        projection.divergence_at_start,
        design(&at_limit),
        1e-9,
        "start",
    );
    // At its end it is the least divergence: the reference agrees and every move raises it.
    let value = |name: &str| {
        projection
            .coordinates
            .iter()
            .find(|c| c.name == name)
            .unwrap()
            .value
    };
    let sd = value("log_L[ETA_A]");
    let end = [
        value("A"),
        value("B"),
        math::ln(value("log_SIGMA_ADD")),
        math::ln(sd),
        value("SLOPE_LOADING") * sd,
        -60.0,
    ];
    let least = design(&end);
    close(projection.divergence, least, 1e-9, "end");
    assert!(least < 0.99 * design(&at_limit));
    for a in 0..5 {
        for h in [1e-3, -1e-3] {
            let mut moved = end;
            moved[a] += h;
            assert!(design(&moved) > least, "coordinate {a}");
        }
    }

    let child = merged.child.as_ref().unwrap();
    let report = gate_population(
        &parent,
        child,
        &population,
        &gates(
            json!([{"name": "near", "subjects": ["irregular", "sparse"]},
                      {"name": "late", "subjects": ["late", "not_there"]}]),
        ),
        &policy(4),
    )
    .unwrap();
    let late = &report.contexts[1];
    assert_eq!(late.status, QualificationStatus::Rejected);
    // A template that is not there is a failure in the count, never a row left out.
    assert_eq!((late.requested, late.passed), (2, 1));
    assert_eq!(late.templates[1].status, RowStatus::Failed);
    assert!(late.templates[1].reasons[0].contains("not_there"));
}

#[test]
fn an_effect_the_linearization_misses_is_a_false_null_the_quadrature_catches() {
    let parent = package(SQUARED);
    let population = events(SQUARED_EVENTS);
    let request = parsed(&request(
        &[("replicates", 1.0)],
        &["GAIN"],
        json!({"BASE": 1.0}),
    ));
    let trace = trace_population(&parent, &population, &request, &policy(2)).unwrap();
    // `y = BASE + GAIN eta^2 + e`: no derivative at zero, so the first-order law has no effect.
    assert_eq!(trace.anchor.singular_values[2], 0.0);
    for b in &trace.branches {
        assert_eq!(b.branch.outcome, BranchOutcome::RankDeficientAnchor);
        assert_eq!(b.stop, BranchStop::AnchorRankDeficient);
    }
    let comparator = trace.comparator.as_ref().unwrap();
    assert!(comparator.false_null);
    assert!(comparator.directions[0].comparator > 1.0);
    let declared = |branch: Option<&str>| {
        let mut value = json!({"description": "the effect the first-order law cannot see",
            "substitutions": [{"parameter": "GAIN", "value": 0.0}],
            "dropped_effects": ["ETA"],
            "approach": {"parameters": [{"parameter": "ETA", "direction": "vanishing"}],
                         "factors": [10.0, 100.0]}});
        if let Some(branch) = branch {
            value["branch"] = json!(branch);
        }
        reduce_population(
            &parent,
            &population,
            &request,
            &trace,
            &limit(value),
            &policy(2),
        )
        .unwrap()
    };
    // As a boundary the limit is refused; as an undeclared control it passes every first-order
    // gate exactly, with an empty random-effect block.
    assert!(!declared(Some("plus")).candidate.valid);
    let control = declared(None);
    assert_eq!(control.candidate.child_random_effects, Some(0));
    let child = control.child.as_ref().unwrap();
    assert!(child.scientific_model.random_effects.is_empty());
    let report = gate_population(
        &parent,
        child,
        &population,
        &gates(json!([{"name": "same", "subjects": ["replicates"]}])),
        &policy(2),
    )
    .unwrap();
    assert_eq!(report.contexts[0].status, QualificationStatus::Accepted);
    assert!(report.contexts[0].templates[0].kl.unwrap() < 1e-12);

    // The mean of three records carries all they say of the effect: `N(mu(w), sigma^2 / 3)`.
    let (base, gain, sigma, omega) = (2.0, 0.6, 0.3, 0.8);
    let sd = sigma / 3.0_f64.sqrt();
    let marginal = |omega: f64, nodes: usize| {
        scalar_marginal(
            |w| base + gain * omega * omega * w * w,
            sd,
            base + 14.0,
            16.0,
            16001,
            nodes,
        )
    };
    let full = marginal(omega, 4001);
    close(full.expectation(|_| 1.0), 1.0, 1e-9, "mass");
    let (mean, variance) = full.mean_and_variance();
    close(mean, base + gain * omega * omega, 1e-9, "mean");
    close(
        variance,
        sd * sd + 2.0 * (gain * omega * omega).powi(2),
        1e-8,
        "variance",
    );
    // The child the first-order gates accepted loses more than a nat, far above the gate.
    let lost = full.divergence_from_normal(base, sd);
    assert!(lost > 1.0, "{lost}");
    close(
        lost,
        marginal(omega, 2001).divergence_from_normal(base, sd),
        1e-9,
        "refined",
    );
    // The direction called null is informed.
    let h = 1e-3;
    let log = |step: f64| marginal(omega * math::exp(step), 4001);
    let information = full.information(&log(h), &log(-h), h);
    assert!(information.sqrt() > 0.5, "{information}");
    // Matching two moments is not matching the law: the Gaussian with the marginal's own mean and
    // variance misses the upper tail by more than half of it.
    let matched = variance.sqrt();
    let threshold = mean + 3.0 * matched;
    let gaussian = 0.5 * (1.0 - mantra_model::special::erf(3.0 / 2.0_f64.sqrt()));
    let tail = full.exceedance(threshold);
    assert!(tail > 5.0 * gaussian, "{tail} {gaussian}");
    assert!(full.divergence_from_normal(mean, matched) > 0.02);
}

/// `y = BASE + ETA + e`, one record a subject: only `omega^2 + sigma^2` is in the law.
#[test]
fn an_aliased_sparse_design_stays_indeterminate() {
    let mut model: Value = serde_json::from_slice(SQUARED).unwrap();
    let sm = &mut model["scientific_model"];
    sm["individual_parameters"][0]["expression"] = json!({"op": "add", "args": [
        {"op": "fixed", "id": "BASE"}, {"op": "random_effect", "id": "ETA"}]});
    sm["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "GAIN");
    // Away from zero, where the comparator's nodes would start a state below it.
    sm["parameters"][0]["value"] = json!(10.0);
    let parent = package(&serde_json::to_vec(&model).unwrap());
    let one_record = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": [{"subject": "one", "time": 1.0, "order": null, "source_row": 0,
                     "kind": "observation", "value": 1.0},
                    {"subject": "other", "time": 2.0, "order": null, "source_row": 1,
                     "kind": "observation", "value": 1.0}]});
    let request = parsed(&request(
        &[("one", 1.0), ("other", 3.0)],
        &[],
        json!({"BASE": 1.0}),
    ));
    let trace = trace_population(&parent, &events_of(&one_record), &request, &policy(2)).unwrap();
    for b in &trace.branches {
        assert_eq!(b.branch.outcome, BranchOutcome::RankDeficientAnchor);
        assert!(b.branch.points.is_empty() && b.branch.boundary.is_none());
        assert!(b.branch.detail.contains("identifiability"));
    }
    // The null mixes the two: `d V = 2 sigma^2 d ln sigma + 2 omega^2 d ln omega = 0`.
    let u = &trace.anchor.weakest_direction;
    close(u[1] * 0.09 + u[2] * 0.64, 0.0, 1e-9, "alias");
    assert!(u[1].abs() > 0.9 && u[2].abs() > 0.1, "{u:?}");
    // The comparator sees the same null: the alias is the design's, not the linearization's.
    let comparator = trace.comparator.unwrap();
    assert!(!comparator.false_null && comparator.directions[0].null_under_first_order);
}

fn decay_model() -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "decay",
            "parameters": [
                {"id": "A", "value": 2.0, "unit": {"symbol": "nmol"}, "domain": "positive", "role": "structural"},
                {"id": "K", "value": 0.02, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "nmol"}, "domain": "positive", "role": "residual"}],
            "random_effects": [],
            "individual_parameters": [
                {"id": "X0_i", "unit": {"symbol": "nmol"}, "expression": {"op": "fixed", "id": "A"}}],
            "components": [{
                "kind": "generic_ode", "id": "D", "compartments": ["X"],
                "state_units": {"X": {"symbol": "nmol"}},
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "K"}, {"op": "state", "id": "X"}]}}],
                "initial_state": {"X": {"source": "individual", "id": "X0_i"}},
                "dosing": {"mode": "direct", "dose_compartment": "X"}}],
            "endpoints": [{"id": "Y", "component": "D", "unit": {"symbol": "nmol"},
                "prediction": {"compartment": {"id": "X"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [], "extensions": {}, "capability_requirements": []
    })
}

/// With no random effect and the residual scale held, the law is `N(h(c), s^2 I)` and its geodesic
/// is #445's, by another acceleration and through another evaluation.
#[test]
fn without_random_effects_the_trace_is_the_deterministic_one() {
    let parent = package(&serde_json::to_vec(&decay_model()).unwrap());
    let times = [1.0, 2.0, 4.0];
    let mut declared = request(&[("design", 1.0)], &["SIGMA"], json!({}));
    declared.as_object_mut().unwrap().remove("comparator");
    let records: Vec<Value> = times
        .iter()
        .enumerate()
        .map(|(i, t)| {
            json!({"subject": "design", "time": t, "order": null, "source_row": i,
                   "kind": "observation", "value": 1.0})
        })
        .collect();
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"}, "records": records});
    let population = trace_population(
        &parent,
        &events_of(&document),
        &parsed(&declared),
        &policy(2),
    )
    .unwrap();
    let protocol: QspProtocol = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1", "id": "decay",
        "context_of_use": {"question": "overlap", "intended_outputs": ["Y"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{"id": "design", "condition": "baseline", "split": "calibration",
            "initial_state": {"policy": "declared"}, "interventions": [], "outputs": []}]
    }))
    .unwrap();
    let qois: Vec<Value> = times
        .iter()
        .map(|t| json!({"experiment": "design", "endpoint": "Y", "time": t, "scale": 0.1}))
        .collect();
    let deterministic = trace(
        &parent,
        &protocol,
        &serde_json::from_value(json!({
            "schema_version": "mantra.reduction-request/v1alpha1", "qois": qois,
            "trace": declared["trace"], "calibration": {"optimizer": "rtr"},
            "gates": {"max_scaled_error": 1.0, "approach_tolerance": 1e-2}}))
        .unwrap(),
        ReductionInputs {
            model_sha256: "m".into(),
            protocol_sha256: "p".into(),
            request_sha256: "r".into(),
            runtime_policy_sha256: "rp".into(),
        },
        &policy(2),
    )
    .unwrap();
    let pairs = population.anchor.singular_values.iter();
    for (a, b) in pairs.zip(&deterministic.anchor.singular_values) {
        close(*a, *b, 1e-9, "singular value");
    }
    let mut boundaries = 0;
    for (law, embedded) in population.branches.iter().zip(&deterministic.branches) {
        assert_eq!(
            law.branch.outcome, embedded.outcome,
            "{}",
            law.branch.detail
        );
        if embedded.outcome != BranchOutcome::BoundaryCandidate {
            continue;
        }
        boundaries += 1;
        let (a, b) = (
            law.branch.points.last().unwrap(),
            embedded.points.last().unwrap(),
        );
        close(a.time, b.time, 1e-4, "length");
        close(a.displacement, b.displacement, 1e-4, "displacement");
        for (x, y) in a.coordinates.iter().zip(&b.coordinates) {
            close(*x, *y, 2e-3, "coordinate");
        }
    }
    assert_eq!(boundaries, 1);
}

/// Each way a path ends has its own name.
#[test]
fn every_stop_is_named() {
    let parent = package(LINEAR);
    let population = events(LINEAR_EVENTS);
    let traced =
        trace_population(&parent, &population, &parsed(&linear_request()), &policy(4)).unwrap();
    let sign = vanishing(&traced, "log_L[ETA_B]");
    let other = branch(
        &traced,
        if sign == BranchSign::Plus {
            BranchSign::Minus
        } else {
            BranchSign::Plus
        },
    );
    assert_eq!(
        (other.stop, other.branch.outcome),
        (BranchStop::ParameterBox, BranchOutcome::ParameterBoxHit)
    );
    type Case<'a> = (&'a [(&'a str, Value)], BranchStop, BranchOutcome);
    let cases: [Case; 8] = [
        (
            &[("/field/covariance_pivot_floor", json!(0.05))],
            BranchStop::CovariancePivotFloor,
            BranchOutcome::ParameterBoxHit,
        ),
        (
            &[("/trace/max_time", json!(0.03))],
            BranchStop::AffineTimeBudget,
            BranchOutcome::NoBoundaryWithinBudget,
        ),
        (
            &[("/trace/max_steps", json!(3))],
            BranchStop::StepBudget,
            BranchOutcome::NoBoundaryWithinBudget,
        ),
        (
            &[("/trace/rank_tolerance", json!(0.02))],
            BranchStop::SensitivityCollapse,
            BranchOutcome::SolverOrDerivativeFailure,
        ),
        (
            &[("/field/stencil_tolerance", json!(1e-13))],
            BranchStop::DerivativeUnresolved,
            BranchOutcome::SolverOrDerivativeFailure,
        ),
        (
            &[
                ("/field/max_speed_drift", json!(1e-15)),
                ("/trace/relative_tolerance", json!(1e-3)),
            ],
            BranchStop::SpeedDrift,
            BranchOutcome::SolverOrDerivativeFailure,
        ),
        (
            &[("/trace/eigengap", json!(0.05))],
            BranchStop::DirectionUnresolved,
            BranchOutcome::UnresolvedDirection,
        ),
        // A boundary needs a coordinate that went somewhere.
        (
            &[
                ("/field/minimum_movement", json!(11.0)),
                ("/trace/max_time", json!(0.0761)),
            ],
            BranchStop::AffineTimeBudget,
            BranchOutcome::NoBoundaryWithinBudget,
        ),
    ];
    for (changes, stop, outcome) in cases {
        let mut request = linear_request();
        for (path, value) in changes {
            *request.pointer_mut(path).unwrap() = value.clone();
        }
        let trace = trace_population(&parent, &population, &parsed(&request), &policy(4)).unwrap();
        let ended = branch(&trace, sign);
        assert_eq!(
            (ended.stop, ended.branch.outcome),
            (stop, outcome),
            "{changes:?}: {}",
            ended.branch.detail
        );
        // Nothing is reduced from a path that found no boundary.
        let declared = limit(json!({"branch": sign, "description": "merge",
            "merged_effects": [{"effect": "ETA_B", "into": "ETA_A", "loading": "SLOPE_LOADING",
                                "unit": "mg/h", "scale": 0.1}],
            "approach": {"parameters": [{"parameter": "ETA_B", "direction": "vanishing"}],
                         "factors": [10.0]}}));
        let reduction = reduce_population(
            &parent,
            &population,
            &parsed(&request),
            &trace,
            &declared,
            &policy(4),
        )
        .unwrap();
        assert!(!reduction.candidate.valid && reduction.child.is_none());
    }
}

#[test]
fn what_the_law_is_not_defined_for_is_refused_by_name() {
    let parent = package(LINEAR);
    let population = events(LINEAR_EVENTS);
    let refused = |request: &Value, population: &SegmentedPopulation| -> String {
        trace_population(&parent, population, &parsed(request), &policy(1))
            .unwrap_err()
            .to_string()
    };
    let changed = |path: &str, value: Value| {
        let mut request = linear_request();
        *request.pointer_mut(path).unwrap() = value;
        request
    };
    for (path, value, message) in [
        (
            "/real_scales",
            json!({"A": 1.0}),
            "declare one in `real_scales`",
        ),
        (
            "/real_scales",
            json!({"A": 1.0, "B": 0.1, "C": 1.0}),
            "names C",
        ),
        ("/real_scales/B", json!(0.0), "positive and finite"),
        ("/discovery/0/subject", json!("sparse"), "declared twice"),
        ("/discovery/0/subject", json!("absent"), "do not hold it"),
        ("/discovery/0/weight", json!(0.0), "positive finite weight"),
        ("/trace/box_radius", json!(-1.0), "box radius"),
        ("/field/stencil_step", json!(0.0), "stencil"),
        ("/projection/max_iterations", json!(0), "projection"),
    ] {
        let error = refused(&changed(path, value), &population);
        assert!(error.contains(message), "{path}: {error}");
    }
    let mut records = load_event_document(LINEAR_EVENTS).unwrap().document.records;
    records[1].event = EventKind::left_censored(0.1);
    let censored = compile_events(&records).unwrap();
    let error = refused(&linear_request(), &censored);
    assert!(error.contains("censored"), "{error}");
}

fn pk_request() -> Value {
    request(&[("dose_500", 1.0), ("dose_250", 1.0)], &["V2"], json!({}))
}

#[test]
fn a_vanishing_distribution_clearance_gives_a_compiled_child_valid_only_near_its_design() {
    let parent = package(PK);
    let discovery = events(PK_EVENTS);
    let request = parsed(&pk_request());
    let trace = trace_population(&parent, &discovery, &request, &policy(4)).unwrap();
    let sign = vanishing(&trace, "log_Q");
    let reduce = |value: Value| {
        reduce_population(
            &parent,
            &discovery,
            &request,
            &trace,
            &limit(value),
            &policy(4),
        )
        .unwrap()
    };
    let approach = json!({"parameters": [{"parameter": "Q", "direction": "vanishing"}],
                          "factors": [10.0, 100.0, 1000.0]});
    let reduction = reduce(json!({"branch": sign, "description": "Q -> 0",
        "substitutions": [{"parameter": "Q", "value": 0.0}], "approach": approach}));
    assert!(
        reduction.candidate.valid,
        "{:?}",
        reduction.candidate.refusals
    );
    assert_eq!(reduction.candidate.parent.free_parameters, 7);
    assert_eq!(
        reduction.candidate.child.as_ref().unwrap().free_parameters,
        6
    );
    assert!(reduction.approach.as_ref().unwrap().converges);
    let projection = reduction.projection.as_ref().unwrap();
    assert!(projection.converged && projection.divergence < 0.05 * projection.divergence_at_start);
    // What distribution removed from the central compartment is now eliminated.
    let clearance = &projection.coordinates[0];
    assert!(clearance.name == "log_CL" && clearance.value > 4.1 && clearance.value < 4.3);
    let declared = gates(json!([
        {"name": "matched", "subjects": ["dose_350_rich", "dose_400_sparse"]},
        {"name": "stress", "subjects": ["multiple_late", "dose_2000_late"]}]));
    let held_out = events(PK_HELD_OUT);
    let gate = |child: &ModelPackage| {
        gate_population(&parent, child, &held_out, &declared, &policy(4))
            .unwrap()
            .contexts
            .iter()
            .map(|c| c.status)
            .collect::<Vec<_>>()
    };
    use QualificationStatus::{Accepted, Rejected};
    assert_eq!(
        gate(reduction.child.as_ref().unwrap()),
        [Accepted, Rejected]
    );
    // Losing the volume's variability fails where the structural limit passes.
    let control = reduce(json!({"description": "no variability of V1",
        "substitutions": [{"parameter": "Q", "value": 0.0}], "dropped_effects": ["ETA_V1"],
        "approach": {"parameters": [{"parameter": "Q", "direction": "vanishing"},
                                    {"parameter": "ETA_V1", "direction": "vanishing"}],
                     "factors": [10.0, 100.0, 1000.0]}}));
    assert_eq!(gate(control.child.as_ref().unwrap()), [Rejected, Rejected]);
    // A limit the branch did not take, and one that does not compile, are invalid candidates.
    let wrong = reduce(json!({"branch": sign, "description": "V1 -> 0",
        "substitutions": [{"parameter": "V1", "value": 0.0}],
        "approach": {"parameters": [{"parameter": "V1", "direction": "vanishing"}],
                     "factors": [10.0]}}));
    assert!(!wrong.candidate.valid && wrong.projection.is_none());
    // An effect removed beside the limit, which the approach does not name.
    let unread = reduce(
        json!({"branch": sign, "description": "Q -> 0, and an effect",
        "substitutions": [{"parameter": "Q", "value": 0.0}], "dropped_effects": ["ETA_V1"],
        "approach": approach}),
    );
    assert!(!unread.candidate.valid && unread.child.is_none());
    assert!(unread.candidate.refusals[0].contains("does not name it"));
    // A child the parent does not converge to is calibrated and never handed on.
    let far = reduce(
        json!({"branch": sign, "description": "Q -> 0, read too early",
        "substitutions": [{"parameter": "Q", "value": 0.0}],
        "approach": {"parameters": [{"parameter": "Q", "direction": "vanishing"}],
                     "factors": [1.5]}}),
    );
    assert!(far.projection.as_ref().unwrap().converged);
    assert!(!far.approach.as_ref().unwrap().converges && far.child.is_none());
    let unknown = reduce(json!({"description": "an effect that is not there",
        "dropped_effects": ["ETA_KA"], "approach": approach}));
    assert!(unknown.candidate.refusals[0].contains("ETA_KA"));
}

/// The trace, one whose derivatives are refused, the child and the gates with a failed row, at 1, 2
/// and 8 threads.
#[test]
fn the_reports_do_not_depend_on_the_thread_count() {
    let run = |threads: usize| -> String {
        let (parent, population) = (package(LINEAR), events(LINEAR_EVENTS));
        let request = parsed(&linear_request());
        let trace = trace_population(&parent, &population, &request, &policy(threads)).unwrap();
        let mut unresolved = linear_request();
        unresolved["field"]["stencil_tolerance"] = json!(1e-13);
        let failed =
            trace_population(&parent, &population, &parsed(&unresolved), &policy(threads)).unwrap();
        assert!(failed
            .branches
            .iter()
            .all(|b| b.stop == BranchStop::DerivativeUnresolved));
        let declared = limit(
            json!({"branch": vanishing(&trace, "log_L[ETA_B]"), "description": "merge",
            "merged_effects": [{"effect": "ETA_B", "into": "ETA_A", "loading": "SLOPE_LOADING",
                                "unit": "mg/h", "scale": 0.1}],
            "approach": {"parameters": [{"parameter": "ETA_B", "direction": "vanishing"}],
                         "factors": [10.0, 100.0]}}),
        );
        let reduction = reduce_population(
            &parent,
            &population,
            &request,
            &trace,
            &declared,
            &policy(threads),
        )
        .unwrap();
        let report = gate_population(
            &parent,
            reduction.child.as_ref().unwrap(),
            &population,
            &gates(json!([{"name": "all", "subjects": ["late", "sparse", "missing_template"]}])),
            &policy(threads),
        )
        .unwrap();
        serde_json::to_string(&(trace, failed, reduction, report)).unwrap()
    };
    let one = run(1);
    assert!(one == run(2), "two threads");
    assert!(one == run(8), "eight threads");
}
