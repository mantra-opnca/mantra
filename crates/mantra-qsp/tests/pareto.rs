//! `mantra qsp pareto` (issue #450): the archive against the closed-form front of two quadratic
//! costs, the partition of the records, the summed cost's place, threads and refusals.

mod decay;

use decay::{measurements, package, policy, protocol, LOG_VALUES, TIMES};
use mantra_qsp::pareto::{run, QspParetoRequest, QspParetoResult, SummedCostPosition};
use mantra_types::math;
use serde_json::{json, Value};

fn request() -> Value {
    json!({
        "schema_version": "mantra.qsp-pareto-request/v1alpha1",
        "cost": {"transform": "log", "weights": [{"endpoint": "AMOUNT", "weight": 1.0}]},
        "objectives": [{"id": "slow", "experiments": ["slow"]},
                       {"id": "fast", "experiments": ["fast"]}],
        "dependence": "independent_records",
        "failure_policy": "refuse_trial",
        "box": [{"target": {"kind": "parameter", "id": "A0"}, "range": {"chart": [0.0, 3.0]}},
                {"target": {"kind": "parameter", "id": "K"}, "range": {"chart": [-3.0, 1.0]}}],
        "search": {"primary_objective": "slow", "caps_per_objective": 6},
        "archive": {"dominance": 1e-6, "duplicate": 1e-4}
    })
}

fn pareto(request: Value, threads: usize) -> mantra_types::Result<QspParetoResult> {
    let request: QspParetoRequest = serde_json::from_value(request).unwrap();
    run(
        &package(false),
        &protocol(),
        &measurements(),
        &request,
        &policy(threads),
    )
}

/// Each experiment's cost at `(a, k)`, by hand.
fn costs(a: f64, k: f64) -> [f64; 2] {
    LOG_VALUES.map(|(_, values)| {
        let squares = TIMES
            .iter()
            .zip(values)
            .map(|(t, y)| (y - a + k * t).powi(2));
        0.5 * squares.sum::<f64>()
    })
}

/// The front's point at weight `w` on the first cost: the costs are quadratic in `(a, k)`, so a
/// weighted least-squares line.
fn front(w: f64) -> [f64; 2] {
    let (mut s, mut st, mut stt, mut sy, mut sty) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for ((_, values), weight) in LOG_VALUES.iter().zip([w, 1.0 - w]) {
        for (t, y) in TIMES.iter().zip(values) {
            s += weight;
            st += weight * t;
            stt += weight * t * t;
            sy += weight * y;
            sty += weight * t * y;
        }
    }
    let slope = (s * sty - st * sy) / (s * stt - st * st);
    costs((sy - slope * st) / s, -slope)
}

/// The front's second cost where its first is `first`.
fn second_at(first: f64) -> f64 {
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        if front(mid)[0] > first {
            low = mid;
        } else {
            high = mid;
        }
    }
    front(0.5 * (low + high))[1]
}

#[test]
fn the_archive_lies_on_the_closed_form_front() {
    let result = pareto(request(), 2).unwrap();
    assert!(result.traversal.incomplete.is_none());
    assert_eq!(result.counts.subproblems_unsolved, 0, "{:?}", result.counts);
    // Two anchors and six capped solutions, the last cap being the first anchor's own value.
    assert_eq!(result.members.len(), 7);
    let repeats: usize = result.members.iter().map(|m| m.repeats).sum();
    assert_eq!(
        result.members.len() + repeats + result.dominated.len(),
        result.counts.converged
    );
    let range = second_at(front(1.0)[0]) - front(0.0)[1];
    for m in &result.members {
        let by_hand = costs(math::ln(m.parameters[0]), m.parameters[1]);
        for (value, expected) in m.values.iter().zip(by_hand) {
            assert!((value - expected).abs() < 1e-7, "{value} {expected}");
        }
        let gap = m.values[1] - second_at(m.values[0].max(front(1.0)[0]));
        assert!(gap.abs() < 1e-4 * range, "{}: {gap}", m.id);
        assert!(m.at_box.is_empty());
    }
    let normalization = result.normalization.unwrap();
    for (g, best) in [front(1.0)[0], front(0.0)[1]].into_iter().enumerate() {
        assert!((normalization.ideal[g] - best).abs() < 1e-6);
    }
    for pair in result.members.windows(2) {
        assert!(pair[0].values[0] < pair[1].values[0] && pair[0].values[1] > pair[1].values[1]);
    }
}

/// The objectives partition the summed cost, whose optimum is the front's point of equal weights.
#[test]
fn the_summed_cost_is_a_pareto_point_reported_apart() {
    let summed = pareto(request(), 2).unwrap().summed_cost.unwrap();
    assert!(summed.converged, "{:?}", summed.reason);
    assert_eq!(summed.position, SummedCostPosition::NotDominated);
    for (value, expected) in summed.values.iter().zip(front(0.5)) {
        assert!((value - expected).abs() < 1e-6, "{value} {expected}");
    }

    // A box that leaves that optimum outside says so.
    let mut narrow = request();
    narrow["box"][1]["range"] = json!({"absolute": [-3.0, -0.65]});
    let result = pareto(narrow, 2).unwrap();
    assert_eq!(
        result.summed_cost.unwrap().position,
        SummedCostPosition::OutsideBox
    );
    assert!(result.members.iter().any(|m| m.at_box == ["log_K"]));
}

#[test]
fn threads_change_nothing() {
    let mut with_starts = request();
    with_starts["search"]["additional_starts"] = json!(3);
    with_starts["search"]["seed"] = json!(7);
    let bytes =
        |threads| serde_json::to_string(&pareto(with_starts.clone(), threads).unwrap()).unwrap();
    let one = bytes(1);
    assert_eq!(one, bytes(2));
    assert_eq!(one, bytes(8));
}

#[test]
fn a_request_that_does_not_partition_the_records_is_refused() {
    let refused = |edit: &dyn Fn(&mut Value), expected: &str| {
        let mut value = request();
        edit(&mut value);
        let error = pareto(value, 1).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    };
    refused(
        &|r| r["objectives"][1] = json!({"id": "fast"}),
        "both hold the records of slow/AMOUNT",
    );
    refused(
        &|r| {
            r["objectives"] = json!([{"id": "slow", "experiments": ["slow"]},
                                      {"id": "again", "experiments": ["slow"]}])
        },
        "both hold the records",
    );
    refused(
        &|r| {
            r["objectives"][1] = json!({"id": "fast", "experiments": ["fast"],
                                        "endpoints": ["OTHER"]})
        },
        "no objective holds the records of fast/AMOUNT",
    );
    refused(
        &|r| r["objectives"][1]["experiments"] = json!(["absent"]),
        "names experiment absent",
    );
    refused(
        &|r| {
            r["objectives"].as_array_mut().unwrap().pop();
        },
        "at least two objectives",
    );
    refused(
        &|r| r["search"]["primary_objective"] = json!("absent"),
        "is not a declared objective",
    );
    refused(
        &|r| {
            r["box"].as_array_mut().unwrap().pop();
        },
        "K has no range",
    );
    refused(
        &|r| r["box"][0]["range"] = json!({"absolute": [2.0, 3.0]}),
        "a start is refused, never clipped",
    );
    refused(&|r| r["search"]["seed"] = json!(1), "declared together");
}
