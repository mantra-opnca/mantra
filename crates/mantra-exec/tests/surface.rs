//! Small parts of the execution surface (issue #324): axis names, products of axes, the slice
//! form of the outer map, a region asked for from inside an ambient leaf task, and the batch
//! boundary's refusals of a mis-shaped request and of one past a backend's item limit.

use mantra_exec::backend::{
    dispatch, refusal, BatchBackend, BatchOperation, BatchRequest, Fallback, HostBackend,
};
use mantra_exec::recording::Recording;
use mantra_exec::{map, map_outer_items, product, scope, Axis};
use mantra_types::ReductionOrder;

#[test]
fn every_axis_has_its_own_lowercase_name() {
    let names: Vec<&str> = Axis::ALL.iter().map(|axis| axis.name()).collect();
    assert_eq!(
        names,
        [
            "subject",
            "group",
            "occasion",
            "node",
            "class",
            "replicate",
            "draw",
            "candidate",
            "point",
            "record",
            "chain"
        ]
    );
}

#[test]
fn a_product_of_axes_keeps_them_outermost_first() {
    const AXES: &[Axis] = &[Axis::Replicate, Axis::Subject];
    assert_eq!(product(AXES).axes(), [Axis::Replicate, Axis::Subject]);
    assert_ne!(product(AXES), product(&[Axis::Subject, Axis::Replicate]));
}

#[test]
fn the_outer_map_over_a_slice_keeps_the_slice_order() {
    let items = ["a", "bb", "ccc", "dddd"];
    for threads in [None, Some(1), Some(3)] {
        let lengths = map_outer_items(Axis::Replicate, threads, &items, |item| item.len())
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(lengths, vec![1, 2, 3, 4]);
    }
}

/// A leaf task of a map outside every region runs on an ambient pool thread that is in no region
/// this crate built: a thread request there is counted as not honoured, and a region with no
/// request as ambient, and both still run their work in place.
#[test]
fn a_region_inside_an_ambient_leaf_task_runs_in_place_and_is_counted() {
    let recording = Recording::new();
    let items: Vec<usize> = (0..4).collect();
    let before = recording.counters();
    let out = recording.run(|| {
        map(Axis::Subject, &items, |item| {
            let a = scope(Some(2), || item + 1).unwrap_or_else(|e| panic!("{e}"));
            let b = scope(None, || item * 10).unwrap_or_else(|e| panic!("{e}"));
            a + b
        })
    });
    assert_eq!(out, vec![1, 12, 23, 34]);
    let after = recording.counters();
    // Rayon runs every task of a map entered from outside its pools on a pool thread.
    assert_eq!(
        after.requests_not_honoured - before.requests_not_honoured,
        4
    );
    assert_eq!(after.regions_ambient - before.regions_ambient, 4);
}

#[test]
fn a_weighted_gram_with_the_wrong_number_of_weights_is_refused() {
    let values = [1.0, 2.0, 3.0, 4.0];
    let weights = [1.0, 2.0, 3.0];
    let request = BatchRequest::new(
        BatchOperation::WeightedGram {
            width: 2,
            values: &values,
            weights: Some(&weights),
        },
        ReductionOrder::OrderedLeftFold,
    );
    let e = request.items().expect_err("three weights for two items");
    assert!(
        e.to_string()
            .contains("a batch request of 2 items carries 3 weights"),
        "{e}"
    );
    let weights = [1.0, 2.0];
    let request = BatchRequest::new(
        BatchOperation::WeightedGram {
            width: 2,
            values: &values,
            weights: Some(&weights),
        },
        ReductionOrder::OrderedLeftFold,
    );
    assert_eq!(request.items().unwrap_or_else(|e| panic!("{e}")), 2);
    // Gram of x1 = (1, 2) with weight 1 and x2 = (3, 4) with weight 2, written out.
    let outcome =
        dispatch(&HostBackend, &request, Fallback::Refuse).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        outcome.values,
        vec![
            1.0 + 2.0 * 9.0,
            2.0 + 2.0 * 12.0,
            2.0 + 2.0 * 12.0,
            4.0 + 2.0 * 16.0
        ]
    );
}

#[test]
fn a_request_past_the_item_limit_is_refused_with_the_limit() {
    let values = [1.0, 2.0, 3.0];
    let request = BatchRequest::new(
        BatchOperation::ColumnSum {
            width: 1,
            values: &values,
        },
        ReductionOrder::OrderedLeftFold,
    );
    let mut capabilities = HostBackend.capabilities();
    assert_eq!(refusal(&capabilities, &request), None);
    capabilities.max_items = 2;
    assert_eq!(
        refusal(&capabilities, &request).as_deref(),
        Some("3 items exceed the maximum of 2")
    );
}
