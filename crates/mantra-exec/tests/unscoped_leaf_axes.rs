//! Leaf axes mapped outside every region are counted (issue #17).

use mantra_exec::recording::Recording;
use mantra_exec::{map, map_indexed, scope, try_map, Axis};

/// A leaf axis mapped by a thread that is in no pool and in no region ran on the ambient pool
/// whatever its caller was asked for, and is counted; inside a region of either kind it is not.
#[test]
fn a_leaf_axis_mapped_outside_every_region_is_counted() {
    let recording = Recording::new();
    let outside = || recording.counters().leaf_maps_outside_regions;
    let items: Vec<usize> = (0..8).collect();
    assert_eq!(outside(), 0);
    recording.run(|| {
        // No region at all: counted once per map, and the map still runs.
        let doubled = map(Axis::Subject, &items, |item| 2 * item);
        assert_eq!(doubled, vec![0, 2, 4, 6, 8, 10, 12, 14]);
        try_map(Axis::Subject, &items, |item| Ok::<usize, ()>(*item)).unwrap();
        map_indexed(Axis::Subject, 8, |index| index);
        assert_eq!(outside(), 3);

        // Inside a region with a thread request, and inside one entered with none.
        scope(Some(2), || map(Axis::Subject, &items, |item| *item)).unwrap();
        scope(None, || {
            map(Axis::Subject, &items, |item| *item);
            // A region with a request, entered from inside the ambient one.
            scope(Some(2), || map(Axis::Subject, &items, |item| *item)).unwrap();
            // Back in the ambient region after it.
            map(Axis::Subject, &items, |item| *item);
        })
        .unwrap();
        assert_eq!(outside(), 3);
        assert_eq!(recording.counters().leaf_maps, 7);

        // Leaving the ambient region ends its cover.
        map(Axis::Subject, &items, |item| *item);
        assert_eq!(outside(), 4);
    });
    // Outside the recording nothing is counted.
    map(Axis::Subject, &items, |item| *item);
    assert_eq!(outside(), 4);
}
