//! A recording counts its own work and nothing else (issue #174): two recordings run at once on
//! different threads, beside threads running the same kind of work unrecorded, each count exactly
//! what they ran.

use mantra_exec::recording::Recording;
use mantra_exec::{map, scope, Axis};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const ROUNDS: u64 = 40;
const ITEMS: usize = 16;

/// One round: a region of two threads mapping a leaf axis of `ITEMS` tasks.
fn round() {
    let items: Vec<usize> = (0..ITEMS).collect();
    scope(Some(2), || map(Axis::Subject, &items, |item| item * 2)).unwrap();
}

/// Waits until `noise` has moved past `from`: unrecorded rounds are known to have run while the
/// caller was recording.
fn wait_for_noise(noise: &AtomicU64, from: u64) {
    let waiting = Instant::now();
    while noise.load(Ordering::SeqCst) <= from + 2 {
        assert!(
            waiting.elapsed() < Duration::from_secs(60),
            "the unrecorded threads never ran"
        );
        std::thread::yield_now();
    }
}

#[test]
fn concurrent_recordings_count_only_their_own_work() {
    let stop = AtomicBool::new(false);
    // Rounds the unrecorded threads ran: the control that the work beside the recordings was real.
    let noise = AtomicU64::new(0);
    let recordings = std::thread::scope(|threads| {
        for _ in 0..3 {
            threads.spawn(|| {
                while !stop.load(Ordering::SeqCst) {
                    round();
                    noise.fetch_add(1, Ordering::SeqCst);
                }
            });
        }
        let recorded: Vec<_> = (0..2)
            .map(|_| {
                threads.spawn(|| {
                    let recording = Recording::new();
                    let noise_at_start = noise.load(Ordering::SeqCst);
                    recording.run(|| {
                        for index in 0..ROUNDS {
                            if index == ROUNDS / 2 {
                                wait_for_noise(&noise, noise_at_start);
                            }
                            round();
                        }
                    });
                    recording
                })
            })
            .collect();
        let recordings: Vec<_> = recorded
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        stop.store(true, Ordering::SeqCst);
        recordings
    });
    for recording in recordings {
        let counted = recording.counters();
        assert_eq!(counted.regions_entered, ROUNDS);
        assert_eq!(counted.leaf_maps, ROUNDS);
        assert_eq!(counted.leaf_tasks_on(Axis::Subject), ROUNDS * ITEMS as u64);
        assert_eq!(counted.leaf_maps_outside_regions, 0);
    }
    assert!(noise.load(Ordering::SeqCst) > 2);
}

/// A recording inside another counts what runs inside it; the outer one counts that too.
#[test]
fn nested_recordings_add_up() {
    let (outer, inner) = (Recording::new(), Recording::new());
    outer.run(|| {
        round();
        inner.run(round);
        // Run inside itself, a recording counts the work once.
        inner.run(|| inner.run(round));
    });
    assert_eq!(outer.counters().leaf_maps, 3);
    assert_eq!(inner.counters().leaf_maps, 2);
    // Work after the runs is nobody's.
    round();
    assert_eq!(outer.counters().leaf_maps, 3);
}
