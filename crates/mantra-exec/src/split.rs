//! Where the wall time of a run's batches goes, part by part (issue #480): a measurement asked
//! for by hand, never a result.
//!
//! A [`Split`] is installed around the work it times, as task context, and found by the code that
//! runs a batch from start to end on one thread. That code takes a [`Lap`] and ends a part of it
//! at each boundary. With no split in force a lap does nothing, and [`Lap::is_on`] tells a device
//! back end not to wait for the device where it would not otherwise.
//!
//! A part's name starts with what it is part of (`"batch: request"`); a part whose own code laps
//! again (a batch's back end) holds those parts, so only names of one start add up.

use std::sync::{Arc, Mutex};
use std::time::Instant;

/// One part: its wall seconds over all its laps, or a count's sum.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub name: &'static str,
    /// How many laps ended in it, or how many counts were added.
    pub times: usize,
    pub seconds: f64,
    pub count: u64,
}

/// The parts of the work run inside it, in the order they were first met.
#[derive(Default)]
pub struct Split(Mutex<Vec<Part>>);

impl Split {
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    pub fn run<R>(self: &Arc<Self>, work: impl FnOnce() -> R) -> R {
        crate::with_context(Arc::clone(self), work)
    }

    pub fn parts(&self) -> Vec<Part> {
        self.0.lock().expect("the parts").clone()
    }

    fn add(&self, name: &'static str, seconds: f64, count: u64) {
        let mut parts = self.0.lock().expect("the parts");
        let at = parts.iter().position(|part| part.name == name);
        let at = at.unwrap_or_else(|| {
            parts.push(Part {
                name,
                times: 0,
                seconds: 0.0,
                count: 0,
            });
            parts.len() - 1
        });
        parts[at].times += 1;
        parts[at].seconds += seconds;
        parts[at].count += count;
    }
}

/// The clock of code that runs one batch, on the thread that runs it.
pub struct Lap(Option<(Arc<Split>, Instant)>);

impl Lap {
    /// Starts the clock where a split is in force for the calling task.
    pub fn start() -> Self {
        Self(crate::context::<Split>().map(|split| (split, Instant::now())))
    }

    pub fn is_on(&self) -> bool {
        self.0.is_some()
    }

    /// The time since the last end, or the start, is `name`'s.
    pub fn end(&mut self, name: &'static str) {
        if let Some((split, clock)) = &mut self.0 {
            let now = Instant::now();
            split.add(name, now.duration_since(*clock).as_secs_f64(), 0);
            *clock = now;
        }
    }

    /// Adds to a count: launches, or bytes one way.
    pub fn count(&self, name: &'static str, count: usize) {
        if let Some((split, _)) = &self.0 {
            split.add(name, 0.0, count as u64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_takes_the_time_since_the_last_one_ended_and_counts_add_up() {
        let split = Split::new();
        let started = Instant::now();
        split.run(|| {
            for _ in 0..2 {
                let mut lap = Lap::start();
                assert!(lap.is_on());
                std::thread::sleep(std::time::Duration::from_millis(5));
                lap.end("batch: first");
                lap.end("batch: second");
                lap.count("batch: bytes", 3);
            }
        });
        let whole = started.elapsed().as_secs_f64();
        let parts = split.parts();
        let names: Vec<_> = parts.iter().map(|part| (part.name, part.times)).collect();
        assert_eq!(
            names,
            [
                ("batch: first", 2),
                ("batch: second", 2),
                ("batch: bytes", 2)
            ]
        );
        assert!(parts[0].seconds >= 0.010 && parts[1].seconds < parts[0].seconds);
        assert!(parts.iter().map(|part| part.seconds).sum::<f64>() <= whole);
        assert_eq!(parts[2].count, 6);
    }

    #[test]
    fn a_lap_with_no_split_in_force_is_off_and_a_region_carries_one_to_its_workers() {
        let mut lap = Lap::start();
        assert!(!lap.is_on());
        lap.end("nowhere");
        let split = Split::new();
        split
            .run(|| crate::scope(Some(2), || Lap::start().end("inside")))
            .unwrap();
        assert_eq!(split.parts().len(), 1);
    }
}
