//! What a run of the workspace cost, for `validation/tui/`: per-frame handling and drawing
//! time, redraws, and the cells a redraw changed. Written as JSON by `--measure`.

use serde::Serialize;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct FrameRecord {
    pub action: String,
    pub handle_us: u128,
    pub draw_us: u128,
    pub changed_cells: Option<usize>,
}

#[derive(Debug, Default, Serialize)]
pub struct Measure {
    pub frames: Vec<FrameRecord>,
    /// Ticks that redrew nothing.
    pub idle_ticks: u64,
    pub redraws: u64,
    pub terminal_columns: u16,
    pub terminal_rows: u16,
    pub workload: Vec<String>,
}

impl Measure {
    pub fn record(
        &mut self,
        action: &str,
        handle: Duration,
        draw: Duration,
        changed_cells: Option<usize>,
    ) {
        self.frames.push(FrameRecord {
            action: action.to_string(),
            handle_us: handle.as_micros(),
            draw_us: draw.as_micros(),
            changed_cells,
        });
        self.redraws += 1;
    }

    pub fn idle(&mut self) {
        self.idle_ticks += 1;
    }

    /// The p50 and p99 of handle + draw, in microseconds.
    pub fn latency_percentiles(&self) -> Option<(u128, u128)> {
        if self.frames.is_empty() {
            return None;
        }
        let mut totals: Vec<u128> = self
            .frames
            .iter()
            .map(|f| f.handle_us + f.draw_us)
            .collect();
        totals.sort_unstable();
        let at = |p: f64| totals[((totals.len() - 1) as f64 * p).round() as usize];
        Some((at(0.5), at(0.99)))
    }

    pub fn summary(&self) -> serde_json::Value {
        let (p50, p99) = self.latency_percentiles().unwrap_or((0, 0));
        let changed: Vec<usize> = self.frames.iter().filter_map(|f| f.changed_cells).collect();
        let mean_changed = if changed.is_empty() {
            None
        } else {
            Some(changed.iter().sum::<usize>() as f64 / changed.len() as f64)
        };
        serde_json::json!({
            "frames": self.frames.len(),
            "redraws": self.redraws,
            "idle_ticks": self.idle_ticks,
            "latency_p50_us": p50,
            "latency_p99_us": p99,
            "mean_changed_cells": mean_changed,
            "terminal": {"columns": self.terminal_columns, "rows": self.terminal_rows},
            "workload": self.workload,
        })
    }
}

pub struct Stopwatch(Instant);

impl Stopwatch {
    pub fn start() -> Self {
        Self(Instant::now())
    }

    pub fn lap(&mut self) -> Duration {
        let now = Instant::now();
        let elapsed = now - self.0;
        self.0 = now;
        elapsed
    }
}
