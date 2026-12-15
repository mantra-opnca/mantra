//! A bounded reader of a job's live feed.
//!
//! The feed is the command's `mantra.progress-event/v1alpha1` stream, appended to while the
//! command runs. The tail keeps what a monitor shows: the phases, a bounded window of the last
//! iterations, the latest count, the last lifecycle event and the warnings; it never keeps the
//! whole stream, which the result holds in full anyway.

use crate::progress_event::{EventKind, ProgressEvent, Status};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// One phase of the run, as the feed reported it.
#[derive(Debug, Clone, PartialEq)]
pub struct PhaseRecord {
    pub name: String,
    pub started_ms: u64,
    pub completed_ms: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct ProgressTail {
    /// Bytes of the file consumed so far.
    pub offset: u64,
    partial: Vec<u8>,
    window: usize,
    pub command: Option<String>,
    pub started_unix_ms: Option<u64>,
    pub phases: Vec<PhaseRecord>,
    /// The last `window` iterations, oldest first.
    pub iterations: VecDeque<ProgressEvent>,
    /// Every iteration seen, counted (the window drops the oldest events, not the count).
    pub iterations_seen: u64,
    pub latest_count: Option<ProgressEvent>,
    /// The latest population-search event: a generation, a run's stop or a polish (issue #417).
    pub latest_search: Option<ProgressEvent>,
    /// The latest stage a library call named inside its phase (issue #417).
    pub latest_stage: Option<String>,
    pub warnings: Vec<ProgressEvent>,
    pub artifacts: Vec<String>,
    pub last_event: Option<ProgressEvent>,
    /// The terminal event, once the run ended.
    pub outcome: Option<ProgressEvent>,
    pub unparsed_lines: u64,
}

impl ProgressTail {
    /// Keeps at most `window` iteration events.
    pub fn new(window: usize) -> Self {
        Self {
            offset: 0,
            partial: Vec::new(),
            window: window.max(1),
            command: None,
            started_unix_ms: None,
            phases: Vec::new(),
            iterations: VecDeque::new(),
            iterations_seen: 0,
            latest_count: None,
            latest_search: None,
            latest_stage: None,
            warnings: Vec::new(),
            artifacts: Vec::new(),
            last_event: None,
            outcome: None,
            unparsed_lines: 0,
        }
    }

    /// Reads whatever the file holds past `offset`. A file that does not exist yet reads as
    /// empty. Returns the number of events consumed.
    pub fn read_from(&mut self, path: &Path) -> std::io::Result<usize> {
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(error) => return Err(error),
        };
        let length = file.metadata()?.len();
        if length < self.offset {
            // Truncated and rewritten: start over.
            *self = Self::new(self.window);
        }
        file.seek(SeekFrom::Start(self.offset))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        self.offset += bytes.len() as u64;
        Ok(self.feed(&bytes))
    }

    /// Consumes bytes appended to the feed; a line split across two reads is joined.
    pub fn feed(&mut self, bytes: &[u8]) -> usize {
        self.partial.extend_from_slice(bytes);
        let mut consumed = 0;
        while let Some(end) = self.partial.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.partial.drain(..=end).collect();
            let line = &line[..line.len() - 1];
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            match serde_json::from_slice::<ProgressEvent>(line) {
                Ok(event) => {
                    self.apply(event);
                    consumed += 1;
                }
                Err(_) => self.unparsed_lines += 1,
            }
        }
        consumed
    }

    fn apply(&mut self, event: ProgressEvent) {
        match event.event {
            EventKind::RunStarted => {
                self.command = Some(event.command.clone());
                self.started_unix_ms = event.started_unix_ms;
            }
            EventKind::PhaseStarted => {
                if let Some(name) = &event.phase {
                    self.phases.push(PhaseRecord {
                        name: name.clone(),
                        started_ms: event.elapsed_ms,
                        completed_ms: None,
                    });
                }
            }
            EventKind::PhaseCompleted => {
                if let Some(name) = &event.phase {
                    if let Some(phase) = self
                        .phases
                        .iter_mut()
                        .rev()
                        .find(|p| &p.name == name && p.completed_ms.is_none())
                    {
                        phase.completed_ms = Some(event.elapsed_ms);
                    } else {
                        self.phases.push(PhaseRecord {
                            name: name.clone(),
                            started_ms: event.elapsed_ms,
                            completed_ms: Some(event.elapsed_ms),
                        });
                    }
                }
            }
            EventKind::Progress => self.latest_count = Some(event.clone()),
            EventKind::SearchGeneration | EventKind::SearchStopped | EventKind::PolishStarted => {
                self.latest_search = Some(event.clone())
            }
            EventKind::StageStarted => self.latest_stage = event.stage.clone(),
            EventKind::FitIteration => {
                self.iterations_seen += 1;
                if self.iterations.len() == self.window {
                    self.iterations.pop_front();
                }
                self.iterations.push_back(event.clone());
            }
            EventKind::WarningSummary => self.warnings.push(event.clone()),
            EventKind::ArtifactWritten => {
                if let Some(path) = &event.path {
                    self.artifacts.push(path.clone());
                }
            }
            EventKind::RunCompleted | EventKind::RunPartial | EventKind::RunFailed => {
                self.outcome = Some(event.clone());
            }
        }
        self.last_event = Some(event);
    }

    /// The run's status as of the last event: running until a terminal event arrives.
    pub fn status(&self) -> Status {
        self.outcome
            .as_ref()
            .map(|event| event.status)
            .unwrap_or(Status::Running)
    }

    /// The phase that has started and not completed, if any.
    pub fn current_phase(&self) -> Option<&PhaseRecord> {
        self.phases.iter().rev().find(|p| p.completed_ms.is_none())
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.last_event.as_ref().map(|e| e.elapsed_ms).unwrap_or(0)
    }
}
