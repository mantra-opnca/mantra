//! Where a long stochastic run writes its checkpoints (issue #304): runtime policy, never part of
//! an analysis request, installed as task context (`mantra_exec::with_context`) by whoever runs
//! the fit, so a driver reaches it on every worker without a parameter. A run with and without
//! it, interrupted or not, gives the same bits: each driver writes state it restores exactly
//! (`mantra_jobs::checkpoint::bits`), and every draw comes from a stream keyed by its iteration.

use std::sync::Arc;

use mantra_jobs::Checkpoint;
use mantra_types::{MantraError, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::OptimizerKind;

/// Whether a fit by `optimizer` writes checkpoints: the stages whose iterates or transitions are
/// long enough to be worth resuming. Every other optimizer reads none, and a caller refuses a
/// checkpoint directory for it rather than ignore one.
pub fn writes_checkpoints(optimizer: OptimizerKind) -> bool {
    matches!(
        optimizer,
        OptimizerKind::ImportanceEm | OptimizerKind::Nuts | OptimizerKind::MetropolisGibbs
    )
}

#[derive(Debug, Clone)]
pub struct Checkpointing {
    store: Checkpoint,
    every: usize,
}

impl Checkpointing {
    /// Checkpoints in `store`, a sampler writing one after every `every` transitions.
    pub fn new(store: Checkpoint, every: usize) -> Result<Self> {
        if every == 0 {
            return Err(MantraError::Validation(
                "a checkpoint interval is at least one transition".into(),
            ));
        }
        Ok(Self { store, every })
    }

    /// The checkpointing installed for the calling task, if any.
    pub fn current() -> Option<Arc<Self>> {
        mantra_exec::context::<Self>()
    }

    /// Runs `work` with these checkpoints installed.
    pub fn install<R>(self, work: impl FnOnce() -> R) -> R {
        mantra_exec::with_context(Arc::new(self), work)
    }

    /// These checkpoints in a subdirectory of their own for `scope` (a pipeline stage's id),
    /// named by the scope's characters and the start of its SHA-256, so two scopes never share
    /// one.
    pub fn scoped(&self, scope: &str) -> Result<Self> {
        use sha2::Digest;
        let readable: String = scope
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let digest = sha2::Sha256::digest(scope.as_bytes());
        let tag: String = digest[..4].iter().map(|b| format!("{b:02x}")).collect();
        let store = Checkpoint::new(self.store.dir(), &format!("{readable}-{tag}"))
            .map_err(|error| MantraError::Io(format!("checkpoint scope {scope}: {error}")))?;
        Ok(Self {
            store,
            every: self.every,
        })
    }

    pub fn store(&self) -> &Checkpoint {
        &self.store
    }

    pub fn every(&self) -> usize {
        self.every
    }

    pub(crate) fn load<T: DeserializeOwned>(&self, name: &str) -> Result<Option<T>> {
        self.store
            .load(name)
            .map_err(|error| MantraError::Io(format!("checkpoint {name}: {error}")))
    }

    pub(crate) fn write<T: Serialize>(&self, name: &str, value: &T) -> Result<()> {
        self.store
            .store(name, value)
            .map_err(|error| MantraError::Io(format!("checkpoint {name}: {error}")))
    }
}

/// One checkpoint of a chain, as written: the draws from `first_iteration` on and the state after
/// the last of them.
#[derive(Serialize)]
struct SegmentOut<'s, D, S> {
    first_iteration: usize,
    draws: Vec<D>,
    state: &'s S,
}

/// [`SegmentOut`] as read back.
#[derive(Deserialize)]
struct SegmentIn<D, S> {
    first_iteration: usize,
    draws: Vec<D>,
    state: S,
}

/// A sampler chain's checkpoints (`nuts`, `gibbs`): numbered segments under `prefix`, each the
/// draws since the last one and the chain's state after them, written every
/// [`Checkpointing::every`] draws and at the last. A run resumes after the last of the unbroken
/// run of segments it finds, so a crash between two writes loses only the draws since the last.
/// Without checkpoints installed nothing is read or written.
pub(crate) struct Segments {
    checkpointing: Option<Arc<Checkpointing>>,
    prefix: String,
    /// The next segment's number and its first draw.
    next: usize,
    start: usize,
}

impl Segments {
    fn name(&self, segment: usize) -> String {
        format!("{}/segment-{segment}", self.prefix)
    }

    /// The segments under `prefix` of a chain of `total` draws: their draws in order, the state
    /// after the last, and the writer that continues them.
    pub(crate) fn resume<D: DeserializeOwned, S: DeserializeOwned>(
        prefix: &str,
        total: usize,
    ) -> Result<(Self, Vec<D>, Option<S>)> {
        let mut segments = Self {
            checkpointing: Checkpointing::current(),
            prefix: prefix.to_string(),
            next: 0,
            start: 0,
        };
        let mut draws = Vec::new();
        let mut state = None;
        if let Some(checkpointing) = segments.checkpointing.clone() {
            while let Some(segment) =
                checkpointing.load::<SegmentIn<D, S>>(&segments.name(segments.next))?
            {
                let end = segment.first_iteration + segment.draws.len();
                if segment.first_iteration != draws.len() || end > total {
                    return Err(MantraError::Validation(format!(
                        "checkpoint {}: it holds draws {} to {end}, where the chain has {} of \
                         {total}",
                        segments.name(segments.next),
                        segment.first_iteration,
                        draws.len()
                    )));
                }
                draws.extend(segment.draws);
                state = Some(segment.state);
                segments.next += 1;
            }
        }
        segments.start = draws.len();
        Ok((segments, draws, state))
    }

    /// After draw `done - 1`: writes the segment of draws `start..done` with the state `state`
    /// where one is due.
    pub(crate) fn after<D: Serialize, S: Serialize>(
        &mut self,
        done: usize,
        total: usize,
        draws: impl FnOnce(std::ops::Range<usize>) -> Vec<D>,
        state: impl FnOnce() -> S,
    ) -> Result<()> {
        let Some(checkpointing) = &self.checkpointing else {
            return Ok(());
        };
        if !done.is_multiple_of(checkpointing.every()) && done != total {
            return Ok(());
        }
        let state = state();
        checkpointing.write(
            &self.name(self.next),
            &SegmentOut {
                first_iteration: self.start,
                draws: draws(self.start..done),
                state: &state,
            },
        )?;
        self.next += 1;
        self.start = done;
        Ok(())
    }
}
