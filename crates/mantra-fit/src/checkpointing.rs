//! Where a long stochastic run writes its checkpoints (issue #304): runtime policy, never part of
//! an analysis request, installed as task context (`mantra_exec::with_context`) by whoever runs
//! the fit, so a driver reaches it on every worker without a parameter. A run with and without
//! it, interrupted or not, gives the same bits: each driver writes state it restores exactly
//! (`mantra_jobs::checkpoint::bits`), and every draw comes from a stream keyed by its iteration.

use std::sync::Arc;

use mantra_jobs::Checkpoint;
use mantra_types::{MantraError, Result};
use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::OptimizerKind;

/// Whether a fit by `optimizer` writes checkpoints: the stages whose iterates or transitions are
/// long enough to be worth resuming. Every other optimizer reads none, and a caller refuses a
/// checkpoint directory for it rather than ignore one.
pub fn writes_checkpoints(optimizer: OptimizerKind) -> bool {
    matches!(optimizer, OptimizerKind::ImportanceEm)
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
