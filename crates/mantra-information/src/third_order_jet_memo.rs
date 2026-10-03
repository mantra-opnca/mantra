//! One third-order jet per subject, shared by the two consumers that need the same one at the same
//! point (issue #254).
//!
//! `rtr` with the `implicit-adjoint` backend needs, at every accepted point, the adjoint gradient
//! ([`crate::subject_laplace_implicit_adjoint_gradient_with_precomputed_cached`]) *and* the
//! matrix-free Hessian-vector operator
//! ([`crate::PopulationLaplaceHessianVectorOperator`]). Each used to solve its own
//! `Gradient`-graded third-order jet at the same conditional mode, so the width-112 solve, the
//! costliest per-subject step of the build, was paid twice. A [`ThirdOrderJetMemo`] handed to both
//! lets the second consumer reuse the first's jet.
//!
//! The memo is **scoped to one model point**: whoever creates it passes it only to calls made with
//! the same model, grading policy and solver policy, and drops it afterwards. It is not a cache
//! across points and holds no model identity of its own; the two guards below only catch a
//! mismatched subject state (the conditional mode differs) or a mismatched coordinate dimension
//! (an omega-cell-folded plan against an unfolded one), and then recompute rather than reuse.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use mantra_model::HigherOrderDual;
use mantra_types::{Result, SubjectId};

#[derive(Debug, Default)]
pub struct ThirdOrderJetMemo {
    entries: Mutex<BTreeMap<SubjectId, (Vec<f64>, Arc<HigherOrderDual>)>>,
}

impl ThirdOrderJetMemo {
    pub fn new() -> Self {
        Self::default()
    }

    /// The jet stored for `subject`, if it was computed at exactly this `eta_hat` (bitwise) and
    /// over `dimension` joint coordinates; otherwise `compute()`'s, which then replaces it.
    pub(crate) fn get_or_compute(
        &self,
        subject: &SubjectId,
        eta_hat: &[f64],
        dimension: usize,
        compute: impl FnOnce() -> Result<HigherOrderDual>,
    ) -> Result<Arc<HigherOrderDual>> {
        {
            let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((eta, jet)) = entries.get(subject) {
                if jet.d1.len() == dimension
                    && eta.len() == eta_hat.len()
                    && eta
                        .iter()
                        .zip(eta_hat)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                {
                    return Ok(Arc::clone(jet));
                }
            }
        }
        let jet = Arc::new(compute()?);
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(subject.clone(), (eta_hat.to_vec(), Arc::clone(&jet)));
        Ok(jet)
    }
}

/// `compute()`'s jet, through `memo` when one is given (and a plain, unshared `Arc` otherwise).
pub(crate) fn shared_third_order_jet(
    memo: Option<&ThirdOrderJetMemo>,
    subject: &SubjectId,
    eta_hat: &[f64],
    dimension: usize,
    compute: impl FnOnce() -> Result<HigherOrderDual>,
) -> Result<Arc<HigherOrderDual>> {
    match memo {
        Some(memo) => memo.get_or_compute(subject, eta_hat, dimension, compute),
        None => Ok(Arc::new(compute()?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::DualNumber;
    use std::cell::Cell;

    fn jet(dimension: usize, value: f64) -> HigherOrderDual {
        HigherOrderDual::constant(value, dimension)
    }

    /// The second consumer at the same point reuses the first's jet (one solve, not two); a
    /// different conditional mode, a different coordinate dimension or a different subject each
    /// recompute. Fails under: a memo that never hits (no saving), one that ignores `eta_hat`
    /// (a stale jet at a moved mode), or one that ignores the dimension (an omega-folded plan
    /// reading an unfolded jet).
    #[test]
    fn a_jet_is_reused_only_at_the_same_mode_dimension_and_subject() {
        let memo = ThirdOrderJetMemo::new();
        let solves = Cell::new(0);
        let get = |subject: &str, eta: &[f64], dimension: usize| {
            shared_third_order_jet(
                Some(&memo),
                &SubjectId(subject.into()),
                eta,
                dimension,
                || {
                    solves.set(solves.get() + 1);
                    Ok(jet(dimension, solves.get() as f64))
                },
            )
            .unwrap()
        };
        let first = get("s1", &[0.1, -0.2], 5);
        let second = get("s1", &[0.1, -0.2], 5);
        assert_eq!(solves.get(), 1, "same point: one solve");
        assert!(Arc::ptr_eq(&first, &second));

        get("s1", &[0.1, -0.2000000000000001], 5);
        assert_eq!(solves.get(), 2, "mode moved by one ulp");
        get("s1", &[0.1, -0.2000000000000001], 6);
        assert_eq!(solves.get(), 3, "different dimension");
        get("s2", &[0.1, -0.2000000000000001], 6);
        assert_eq!(solves.get(), 4, "different subject");

        // Without a memo every call solves.
        for _ in 0..2 {
            shared_third_order_jet(None, &SubjectId("s1".into()), &[0.0], 5, || {
                solves.set(solves.get() + 1);
                Ok(jet(5, 0.0))
            })
            .unwrap();
        }
        assert_eq!(solves.get(), 6);
    }
}
