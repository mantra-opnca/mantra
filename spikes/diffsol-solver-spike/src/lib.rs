//! Ephemeral spike crate for issue #4 (diffsol vs. pharmsol time-box).
//! See `validation/solver-spike/README.md` in the main repo for the
//! decision this crate's output feeds. Not depended on by any production
//! MANTRA crate; deliberately outside the root Cargo workspace.

pub mod adjoint_demo;
pub mod diffsol_adapter;
pub mod fixtures;
pub mod matrix;
pub mod real;
