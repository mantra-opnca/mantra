//! Recorded kernel programs on a CUDA device (issues #425, #88).
//!
//! The engine records its kernels as straight programs of IEEE-754 operations
//! ([`mantra_model::lanes::recorded`]). [`emit`] writes one as source, with the engine's own
//! elementary functions beside it (`math.h`), and [`device`] compiles and runs it over many
//! points. The contract is the one compiled code has on the host: the interpreter's bits, or a
//! refusal by name. NVIDIA only; no other device is claimed.

pub mod device;
pub mod effects;
pub mod effects_device;
pub mod emit;
pub mod gradient;
pub mod gradient_device;
pub mod gradient_lanes;
mod nvrtc;
pub mod ode;
pub mod ode_lanes;
pub mod sweep;
pub mod value;
pub mod value_device;
