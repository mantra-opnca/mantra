//! The shared EM substrate (issue #307, `docs/iterative-two-stage.md`): the sufficient statistics
//! every E-step provider fills, the closed-form M-step (Omega in its factor, mu-referenced
//! population parameters by GLS) and the declared surrogate the remaining parameters maximize.
//! The iterative two-stage stage is the first provider; SAEM (#54) and importance-sampling EM
//! (#304) add their own providers and call this M-step unchanged.

pub mod held_cell;
pub mod m_step;
pub mod statistics;
pub mod surrogate;

pub use m_step::{closed_form_m_step, ClosedFormUpdate, MuDesign, PopulationMove};
pub use statistics::{
    BlockStatistics, LatentPoint, SubjectLatentSet, SubjectUpdateFailure, SufficientStatistics,
};
pub use surrogate::{
    ConditionalSurrogate, SurrogateCoordinate, SurrogatePoint, SurrogateValue,
    CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE,
};
