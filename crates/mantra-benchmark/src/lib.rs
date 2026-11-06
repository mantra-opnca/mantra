//! `mantra benchmark-fit` (issue #86): a short strong-scaling probe of a declared population fit.
//!
//! The benchmark times each *attempted outer optimizer iteration* of the production fit, at each
//! requested thread count, on the caller's bound data or on one frozen synthetic cohort. The
//! number is a first-iteration planning estimate on this machine, never a prediction of
//! convergence or of total fit time.

pub mod preflight;
pub mod prepare;
pub mod refusal;
pub mod report;
pub mod request;
pub mod run;
pub mod summary;
pub mod synthetic;
pub mod table;
pub mod timer;

pub use prepare::{prepare_synthetic, SyntheticPrepared, SyntheticRefusal, SyntheticSource};
pub use refusal::Refusal;
pub use report::*;
pub use request::*;
pub use run::{objective_name, refused_report, run, schedule, Prepared};
pub use table::render_table;
