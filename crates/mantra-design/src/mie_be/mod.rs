//! MIE bioequivalence study-design evaluation (issue #237, `docs/mie-bioequivalence.md`): candidate
//! 2x2 crossover designs (subjects per sequence, sampling schedule) simulated under declared
//! truths, each study fitted by the frozen analysis model and analysed by `mantra-evidence`'s MIE
//! kernel under each declared uncertainty-provider arm, with the operating characteristics, the
//! declared gates and a selection among the evaluated candidates.

pub mod evaluate;
pub mod report;
pub mod request;
pub mod run;
pub mod study;

pub use evaluate::{
    replicate_seed, CheckpointFile, NoStore, OutcomeStore, StudyDirectory, StudyOutcome, StudySink,
    StudyStatus,
};
pub use report::{MieBeDesignReport, MIE_BE_DESIGN_REPORT_SCHEMA};
pub use request::{MieBeDesignRequest, UnqualifiedStudies, MIE_BE_DESIGN_REQUEST_SCHEMA};
pub use run::{evaluate_design, DesignRun};
pub use study::{materialize, simulate_study, STUDY_RUN};
