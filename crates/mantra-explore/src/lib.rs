//! Parameter-space surface exploration (issue #65): slices, nuisance profiles and their
//! confidence-set summaries over a declared, named evaluand.
//!
//! Stage 1 delivers 1D/2D endpoint-inclusive tensor grids, `held_at_anchor` and `profiled`
//! nuisance treatments, and the observed-data `LaplaceContinuous` negative log likelihood as the
//! evaluand. Every point is evaluated through the compiled `ExecutableModelPlan` via the same
//! chart-coordinate field the uncertainty and geometry code use.

mod directional;
mod field;
mod local_sensitivity;
mod minimize;
mod morris;
mod projections;
mod radial;
mod report;
mod request;
mod run;
mod sensitivity;

pub use directional::*;
pub use local_sensitivity::*;
pub use mantra_engine::sobol::{ScrambledSobol, MAX_DIMENSIONS as MAX_SOBOL_DIMENSIONS};
pub use minimize::{least_squares, minimize, MinimizeResult, MinimizeSettings, StallReason};
pub use report::*;
pub use request::*;
pub use run::{
    chi_square_quantile, explore_surface, explore_surface_in_batches, explore_surface_with,
    point_table_ndjson, run_exploration, run_exploration_with, BlockMemo, Exploration,
    ExploreOptions, ObjectiveBatch, SurfaceBlocks, SurfaceContext,
};
