//! The group LASSO in `mantra-fit` (issue #318): the solver every group LASSO in the repository
//! runs ([`solver`]), and a penalized fit of the production population objective at one penalty
//! ([`fit_group_lasso`], a library function with its own result type). The catalog optimizer
//! (issue #368, [`catalog`]) is the same fit as a `FitResult` that every reader of a marginal
//! fit refuses by name. `mantra-postre` runs the
//! same solver on its bank objectives and, through its exact backend, the whole LASSO path with
//! cross-validation on the production objective.

pub mod catalog;
pub mod fit;
pub mod objective;
pub mod solver;
pub(crate) mod structured;

pub use catalog::{
    penalized_refusal, refuse_penalized, refuse_penalized_record, GroupLassoComponents,
    GroupLassoGroupRecord, GroupLassoRecord, KKT_TOLERANCE,
};
pub use fit::{
    fit_group_lasso, lasso_objective_name, GroupLassoGroup, GroupLassoGroupResult,
    GroupLassoRequest, GroupLassoResult, GROUP_LASSO_REQUEST_SCHEMA,
};
pub use objective::{FollowedObjective, ProductionObjective, SubjectTerms};

pub use solver::{
    floored, newton_direction, norm, proximal_newton, proximal_newton_traced, GroupPenalty,
    ProximalFailure, ProximalFit, ProximalStop, SmoothEvaluation, SmoothObjective,
};
