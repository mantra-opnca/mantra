//! The group LASSO in `mantra-fit` (issue #318): the solver every group LASSO in the repository
//! runs ([`solver`]), and a penalized fit of the production population objective at one penalty
//! ([`fit_group_lasso`]). It is a library function with its own result type, not a catalog
//! optimizer: no reader of a marginal fit can be handed its result. `mantra-postre` runs the
//! same solver on its bank objectives and, through its exact backend, the whole LASSO path with
//! cross-validation on the production objective.

pub mod fit;
pub mod objective;
pub mod solver;

pub use fit::{
    fit_group_lasso, lasso_objective_name, GroupLassoGroup, GroupLassoGroupResult,
    GroupLassoRequest, GroupLassoResult,
};
pub use objective::{ProductionObjective, SubjectTerms};

pub use solver::{
    floored, newton_direction, norm, proximal_newton, GroupPenalty, ProximalFailure, ProximalFit,
    SmoothEvaluation, SmoothObjective,
};
