//! Unit tests of the population fitters, kept inside the crate so they can reach its internals.

mod accepted_point_stop;
mod block_evaluations;
mod common_subject_sums;
mod config_text;
mod coordinates;
mod diagnostics;
mod dispatch;
mod failed_commit;
mod fixed_point_retraction;
mod gradient_providers;
mod held;
mod intrinsic_fit;
mod metric;
mod omega_conditioning;
mod population_metric_field;
mod predictor;
mod q3_gradient_fd;
mod recovery;
mod resolution_stop;
mod stopping;
mod stopping_policy;
mod support;
mod trust_region;
mod trust_region_derivatives;
mod uncertainty_dofv_and_plan;
mod uncertainty_validation;
