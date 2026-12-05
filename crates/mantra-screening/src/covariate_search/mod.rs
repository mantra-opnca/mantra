//! Covariate structure search shared by every backend (`docs/covariate-search.md`): the candidate
//! dictionary, the missing-covariate rule, and (issue #318, #365) the search drivers over a
//! structure fitter. A backend is a recycled bank (`mantra-postre`) or exact fits.

pub mod axes;
pub mod conditional;
pub mod dictionary;
pub mod direct;
pub mod fitter;
pub mod missing;
pub mod request;
pub mod saem_backend;
pub mod scm_plus;
pub mod search;
pub mod statistics;
pub mod stepwise;
