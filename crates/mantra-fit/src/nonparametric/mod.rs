//! NPAG (issue #304, `docs/extended-inference.md` section 6, `docs/nonparametric.md`):
//! nonparametric maximum likelihood of a discrete mixing distribution of the random effects, on
//! support points in the plan's random-effect coordinates. The fixed-grid weights by Burke's
//! primal-dual interior point ([`interior_point`]), the support by Yamada et al.'s adaptive grid
//! ([`grid`]), and the stage around them ([`fit`]).

pub mod fit;
pub mod grid;
pub mod interior_point;
pub mod occasions;
pub mod policy;
pub mod predictive;
pub mod result;

pub use fit::fit_support_distribution;
pub use occasions::OccasionIntegralReport;
pub use policy::{
    BootstrapMode, BootstrapRules, SharedParameterRules, SupportDistributionPolicy,
    DISCRETE_MIXING_OBJECTIVE,
};
pub use predictive::{
    support_predictive, SupportPredictiveReport, SupportPredictiveSource,
    SUPPORT_PREDICTIVE_REPORT_SCHEMA,
};
pub use result::{SupportDistributionResult, SUPPORT_DISTRIBUTION_SCHEMA};
