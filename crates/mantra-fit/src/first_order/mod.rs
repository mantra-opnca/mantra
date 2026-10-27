//! The `FirstOrderGaussianContinuous` objective and its Fisher-Rao recovery fitter (issue #305).

mod fit;
mod objective;
mod result;

pub use fit::fit_first_order_gaussian;
pub(crate) use objective::validate_population_objective;
pub use objective::{FisherRaoStepControl, FisherRaoTrustRegionPolicy, PopulationObjective};
pub use result::{
    FirstOrderBudget, FirstOrderFitResult, FirstOrderStop, FisherRaoIteration,
    FisherRaoMetricRecord, FisherRaoRefusal,
};
