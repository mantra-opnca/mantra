//! The first-order Gaussian objectives (`FirstOrderGaussianContinuous`, issue #305;
//! `FirstOrderConditionalGaussianContinuous`, issue #222), their Fisher-Rao trust-region fitter
//! and the uncertainty of its fits.

mod fit;
mod objective;
mod result;
mod uncertainty;

pub use fit::fit_first_order_gaussian;
pub(crate) use objective::{validate_population_objective, validate_population_objective_for};
pub use objective::{
    FisherRaoStepControl, FisherRaoTrustRegionPolicy, PopulationObjective,
    PopulationObjectiveChoice,
};
pub use result::{
    FirstOrderBudget, FirstOrderConditionalMode, FirstOrderFitResult, FirstOrderStop,
    FisherRaoIteration, FisherRaoMetricRecord, FisherRaoRefusal,
};
pub use uncertainty::FirstOrderUncertainty;
