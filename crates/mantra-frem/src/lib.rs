//! The FREM workflow (issue #212, `docs/frem.md`): construct a full random-effects model from a
//! supported population model and declared baseline covariates, and report what a fitted one
//! says about covariate subsets.
//!
//! Construction ([`construct`]) emits an ordinary model package with a `frem` section (the
//! joint block over the response effects and one Gaussian coordinate per covariate), a held
//! request where the request holds something, and a record of what it read from the data. The
//! package is fitted by `mantra fit` like any other; the joint objective is the engine's.
//! Reporting ([`report`]) reads a fit, and optionally its uncertainty report, and gives for each
//! requested covariate subset the conditional coefficients, the remaining variability and the
//! contrasts, with their uncertainty. Prediction ([`predict`]) conditions a subject's trajectory
//! and response predictions on its records up to a cutoff (prospective) or on all of them
//! (retrospective), with the random effects' Laplace posterior and the parameters' uncertainty.

pub mod coefficients;
pub mod construct;
pub mod construct_categorical;
pub mod predict;
pub mod report;
pub mod request;

pub use construct::{
    construct, FremConstruction, FremConstructionRecord, FremConstructionReport,
    FREM_CONSTRUCTION_RECORD_SCHEMA, FREM_CONSTRUCTION_REPORT_SCHEMA,
};
pub use predict::{
    predict, FremPredictedPoint, FremPredictionMode, FremPredictionReport, FremPredictionRequest,
    FremSubjectPrediction, FREM_PREDICTION_REPORT_SCHEMA, FREM_PREDICTION_REQUEST_SCHEMA,
};
pub use report::{
    report, report_with_draws, FremContrastDraw, FremContrastDraws, FremContrastDrawsHeader,
    FremContrastDrawsRecord, FremDrawQuantity, FremDrawQuantityKind, FremDrawScale,
    FremJointCovariance, FremReport, FremReportRequest, FREM_CONTRAST_DRAWS_FILENAME,
    FREM_CONTRAST_DRAWS_SCHEMA, FREM_REPORT_REQUEST_SCHEMA, FREM_REPORT_SCHEMA,
};
pub use request::{
    FremCategoricalRequest, FremConstructionRequest, FremCovariateRequest,
    DEFAULT_MINIMUM_CELL_SUBJECTS, FREM_CONSTRUCTION_REQUEST_SCHEMA,
};
