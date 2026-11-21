//! Evidence analyses built on fitted models (issue #237).
//!
//! [`mie_be`] is model-integrated-evidence bioequivalence: the analysis of one observed
//! two-treatment, two-period, two-sequence crossover from its prespecified fit and a qualified
//! uncertainty ensemble, to paired residual-free counterfactual metrics, the empirical interval
//! of their geometric mean ratio across parameter draws and the declared all-metrics decision.
//! `mantra-design`'s MIE design evaluator calls the same analysis on every simulated study.

pub mod mie_be;
