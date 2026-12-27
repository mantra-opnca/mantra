//! Boundary reduction of a population predictive law (issue #446, research,
//! `docs/nlme-model-reduction.md`), phase 1: the manifold is the `FirstOrderGaussianContinuous`
//! law of a new subject's records on declared design templates, its metric the `Full` Fisher
//! information of that law (`mantra_information::first_order_fisher_rao_information`), and the
//! tracer, its rules and its outcomes are #445's ([`super::trace`]).
//!
//! `trace_population` follows both branches of the weakest resolved direction; `reduce_population`
//! compiles a declared limit into a child package and calibrates it by the forward
//! Kullback-Leibler divergence between the two laws on the discovery templates; and
//! `gate_population` reads the frozen child on held-out templates. Every statement is about the
//! first-order law: a direction it does not see can carry real variation of the marginal law of
//! the nonlinear model, which this module does not integrate and does not claim. There is no
//! geodesic of the marginal law (the issue's phase 2).

mod child;
mod law;
mod request;
mod trace;

pub use child::{
    gate_population, reduce_population, ContextGate, LawApproach, LawApproachPoint,
    PopulationCandidate, PopulationGateReport, PopulationReduction, Projection, TemplateGate,
};
pub use law::{population_laws, TemplateLaw};
pub use request::{
    ComparatorSettings, EffectMerge, FieldSettings, GateContext, PopulationGates, PopulationLimit,
    PopulationReductionRequest, ProjectionSettings, TemplateWeight,
};
pub use trace::{
    trace_population, Comparator, ComparatorDirection, Movement, MovementDirection,
    PopulationBranch, PopulationCoordinate, PopulationTrace, TemplateAccount,
};
