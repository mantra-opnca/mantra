//! What a mark stands for. One table, read by every renderer, so a record state looks the same
//! in the terminal, in an SVG and in a PNG.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What a series or layer stands for. A renderer maps the role to one glyph everywhere: `↑`
/// dose, `○` observed, `△` censored, `✕` excluded, `□` missing, `◇` aggregate.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SeriesRole {
    Observed,
    /// An individual prediction (at the subject's conditional mode).
    Predicted,
    /// A population prediction (random effects at their prior mean).
    PopulationPredicted,
    Censored,
    Excluded,
    Missing,
    Aggregate,
    Dose,
    Reset,
    /// A series event or covariate value: no state action.
    Event,
    /// A measurement of a covariate process (issue #212), observed or a named missing one.
    CovariateMeasurement,
    Iteration,
    /// An iteration whose step was rejected.
    RejectedIteration,
    Eigenvalue,
    /// A subject whose evaluation failed: in the denominator, with no value.
    Failed,
    /// A parameter estimate (a comparison's candidate beside its reference).
    Estimate,
    /// A simulated observation or trajectory (a replicate of the design).
    Simulated,
    /// A statistic of the observed records (a VPC's observed quantile in a bin).
    ObservedStatistic,
    /// A statistic of simulated replicates (a VPC's simulated quantile, its interval).
    SimulatedStatistic,
    /// A reference mark: a zero, identity or declared line, never data.
    Reference,
    /// A distribution summary (a histogram, density, box or violin).
    Distribution,
    Other,
}

impl SeriesRole {
    pub const ALL: [SeriesRole; 22] = [
        Self::Observed,
        Self::Predicted,
        Self::PopulationPredicted,
        Self::Censored,
        Self::Excluded,
        Self::Missing,
        Self::Aggregate,
        Self::Dose,
        Self::Reset,
        Self::Event,
        Self::CovariateMeasurement,
        Self::Iteration,
        Self::RejectedIteration,
        Self::Eigenvalue,
        Self::Failed,
        Self::Estimate,
        Self::Simulated,
        Self::ObservedStatistic,
        Self::SimulatedStatistic,
        Self::Reference,
        Self::Distribution,
        Self::Other,
    ];

    /// The glyph every renderer uses for the role.
    pub fn glyph(self) -> &'static str {
        match self {
            Self::Observed => "○",
            Self::Predicted => "─",
            Self::PopulationPredicted => "┄",
            Self::Censored => "△",
            Self::Excluded => "✕",
            Self::Missing => "□",
            Self::Aggregate => "◇",
            Self::Dose => "↑",
            Self::Reset => "↺",
            Self::Event => "·",
            Self::CovariateMeasurement => "◎",
            Self::Iteration => "•",
            Self::RejectedIteration => "✕",
            Self::Eigenvalue => "•",
            Self::Failed => "✕",
            Self::Estimate => "◆",
            Self::Simulated => "∙",
            Self::ObservedStatistic => "●",
            Self::SimulatedStatistic => "┈",
            Self::Reference => "┊",
            Self::Distribution => "▒",
            Self::Other => "•",
        }
    }

    /// The ASCII fallback for a terminal without the glyph.
    pub fn ascii(self) -> &'static str {
        match self {
            Self::Observed => "o",
            Self::Predicted => "-",
            Self::PopulationPredicted => "~",
            Self::Censored => "^",
            Self::Excluded => "x",
            Self::Missing => "#",
            Self::Aggregate => "<>",
            Self::Dose => "|",
            Self::Reset => "@",
            Self::Event => ".",
            Self::CovariateMeasurement => "%",
            Self::Iteration => "*",
            Self::RejectedIteration => "x",
            Self::Eigenvalue => "*",
            Self::Failed => "x",
            Self::Estimate => "#",
            Self::Simulated => ",",
            Self::ObservedStatistic => "O",
            Self::SimulatedStatistic => ":",
            Self::Reference => "!",
            Self::Distribution => "=",
            Self::Other => "*",
        }
    }

    /// The word a legend prints beside the glyph.
    pub fn word(self) -> &'static str {
        match self {
            Self::Observed => "observed",
            Self::Predicted => "individual prediction",
            Self::PopulationPredicted => "population prediction",
            Self::Censored => "censored",
            Self::Excluded => "excluded",
            Self::Missing => "missing",
            Self::Aggregate => "aggregate",
            Self::Dose => "dose",
            Self::Reset => "reset",
            Self::Event => "event",
            Self::CovariateMeasurement => "covariate measurement",
            Self::Iteration => "iteration",
            Self::RejectedIteration => "rejected step",
            Self::Eigenvalue => "eigenvalue",
            Self::Failed => "failed",
            Self::Estimate => "estimate",
            Self::Simulated => "simulated",
            Self::ObservedStatistic => "observed statistic",
            Self::SimulatedStatistic => "simulated statistic",
            Self::Reference => "reference",
            Self::Distribution => "distribution",
            Self::Other => "other",
        }
    }

    /// Whether the role is drawn as a connected line rather than as marks: predictions,
    /// iteration traces, simulated statistics and references.
    pub fn is_line(self) -> bool {
        matches!(
            self,
            Self::Predicted
                | Self::PopulationPredicted
                | Self::Iteration
                | Self::SimulatedStatistic
                | Self::Reference
        )
    }
}
