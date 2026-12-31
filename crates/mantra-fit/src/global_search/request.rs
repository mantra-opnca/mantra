//! The request a population search runs from (issue #306): an analysis request, never model
//! grammar and never runtime policy. Every scientific choice is declared; nothing here has a
//! default a caller could rely on without writing it down. The thread count is runtime policy and
//! is not part of it, so it never enters the request's hash.

use std::collections::BTreeSet;

pub use mantra_model::chart_coordinate::{CoordinateRange, CoordinateTarget, ScaledValue};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::OptimizerKind;

/// The schema version a request declares.
pub const GLOBAL_SEARCH_REQUEST_SCHEMA: &str = "mantra.global-search-request/v1alpha2";
/// The version that named coordinates by label. It is read, so that a recorded result opens; its
/// labels are refused where they are resolved, with the typed form to write.
pub const GLOBAL_SEARCH_REQUEST_SCHEMA_V1ALPHA1: &str = "mantra.global-search-request/v1alpha1";

/// A population search over the chart coordinates of a population model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GlobalSearchRequest {
    pub schema_version: String,
    /// The search algorithm and its operators. Must agree with the optimizer the fit names.
    pub algorithm: SearchAlgorithm,
    /// The searched coordinates, each with its box. Every coordinate the
    /// model has and this list does not name is held at the package's value.
    pub coordinates: Vec<CoordinateBox>,
    /// What a coordinate the search does not name is held at.
    pub held: HeldCoordinates,
    /// What happens to a sampled point outside the box.
    pub box_policy: BoxPolicy,
    pub budget: SearchBudget,
    /// The seed every stream of the search is keyed by.
    pub seed: u64,
    /// The stop tests of `gage` and `cma-es`, required there. `multistart` has none: it ends when
    /// every start is scored, and a request for it that declares stops is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stops: Option<SearchStops>,
    /// How the archive is clustered into basins. Without it the report has no basin inventory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inventory: Option<InventorySpec>,
    /// Local fits from the inventory's basin representatives. Without it the search is the fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polish: Option<PolishSpec>,
}

/// The basin inventory: candidates near the best, clustered by distance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InventorySpec {
    /// The single-linkage radius of a basin, in chart units.
    pub cluster_radius: f64,
    /// Only the best `value_quantile` fraction of the finite candidates is clustered
    /// (`0 < q <= 1`).
    pub value_quantile: f64,
}

/// The search algorithms, on equal footing (none is a default).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SearchAlgorithm {
    /// A real-coded genetic algorithm with population-management ("genetic engineering")
    /// operators.
    Gage(GageSpec),
    /// The covariance matrix adaptation evolution strategy (Hansen 2016), with optional IPOP
    /// restarts and injection of external solutions (Hansen 2011).
    CmaEs(CmaEsSpec),
    /// Local fits from scrambled Sobol' points in the box (and the package start, if declared),
    /// run as the request's polish.
    Multistart(MultistartSpec),
    /// Enhanced scatter search (Egea, Martí and Banga 2010; issue #418), experimental: a
    /// reference set recombined in biased hyper-rectangles, with local fits inside the search.
    Ess(EssSpec),
}

/// Enhanced scatter search (issue #418), as pyscat 0.1.0 runs it (`ess.rs` states the departures).
/// Every value is declared; pyscat's defaults are named beside each field for orientation only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EssSpec {
    /// The reference set's size `b` (at least 3); an iteration scores `b (b - 1)` children.
    pub refset_size: usize,
    /// Scrambled Sobol' points scored to build the reference set (pyscat: `10 n`).
    pub diverse_points: usize,
    pub include_package_start: bool,
    /// Whether an improving child is followed beyond its parent (Egea et al. 2009).
    pub go_beyond: bool,
    /// A member not improved for more than this many iterations is replaced by a random point
    /// (pyscat: 20).
    pub stagnation: usize,
    /// A member within this fraction of the box's width of a better one, in every coordinate, is
    /// replaced by a random point (`0 < proximity < 1`).
    pub proximity: f64,
    /// Local fits inside the search; without it the search runs none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local: Option<EssLocalSpec>,
    /// More workers that search beside this one and exchange solutions with it (issue #453);
    /// without it the search is a single eSS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooperation: Option<EssCooperation>,
}

/// Cooperative scatter search (issue #453, experimental; `cooperative.rs` states the rules and the
/// departures from Penas et al. 2017). The enclosing [`EssSpec`] is worker 0. Every worker is a
/// whole eSS with its own streams, and `local.max_fits` holds for each of them; the evaluation
/// budget is shared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EssCooperation {
    /// Workers 1, 2, ...: no two workers of the search may have the same settings. The package
    /// start, where declared, is worker 0's alone.
    pub other_workers: Vec<EssWorkerSpec>,
    /// Workers exchange each time every one of them has completed this many more iterations: a
    /// count, never a clock.
    pub exchange_every: usize,
    /// How far below the best known solution a worker's best must lie, in the objective's own
    /// units, to be given to the others. Halved after an exchange whose lower offers all fell
    /// short of it.
    pub threshold: f64,
    /// The stagnation count of the one member received solutions enter by; at least
    /// `stagnation`.
    pub cooperative_stagnation: usize,
    /// A worker that received solutions and scored more than this many candidates since its last
    /// accepted offer takes the highest-scoring worker's settings. Without it no worker's settings
    /// change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapt_after_evaluations: Option<usize>,
}

/// What a worker of a cooperative search declares for itself; the rest is worker 0's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EssWorkerSpec {
    pub refset_size: usize,
    pub diverse_points: usize,
    /// `local.every` of this worker: declared where the search has local fits, and only there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_every: Option<usize>,
    /// `local.balance` of this worker: declared where the search has local fits, and only there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance: Option<f64>,
}

impl EssCooperation {
    /// Every worker's own eSS, worker 0 first.
    pub fn worker_specs(&self, base: &EssSpec) -> Vec<EssSpec> {
        let first = EssSpec {
            cooperation: None,
            ..base.clone()
        };
        let others = self.other_workers.iter().map(|worker| {
            let mut spec = EssSpec {
                diverse_points: worker.diverse_points,
                include_package_start: false,
                ..first.clone()
            };
            spec.take_settings(worker);
            spec
        });
        std::iter::once(first.clone()).chain(others).collect()
    }
}

/// When and how eSS fits locally.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EssLocalSpec {
    /// The local optimizer (never a population search).
    pub optimizer: OptimizerKind,
    /// The iteration of the first local fit, from the best point so far (pyscat: 1).
    pub first_after: usize,
    /// Iterations at least between later local fits, from the best children (pyscat: 10).
    pub every: usize,
    /// Quality against diversity in choosing a local start: 0 by value only, 1 by distance to
    /// earlier local solutions only (pyscat: 0.5).
    pub balance: f64,
    /// Local fits at most over the search.
    pub max_fits: usize,
    /// Each local fit's iteration limit.
    pub max_iterations: usize,
}

/// Multistart's starts: `starts` scrambled Sobol' points in the box, keyed by the request's
/// seed, and the package's own point where `include_package_start`. Each start is scored once
/// cold by the fit's objective; the polish fits from the best `polish.representatives` of them by
/// that score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultistartSpec {
    pub starts: usize,
    pub include_package_start: bool,
    /// Two converged fits whose objectives agree within the polish's tolerance and whose points
    /// lie within this distance, in chart units, are one optimum reached twice; farther apart,
    /// alternative optima, never merged.
    pub same_optimum_radius: f64,
}

impl MultistartSpec {
    /// The number of starts scored: the Sobol' points and the package start.
    pub fn total_starts(&self) -> usize {
        self.starts + usize::from(self.include_package_start)
    }
}

impl SearchAlgorithm {
    /// The optimizer this algorithm is run as.
    pub fn optimizer(&self) -> OptimizerKind {
        match self {
            Self::Gage(_) => OptimizerKind::Gage,
            Self::CmaEs(_) => OptimizerKind::CmaEs,
            Self::Multistart(_) => OptimizerKind::Multistart,
            Self::Ess(_) => OptimizerKind::Ess,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Gage(_) => "gage",
            Self::CmaEs(_) => "cma_es",
            Self::Multistart(_) => "multistart",
            Self::Ess(_) => "ess",
        }
    }
}

/// One searched coordinate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateBox {
    /// The declared parameter or random effect the coordinate moves.
    #[serde(alias = "label")]
    pub target: CoordinateTarget,
    /// The box, on the scale it states. A search needs both sides.
    pub range: CoordinateRange,
    /// The unit this coordinate is searched in, for a coordinate with no unit of its own (the
    /// identity chart of a `real`-domain fixed effect), which is refused without one. Refused on
    /// a coordinate whose chart already has a unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HeldCoordinates {
    /// The package's own values.
    PackageValues,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BoxPolicy {
    /// Mirror each coordinate into its box.
    Reflect,
    /// Redraw a point outside the box, at most `max_redraws` times; a point still outside is a
    /// failed candidate (`outside_box_after_redraws`) and is not evaluated.
    Resample { max_redraws: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchBudget {
    /// Candidate evaluations over the whole run, restarts and pilot runs included; never renewed.
    /// Wall time is recorded, never a stop, so that a result never depends on the machine.
    pub evaluations: usize,
}

/// The stop tests. None of them is a stationarity test.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchStops {
    /// `sigma_collapsed`: the search's step (CMA-ES: `sigma` times the root of the largest
    /// eigenvalue of `C`; gage: the largest standard deviation of a coordinate over the parent
    /// pool's distinct points) is below this, in chart units.
    pub sigma_tolerance: f64,
    /// `objective_flat`: over the last `flat_window` generations of a run, the generation's best
    /// values spread by at most `flat_resolution`, in objective units.
    pub flat_window: usize,
    pub flat_resolution: f64,
    /// `insufficient_finite_candidates`: this many generations in a row whose update was refused
    /// end the run.
    pub max_consecutive_refusals: usize,
}

/// Fresh local fits from the search's basin representatives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PolishSpec {
    /// The local optimizer of every polish fit; a population search is refused.
    pub optimizer: OptimizerKind,
    /// How many basin representatives are polished, best first.
    pub representatives: usize,
    /// Converged polished fits in different basins whose objectives agree within this are
    /// reported as alternative optima, never merged.
    pub alternative_optimum_tolerance: f64,
}

/// A caller-declared point in the searched coordinates, with where it came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeedPoint {
    pub provenance: SeedProvenance,
    /// One value per searched coordinate, each with the scale it is on. A seed outside the box is
    /// refused, never clipped.
    pub values: Vec<SeedValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeedValue {
    #[serde(alias = "label")]
    pub target: CoordinateTarget,
    pub value: ScaledValue,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SeedProvenance {
    /// A literal point with a label.
    Literal { label: String },
    /// A project attempt's fitted estimates, resolved into `values` before the fit (the project
    /// layer does it; the hash is that of the attempt's estimates).
    Attempt { attempt: String, sha256: String },
}

impl SeedProvenance {
    pub fn label(&self) -> String {
        match self {
            Self::Literal { label } => label.clone(),
            Self::Attempt { attempt, .. } => format!("attempt {attempt}"),
        }
    }
}

/// A seed injected at declared generations with a declared multiplicity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeedInjection {
    pub seed: SeedPoint,
    /// Zero-based generations of the first run the seed enters (`0` is the initial population).
    pub generations: Vec<usize>,
    pub copies: usize,
}

// --- gage -------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GageSpec {
    /// Candidates per generation, every immigrant, reinsertion, seed and centroid included.
    pub population: usize,
    /// The elite set is the best `ceil(elite_fraction * population)` finite candidates.
    pub elite_fraction: f64,
    /// The parent pool is culled uniformly to at most this many.
    pub max_parents: usize,
    /// The best-ever archive keeps this many distinct finite candidates.
    pub archive_size: usize,
    pub initial_population: InitialPopulation,
    /// Whether the package's own point is one of the initial candidates.
    pub include_package_start: bool,
    pub crossover: Crossover,
    pub mutation: Mutation,
    pub engineering: Engineering,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InitialPopulation {
    /// Independent uniform draws in the box.
    Uniform,
    /// The scrambled Sobol' sequence keyed by the run's seed, in the box.
    Sobol,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Crossover {
    /// Each gene from the first parent with probability `split`, independently, else from the
    /// second (uniform crossover).
    Uniform { split: f64 },
    /// The owner's prototype (`BreedVects`): each gene draws a uniform, and the genes whose
    /// uniform is at or below the `split` quantile (R's type 7) of the child's uniforms come from
    /// the first parent, the rest from the second: a random subset of a fixed share, not an
    /// independent draw per gene (a child of one gene is its first parent's).
    FixedFraction { split: f64 },
}

impl Crossover {
    pub fn split(&self) -> f64 {
        match self {
            Self::Uniform { split } | Self::FixedFraction { split } => *split,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Mutation {
    /// Each gene, with probability `per_gene_probability`, redrawn uniformly in its box.
    RandomReset { per_gene_probability: f64 },
}

/// The population-management operators, each optional and declared, each charged to the
/// generation's size and counted.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Engineering {
    /// Fitness-diversity weighted parent selection (diversity-preserving selection).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diversity_selection: Option<DiversitySelection>,
    /// Random immigrants (Grefenstette 1992).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random_immigrants: Option<RandomImmigrants>,
    /// Elitist archive reinsertion, periodic and on regression.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_reinsertion: Option<ArchiveReinsertion>,
    /// Seeded (informed) injection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seeded_injection: Vec<SeedInjection>,
    /// Fitness-weighted centroid injection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centroid_injection: Option<CentroidInjection>,
    /// Diversity-triggered hypermutation: duplicates among the parents raise the mutation rate
    /// to `1 - (1 - p)^(1 + d)`.
    #[serde(default)]
    pub hypermutation_on_duplicates: bool,
    /// Spread-adaptive per-coordinate mutation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread_adaptive_mutation: Option<SpreadAdaptiveMutation>,
    /// Pilot-run (estimation-of-distribution) initialization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pilot_runs: Option<PilotRuns>,
    /// Proven scale profiling (issue #306, stage 6): every sampled candidate's value of a
    /// coordinate the compiler proves a pure output scale of one endpoint is replaced by its
    /// closed-form `eta = 0` pooled profile before the candidate is scored. A research option:
    /// refused by name where the separation is not proven.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_profile: Option<ScaleProfileSpec>,
}

/// The coordinate proven scale profiling replaces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScaleProfileSpec {
    /// A searched positive fixed parameter.
    #[serde(alias = "coordinate")]
    pub target: CoordinateTarget,
    pub rule: ScaleProfileRule,
}

/// How the scale is profiled at `eta = 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScaleProfileRule {
    /// The maximizer of the endpoint's pooled likelihood (closed form for additive, proportional
    /// and log-normal error).
    LikelihoodProfile,
    /// The prototype's `vadj`: the median ratio of observation to prediction.
    MedianRatio,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiversitySelection {
    pub rule: DiversityRule,
    /// How many candidates are drawn, without replacement, from the finite candidates outside
    /// the elite set.
    pub sample: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DiversityRule {
    /// The prototype's rule: `exp(-(f - mean f) / (temperature sd f)) * Phi(mean_j |z_j|)`.
    PrototypeProduct { temperature: f64 },
    /// Fitness sharing (Goldberg & Richardson 1987): `exp(-(f - mean f) / (temperature sd f))`
    /// divided by the niche count `sum_j sh(d_ij)`, `sh(d) = 1 - (d / niche_radius)^alpha` within
    /// the radius (chart units), zero beyond it.
    Sharing {
        temperature: f64,
        niche_radius: f64,
        alpha: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RandomImmigrants {
    pub per_generation: usize,
    pub source: ImmigrantSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ImmigrantSource {
    Uniform,
    /// The next points of the scrambled Sobol' sequence keyed by the run's seed.
    Sobol,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchiveReinsertion {
    pub copies: usize,
    /// Periodic trigger: into every generation whose index is a multiple of this (`0` for none).
    pub every_generations: usize,
    /// Regression trigger: whenever a generation's best is worse than the archive's best.
    pub on_regression: bool,
    pub source: ArchiveSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArchiveSource {
    /// `copies` copies of the best-ever candidate.
    BestEver,
    /// The archive's best `copies` members, one each.
    ArchiveTop,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CentroidInjection {
    pub per_generation: usize,
    /// Temperatures `T`, in objective units, drawn log-uniformly from this range.
    pub temperature_range: [f64; 2],
}

/// The prototype's `stadj` (spread-adaptive per-coordinate mutation). Once a declared share of
/// the budget is spent, each coordinate's variance over the run's distinct finite candidates
/// since its first generation is taken in chart units and standardized across the coordinates;
/// a coordinate whose upper-tail probability `Prob = 1 - Phi(z)` is below one half is selected
/// with multiplier `multiplier / Prob`, and stays selected, with its latest multiplier, for the
/// rest of the run. A selected coordinate of every offspring gets a second mutation pass at
/// `1 - (1 - p)^multiplier`, `p` the generation's mutation rate. A coordinate whose good fits
/// span a wide range is the one the prototype found most likely to hold a local minimum.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpreadAdaptiveMutation {
    /// The rule applies once this fraction of the evaluation budget is spent (`stchk`).
    pub after_budget_fraction: f64,
    /// The multiplier's numerator (`stmut`).
    pub multiplier: f64,
}

/// The prototype's `bootboost`: short core-GA runs (no population-management operator) whose
/// winners define the initial population, `N(mean, sd)` per coordinate plus the winners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PilotRuns {
    pub runs: usize,
    /// Candidates per generation of a pilot run (the prototype's 100).
    pub population: usize,
    /// Generations of a pilot run (the prototype's 10); `runs * population * generations`
    /// evaluations are charged to the budget.
    pub generations: usize,
}

// --- cma-es -----------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CmaEsSpec {
    /// `lambda` of the first run; `None` is the tutorial's `4 + floor(3 ln n)`, echoed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<usize>,
    /// The initial step `sigma`, in chart units.
    pub initial_step: f64,
    pub initial_mean: InitialMean,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constants: Option<CmaConstantOverrides>,
    pub restarts: Restarts,
    #[serde(default, skip_serializing_if = "CmaInjection::is_empty")]
    pub injection: CmaInjection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InitialMean {
    /// Drawn uniformly in the box from the run's keyed stream (every restart draws its own).
    BoxDraw,
    /// The package's own point (the first run only; a restart draws in the box).
    PackageStart,
}

/// Overrides of the tutorial's constants: an explicit, recorded request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CmaConstantOverrides {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_sigma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d_sigma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_mu: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Restarts {
    None,
    /// IPOP (Auger & Hansen 2005): on a run's stop test, restart with `lambda <- 2 lambda` from a
    /// mean drawn in the box, at most `max_restarts` times.
    Ipop {
        max_restarts: usize,
    },
}

/// External solutions injected into a CMA-ES generation, each replacing a sampled candidate and
/// entering the update with its step renormalized (Hansen 2011).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CmaInjection {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_reinsertion: Option<CmaArchiveReinsertion>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seeded: Vec<SeedInjection>,
    /// The current mean evaluated as a candidate of every generation.
    #[serde(default)]
    pub mean: bool,
}

impl CmaInjection {
    pub fn is_empty(&self) -> bool {
        self.archive_reinsertion.is_none() && self.seeded.is_empty() && !self.mean
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CmaArchiveReinsertion {
    /// Periodic trigger: into every generation whose index (within the run) is a multiple of
    /// this (`0` for none).
    pub every_generations: usize,
    /// Regression trigger: whenever the previous generation's best is worse than the best-ever.
    pub on_regression: bool,
}

fn finite_positive(value: f64, what: &str) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(MantraError::Validation(format!(
            "global search: {what} must be finite and positive, got {value}"
        )))
    }
}

fn probability(value: f64, what: &str) -> Result<()> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(MantraError::Validation(format!(
            "global search: {what} must be in [0, 1], got {value}"
        )))
    }
}

fn validate_seed_injections(injections: &[SeedInjection]) -> Result<()> {
    for injection in injections {
        if injection.copies == 0 || injection.generations.is_empty() {
            return Err(MantraError::Validation(format!(
                "global search: the seed {} is injected nowhere (copies {}, generations {:?})",
                injection.seed.provenance.label(),
                injection.copies,
                injection.generations
            )));
        }
        if injection.seed.values.is_empty() {
            return Err(MantraError::Validation(format!(
                "global search: the seed {} has no values; an attempt's estimates are resolved \
                 into a seed before the fit",
                injection.seed.provenance.label()
            )));
        }
    }
    Ok(())
}

impl GlobalSearchRequest {
    /// The checks that need no model: the schema version, finite and ordered ranges, positive
    /// sizes, probabilities, a population that has room for its injections.
    pub fn validate(&self) -> Result<()> {
        if ![
            GLOBAL_SEARCH_REQUEST_SCHEMA,
            GLOBAL_SEARCH_REQUEST_SCHEMA_V1ALPHA1,
        ]
        .contains(&self.schema_version.as_str())
        {
            return Err(MantraError::Validation(format!(
                "global search request schema_version must be {GLOBAL_SEARCH_REQUEST_SCHEMA}, got \
                 {}",
                self.schema_version
            )));
        }
        if self.coordinates.is_empty() {
            return Err(MantraError::Validation(
                "global search: no coordinate is searched; name at least one with its box".into(),
            ));
        }
        let mut seen = BTreeSet::new();
        for coordinate in &self.coordinates {
            if !seen.insert(&coordinate.target) {
                return Err(MantraError::Validation(format!(
                    "global search: coordinate {} is named twice",
                    coordinate.target
                )));
            }
            coordinate
                .range
                .validate(&format!("global search: the box of {}", coordinate.target))?;
            if coordinate.range.declared().iter().any(Option::is_none) {
                return Err(MantraError::Validation(format!(
                    "global search: the box of {} has an open side; a search samples inside its \
                     box, so it needs both",
                    coordinate.target
                )));
            }
            if let Some(scale) = coordinate.scale {
                finite_positive(scale, &format!("the scale of {}", coordinate.target))?;
            }
        }
        if self.budget.evaluations == 0 {
            return Err(MantraError::Validation(
                "global search: the evaluation budget must be positive".into(),
            ));
        }
        match (&self.algorithm, &self.stops) {
            (SearchAlgorithm::Multistart(_), Some(_)) => {
                return Err(MantraError::Validation(
                    "global search: multistart has no stop tests (it ends when every start is \
                     scored); remove `stops`"
                        .into(),
                ))
            }
            (SearchAlgorithm::Multistart(_), None) => {}
            (SearchAlgorithm::Ess(_), Some(_)) => {
                return Err(MantraError::Validation(
                    "global search: ess has no stop tests (it ends on its evaluation budget); \
                     remove `stops`"
                        .into(),
                ))
            }
            (SearchAlgorithm::Ess(_), None) => {}
            (algorithm, None) => {
                return Err(MantraError::Validation(format!(
                    "global search: {} needs its stop tests; declare `stops`",
                    algorithm.label()
                )))
            }
            (_, Some(stops)) => stops.validate()?,
        }
        if let BoxPolicy::Resample { max_redraws } = self.box_policy {
            if max_redraws == 0 {
                return Err(MantraError::Validation(
                    "global search: a resample box policy needs at least one redraw".into(),
                ));
            }
        }
        if let SearchAlgorithm::Multistart(spec) = &self.algorithm {
            spec.validate(self)?;
        }
        if let Some(inventory) = self.inventory {
            finite_positive(inventory.cluster_radius, "inventory.cluster_radius")?;
            if !(inventory.value_quantile > 0.0 && inventory.value_quantile <= 1.0) {
                return Err(MantraError::Validation(format!(
                    "global search: inventory.value_quantile must be in (0, 1], got {}",
                    inventory.value_quantile
                )));
            }
        }
        if let Some(polish) = &self.polish {
            if polish.optimizer.is_population_search() {
                return Err(MantraError::Validation(format!(
                    "global search: polish_optimizer_is_a_search: {} is a population search; a \
                     polish fit is a local fit",
                    polish.optimizer.spec().name
                )));
            }
            if polish.representatives == 0 {
                return Err(MantraError::Validation(
                    "global search: polish.representatives must be at least 1".into(),
                ));
            }
            if self.inventory.is_none() && !matches!(self.algorithm, SearchAlgorithm::Multistart(_))
            {
                return Err(MantraError::Validation(
                    "global search: a polish fits the inventory's basin representatives; declare \
                     the inventory"
                        .into(),
                ));
            }
            if !(polish.alternative_optimum_tolerance.is_finite()
                && polish.alternative_optimum_tolerance >= 0.0)
            {
                return Err(MantraError::Validation(
                    "global search: polish.alternative_optimum_tolerance must be finite and not \
                     negative"
                        .into(),
                ));
            }
        }
        match &self.algorithm {
            SearchAlgorithm::Gage(spec) => spec.validate(self.budget.evaluations),
            SearchAlgorithm::CmaEs(spec) => spec.validate(),
            SearchAlgorithm::Multistart(_) => Ok(()),
            SearchAlgorithm::Ess(spec) => spec.validate(self),
        }
    }
}

impl EssSpec {
    /// The settings a worker of a cooperative search declares and may take from another.
    pub(crate) fn settings(&self) -> EssWorkerSpec {
        EssWorkerSpec {
            refset_size: self.refset_size,
            diverse_points: self.diverse_points,
            local_every: self.local.as_ref().map(|local| local.every),
            balance: self.local.as_ref().map(|local| local.balance),
        }
    }

    /// Takes a worker's strategy; the diverse points stay this spec's own.
    pub(crate) fn take_settings(&mut self, settings: &EssWorkerSpec) {
        self.refset_size = settings.refset_size;
        if let Some(local) = &mut self.local {
            local.every = settings.local_every.unwrap_or(local.every);
            local.balance = settings.balance.unwrap_or(local.balance);
        }
    }

    fn validate_cooperation(
        &self,
        cooperation: &EssCooperation,
        request: &GlobalSearchRequest,
    ) -> Result<()> {
        let refuse = |message: String| {
            Err(MantraError::Validation(format!(
                "global search: ess.cooperation: {message}"
            )))
        };
        if cooperation.other_workers.is_empty() {
            return refuse(
                "declares no other worker; leave `cooperation` out for a single search".into(),
            );
        }
        if cooperation.exchange_every == 0 {
            return refuse("exchange_every must be at least 1".into());
        }
        if !(cooperation.threshold.is_finite() && cooperation.threshold >= 0.0) {
            return refuse(format!(
                "threshold must be finite and not negative, got {}",
                cooperation.threshold
            ));
        }
        if cooperation.cooperative_stagnation < self.stagnation {
            return refuse(format!(
                "cooperative_stagnation {} is below stagnation {}: a received solution would be \
                 replaced before the worker's own",
                cooperation.cooperative_stagnation, self.stagnation
            ));
        }
        if cooperation.adapt_after_evaluations == Some(0) {
            return refuse(
                "adapt_after_evaluations must be at least 1; leave it out for fixed settings"
                    .into(),
            );
        }
        for (index, worker) in cooperation.other_workers.iter().enumerate() {
            if worker.local_every.is_some() != self.local.is_some()
                || worker.balance.is_some() != self.local.is_some()
            {
                return refuse(format!(
                    "worker {} must declare local_every and balance where the search has local \
                     fits, and only there",
                    index + 1
                ));
            }
        }
        let specs = cooperation.worker_specs(self);
        for (index, spec) in specs.iter().enumerate() {
            spec.validate(request)?;
            if let Some(earlier) = specs[..index]
                .iter()
                .position(|other| other.settings().same_strategy(&spec.settings()))
            {
                return refuse(format!(
                    "workers {earlier} and {index} have the same settings; each worker declares \
                     its own"
                ));
            }
        }
        let initial: usize = specs
            .iter()
            .map(|spec| spec.diverse_points + usize::from(spec.include_package_start))
            .sum();
        if request.budget.evaluations <= initial {
            return refuse(format!(
                "the workers score {initial} points before their first iteration, and the budget \
                 is {}",
                request.budget.evaluations
            ));
        }
        Ok(())
    }

    fn validate(&self, request: &GlobalSearchRequest) -> Result<()> {
        if let Some(cooperation) = &self.cooperation {
            self.validate_cooperation(cooperation, request)?;
        }
        if self.refset_size < 3 {
            return Err(MantraError::Validation(format!(
                "global search: ess.refset_size must be at least 3 (the combination's rank \
                 distance divides by b - 2), got {}",
                self.refset_size
            )));
        }
        if self.diverse_points + usize::from(self.include_package_start) < self.refset_size {
            return Err(MantraError::Validation(format!(
                "global search: ess scores {} diverse points, fewer than its reference set of {}",
                self.diverse_points + usize::from(self.include_package_start),
                self.refset_size
            )));
        }
        if self.stagnation == 0 {
            return Err(MantraError::Validation(
                "global search: ess.stagnation must be at least 1".into(),
            ));
        }
        if !(self.proximity > 0.0 && self.proximity < 1.0) {
            return Err(MantraError::Validation(format!(
                "global search: ess.proximity must be in (0, 1), got {}",
                self.proximity
            )));
        }
        if let Some(local) = &self.local {
            if local.optimizer.is_population_search() {
                return Err(MantraError::Validation(format!(
                    "global search: ess.local.optimizer {} is a population search; a local fit \
                     is a local fit",
                    local.optimizer.spec().name
                )));
            }
            if local.every == 0 || local.max_fits == 0 || local.max_iterations == 0 {
                return Err(MantraError::Validation(
                    "global search: ess.local.every, max_fits and max_iterations must be at \
                     least 1; leave `local` out for a search without local fits"
                        .into(),
                ));
            }
            if !(0.0..=1.0).contains(&local.balance) {
                return Err(MantraError::Validation(format!(
                    "global search: ess.local.balance must be in [0, 1], got {}",
                    local.balance
                )));
            }
        }
        if request.polish.is_none() {
            return Err(MantraError::Validation(
                "global search: ess ends on its budget; its result is a polish fit from the \
                 inventory's best basin, so declare `inventory` and `polish`"
                    .into(),
            ));
        }
        Ok(())
    }
}

impl SearchStops {
    fn validate(&self) -> Result<()> {
        finite_positive(self.sigma_tolerance, "stops.sigma_tolerance")?;
        if self.flat_window < 2 {
            return Err(MantraError::Validation(
                "global search: stops.flat_window must be at least 2 generations".into(),
            ));
        }
        if !(self.flat_resolution.is_finite() && self.flat_resolution >= 0.0) {
            return Err(MantraError::Validation(format!(
                "global search: stops.flat_resolution must be finite and not negative, got {}",
                self.flat_resolution
            )));
        }
        if self.max_consecutive_refusals == 0 {
            return Err(MantraError::Validation(
                "global search: stops.max_consecutive_refusals must be at least 1".into(),
            ));
        }
        Ok(())
    }
}

impl MultistartSpec {
    fn validate(&self, request: &GlobalSearchRequest) -> Result<()> {
        let total = self.total_starts();
        if total == 0 {
            return Err(MantraError::Validation(
                "global search: multistart needs at least one start".into(),
            ));
        }
        finite_positive(self.same_optimum_radius, "multistart.same_optimum_radius")?;
        if request.budget.evaluations != total {
            return Err(MantraError::Validation(format!(
                "global search: multistart scores each of its {total} starts once, so its budget \
                 is {total} evaluations, got {}; the local fits are bounded by their own \
                 iteration limit",
                request.budget.evaluations
            )));
        }
        if request.inventory.is_some() {
            return Err(MantraError::Validation(
                "global search: multistart fits from its best starts directly and builds no \
                 basin inventory; remove `inventory`"
                    .into(),
            ));
        }
        let Some(polish) = &request.polish else {
            return Err(MantraError::Validation(
                "global search: multistart's local fits are its polish; declare `polish` with \
                 the local optimizer"
                    .into(),
            ));
        };
        if polish.representatives > total {
            return Err(MantraError::Validation(format!(
                "global search: multistart has {total} starts, so polish.representatives can be \
                 at most {total}, got {}",
                polish.representatives
            )));
        }
        Ok(())
    }
}

impl GageSpec {
    /// The most candidates the operators can inject into one generation.
    pub(crate) fn max_injections(&self) -> usize {
        let engineering = &self.engineering;
        let immigrants = engineering
            .random_immigrants
            .map_or(0, |immigrants| immigrants.per_generation);
        let reinsertion = engineering
            .archive_reinsertion
            .map_or(0, |reinsertion| reinsertion.copies);
        let seeds: usize = engineering
            .seeded_injection
            .iter()
            .map(|injection| injection.copies)
            .sum();
        let centroids = engineering
            .centroid_injection
            .map_or(0, |centroids| centroids.per_generation);
        immigrants + reinsertion + seeds + centroids
    }

    fn validate(&self, budget: usize) -> Result<()> {
        if self.population < 2 {
            return Err(MantraError::Validation(
                "global search: gage.population must be at least 2".into(),
            ));
        }
        if !(self.elite_fraction > 0.0 && self.elite_fraction <= 1.0) {
            return Err(MantraError::Validation(format!(
                "global search: gage.elite_fraction must be in (0, 1], got {}",
                self.elite_fraction
            )));
        }
        if self.max_parents < 2 {
            return Err(MantraError::Validation(
                "global search: gage.max_parents must be at least 2".into(),
            ));
        }
        if self.archive_size == 0 {
            return Err(MantraError::Validation(
                "global search: gage.archive_size must be at least 1".into(),
            ));
        }
        probability(self.crossover.split(), "gage.crossover.split")?;
        let Mutation::RandomReset {
            per_gene_probability,
        } = self.mutation;
        probability(per_gene_probability, "gage.mutation.per_gene_probability")?;
        let injections = self.max_injections();
        if injections >= self.population {
            return Err(MantraError::Validation(format!(
                "global search: gage's operators can inject {injections} candidates into one \
                 generation of {}; every injection is charged inside the population, which \
                 must keep room for at least one offspring",
                self.population
            )));
        }
        let engineering = &self.engineering;
        if let Some(selection) = engineering.diversity_selection {
            if selection.sample == 0 {
                return Err(MantraError::Validation(
                    "global search: diversity_selection.sample must be at least 1".into(),
                ));
            }
            match selection.rule {
                DiversityRule::PrototypeProduct { temperature } => {
                    finite_positive(temperature, "diversity_selection.rule.temperature")?
                }
                DiversityRule::Sharing {
                    temperature,
                    niche_radius,
                    alpha,
                } => {
                    finite_positive(temperature, "diversity_selection.rule.temperature")?;
                    finite_positive(niche_radius, "diversity_selection.rule.niche_radius")?;
                    finite_positive(alpha, "diversity_selection.rule.alpha")?;
                }
            }
        }
        if let Some(immigrants) = engineering.random_immigrants {
            if immigrants.per_generation == 0 {
                return Err(MantraError::Validation(
                    "global search: random_immigrants.per_generation must be at least 1".into(),
                ));
            }
        }
        if let Some(reinsertion) = engineering.archive_reinsertion {
            if reinsertion.copies == 0 {
                return Err(MantraError::Validation(
                    "global search: archive_reinsertion.copies must be at least 1".into(),
                ));
            }
            if reinsertion.every_generations == 0 && !reinsertion.on_regression {
                return Err(MantraError::Validation(
                    "global search: archive_reinsertion has no trigger (every_generations 0 and \
                     on_regression false)"
                        .into(),
                ));
            }
            if reinsertion.source == ArchiveSource::ArchiveTop
                && reinsertion.copies > self.archive_size
            {
                return Err(MantraError::Validation(format!(
                    "global search: archive_reinsertion takes the archive's top {} but the \
                     archive keeps {}",
                    reinsertion.copies, self.archive_size
                )));
            }
        }
        validate_seed_injections(&engineering.seeded_injection)?;
        if let Some(centroids) = engineering.centroid_injection {
            if centroids.per_generation == 0 {
                return Err(MantraError::Validation(
                    "global search: centroid_injection.per_generation must be at least 1".into(),
                ));
            }
            let [low, high] = centroids.temperature_range;
            if !(low.is_finite() && high.is_finite() && low > 0.0 && low <= high) {
                return Err(MantraError::Validation(format!(
                    "global search: centroid_injection.temperature_range must be finite, \
                     positive and ordered, got [{low}, {high}]"
                )));
            }
        }
        if let Some(spread) = engineering.spread_adaptive_mutation {
            probability(
                spread.after_budget_fraction,
                "spread_adaptive_mutation.after_budget_fraction",
            )?;
            finite_positive(spread.multiplier, "spread_adaptive_mutation.multiplier")?;
        }
        if let Some(pilot) = engineering.pilot_runs {
            if pilot.runs == 0 || pilot.population < 2 || pilot.generations == 0 {
                return Err(MantraError::Validation(format!(
                    "global search: pilot_runs needs at least one run of at least one generation \
                     of at least two candidates, got {} runs of {} generations of {}",
                    pilot.runs, pilot.generations, pilot.population
                )));
            }
            let charged = pilot
                .runs
                .saturating_mul(pilot.population)
                .saturating_mul(pilot.generations);
            if charged >= budget {
                return Err(MantraError::Validation(format!(
                    "global search: pilot runs take {charged} of the budget's {budget} \
                     evaluations and leave none for the search"
                )));
            }
        }
        Ok(())
    }
}

impl CmaEsSpec {
    fn validate(&self) -> Result<()> {
        if let Some(population) = self.population {
            if population < 2 {
                return Err(MantraError::Validation(
                    "global search: cma_es.population must be at least 2".into(),
                ));
            }
        }
        finite_positive(self.initial_step, "cma_es.initial_step")?;
        if let Some(constants) = self.constants {
            for (value, name) in [
                (constants.c_sigma, "c_sigma"),
                (constants.c_c, "c_c"),
                (constants.c_1, "c_1"),
                (constants.c_mu, "c_mu"),
            ] {
                if let Some(value) = value {
                    if !(value > 0.0 && value < 1.0) {
                        return Err(MantraError::Validation(format!(
                            "global search: cma_es constant {name} must be in (0, 1), got \
                             {value}"
                        )));
                    }
                }
            }
            if let Some(d_sigma) = constants.d_sigma {
                finite_positive(d_sigma, "cma_es constant d_sigma")?;
            }
            if constants.mu == Some(0) {
                return Err(MantraError::Validation(
                    "global search: cma_es constant mu must be at least 1".into(),
                ));
            }
        }
        if let Some(reinsertion) = self.injection.archive_reinsertion {
            if reinsertion.every_generations == 0 && !reinsertion.on_regression {
                return Err(MantraError::Validation(
                    "global search: cma_es archive reinsertion has no trigger".into(),
                ));
            }
        }
        validate_seed_injections(&self.injection.seeded)
    }
}
