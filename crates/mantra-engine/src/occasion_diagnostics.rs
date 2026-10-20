//! Shrinkage and empirical Bayes diagnostics for occasion-level kappa random effects under IOV
//! (issue #52 Stage 3; Decision Gate 2 is decided — `validation/iov/SHRINKAGE.md`).
//!
//! Every quantity here is read off data `evaluate_population_occasion_aware` already produced —
//! [`crate::occasion_population::OccasionSubjectEvaluation`]'s `mode`, `posterior_variance`, and
//! `kappa_coordinate_provenance` (issue #52 Stage 3's substrate, `crate::occasion_execution`,
//! `crate::block_elimination`, `crate::shrink_to_prior_mean`, `crate::composed_latent_treatment`) —
//! **except** [`KappaShrinkageCandidate::GeometryFirst`], the one deliberate exception: it needs
//! the data-only Fisher information at the reported mode, which no Stage 3 substrate commit
//! retained (only its screening-derived summaries, `relative_information`/
//! `estimated_screening_cost_nats`, survive past the mode search, and those are policy-dependent
//! and only ever computed for the coordinates a given policy chose to screen). Rather than thread a
//! fifth field through every occasion-aware result type for a research candidate whose cost is
//! precisely why Decision Gate 2 made it opt-in rather than default
//! ([`KappaShrinkageCandidate::default_candidates`]), `GeometryFirst` re-derives it directly via
//! [`crate::occasion_execution::subject_occasion_aware_data_fisher_information`], once per subject.
//! No other candidate here re-evaluates anything, and none takes a derivative with respect to `Π`.
//!
//! `validation/iov/SHRINKAGE.md` names five candidate diagnostics for this stage: pooled,
//! per-index, posterior-variance, stratified, geometry-first. All five are implemented here —
//! **posterior-variance** (the direct occasion-level analogue of
//! `crate::diagnostics::SubjectDiagnostic.individual_shrinkage_percent`), **pooled** (the
//! analogue of `crate::diagnostics::EtaShrinkage`'s SD/variance-of-EBE shrinkage, pooling every
//! occasion of every subject into one empirical spread per kappa dimension), **per-index** (the
//! same SD/variance-of-EBE formula as pooled, but reported as a profile over occasion position
//! instead of one pooled number), **stratified** (bucketed by
//! [`crate::occasions::OccasionInformativeness`] crossed with provenance, so a pinned or
//! marginalized population gets its own reported summary instead of being filtered out of every
//! other candidate's pool), and **geometry-first** (an information-weighted distance
//! `d_info² = κ̂_g^T I_g(κ̂_g) κ̂_g` per occasion group, the occasion-level analogue of
//! `crate::diagnostics::SubjectDiagnostic.information_distance`, reporting something the other four
//! structurally cannot: a subject whose data pulls hard in a low-information direction, even when
//! its point estimate has not "shrunk" much by any SD/Var measure). Unlike Decision Gate 1, which
//! chose one composed policy among Stage 2's five latent treatments, Decision Gate 2 does not pick
//! a winner: production reports all five together
//! ([`KappaShrinkageCandidate::default_candidates`] plus `GeometryFirst` on request), because they
//! answer different questions rather than compete to answer the same one.
//!
//! These five candidates report genuinely different statistics — one reads posterior curvature at a
//! single subject's mode, three read empirical spread across many subjects' modes at different
//! granularities and stratifications, and one reads information-weighted distance — so
//! [`KappaShrinkage`] is an enum over one struct per candidate rather than one struct with fields
//! that mean different things depending on which candidate produced them. Geometry-first's own
//! variant is also the one place `kappa_shrinkage`'s usual "one entry per kappa dimension" shape
//! does not apply: `d_info²_g` is a joint quadratic form over an occasion group's *whole* kappa
//! vector (mirroring eta's own `information_distance`, one number per subject over every eta
//! dimension jointly, not one per dimension), so [`KappaShrinkageCandidate::GeometryFirst`]
//! contributes exactly one [`GeometryFirstKappaShrinkage`] regardless of `kappa_dim`.
//!
//! The one thing every candidate must get right, and the reason [`KappaCoordinateProvenance`] is
//! consulted at every step below rather than only at the edges: a
//! [`KappaCoordinateProvenance::Pinned`] coordinate's "posterior variance" is its *conditional
//! prior* variance (screening never evaluated data curvature there), and a
//! [`KappaCoordinateProvenance::Marginalized`] one has no posterior variance at all (it was never
//! part of any evaluated problem). Averaging either into the same population number as a freely
//! [`KappaCoordinateProvenance::Estimated`] coordinate would silently overstate how much the model
//! actually learned about that kappa dimension — the population-level rollup below keeps all three
//! counts and means separate rather than collapsing them into one shrinkage percentage.

use crate::occasion_execution::{
    subject_occasion_aware_data_fisher_information, KappaCoordinateProvenance,
};
use crate::occasion_population::{OccasionPopulationEvaluation, OccasionSubjectOutcome};
use crate::occasions::{build_subject_schedule, OccasionInformativeness};
use mantra_data::SegmentedPopulation;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Which of Stage 3's five named candidates ([`validation/iov/SHRINKAGE.md`]) a report was
/// computed under. A report always states this explicitly rather than letting a caller assume
/// "the" shrinkage number — the same "state the expectation/treatment explicitly" requirement this
/// repo already applies to any FIM-adjacent quantity. All five are implemented; each was added to
/// this enum only once implemented (an unimplemented variant that silently no-ops or panics would
/// be worse than not having the variant at all).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KappaShrinkageCandidate {
    PosteriorVariance,
    Pooled,
    PerIndex,
    Stratified,
    GeometryFirst,
}

impl KappaShrinkageCandidate {
    /// Decision Gate 2's decided default set (issue #52 Stage 3, `validation/iov/SHRINKAGE.md`):
    /// every candidate except [`Self::GeometryFirst`]. Gate 2 does not pick a winner among the
    /// five — they report genuinely different facts, so production reports all of them — but it
    /// does decide which are cheap enough to compute unconditionally. The K = 181 cohort measured
    /// `PosteriorVariance`/`Pooled`/`PerIndex`/`Stratified` at ~0.015s each (they only read fields
    /// the evaluation already computed) against `GeometryFirst`'s 49.4s (≈3,300× the other four,
    /// from its one deliberate Fisher-information re-derivation — see the module doc comment).
    /// `GeometryFirst` is opt-in: a caller includes it in the `candidates` slice passed to
    /// [`compute_occasion_population_diagnostics`] explicitly, the same way
    /// `crate::diagnostics::DiagnosticsConfig::enable_shash` makes an expensive eta diagnostic
    /// opt-in rather than default. Pinned by a test so this set cannot silently drift, mirroring
    /// how `crate::composed_latent_treatment::ComposedLatentTreatmentPolicy::production()` pins
    /// Decision Gate 1's choices.
    pub fn default_candidates() -> &'static [KappaShrinkageCandidate] {
        &[
            KappaShrinkageCandidate::PosteriorVariance,
            KappaShrinkageCandidate::Pooled,
            KappaShrinkageCandidate::PerIndex,
            KappaShrinkageCandidate::Stratified,
        ]
    }
}

/// Minimum `Estimated`-coordinate count an occasion-index bucket needs before
/// [`KappaShrinkageCandidate::PerIndex`] reports a shrinkage percentage for it. Below this, `SD`
/// of one or two points is not evidence about the coordinate's spread — it is either undefined
/// (`n = 0`) or trivially `0.0` (`n = 1`), neither of which means "fully shrunk." `5` is Decision
/// Gate 2's decided value (stricter than the bare `n ≥ 2` a nonzero-df `SD` needs, looser than the
/// `n ≥ 10` `crate::diagnostics::DiagnosticsConfig::enable_shash` gate, which tests a higher
/// moment than a plain spread does; kept even though the K = 181 cohort left 52% of buckets
/// low-n — the guard suppressing rather than fabricating a number on a heterogeneous cohort is the
/// intended behavior, not evidence the threshold itself is wrong — `validation/iov/SHRINKAGE.md`).
const MIN_INDEX_BUCKET_ESTIMATED_COUNT: usize = 5;

/// One occasion group's kappa diagnostic for one subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionSubjectKappaDiagnostic {
    pub subject: SubjectId,
    /// The group's index within this subject's own schedule (`OccasionGroup::index`), matching the
    /// latent-vector layout `crate::occasions::kappa_slot_map` uses.
    pub group: usize,
    /// This group's occasion-ordinal position within the subject's own timeline, for
    /// [`KappaShrinkageCandidate::PerIndex`]'s bucketing. Under `OccasionSharing::Independent`
    /// (one draw per occasion) this is exactly that occasion's own `Occasion::ordinal`. Under
    /// `OccasionSharing::PooledByKey` a single group can span several occasions sharing one draw,
    /// so this is the *earliest* ordinal among them — a deliberate simplification, not a claim that
    /// pooled groups have a single well-defined position; `group.label` (the pooling key) would be
    /// the more faithful bucketing key for a pooled design, and stays available on this struct for
    /// a future candidate to use instead of `index`.
    pub index: usize,
    pub label: String,
    pub informativeness: OccasionInformativeness,
    /// `kappa_ids.len()` values, in model order.
    pub kappa: Vec<f64>,
    /// One per kappa dimension, same order as `kappa`. `None` only for a
    /// [`KappaCoordinateProvenance::Marginalized`] coordinate — no posterior variance is fabricated
    /// for it. A [`KappaCoordinateProvenance::Pinned`] coordinate reports its conditional prior
    /// variance here, not a data-informed posterior; consult `provenance` to tell them apart.
    pub kappa_posterior_variance: Vec<Option<f64>>,
    pub provenance: Vec<KappaCoordinateProvenance>,
    /// `κ̂_g^T I_g(κ̂_g) κ̂_g`, [`KappaShrinkageCandidate::GeometryFirst`]'s information-weighted
    /// distance over this group's *whole* kappa vector jointly (not per dimension — see
    /// [`GeometryFirstKappaShrinkage`]). `None` under every other candidate (never computed, since
    /// it requires this module's one deliberate re-evaluation), and `None` under `GeometryFirst`
    /// itself when any coordinate of this group is [`KappaCoordinateProvenance::Marginalized`] — a
    /// marginalized group's kappa was never part of any evaluated problem, so no information
    /// distance exists to report, fabricated or otherwise. A
    /// [`KappaCoordinateProvenance::Pinned`] coordinate's contribution here is a *predicted*
    /// quantity (computed the way it would have been estimated, not from data that actually moved
    /// it) — reported, but `provenance` still marks it as pinned.
    pub information_distance: Option<f64>,
    /// One entry per declared `random_effect_transforms` declaration on an occasion-level effect
    /// (issue #191), for this group's kappa. Empty for every model without one. A declaration
    /// whose coordinate is [`KappaCoordinateProvenance::Marginalized`] is omitted rather than
    /// reported at a placeholder value; a [`KappaCoordinateProvenance::Pinned`] coordinate's raw
    /// value is reported as-is (`provenance` says it was pinned).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transformed_kappa: Vec<SubjectTransformedKappa>,
}

/// One declared kappa transform's raw/transformed pair for one occasion group (issue #191), the
/// occasion-level analogue of `crate::diagnostics::SubjectTransformedEta`. `raw_z` duplicates
/// `OccasionSubjectKappaDiagnostic::kappa[effect_index]` — `kappa` is the raw, still-Gaussian
/// pre-transform latent — but is repeated so a reader need not cross-reference the index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectTransformedKappa {
    pub declaration: String,
    pub effect: String,
    pub raw_z: f64,
    pub transformed_value: f64,
}

/// Population- and dimension-level rollup for one kappa dimension `l`, tagged by which candidate
/// produced it (except [`Self::GeometryFirst`], which is population-level only — see its own doc
/// comment). Each variant reports a genuinely different statistic (posterior curvature, empirical
/// spread of point estimates at various granularities, or information-weighted distance); keeping
/// them as distinct payloads rather than optional fields on one struct means a field's meaning
/// never depends on which candidate ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "candidate", rename_all = "snake_case", deny_unknown_fields)]
pub enum KappaShrinkage {
    PosteriorVariance(PosteriorVarianceKappaShrinkage),
    Pooled(PooledKappaShrinkage),
    PerIndex(PerIndexKappaShrinkage),
    Stratified(StratifiedKappaShrinkage),
    GeometryFirst(GeometryFirstKappaShrinkage),
}

/// The posterior-variance candidate's rollup for one kappa dimension `l`.
/// `mean_individual_shrinkage_percent` is `(1 - mean(posterior_variance)/Π_ll) * 100` over
/// [`KappaCoordinateProvenance::Estimated`] coordinates only — the exact analogue of
/// `crate::diagnostics::EtaShrinkage::mean_individual_shrinkage_percent`. Pinned coordinates get
/// their own separate mean (`pinned_mean_shrinkage_percent`), never folded into the same average:
/// a pinned coordinate's variance is a property of the prior and the identified coordinates alone,
/// not of what this subject's data said about `l`, so mixing the two would make the estimated
/// number's meaning depend on how much screening a policy happened to do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorVarianceKappaShrinkage {
    pub name: String,
    /// `Π_ll`, the occasion-level population variance for this kappa dimension.
    pub population_variance: f64,
    pub estimated_count: usize,
    pub mean_individual_shrinkage_percent: f64,
    pub pinned_count: usize,
    /// `None` when no coordinate of this dimension was pinned anywhere in the population.
    pub pinned_mean_shrinkage_percent: Option<f64>,
    pub marginalized_count: usize,
}

/// The pooled candidate's rollup for one kappa dimension `l` — the occasion-level analogue of
/// `crate::diagnostics::EtaShrinkage`: `sd_shrinkage_percent = (1 - SD{κ̂}/π_l) * 100` and
/// `var_shrinkage_percent = (1 - Var{κ̂}/Π_ll) * 100`, both over every
/// [`KappaCoordinateProvenance::Estimated`] `(subject, occasion)` coordinate of dimension `l`,
/// pooled across the whole population.
///
/// [`KappaCoordinateProvenance::Pinned`] and [`KappaCoordinateProvenance::Marginalized`]
/// coordinates are excluded from the pooled set entirely, not down-weighted or zero-filled: a
/// pinned coordinate sits exactly at its conditional prior mean by construction, so folding it in
/// would shrink the empirical spread — and therefore inflate the reported shrinkage — for a reason
/// that has nothing to do with what the *estimated* coordinates' data said. `estimated_count`,
/// `pinned_count`, and `marginalized_count` are reported alongside the statistic so a caller can
/// tell "the estimated coordinates really shrank" from "almost everything was pinned and only a
/// few coordinates went into the pool."
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PooledKappaShrinkage {
    pub name: String,
    /// `Π_ll`, the occasion-level population variance for this kappa dimension.
    pub population_variance: f64,
    /// `sqrt(Π_ll)`.
    pub population_sd: f64,
    pub estimated_count: usize,
    /// Sample mean of `{κ̂_{i,g,l} : Estimated}`. `0.0` when `estimated_count == 0`.
    pub empirical_mean: f64,
    /// Sample SD (ddof = 1) of the same set. `0.0` when `estimated_count < 2`.
    pub empirical_sd: f64,
    pub sd_shrinkage_percent: f64,
    pub var_shrinkage_percent: f64,
    pub pinned_count: usize,
    pub marginalized_count: usize,
}

/// One occasion-index bucket of the per-index candidate's profile for one kappa dimension `l`.
///
/// `sd_shrinkage_percent`/`var_shrinkage_percent` are `None` whenever `estimated_count <
/// MIN_INDEX_BUCKET_ESTIMATED_COUNT` — a bucket with too few `Estimated` coordinates to say
/// anything about spread reports as explicitly unsupported rather than as a spurious 100% (`SD` of
/// zero or one points) or a noisy near-100%. `low_n` restates that gate as a `bool` so a caller can
/// filter on it without pattern-matching two `Option`s; the two must always agree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KappaIndexBucket {
    pub index: usize,
    pub estimated_count: usize,
    /// Sample mean of `{κ̂_{i,g,l} : index(i,g) = index, Estimated}`. `0.0` when `estimated_count
    /// == 0` (not itself gated by `low_n`, since a mean of zero points is unambiguous, unlike SD).
    pub empirical_mean: f64,
    /// Sample SD (ddof = 1). `0.0` when `estimated_count < 2`.
    pub empirical_sd: f64,
    pub sd_shrinkage_percent: Option<f64>,
    pub var_shrinkage_percent: Option<f64>,
    pub pinned_count: usize,
    pub marginalized_count: usize,
    /// `true` iff `estimated_count < MIN_INDEX_BUCKET_ESTIMATED_COUNT`.
    pub low_n: bool,
}

/// The per-index candidate's rollup for one kappa dimension `l` — [`PooledKappaShrinkage`]'s same
/// SD/variance-of-EBE formula, but reported as a profile over occasion-index buckets
/// ([`OccasionSubjectKappaDiagnostic::index`]) instead of one number pooling the whole population.
/// `buckets` is sorted ascending by `index` and includes every index observed anywhere in the
/// population for this dimension, even one with zero `Estimated` coordinates (reported with
/// `low_n: true`, not omitted — a missing bucket and a low-n bucket are different facts).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PerIndexKappaShrinkage {
    pub name: String,
    /// `Π_ll`, the occasion-level population variance for this kappa dimension.
    pub population_variance: f64,
    /// `sqrt(Π_ll)`.
    pub population_sd: f64,
    pub buckets: Vec<KappaIndexBucket>,
}

/// One `(informativeness, provenance)` cell of the stratified candidate's report for one kappa
/// dimension `l`. One variant per provenance rather than optional fields on a single struct, same
/// reasoning as [`KappaShrinkage`]: `Estimated` and `Pinned` cells report genuinely different
/// statistics (empirical spread of freely searched values vs. how much a pinned population's
/// *prior-conditional* variance fell below `Π_ll`), and a `Marginalized` cell has no variance
/// statistic to report at all.
///
/// Only cells with a nonzero count are ever produced — unlike
/// [`KappaIndexBucket`], where every occasion index has a structural expectation of being
/// contributed to by every subject that reaches it (so a missing bucket and a low-n bucket are
/// different facts worth telling apart), a `(informativeness, provenance)` combination that no
/// coordinate anywhere in the population actually landed in is unambiguously "did not occur" for
/// this finite, already-evaluated population, not a gap that could hide something.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "provenance", rename_all = "snake_case", deny_unknown_fields)]
pub enum StratumCell {
    /// [`PooledKappaShrinkage`]'s same SD/variance-of-EBE formula, restricted to the `Estimated`
    /// coordinates of one [`OccasionInformativeness`] stratum.
    Estimated {
        informativeness: OccasionInformativeness,
        estimated_count: usize,
        empirical_mean: f64,
        empirical_sd: f64,
        sd_shrinkage_percent: f64,
        var_shrinkage_percent: f64,
    },
    /// How much this stratum's `Pinned` coordinates were pinned by:
    /// `(1 - mean(conditional_prior_variance)/Π_ll) * 100`, the same formula
    /// [`PosteriorVarianceKappaShrinkage::pinned_mean_shrinkage_percent`] uses — a pinned
    /// coordinate has no empirical spread of its own (it is deterministic given the identified
    /// coordinates and the prior), so a variance-ratio statistic, not an SD-of-EBE one, is the
    /// only well-defined number here.
    Pinned {
        informativeness: OccasionInformativeness,
        pinned_count: usize,
        /// `None` only if `Π_ll <= 0.0` (a degenerate design) — never fabricated when
        /// `pinned_count > 0` and the prior is non-degenerate.
        mean_shrinkage_percent: Option<f64>,
    },
    /// A trimmed stratum: count only, no variance statistic exists to report
    /// (`crate::occasion_execution::KappaCoordinateProvenance::Marginalized`'s own "never
    /// fabricate a number for a coordinate that was never part of any evaluated problem" rule).
    Marginalized {
        informativeness: OccasionInformativeness,
        marginalized_count: usize,
    },
}

/// The stratified candidate's rollup for one kappa dimension `l` — [`StratumCell`]s bucketed by
/// [`OccasionInformativeness`] (timeline-derived, independent of any screening/marginalization
/// policy choice) crossed with [`KappaCoordinateProvenance`]. `validation/iov/SHRINKAGE.md`'s
/// anti-circularity requirement: the stratum boundaries are always `OccasionInformativeness`, never
/// the screening rule's own threshold or outcome — a stratification on the policy's own cutoff
/// would trivially read "100% shrinkage below threshold" by construction, since the cutoff is what
/// decides `Pinned` vs. `Estimated` in the first place. Provenance is only ever a secondary
/// cross-tab within an already policy-independent stratum.
///
/// Where `Pooled`/`PerIndex` exclude `Pinned`/`Marginalized` coordinates from their reported
/// numbers entirely, `Stratified` exists specifically so those populations get their own reported
/// summary instead of silently vanishing from every other candidate's pool.
///
/// `cells` is sorted ascending by `(informativeness, variant order Estimated < Pinned <
/// Marginalized)` — `OccasionInformativeness`'s own declared order runs least- to
/// most-informative (`StructurallyNonInformative`, `CarryOverOnly`, `DirectlyObserved`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StratifiedKappaShrinkage {
    pub name: String,
    /// `Π_ll`, the occasion-level population variance for this kappa dimension.
    pub population_variance: f64,
    /// `sqrt(Π_ll)`.
    pub population_sd: f64,
    pub cells: Vec<StratumCell>,
}

/// The geometry-first candidate's population-level rollup: a distribution summary of
/// `κ̂_g^T I_g(κ̂_g) κ̂_g` (see [`OccasionSubjectKappaDiagnostic::information_distance`]) over every
/// occasion group whose kappa vector was fully evaluated (i.e. not
/// [`KappaCoordinateProvenance::Marginalized`]) anywhere in the population.
///
/// Unlike every other [`KappaShrinkage`] variant, this is **not** per kappa dimension — `d_info²_g`
/// is a joint quadratic form over a group's whole kappa vector, so exactly one
/// `GeometryFirstKappaShrinkage` is produced regardless of `kappa_dim` (see the module doc comment).
///
/// Median/p90 rather than mean/SD, matching how this repo already reports a distribution rather
/// than collapsing it to one number when spread itself is the point (Stage 2's own evidence tables,
/// `validation/iov/README.md`) — an information-weighted distance has no natural population scale
/// to normalize a mean by the way `sd_shrinkage_percent` normalizes by `π_l`, so a percentile
/// profile is the more honest summary.
///
/// [`Estimated`](KappaCoordinateProvenance::Estimated) and
/// [`Pinned`](KappaCoordinateProvenance::Pinned) groups are kept in separate distributions for the
/// same reason every other candidate here never averages the two: a pinned group's information
/// distance is a *predicted* quantity from a value screening chose rather than searched for, not a
/// data-driven one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometryFirstKappaShrinkage {
    /// Groups where every kappa coordinate is [`Estimated`](KappaCoordinateProvenance::Estimated).
    pub estimated_count: usize,
    /// `None` when `estimated_count == 0`.
    pub estimated_median_information_distance: Option<f64>,
    /// `None` when `estimated_count == 0`.
    pub estimated_p90_information_distance: Option<f64>,
    /// Groups where every kappa coordinate is [`Pinned`](KappaCoordinateProvenance::Pinned).
    pub pinned_count: usize,
    /// `None` when `pinned_count == 0`.
    pub pinned_median_information_distance: Option<f64>,
    /// Groups where every kappa coordinate is [`Marginalized`](KappaCoordinateProvenance::Marginalized).
    /// No information distance exists for these, by construction — see
    /// [`OccasionSubjectKappaDiagnostic::information_distance`].
    pub marginalized_count: usize,
    /// Groups with a mix of [`Estimated`](KappaCoordinateProvenance::Estimated) and
    /// [`Pinned`](KappaCoordinateProvenance::Pinned) coordinates (possible only when `kappa_dim >
    /// 1`; every fixture in this repo today has `kappa_dim == 1`, so this is always `0` in practice)
    /// — folded into `estimated_count`'s distribution, since the group's Fisher information still
    /// reflects real data curvature on at least one coordinate, but counted separately here so that
    /// fact isn't hidden.
    pub mixed_provenance_count: usize,
}

/// Total kappa-coordinate counts by provenance, across every subject and dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProvenanceSummary {
    pub estimated: usize,
    pub pinned: usize,
    pub marginalized: usize,
}

/// The full occasion-level shrinkage/EBE report for one or more candidates (issue #52 Stage 3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionPopulationDiagnostics {
    pub model_hash: String,
    /// Exactly the slice [`compute_occasion_population_diagnostics`] was called with, in the same
    /// order (duplicates preserved, not deduplicated — a caller who passes the same candidate
    /// twice gets its `KappaShrinkage` entries twice, which is wasteful but not incorrect, and
    /// deduplicating silently would hide a caller bug instead of just costing it some time).
    pub candidates: Vec<KappaShrinkageCandidate>,
    /// One entry per (kappa dimension, requested candidate) pair, in `candidates` order within
    /// each dimension (`KappaShrinkageCandidate::GeometryFirst` contributes exactly one entry
    /// total instead, appended last — see [`GeometryFirstKappaShrinkage`]'s doc comment).
    pub kappa_shrinkage: Vec<KappaShrinkage>,
    /// One entry per (subject, occasion group) that was actually evaluated; a failed subject
    /// contributes nothing here (its outcome carries the failure separately in `evaluation`).
    /// Candidate-independent except `information_distance`, which is populated only when
    /// `candidates` includes `GeometryFirst` — every other field here (`kappa`,
    /// `kappa_posterior_variance`, `provenance`) is the same regardless of which candidates were
    /// requested, so this list is never duplicated per candidate.
    pub subjects: Vec<OccasionSubjectKappaDiagnostic>,
    pub provenance_summary: ProvenanceSummary,
    /// Gaussianity/SHASH diagnostic of the `Estimated` raw kappa EBEs, one entry per kappa
    /// dimension for which it ran (issue #191). Empty when disabled or below the sample-size gate.
    /// See [`KappaShapeDiagnostic`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kappa_shape: Vec<KappaShapeDiagnostic>,
}

/// The SHASH Gaussianity diagnostic (`crate::variability::evaluate_shash_diagnostics`) applied to
/// one kappa dimension's `Estimated` EBEs, pooled across every subject and occasion group (issue
/// #191) — the same statistic `EtaShrinkage` carries for an eta, over the same kind of object: the
/// raw pre-transform latent, which stays `N(0, Pi)` whether or not a transform is declared.
/// Pinned and marginalized coordinates are excluded (a pinned value is a prior-mean prediction,
/// not an estimate). Draws are independent across occasions only under
/// `OccasionSharing::Independent`; under `PooledByKey` each pooled group contributes one value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KappaShapeDiagnostic {
    pub name: String,
    pub estimated_count: usize,
    /// `None` only when the diagnostic failed; see `shash_failure`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash: Option<crate::variability::ShashEbeDiagnostic>,
    /// Retains a failed SHASH diagnostic in the report instead of silently dropping it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_failure: Option<String>,
}

/// Minimum `Estimated` kappa count for the automatic SHASH diagnostic, matching the eta path's
/// `subject count >= 10` rule (`crate::diagnostics::DiagnosticsConfig::enable_shash`).
const KAPPA_SHASH_AUTO_MIN_COUNT: usize = 10;

pub const OCCASION_DIAGNOSTICS_REQUEST_SCHEMA: &str =
    "mantra.occasion-diagnostics-request/v1alpha1";

fn default_kappa_shrinkage_candidates() -> Vec<KappaShrinkageCandidate> {
    KappaShrinkageCandidate::default_candidates().to_vec()
}

/// A caller's request for occasion-level kappa shrinkage diagnostics (issue #52 Stage 4): which
/// candidates to compute, and how much per-(subject, occasion-group) detail to keep. Mirrors
/// `mantra_geometry::GeometryRequest`'s shape (a versioned, schema'd document rather than CLI
/// flags) so this request can be exchanged, checked into a run bundle, and validated the same way.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionDiagnosticsRequest {
    pub schema_version: String,
    /// Which of [`KappaShrinkageCandidate`]'s five candidates to compute. List membership is the
    /// only opt-in mechanism ([`KappaShrinkageCandidate::default_candidates`]'s own doc comment):
    /// duplicates are preserved, not deduplicated, matching
    /// [`compute_occasion_population_diagnostics`].
    #[serde(default = "default_kappa_shrinkage_candidates")]
    pub candidates: Vec<KappaShrinkageCandidate>,
    /// Whether the returned [`OccasionPopulationDiagnostics.subjects`] detail array is kept.
    /// `false` by default: at K = 181 cohort scale that per-(subject, occasion-group) detail is
    /// ~13MB, roughly three orders of magnitude larger than the five `kappa_shrinkage` rollups
    /// (`validation/iov/README.md`), so most callers want the rollups only.
    #[serde(default)]
    pub include_subject_detail: bool,
    /// Kappa SHASH diagnostic switch (issue #191), same convention as
    /// `crate::diagnostics::DiagnosticsConfig::enable_shash`: `None` runs it automatically when a
    /// kappa dimension has at least 10 `Estimated` values, `Some(true)` forces it (still needs at
    /// least 3), `Some(false)` disables it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_shash: Option<bool>,
}

impl Default for OccasionDiagnosticsRequest {
    fn default() -> Self {
        Self {
            schema_version: OCCASION_DIAGNOSTICS_REQUEST_SCHEMA.into(),
            candidates: default_kappa_shrinkage_candidates(),
            include_subject_detail: false,
            enable_shash: None,
        }
    }
}

impl OccasionDiagnosticsRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != OCCASION_DIAGNOSTICS_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported occasion diagnostics request schema version {}",
                self.schema_version
            )));
        }
        Ok(())
    }
}

/// Computes the occasion-level kappa shrinkage/EBE report for the requested candidates from an
/// already-run [`OccasionPopulationEvaluation`] (issue #52 Stage 3). `candidates` may be
/// [`KappaShrinkageCandidate::default_candidates`], any other subset, or empty (a valid, if
/// unhelpful, request: the returned report still carries `subjects`/`provenance_summary`, since
/// per-coordinate facts are read once regardless of which rollups were asked for, but
/// `kappa_shrinkage` is empty) — there is no separate per-candidate opt-in flag, because list
/// membership already is the opt-in mechanism.
///
/// Errs when the plan has no occasion-level block, or when `population`'s subject count does not
/// match `evaluation`'s — the two must come from the same run, since this reads `evaluation`'s
/// per-subject `mode`/`posterior_variance` back against `population`'s own subject records purely
/// to recover each group's structural label and informativeness
/// (`crate::occasions::build_subject_schedule`, deterministic from the timeline alone, so this
/// never re-derives anything the evaluation itself decided).
pub fn compute_occasion_population_diagnostics(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    evaluation: &OccasionPopulationEvaluation,
    candidates: &[KappaShrinkageCandidate],
    // Only consulted when `candidates` includes `KappaShrinkageCandidate::GeometryFirst`, which
    // re-derives the data-only Fisher information at each subject's reported mode (see the module
    // doc comment for why this is a deliberate, bounded exception to this module's
    // "no re-evaluation" design). Ignored otherwise.
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<OccasionPopulationDiagnostics> {
    compute_occasion_population_diagnostics_with_shape(
        model,
        population,
        model_hash,
        evaluation,
        candidates,
        generic_ode_solver,
        None,
        None,
    )
}

/// As [`compute_occasion_population_diagnostics`], with an explicit kappa SHASH switch (issue
/// #191; `OccasionDiagnosticsRequest::enable_shash`'s convention) and an optional group-aware
/// Fisher-information override (issue #81 axis 1, occasion-tier `GeometryFirst` group-awareness).
///
/// `subject_fisher_information_override`, when `Some`, is consulted in place of this module's own
/// group-oblivious [`subject_occasion_aware_data_fisher_information`] whenever `GeometryFirst` is
/// requested — the caller (`crate::diagnostics::compute_population_diagnostics_for_group_occasion_
/// block`) supplies each member subject's own diagonal block already sliced from the group hub's
/// full joint Hessian (`group_occasion_full_joint_gradient_hessian`), at the group's own reported
/// mode. **This is a second, deliberate exception to the module's "no re-evaluation" design,
/// alongside the per-subject re-derivation the module doc comment already names.** It is also a
/// different *kind* of quantity: the override is an **observed** Hessian (data-only, at a reported
/// mode), not the Gauss-Newton **expected** Fisher information
/// [`subject_occasion_aware_data_fisher_information`] itself produces for a non-group-bearing
/// request — the same observed/expected substitution `crate::group_diagnostics`'s own
/// `GeometryFirst` already documents for the group tier, extended one tier over. Callers must never
/// present the two as numerically equivalent. A subject missing from a `Some` override is an
/// explicit error, never a silent fallback to the group-oblivious kernel (that fallback is exactly
/// the bug this override exists to avoid). `None` reproduces today's occasion-only behavior exactly.
#[allow(clippy::too_many_arguments)]
pub fn compute_occasion_population_diagnostics_with_shape(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    evaluation: &OccasionPopulationEvaluation,
    candidates: &[KappaShrinkageCandidate],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    enable_shash: Option<bool>,
    subject_fisher_information_override: Option<&BTreeMap<SubjectId, Vec<Vec<f64>>>>,
) -> Result<OccasionPopulationDiagnostics> {
    let compute_geometry_first = candidates.contains(&KappaShrinkageCandidate::GeometryFirst);

    let occasion_block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "compute_occasion_population_diagnostics needs an occasion-level block".into(),
        )
    })?;
    let eta_dim = model.eta_ids.len();
    let kappa_dim = occasion_block.kappa_ids.len();
    let rule = &occasion_block.rule;

    let mut ordered: Vec<_> = population.subjects.iter().collect();
    ordered.sort_by(|left, right| left.subject.cmp(&right.subject));
    if ordered.len() != evaluation.subjects.len() {
        return Err(MantraError::Validation(format!(
            "compute_occasion_population_diagnostics: population has {} subjects but evaluation \
has {} — they must come from the same evaluate_population_occasion_aware run",
            ordered.len(),
            evaluation.subjects.len()
        )));
    }

    /// One occasion-index bucket's running accumulation, for [`KappaShrinkageCandidate::PerIndex`].
    /// Populated unconditionally (like `estimated_variances`/`estimated_values` already are for the
    /// other two candidates) so the aggregation is exercised the same way regardless of which
    /// candidate was actually asked for — the cost is a handful of small `Vec`s, not a re-walk.
    #[derive(Default, Clone)]
    struct IndexAccumulator {
        estimated_values: Vec<f64>,
        pinned_count: usize,
        marginalized_count: usize,
    }

    /// One [`OccasionInformativeness`] stratum's running accumulation, for
    /// [`KappaShrinkageCandidate::Stratified`]. Provenance is the sub-bucket within it (which
    /// `Vec`/counter a coordinate lands in), never part of the stratum key itself — see
    /// [`StratifiedKappaShrinkage`]'s anti-circularity note.
    #[derive(Default, Clone)]
    struct StratumAccumulator {
        estimated_values: Vec<f64>,
        pinned_variances: Vec<f64>,
        marginalized_count: usize,
    }

    let mut subjects = Vec::new();
    let mut estimated_variances: Vec<Vec<f64>> = vec![Vec::new(); kappa_dim];
    let mut estimated_values: Vec<Vec<f64>> = vec![Vec::new(); kappa_dim];
    let mut pinned_variances: Vec<Vec<f64>> = vec![Vec::new(); kappa_dim];
    let mut marginalized_counts = vec![0usize; kappa_dim];
    let mut index_accumulators: Vec<BTreeMap<usize, IndexAccumulator>> =
        vec![BTreeMap::new(); kappa_dim];
    let mut stratum_accumulators: Vec<BTreeMap<OccasionInformativeness, StratumAccumulator>> =
        vec![BTreeMap::new(); kappa_dim];
    let mut summary = ProvenanceSummary::default();
    // Issue #191: shape-parameter values for reporting `random_effect_transforms` declared on a
    // kappa, built once rather than per group.
    let fixed_values: BTreeMap<mantra_types::SemanticId, f64> = model
        .model
        .parameters
        .iter()
        .map(|parameter| (parameter.id.clone(), parameter.value))
        .collect();
    let kappa_transforms: Vec<_> = model
        .random_effect_transforms
        .iter()
        .filter(|declaration| {
            declaration.level == mantra_model::RandomEffectTransformLevel::Occasion
        })
        .collect();
    // `KappaShrinkageCandidate::GeometryFirst` only — a joint (not per-dimension) statistic over
    // each group's whole kappa vector, so it is accumulated once across all `l`, not per-dimension
    // like every `Vec<Vec<f64>>` above.
    let mut geometry_estimated_distances: Vec<f64> = Vec::new();
    let mut geometry_pinned_distances: Vec<f64> = Vec::new();
    let mut geometry_marginalized_groups = 0usize;
    let mut geometry_mixed_groups = 0usize;

    for (subject_events, outcome) in ordered.iter().zip(&evaluation.subjects) {
        let OccasionSubjectOutcome::Evaluated(subject_eval) = outcome else {
            continue;
        };
        let schedule = build_subject_schedule(rule, subject_events)?;
        // The module's one deliberate re-evaluation (see the module doc comment): the full n×n
        // data-only Fisher information at this subject's reported mode, computed once per subject
        // and sliced per group below, rather than per group. A group-aware caller instead supplies
        // this directly via `subject_fisher_information_override` (see this function's own doc
        // comment) — the override is an *observed*, not expected, Hessian block, and a subject
        // missing from a `Some` override is an explicit error rather than a silent fallback to the
        // group-oblivious kernel below.
        let subject_information = if compute_geometry_first {
            match subject_fisher_information_override {
                Some(overrides) => Some(
                    overrides
                        .get(&subject_events.subject)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "compute_occasion_population_diagnostics_with_shape: no \
group-aware Fisher-information override supplied for subject {:?}",
                                subject_events.subject
                            ))
                        })?
                        .clone(),
                ),
                None => Some(subject_occasion_aware_data_fisher_information(
                    model,
                    subject_events,
                    &schedule,
                    &subject_eval.mode,
                    generic_ode_solver,
                )?),
            }
        } else {
            None
        };
        for group in &schedule.groups {
            // See `OccasionSubjectKappaDiagnostic::index`'s doc comment: the earliest occasion
            // ordinal drawing this group's effects. Every group has at least one occasion by
            // construction (`build_subject_schedule` never emits an empty group); `unwrap_or`
            // falls back to the group's own slot index only as a defensive default, never expected
            // to trigger.
            let occasion_index = schedule
                .occasions
                .iter()
                .filter(|occasion| occasion.group == group.index)
                .map(|occasion| occasion.ordinal)
                .min()
                .unwrap_or(group.index);

            let mut kappa = vec![0.0; kappa_dim];
            let mut kappa_posterior_variance = vec![None; kappa_dim];
            let mut provenance = Vec::with_capacity(kappa_dim);
            for l in 0..kappa_dim {
                let flat_index = eta_dim + group.index * kappa_dim + l;
                kappa[l] = subject_eval
                    .mode
                    .get(flat_index)
                    .copied()
                    .unwrap_or(f64::NAN);
                let entry_provenance = subject_eval
                    .kappa_coordinate_provenance
                    .get(flat_index)
                    .copied()
                    .unwrap_or(KappaCoordinateProvenance::Marginalized);
                let bucket = index_accumulators[l].entry(occasion_index).or_default();
                let stratum = stratum_accumulators[l]
                    .entry(group.informativeness)
                    .or_default();
                match entry_provenance {
                    KappaCoordinateProvenance::Estimated => {
                        let variance = subject_eval.posterior_variance[flat_index];
                        kappa_posterior_variance[l] = Some(variance);
                        estimated_variances[l].push(variance);
                        estimated_values[l].push(kappa[l]);
                        bucket.estimated_values.push(kappa[l]);
                        stratum.estimated_values.push(kappa[l]);
                        summary.estimated += 1;
                    }
                    KappaCoordinateProvenance::Pinned {
                        conditional_prior_variance,
                    } => {
                        kappa_posterior_variance[l] = Some(conditional_prior_variance);
                        pinned_variances[l].push(conditional_prior_variance);
                        bucket.pinned_count += 1;
                        stratum.pinned_variances.push(conditional_prior_variance);
                        summary.pinned += 1;
                    }
                    KappaCoordinateProvenance::Marginalized => {
                        marginalized_counts[l] += 1;
                        bucket.marginalized_count += 1;
                        stratum.marginalized_count += 1;
                        summary.marginalized += 1;
                    }
                }
                provenance.push(entry_provenance);
            }

            let group_has_marginalized = provenance
                .iter()
                .any(|p| matches!(p, KappaCoordinateProvenance::Marginalized));
            if compute_geometry_first && group_has_marginalized {
                geometry_marginalized_groups += 1;
            }
            // A marginalized group's kappa was never part of any evaluated problem —
            // `OccasionSubjectKappaDiagnostic::information_distance`'s "never fabricate" rule.
            let information_distance = if group_has_marginalized {
                None
            } else {
                subject_information.as_ref().map(|info| {
                    let base = eta_dim + group.index * kappa_dim;
                    let mut d_info_squared = 0.0;
                    for (a, &kappa_a) in kappa.iter().enumerate() {
                        for (b, &kappa_b) in kappa.iter().enumerate() {
                            d_info_squared += kappa_a * info[base + a][base + b] * kappa_b;
                        }
                    }
                    let all_estimated = provenance
                        .iter()
                        .all(|p| matches!(p, KappaCoordinateProvenance::Estimated));
                    let all_pinned = provenance
                        .iter()
                        .all(|p| matches!(p, KappaCoordinateProvenance::Pinned { .. }));
                    if all_estimated {
                        geometry_estimated_distances.push(d_info_squared);
                    } else if all_pinned {
                        geometry_pinned_distances.push(d_info_squared);
                    } else {
                        // Only reachable when `kappa_dim > 1` and screening pinned some but not all
                        // of a group's coordinates — no fixture in this repo exercises it today
                        // (every occasion block declared here has `kappa_dim == 1`), but the
                        // group's Fisher information still reflects real data curvature on its
                        // `Estimated` coordinate(s), so folding it into the estimated distribution
                        // (while counting it separately) is more honest than dropping it.
                        geometry_mixed_groups += 1;
                        geometry_estimated_distances.push(d_info_squared);
                    }
                    d_info_squared
                })
            };

            let transformed_kappa = kappa_transforms
                .iter()
                .filter(|declaration| {
                    !matches!(
                        provenance[declaration.effect_index],
                        KappaCoordinateProvenance::Marginalized
                    )
                })
                .map(|declaration| {
                    let raw_z = kappa[declaration.effect_index];
                    let transformed_value = mantra_model::evaluate_random_effect_transform_value(
                        &declaration.transform,
                        &fixed_values,
                        raw_z,
                    )?;
                    Ok(SubjectTransformedKappa {
                        declaration: declaration.id.0.clone(),
                        effect: declaration.effect.0.clone(),
                        raw_z,
                        transformed_value,
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            subjects.push(OccasionSubjectKappaDiagnostic {
                subject: subject_events.subject.clone(),
                group: group.index,
                index: occasion_index,
                label: group.label.clone(),
                informativeness: group.informativeness,
                kappa,
                kappa_posterior_variance,
                provenance,
                information_distance,
                transformed_kappa,
            });
        }
    }

    let mut kappa_shrinkage = Vec::with_capacity(kappa_dim * candidates.len());
    for (l, kappa_id) in occasion_block.kappa_ids.iter().enumerate() {
        let population_variance = occasion_block.pi[l][l];
        let pinned = &pinned_variances[l];
        for &candidate in candidates {
            match candidate {
                KappaShrinkageCandidate::PosteriorVariance => {
                    let estimated = &estimated_variances[l];
                    let mean_individual_shrinkage_percent =
                        if population_variance > 0.0 && !estimated.is_empty() {
                            let mean_posterior_variance =
                                estimated.iter().sum::<f64>() / estimated.len() as f64;
                            (1.0 - mean_posterior_variance / population_variance) * 100.0
                        } else {
                            0.0
                        };
                    let pinned_mean_shrinkage_percent = if population_variance > 0.0
                        && !pinned.is_empty()
                    {
                        let mean_pinned_variance = pinned.iter().sum::<f64>() / pinned.len() as f64;
                        Some((1.0 - mean_pinned_variance / population_variance) * 100.0)
                    } else {
                        None
                    };
                    kappa_shrinkage.push(KappaShrinkage::PosteriorVariance(
                        PosteriorVarianceKappaShrinkage {
                            name: kappa_id.0.clone(),
                            population_variance,
                            estimated_count: estimated.len(),
                            mean_individual_shrinkage_percent,
                            pinned_count: pinned.len(),
                            pinned_mean_shrinkage_percent,
                            marginalized_count: marginalized_counts[l],
                        },
                    ));
                }
                KappaShrinkageCandidate::Pooled => {
                    let estimated = &estimated_values[l];
                    let (empirical_mean, empirical_sd) = pooled_mean_and_sd(estimated);
                    let population_sd = population_variance.sqrt();
                    let sd_shrinkage_percent = if population_sd > 0.0 {
                        (1.0 - empirical_sd / population_sd) * 100.0
                    } else {
                        0.0
                    };
                    let var_shrinkage_percent = if population_variance > 0.0 {
                        (1.0 - empirical_sd.powi(2) / population_variance) * 100.0
                    } else {
                        0.0
                    };
                    kappa_shrinkage.push(KappaShrinkage::Pooled(PooledKappaShrinkage {
                        name: kappa_id.0.clone(),
                        population_variance,
                        population_sd,
                        estimated_count: estimated.len(),
                        empirical_mean,
                        empirical_sd,
                        sd_shrinkage_percent,
                        var_shrinkage_percent,
                        pinned_count: pinned.len(),
                        marginalized_count: marginalized_counts[l],
                    }));
                }
                KappaShrinkageCandidate::PerIndex => {
                    let population_sd = population_variance.sqrt();
                    let buckets = index_accumulators[l]
                        .iter()
                        .map(|(&index, accumulator)| {
                            let (empirical_mean, empirical_sd) =
                                pooled_mean_and_sd(&accumulator.estimated_values);
                            let estimated_count = accumulator.estimated_values.len();
                            let low_n = estimated_count < MIN_INDEX_BUCKET_ESTIMATED_COUNT;
                            let (sd_shrinkage_percent, var_shrinkage_percent) = if low_n
                                || population_sd <= 0.0
                            {
                                (None, None)
                            } else {
                                (
                                    Some((1.0 - empirical_sd / population_sd) * 100.0),
                                    Some(
                                        (1.0 - empirical_sd.powi(2) / population_variance) * 100.0,
                                    ),
                                )
                            };
                            KappaIndexBucket {
                                index,
                                estimated_count,
                                empirical_mean,
                                empirical_sd,
                                sd_shrinkage_percent,
                                var_shrinkage_percent,
                                pinned_count: accumulator.pinned_count,
                                marginalized_count: accumulator.marginalized_count,
                                low_n,
                            }
                        })
                        .collect();
                    kappa_shrinkage.push(KappaShrinkage::PerIndex(PerIndexKappaShrinkage {
                        name: kappa_id.0.clone(),
                        population_variance,
                        population_sd,
                        buckets,
                    }));
                }
                KappaShrinkageCandidate::Stratified => {
                    let population_sd = population_variance.sqrt();
                    let mut cells = Vec::new();
                    for (&informativeness, stratum) in &stratum_accumulators[l] {
                        if !stratum.estimated_values.is_empty() {
                            let (empirical_mean, empirical_sd) =
                                pooled_mean_and_sd(&stratum.estimated_values);
                            let sd_shrinkage_percent = if population_sd > 0.0 {
                                (1.0 - empirical_sd / population_sd) * 100.0
                            } else {
                                0.0
                            };
                            let var_shrinkage_percent = if population_variance > 0.0 {
                                (1.0 - empirical_sd.powi(2) / population_variance) * 100.0
                            } else {
                                0.0
                            };
                            cells.push(StratumCell::Estimated {
                                informativeness,
                                estimated_count: stratum.estimated_values.len(),
                                empirical_mean,
                                empirical_sd,
                                sd_shrinkage_percent,
                                var_shrinkage_percent,
                            });
                        }
                        if !stratum.pinned_variances.is_empty() {
                            let mean_shrinkage_percent = if population_variance > 0.0 {
                                let mean_pinned_variance =
                                    stratum.pinned_variances.iter().sum::<f64>()
                                        / stratum.pinned_variances.len() as f64;
                                Some((1.0 - mean_pinned_variance / population_variance) * 100.0)
                            } else {
                                None
                            };
                            cells.push(StratumCell::Pinned {
                                informativeness,
                                pinned_count: stratum.pinned_variances.len(),
                                mean_shrinkage_percent,
                            });
                        }
                        if stratum.marginalized_count > 0 {
                            cells.push(StratumCell::Marginalized {
                                informativeness,
                                marginalized_count: stratum.marginalized_count,
                            });
                        }
                    }
                    kappa_shrinkage.push(KappaShrinkage::Stratified(StratifiedKappaShrinkage {
                        name: kappa_id.0.clone(),
                        population_variance,
                        population_sd,
                        cells,
                    }));
                }
                // Handled once, after this per-dimension loop, not per `l` — `d_info²_g` is a joint
                // quadratic form over a group's whole kappa vector (see `GeometryFirstKappaShrinkage`'s
                // doc comment), so it has nothing to add on each pass through `kappa_ids`.
                KappaShrinkageCandidate::GeometryFirst => {}
            }
        }
    }

    if compute_geometry_first {
        let estimated_median_information_distance = (!geometry_estimated_distances.is_empty())
            .then(|| percentile(&geometry_estimated_distances, 50.0));
        let estimated_p90_information_distance = (!geometry_estimated_distances.is_empty())
            .then(|| percentile(&geometry_estimated_distances, 90.0));
        let pinned_median_information_distance = (!geometry_pinned_distances.is_empty())
            .then(|| percentile(&geometry_pinned_distances, 50.0));
        kappa_shrinkage.push(KappaShrinkage::GeometryFirst(GeometryFirstKappaShrinkage {
            estimated_count: geometry_estimated_distances.len(),
            estimated_median_information_distance,
            estimated_p90_information_distance,
            pinned_count: geometry_pinned_distances.len(),
            pinned_median_information_distance,
            marginalized_count: geometry_marginalized_groups,
            mixed_provenance_count: geometry_mixed_groups,
        }));
    }

    let mut kappa_shape = Vec::new();
    for (l, kappa_id) in occasion_block.kappa_ids.iter().enumerate() {
        let values = &estimated_values[l];
        let run = match enable_shash {
            Some(enabled) => enabled,
            None => values.len() >= KAPPA_SHASH_AUTO_MIN_COUNT,
        };
        if !run || values.len() < 3 {
            continue;
        }
        let (shash, shash_failure) =
            match crate::variability::evaluate_shash_diagnostics(&kappa_id.0, values) {
                Ok(shash) => (Some(shash), None),
                Err(error) => (None, Some(error.to_string())),
            };
        kappa_shape.push(KappaShapeDiagnostic {
            name: kappa_id.0.clone(),
            estimated_count: values.len(),
            shash,
            shash_failure,
        });
    }

    Ok(OccasionPopulationDiagnostics {
        model_hash: model_hash.to_string(),
        candidates: candidates.to_vec(),
        kappa_shrinkage,
        subjects,
        provenance_summary: summary,
        kappa_shape,
    })
}

/// `p`-th percentile (`0.0..=100.0`) of `values`, linear-interpolated between the two nearest ranks
/// after sorting ascending. Only ever called on a non-empty slice
/// ([`compute_occasion_population_diagnostics`] checks emptiness first), but total rather than
/// panicking on one, for the same reason [`pooled_mean_and_sd`] is total on an empty slice.
fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rank = (p / 100.0) * (sorted.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        let frac = rank - lower as f64;
        sorted[lower] * (1.0 - frac) + sorted[upper] * frac
    }
}

/// Sample mean and SD (ddof = 1) of one kappa dimension's pooled `Estimated` values. `(0.0, 0.0)`
/// when empty; SD is `0.0` for a single value (matching `crate::diagnostics`'s eta-shrinkage
/// convention for `n_sub <= 1`). Pulled out of [`compute_occasion_population_diagnostics`]'s
/// per-dimension loop so the pooled candidate's aggregation is exercised directly, independent of
/// how many kappa dimensions a model declares.
fn pooled_mean_and_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / n;
    let variance = if values.len() > 1 {
        values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    (mean, variance.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iov_test_support::subject_from;
    use crate::occasion_population::{
        evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
    };
    use mantra_data::SubjectEvents;
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use mantra_types::math;
    use serde_json::json;

    /// One-compartment IV model, `CL_i = CL * exp(ETA_CL [+ KAPPA])` when `coupled` (kappa shares
    /// eta's own parameter), else `V_i = V * exp(KAPPA)` (kappa on a parameter eta never touches) —
    /// the same coupled/decoupled placement contrast issue #52 Stage 2's RQ3 uses
    /// (`iov_variance_component_evidence.rs`'s `Placement::{SameParameter,DifferentParameter}`),
    /// built directly here (rather than imported, since that module is a binary example) following
    /// `crate::iov_test_support::iv_iov_plan`'s verified schema.
    fn iv_plan(coupled: bool, omega: f64, pi: f64) -> ExecutableModelPlan {
        let cl_i = if coupled {
            json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_CL"},
                    {"op": "random_effect", "id": "KAPPA"}
                ]}}
            ]})
        } else {
            json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
            ]})
        };
        let v_i = if coupled {
            json!({"op": "fixed", "id": "V"})
        } else {
            json!({"op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA"}}
            ]})
        };
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-diagnostics-test-iv",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                    {
                        "id": "IOV", "effects": ["KAPPA"], "covariance": [[pi * pi]],
                        "level": {"occasion": {
                            "trigger": {"kind": "dose"},
                            "sharing": {"mode": "independent"},
                            "before_first_boundary": "own_occasion"
                        }}
                    }
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_i},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": v_i}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// `count` richly-sampled every-12h IV occasions, every occasion directly observed.
    fn subject_with_occasion_count(count: usize) -> SubjectEvents {
        let mut records = Vec::new();
        for occasion in 0..count {
            let start = 12.0 * occasion as f64;
            records.push((start, Some(100.0)));
            records.extend((1..=4).map(|i| (start + 2.0 * i as f64, None)));
        }
        subject_from(&records, 1.0)
    }

    /// Four richly-sampled every-dose IV occasions, every occasion directly observed.
    fn rich_subject() -> SubjectEvents {
        subject_with_occasion_count(4)
    }

    fn population(subjects: Vec<SubjectEvents>) -> SegmentedPopulation {
        SegmentedPopulation {
            total_records: subjects.iter().map(|s| s.events.len()).sum(),
            subjects,
            declarations: Default::default(),
        }
    }

    fn renamed(mut subject: SubjectEvents, name: &str) -> SubjectEvents {
        subject.subject = mantra_types::SubjectId(name.into());
        for record in &mut subject.events {
            record.subject = subject.subject.clone();
        }
        subject
    }

    fn evaluate_joint(
        model: &ExecutableModelPlan,
        pop: &SegmentedPopulation,
    ) -> OccasionPopulationEvaluation {
        evaluate_population_occasion_aware(
            model,
            pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::JointLaplace,
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap()
    }

    /// Issue #52 Stage 3: on a coupled (kappa-on-CL) design, posterior-variance shrinkage should be
    /// meaningfully lower (more information retained about kappa) than on the same subject with
    /// kappa decoupled from eta's own parameter (kappa-on-V, while eta stays on CL) — the subject's
    /// clearance-driven concentration profile lets a coupled kappa borrow information CL's own
    /// posterior curvature carries, which a decoupled kappa cannot. Uses `joint_laplace`
    /// (`OccasionPopulationTreatment::JointLaplace`) so every coordinate is
    /// [`KappaCoordinateProvenance::Estimated`] and the comparison isolates the coupling effect
    /// from screening/marginalization.
    #[test]
    fn posterior_variance_shrinkage_differs_between_coupled_and_decoupled_placement() {
        let coupled_model = iv_plan(true, 0.3, 0.3);
        let decoupled_model = iv_plan(false, 0.3, 0.3);
        let pop = population(vec![rich_subject()]);

        let coupled_eval = evaluate_joint(&coupled_model, &pop);
        let decoupled_eval = evaluate_joint(&decoupled_model, &pop);
        let coupled_report = compute_occasion_population_diagnostics(
            &coupled_model,
            &pop,
            "coupled",
            &coupled_eval,
            &[KappaShrinkageCandidate::PosteriorVariance],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let decoupled_report = compute_occasion_population_diagnostics(
            &decoupled_model,
            &pop,
            "decoupled",
            &decoupled_eval,
            &[KappaShrinkageCandidate::PosteriorVariance],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        assert_eq!(coupled_report.provenance_summary.pinned, 0);
        assert_eq!(coupled_report.provenance_summary.marginalized, 0);
        assert_eq!(coupled_report.provenance_summary.estimated, 4);
        assert_eq!(decoupled_report.provenance_summary.estimated, 4);

        let KappaShrinkage::PosteriorVariance(coupled_stats) = &coupled_report.kappa_shrinkage[0]
        else {
            panic!("expected PosteriorVariance rollup");
        };
        let KappaShrinkage::PosteriorVariance(decoupled_stats) =
            &decoupled_report.kappa_shrinkage[0]
        else {
            panic!("expected PosteriorVariance rollup");
        };
        let coupled_shrinkage = coupled_stats.mean_individual_shrinkage_percent;
        let decoupled_shrinkage = decoupled_stats.mean_individual_shrinkage_percent;
        assert!(
            coupled_shrinkage < decoupled_shrinkage - 1.0,
            "kappa-on-CL should shrink less (retain more information) than kappa-on-V, since it \
shares eta's own posterior curvature: coupled {coupled_shrinkage} vs decoupled {decoupled_shrinkage}"
        );
    }

    /// A subject dosed-and-sampled once, then dosed twice more with no further observations,
    /// marginalizes the trailing two occasion groups (issue #52 Stage 2's
    /// `structural_marginalization`, `crate::occasions::OccasionInformativeness::StructurallyNonInformative`)
    /// under the composed treatment. Those coordinates must report `kappa_posterior_variance:
    /// None`, never a fabricated 0/100, and must be counted under `marginalized`, not `estimated`.
    #[test]
    fn marginalized_groups_report_no_posterior_variance() {
        use crate::composed_latent_treatment::ComposedLatentTreatmentPolicy;

        let model = iv_plan(true, 0.3, 0.3);
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (4.0, None),
                (8.0, None),
                (48.0, Some(100.0)),
                (96.0, Some(100.0)),
            ],
            1.0,
        );
        let pop = population(vec![subject]);
        let evaluation = evaluate_population_occasion_aware(
            &model,
            &pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(
                    ComposedLatentTreatmentPolicy::production(),
                ),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap();
        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "marginalized",
            &evaluation,
            &[KappaShrinkageCandidate::PosteriorVariance],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        assert!(
            report.provenance_summary.marginalized > 0,
            "this design should marginalize the trailing unsampled occasions"
        );
        let marginalized_entries: Vec<_> = report
            .subjects
            .iter()
            .filter(|entry| {
                entry
                    .provenance
                    .iter()
                    .any(|p| matches!(p, KappaCoordinateProvenance::Marginalized))
            })
            .collect();
        assert!(!marginalized_entries.is_empty());
        for entry in marginalized_entries {
            for (variance, provenance) in
                entry.kappa_posterior_variance.iter().zip(&entry.provenance)
            {
                if matches!(provenance, KappaCoordinateProvenance::Marginalized) {
                    assert!(
                        variance.is_none(),
                        "a marginalized coordinate must report no posterior variance, got {variance:?}"
                    );
                }
            }
        }
    }

    /// A population/evaluation subject-count mismatch is a caller error (mixing two different
    /// runs), not a silently wrong report.
    #[test]
    fn mismatched_population_and_evaluation_is_rejected() {
        let model = iv_plan(true, 0.3, 0.3);
        let one_subject = population(vec![renamed(rich_subject(), "s1")]);
        let two_subjects = population(vec![
            renamed(rich_subject(), "s1"),
            renamed(rich_subject(), "s2"),
        ]);
        let evaluation = evaluate_joint(&model, &two_subjects);
        let result = compute_occasion_population_diagnostics(
            &model,
            &one_subject,
            "mismatch",
            &evaluation,
            &[KappaShrinkageCandidate::PosteriorVariance],
            GenericOdeSolverPolicy::default(),
        );
        assert!(result.is_err());
    }

    /// Four richly-sampled occasions, no screening applied (`ScreeningRule::RelativeInformation {
    /// threshold: 0.0 }` pins nothing, since a data information of exactly `0.0` is never `< 0.0`).
    /// Every coordinate is `Estimated`, so the pooled candidate's provenance-filtered sd/var
    /// shrinkage must equal a naive (unfiltered) pool of the same values exactly — this is a sanity
    /// check on the formula itself, isolated from the filtering behavior the next test covers.
    #[test]
    fn pooled_shrinkage_matches_naive_pooling_when_nothing_is_pinned() {
        use crate::composed_latent_treatment::{
            CarryOverTreatment, ComposedLatentTreatmentPolicy, ScreeningRule,
        };

        let model = iv_plan(false, 0.3, 0.5);
        let pop = population(vec![rich_subject()]);
        let evaluation = evaluate_population_occasion_aware(
            &model,
            &pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
                    structural_marginalization: false,
                    screening: ScreeningRule::RelativeInformation { threshold: 0.0 },
                    carry_over: CarryOverTreatment::Joint,
                }),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap();

        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "no-screening",
            &evaluation,
            &[KappaShrinkageCandidate::Pooled],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(report.provenance_summary.pinned, 0);
        assert_eq!(report.provenance_summary.marginalized, 0);

        let KappaShrinkage::Pooled(stats) = &report.kappa_shrinkage[0] else {
            panic!("expected Pooled rollup");
        };

        // Naive: pool every reported kappa mode directly, with no provenance filter at all — valid
        // here only because nothing was excluded, so the two computations must agree exactly.
        let naive_values: Vec<f64> = report.subjects.iter().map(|s| s.kappa[0]).collect();
        let (naive_mean, naive_sd) = pooled_mean_and_sd(&naive_values);
        assert_eq!(stats.estimated_count, naive_values.len());
        assert!((stats.empirical_mean - naive_mean).abs() < 1e-12);
        assert!((stats.empirical_sd - naive_sd).abs() < 1e-12);
    }

    /// Two richly-sampled occasions and two occasion whose own window has no observations at all
    /// (the last one has none afterward either, so it is data-uninformative under any screening
    /// rule) — with `structural_marginalization: false`, both sparse occasions stay in the search
    /// as pinned (not trimmed) coordinates once the screening threshold is raised. This is the
    /// concrete failure mode `validation/iov/SHRINKAGE.md`'s pooled section names: pinned
    /// coordinates sit exactly at their conditional prior mean, so folding them into a naive
    /// (unfiltered) pool collapses the empirical spread and *inflates* the reported shrinkage
    /// relative to the provenance-filtered (estimated-only) number.
    #[test]
    fn pooled_shrinkage_excludes_pinned_coordinates_and_naive_pooling_overstates_shrinkage() {
        use crate::composed_latent_treatment::{
            CarryOverTreatment, ComposedLatentTreatmentPolicy, ScreeningRule,
        };

        let model = iv_plan(false, 0.3, 0.5);
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (2.0, None),
                (4.0, None),
                (6.0, None),
                (8.0, None),
                (12.0, Some(100.0)),
                (24.0, Some(100.0)),
                (26.0, None),
                (28.0, None),
                (30.0, None),
                (32.0, None),
                (36.0, Some(100.0)),
            ],
            1.0,
        );
        let pop = population(vec![subject]);
        // Threshold picked empirically (see commit message) to pin the two sparse occasions'
        // near-zero-information coordinate while leaving the two richly-sampled ones estimated.
        let evaluation = evaluate_population_occasion_aware(
            &model,
            &pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
                    structural_marginalization: false,
                    screening: ScreeningRule::RelativeInformation { threshold: 1e-4 },
                    carry_over: CarryOverTreatment::Joint,
                }),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap();

        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "screened",
            &evaluation,
            &[KappaShrinkageCandidate::Pooled],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert!(
            report.provenance_summary.pinned > 0,
            "expected some occasions pinned at this threshold, got {:?}",
            report.provenance_summary
        );
        assert!(
            report.provenance_summary.estimated > 0,
            "expected some occasions still estimated at this threshold, got {:?}",
            report.provenance_summary
        );

        let KappaShrinkage::Pooled(filtered) = &report.kappa_shrinkage[0] else {
            panic!("expected Pooled rollup");
        };

        // Naive: pool every reported kappa mode (estimated AND pinned) with no provenance filter.
        let naive_values: Vec<f64> = report.subjects.iter().map(|s| s.kappa[0]).collect();
        let (_, naive_sd) = pooled_mean_and_sd(&naive_values);
        let population_sd = filtered.population_sd;
        let naive_sd_shrinkage_percent = if population_sd > 0.0 {
            (1.0 - naive_sd / population_sd) * 100.0
        } else {
            0.0
        };

        assert!(
            naive_sd_shrinkage_percent > filtered.sd_shrinkage_percent + 1.0,
            "pooling pinned coordinates in should overstate shrinkage relative to the \
provenance-filtered number: naive {naive_sd_shrinkage_percent} vs filtered \
{}",
            filtered.sd_shrinkage_percent
        );

        assert_eq!(
            filtered.estimated_count + filtered.pinned_count + filtered.marginalized_count,
            report.provenance_summary.estimated
                + report.provenance_summary.pinned
                + report.provenance_summary.marginalized
        );
    }

    /// `pooled_mean_and_sd` is the pure aggregation `compute_occasion_population_diagnostics` calls
    /// once per kappa dimension — exercised directly here with two independent synthetic samples to
    /// confirm the aggregation itself has no dimension hardcoded into it (no shared mutable state,
    /// no cross-contamination between what would be two different kappa dimensions' pooled sets).
    #[test]
    fn pooled_mean_and_sd_is_dimension_independent() {
        let dimension_a = [0.1, -0.2, 0.05, 0.3, -0.1];
        let dimension_b = [2.0, -2.0, 2.0, -2.0];

        let (mean_a, sd_a) = pooled_mean_and_sd(&dimension_a);
        let (mean_b, sd_b) = pooled_mean_and_sd(&dimension_b);

        let expected_mean_a = dimension_a.iter().sum::<f64>() / dimension_a.len() as f64;
        let expected_var_a = dimension_a
            .iter()
            .map(|v| (v - expected_mean_a).powi(2))
            .sum::<f64>()
            / (dimension_a.len() as f64 - 1.0);
        assert!((mean_a - expected_mean_a).abs() < 1e-12);
        assert!((sd_a - expected_var_a.sqrt()).abs() < 1e-12);

        // dimension_b's mean is exactly 0 and its values are far from dimension_a's — if the two
        // calls shared any state, this would leak into dimension_a's already-checked answer above.
        assert!((mean_b - 0.0).abs() < 1e-12);
        assert!(sd_b > 0.0);

        assert_eq!(pooled_mean_and_sd(&[]), (0.0, 0.0));
        assert_eq!(pooled_mean_and_sd(&[5.0]), (5.0, 0.0));
    }

    /// Issue #52 Stage 3, `PerIndex`'s reason for existing: a heterogeneous-K population (5
    /// subjects with 6 occasions each, 1 subject with 9) produces low-index buckets every subject
    /// contributes to and high-index buckets only the K=9 subject reaches. `JointLaplace` (no
    /// screening) keeps every coordinate `Estimated`, isolating the low-n guard from provenance
    /// filtering (the next test covers that). Bucket membership is exact and known in advance —
    /// this also checks that directly, not just the guard.
    #[test]
    fn per_index_profile_reflects_heterogeneous_k_bucket_membership_and_flags_low_n() {
        let model = iv_plan(false, 0.3, 0.4);
        let mut subjects: Vec<SubjectEvents> = (0..5)
            .map(|i| renamed(subject_with_occasion_count(6), &format!("s{i}")))
            .collect();
        subjects.push(renamed(subject_with_occasion_count(9), "s-long"));
        let pop = population(subjects);
        let evaluation = evaluate_joint(&model, &pop);

        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "heterogeneous-k",
            &evaluation,
            &[KappaShrinkageCandidate::PerIndex],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let KappaShrinkage::PerIndex(profile) = &report.kappa_shrinkage[0] else {
            panic!("expected PerIndex rollup");
        };
        assert_eq!(
            profile.buckets.len(),
            9,
            "expected one bucket per occasion index 0..=8 (the K=9 subject's widest span)"
        );
        // Buckets come out of a `BTreeMap`, so ascending index order is structural, not incidental.
        assert!(profile
            .buckets
            .windows(2)
            .all(|pair| pair[0].index < pair[1].index));

        for bucket in &profile.buckets {
            let expected_count = if bucket.index < 6 { 6 } else { 1 };
            assert_eq!(
                bucket.estimated_count, expected_count,
                "index {} should have {expected_count} contributing subjects, bucket: {bucket:?}",
                bucket.index
            );
            assert_eq!(bucket.pinned_count, 0);
            assert_eq!(bucket.marginalized_count, 0);
            if expected_count < MIN_INDEX_BUCKET_ESTIMATED_COUNT {
                assert!(
                    bucket.low_n,
                    "index {} has only {expected_count} subjects, below the n={MIN_INDEX_BUCKET_ESTIMATED_COUNT} guard, \
but was not flagged low_n",
                    bucket.index
                );
                assert!(
                    bucket.sd_shrinkage_percent.is_none() && bucket.var_shrinkage_percent.is_none(),
                    "a low-n bucket must never report a shrinkage percentage, got {bucket:?}"
                );
            } else {
                assert!(
                    !bucket.low_n,
                    "index {} should be well-supported",
                    bucket.index
                );
                assert!(
                    bucket.sd_shrinkage_percent.is_some() && bucket.var_shrinkage_percent.is_some(),
                    "a well-supported bucket must report a shrinkage percentage, got {bucket:?}"
                );
            }
        }

        // The single-subject tail buckets (index 6..=8) must not silently read as spurious 100%
        // shrinkage — `SD` of one point is trivially `0.0`, which `low_n` exists to keep from being
        // interpreted as "fully shrunk."
        let tail_bucket = profile.buckets.iter().find(|b| b.index == 8).unwrap();
        assert_eq!(tail_bucket.estimated_count, 1);
        assert_eq!(tail_bucket.empirical_sd, 0.0);
        assert!(tail_bucket.sd_shrinkage_percent.is_none());
    }

    /// Issue #52 Stage 3: the per-index candidate's provenance filtering must apply per bucket, not
    /// just to the population-wide pool `Pooled` already covers. Two subjects with the sparse/rich
    /// occasion pattern *swapped* relative to each other (`subject_a` pins occasions 0 and 2,
    /// estimates 1 and 3; `subject_b` is the mirror image) guarantee every index has one `Estimated`
    /// and one `Pinned` contribution — the exact case where "exclude from the pool" and "exclude
    /// from the global pool but leave in each bucket" would give different, both-wrong answers if
    /// filtering only happened once instead of per bucket.
    #[test]
    fn per_index_bucket_excludes_pinned_coordinates_seen_at_the_same_index() {
        use crate::composed_latent_treatment::{
            CarryOverTreatment, ComposedLatentTreatmentPolicy, ScreeningRule,
        };

        let model = iv_plan(false, 0.3, 0.5);
        let subject_a = renamed(
            subject_from(
                &[
                    (0.0, Some(100.0)),
                    (2.0, None),
                    (4.0, None),
                    (6.0, None),
                    (8.0, None),
                    (12.0, Some(100.0)),
                    (24.0, Some(100.0)),
                    (26.0, None),
                    (28.0, None),
                    (30.0, None),
                    (32.0, None),
                    (36.0, Some(100.0)),
                ],
                1.0,
            ),
            "a",
        );
        let subject_b = renamed(
            subject_from(
                &[
                    (0.0, Some(100.0)),
                    (12.0, Some(100.0)),
                    (14.0, None),
                    (16.0, None),
                    (18.0, None),
                    (20.0, None),
                    (24.0, Some(100.0)),
                    (36.0, Some(100.0)),
                    (38.0, None),
                    (40.0, None),
                    (42.0, None),
                    (44.0, None),
                ],
                1.0,
            ),
            "b",
        );
        let pop = population(vec![subject_a, subject_b]);
        let evaluation = evaluate_population_occasion_aware(
            &model,
            &pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
                    structural_marginalization: false,
                    screening: ScreeningRule::RelativeInformation { threshold: 1e-4 },
                    carry_over: CarryOverTreatment::Joint,
                }),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap();

        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "mixed-index",
            &evaluation,
            &[KappaShrinkageCandidate::PerIndex],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let mixed_index = report
            .subjects
            .iter()
            .filter(|s| matches!(s.provenance[0], KappaCoordinateProvenance::Estimated))
            .map(|s| s.index)
            .find(|&index| {
                report.subjects.iter().any(|other| {
                    other.index == index
                        && matches!(
                            other.provenance[0],
                            KappaCoordinateProvenance::Pinned { .. }
                        )
                })
            })
            .expect(
                "the swapped sparse/rich design should produce at least one index with mixed \
provenance across subject_a and subject_b",
            );

        let KappaShrinkage::PerIndex(profile) = &report.kappa_shrinkage[0] else {
            panic!("expected PerIndex rollup");
        };
        let bucket = profile
            .buckets
            .iter()
            .find(|bucket| bucket.index == mixed_index)
            .unwrap();

        let estimated_values_at_index: Vec<f64> = report
            .subjects
            .iter()
            .filter(|s| {
                s.index == mixed_index
                    && matches!(s.provenance[0], KappaCoordinateProvenance::Estimated)
            })
            .map(|s| s.kappa[0])
            .collect();
        assert!(
            bucket.pinned_count > 0,
            "expected the mixed index to have a pinned contribution too, bucket: {bucket:?}"
        );
        assert_eq!(bucket.estimated_count, estimated_values_at_index.len());

        let (expected_mean, expected_sd) = pooled_mean_and_sd(&estimated_values_at_index);
        assert!(
            (bucket.empirical_mean - expected_mean).abs() < 1e-12,
            "bucket empirical_mean must reflect only the Estimated contribution(s) at this index, \
not the Pinned one too: got {}, expected {expected_mean}",
            bucket.empirical_mean
        );
        assert!((bucket.empirical_sd - expected_sd).abs() < 1e-12);
    }

    /// The three-occasion design `Stratified`'s tests below share: dose+observation occasions at
    /// `t=0,5,12` (each `DirectlyObserved`), a dose at `t=24` followed only by an unsampled window
    /// (`CarryOverOnly`, since a later observation at `t=36` exists), and a final dose at `t=36`
    /// (`StructurallyNonInformative` under `structural_marginalization: false` — no observation
    /// exists at or after it, but nothing trims it, so screening decides its fate instead).
    fn stratified_probe_subject() -> SubjectEvents {
        subject_from(
            &[
                (0.0, Some(100.0)),
                (5.0, Some(100.0)),
                (12.0, Some(100.0)),
                (24.0, None),
                (26.0, None),
                (28.0, None),
                (30.0, None),
                (32.0, None),
                (36.0, Some(100.0)),
            ],
            1.0,
        )
    }

    fn evaluate_stratified_probe_at_threshold(
        model: &ExecutableModelPlan,
        pop: &SegmentedPopulation,
        threshold: f64,
    ) -> OccasionPopulationEvaluation {
        use crate::composed_latent_treatment::{
            CarryOverTreatment, ComposedLatentTreatmentPolicy, ScreeningRule,
        };

        evaluate_population_occasion_aware(
            model,
            pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
                    structural_marginalization: false,
                    screening: ScreeningRule::RelativeInformation { threshold },
                    carry_over: CarryOverTreatment::Joint,
                }),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap()
    }

    /// Issue #52 Stage 3, `Stratified`'s anti-circularity requirement
    /// (`validation/iov/SHRINKAGE.md`): stratum *membership* — which `OccasionInformativeness`
    /// class a group belongs to — must come from the timeline alone and stay fixed regardless of
    /// the screening threshold, even though *provenance within* a stratum is exactly what the
    /// threshold controls. A stratification that instead keyed on the policy's own outcome would
    /// trivially read "100% shrinkage below threshold" by construction; this test demonstrates the
    /// two are actually decoupled, not merely documented as decoupled.
    ///
    /// At a near-zero threshold nothing is pinned except the structurally uninformative group,
    /// which no threshold can rescue (data information there is exactly `0.0`); at `threshold =
    /// 100.0` the `CarryOverOnly` group is fully pinned while `DirectlyObserved` is untouched
    /// (empirically confirmed by probing this exact design — see the commit message).
    #[test]
    fn stratum_membership_is_threshold_invariant_while_provenance_within_it_is_not() {
        let model = iv_plan(false, 0.3, 0.5);
        let pop = population(vec![stratified_probe_subject()]);

        let low = evaluate_stratified_probe_at_threshold(&model, &pop, 1e-6);
        let high = evaluate_stratified_probe_at_threshold(&model, &pop, 100.0);

        let low_report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "low",
            &low,
            &[KappaShrinkageCandidate::Stratified],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let high_report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "high",
            &high,
            &[KappaShrinkageCandidate::Stratified],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        // Stratum membership: every group's informativeness, keyed by group index, is identical
        // across the two runs — it is computed by `build_subject_schedule` from the timeline
        // alone, before either run's policy is even consulted.
        let mut low_informativeness: Vec<_> = low_report
            .subjects
            .iter()
            .map(|s| (s.group, s.informativeness))
            .collect();
        let mut high_informativeness: Vec<_> = high_report
            .subjects
            .iter()
            .map(|s| (s.group, s.informativeness))
            .collect();
        low_informativeness.sort_by_key(|&(group, _)| group);
        high_informativeness.sort_by_key(|&(group, _)| group);
        assert_eq!(
            low_informativeness, high_informativeness,
            "stratum membership must not depend on the screening threshold"
        );

        // Provenance within a stratum: the opposite must be true. `CarryOverOnly` is fully
        // `Estimated` at the low threshold and fully `Pinned` at the high one.
        let KappaShrinkage::Stratified(low_stats) = &low_report.kappa_shrinkage[0] else {
            panic!("expected Stratified rollup");
        };
        let KappaShrinkage::Stratified(high_stats) = &high_report.kappa_shrinkage[0] else {
            panic!("expected Stratified rollup");
        };
        let carry_over_estimated_at = |cells: &[StratumCell]| {
            cells.iter().any(|cell| {
                matches!(
                    cell,
                    StratumCell::Estimated {
                        informativeness: OccasionInformativeness::CarryOverOnly,
                        ..
                    }
                )
            })
        };
        let carry_over_pinned_at = |cells: &[StratumCell]| {
            cells.iter().any(|cell| {
                matches!(
                    cell,
                    StratumCell::Pinned {
                        informativeness: OccasionInformativeness::CarryOverOnly,
                        ..
                    }
                )
            })
        };
        assert!(
            carry_over_estimated_at(&low_stats.cells) && !carry_over_pinned_at(&low_stats.cells),
            "at a near-zero threshold, CarryOverOnly should be Estimated, not Pinned: {:?}",
            low_stats.cells
        );
        assert!(
            carry_over_pinned_at(&high_stats.cells) && !carry_over_estimated_at(&high_stats.cells),
            "at threshold=100, CarryOverOnly should be fully Pinned: {:?}",
            high_stats.cells
        );

        // DirectlyObserved, by contrast, stays Estimated at both thresholds — its own data
        // information is high enough that this policy change alone doesn't touch it.
        let directly_observed_estimated_at = |cells: &[StratumCell]| {
            cells.iter().any(|cell| {
                matches!(
                    cell,
                    StratumCell::Estimated {
                        informativeness: OccasionInformativeness::DirectlyObserved,
                        ..
                    }
                )
            })
        };
        assert!(directly_observed_estimated_at(&low_stats.cells));
        assert!(directly_observed_estimated_at(&high_stats.cells));
    }

    /// Issue #52 Stage 3: the `(informativeness, provenance)` cross-tab must actually discriminate,
    /// not just relabel what `Pooled`/`PerIndex` already report. At `threshold = 10_000.0` on
    /// `stratified_probe_subject`, every group's kappa coordinate is pinned — `DirectlyObserved`
    /// included — so `(CarryOverOnly, Pinned)` and `(DirectlyObserved, Pinned)` both occur in the
    /// same report, as two distinct cells, not folded into one "Pinned" number.
    #[test]
    fn cross_tab_distinguishes_pinned_by_informativeness() {
        let model = iv_plan(false, 0.3, 0.5);
        let pop = population(vec![stratified_probe_subject()]);
        let evaluation = evaluate_stratified_probe_at_threshold(&model, &pop, 10_000.0);

        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "all-pinned",
            &evaluation,
            &[KappaShrinkageCandidate::Stratified],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let KappaShrinkage::Stratified(stats) = &report.kappa_shrinkage[0] else {
            panic!("expected Stratified rollup");
        };

        let carry_over_pinned = stats.cells.iter().find(|cell| {
            matches!(
                cell,
                StratumCell::Pinned {
                    informativeness: OccasionInformativeness::CarryOverOnly,
                    ..
                }
            )
        });
        let directly_observed_pinned = stats.cells.iter().find(|cell| {
            matches!(
                cell,
                StratumCell::Pinned {
                    informativeness: OccasionInformativeness::DirectlyObserved,
                    ..
                }
            )
        });
        assert!(
            carry_over_pinned.is_some() && directly_observed_pinned.is_some(),
            "expected both (CarryOverOnly, Pinned) and (DirectlyObserved, Pinned) cells, got {:?}",
            stats.cells
        );
        // Two distinct cells, not one cross-informativeness "Pinned" total.
        assert_ne!(carry_over_pinned, directly_observed_pinned);
        let StratumCell::Pinned {
            pinned_count: carry_over_count,
            ..
        } = carry_over_pinned.unwrap()
        else {
            unreachable!()
        };
        let StratumCell::Pinned {
            pinned_count: directly_observed_count,
            ..
        } = directly_observed_pinned.unwrap()
        else {
            unreachable!()
        };
        assert_eq!(*carry_over_count, 2, "the two sparse-window occasions");
        assert_eq!(
            *directly_observed_count, 1,
            "the one now-pinned DirectlyObserved occasion"
        );
    }

    /// A `Marginalized` stratum cell reports only a count — never a fabricated variance statistic
    /// — reusing `marginalized_groups_report_no_posterior_variance`'s design (trailing unsampled
    /// occasions trimmed by `structural_marginalization`).
    #[test]
    fn stratified_marginalized_cell_reports_count_only() {
        use crate::composed_latent_treatment::ComposedLatentTreatmentPolicy;

        let model = iv_plan(true, 0.3, 0.3);
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (4.0, None),
                (8.0, None),
                (48.0, Some(100.0)),
                (96.0, Some(100.0)),
            ],
            1.0,
        );
        let pop = population(vec![subject]);
        let evaluation = evaluate_population_occasion_aware(
            &model,
            &pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(
                    ComposedLatentTreatmentPolicy::production(),
                ),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap();
        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "marginalized-stratified",
            &evaluation,
            &[KappaShrinkageCandidate::Stratified],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let KappaShrinkage::Stratified(stats) = &report.kappa_shrinkage[0] else {
            panic!("expected Stratified rollup");
        };
        let marginalized_cell = stats
            .cells
            .iter()
            .find(|cell| matches!(cell, StratumCell::Marginalized { .. }))
            .expect("this design should marginalize its trailing unsampled occasions");
        let StratumCell::Marginalized {
            marginalized_count, ..
        } = marginalized_cell
        else {
            unreachable!()
        };
        assert!(*marginalized_count > 0);
        assert_eq!(*marginalized_count, report.provenance_summary.marginalized);
    }

    /// Every coordinate lands in exactly one `(informativeness, provenance)` cell — no
    /// double-counting or silent drops — mirroring the `n_estimated + n_pinned + n_marginalized =
    /// total` invariant `Pooled`/`PerIndex` already check for their own bucketings.
    #[test]
    fn stratified_cells_account_for_every_coordinate() {
        let model = iv_plan(false, 0.3, 0.5);
        let pop = population(vec![stratified_probe_subject()]);
        for threshold in [1e-6, 1.0, 100.0, 10_000.0] {
            let evaluation = evaluate_stratified_probe_at_threshold(&model, &pop, threshold);
            let report = compute_occasion_population_diagnostics(
                &model,
                &pop,
                "accounting",
                &evaluation,
                &[KappaShrinkageCandidate::Stratified],
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let KappaShrinkage::Stratified(stats) = &report.kappa_shrinkage[0] else {
                panic!("expected Stratified rollup");
            };

            let mut estimated_total = 0usize;
            let mut pinned_total = 0usize;
            let mut marginalized_total = 0usize;
            for cell in &stats.cells {
                match cell {
                    StratumCell::Estimated {
                        estimated_count, ..
                    } => estimated_total += estimated_count,
                    StratumCell::Pinned { pinned_count, .. } => pinned_total += pinned_count,
                    StratumCell::Marginalized {
                        marginalized_count, ..
                    } => marginalized_total += marginalized_count,
                }
            }
            assert_eq!(
                estimated_total, report.provenance_summary.estimated,
                "threshold {threshold}"
            );
            assert_eq!(
                pinned_total, report.provenance_summary.pinned,
                "threshold {threshold}"
            );
            assert_eq!(
                marginalized_total, report.provenance_summary.marginalized,
                "threshold {threshold}"
            );
        }
    }

    fn evaluate_geometry_first(
        model: &ExecutableModelPlan,
        pop: &SegmentedPopulation,
        evaluation: &OccasionPopulationEvaluation,
        label: &str,
    ) -> OccasionPopulationDiagnostics {
        compute_occasion_population_diagnostics(
            model,
            pop,
            label,
            evaluation,
            &[KappaShrinkageCandidate::GeometryFirst],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
    }

    /// Issue #81 axis 1: `subject_fisher_information_override` must actually be consulted in place
    /// of the module's own kernel, not silently ignored — a zeroed override forces every group's
    /// information distance to exactly zero, distinguishing it from the real kernel's necessarily
    /// positive result on this richly-sampled fixture.
    #[test]
    fn geometry_first_uses_the_supplied_override_instead_of_its_own_kernel() {
        let model = iv_plan(false, 0.3, 0.4);
        let pop = population(vec![rich_subject()]);
        let evaluation = evaluate_joint(&model, &pop);
        let subject_id = pop.subjects[0].subject.clone();

        let baseline = compute_occasion_population_diagnostics_with_shape(
            &model,
            &pop,
            "baseline",
            &evaluation,
            &[KappaShrinkageCandidate::GeometryFirst],
            GenericOdeSolverPolicy::default(),
            None,
            None,
        )
        .unwrap();

        // n = eta_dim(1) + kappa_dim(1) * group_count(4, one per occasion under `independent`
        // sharing) = 5.
        let n = 5;
        let mut overrides = std::collections::BTreeMap::new();
        overrides.insert(subject_id, vec![vec![0.0; n]; n]);

        let overridden = compute_occasion_population_diagnostics_with_shape(
            &model,
            &pop,
            "overridden",
            &evaluation,
            &[KappaShrinkageCandidate::GeometryFirst],
            GenericOdeSolverPolicy::default(),
            None,
            Some(&overrides),
        )
        .unwrap();

        let distance = |report: &OccasionPopulationDiagnostics| {
            let KappaShrinkage::GeometryFirst(stats) = &report.kappa_shrinkage[0] else {
                panic!("expected GeometryFirst");
            };
            stats.estimated_median_information_distance.unwrap()
        };
        assert!(
            distance(&baseline) > 0.0,
            "real data on a rich fixture should produce a positive distance"
        );
        assert_eq!(
            distance(&overridden),
            0.0,
            "a zeroed override should be used verbatim, not the module's own kernel"
        );
    }

    /// Issue #81 axis 1: an override missing a subject must error, never silently fall back to the
    /// group-oblivious kernel (that fallback is exactly the bug the override exists to avoid).
    #[test]
    fn geometry_first_errors_when_override_is_missing_a_subject() {
        let model = iv_plan(false, 0.3, 0.4);
        let pop = population(vec![rich_subject()]);
        let evaluation = evaluate_joint(&model, &pop);
        let overrides: std::collections::BTreeMap<SubjectId, Vec<Vec<f64>>> =
            std::collections::BTreeMap::new();

        let error = compute_occasion_population_diagnostics_with_shape(
            &model,
            &pop,
            "missing",
            &evaluation,
            &[KappaShrinkageCandidate::GeometryFirst],
            GenericOdeSolverPolicy::default(),
            None,
            Some(&overrides),
        )
        .unwrap_err();
        assert!(error.to_string().contains("override"), "{error}");
    }

    /// Issue #52 Stage 3, geometry-first's core discriminating test
    /// (`validation/iov/SHRINKAGE.md`): `d_info²_g = κ̂_g^T I_g(κ̂_g) κ̂_g` depends on the data-only
    /// Fisher information and the mode, not on `Π` directly, so at fixed simulated data it stays
    /// roughly stable as `π` varies. The specific wrong-implementation failure mode the plan names
    /// — using the prior precision `Π⁻¹` instead of the data Fisher information — is built here
    /// inline (never as production code) as `κ̂_g^2 / Π_ll`, which must visibly scale down as `π`
    /// grows (`Π_ll` grows, so `1/Π_ll` shrinks).
    ///
    /// The mode `κ̂_g` itself shifts with `π` (larger `π` weakens the prior's pull toward zero, so
    /// the mode moves *further* from the prior mean as `π` grows here, unlike a fixed-mode reading
    /// of "stable" would suggest), so "stable" means "does not track `1/π²`," not "bit-identical."
    /// Tolerances below were set from this test's own measured output over `π ∈ {0.2, 0.4, 0.8}`
    /// (a 4x sweep): the correct quantity's ratio (`π=0.8` value / `π=0.2` value) came out to
    /// `1.91`, while the wrong form (`κ̂² / Π_ll`) came out to `0.12` — an 8x-larger swing in the
    /// opposite direction, exactly the `1/π²`-style behavior the wrong formula is expected to show.
    /// The assertions require the correct form's ratio to stay within `[0.5, 3.0]` (well clear of
    /// `1.91`, so a modest change elsewhere in the mode search does not make this test flaky) and
    /// the wrong form's ratio to stay under `0.2` (well clear of `0.12`), plus a direct comparison
    /// that the correct form's ratio is more than double the wrong form's.
    #[test]
    fn geometry_first_information_distance_is_stable_under_pi_while_the_prior_precision_form_is_not(
    ) {
        let pop = population(vec![rich_subject()]);
        let pi_values = [0.2, 0.4, 0.8];

        let mut correct_means = Vec::new();
        let mut wrong_means = Vec::new();
        for &pi in &pi_values {
            let model = iv_plan(false, 0.3, pi);
            let evaluation = evaluate_joint(&model, &pop);
            let report = evaluate_geometry_first(&model, &pop, &evaluation, "pi-sweep");

            let correct: Vec<f64> = report
                .subjects
                .iter()
                .map(|s| {
                    s.information_distance
                        .expect("no screening: nothing pinned")
                })
                .collect();
            let population_variance = model.occasion_block.as_ref().unwrap().pi[0][0];
            let wrong: Vec<f64> = report
                .subjects
                .iter()
                .map(|s| s.kappa[0] * s.kappa[0] / population_variance)
                .collect();

            correct_means.push(correct.iter().sum::<f64>() / correct.len() as f64);
            wrong_means.push(wrong.iter().sum::<f64>() / wrong.len() as f64);
        }

        let correct_ratio = correct_means[2] / correct_means[0];
        let wrong_ratio = wrong_means[2] / wrong_means[0];
        assert!(
            (0.5..3.0).contains(&correct_ratio),
            "d_info^2 (correct) should stay roughly stable across pi in [0.2, 0.8]: ratio \
{correct_ratio}, values {correct_means:?}"
        );
        assert!(
            wrong_ratio < 0.2,
            "kappa^2/Pi_ll (the wrong form) should fall sharply as pi grows: ratio {wrong_ratio}, \
values {wrong_means:?}"
        );
        assert!(
            correct_ratio > wrong_ratio * 2.0,
            "the correct form must move far less than the wrong one over the same sweep: correct \
ratio {correct_ratio} vs wrong ratio {wrong_ratio}"
        );
    }

    /// A subject with real η–κ coupling (kappa-on-CL, sharing eta's own parameter, the same
    /// `posterior_variance_shrinkage_differs_between_coupled_and_decoupled_placement` contrast)
    /// reports a different `d_info²_g` than the same subject with kappa decoupled from eta's own
    /// parameter — the information-weighted distance is computed from the actual data curvature on
    /// this design, not a decoupled approximation of it.
    #[test]
    fn geometry_first_information_distance_differs_between_coupled_and_decoupled_placement() {
        let pop = population(vec![rich_subject()]);
        let coupled_model = iv_plan(true, 0.3, 0.3);
        let decoupled_model = iv_plan(false, 0.3, 0.3);

        let coupled_eval = evaluate_joint(&coupled_model, &pop);
        let decoupled_eval = evaluate_joint(&decoupled_model, &pop);
        let coupled_report =
            evaluate_geometry_first(&coupled_model, &pop, &coupled_eval, "coupled");
        let decoupled_report =
            evaluate_geometry_first(&decoupled_model, &pop, &decoupled_eval, "decoupled");

        let KappaShrinkage::GeometryFirst(coupled_stats) = &coupled_report.kappa_shrinkage[0]
        else {
            panic!("expected GeometryFirst rollup");
        };
        let KappaShrinkage::GeometryFirst(decoupled_stats) = &decoupled_report.kappa_shrinkage[0]
        else {
            panic!("expected GeometryFirst rollup");
        };
        let coupled_median = coupled_stats
            .estimated_median_information_distance
            .expect("no screening: nothing pinned");
        let decoupled_median = decoupled_stats
            .estimated_median_information_distance
            .expect("no screening: nothing pinned");
        assert!(
            (coupled_median - decoupled_median).abs() > 1e-9 * decoupled_median.max(1.0),
            "coupled and decoupled placement should produce different information distances: \
coupled {coupled_median} vs decoupled {decoupled_median}"
        );
    }

    /// Reusing `marginalized_groups_report_no_posterior_variance`'s design: a subject whose
    /// trailing occasion groups are structurally marginalized must report
    /// `information_distance: None` for those groups under `GeometryFirst` too — a marginalized
    /// group's kappa was never part of any evaluated problem, so no information distance exists to
    /// report, fabricated or otherwise.
    #[test]
    fn geometry_first_marginalized_groups_report_no_information_distance() {
        use crate::composed_latent_treatment::ComposedLatentTreatmentPolicy;

        let model = iv_plan(true, 0.3, 0.3);
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (4.0, None),
                (8.0, None),
                (48.0, Some(100.0)),
                (96.0, Some(100.0)),
            ],
            1.0,
        );
        let pop = population(vec![subject]);
        let evaluation = evaluate_population_occasion_aware(
            &model,
            &pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(
                    ComposedLatentTreatmentPolicy::production(),
                ),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap();
        let report = evaluate_geometry_first(&model, &pop, &evaluation, "marginalized-geometry");

        assert!(report.provenance_summary.marginalized > 0);
        let KappaShrinkage::GeometryFirst(stats) = &report.kappa_shrinkage[0] else {
            panic!("expected GeometryFirst rollup");
        };
        assert!(stats.marginalized_count > 0);

        for entry in &report.subjects {
            let group_marginalized = entry
                .provenance
                .iter()
                .any(|p| matches!(p, KappaCoordinateProvenance::Marginalized));
            if group_marginalized {
                assert!(
                    entry.information_distance.is_none(),
                    "a marginalized group must report no information distance, got {:?}",
                    entry.information_distance
                );
            }
        }
    }

    /// A pinned coordinate's `d_info²_g` is reported (not `None`) but its `provenance` still reads
    /// `Pinned` — reusing `pooled_shrinkage_excludes_pinned_coordinates_...`'s design, which pins
    /// two sparse occasions' coordinates at a moderate screening threshold while estimating two
    /// richly-sampled ones.
    #[test]
    fn geometry_first_reports_pinned_groups_with_provenance_intact() {
        use crate::composed_latent_treatment::{
            CarryOverTreatment, ComposedLatentTreatmentPolicy, ScreeningRule,
        };

        let model = iv_plan(false, 0.3, 0.5);
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (2.0, None),
                (4.0, None),
                (6.0, None),
                (8.0, None),
                (12.0, Some(100.0)),
                (24.0, Some(100.0)),
                (26.0, None),
                (28.0, None),
                (30.0, None),
                (32.0, None),
                (36.0, Some(100.0)),
            ],
            1.0,
        );
        let pop = population(vec![subject]);
        let evaluation = evaluate_population_occasion_aware(
            &model,
            &pop,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
                    structural_marginalization: false,
                    screening: ScreeningRule::RelativeInformation { threshold: 1e-4 },
                    carry_over: CarryOverTreatment::Joint,
                }),
                tolerance: 1e-6,
                max_iterations: 100,
                generic_ode_solver: GenericOdeSolverPolicy::default(),
                population_carry_over_budget: None,
            },
        )
        .unwrap();
        let report = evaluate_geometry_first(&model, &pop, &evaluation, "pinned-geometry");

        assert!(report.provenance_summary.pinned > 0);
        let pinned_entries: Vec<_> = report
            .subjects
            .iter()
            .filter(|s| {
                s.provenance
                    .iter()
                    .all(|p| matches!(p, KappaCoordinateProvenance::Pinned { .. }))
            })
            .collect();
        assert!(
            !pinned_entries.is_empty(),
            "expected at least one fully-pinned occasion group at this threshold"
        );
        for entry in &pinned_entries {
            assert!(
                entry.information_distance.is_some(),
                "a pinned group's information distance must be reported, not None"
            );
        }

        let KappaShrinkage::GeometryFirst(stats) = &report.kappa_shrinkage[0] else {
            panic!("expected GeometryFirst rollup");
        };
        assert_eq!(stats.pinned_count, pinned_entries.len());
        assert!(stats.pinned_median_information_distance.is_some());
    }

    /// Decision Gate 2 (issue #52 Stage 3, `validation/iov/SHRINKAGE.md`): the default candidate
    /// set is every candidate except `GeometryFirst`, pinned exactly so it cannot silently drift —
    /// the same reason `ComposedLatentTreatmentPolicy::production()` is pinned by its own test.
    #[test]
    fn default_candidates_excludes_geometry_first_and_is_pinned() {
        assert_eq!(
            KappaShrinkageCandidate::default_candidates(),
            &[
                KappaShrinkageCandidate::PosteriorVariance,
                KappaShrinkageCandidate::Pooled,
                KappaShrinkageCandidate::PerIndex,
                KappaShrinkageCandidate::Stratified,
            ]
        );
        assert!(!KappaShrinkageCandidate::default_candidates()
            .contains(&KappaShrinkageCandidate::GeometryFirst));
    }

    /// The list-based API's whole point (issue #52 Stage 3): a caller can request `GeometryFirst`
    /// explicitly alongside the defaults in one call, and it actually runs — list membership is
    /// the only opt-in mechanism, so this is the test that the opt-in path is not just declared but
    /// functional. Also confirms one multi-candidate call produces the same per-candidate numbers
    /// as separate single-candidate calls would, since the refactor from "one candidate per call"
    /// to "a list per call" must be a pure refactor of how results are gathered, not a behavior
    /// change in what each candidate computes.
    #[test]
    fn explicit_candidate_list_runs_geometry_first_and_matches_separate_calls() {
        let model = iv_plan(true, 0.3, 0.3);
        let pop = population(vec![rich_subject()]);
        let evaluation = evaluate_joint(&model, &pop);

        let mut requested = KappaShrinkageCandidate::default_candidates().to_vec();
        requested.push(KappaShrinkageCandidate::GeometryFirst);
        let combined = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "combined",
            &evaluation,
            &requested,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        assert_eq!(combined.candidates, requested);
        // Four default candidates x one kappa dimension, plus GeometryFirst's one joint entry.
        assert_eq!(combined.kappa_shrinkage.len(), 4 + 1);
        assert!(combined
            .kappa_shrinkage
            .iter()
            .any(|k| matches!(k, KappaShrinkage::GeometryFirst(_))));
        assert!(combined
            .subjects
            .iter()
            .all(|s| s.information_distance.is_some()));

        for &candidate in &requested {
            let solo = compute_occasion_population_diagnostics(
                &model,
                &pop,
                "solo",
                &evaluation,
                &[candidate],
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let combined_entry = combined
                .kappa_shrinkage
                .iter()
                .find(|k| {
                    std::mem::discriminant(*k) == std::mem::discriminant(&solo.kappa_shrinkage[0])
                })
                .unwrap();
            assert_eq!(
                combined_entry, &solo.kappa_shrinkage[0],
                "candidate {candidate:?} must report the same rollup whether requested alone or \
alongside others"
            );
        }
    }

    /// An empty candidate list is a valid, if unhelpful, request (issue #52 Stage 3): no
    /// `KappaShrinkage` rollup is fabricated for a candidate nobody asked for, but the per-subject
    /// facts (`kappa`, `kappa_posterior_variance`, `provenance`) are read once regardless of which
    /// rollups were requested, so `subjects`/`provenance_summary` are still populated rather than
    /// erroring outright.
    #[test]
    fn empty_candidate_list_reports_subjects_but_no_shrinkage_rollups() {
        let model = iv_plan(true, 0.3, 0.3);
        let pop = population(vec![rich_subject()]);
        let evaluation = evaluate_joint(&model, &pop);

        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "empty",
            &evaluation,
            &[],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        assert!(report.candidates.is_empty());
        assert!(report.kappa_shrinkage.is_empty());
        assert!(!report.subjects.is_empty());
        assert_eq!(report.provenance_summary.estimated, 4);
        assert!(report
            .subjects
            .iter()
            .all(|s| s.information_distance.is_none()));
    }
    /// `iv_plan(false, ..)` (`V_i = V * exp(T(KAPPA))`, kappa decoupled from eta) with a SHASH
    /// declared on `KAPPA` (issue #191).
    fn iv_plan_with_kappa_shash(epsilon: f64, delta: f64) -> ExecutableModelPlan {
        use mantra_model::{
            ParameterDomain, ParameterRole, PopulationParameter, RandomEffectTransform,
            RandomEffectTransformDeclaration,
        };
        use mantra_types::{SemanticId, Unit};
        let mut model = iv_plan(false, 0.3, 0.5).model.clone();
        model.parameters.push(PopulationParameter {
            id: SemanticId("KAPPA_EPS".into()),
            value: epsilon,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
        model.parameters.push(PopulationParameter {
            id: SemanticId("KAPPA_DELTA".into()),
            value: delta,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
            id: SemanticId("KAPPA_SHASH".into()),
            effect: SemanticId("KAPPA".into()),
            transform: RandomEffectTransform::Shash {
                epsilon: SemanticId("KAPPA_EPS".into()),
                delta: SemanticId("KAPPA_DELTA".into()),
                mu: None,
                sigma: None,
            },
        }];
        model.compile().unwrap()
    }

    /// Distinct-level subjects, so kappa EBEs have nonzero spread.
    fn spread_population(count: usize) -> SegmentedPopulation {
        population(
            (0..count)
                .map(|i| {
                    let mut records = Vec::new();
                    for occasion in 0..3 {
                        let start = 12.0 * occasion as f64;
                        records.push((start, Some(100.0)));
                        records.extend((1..=4).map(|j| (start + 2.0 * j as f64, None)));
                    }
                    renamed(
                        subject_from(&records, 0.5 + 0.12 * i as f64),
                        &format!("s{i:02}"),
                    )
                })
                .collect(),
        )
    }

    #[test]
    fn transformed_kappa_is_reported_at_the_declared_forward_map_and_drives_the_prediction() {
        let (epsilon, delta) = (0.6, 1.3);
        let model = iv_plan_with_kappa_shash(epsilon, delta);
        let pop = population(vec![rich_subject()]);
        let evaluation = evaluate_joint(&model, &pop);
        let report = compute_occasion_population_diagnostics(
            &model,
            &pop,
            "transformed-kappa",
            &evaluation,
            &[KappaShrinkageCandidate::Pooled],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert!(!report.subjects.is_empty());
        for group in &report.subjects {
            let [pair] = group.transformed_kappa.as_slice() else {
                panic!("expected exactly one transformed kappa per group");
            };
            assert_eq!(pair.effect, "KAPPA");
            assert_eq!(pair.raw_z, group.kappa[0]);
            // Independent closed form (Jones & Pewsey 2009, mu = 0, sigma = 1).
            let expected = math::sinh((math::asinh(group.kappa[0]) + epsilon) / delta);
            assert!((pair.transformed_value - expected).abs() < 1e-12);
            // ... and it is what the plan actually feeds the prediction: V_i = V * exp(T(z)).
            let values = model
                .individual_values_with_kappa(&[0.0], &[group.kappa[0]])
                .unwrap();
            assert!(
                (values.volume.value - 20.0 * math::exp(expected)).abs()
                    < 1e-9 * values.volume.value
            );
            // A plan that ignored the transform would give V * exp(z) instead.
            assert!((values.volume.value - 20.0 * math::exp(group.kappa[0])).abs() > 1e-6);
        }
        // An untransformed model reports no transformed kappa at all.
        let plain = iv_plan(false, 0.3, 0.5);
        let plain_report = compute_occasion_population_diagnostics(
            &plain,
            &pop,
            "plain",
            &evaluate_joint(&plain, &pop),
            &[KappaShrinkageCandidate::Pooled],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert!(plain_report
            .subjects
            .iter()
            .all(|group| group.transformed_kappa.is_empty()));
    }

    #[test]
    fn kappa_shash_runs_on_estimated_raw_kappa_and_follows_the_enable_convention() {
        let model = iv_plan_with_kappa_shash(0.0, 1.0);
        let run = |count: usize, enable: Option<bool>| {
            let pop = spread_population(count);
            let evaluation = evaluate_joint(&model, &pop);
            compute_occasion_population_diagnostics_with_shape(
                &model,
                &pop,
                "shape",
                &evaluation,
                &[KappaShrinkageCandidate::Pooled],
                GenericOdeSolverPolicy::default(),
                enable,
                None,
            )
            .unwrap()
        };
        // Auto: 12 subjects x 3 occasions = 36 Estimated raw kappa >= 10.
        let report = run(12, None);
        let [shape] = report.kappa_shape.as_slice() else {
            panic!("expected one kappa_shape entry");
        };
        assert_eq!(shape.name, "KAPPA");
        assert_eq!(shape.estimated_count, 36);
        let estimated: Vec<f64> = report.subjects.iter().map(|s| s.kappa[0]).collect();
        assert_eq!(
            shape.shash.as_ref().unwrap(),
            &crate::variability::evaluate_shash_diagnostics("KAPPA", &estimated).unwrap()
        );
        // Opt-out, and below the auto gate (2 x 3 = 6 < 10) without opt-in.
        assert!(run(12, Some(false)).kappa_shape.is_empty());
        assert!(run(2, None).kappa_shape.is_empty());
        // Opt-in forces it below the auto gate.
        assert_eq!(run(2, Some(true)).kappa_shape[0].estimated_count, 6);
    }
}
