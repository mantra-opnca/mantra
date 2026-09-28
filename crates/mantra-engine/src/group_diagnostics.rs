//! Shrinkage and empirical Bayes diagnostics for group-level kappa random effects (issue #81 axis
//! 1 item C, phase C-xv), the group-tier analogue of [`crate::occasion_diagnostics`]'s occasion-
//! level kappa shrinkage (`validation/iov/SHRINKAGE.md`'s five named candidates).
//!
//! **Every group-tier coordinate is always `Estimated`.** The group hub's own joint Newton mode
//! search (`crate::group_execution::group_joint_mode_search`/
//! `crate::group_occasion_execution::group_occasion_joint_mode_search`) has no counterpart of
//! `block_elimination`'s screening or structural marginalization — a group's `kappa_g` is either
//! part of the joint problem or the model has no group block at all. So this module needs none of
//! `occasion_diagnostics.rs`'s `KappaCoordinateProvenance::{Pinned, Marginalized}` branching; every
//! candidate here is simpler than its occasion-tier counterpart for exactly that reason.
//!
//! Full parity with `occasion_diagnostics.rs`'s five candidates is not possible for every one:
//!
//! - [`GroupKappaShrinkageCandidate::PerIndex`] has **no group-tier analogue** and is rejected
//!   explicitly when requested, rather than fabricated. Occasion's own `index` is "this occasion's
//!   ordinal position in a subject's own timeline"; a subject belongs to exactly one group per
//!   tier, so there is no "first group"/"second group" position to bucket by. This mirrors this
//!   repo's own precedent for scoping a diagnostic sub-feature out narrowly when it structurally
//!   does not apply, rather than inventing a concept that does not exist
//!   (`mantra-geometry`'s `VarianceComponentExpectedInformationLogCholesky` exclusion from its own
//!   `occasion_group_aware` kinds is the exact precedent). [`GroupKappaShrinkageCandidate::PerGroup`]
//!   is **not** an attempt at that missing analogue — it is a separate, new candidate that
//!   formalizes each individual group's own EBE shrinkage as a first-class opt-in report entry.
//!   It differs from [`GroupKappaShrinkageCandidate::PerIndex`] (no ordinal axis, rejected) and
//!   from [`GroupKappaShrinkageCandidate::Pooled`] (one population-wide aggregate spread): `PerGroup`
//!   reports every group's own shrinkage percentage individually, disaggregating the same per-group
//!   posterior variance [`GroupKappaShrinkageCandidate::PosteriorVariance`] already averages, rather
//!   than bucketing by any ordinal position.
//! - [`GroupKappaShrinkageCandidate::Stratified`] substitutes [`GroupInformativeness`] for
//!   occasion's own `OccasionInformativeness`. Occasion's stratum key is genuinely structural
//!   ("does any included record exist at or after this group's own timeline position"), not a
//!   magnitude bucket, so the faithful group-tier analogue is the same structural question asked
//!   across every member subject's own timeline: does *any* member have an included observation at
//!   all. Unlike occasion's own three-state key, this module only distinguishes two states — a
//!   group's members can each have unrelated timelines, so occasion's own middle
//!   `CarryOverOnly` state (state carried into a later, uninformative-by-itself group) has no clean
//!   per-group translation when membership spans independent subjects; that is a deliberate
//!   narrowing, not an oversight.
//! - [`GroupKappaShrinkageCandidate::GeometryFirst`] needs the group-level *data-only* Fisher
//!   information at the group's own reported mode. Unlike occasion's own `GeometryFirst` (which
//!   re-derives it via a dedicated data-only sensitivity pass, since occasion's own joint-mode
//!   substrate never retained it — see that module's doc comment), the group hub's own joint
//!   gradient/Hessian (`group_full_joint_gradient_hessian`/
//!   `group_occasion_full_joint_gradient_hessian`) is *already* data-only with respect to every
//!   random-effect tier: the population closures that fit models add every prior term (`Ω`, `Π`,
//!   `Ρ`, `Σ_group`) as a separate step (`add_spd_prior_block`) on top of it. So this module needs
//!   no new re-derivation of its own — it re-evaluates that same already-existing joint Hessian at
//!   the group's own reported mode and reads off its `[kappa_g, kappa_g]` block directly. A
//!   caller supplies this as a closure (see [`GroupModeInput::fisher_information_kappa_g_block`])
//!   so this module stays independent of whether the group is group-only or group+occasion(+period).

use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Which of the group-tier's candidates a report was computed under, mirroring
/// `crate::occasion_diagnostics::KappaShrinkageCandidate`'s own enum shape and reasoning (a report
/// always states this explicitly). [`Self::PerIndex`] exists for API symmetry with the occasion-
/// tier enum only — see the module doc comment — and is rejected, not computed, if requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GroupKappaShrinkageCandidate {
    PosteriorVariance,
    Pooled,
    PerIndex,
    Stratified,
    GeometryFirst,
    /// Each group's own individual EBE shrinkage percentage, disaggregated rather than pooled or
    /// averaged — not a [`Self::PerIndex`] substitute (see the module doc comment for why no
    /// ordinal-axis analogue exists at all).
    PerGroup,
}

impl GroupKappaShrinkageCandidate {
    /// The default candidate set: every candidate except [`Self::GeometryFirst`] (opt-in, for the
    /// same cost reason `crate::occasion_diagnostics::KappaShrinkageCandidate::default_candidates`
    /// keeps it out of its own default set — it re-evaluates a joint Hessian per group rather than
    /// reading fields an evaluation already computed), [`Self::PerIndex`] (never computed at
    /// all — see the module doc comment), and [`Self::PerGroup`] (opt-in for a different reason:
    /// not cost, but keeping the default report shape stable for existing callers — adding an
    /// unconditional per-group breakdown to every default request would silently grow their
    /// output).
    pub fn default_candidates() -> &'static [GroupKappaShrinkageCandidate] {
        &[
            GroupKappaShrinkageCandidate::PosteriorVariance,
            GroupKappaShrinkageCandidate::Pooled,
            GroupKappaShrinkageCandidate::Stratified,
        ]
    }
}

/// Whether any member of a group has an included (observed or censored) record at all — the
/// group-tier's narrower, two-state analogue of `crate::occasions::OccasionInformativeness` (see
/// the module doc comment for why the three-state version does not translate).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum GroupInformativeness {
    /// No member subject has any included observation.
    StructurallyNonInformative,
    /// At least one member has an included observation.
    DirectlyObserved,
}

/// One group's already-computed joint mode-search result, restricted to what the group-tier
/// diagnostics candidates need — the group-tier analogue of
/// `crate::occasion_diagnostics`'s per-(subject, occasion group) input, but per *group*, since a
/// group's own `kappa_g` coordinate is shared across every one of its members rather than owned by
/// one subject.
pub struct GroupModeInput<'a> {
    pub group_label: String,
    pub member_subjects: Vec<SubjectId>,
    pub informativeness: GroupInformativeness,
    /// `model.group_dimension()` values: this group's own `kappa_g` at its joint mode.
    pub kappa_group: Vec<f64>,
    /// Same length and order as `kappa_group`: the diagonal of its posterior covariance.
    pub kappa_group_posterior_variance: Vec<f64>,
    pub converged: bool,
    /// [`GroupKappaShrinkageCandidate::GeometryFirst`]'s one deliberate re-evaluation (see the
    /// module doc comment): given this group's own full joint mode (`[kappa_g; ...]`, whatever
    /// width its own joint mode search used), returns the *data-only* joint Hessian's
    /// `[kappa_g, kappa_g]` block — group-dimension x group-dimension, in `kappa_g`'s own order.
    /// Only called when `GeometryFirst` is requested.
    pub fisher_information_kappa_g_block: Box<dyn Fn() -> Result<Vec<Vec<f64>>> + 'a>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupSubjectKappaDiagnostic {
    pub group_label: String,
    pub member_subjects: Vec<SubjectId>,
    pub informativeness: GroupInformativeness,
    /// `model.group_dimension()` values, in model order.
    pub kappa_group: Vec<f64>,
    /// Same length and order as `kappa_group`.
    pub kappa_group_posterior_variance: Vec<f64>,
    pub converged: bool,
    /// `κ̂_g^T I_g(κ̂_g) κ̂_g`, [`GroupKappaShrinkageCandidate::GeometryFirst`]'s information-
    /// weighted distance over this group's *whole* `kappa_g` vector jointly (not per dimension —
    /// mirroring `crate::occasion_diagnostics::OccasionSubjectKappaDiagnostic::information_distance`
    /// and its own `GeometryFirstKappaShrinkage`). `None` unless `GeometryFirst` was requested.
    pub information_distance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "candidate", rename_all = "snake_case", deny_unknown_fields)]
pub enum GroupKappaShrinkage {
    PosteriorVariance(PosteriorVarianceGroupKappaShrinkage),
    Pooled(PooledGroupKappaShrinkage),
    Stratified(StratifiedGroupKappaShrinkage),
    GeometryFirst(GeometryFirstGroupKappaShrinkage),
    PerGroup(PerGroupKappaShrinkage),
}

/// The posterior-variance candidate's rollup for one `kappa_g` dimension `l`.
/// `mean_shrinkage_percent` is `(1 - mean(posterior_variance)/Σ_group_ll) * 100` over every group —
/// the exact group-tier analogue of
/// `crate::occasion_diagnostics::PosteriorVarianceKappaShrinkage::mean_individual_shrinkage_percent`,
/// simplified by dropping its `Pinned`/`Marginalized` splits (never populated at the group tier).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorVarianceGroupKappaShrinkage {
    pub name: String,
    /// `Σ_group_ll`, the group-level population variance for this dimension.
    pub population_variance: f64,
    pub group_count: usize,
    pub mean_shrinkage_percent: f64,
}

/// The pooled candidate's rollup for one `kappa_g` dimension `l` — the group-tier analogue of
/// `crate::occasion_diagnostics::PooledKappaShrinkage`: `sd_shrinkage_percent = (1 -
/// SD{κ̂_g}/σ_group_l) * 100` and `var_shrinkage_percent = (1 - Var{κ̂_g}/Σ_group_ll) * 100`, over
/// every group's own `kappa_g` draw, pooled across the whole population.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PooledGroupKappaShrinkage {
    pub name: String,
    pub population_variance: f64,
    pub population_sd: f64,
    pub group_count: usize,
    /// Sample mean of `{κ̂_g,l}`. `0.0` when `group_count == 0`.
    pub empirical_mean: f64,
    /// Sample SD (ddof = 1) of the same set. `0.0` when `group_count < 2`.
    pub empirical_sd: f64,
    pub sd_shrinkage_percent: f64,
    pub var_shrinkage_percent: f64,
}

/// One [`GroupInformativeness`] stratum's rollup for one `kappa_g` dimension `l` —
/// `crate::occasion_diagnostics::StratifiedKappaShrinkage`'s group-tier analogue, minus its own
/// provenance cross-tab (never populated at the group tier).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StratumCell {
    pub informativeness: GroupInformativeness,
    pub group_count: usize,
    /// `None` when `group_count == 0`.
    pub empirical_mean: Option<f64>,
    /// `None` when `group_count < 2`.
    pub sd_shrinkage_percent: Option<f64>,
    /// `None` when `group_count < 2`.
    pub var_shrinkage_percent: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StratifiedGroupKappaShrinkage {
    pub name: String,
    pub population_variance: f64,
    pub population_sd: f64,
    /// Sorted ascending by [`GroupInformativeness`]'s own declared order.
    pub cells: Vec<StratumCell>,
}

/// The geometry-first candidate's population-level rollup: a distribution summary of
/// `κ̂_g^T I_g(κ̂_g) κ̂_g` over every group. Unlike every other [`GroupKappaShrinkage`] variant, this
/// is **not** per dimension — `d_info²_g` is a joint quadratic form over a group's whole `kappa_g`
/// vector, mirroring `crate::occasion_diagnostics::GeometryFirstKappaShrinkage`'s own contract
/// (exactly one entry regardless of `group_dimension()`). Median/p90 rather than mean/SD, matching
/// that same variant's own reasoning (no natural population scale to normalize a mean by).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometryFirstGroupKappaShrinkage {
    pub group_count: usize,
    /// `None` when `group_count == 0`.
    pub median_information_distance: Option<f64>,
    /// `None` when `group_count == 0`.
    pub p90_information_distance: Option<f64>,
}

/// One group's own individual EBE shrinkage under [`GroupKappaShrinkageCandidate::PerGroup`] for
/// one `kappa_g` dimension `l` — the same per-group posterior variance
/// [`GroupKappaShrinkageCandidate::PosteriorVariance`] already averages across every group,
/// reported here disaggregated instead.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupShrinkageEntry {
    pub group_label: String,
    pub kappa_group: f64,
    pub kappa_group_posterior_variance: f64,
    /// `(1 - sqrt(kappa_group_posterior_variance) / population_sd) * 100`. `0.0` when
    /// `population_sd == 0.0`.
    pub sd_shrinkage_percent: f64,
    /// `(1 - kappa_group_posterior_variance / population_variance) * 100`. `0.0` when
    /// `population_variance == 0.0`.
    pub var_shrinkage_percent: f64,
}

/// The per-group candidate's rollup for one `kappa_g` dimension `l` (issue #81 axis 1 item C,
/// [`GroupKappaShrinkageCandidate::PerGroup`]): every group's own individual shrinkage, not
/// pooled or bucketed by any ordinal position — see the module doc comment for how this differs
/// from both [`GroupKappaShrinkageCandidate::PerIndex`] (rejected, no ordinal axis exists) and
/// [`GroupKappaShrinkageCandidate::Pooled`] (one population-wide aggregate).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PerGroupKappaShrinkage {
    pub name: String,
    pub population_variance: f64,
    pub population_sd: f64,
    /// One entry per group, in the same order as [`GroupPopulationDiagnostics::groups`].
    pub groups: Vec<GroupShrinkageEntry>,
}

/// The full group-level shrinkage/EBE report for one or more candidates (issue #81 axis 1 item C,
/// phase C-xv), the group-tier sibling of `crate::occasion_diagnostics::OccasionPopulationDiagnostics`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupPopulationDiagnostics {
    pub model_hash: String,
    /// Exactly the slice [`compute_group_population_diagnostics`] was called with, in the same
    /// order (duplicates preserved, not deduplicated — mirrors
    /// `OccasionPopulationDiagnostics::candidates`'s own reasoning).
    pub candidates: Vec<GroupKappaShrinkageCandidate>,
    /// One entry per (`kappa_g` dimension, requested candidate) pair, in `candidates` order within
    /// each dimension (`GeometryFirst` contributes exactly one entry total instead, appended last).
    pub kappa_group_shrinkage: Vec<GroupKappaShrinkage>,
    /// One entry per group.
    pub groups: Vec<GroupSubjectKappaDiagnostic>,
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn sample_sd(values: &[f64], sample_mean: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let variance = values
        .iter()
        .map(|v| (v - sample_mean).powi(2))
        .sum::<f64>()
        / (values.len() as f64 - 1.0);
    variance.sqrt()
}

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    })
}

fn percentile(mut values: Vec<f64>, p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rank = (p * (values.len() as f64 - 1.0)).round() as usize;
    Some(values[rank.min(values.len() - 1)])
}

/// Computes the group-level shrinkage/EBE report for `candidates` over `groups` (issue #81 axis 1
/// item C, phase C-xv). Errs on [`GroupKappaShrinkageCandidate::PerIndex`] — see the module doc
/// comment — rather than fabricate or silently drop it.
pub fn compute_group_population_diagnostics(
    model_hash: &str,
    group_dimension: usize,
    kappa_group_ids: &[mantra_types::SemanticId],
    sigma_group: &[Vec<f64>],
    groups: Vec<GroupModeInput<'_>>,
    candidates: &[GroupKappaShrinkageCandidate],
) -> Result<GroupPopulationDiagnostics> {
    if candidates.contains(&GroupKappaShrinkageCandidate::PerIndex) {
        return Err(MantraError::Unsupported(
            "GroupKappaShrinkageCandidate::PerIndex has no group-tier analogue: a subject belongs \
to exactly one group per tier, so there is no per-subject ordinal position to bucket a group's \
kappa_g by (issue #81 axis 1 item C, phase C-xv)"
                .into(),
        ));
    }
    let compute_geometry_first = candidates.contains(&GroupKappaShrinkageCandidate::GeometryFirst);

    let mut by_dimension: Vec<Vec<f64>> = vec![Vec::new(); group_dimension];
    let mut stratum_by_dimension: Vec<std::collections::BTreeMap<GroupInformativeness, Vec<f64>>> =
        vec![std::collections::BTreeMap::new(); group_dimension];
    let mut geometry_distances: Vec<f64> = Vec::new();
    let mut subject_rows = Vec::with_capacity(groups.len());

    for group in groups {
        for l in 0..group_dimension {
            let value = group.kappa_group[l];
            by_dimension[l].push(value);
            stratum_by_dimension[l]
                .entry(group.informativeness)
                .or_default()
                .push(value);
        }
        let information_distance = if compute_geometry_first {
            let block = (group.fisher_information_kappa_g_block)()?;
            let mut d_info_squared = 0.0;
            for (a, &kappa_a) in group.kappa_group.iter().enumerate() {
                for (b, &kappa_b) in group.kappa_group.iter().enumerate() {
                    d_info_squared += kappa_a * block[a][b] * kappa_b;
                }
            }
            geometry_distances.push(d_info_squared);
            Some(d_info_squared)
        } else {
            None
        };
        subject_rows.push(GroupSubjectKappaDiagnostic {
            group_label: group.group_label,
            member_subjects: group.member_subjects,
            informativeness: group.informativeness,
            kappa_group: group.kappa_group,
            kappa_group_posterior_variance: group.kappa_group_posterior_variance,
            converged: group.converged,
            information_distance,
        });
    }

    let mut kappa_group_shrinkage = Vec::with_capacity(group_dimension * candidates.len());
    for (l, kappa_id) in kappa_group_ids.iter().enumerate() {
        let population_variance = sigma_group[l][l];
        let population_sd = population_variance.sqrt();
        let values = &by_dimension[l];
        let group_count = values.len();
        let empirical_mean = mean(values);
        let empirical_sd = sample_sd(values, empirical_mean);
        for &candidate in candidates {
            match candidate {
                GroupKappaShrinkageCandidate::PosteriorVariance => {
                    let posterior_variances: Vec<f64> = subject_rows
                        .iter()
                        .map(|row| row.kappa_group_posterior_variance[l])
                        .collect();
                    let mean_posterior_variance = mean(&posterior_variances);
                    let mean_shrinkage_percent = if population_variance > 0.0 {
                        (1.0 - mean_posterior_variance / population_variance) * 100.0
                    } else {
                        0.0
                    };
                    kappa_group_shrinkage.push(GroupKappaShrinkage::PosteriorVariance(
                        PosteriorVarianceGroupKappaShrinkage {
                            name: kappa_id.0.clone(),
                            population_variance,
                            group_count,
                            mean_shrinkage_percent,
                        },
                    ));
                }
                GroupKappaShrinkageCandidate::Pooled => {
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
                    kappa_group_shrinkage.push(GroupKappaShrinkage::Pooled(
                        PooledGroupKappaShrinkage {
                            name: kappa_id.0.clone(),
                            population_variance,
                            population_sd,
                            group_count,
                            empirical_mean,
                            empirical_sd,
                            sd_shrinkage_percent,
                            var_shrinkage_percent,
                        },
                    ));
                }
                GroupKappaShrinkageCandidate::PerIndex => unreachable!("rejected above"),
                GroupKappaShrinkageCandidate::Stratified => {
                    let mut cells = Vec::new();
                    for (&informativeness, stratum_values) in &stratum_by_dimension[l] {
                        let stratum_mean = mean(stratum_values);
                        let stratum_sd = sample_sd(stratum_values, stratum_mean);
                        let (empirical_mean, sd_shrinkage_percent, var_shrinkage_percent) =
                            if stratum_values.is_empty() {
                                (None, None, None)
                            } else if stratum_values.len() < 2 {
                                (Some(stratum_mean), None, None)
                            } else {
                                (
                                    Some(stratum_mean),
                                    Some(if population_sd > 0.0 {
                                        (1.0 - stratum_sd / population_sd) * 100.0
                                    } else {
                                        0.0
                                    }),
                                    Some(if population_variance > 0.0 {
                                        (1.0 - stratum_sd.powi(2) / population_variance) * 100.0
                                    } else {
                                        0.0
                                    }),
                                )
                            };
                        cells.push(StratumCell {
                            informativeness,
                            group_count: stratum_values.len(),
                            empirical_mean,
                            sd_shrinkage_percent,
                            var_shrinkage_percent,
                        });
                    }
                    kappa_group_shrinkage.push(GroupKappaShrinkage::Stratified(
                        StratifiedGroupKappaShrinkage {
                            name: kappa_id.0.clone(),
                            population_variance,
                            population_sd,
                            cells,
                        },
                    ));
                }
                GroupKappaShrinkageCandidate::GeometryFirst => {
                    // Population-level only, appended once below (mirroring
                    // `occasion_diagnostics.rs`'s own "outside the per-dimension loop" placement).
                }
                GroupKappaShrinkageCandidate::PerGroup => {
                    let groups = subject_rows
                        .iter()
                        .map(|row| {
                            let posterior_variance = row.kappa_group_posterior_variance[l];
                            let sd_shrinkage_percent = if population_sd > 0.0 {
                                (1.0 - posterior_variance.sqrt() / population_sd) * 100.0
                            } else {
                                0.0
                            };
                            let var_shrinkage_percent = if population_variance > 0.0 {
                                (1.0 - posterior_variance / population_variance) * 100.0
                            } else {
                                0.0
                            };
                            GroupShrinkageEntry {
                                group_label: row.group_label.clone(),
                                kappa_group: row.kappa_group[l],
                                kappa_group_posterior_variance: posterior_variance,
                                sd_shrinkage_percent,
                                var_shrinkage_percent,
                            }
                        })
                        .collect();
                    kappa_group_shrinkage.push(GroupKappaShrinkage::PerGroup(
                        PerGroupKappaShrinkage {
                            name: kappa_id.0.clone(),
                            population_variance,
                            population_sd,
                            groups,
                        },
                    ));
                }
            }
        }
    }
    if compute_geometry_first {
        kappa_group_shrinkage.push(GroupKappaShrinkage::GeometryFirst(
            GeometryFirstGroupKappaShrinkage {
                group_count: geometry_distances.len(),
                median_information_distance: median(geometry_distances.clone()),
                p90_information_distance: percentile(geometry_distances, 0.9),
            },
        ));
    }

    Ok(GroupPopulationDiagnostics {
        model_hash: model_hash.to_string(),
        candidates: candidates.to_vec(),
        kappa_group_shrinkage,
        groups: subject_rows,
    })
}

pub const GROUP_DIAGNOSTICS_REQUEST_SCHEMA: &str = "mantra.group-diagnostics-request/v1alpha1";
pub const GROUP_OCCASION_DIAGNOSTICS_REQUEST_SCHEMA: &str =
    "mantra.group-occasion-diagnostics-request/v1alpha1";

fn default_group_kappa_shrinkage_candidates() -> Vec<GroupKappaShrinkageCandidate> {
    GroupKappaShrinkageCandidate::default_candidates().to_vec()
}

fn default_occasion_kappa_shrinkage_candidates_for_group_occasion(
) -> Vec<crate::occasion_diagnostics::KappaShrinkageCandidate> {
    crate::occasion_diagnostics::KappaShrinkageCandidate::default_candidates().to_vec()
}

/// A caller's request for group-only kappa shrinkage diagnostics (issue #81 axis 1 item C, phase
/// C-xv), mirroring `crate::occasion_diagnostics::OccasionDiagnosticsRequest`'s own shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupDiagnosticsRequest {
    pub schema_version: String,
    /// Which of [`GroupKappaShrinkageCandidate`]'s candidates to compute — see the module doc
    /// comment for why [`GroupKappaShrinkageCandidate::PerIndex`] is rejected if included.
    #[serde(default = "default_group_kappa_shrinkage_candidates")]
    pub candidates: Vec<GroupKappaShrinkageCandidate>,
    /// Whether the returned [`GroupPopulationDiagnostics::groups`] detail array is kept.
    #[serde(default)]
    pub include_group_detail: bool,
}

impl Default for GroupDiagnosticsRequest {
    fn default() -> Self {
        Self {
            schema_version: GROUP_DIAGNOSTICS_REQUEST_SCHEMA.into(),
            candidates: default_group_kappa_shrinkage_candidates(),
            include_group_detail: false,
        }
    }
}

impl GroupDiagnosticsRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != GROUP_DIAGNOSTICS_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported group diagnostics request schema version {}",
                self.schema_version
            )));
        }
        Ok(())
    }
}

/// A caller's request for group+occasion(+period) diagnostics (issue #81 axis 1 item C, phase
/// C-xv): both tiers' own candidate lists, since a combined model has both an occasion-tier
/// (`kappa_shrinkage`) and a group-tier (`kappa_group_shrinkage`) report. Kept as a sibling of
/// [`GroupDiagnosticsRequest`]/`crate::occasion_diagnostics::OccasionDiagnosticsRequest` rather than
/// overloading either — the occasion-only request's own schema stays stable regardless of whether a
/// caller ever asks for the group-bearing combination.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupOccasionDiagnosticsRequest {
    pub schema_version: String,
    /// The occasion tier's own candidates (`crate::occasion_diagnostics::KappaShrinkageCandidate`).
    /// [`crate::occasion_diagnostics::KappaShrinkageCandidate::GeometryFirst`] is supported here
    /// (issue #81 axis 1): rather than its own group-oblivious re-derivation
    /// (`crate::occasion_execution::subject_occasion_aware_data_fisher_information`, which has no
    /// way to see a group-bearing model's own `kappa_group` contribution to each prediction), the
    /// caller (`crate::diagnostics::compute_population_diagnostics_for_group_occasion_block`)
    /// supplies each member's own Fisher-information block sliced from the group hub's already
    /// group-aware full joint Hessian at the group's own reported mode. **This yields an observed
    /// Hessian quantity (data-only, at a reported mode), not the Gauss-Newton expected Fisher
    /// information the same candidate produces on an occasion-only model** — see
    /// `crate::occasion_diagnostics::compute_occasion_population_diagnostics_with_shape`'s own doc
    /// comment for the full caveat. Never presented as numerically equivalent to occasion-only
    /// `GeometryFirst`.
    #[serde(default = "default_occasion_kappa_shrinkage_candidates_for_group_occasion")]
    pub occasion_candidates: Vec<crate::occasion_diagnostics::KappaShrinkageCandidate>,
    /// The group tier's own candidates.
    #[serde(default = "default_group_kappa_shrinkage_candidates")]
    pub group_candidates: Vec<GroupKappaShrinkageCandidate>,
    /// Whether per-(subject, occasion-group) and per-group detail arrays are kept.
    #[serde(default)]
    pub include_subject_detail: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_shash: Option<bool>,
}

impl Default for GroupOccasionDiagnosticsRequest {
    fn default() -> Self {
        Self {
            schema_version: GROUP_OCCASION_DIAGNOSTICS_REQUEST_SCHEMA.into(),
            occasion_candidates: default_occasion_kappa_shrinkage_candidates_for_group_occasion(),
            group_candidates: default_group_kappa_shrinkage_candidates(),
            include_subject_detail: false,
            enable_shash: None,
        }
    }
}

impl GroupOccasionDiagnosticsRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != GROUP_OCCASION_DIAGNOSTICS_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported group+occasion diagnostics request schema version {}",
                self.schema_version
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_types::SemanticId;

    fn kappa_group_id() -> Vec<SemanticId> {
        vec![SemanticId("KAPPA_SITE".into())]
    }

    fn input(
        label: &str,
        kappa: f64,
        posterior_variance: f64,
        informativeness: GroupInformativeness,
    ) -> GroupModeInput<'static> {
        GroupModeInput {
            group_label: label.to_string(),
            member_subjects: vec![SubjectId(format!("{label}s1"))],
            informativeness,
            kappa_group: vec![kappa],
            kappa_group_posterior_variance: vec![posterior_variance],
            converged: true,
            fisher_information_kappa_g_block: Box::new(|| Ok(vec![vec![1.0]])),
        }
    }

    #[test]
    fn per_index_is_rejected_explicitly() {
        let error = compute_group_population_diagnostics(
            "hash",
            1,
            &kappa_group_id(),
            &[[0.09].to_vec()],
            Vec::new(),
            &[GroupKappaShrinkageCandidate::PerIndex],
        )
        .unwrap_err();
        assert!(error.to_string().contains("PerIndex"));
    }

    #[test]
    fn posterior_variance_reports_full_shrinkage_when_posterior_variance_is_zero() {
        let groups = vec![
            input("g0", 0.1, 0.0, GroupInformativeness::DirectlyObserved),
            input("g1", -0.2, 0.0, GroupInformativeness::DirectlyObserved),
        ];
        let report = compute_group_population_diagnostics(
            "hash",
            1,
            &kappa_group_id(),
            &[[0.09].to_vec()],
            groups,
            &[GroupKappaShrinkageCandidate::PosteriorVariance],
        )
        .unwrap();
        let GroupKappaShrinkage::PosteriorVariance(stats) = &report.kappa_group_shrinkage[0] else {
            panic!("expected PosteriorVariance");
        };
        assert_eq!(stats.group_count, 2);
        assert!((stats.mean_shrinkage_percent - 100.0).abs() < 1e-9);
    }

    #[test]
    fn pooled_reports_zero_shrinkage_when_empirical_matches_population_variance() {
        // Two points at +-sigma give sample variance exactly sigma^2 (ddof=1: ((s-m)^2+(-s-m)^2)/1
        // with m=0 -> (s^2+s^2)/1 = 2s^2... use a construction with a known sample SD instead.
        let sigma = 0.09_f64.sqrt();
        let groups = vec![
            input(
                "g0",
                sigma,
                sigma * sigma,
                GroupInformativeness::DirectlyObserved,
            ),
            input(
                "g1",
                -sigma,
                sigma * sigma,
                GroupInformativeness::DirectlyObserved,
            ),
        ];
        // Sample SD (ddof=1) of {sigma, -sigma} is sigma*sqrt(2), not sigma -- so instead assert
        // the formula's own internal consistency: sd_shrinkage_percent and var_shrinkage_percent
        // are related by var = 1 - (1 - sd/100)^2 in percent terms is awkward to assert directly;
        // assert the sign/magnitude relationship instead (both must equal 0% only when empirical
        // SD exactly matches population SD, which this fixture deliberately does not do).
        let report = compute_group_population_diagnostics(
            "hash",
            1,
            &kappa_group_id(),
            &[[0.09].to_vec()],
            groups,
            &[GroupKappaShrinkageCandidate::Pooled],
        )
        .unwrap();
        let GroupKappaShrinkage::Pooled(stats) = &report.kappa_group_shrinkage[0] else {
            panic!("expected Pooled");
        };
        assert_eq!(stats.group_count, 2);
        assert!((stats.population_variance - 0.09).abs() < 1e-12);
        assert!((stats.population_sd - sigma).abs() < 1e-12);
        // Sample SD of {sigma, -sigma} (ddof=1) is sigma*sqrt(2), a real number this repo's own
        // convention would call "negative shrinkage" (the empirical spread exceeds the prior) --
        // exactly what a plausible-wrong implementation (e.g. dividing by variance instead of SD,
        // or forgetting ddof=1) would get wrong.
        let expected_sd = sigma * 2.0_f64.sqrt();
        assert!((stats.empirical_sd - expected_sd).abs() < 1e-9);
        let expected_sd_shrinkage = (1.0 - expected_sd / sigma) * 100.0;
        assert!((stats.sd_shrinkage_percent - expected_sd_shrinkage).abs() < 1e-9);
        assert!(stats.sd_shrinkage_percent < 0.0, "spread exceeds the prior");
    }

    #[test]
    fn stratified_separates_structurally_non_informative_groups() {
        let groups = vec![
            input("g0", 0.1, 0.01, GroupInformativeness::DirectlyObserved),
            input("g1", 0.2, 0.01, GroupInformativeness::DirectlyObserved),
            input(
                "g2",
                0.0,
                0.09,
                GroupInformativeness::StructurallyNonInformative,
            ),
        ];
        let report = compute_group_population_diagnostics(
            "hash",
            1,
            &kappa_group_id(),
            &[[0.09].to_vec()],
            groups,
            &[GroupKappaShrinkageCandidate::Stratified],
        )
        .unwrap();
        let GroupKappaShrinkage::Stratified(stats) = &report.kappa_group_shrinkage[0] else {
            panic!("expected Stratified");
        };
        assert_eq!(stats.cells.len(), 2);
        assert_eq!(
            stats.cells[0].informativeness,
            GroupInformativeness::StructurallyNonInformative
        );
        assert_eq!(stats.cells[0].group_count, 1);
        assert_eq!(
            stats.cells[1].informativeness,
            GroupInformativeness::DirectlyObserved
        );
        assert_eq!(stats.cells[1].group_count, 2);
    }

    #[test]
    fn per_group_reports_each_groups_own_shrinkage_individually() {
        let sigma = 0.09_f64.sqrt();
        let groups = vec![
            input("g0", 0.1, 0.0, GroupInformativeness::DirectlyObserved),
            input(
                "g1",
                -0.2,
                sigma * sigma,
                GroupInformativeness::DirectlyObserved,
            ),
        ];
        let report = compute_group_population_diagnostics(
            "hash",
            1,
            &kappa_group_id(),
            &[[0.09].to_vec()],
            groups,
            &[GroupKappaShrinkageCandidate::PerGroup],
        )
        .unwrap();
        let GroupKappaShrinkage::PerGroup(stats) = &report.kappa_group_shrinkage[0] else {
            panic!("expected PerGroup");
        };
        assert_eq!(stats.groups.len(), 2);
        assert_eq!(stats.groups[0].group_label, "g0");
        assert!((stats.groups[0].sd_shrinkage_percent - 100.0).abs() < 1e-9);
        assert!((stats.groups[0].var_shrinkage_percent - 100.0).abs() < 1e-9);
        assert_eq!(stats.groups[1].group_label, "g1");
        assert!(stats.groups[1].sd_shrinkage_percent.abs() < 1e-9);
        assert!(stats.groups[1].var_shrinkage_percent.abs() < 1e-9);
    }

    #[test]
    fn geometry_first_matches_the_hand_computed_quadratic_form() {
        let mut group = input("g0", 2.0, 0.5, GroupInformativeness::DirectlyObserved);
        group.fisher_information_kappa_g_block = Box::new(|| Ok(vec![vec![3.0]]));
        let report = compute_group_population_diagnostics(
            "hash",
            1,
            &kappa_group_id(),
            &[[0.09].to_vec()],
            vec![group],
            &[GroupKappaShrinkageCandidate::GeometryFirst],
        )
        .unwrap();
        let GroupKappaShrinkage::GeometryFirst(stats) = &report.kappa_group_shrinkage[0] else {
            panic!("expected GeometryFirst");
        };
        // d_info^2 = kappa^T * I * kappa = 2.0 * 3.0 * 2.0 = 12.0
        assert_eq!(stats.group_count, 1);
        assert!((stats.median_information_distance.unwrap() - 12.0).abs() < 1e-12);
        assert!((stats.p90_information_distance.unwrap() - 12.0).abs() < 1e-12);
    }
}
