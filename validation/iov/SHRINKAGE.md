# The five Stage 3 shrinkage/EBE diagnostic candidates (issue #52)

Stage 3 ("research: shrinkage and EBE diagnostics under IOV ... → decision gate 2") reports on
occasion-level kappa random effects the same class of quantity `crate::diagnostics` already
reports for subject-level eta — empirical Bayes estimates, shrinkage, and information-geometric
distance — under all five Stage 2 latent-treatment strategies and their composition. All five
candidates are implemented in `crates/mantra-engine/src/occasion_diagnostics.rs`, read off an
already-run `crate::occasion_population::OccasionPopulationEvaluation` (no re-fitting, except
`GeometryFirst`'s one deliberate exception — see its own section).

The one concept every candidate must get right, because none of it exists for eta: a kappa
coordinate's `KappaCoordinateProvenance` — `Estimated` (freely searched), `Pinned { conditional_prior_variance }`
(screened to its conditional prior mean by `shrink_to_prior_mean`/composed screening), or
`Marginalized` (trimmed away by structural marginalization, never part of any evaluated problem).
A `Pinned` coordinate's reported variance is a property of the prior and the identified
coordinates alone — it says nothing about what this subject's *data* said about that kappa
dimension. A `Marginalized` coordinate has no posterior variance at all. Every candidate below
either excludes these two states from its main statistic, or (for `Stratified`) reports on them
separately — never averages them into the same number as an `Estimated` coordinate.

`crates/mantra-engine/examples/iov_shrinkage_evidence.rs` runs all five over four shared designs;
`validation/scripts/verify_iov_shrinkage.py` checks the properties below against that evidence;
`validation/scripts/plot_iov_shrinkage.py` renders it. `README.md` §9 has the running evidence.

## 1. Pooled — implemented

**What it does:** `sh_sd,l = (1 - SD{κ̂_{i,g,l} : Estimated}/π_l) * 100`,
`sh_var,l = (1 - Var{κ̂_{i,g,l} : Estimated}/Π_ll) * 100` — one number per kappa dimension, pooling
every `Estimated` occasion of every subject. The direct occasion-level analogue of
`crate::diagnostics::EtaShrinkage`'s SD/variance-of-EBE shrinkage.

**Provenance handling:** `Pinned` and `Marginalized` coordinates are excluded from the pool
entirely, not down-weighted or zero-filled — folding a pinned value (which sits exactly at its
conditional prior mean) into the pool collapses the empirical spread and *overstates* shrinkage
for a reason that has nothing to do with what the estimated coordinates' data said.
`estimated_count`/`pinned_count`/`marginalized_count` are reported alongside the statistic.

**Cost:** `O(Σ K_i)`, trivial — dominated entirely by the evaluation already run.

**Falsifying test:** `pooled_shrinkage_excludes_pinned_coordinates_and_naive_pooling_overstates_shrinkage`
(`occasion_diagnostics.rs`) and the harness's `threshold_sweep` design/`verify_iov_shrinkage.py`:
a naive (unfiltered) pool of every reported kappa mode must never show *less* shrinkage than the
provenance-filtered number once screening pins something — the evidence (§9) confirms this holds
at every measured threshold.

## 2. Per-index — implemented

**What it does:** the same SD/Var formula as Pooled, bucketed by occasion-index
(`OccasionSubjectKappaDiagnostic::index` — the group's earliest occasion ordinal; under
`OccasionSharing::PooledByKey` this is a documented simplification, since one group can span
several occasions) instead of pooled globally. Reports a shrinkage *profile* over occasion
position rather than one number.

**The low-n guard, the candidate's whole reason for existing:** a bucket with fewer than
`MIN_INDEX_BUCKET_ESTIMATED_COUNT` (5, provisional — stricter than the bare `n ≥ 2` a nonzero-df SD
needs, looser than `crate::diagnostics::DiagnosticsConfig::enable_shash`'s `n ≥ 10` gate, which
tests a higher moment) reports `sd_shrinkage_percent`/`var_shrinkage_percent` as `None` and
`low_n: true`, never a spurious 100% from `SD` of zero or one points. Every index observed
anywhere in the population gets a bucket, including an all-pinned/all-marginalized one, so a
missing index and a low-n index stay distinguishable facts.

**Applicability limit:** needs subjects to be index-comparable; degrades on a heterogeneous-`K`
cohort's high-index tail, which is exactly what the guard is for.

**Falsifying test:** `per_index_profile_reflects_heterogeneous_k_bucket_membership_and_flags_low_n`
(`occasion_diagnostics.rs`) and the harness's `heterogeneous_k` design (5 subjects at K=6, 1 at
K=9): every bucket's `estimated_count` must match its known analytic value, and every bucket below
the guard must report `None`, never a plain number that looks identical to a well-supported one.

## 3. Posterior-variance — implemented

**What it does:** `sh_{i,g,l} = (1 - [H_i⁻¹]_{(g,l),(g,l)}/Π_ll) * 100`, using the conditional-mode
Hessian the Newton search already computes (issue #52 Stage 3's substrate: `posterior_variance` on
`OccasionAwareLaplaceResult`/`BlockEliminationResult`/`ShrinkToPriorMeanResult`/
`ComposedLatentTreatmentResult`). The per-subject analogue of
`crate::diagnostics::SubjectDiagnostic.individual_shrinkage_percent`.

**Provenance handling:** for `Pinned` coordinates the "posterior variance" reported is the
conditional *prior* variance (`Π_UU - Π_UA Π_AA⁻¹ Π_AU`) — screening never evaluated data curvature
there — reported as `pinned_mean_shrinkage_percent`, kept separate from
`mean_individual_shrinkage_percent` (which is `Estimated`-only). `Marginalized` reports `None`.

**Cost:** dense `O((q+Kr)^3)` diagonal-of-inverse extraction for the `joint_laplace`/full-width
carrier; a closed-form arrow extraction `[H⁻¹]_{gg} = D_g⁻¹ + W_g S⁻¹ W_gᵀ` for the
`block_elimination`/composed block carrier, reusing `ArrowFactors`'s already-computed
`d_lower`/`w`/`s_lower` at `O(Σ r_g^3 + q^3)`.

**Falsifying test:** the substrate commit's arrow-vs-dense cross-check on a coupled (non-diagonal
η–κ) fixture proves the `W_g S⁻¹ W_gᵀ` correction is load-bearing — a naive `D_g⁻¹`-only shortcut
measurably diverges there. `posterior_variance.rs` additionally cross-checks the dense path
against an independent Jacobi-eigendecomposition oracle
(`mantra_reference::diagnostics::reference_posterior_variance_diagonal_via_eigendecomposition`),
algorithmically unrelated to the production Cholesky-based path, per this repo's
production/reference-independence rule. The harness's `coupled_vs_decoupled` design further shows
a coupled (kappa-on-CL) subject shrinks measurably less than a decoupled (kappa-on-V) one, since
the coupled coordinate borrows posterior curvature a decoupled one cannot (§9).

## 4. Stratified — implemented

**What it does:** buckets by `OccasionInformativeness` (`DirectlyObserved`/`CarryOverOnly`/
`StructurallyNonInformative` — timeline-derived, independent of any screening/marginalization
policy choice) crossed with provenance. Within a stratum: `Estimated` coordinates get Pooled's
same SD/Var formula restricted to that stratum; `Pinned` coordinates get a variance-ratio
statistic (how much they were pinned by, reusing Posterior-variance's formula, since a pinned
coordinate has no empirical spread of its own to measure); `Marginalized` gets a count only.

**Why it exists, distinct from Pooled/Per-index:** those two candidates *filter out*
Pinned/Marginalized coordinates before computing anything. Stratified is the candidate that
reports *on* those populations too, instead of letting them silently vanish from every other
candidate's pool.

**The anti-circularity requirement:** stratum boundaries are always `OccasionInformativeness`,
computed from the timeline alone before any policy decision — never the screening rule's own
threshold or outcome. Stratifying on the policy's own cutoff would trivially read "100% shrinkage
below threshold" by construction, since the cutoff is what decides `Pinned` vs. `Estimated` in the
first place. Provenance is only ever a secondary cross-tab within an already policy-independent
stratum.

**Falsifying test:** `stratum_membership_is_threshold_invariant_while_provenance_within_it_is_not`
(`occasion_diagnostics.rs`) — the same subject at two very different screening thresholds has
identical `informativeness` per group at both, while the `Estimated`/`Pinned` split visibly shifts;
`cross_tab_distinguishes_pinned_by_informativeness` confirms `(CarryOverOnly, Pinned)` and
`(DirectlyObserved, Pinned)` are reported as distinct cells, not merged.

## 5. Geometry-first — implemented (scoped to `d_info²_g`)

**What it does:** `d_info²_g = κ̂_g^T I_g(κ̂_g) κ̂_g`, an information-weighted distance per occasion
group using the *data-only* Fisher information at the reported mode (not the prior precision
`Π⁻¹` — using the prior instead is the concrete wrong-implementation failure mode this candidate's
test targets, since it would grow as `π` shrinks, the opposite of an information-weighted
distance). The occasion-level analogue of `crate::diagnostics::SubjectDiagnostic.information_distance`
— reporting something the other four structurally cannot: a subject whose data pulls hard in a
low-information direction, even when its point estimate has not "shrunk" much by any SD/Var
measure.

**The one deliberate re-evaluation in this module:** no earlier Stage 3 substrate commit retained
the data-only Fisher information past the mode search (only its screening-derived summaries
survive, and those are policy-dependent). Rather than thread a fifth field through every
occasion-aware result type for a candidate whose default-computation status is itself a Gate 2
question, `GeometryFirst` re-derives it directly via
`subject_occasion_aware_data_fisher_information`, once per subject. No other candidate here
re-evaluates anything.

**Not per kappa dimension:** `d_info²_g` is a joint quadratic form over a group's *whole* kappa
vector (mirroring eta's own `information_distance`, one number per subject over every eta
dimension jointly), so `GeometryFirstKappaShrinkage` is one population-level rollup (median/p90 —
an information distance has no natural scale to normalize a mean by), not one per kappa dimension.
The joint-manifold Riemannian-leverage generalization the plan sketched alongside `d_info²_g` was
not attempted: no multi-kappa fixture in this repo motivates the extra machinery, and `d_info²_g`
alone already delivers the candidate's core claim.

**Falsifying test:** at fixed simulated data, sweeping `π` shows the correct form's ratio across a
4× `π` range is 1.91×, against the wrong `κ̂²/Π_ll` form's 0.12× (measured, not guessed) — the wrong
form scales visibly with `1/π²`, the correct one does not.

## Decision Gate 2 — the central question decided, evidence still open

**Decided (2026-09-16), ahead of the rest of the evidence.** Unlike Gate 1, which picked one
composed latent-treatment policy from five competing implementations of the same reduction, Gate 2
does not pick a winner among the five candidates here. They are not competing estimates of one
quantity — `Pooled`/`PerIndex` report empirical spread of the EBE, `PosteriorVariance` reports
per-subject curvature, `Stratified` reports the same split by a policy-independent timeline
classification, and `GeometryFirst` reports an information-weighted distance no SD/Var-based number
can express. Production reports **all five together**, under a `kappa_shrinkage` schema section
(each candidate its own named subsection), whenever a model declares an occasion-level block. That
schema/CLI wiring is Stage 4's job, not this stage's; it is recorded here so Stage 4 does not have
to rediscover it.

What Gate 2 still needs to decide, now narrower given the above: whether pinned coordinates are
ever admitted into a pooled/stratified denominator under any configuration; the default pooling key
for `PerIndex`; the minimum-n suppression threshold (currently `5`, provisional); whether
`GeometryFirst` and `PosteriorVariance` are computed by default or opt-in given their extra cost —
"report all five" does not imply "always eagerly compute all five," and an opt-in flag per
candidate (mirroring `DiagnosticsConfig::enable_shash`'s existing precedent) is still on the table;
and evidence that the SD/Var-based candidates' numbers actually correlate with recovery quality,
not just internal consistency (§9's IOV-rich design is the first such evidence, and it is
inconclusive at the scale measured so far — see the negative result recorded there).

**Cohort-scale evidence at K = 181 has landed** (`just iov-shrinkage-cohort`, `README.md` §9): on
the #16 cohort (300 subjects) under `ComposedLatentTreatmentPolicy::production()`,
`PosteriorVariance`/`Pooled`/`PerIndex`/`Stratified` each cost ~0.015 s (they read fields the
composed evaluation already computed), while `GeometryFirst` costs **49.4 s — ≈3,300× the other
four**, more than half the underlying evaluation's own 87.1 s. This is the decisive, measured
answer to the opt-in-vs-default question for `GeometryFirst`: eagerly computing it by default would
roughly double a cohort-scale diagnostics call's wall time for one candidate among five. No defects
were found (`unexpected_nan_posterior_variance_entries` is `0` everywhere), but 52% of `PerIndex`'s
181 occasion-ordinal buckets are `low_n` at this scale — the guard works correctly (suppresses
rather than fabricates), but it suggests occasion ordinal may not be the right default pooling key
for a cohort this sparse.

**The provenance-mixing interface guard is already vacuously satisfied.**
`compute_occasion_population_diagnostics` is `occasion_diagnostics`'s only public function, and it
takes no caller-supplied flag for how pinned/marginalized coordinates are treated — every
candidate's provenance handling is fixed in the implementation, not caller-configurable. There is no
interface surface through which a caller could mix provenances incorrectly, so no new guard code was
needed; recorded here rather than adding a no-op check.

Still open before the gate closes: whether pinned coordinates are ever admitted into a
pooled/stratified denominator under any configuration; `PerIndex`'s default pooling key (the cohort
evidence above argues against raw ordinal position at scale); the minimum-n suppression threshold
(currently `5`, provisional); the opt-in-vs-default choice for `GeometryFirst` and
`PosteriorVariance` (now backed by real cohort timing for the former); and a properly powered
recovery-accuracy check for the SD/Var-based candidates (§9's IOV-rich design's check is
inconclusive so far — Monte Carlo noise at a single draw per occasion, not a candidate defect).
