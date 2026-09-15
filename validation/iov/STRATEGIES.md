# The five Stage 2 latent-treatment strategies and their composition (issue #52)

Stage 2 ("research: inner-problem dimensionality and identifiability", scoped to the
one-compartment analytical kernel and `generic_ode` only) evaluates a subject's conditional-mode
objective over `[eta; kappa_group_0; ...; kappa_group_{K-1}]` under five candidate latent
treatments, drawn from issue #52's RQ1. They all attack the same objective — the same data term,
the same `Ω ⊕ (I_K ⊗ Π)` prior (`crate::latent_prior::LatentPrior`) — differing only in how much of
the latent vector actually gets searched, and how. This note is the "cross-cutting note on the
five strategies" earlier code comments (`occasion_execution.rs`) refer to; it did not previously
exist as a committed document.

RQ1 asks for objective accuracy and cost versus `K` and sampling density across all five. RQ2–RQ4
(ω/π recovery bias, individual-vs-population identifiability, and π→0 boundary behavior) and
Decision Gate 1 (choosing production defaults from the accumulated evidence) apply across all
five as well — see issue #52's own comment thread for the authoritative RQ text.

## 1. `joint_laplace` — implemented

**What it does:** runs an unreduced Newton search over the entire `[eta; kappa]` vector, no
reduction of any kind. `crate::occasion_execution::evaluate_subject_occasion_aware_laplace`.

**Applicability:** every occasion-informativeness class, always exact up to the Laplace
approximation's own error (no additional approximation from a reduced search). The baseline every
other strategy is compared against.

**Cost:** `O((q + Kr)^3)` per Newton iteration's Cholesky solve, plus derivative propagation at the
full `q + Kr` dual-number width — the most expensive strategy, by construction.

## 2. `structural_marginalization` — implemented

**What it does:** analytically drops the trailing block of `StructurallyNonInformative` occasion
groups (`crate::occasions::OccasionInformativeness`) before running Newton, by truncating the
subject's own trailing records and rebuilding a smaller schedule
(`crate::occasions::{find_marginalizable_boundary, truncate_for_marginalization}`), then
delegating unmodified to `joint_laplace` on the reduced problem
(`crate::structural_marginalization::evaluate_subject_occasion_aware_structural_marginalization`).

**Why it's exact, not approximate:** a `StructurallyNonInformative` group's kappa never appears in
any likelihood term. Its data gradient/Hessian entries are identically zero everywhere (not just
at the origin), its prior Hessian block is exactly `Π⁻¹` and exactly decoupled from every other
coordinate, so `joint_laplace` run unmodified on the full vector already converges those
coordinates to exactly `0.0` and their net contribution to `laplace_nll` is exactly zero — a
three-way cancellation between the prior's own normalizing term, the mode-Hessian's logdet, and
the dimension-count constant. `structural_marginalization`'s only value is skipping that unneeded
work: `laplace_nll` matches `joint_laplace`'s to near machine precision
(`crates/mantra-engine/src/structural_marginalization.rs`'s
`matches_joint_laplace_on_the_full_untruncated_problem` test measures `~1e-14`–`1e-16` relative
agreement), while the Newton search itself runs over a strictly smaller `q + K'r` width.

**Applicability:** only the trailing suffix of a subject's occasion groups that are
`StructurallyNonInformative`. Groups that are `CarryOverOnly` (reach the likelihood through
carried-over state, even with zero observations of their own) cannot be marginalized this way —
their effect is not exactly zero, only unobserved directly. Requires the marginalizable groups to
form a genuine trailing suffix of the subject's own *records*, not just the occasion timeline; a
pooled group with an occasion on both sides of the cutoff is rejected explicitly rather than
truncated incorrectly (`find_marginalizable_boundary`'s interleaving check).

**Cost:** identical Newton mechanics to `joint_laplace`, but at width `q + K'r` (`K' <= K`) instead
of `q + Kr` — evidence in `validation/iov/reports/structural_marginalization_evidence.json`'s
`dimensionality_reduction_vs_trailing_groups` shows the reduced width staying flat as trailing
non-informative occasions accumulate, while `joint_laplace`'s width grows linearly.

## 3. `shrink_to_prior_mean` — implemented

**What it does:** screens each *kappa* coordinate by its data-only Fisher information at `latent = 0`
(`crate::occasion_execution::subject_occasion_aware_data_fisher_information`); a coordinate below
`identifiability_threshold` is not searched but pinned to its conditional prior mean given the
searched coordinates. Because `Ω ⊕ (I_K ⊗ Π)` has no cross-block covariance, that mean is computed
within one occasion group, `κ_U = Π_UA Π_AA⁻¹ κ_A`, and is exactly `0` for a fully screened group.
Newton runs on the full objective restricted to that linear subspace; the Laplace value uses the
full-width Hessian at the lifted mode, as #77's eta `ShrinkToPriorMean` does
(`crate::shrink_to_prior_mean::evaluate_subject_occasion_aware_shrink_to_prior_mean`). Eta is never
screened here.

**Approximation:** the shrunk coordinates' true posterior mode is not exactly the prior mean, so the
full gradient at the reported mode is nonzero (`full_gradient_norm`). For a
`StructurallyNonInformative` group the information is exactly zero, the mode *is* the prior mean,
and the result agrees with `joint_laplace` and `structural_marginalization` to 1e-8.

**Applicability:** any kappa coordinate, including the `CarryOverOnly` groups
`structural_marginalization` cannot touch, and pooled groups interleaved across a cutoff (no
record truncation is involved).

**Evidence** ([README §4](README.md#4-all-five-latent-treatments-on-shared-designs-stage-2-rq1)):
the cost of shrinking a group scales with its information *relative to the prior precision*
`1/π²`, not with the information alone — shrinking groups two orders below `1/π²` cost 0.002 nats
on a sparse 10-dose regimen; groups comparable to `1/π²` cost 0.4. That makes the ratio, not a raw
threshold, the natural eligibility rule to decide at Gate 1.

## 4. `block_elimination` — implemented (washout-truncated)

**What it does:** at every occasion switch, after integrating the outgoing occasion, the
second-order sensitivity pass zeroes the carried state's derivatives with respect to the outgoing
group's kappa and reuses those dual slots for the entering group, so every dual runs at local width
`q + r` whatever `K` is (`occasion_aware_second_order_pass(.., washout_truncated = true)`, both
kernels). Each prediction then depends on eta and its own group's kappa only, and the Hessian is
exactly arrow-shaped: the Newton step and `logdet` come from a Schur complement
`S = A − Σ_g B_g D_g⁻¹ B_gᵀ`, `logdet H = logdet S + Σ_g logdet D_g`
(`crate::block_elimination`).

**Approximation:** only *derivatives* are truncated — prediction values carry the full state — so
the truncated gradient is not the gradient of any scalar objective. The search therefore solves it
as an estimating equation (each group's kappa stationary for its own occasion's likelihood terms
plus the prior, ignoring its effect on later occasions) with a gradient-norm merit function, and
the Laplace value pairs the exact conditional NLL there with the truncated Hessian's `logdet`.
Exact when earlier occasions have washed out; otherwise the discarded first-order sensitivity is
reported per switch (`dropped_carry_over_sensitivity`, state units).

**Evidence:** matches `joint_laplace` to 1e-10 under a one-week washout; error and dropped
sensitivity grow together as occasions move closer (+0.26 nats at 12h spacing with ~28 mg dropped,
+0.01 at 36h, indistinguishable from 72h). At K=16 it is already 4× faster than `joint_laplace`
and is the only strategy whose sensitivity width does not grow with `K`.

## 5. `linearized_kappa` — implemented (FO and FOCE)

**What it does:** for fixed eta, predictions are linearized in the whole kappa vector at `κ₀`
(`f ≈ f(η, κ₀) + J(κ − κ₀)`), residual variance is taken at `f(η, κ₀)`, and the kappa integral is
closed form: `y | η ~ N(f − Jκ₀, diag(R) + J (I_K ⊗ Π) Jᵀ)`. Laplace is then taken over eta alone.
The eta gradient is exact (it needs `∂f/∂η`, `∂J/∂η`, and for FOCE `∂J/∂κ` — all blocks of the
ordinary second-order pass); the eta curvature and the `logdet` use the Gaussian marginal's
*expected* information, since the exact Hessian would need third derivatives
(`crate::linearized_kappa`).

- **FO** (`LinearizationPoint::Zero`): `κ₀ = 0`, no kappa search.
- **FOCE** (`LinearizationPoint::ConditionalMode`): re-linearizes at `κ₀ = κ̂(η)`, the kappa-only
  conditional mode, at every eta the outer search evaluates. The outer gradient is the total
  derivative, `∂L/∂η + (dκ̂/dη)ᵀ ∂L/∂κ₀`, with `dκ̂/dη = −H_κκ⁻¹ H_κη` from the exact joint Hessian
  (implicit function theorem).

**Rejected FOCE forms (negative results).** Two cheaper forms were implemented and discarded,
because *any* `κ₀` held fixed while eta moves makes the eta objective badly wrong away from the
linearization point (at one subject, the fixed-`κ₀` objective read 28.6 / 22.1 / 16.5 nats across
η = −0.3 / 0 / 0.3, against a true 24.2 / 23.3 / 24.1):
1. `κ₀` fixed at a `joint_laplace` mode, eta re-optimized: eta drifted (0.057 vs the joint −0.002)
   and the variant was *less* accurate than FO on sparse designs.
2. Alternating eta search at fixed `κ₀` and kappa search at fixed eta to a fixed point: drifted to
   implausible points (η̂ = −0.54, κ₀ = 0.89 on a design whose joint mode is η̂ = −0.03).

**Scope:** additive, proportional, and combined normal residuals only; log-normal and custom
likelihoods and censored records are explicit `Unsupported` errors (their marginal over linearized
kappa is not Gaussian in the observation).

**Evidence:** both variants are exact (1e-6) for a model linear in kappa. On nonlinear designs FOCE
stays within 0.05 nats of the 3D oracle across π and within 0.03–0.08 of `joint_laplace` across
spacing; FO is off by 0.1–1.1 nats. As implemented, both are *slower* than `joint_laplace` (full
second-order pass plus dense `N×N` marginal algebra, plus an inner kappa solve for FOCE) — so this
implementation buys accuracy-vs-model-structure insight, not speed.

## Composition — implemented

**What it does:** `crate::composed_latent_treatment::evaluate_subject_occasion_aware_composed` runs the
strategies as one pipeline. The policy (`ComposedLatentTreatmentPolicy`) is fully explicit and has no
default:

1. `structural_marginalization`'s trimming, when requested. If the design forbids it (a pooled
   group interleaved across the cutoff), the reason is reported and the subject runs untrimmed —
   exact, only slower.
2. Screening. A kappa coordinate is pinned to its conditional prior mean when
   `data_information_ll / (Π⁻¹)_ll < threshold`. This is the relative form §3's evidence pointed to,
   and it uses the same lift as `shrink_to_prior_mean`, now stored block-diagonally so that
   projecting an arrow Hessian keeps it arrow-shaped with per-group block sizes.
3. Carrier. `block_elimination` searches the screened coordinates with the arrow solve. When it
   fails, does not converge, or its largest normalized dropped carry-over sensitivity exceeds the
   tolerance, the same trimmed subject is screened with *full-width* information and solved by
   `joint_laplace`. The block attempt stays in the result.

**Screening and the block carrier agree by construction.** With the block carrier, information is
read off the washout-truncated pass, so each kappa coordinate counts only its own occasion's
records. A `CarryOverOnly` group then has exactly zero information, but that changes nothing: its
truncated gradient is prior-only, so `block_elimination` holds it at κ = 0 with `B_g = 0` and
`D_g = Π⁻¹`, and its net Laplace contribution is zero. The carry-over information the truncation
discards is not what screening decides; it is what the dropped-sensitivity diagnostic measures.

**The normalized diagnostic.** The pass reports, per switch, the dropped derivatives of each carried
compartment with respect to the outgoing kappa. That is the gradient norm and, separately, the
Frobenius norm of the Hessian entries in the kappa slots (including η–κ). The larger of the two is
divided by the compartment's peak `|state|` over the subject (`crate::ode::CarryOverTracker`).
Two alternatives were rejected on derivation and test:

- **Dividing by the state at the switch.** For first-order loss `s = A·exp(−k·e^κ·T)`, `(∂s/∂κ)/s =
  −k·e^κ·T` *grows* with washout, flagging exactly the switches the truncation handles best.
- **The gradient alone.** The dropped curvature is `|kT(kT − 1)|·s` against the gradient's `kT·s`.
  It reaches the Laplace `logdet` through the residual-weighted second-derivative term, so it
  matters most where data disagree with the typical profile. On an unsampled dose followed 36 h
  later by off-profile data, the gradient-only value is 0.005 while `block_elimination` is 0.056
  nats from `joint_laplace`. The Hessian term raises the diagnostic to 0.07.

**Evidence** ([README §5](README.md#5-composed-latent-treatment-stage-2)):

- **Speed on the target scenario.** Every-dose oral Ka IOV (large-scale model, `q = 3`, `r = 1`) at
  K = 60: `block_elimination` is 18–25× faster than `joint_laplace` and within 0.005 nats. Structural
  trimming gives 2.7× on sparse subjects. Screening at relative thresholds ≤ 0.1 removes exactly the
  zero-information groups (searched width 63 → 6–14) at no cost. Shrinking sparse samples (relative
  0.15–0.27) costs ~0.1 nats.
- **The fallback diagnostic is not calibrated to nats.** Normalized values of 0.05–0.3 correspond to
  0.0004 nats (Ka), 0.009 (IV CL, 24 h spacing), and 0.29 (IV CL, off-profile carry-over gap).
  Consequences:
  - At tolerance 0.01 every Ka subject falls back and pays for block *and* joint, keeping 3 of 20
    calibration cases.
  - At 0.1 it keeps 13, but accepts a 0.056-nat error.
  - No tolerance separates the families. A state sensitivity cannot know how strongly the likelihood
    weights the later records, or how far their residuals sit from zero.
- **Fix in `block_elimination`.** Per-block damping of an indefinite arrow Hessian took ~1e10 steps
  that the gradient-norm merit accepted. The arrow solve now damps uniformly, exactly like the dense
  damped Cholesky. See README §5.

## Decision Gate 1

RQ1 now has accuracy and cost evidence for all five strategies (README §4). What it shows, without
choosing defaults:

- `structural_marginalization` is exact and never worse than `joint_laplace`; it is a free
  reduction whenever a trailing structurally non-informative block exists.
- `shrink_to_prior_mean`'s cost is governed by information relative to `1/π²`; an eligibility rule
  on that ratio is the open choice.
- `block_elimination` is the only strategy with a real asymptotic cost advantage, and its
  approximation is self-reporting (`dropped_carry_over_sensitivity`); a production policy would need
  a tolerance on that diagnostic, or a fallback to `joint_laplace` above it.
- `linearized_kappa` FO is not accurate enough on the designs tested to be a default; FOCE is
  accurate but, as implemented, not cheaper.
- `joint_laplace` itself can be off by ~0.1 nat where carry-over information is comparable to the
  prior precision (the gap-24h case), which bounds what any Laplace-based strategy can promise
  there.

- Composition works mechanically, and on the every-dose Ka scenario the block carrier is both fast
  and accurate. Structural trimming and relative-information screening (≤ 0.1) are free.
- The one piece that does not hold up is the fallback test. A peak-normalized state sensitivity is
  a coarse screen, not a nats bound, and at any single tolerance it either discards the Ka speed-up
  or accepts a 0.056-nat error on an off-profile carry-over design. A likelihood-scale check is
  needed for the fallback to be "no fuss". Candidates:
  - a full-width Newton decrement at the block mode, about one `joint_laplace` iteration;
  - weighting the dropped sensitivity by the downstream records' residual-weighted sensitivity.

A per-group strategy-selection policy keyed off informativeness class, relative information and a
carry-over check remains the likely shape of the Gate 1 answer. Before choosing it, Gate 1 still
needs two things: a calibrated carry-over check, and the RQ2–RQ4 evidence (ω/π recovery bias,
individual-vs-population identifiability, π → 0).
