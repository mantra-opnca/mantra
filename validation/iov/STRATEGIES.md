# The five Stage 2 latent-treatment strategies (issue #52)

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

## 3. `shrink_to_prior_mean` — not yet implemented

**What it would do:** for a kappa block whose *data* sensitivity is below a numerical threshold
(not the structural, timeline-only precondition `structural_marginalization` uses, but a
curvature/identifiability check — e.g. the smallest eigenvalue of that block's data-only Fisher
contribution), skip estimating it via Newton and instead fix it at its conditional prior mean given
the informative components, `E[kappa_U | kappa_A] = Π_UA · Π_AA⁻¹ · kappa_A` (or `0` when it is the
whole block, since kappa's prior has no cross terms with eta by construction). This directly
adapts `UnidentifiableEtaPolicy::ShrinkToPriorMean` (issue #77,
`crates/mantra-model/src/lib.rs:8227-8236`), which already implements exactly this conditional-mean
projection for subject-level eta, from eta blocks to occasion-level kappa blocks.

**Applicability:** covers `CarryOverOnly` groups (and any `DirectlyObserved` group whose kappa
happens to be practically, not just structurally, unidentifiable — e.g. one observation on a
group with a nonlinear model where sensitivity is numerically negligible) that
`structural_marginalization` cannot touch, at the cost of being an approximation (the true
posterior is not exactly the prior mean for these groups) rather than an exact reduction.

**Open design question:** what identifiability threshold and eligibility rule to use per group —
this is itself part of RQ1's evidence-gathering, not a settled default.

## 4. `block_elimination` — not yet implemented

**What it would do:** under washout (an occasion's carried-over state fully decays before the next
occasion begins), each occasion's likelihood contribution depends on eta and *only its own* kappa
block, never another occasion's. The joint Hessian is then exactly arrow-structured (each kappa
block coupled only to the shared eta rows/columns, never to another kappa block), so each block's
contribution can be eliminated via a Schur complement — solve each occasion's kappa given eta in a
cheap per-occasion step, then optimize only over eta at the outer level — instead of a dense joint
Newton over the whole `q + Kr` system.

**Applicability:** any design where washout can be assumed (or verified) between occasions;
`LatentPrior`'s own Hessian contribution is already exactly block-diagonal (no cross terms between
kappa groups, proven by `latent_prior.rs`'s own tests), but the observation-NLL Hessian is
currently assembled densely (`occasion_execution.rs`'s
`conditional_nll_occasion_aware_gradient_hessian`) with no sparsity exploited yet — this is new
math, not a reuse of existing machinery the way `structural_marginalization` is.

**Cost target:** `O(K)` per-occasion solves of size `O(r^3)` plus one outer `O(q^3)` solve, instead
of one `O((q+Kr)^3)` solve — the biggest asymptotic win of the five strategies, if washout holds.

## 5. `linearized_kappa` — not yet implemented

**What it would do:** an FO/FOCE-style linearization of the model's dependence on kappa (a Taylor
expansion of predictions to first order in kappa around a reference point, e.g. `kappa = 0` or the
eta-conditional mode), turning the kappa integral into a closed-form Gaussian update instead of a
per-occasion nonlinear Newton re-solve.

**Applicability:** every occasion, but as an approximation whose quality depends on how nonlinear
the model's response to kappa actually is — the weakest-guarantee strategy of the five, trading
approximation error for the largest per-iteration cost reduction as `K` grows (no per-occasion
re-solve of the nonlinear forward model at all).

**Open design question:** genuinely new math (unlike `structural_marginalization` and
`shrink_to_prior_mean`, this is not a reduction over existing exact machinery) — needs its own
derivation and finite-difference validation before any evidence-gathering.

## Decision Gate 1

RQ1's evidence (accuracy and cost, both axes, across designs) feeds a choice of production
strategy or — more likely, per the issue's own "choose production strategies" (plural) framing —
a strategy-selection *policy* keyed off each occasion group's informativeness class: e.g.
`structural_marginalization` for `StructurallyNonInformative` groups, `joint_laplace` or
`linearized_kappa` for `DirectlyObserved` groups, `shrink_to_prior_mean` or `block_elimination`
for `CarryOverOnly` groups under washout. That composition is itself an open design question this
note does not resolve — Decision Gate 1 resolves it once RQ2–RQ4 evidence exists for the
strategies that need it.
