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
five as well — see issue #52's own comment thread for the authoritative RQ text. RQ2–RQ4 evidence is
in [README §6](README.md#6-variance-components-ω-and-π-recovery-identifiability-and-π--0-stage-2-rq2rq4);
it estimates `(ω, π)` at truth θ and σ, since fitting a `Π` block is Stage 4.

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
2. Screening. A kappa coordinate is pinned to its conditional prior mean when the policy's
   [`ScreeningRule`] says the data cannot pay for searching it — either
   `data_information_ll / (Π⁻¹)_ll < threshold` (the relative form §3's evidence pointed to, and the
   rule every §2–§6 number was measured under) or the estimated nats that pinning costs (Gate 1's
   guards, below). Either way it uses the same lift as `shrink_to_prior_mean`, stored
   block-diagonally so that projecting an arrow Hessian keeps it arrow-shaped with per-group block
   sizes.
3. Carrier. `block_elimination` searches the screened coordinates with the arrow solve. When it
   fails, does not converge, or its `CarryOverCheck` rejects it, the same trimmed subject is
   screened with *full-width* information and solved by `joint_laplace`. The block attempt stays in
   the result. The three checks are described below.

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

**The nats-scale checks.** At the block mode `x_b`, a less-truncated carrier gives `(g, H)`, and the
block's own truncated Hessian is `H₀`. Then

`L_block − L_fallback ≈ ½ gᵀH⁻¹g + ½ (logdet H₀ − logdet H)`.

- **First term:** the objective still to gain by a Newton step. The block search zeroes the
  *truncated* gradient, not `g`.
- **Second term:** the `logdet` error of the dropped curvature.
- **Free coordinates.** The decrement moves every coordinate that either the block carrier searched
  or the check carrier's own relative information (at `x_b`) leaves unscreened. It projects through
  the same conditional-mean lift. The estimate therefore targets the *screened* fallback that would
  actually replace the block value.
- **Damping.** If either factorization needs damping, the estimate is never trusted.

The two checks differ only in the carrier:
- **`FullWidthOneStep`:** the exact full-width carrier. Its cost is about one `joint_laplace`
  iteration, growing as `K²`.
- **`LookaheadOneStep`:** a truncated pass with **lookahead 1**. At each switch it drops only the
  oldest kappa block and shifts the rest one block older (`DerivativeScope::Truncated { lookahead }`,
  dual width `q + (L+1)r`). Each kappa's carry-over into the next segment is kept, and the Hessian
  is bordered block-tridiagonal. The cost stays independent of `K`, and the pass reports the
  normalized sensitivity it still drops (carry-over two segments back) as a tail indicator.

**Rejected alternative:** weighting the dropped state sensitivity by downstream residual-weighted
sensitivities. It needs the same extra derivatives as lookahead 1, and it still does not produce a
nats number with the Laplace `logdet` term included.

**Evidence** ([README §5](README.md#5-composed-latent-treatment-stage-2)):

- **Speed on the target scenario.** Every-dose oral Ka IOV (large-scale model, `q = 3`, `r = 1`) at
  K = 60: `block_elimination` is 18–25× faster than `joint_laplace` and within 0.005 nats. Structural
  trimming gives 2.7× on sparse subjects. Screening at relative thresholds ≤ 0.1 removes exactly the
  zero-information groups (searched width 63 → 6–14) at no cost. Shrinking sparse samples (relative
  0.15–0.27) costs ~0.1 nats.
- **The normalized diagnostic is not calibrated to nats.** Normalized values of 0.05–0.3 correspond
  to 0.001 nats (Ka), 0.009 (IV CL, 24 h spacing), and 0.25 (IV CL, off-profile carry-over gap).
  Consequences:
  - At tolerance 0.01 every Ka subject falls back and pays for block *and* joint, keeping 3 of 20
    calibration cases.
  - At 0.1 it keeps 13, but accepts a 0.049-nat error.
  - No tolerance separates the families. A state sensitivity cannot know how strongly the likelihood
    weights the later records, or how far their residuals sit from zero.
- **Both nats estimates are calibrated.**
  - Below 0.1 nats they fall within ~10% of the actual error, with the right sign.
  - Above that they are conservative: up to 3× high at 0.2–0.3 nats.
  - At 0.01 nats both keep 13 of 20 (worst kept 0.0093) with no false fallbacks.
  - Lookahead-1's sweep equals full-width's at every tolerance.
  - On the Ka subjects both keep every block result. Lookahead adds 10–25% to the block cost (17–20×
    faster than joint at K = 60), while full-width leaves 5.6×.
- **Off-profile, the arrow-direction block search stalls, and converging would not help.** On 12 h
  IV occasions with observations × 0.2–× 5, the arrow step `H_trunc⁻¹F` is not a descent direction
  for `‖F‖`. `H_trunc` omits how each kappa moves the next occasion's records through carry-over, and
  residual-weighted cross terms dominate off-profile. The search used to force-accept ~1e-8 steps for
  100 iterations (~45 ms, ~150× joint). Two changes:
  - **Fail fast.** A gradient-norm search stops with `LineSearchExhausted` below a `2⁻²⁰`
    backtrack. The composed fallback then costs 0.6–0.7 ms, 2–3× joint.
  - **The prior trust region.** Each block step is bounded by one prior standard deviation per
    coordinate, doubling after every step the line search accepts in full. (Decision Gate 1 later
    gave the *screened full-width* path the same bound, for the same reason on the other side: see
    its own note under the guards. That regenerated §5's calibration values within 2e-8 nats and
    changed nothing qualitative.) The estimating equation has
    more than one root on sparse data at large `π`, and an unbounded Jacobian step out of the prior
    mean could land in a far root's basin, converge there, and be *accepted* by both nats checks —
    their estimate is local to whatever root was reached. Bounding the first steps keeps the search on
    the branch that starts at the prior mean; growth keeps the off-profile modes, tens of standard
    deviations out, reachable in a few iterations. It removes the worst of the far roots (a population
    π-profile offset of 17 nats at `π = 0.8` becomes 0.5) and changes no accepted value elsewhere:
    every §2–§5 result regenerates within 3e-9, and the only qualitative change is that the arrow
    direction now stops on its line search at ×0.5 off-profile instead of converging to a value the
    fallback was rejecting anyway.
  - **Search direction `LookaheadJacobian`.** Newton on the estimating equation, `J⁻¹F`, with `J`
    being `F`'s Jacobian from a lookahead-1 pass. It is non-symmetric: row blocks for each group's
    own-occasion terms, columns for every live slot. When segment groups increase it is block lower
    triangular with an eta border, solved by forward substitution and a `q × q` Schur complement;
    otherwise by dense LU. `F`, and so the root and the Laplace value, are unchanged, and it converges
    at every scale tested (8–22 iterations). It needs two globalization rules, each shown necessary
    by removal: damp `J + λI` until `Fᵀs > 0`, and accept a step that lowers either `‖F‖` or the
    NLL. Without them the step from zero at × 0.2 finds a spurious `‖F‖` minimum.
  - **Negative result.** `F` has a root at every scale (confirmed by finite-difference
    Levenberg–Marquardt), but it lies 0.1–14 nats from `joint_laplace`. So these subjects fall back
    either way. The Jacobian direction makes the calibrated check decide, with estimates within 2%
    below 0.3 nats and 5.7 against an actual 7.1 at × 2, rather than non-convergence. On the Ka
    regimen the two directions reach the same mode, and the Jacobian's `q + 2r` pass costs 0.6–1.5×
    the arrow block time. Composed stays 13–27× faster than joint at K = 60.
- **At K = 181 on the #16 cohort** (every-dose Ka, 300 subjects, data as is and resimulated with
  `π = 0.3`; [README §5](README.md#every-dose-ka-on-the-large-scale-cohort-k--181)):
  - **Speed.** `block_elimination` takes 7–12 ms against 0.9–1.4 s for `joint_laplace`. Composed with
    the Jacobian direction keeps the block result on 271 (as is) and 283 (resimulated) of 300 subjects.
    Summed over the population it is 8× and 17× faster than joint, and nearly all of the remaining
    time is fallbacks.
  - **Convergence off the zero start.** On data that are on-profile, the arrow direction still stops
    on its line search for 35 and 50 subjects (mostly monthly-trough Study 2). The Jacobian direction
    converges on 298 and 298.
  - **Accumulated error.** Kept block errors are 0.002–0.003 nats at the median on sparse subjects,
    but 0.007–0.010 on rich ones (p90 0.015–0.023), mostly from the dropped curvature's `logdet`
    added up over informative switches. A 0.01-nat per-subject tolerance therefore rejects 25 and 14
    of the 50 rich subjects.
  - **Calibration holds.** Lookahead-1 estimates have a median relative error of 5% and p90 of 18–19%
    (for `0.002 < |error| < 0.1`), and every misclassification sits within 0.0025 nats of the
    tolerance. Far off, the estimate can undershoot badly (0.60 against a 64-nat spurious root), but
    it still rejects.
  - **Three search defects found and fixed.**
    - The screened fallback backtracked on rounding noise (11 s → 1.5 s), fixed with the roundoff
      slack.
    - The screened block path dropped the Jacobian direction's merit.
    - The either-or merit accepted an exact three-step cycle. A step returning to an accepted
      (`‖F‖`, NLL) pair is now refused. A Fletcher–Leyffer filter and a record-low NLL requirement
      were both rejected, because they break the × 0.2 off-profile convergence.
- **Fix in `block_elimination`.** Per-block damping of an indefinite arrow Hessian took ~1e10 steps
  that the gradient-norm merit accepted. The arrow solve now damps uniformly, exactly like the dense
  damped Cholesky. See README §5.

## Decision Gate 1's four guards

Gate 1's open choices (below) could not be made from the Stage 2 evidence alone, because two of the
three needed a mechanism that did not exist. These four are that mechanism.

### 1. Screening on estimated nats (`ScreeningRule::EstimatedNats`)

At the screening point, with `I_ll` the data-only Fisher information, `(Π⁻¹)_ll` the prior precision,
`H_ll = I_ll + (Π⁻¹)_ll` and `g_l` the gradient, the second-order gain from *freeing* coordinate `l`
rather than pinning it to its conditional prior mean is

`gain_l ≈ ½ g_l² / H_ll + ½ log(H_ll / (Π⁻¹)_ll) = ½ g_l² / H_ll + ½ log(1 + relative_l)`.

The second term depends only on the relative information, so **`RelativeInformation` is exactly the
`logdet` half of this estimate**, and the missing half is a Newton decrement — the same two terms,
in the same roles, as the `CarryOverCheck`. Every composed decision is then on one scale.

`H_ll > 0` always (`Π` is positive definite and `I_ll` is a sum of squares), so the estimate needs no
indefiniteness handling of its own. A `NaN` gain is never pinned. Both diagnostics are computed under
either rule, so one run's report scores both. `subject_budget` additionally pins cheapest-first while
a running total stays within it, bounding what screening can cost a subject however many occasions it
has.

**Why the relative rule breaks and this does not.** `(Π⁻¹)_ll = 1/π²` for a scalar block, so as π
falls the relative rule pins *every* coordinate whatever the data say. This rule asks what each
coordinate is individually worth, which does not run away with π.

### 2. A per-switch carry-over tolerance (`CarryOverTolerance::PerSwitch`)

`max(floor_nats, per_switch_nats · switches)`. The truncation drops carry-over at every occasion
switch and the error accumulates over them, so a subject's block error grows with its switch count;
an absolute tolerance does not, and therefore rejects exactly the richly sampled subjects the
full-width fallback costs most on.

**Negative result: the subject's own contribution is the wrong scale.** Scaling by `|laplace_nll|`
was implemented first and discarded. A per-subject Laplace NLL is near zero and unrelated to how much
that subject's data say — on the #16 cohort at K = 181 the richest subject contributes −0.58 nats and
the sparsest 2.85 — so the floor decides every case and the form does nothing.

### 3. A far-root mode guard (`mode_guard`)

Rejects a converged block result whose mode sits further than a given number of prior standard
deviations from the prior mean, measured per occasion group as `sqrt(κ_gᵀ Π⁻¹ κ_g)` (the full
Mahalanobis norm, by forward substitution on `Π`'s Cholesky factor — not the diagonal).

The estimating equation has more than one root on sparse data at large `π`, and **both nats checks
estimate the error local to whichever root was reached**: at a far root they can report 0.60 nats
against an actual 64. The prior trust region (§5) bounds each block *step*; this bounds the mode the
search settles on, which is the thing the checks cannot judge for themselves. It runs *before* the
estimate, so a rejected subject never pays for the check pass. The distance is reported whether or
not the policy gates on it.

### A defect the π → 0 check found

The screened **full-width fallback** had no prior trust region where the block path did. Screening can
pin every kappa — which is what happens as π → 0 — and the residuals those coordinates would have
absorbed then fall to eta alone. The undamped Newton step from the prior mean can be large enough
that no backtrack of it is even evaluable, and the search stops at iteration 1 having gone nowhere:
**850 nats against `joint_laplace`'s 31** on one subject at π = 0.003, moving the population
objective by +1275. Giving that path the same bound fixed it, and regenerated §5's calibration
values within 2e-8 nats.

It is guarded by the π → 0 continuity check in `verify_iov_variance_components.py`, which is what
found it. No unit-scale fixture reproduces it: the geometry needs the simulated cohort's own eta
draws, and hand-built subjects at this π converge with or without the trust region.

### 4. A population carry-over budget (`population_carry_over_budget`)

A per-subject tolerance admits each subject on its own; the accepted errors then add up over the
cohort, and nothing bounds the total. `evaluate_population_occasion_aware` now sums
`|estimated nats error|` over the kept block results — reported always, as the population-level
counterpart of the per-subject check — and, when a budget is set and exceeded, re-evaluates the
worst-estimated subjects on the full-width carrier, worst first, until the remaining total is within
it.

The re-run set is a deterministic function of the first pass (worst first, ties on subject order), so
the objective stays bitwise identical across thread counts.

## Decision Gate 1 — decided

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
- The fallback test now has a calibrated form. The peak-normalized state sensitivity either
  discards the Ka speed-up or accepts a 0.049-nat error. The lookahead-1 nats estimate keeps every
  Ka block result, rejects every case above its tolerance, and keeps the cost independent of `K`. The
  full-width estimate is equally accurate on these cases, but it pays a `K²` pass. It is the natural
  *reference* check, not the default candidate.
- **Lookahead-1's known blind spot** is carry-over reaching two or more segments ahead, for example
  a half-life several dosing intervals long. Its pass reports that tail (0.006 normalized on Ka, 0.085
  on 12 h IV spacing, where the estimate was still within 2%). Deciding whether and how to gate on
  the tail, or to raise the lookahead adaptively, is a Gate 1 choice.

The K = 181 acceptance measure (README §5) bears on each remaining choice. It picks none of them:

- **Search direction.** The evidence now favours the Jacobian direction on the target scenario itself,
  not only off-profile. The arrow direction fails to converge from the zero start on 12–17% of cohort
  subjects, and each of those pays for the block attempt *and* the full-width fallback. The Jacobian
  direction converges on all but 2 subjects per variant, at ~1.2× the arrow direction's per-subject
  time where both converge.
- **Nats tolerance.** A per-subject absolute tolerance does not scale with `K`. The block error adds up
  over informative switches, so at 0.01 nats about half of the rich subjects fall back. Those are the
  subjects where the full-width path costs most. Summed over kept results, the population objective
  moved by +0.19 nats (as is) and −0.02 (resimulated), against a total of 1104.6. So the choice is
  between a per-subject tolerance scaled by what the subject contributes, and a population-level
  budget. The tolerance also caps what a fit can see: screening alone at relative information 0.01
  moves the population objective by +0.61 and +0.38 nats.
- **Tail handling.** Across the cohort, lookahead-1's tail indicator has median 0.021 and maximum
  0.15. Its estimate differs from the full-width one by at most 0.006 nats. Nothing here argues for
  gating on the tail or raising the lookahead for Ka; a long-half-life design would still be needed
  to test that.
The RQ2–RQ4 evidence (README §6) adds four findings, and still picks nothing:

- **Laplace itself biases the variance components upward, and the bias grows with π.** Against the 3D
  oracle at K = 2 it is +0.05 nats at π = 0.1 and +0.49 at π = 0.45 (8 subjects). It is monotone in π
  over that range, so it moves a profile's minimum less than its size suggests, but it bounds what any
  Laplace-based π̂ can promise — the same limit §4 recorded for the objective itself.
- **The relative screening threshold breaks the π → 0 limit.** Screening compares data information
  with `1/π²`, so as π falls every kappa is pinned and the composed objective rises above the exact
  one (+0.74 nats at π = 0.01 on a 16-dose design where `joint_laplace` is −2.84 from the eta-only
  objective). `joint_laplace` approaches the eta-only objective from below like π², as it must. A
  threshold that is scale-free in the data is not scale-free in π, and Gate 1 has to say what happens
  near the boundary: freeze the threshold in absolute information, floor π, or screen on something
  else.
- **The nats tolerance is part of the far-root guard, and not enough on its own.** At 0.1 nats the
  composed objective keeps block results 7–71 nats wrong at large π. The 0.01 tolerance rejects those
  at 24 subjects, but at 60 it keeps one of its own (+27.6 nats at π = 0.8). A per-subject tolerance
  bounds neither the population error nor *which root* the block search reports, so Gate 1 needs a
  population-level statement as well as a per-subject one.
- **ω–π confounding is a property of where the occasion effect sits.** With κ on a different parameter
  from η the asymptotic correlation is ≤ 0.006; with κ on η's own parameter it is −0.08 (K = 4, rich)
  to −0.14 (K = 4, sparse), weakening to −0.018 by K = 16. Those same designs carry the individually
  indefinite subjects. π's information grows with K while ω's does not.
- **Misspecification follows the same structure.** Dropping the occasion block inflates ω̂ from 0.30 to
  0.377 when κ sat on η's parameter, and leaves it untouched (0.291) when κ sat elsewhere — the
  IIV-only model cannot absorb variability the structure does not let it reach.
- **π is recovered, with a small downward bias that grows with K** on the Ka designs (0.275 ± 0.013 at
  K = 16 against 0.3), and at π_true = 0 the estimate sits on or near the boundary in 8–15 of 20
  replicates with a median LRT of 0, as the 50:50 χ²₀:χ²₁ mixture predicts.

### The choices

**Gate 1 is decided.** `ComposedLatentTreatmentPolicy::production()` is the policy, and
`PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS` the budget that joins it. The evidence for each is in
[README §7](README.md#7-decision-gate-1-the-guards-and-the-chosen-policy); the mechanisms are the
four guards above.

| Choice | Decided | Why, in one line |
|---|---|---|
| Structural trimming | on | Exact, never worse. |
| Screening rule | `EstimatedNats { 1e-3 }` | The relative rule pins everything as π → 0: +9.44 nats at π = 0.01 on 60 subjects, against a 7.55-nat IOV signal. This holds the same design to +0.008, and matches it exactly at π ≥ 0.03. |
| Carry-over check | lookahead-1 | As accurate as full-width on every case measured, at a cost independent of `K`. |
| Carry-over tolerance | `PerSwitch { 1e-4, floor 1e-2 }` | An absolute tolerance rejects the subjects whose error accumulated over the most switches — the rich ones the fallback costs most on. Over the K = 181 cohort it takes the population from 164 s to 57 s (as is) and 110 s to 13 s (resimulated), against joint's 1862 s and 2401 s. |
| Search direction | `LookaheadJacobian` | Converges on 298 of 300 cohort subjects; the arrow direction stalls on 35–50 and each pays twice. |
| Mode guard | 3 prior sd | A far root 4.17 sd out survived every nats tolerance (+27.6 nats). 6 misses it, 4 leaves +7.8, 3 leaves +0.20. |
| Population budget | 0.1 nats | Bounds accumulated *estimated* error, which a per-subject rule cannot: +0.138 → +0.041 nats for 7 re-runs at π = 0.57. |
| Tail gating | none | Lookahead-1's tail indicator maxes at 0.15 across the cohort and moves the estimate by ≤ 0.006 nats. Revisit on a long-half-life design. |

Three findings shaped the choices more than the sweeps did:

- **The two guards are complementary, and neither substitutes for the other.** The population budget
  does *not* catch a far root: the far root's own estimate is small by construction, so at π = 0.8 the
  budget moved +27.58 nats to +27.53. The mode guard does not bound accumulated error either — it
  fires on nothing at π ≤ 0.57, where the budget does its work. Together they beat either alone at
  every π measured (+0.107, +0.041, +0.131).
- **The mode guard never drops a subject.** It sends it to the exact carrier, so a tight limit costs
  time, not correctness. That is what makes 3 prior standard deviations acceptable when a genuinely
  distant mode is possible: those subjects are evaluated exactly, just more slowly.
- **A subject's contribution to the population objective is the wrong scale for its tolerance.** See
  the negative result under the per-switch tolerance above.

### What Gate 1 did not settle

- `linearized_kappa`'s speed. It stays in issue #52: a first-order-only pass would remove its
  full-width second-order cost, and only then is FOCE a candidate for anything.
- Whether the lookahead should rise adaptively on a design whose carry-over reaches two or more
  segments ahead. Nothing measured so far asks for it.
- Every value above is a *default*, not a bound: the policy is still explicit at every call site.
