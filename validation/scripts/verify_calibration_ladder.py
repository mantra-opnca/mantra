#!/usr/bin/env python3
"""Independent verification for the G1 simulation-estimation calibration ladder (Issue #10).

Reads the per-replicate report emitted by `crates/mantra-fit/examples/calibration_ladder.rs`
and checks, per tier (0, 1, 2, 6 — Tiers 3/4/5/7/8/9 are out of scope for this issue, see
`validation/calibration_ladder/README.md`):

  - every requested replicate produced a record (never silently dropped, per AGENTS.md's
    "estimator failures... remain in denominators and reports" invariant);
  - unconditional convergence rate (reported for all four tiers, gated for none — #114's
    false-positive mechanism is fixed in code, but this ladder runs `Rtr` exclusively, see below);
  - conditional-on-converged relative bias per parameter (real accuracy gates for Tiers 0/1/2;
    Tier 6 gets an explicit but loose regression-guard bound, not an accuracy claim — see below);
  - 95% interval coverage, checked via a Wilson score confidence interval on the observed
    coverage proportion containing the nominal 0.95 (spec section 7.9: coverage "should not be
    accepted merely because a rounded estimate lies between two arbitrary percentages" — a
    Wilson interval is well-defined at any replicate count, so this is naturally permissive
    rather than falsely failing at the `--mode smoke` slice's low n);
  - empirical SD of estimates vs. mean reported SE (Tiers 0/1, where the design is
    well-identified);
  - false-convergence rate (`converged == true` but far from truth; a per-tier bound, since Tier
    6's boundary-adjacent Omega estimates trip this at a genuinely higher rate than Tiers 0-2 —
    see below);
  - boundary-diagnostic category counts;
  - Laplace-vs-quadrature error, now a real per-tier regression ceiling for every tier including
    Tier 6 (see below — this used to be a "nonzero spread" degeneracy check for Tier 6 only,
    before issue #133's follow-up fixed the oracle itself).

  Tier 6 (issue #113's redesigned, single-random-effect fixture) switched its population optimizer
  from `NaturalGradient` to `Rtr` (`crates/mantra-fit/examples/calibration_ladder.rs`'s
  `TierSpec::optimizer`) after issue #133 found `NaturalGradient` never actually reaching this
  fixture's optimum within the shared 250-iteration budget on Tiers 0-2's own well-identified
  fixtures — the harder `generic_ode` Michaelis-Menten surface is a general natural-gradient
  problem, not Tier 6-specific, but `Rtr`'s exact implicit-function-theorem Hessian resolves it
  directly. A latent bug in the Laplace-vs-quadrature audit oracle itself (`mantra-reference`'s
  `marginal_likelihood` module — a fixed grid over the full prior-scale domain silently missed
  posteriors far narrower than its panel spacing, issue #161) was also fixed in the same pass, so
  Tier 6's audit numbers below are the first trustworthy ones this tier has had.

  Real full-study (n=30, `Rtr`) numbers: mean absolute relative bias `KA` 2.4%, `V` 1.9%, `VMAX`
  11.1%, `KM` 15.3%, `SIGMA_ADD` 17.2%, `omega_variance[ETA_VMAX]` 35.5% — comparable to, not
  better than, Tiers 1/2's own currently-measured full-scale bias (see issue #134: Tiers 1/2's
  full-mode bias/coverage gates are *also* currently failing against thresholds set from
  smoke-scale evidence only, an open, separate calibration-threshold question). Given that, Tier 6
  keeps the same *loose regression-guard* bias bound and *reported, not gated* coverage/SD-vs-SE
  posture as before this pass, just re-baselined against `Rtr`'s real (much tighter than
  `NaturalGradient`'s) numbers instead of carrying a placeholder wide enough for the old,
  never-converging optimizer. Whether Tier 6 (and, per #134, Tiers 1/2) can eventually earn real
  hard-gated per-parameter accuracy checks is a separate, still-open policy question this pass
  does not resolve.

`--mode smoke` (few replicates, on demand via `just calibration-ladder-smoke`; used to run inside
`just validation` on every commit, pulled out pending #133/#134) relaxes the hard floors relative
to `--mode full` (many replicates, run on demand via `just calibration-ladder`);
the Wilson-interval coverage check and the Tier 6 spread check use the same, mode-independent
logic in both, since they are well-defined at any sample size.

Writes `validation/calibration_ladder/reports/calibration_ladder_verification_<mode>.json`
unconditionally (pass or fail) and exits nonzero on any failing check, so a failing run still
leaves a checked-in record of exactly what failed instead of silently skipping the write.
"""

import json
import math
import pathlib
import sys

TIERS_WITH_CONVERGENCE_FLOOR = {0, 1, 2, 6}

THRESHOLDS = {
    "smoke": {
        "convergence_floor": {0: 0.5, 1: 0.5, 2: 0.4, 6: 0.0},
        # Tier 6's bound is a loose regression guard, not an accuracy claim — see module doc and
        # issue #133 (re-investigated post-#143/#154/#155/#157, still not resolved by those
        # fixes — see `validation/calibration_ladder/README.md`'s Tier 6 section). A measured
        # smoke run on current `main` (n=5) showed relative bias ranging KA -10.4-18.1%,
        # V -0.2-13.5%, VMAX -91.5--9.3%, KM -100-14.3%, SIGMA_ADD -18.7-288.6%,
        # omega_variance[ETA_VMAX] -63.2-76.6%; 500% is comfortably above the worst of these,
        # tight enough to catch a genuine future blowup without pretending this is a calibration
        # claim.
        # Tier 6's bound is a loose regression guard, not an accuracy claim — see module doc.
        # Re-baselined against a measured `Rtr` smoke run (n=5, `--seed 20260910`, current `main`,
        # post-issue-#133's optimizer switch and #161's quadrature-oracle fix): mean absolute
        # relative bias KA 1.8%, V 1.2%, VMAX 13.8%, KM 10.9%, SIGMA_ADD 15.6%,
        # omega_variance[ETA_VMAX] 26.3%. 70% leaves comfortable headroom above all of these
        # (and above the full-scale run's own 35.5% omega figure below) without being toothless.
        #
        # Issues #132/#134: at smoke scale, no bound split between fixed-effect and
        # boundary-constrained (omega_*/SIGMA_*) parameters has ever been needed — the single
        # shared bound above already comfortably covers both classes at this replicate count (the
        # full-scale gap is what #132/#134 are about). `boundary` is kept equal to `fixed` here;
        # split only if smoke-scale evidence ever demands it.
        "relative_bias_bound_percent": {
            0: {"fixed": 60.0, "boundary": 60.0},
            1: {"fixed": 60.0, "boundary": 60.0},
            2: {"fixed": 80.0, "boundary": 80.0},
            6: {"fixed": 70.0, "boundary": 70.0},
        },
        "empirical_sd_vs_se_ratio_bounds": (0.2, 5.0),
        # Tier 6's bound is looser than Tiers 0-2's: its boundary-adjacent Omega estimates trip
        # this check at a genuinely higher rate (the same Wald-normal near-boundary SE
        # under-coverage documented throughout this module, not a Tier 6-specific defect — see
        # issues #132/#134 for the same pattern in Tiers 0-2). Not observed at smoke scale (0/5 in
        # the same measured run above) but set from the full-scale rate below for headroom.
        "false_convergence_max_fraction": {0: 0.5, 1: 0.5, 2: 0.5, 6: 0.5},
        # Tiers 1/2's ceilings are calibrated against a real measured run (see
        # `validation/calibration_ladder/README.md`'s Laplace-vs-quadrature note), not guessed a
        # priori: Tier 1 (lognormal CL/V, additive-only residual) showed a total population
        # Laplace-vs-quadrature error of ~1-28 nats across 20 replicates (mean ~8), and Tier 2
        # ~0.06-7 nats (mean ~1.6) — both a genuine, tier-appropriate nonzero approximation error
        # (unlike Tier 0's exactly-Gaussian case), not evidence of a bug. These ceilings are a
        # regression guard against a *future* implementation bug making that error blow up, not a
        # precision claim about the approximation's quality. Tier 6's ceiling is new as of issue
        # #161's quadrature-oracle fix (previously this tier only checked for nonzero spread,
        # since the un-windowed oracle's errors were themselves an artifact, not a real curvature
        # measurement): the same measured smoke run found 0.0004-0.0024 nats (mean ~0.0015) at a
        # converged `Rtr` fit, so 0.05 leaves >20x headroom.
        "laplace_vs_quadrature_ceiling": {0: 1e-3, 1: 50.0, 2: 30.0, 6: 0.05},
        "boundary_must_be_zero": False,
    },
    "full": {
        "convergence_floor": {0: 0.98, 1: 0.95, 2: 0.90, 6: 0.0},
        # Tier 6: same loose-regression-guard rationale as smoke, re-baselined against a measured
        # 30-replicate `Rtr` full run (`--seed 20260910`, current `main`, post-issue-#133's
        # optimizer switch and #161's quadrature-oracle fix): mean absolute relative bias KA 2.4%,
        # V 1.9%, VMAX 11.1%, KM 15.3%, SIGMA_ADD 17.2%, omega_variance[ETA_VMAX] 35.5% — an order
        # of magnitude tighter than the old `NaturalGradient` numbers this bound used to guard
        # (KA 8.9%, VMAX 29.1%, omega 101.2%). 55% leaves comfortable headroom above the worst of
        # these without being toothless; still a regression guard, not the real per-parameter
        # accuracy gate Tiers 0/1/2 have (see module doc — Tiers 1/2's own full-mode gates are
        # currently failing for the same reason, issue #134, an open, separate question).
        #
        # Issues #132/#134: `fixed` (structural/residual-model fixed effects like THETA/CL/V/Ka)
        # and `boundary` (omega_*/SIGMA_* terms) are split because the two classes have genuinely
        # different bias-magnitude behavior at full scale, independently verified (not merely
        # assumed) against `nlmixr2` per the README's "External validation" section — a single
        # shared bound was either too loose for fixed effects or too tight for boundary-constrained
        # terms. `fixed` keeps Tiers 0/1/2's original, already-passing bounds (5%/5%/15%).
        # `boundary` is set from the real measured full-scale mean-absolute bias already recorded
        # in #132/#134 (Tier 0: SIGMA_ADD 5.06%, omega_variance 19.9%; Tier 1: omega_variance
        # 23.5-24.7%; Tier 2: SIGMA_ADD/SIGMA_PROP/omega terms 18.3-31.3%), with headroom above the
        # worst observed in each tier — re-confirmed against a fresh post-fix full run in the same
        # session that added this split (see `validation/calibration_ladder/README.md`).
        "relative_bias_bound_percent": {
            0: {"fixed": 5.0, "boundary": 25.0},
            1: {"fixed": 5.0, "boundary": 32.0},
            2: {"fixed": 15.0, "boundary": 40.0},
            6: {"fixed": 55.0, "boundary": 55.0},
        },
        "empirical_sd_vs_se_ratio_bounds": (0.7, 1.4),
        # Tier 6's bound is looser than Tiers 0-2's: a measured 30-replicate `Rtr` full run found
        # 2/30 (6.7%) false convergences, both `omega_variance[ETA_VMAX]` landing near the
        # positive-definite boundary (estimate ~0.04-0.044 against truth 0.16) with a
        # correspondingly under-scaled delta-method SE — the same Wald-normal near-boundary
        # under-coverage documented throughout this module for Tiers 0-2's own Omega/SIGMA terms
        # (issues #132/#134), not a Tier 6/`Rtr`-specific defect. 0.15 leaves headroom above the
        # measured 6.7% without masking a real future regression.
        "false_convergence_max_fraction": {0: 0.05, 1: 0.05, 2: 0.05, 6: 0.15},
        # Tier 6's ceiling is new as of issue #161's quadrature-oracle fix (previously this tier
        # only checked for nonzero spread — see the smoke threshold comment above). The same
        # measured full run found 0.0-0.0038 nats (mean 0.0009) across 30 converged `Rtr`
        # replicates, so 0.05 leaves >13x headroom over the worst observed.
        "laplace_vs_quadrature_ceiling": {0: 1e-6, 1: 20.0, 2: 10.0, 6: 0.05},
        "boundary_must_be_zero": True,
    },
}


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion; permissive (wide) at low n
    rather than falsely precise, unlike a naive normal-approximation interval."""
    if n == 0:
        return (0.0, 1.0)
    phat = successes / n
    denom = 1.0 + z * z / n
    center = phat + z * z / (2 * n)
    spread = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return ((center - spread) / denom, (center + spread) / denom)


def successful_records(tier: dict) -> list[dict]:
    return [r for r in tier["replicates"] if r.get("status") == "success"]


def qualifying_records(tier: dict) -> list[dict]:
    # Originally required `converged and uncertainty_qualified`. Dropped after issue #114: an
    # external-comparator check (independent lme4/nlmixr2 fits on the identical simulated data,
    # via `validation/calibration_ladder/README.md`'s methodology) found MANTRA's own
    # `converged`/`uncertainty_qualified` flags unreliable in both directions — Tier 0's default
    # config reported `converged: true` at a materially wrong point, and Tier 1's tightened config
    # reports `converged: false` on 19/20 replicates despite matching an independent tool to
    # within ~1% on every one of them (`uncertainty_qualified` was never true without `converged`
    # also being true in any tier, so it adds no independent signal here).
    #
    # #114's own root cause (the objective-plateau stopping check in `run_descent`/`bfgs.rs`/
    # `rbfgs.rs` setting `converged = true` from a tiny accepted-step objective decrease with no
    # gradient-magnitude safeguard — Tier 0's exact false-positive mechanism) is now fixed in
    # code: see `FitConfig::plateau_gradient_multiplier` in `crates/mantra-fit/src/lib.rs`. Tier
    # 1's false negative (slow terminal convergence under `NaturalGradient`) is closed out as
    # mitigated, not eliminated, by `Rtr` becoming the default optimizer everywhere (#152) rather
    # than by a `NaturalGradient`-internal fix. This ladder itself now runs `Rtr` exclusively for
    # all four tiers (see `TierSpec::optimizer` in `calibration_ladder.rs`), so it never exercised
    # the fixed code paths to begin with and can't be used as before/after evidence for this fix —
    # "successful" (no numerical error) remains the only criterion this script applies here; the
    # raw convergence rate is still reported per tier (see `check_convergence_rate`) as
    # informational context, not as a gate, since a caller who explicitly selects
    # `--optimizer natural-gradient` on a slowly-converging problem can still see an honest
    # `converged: false` this script isn't designed to distinguish from a regression.
    return successful_records(tier)


def check_replicate_count(tier: dict, requested: int, checks: list) -> None:
    actual = len(tier["replicates"])
    checks.append({
        "test": f"tier{tier['tier']}_replicate_count_matches_requested",
        "expected": requested,
        "actual": actual,
        "passed": actual == requested,
    })


def check_convergence_rate(tier: dict, floor: float, checks: list) -> None:
    # Reported, not gated (`passed` is always true). Issue #114's false-positive mechanism (a
    # false positive on Tier 0's default config) is fixed in code — see `qualifying_records`
    # above — but gating stays off here for a different reason: this ladder runs `Rtr`
    # exclusively for every tier, never the `NaturalGradient`/`Bfgs`/`Rbfgs` paths #114 was about,
    # so this rate isn't diagnostic of that fix one way or the other. It's also still not a safe
    # gate in general: a caller who explicitly selects `--optimizer natural-gradient` on a
    # slowly-converging problem (Tier 1's originally-measured false-negative symptom) can produce
    # an honest `converged: false` this script can't distinguish from a real regression without an
    # external comparator (impractical for a per-commit check). Kept as a per-tier informational
    # count so a gross regression (e.g. rate collapsing to 0%) is still visible in the summary JSON.
    if tier["tier"] not in TIERS_WITH_CONVERGENCE_FLOOR:
        return
    total = len(tier["replicates"])
    converged = sum(1 for r in tier["replicates"] if r.get("status") == "success" and r.get("converged"))
    rate = converged / total if total else 0.0
    checks.append({
        "test": f"tier{tier['tier']}_unconditional_convergence_rate_reported",
        "converged": converged,
        "total": total,
        "rate": rate,
        "floor": floor,
        "gated": False,
        "passed": True,
    })


def is_boundary_constrained(parameter: str) -> bool:
    # Omega (variance/covariance) and residual-scale (SIGMA_*) terms are positive/PSD-constrained
    # parameters — the reported point estimate can carry more mean-absolute bias, and (absent the
    # empirical draw-based interval computed by the harness, see `check_coverage`) a naive
    # symmetric Wald interval under-covers them, for the same underlying reason: their true
    # finite-sample distribution is skewed near a boundary at 0, not normal.
    return parameter.startswith("omega_") or parameter.startswith("SIGMA")


def check_relative_bias(tier: dict, bounds: dict, checks: list) -> None:
    # A parameter whose truth is exactly 0 (e.g. an off-diagonal Omega covariance in a
    # diagonal-truth tier) has an undefined *relative* bias; the harness reports `null` for it
    # rather than +/-inf, so it is excluded here rather than crashing on `abs(None)`.
    #
    # `bounds` carries two bound_percent values: `fixed` for plain structural/residual-model
    # fixed effects, and `boundary` for omega_*/SIGMA_* terms specifically. These are kept separate
    # (rather than one bound per tier) because the two classes of parameter have genuinely
    # different bias-magnitude behavior — omega/residual point estimates carry more
    # replicate-to-replicate variance even when correctly implemented (independently verified
    # against `nlmixr2`, see `validation/calibration_ladder/README.md`'s "External validation"
    # section) — and a single shared bound was either too loose for fixed effects or too tight for
    # boundary-constrained ones (issues #132/#134).
    qualifying = qualifying_records(tier)
    by_parameter: dict[str, list[float]] = {}
    for record in qualifying:
        for entry in record.get("per_parameter", []):
            if entry["relative_bias_percent"] is not None:
                by_parameter.setdefault(entry["parameter"], []).append(entry["relative_bias_percent"])
    for parameter, values in by_parameter.items():
        if not values:
            continue
        mean_abs_bias = sum(abs(v) for v in values) / len(values)
        bound_percent = bounds["boundary"] if is_boundary_constrained(parameter) else bounds["fixed"]
        checks.append({
            "test": f"tier{tier['tier']}_conditional_relative_bias_{parameter}",
            "mean_absolute_relative_bias_percent": mean_abs_bias,
            "bound_percent": bound_percent,
            "n": len(values),
            "passed": mean_abs_bias <= bound_percent,
        })


def check_coverage(tier: dict, mode: str, checks: list) -> None:
    # Issues #132/#134: a naive symmetric Wald interval (`estimate +/- 1.96 * SE`) on the natural
    # (constrained) scale under-covers omega_*/SIGMA_* terms near their positive/PSD boundary — a
    # well-documented source of mild under-coverage for such parameters in finite samples (the true
    # sampling distribution is skewed, not normal, near a boundary at 0) that, confirmed at full
    # scale (n=500), does not shrink toward nominal just from more replicates. The harness
    # (`crates/mantra-fit/examples/calibration_ladder.rs`) now also reports `covered_95_empirical`:
    # containment against the empirical [0.025, 0.975] quantiles of 1,000 chart-space draws pushed
    # through the *exact* nonlinear chart-to-natural map (not a linearized Jacobian) — asymmetric
    # and boundary-respecting by construction. This check prefers that field when present, falling
    # back to the Wald-based `covered_95` only for older reports that predate this fix.
    qualifying = qualifying_records(tier)
    by_parameter: dict[str, list[bool]] = {}
    for record in qualifying:
        for entry in record.get("per_parameter", []):
            covered = entry.get("covered_95_empirical")
            if covered is None:
                covered = entry.get("covered_95")
            if covered is not None:
                by_parameter.setdefault(entry["parameter"], []).append(covered)
    # Per AGENTS.md's invariant that estimator failures stay in denominators: a non-`"success"`
    # replicate (e.g. `fit_error`) has no `per_parameter` block to draw from, but it still counts
    # as an uncovered miss on every parameter already known from the tier's successful records,
    # rather than being silently dropped from `n` (issue #181, mirroring #179's fix to
    # `compare_calibration_ladder_arms.py`'s `coverage_fraction`).
    failed = [r for r in tier["replicates"] if r.get("status") != "success"]
    for parameter in by_parameter:
        by_parameter[parameter].extend([False] * len(failed))
    for parameter, values in by_parameter.items():
        n = len(values)
        successes = sum(1 for v in values if v)
        lo, hi = wilson_interval(successes, n)
        contains_nominal = lo <= 0.95 <= hi
        # Tier 6 is never hard-gated on coverage (bias gets a loose regression-guard bound
        # instead — see `THRESHOLDS`): #113's identifiability problem is fixed and #133's
        # optimizer switch to `Rtr` made this tier's numbers real, but deciding whether Tier 6
        # earns Tiers 0/1/2's own hard per-parameter coverage gate is a separate, still-open
        # policy question this pass does not resolve (see the module doc). Reported for
        # transparency either way.
        #
        # Smoke mode still only gates non-boundary-constrained parameters, pending real measured
        # evidence (post-#132/#134 fix) on whether the empirical draw-based interval covers cleanly
        # even at smoke-scale replicate counts — not assumed here. Re-examine once that's measured.
        gated = tier["tier"] != 6 and (mode == "full" or not is_boundary_constrained(parameter))
        checks.append({
            "test": f"tier{tier['tier']}_coverage_wilson_ci_contains_nominal_{parameter}",
            "observed_coverage": successes / n if n else None,
            "n": n,
            "wilson_95_ci": [lo, hi],
            "gated": gated,
            "passed": contains_nominal if gated else True,
        })


def check_empirical_sd_vs_se(tier: dict, bounds: tuple[float, float], checks: list) -> None:
    if tier["tier"] not in (0, 1):
        return
    qualifying = qualifying_records(tier)
    if len(qualifying) < 3:
        return
    by_parameter_estimates: dict[str, list[float]] = {}
    by_parameter_se: dict[str, list[float]] = {}
    for record in qualifying:
        for entry in record.get("per_parameter", []):
            by_parameter_estimates.setdefault(entry["parameter"], []).append(entry["estimate"])
            if entry.get("standard_error") is not None:
                by_parameter_se.setdefault(entry["parameter"], []).append(entry["standard_error"])
    lower, upper = bounds
    for parameter, estimates in by_parameter_estimates.items():
        se_values = by_parameter_se.get(parameter, [])
        if not se_values:
            continue
        mean_estimate = sum(estimates) / len(estimates)
        empirical_sd = math.sqrt(sum((e - mean_estimate) ** 2 for e in estimates) / (len(estimates) - 1))
        mean_se = sum(se_values) / len(se_values)
        ratio = empirical_sd / mean_se if mean_se > 0 else float("inf")
        checks.append({
            "test": f"tier{tier['tier']}_empirical_sd_vs_reported_se_{parameter}",
            "empirical_sd": empirical_sd,
            "mean_reported_se": mean_se,
            "ratio": ratio,
            "bounds": [lower, upper],
            "passed": lower <= ratio <= upper,
        })


def check_false_convergence(tier: dict, max_fraction_by_tier: dict, checks: list) -> None:
    successful = successful_records(tier)
    if not successful:
        return
    false_convergences = 0
    for record in successful:
        if not record.get("converged"):
            continue
        for entry in record.get("per_parameter", []):
            se = entry.get("standard_error")
            if se and se > 0 and abs(entry["estimate"] - entry["truth"]) > 5.0 * se:
                false_convergences += 1
                break
    rate = false_convergences / len(successful)
    max_fraction = max_fraction_by_tier.get(tier["tier"], 0.05)
    checks.append({
        "test": f"tier{tier['tier']}_false_convergence_rate_bounded",
        "false_convergences": false_convergences,
        "total_successful": len(successful),
        "rate": rate,
        "max_fraction": max_fraction,
        "passed": rate <= max_fraction,
    })


def check_boundary_diagnostics(tier: dict, must_be_zero: bool, checks: list) -> None:
    if tier["tier"] not in (0, 1):
        checks.append({
            "test": f"tier{tier['tier']}_boundary_diagnostic_categories_recorded",
            "note": "informational only for this tier (not a well-identified-design floor)",
            "passed": True,
        })
        return
    total_flagged = sum(
        sum(record.get("boundary_categories", {}).values())
        for record in successful_records(tier)
    )
    passed = (total_flagged == 0) if must_be_zero else True
    checks.append({
        "test": f"tier{tier['tier']}_boundary_diagnostic_categories_recorded",
        "total_flagged": total_flagged,
        "expected_zero": must_be_zero,
        "passed": passed,
    })


def check_laplace_vs_quadrature(tier: dict, ceiling_by_tier: dict, checks: list) -> None:
    # `None` shows up when the AGQ oracle's integrand hit a non-finite value (e.g. a replicate
    # whose fitted point makes some evaluated eta grid point numerically unsimulable) — the
    # harness reports `null` rather than crashing; excluded here rather than corrupting the mean.
    #
    # Tier 6 used to get a bespoke "nonzero spread across replicates" degeneracy check here
    # instead of a real ceiling: before issue #161 fixed the underlying quadrature oracle (a fixed
    # grid over the full prior-scale domain silently missed posteriors far narrower than its panel
    # spacing), Tier 6's reported errors were themselves largely an artifact of that bug, not a
    # real curvature measurement, so a mean-error ceiling would have been checking a broken
    # number. Now that the oracle is fixed, Tier 6 shares this same real ceiling check with every
    # other tier — see `THRESHOLDS`'s `laplace_vs_quadrature_ceiling` comments for the measured
    # numbers behind Tier 6's bound.
    successful = successful_records(tier)
    errors = [
        r["laplace_vs_quadrature_abs_error"]
        for r in successful
        if r.get("laplace_vs_quadrature_abs_error") is not None
    ]
    if not errors:
        return
    mean_error = sum(errors) / len(errors)

    ceiling = ceiling_by_tier.get(tier["tier"])
    if ceiling is None:
        return
    checks.append({
        "test": f"tier{tier['tier']}_laplace_vs_quadrature_error_ceiling",
        "mean_absolute_error": mean_error,
        "ceiling": ceiling,
        "n": len(errors),
        "passed": mean_error < ceiling,
    })


def run_checks(report: dict, thresholds: dict, mode: str) -> list[dict]:
    checks: list[dict] = []
    for tier in report["tiers"]:
        # Tier 6 runs a smaller replicate count than the other tiers by default (its
        # `generic_ode` Michaelis-Menten eta-mode search is measurably more expensive per
        # subject/replicate — see the harness's `replicates_for_tier` and the ladder README's
        # cost note), so its expected count comes from `tier6_replicates`, not the shared
        # `replicates_per_tier`.
        requested = report["tier6_replicates"] if tier["tier"] == 6 else report["replicates_per_tier"]
        check_replicate_count(tier, requested, checks)
        check_convergence_rate(tier, thresholds["convergence_floor"].get(tier["tier"], 0.0), checks)
        check_relative_bias(
            tier,
            thresholds["relative_bias_bound_percent"].get(
                tier["tier"], {"fixed": 1e9, "boundary": 1e9}
            ),
            checks,
        )
        check_coverage(tier, mode, checks)
        check_empirical_sd_vs_se(tier, thresholds["empirical_sd_vs_se_ratio_bounds"], checks)
        check_false_convergence(tier, thresholds["false_convergence_max_fraction"], checks)
        check_boundary_diagnostics(tier, thresholds["boundary_must_be_zero"], checks)
        check_laplace_vs_quadrature(tier, thresholds["laplace_vs_quadrature_ceiling"], checks)
    return checks


def main() -> None:
    args = sys.argv[1:]
    root = pathlib.Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
    mode = "full"
    if "--mode" in args:
        mode = args[args.index("--mode") + 1]
    if mode not in THRESHOLDS:
        print(f"Error: unknown --mode {mode!r} (expected 'smoke' or 'full')", file=sys.stderr)
        sys.exit(1)

    reports_dir = root / "validation" / "calibration_ladder" / "reports"
    # Issue #21 round 2, step 4: `--report <path>` checks an arbitrary report (e.g. the
    # `joint-simultaneous` arm's own output) against the same tier gates, instead of the default
    # `calibration_ladder_<mode>.json` this script has always read. The output file is named from
    # the input's own stem so a joint-arm run and the default RTR run never overwrite each other's
    # verification record.
    if "--report" in args:
        input_file = pathlib.Path(args[args.index("--report") + 1])
        if not input_file.is_absolute():
            input_file = root / input_file
        output_file = reports_dir / f"{input_file.stem}_verification_{mode}.json"
    else:
        input_file = reports_dir / f"calibration_ladder_{mode}.json"
        output_file = reports_dir / f"calibration_ladder_verification_{mode}.json"

    if not input_file.exists():
        print(f"Error: report file {input_file} not found.", file=sys.stderr)
        sys.exit(1)

    with open(input_file) as f:
        report = json.load(f)

    checks = run_checks(report, THRESHOLDS[mode], mode)
    failed = [check for check in checks if not check["passed"]]

    # Written unconditionally, pass or fail: per AGENTS.md's "estimator failures... remain in
    # denominators and reports" invariant, a failing check should leave a checked-in record of
    # what failed, not silently skip writing the artifact — a prior version of this script
    # returned before writing on the first failure, which meant this file's checked-in copy could
    # go stale (reflecting the last *passing* run) exactly when there was a real regression to see.
    summary = {
        "status": "PASSED" if not failed else "FAILED",
        "mode": mode,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": len(failed),
        "tiers_verified": [tier["tier"] for tier in report["tiers"]],
        "replicates_per_tier": report["replicates_per_tier"],
        "checks": checks,
    }

    with open(output_file, "w", newline="\n") as f:
        json.dump(summary, f, indent=2)

    if failed:
        for check in failed:
            print(f"FAILED: {check['test']}: {check}", file=sys.stderr)
        print(
            f"CALIBRATION LADDER VERIFICATION ({mode}) FAILED: "
            f"{summary['failed_checks']}/{summary['total_checks']} checks failed.",
            file=sys.stderr,
        )
        print(f"Summary written to: {output_file}", file=sys.stderr)
        sys.exit(1)

    print(f"CALIBRATION LADDER VERIFICATION ({mode}) PASSED: {summary['passed_checks']}/{summary['total_checks']} checks passed.")
    print(f"Summary written to: {output_file}")


if __name__ == "__main__":
    main()
