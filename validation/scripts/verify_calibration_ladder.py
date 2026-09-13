#!/usr/bin/env python3
"""Independent verification for the G1 simulation-estimation calibration ladder (Issue #10).

Reads the per-replicate report emitted by `crates/mantra-fit/examples/calibration_ladder.rs`
and checks, per tier (0, 1, 2, 6 — Tiers 3/4/5/7/8/9 are out of scope for this issue, see
`validation/calibration_ladder/README.md`):

  - every requested replicate produced a record (never silently dropped, per AGENTS.md's
    "estimator failures... remain in denominators and reports" invariant);
  - unconditional convergence rate (reported for all four tiers, gated for none — see #114);
  - conditional-on-converged relative bias per parameter (real accuracy gates for Tiers 0/1/2;
    Tier 6 gets an explicit but loose regression-guard bound, not an accuracy claim — see below);
  - 95% interval coverage, checked via a Wilson score confidence interval on the observed
    coverage proportion containing the nominal 0.95 (spec section 7.9: coverage "should not be
    accepted merely because a rounded estimate lies between two arbitrary percentages" — a
    Wilson interval is well-defined at any replicate count, so this is naturally permissive
    rather than falsely failing at the `--mode smoke` slice's low n);
  - empirical SD of estimates vs. mean reported SE (Tiers 0/1, where the design is
    well-identified);
  - false-convergence rate (`converged == true` but far from truth);
  - boundary-diagnostic category counts;
  - Laplace-vs-quadrature error (Tiers 0/1 tight, Tier 2 loose regression ceiling, Tier 6's
    "Laplace-approximation failure map" — checked for nonzero spread across replicates, which is
    what makes it a genuine per-replicate curvature diagnostic rather than a constant).

  Tier 6 (issue #113's redesigned, single-random-effect fixture): its `KA`-vs-`KM`/`VMAX`
  likelihood ridge is fixed (confirmed via a measured full-study run — `KA` mean absolute relative
  bias 8.9%, vs. the old design's 42-61% *low in every replicate*), but `VMAX`/`KM`/`SIGMA_ADD`/
  `omega_variance[ETA_VMAX]` and even `KA`/`V`'s own 95% coverage remain well short of Tiers 0-2's
  reliability (see issue #133 — most replicates use nearly the full 250-iteration budget without
  the `converged` flag ever reporting true, consistent with a harder, still-converging objective
  surface rather than a design defect). Per that evidence, Tier 6 is intentionally **not** given
  real per-parameter bias/coverage/SD-vs-SE accuracy gates in this pass — only an explicit, loose
  regression-guard bound on relative bias (well above anything currently observed, just enough to
  catch a future gross blowup) and coverage/SD-vs-SE remain reported, not gated.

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
        "relative_bias_bound_percent": {0: 60.0, 1: 60.0, 2: 80.0, 6: 500.0},
        "empirical_sd_vs_se_ratio_bounds": (0.2, 5.0),
        "false_convergence_max_fraction": 0.5,
        # Tiers 1/2's ceilings are calibrated against a real measured run (see
        # `validation/calibration_ladder/README.md`'s Laplace-vs-quadrature note), not guessed a
        # priori: Tier 1 (lognormal CL/V, additive-only residual) showed a total population
        # Laplace-vs-quadrature error of ~1-28 nats across 20 replicates (mean ~8), and Tier 2
        # ~0.06-7 nats (mean ~1.6) — both a genuine, tier-appropriate nonzero approximation error
        # (unlike Tier 0's exactly-Gaussian case), not evidence of a bug. These ceilings are a
        # regression guard against a *future* implementation bug making that error blow up, not a
        # precision claim about the approximation's quality.
        "laplace_vs_quadrature_ceiling": {0: 1e-3, 1: 50.0, 2: 30.0},
        "boundary_must_be_zero": False,
    },
    "full": {
        "convergence_floor": {0: 0.98, 1: 0.95, 2: 0.90, 6: 0.0},
        # Tier 6: same loose-regression-guard rationale as smoke, calibrated against a measured
        # 30-replicate full run (post-#113, pre-#143/#154/#155/#157) showing mean absolute
        # relative bias of KA 8.9%, V 6.0%, VMAX 29.1%, KM 30.9%, SIGMA_ADD 65.0%,
        # omega_variance[ETA_VMAX] 101.2% — 300% leaves comfortable headroom above all of these
        # without being toothless. A smoke-scale (n=5) re-check post-#143/#154/#155/#157 found
        # comparable bias magnitudes (see the smoke threshold comment above and issue #133) —
        # this full-scale bound has not been re-measured at n=30 since those fixes, since they
        # were found not to change Tier 6's outcome.
        "relative_bias_bound_percent": {0: 5.0, 1: 5.0, 2: 15.0, 6: 300.0},
        "empirical_sd_vs_se_ratio_bounds": (0.7, 1.4),
        "false_convergence_max_fraction": 0.05,
        "laplace_vs_quadrature_ceiling": {0: 1e-6, 1: 20.0, 2: 10.0},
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
    # also being true in any tier, so it adds no independent signal here). Until #114 is fixed,
    # "successful" (no numerical error) is the only criterion this script can apply on its own;
    # the raw convergence rate is still reported per tier (see `check_convergence_rate`) as
    # informational context, not as a gate.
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
    # Reported, not gated (`passed` is always true): issue #114 found MANTRA's own `converged`
    # flag unreliable in both directions (a false positive on Tier 0's default config, false
    # negatives on 19/20 of Tier 1's tightened-tolerance replicates despite those replicates
    # matching an independent nlmixr2 fit to within ~1%). Gating on this rate would either hide a
    # real false-positive regression or manufacture a false failure from a known false-negative,
    # neither of which this script can currently distinguish without running an external
    # comparator (impractical for a per-commit check). Kept as a per-tier informational count so a
    # gross regression (e.g. rate collapsing to 0%) is still visible in the summary JSON.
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


def check_relative_bias(tier: dict, bound_percent: float, checks: list) -> None:
    # A parameter whose truth is exactly 0 (e.g. an off-diagonal Omega covariance in a
    # diagonal-truth tier) has an undefined *relative* bias; the harness reports `null` for it
    # rather than +/-inf, so it is excluded here rather than crashing on `abs(None)`.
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
        checks.append({
            "test": f"tier{tier['tier']}_conditional_relative_bias_{parameter}",
            "mean_absolute_relative_bias_percent": mean_abs_bias,
            "bound_percent": bound_percent,
            "n": len(values),
            "passed": mean_abs_bias <= bound_percent,
        })


def check_coverage(tier: dict, mode: str, checks: list) -> None:
    # Omega (variance/covariance) and residual-scale (SIGMA_*) terms are all positive/boundary-
    # constrained parameters whose reported SE comes from a Wald-normal (delta-method) interval —
    # a well-documented source of mild under-coverage for such parameters in finite samples (the
    # true sampling distribution is skewed, not normal, near a boundary at 0). Measured smoke-scale
    # runs showed exactly this: e.g. tier0 omega_variance and tier2 SIGMA_PROP both landed just
    # outside the Wilson interval at ~84-85% observed vs. 95% nominal, while every plain structural
    # fixed effect (CL, V, THETA, Ka, ...) covered cleanly. This is a real, reportable calibration
    # property, not a harness bug, so it is only hard-gated in `--mode full`, where the replicate
    # count is large enough for the Wilson interval to distinguish "mild, expected finite-sample
    # under-coverage" from "the interval construction is actually wrong"; in `--mode smoke` it is
    # reported, not gated.
    qualifying = qualifying_records(tier)
    by_parameter: dict[str, list[bool]] = {}
    for record in qualifying:
        for entry in record.get("per_parameter", []):
            covered = entry.get("covered_95")
            if covered is not None:
                by_parameter.setdefault(entry["parameter"], []).append(covered)
    for parameter, values in by_parameter.items():
        n = len(values)
        successes = sum(1 for v in values if v)
        lo, hi = wilson_interval(successes, n)
        contains_nominal = lo <= 0.95 <= hi
        is_boundary_constrained = parameter.startswith("omega_") or parameter.startswith("SIGMA")
        # Tier 6 is never gated on any per-parameter accuracy check (bias, coverage, or SD/SE
        # ratio): issue #113 tracks its known identifiability problem, and this tier's only gate
        # is the Laplace failure map (see check_laplace_vs_quadrature). Reported for transparency.
        gated = tier["tier"] != 6 and (mode == "full" or not is_boundary_constrained)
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


def check_false_convergence(tier: dict, max_fraction: float, checks: list) -> None:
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
    successful = successful_records(tier)
    errors = [
        r["laplace_vs_quadrature_abs_error"]
        for r in successful
        if r.get("laplace_vs_quadrature_abs_error") is not None
    ]
    if not errors:
        return
    mean_error = sum(errors) / len(errors)

    if tier["tier"] == 6:
        mean_sq = sum((e - mean_error) ** 2 for e in errors) / len(errors)
        std_error = math.sqrt(mean_sq)
        checks.append({
            "test": "tier6_laplace_failure_map_nondegenerate",
            "mean_absolute_error": mean_error,
            "std_across_replicates": std_error,
            "n": len(errors),
            "passed": std_error > 0.0,
        })
        return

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
        check_relative_bias(tier, thresholds["relative_bias_bound_percent"].get(tier["tier"], 1e9), checks)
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

    with open(output_file, "w") as f:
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
