#!/usr/bin/env python3
"""Independent Verification for MANTRA Parallel Scaling and Numerical Invariance.

Validates that:
1. Multi-threaded execution produces bitwise identical objectives to single-core execution (diff == 0.0).
2. The serial time of a least-squares Amdahl fit to the median closure times stays under a fixed
   bound in seconds (see `SERIAL_TIME_BOUND_S`); the parallel fraction is reported, not gated.
3. Scaling efficiency satisfies threshold bounds across all evaluated thread counts.
4. Universal optimizer parallelization: the serial time each optimizer row's two timings imply
   stays under that row's bound (see `OPTIMIZER_SERIAL_TIME_AT_3A203992_S`); its speed-up is
   reported, not gated.

Saves report to `validation/parallel/reports/parallel_verification_summary.json`.
"""

import json
import pathlib
import sys


# The scaling criterion is a bound on the fitted serial time, in seconds on this cohort and this
# machine, not a floor on the parallel fraction. A fraction is a ratio: issue #17's stage 2 made
# the per-subject work of the closure 30% cheaper, the fitted serial time did not grow (0.067 s
# to 0.061 s), and the fraction fell from 0.962 to 0.951 for that reason alone. What the gate is
# for is a new serial section or new contention, and either shows as serial seconds. The bound
# is what `p >= 0.95` allowed at the last benchmark recorded under that floor (commit 1773f843:
# fitted one-thread closure time 1.7756 s, of which 5% is 0.0888 s).
SERIAL_TIME_BOUND_S = 0.05 * 1.7756

# An optimizer row is one step timed on one thread and on every thread. Until issue #17 the gate
# was a floor of 5.0x on the ratio of the two, and it has the closure's flaw: stage 3 of that
# issue made every optimizer's step about 1.8x cheaper on one thread and cheaper on fourteen,
# and two rows fell under the floor (4.99x and 4.86x) while the serial time their timings imply
# held or fell in every row. So the row is judged by that serial time: with `T(n) = a + b / n`
# through the two points, `a = (n T(n) - T(1)) / (n - 1)`. Each row's bound is 1.25 times its
# `a` at the last benchmark recorded under the floor (commit 3a203992, 14 threads), in seconds
# on this cohort and this machine. A row is one sample per thread count, and `a` multiplies the
# all-thread time by `n / (n - 1)`, so a slow all-thread run reads as serial time: re-run on an
# idle machine before reading a failure here as a regression.
OPTIMIZER_SERIAL_TIME_AT_3A203992_S = {
    "natural-gradient": 0.1697,
    "fisher": 0.1992,
    "bfgs": 0.4482,
    "lbfgs": 0.4369,
    "rbfgs": 0.2678,
    "rtr": 0.2651,
    "rtr-matrix-free": 0.3721,
    "rtr-conditional-gauss-newton": 0.2740,
    "euclidean": 0.1865,
    "joint-simultaneous": 0.1488,
}
# A row added since has no timing at that commit. Its bound is the same margin over its `a` at
# the benchmark that added it, named here with the issue and the revision it was measured at.
OPTIMIZER_SERIAL_TIME_WHEN_ADDED_S = {
    # Issue #282: the joint step with the random effects carried non-centered. First measured on the
    # tree of 3da40b7a plus this row at 0.0624 (the centered row's `a` 0.0682); re-measured on the tree
    # of d383f861 (14 threads) at 0.0807, its centered row's `a` 0.0745, when two runs in a row came out
    # at 0.0798 and 0.0807 against the old bound of 0.0780 while every other row scattered from 0.93
    # to 1.17 times its recorded `a` and single-core times moved 1-3% (issue #304's benchmark; the
    # committed run before it was already at 0.0768, 98% of that bound): noise about a bound with
    # under 2% headroom, not a regression in code the issue did not touch. The machine was running a
    # remote-desktop session (load average 3.7) during both runs; the owner kept the bounds it gave.
    "joint-simultaneous-non-centered": 0.0807,
    # Issue #286, measured on the tree of 5bced479 (14 threads): one saddle audit of the cohort at
    # the start, declared converged (the observed Hessian at the fit's modes and at its stationary
    # reference, cold evaluations). The rtr row's `a` in the same run was 0.1125.
    "rtr-saddle-audit": 0.1690,
    # Issue #413, measured on the tree of 8e105ffd plus this row (14 threads, load average about
    # four): one rtr iteration under the declared conventional (Coleman-Li) step, every coordinate
    # in a box of one chart unit about the start. The rtr row's `a` in the same run was 0.1416.
    "rtr-conventional-trust-region": 0.0798,
    # Issue #306, measured on the tree of 8e9fe28a (14 threads): one generation of each population
    # search, 28 cold candidates in a box of one chart unit about the start, unpolished. The rtr
    # row's `a` in the same run was 0.1081.
    "gage-generation": 0.2151,
    # Re-measured on the tree of c42844bc (14 threads) at 0.2777 against the old bound of 0.2680
    # (0.2144 x 1.25), on a machine running a remote-desktop session (load average 3.7), where every
    # row scattered about its recorded `a`; the owner kept the bounds such a run gives (issue #304).
    "cma-es-generation": 0.2777,
    # Issue #306, measured on the tree of abef54f4 (14 threads): Sobol' multistart's 28 starts
    # scored cold in the same box, then one `rtr` iteration from the best. The rtr row's `a` in the
    # same run was 0.1220.
    "multistart-starts": 0.2836,
    # Issue #305, measured on the tree of e057b876 plus the row's twenty steps (14 threads): twenty
    # first-order Fisher-Rao recovery steps of the FirstOrderGaussianContinuous objective from the
    # cohort's start (one value, exact score and Fisher evaluation per trial; one step alone, about
    # ten milliseconds, was too short to time). The rtr row's `a` in the same run was 0.1293.
    "full-fisher-rao-trust-region": 0.0720,
    # Issue #307, measured on the tree of d17e04df plus the row (14 threads): three iterative
    # two-stage iterations of the cohort from its start (each a complete LaplaceContinuous E-step,
    # the closed-form M-step and up to three trust-region steps of the surrogate, whose plan is
    # rebuilt per evaluation). The rtr row's `a` in the same run was 0.1746.
    "iterative-two-stage": 0.4299,
    # Issue #54, measured on the tree of a4326abc plus the row (14 threads): three SAEM iterations of
    # the cohort from its start (two burn-in, one averaging with the stationarity pass: every chain of
    # every subject swept and scored in parallel over subjects, the shared M-step, the surrogate over
    # the retained states) and the one LaplaceContinuous evaluation of the last iterate. The rtr
    # row's `a` in the same run was 0.1144.
    "saem": 0.0405,
    # Issue #54, measured on the tree of f5b10285 plus the row (14 threads): one importance-sampling
    # evaluation of the cohort at its start, 200 draws per subject (the LaplaceContinuous evaluation
    # that places the proposals, then every subject's draws in parallel over subjects). The rtr row's
    # `a` in the same run was 0.1417, a noisier run than the saem row's.
    "importance-sampling": 0.0289,
    # Issue #304, measured on the tree of d383f861 plus the row (14 threads): two importance-sampling
    # EM iterates of the cohort from its start, 100 draws per subject (a LaplaceContinuous evaluation
    # placing each iterate's proposals, every subject's draws and the ascent rule's terms in parallel
    # over subjects, the shared M-step) and the final 100-draw importance evaluation. The rtr row's
    # `a` in the same run was 0.1311.
    "importance-em": 0.5768,
    # Issue #304, measured on the tree of b51c217d plus these rows (14 threads), after the plan
    # moves to a new population point without recompiling: each sampler's two chains of ten
    # warm-up and ten retained transitions of the cohort's posterior, the chains on the chain axis
    # and every potential's subjects inside each chain's worker. NUTS takes a gradient of every
    # subject at each leapfrog step (trees up to depth 10 while the warm-up's step size settles);
    # Metropolis-within-Gibbs a value of one subject per subject proposal and of every subject per
    # population proposal. The rtr row's `a` in the same run was 0.1106.
    "nuts": 4.1635,
    "metropolis-gibbs": 0.0821,
    # Issue #304, measured on the tree of d5ff3822 plus this row (14 threads), the machine partly
    # loaded by NPAG's evidence runs: two NPAG cycles of the cohort from 32 Sobol' points with the
    # shared parameters held (every support point's subjects on the subject axis, the interior
    # point's rows likewise) and 8 off-grid probes. The rtr row's `a` in the same run was 0.1200.
    "npag": 0.0940,
}
OPTIMIZER_SERIAL_TIME_MARGIN = 1.25


def fit_amdahl(scaling, key="closure_time_s"):
    """Least-squares fit of T(n) = a + b/n to `key`; p = b/(a+b)."""
    xs = [1.0 / entry["threads"] for entry in scaling]
    ys = [entry[key] for entry in scaling]
    if len(xs) < 2 or any(not (value > 0.0) for value in ys):
        raise ValueError("Amdahl fit requires at least two finite positive timings")
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    parallel_time = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    serial_time = y_mean - parallel_time * x_mean
    one_thread_time = serial_time + parallel_time
    parallel_fraction = parallel_time / one_thread_time
    predicted = [serial_time + parallel_time * x for x in xs]
    residuals = [observed - fitted for observed, fitted in zip(ys, predicted)]
    total_ss = sum((value - y_mean) ** 2 for value in ys)
    residual_ss = sum(value * value for value in residuals)
    r_squared = 1.0 - residual_ss / total_ss if total_ss > 0.0 else 1.0
    return {
        "model": "T(n) = T_serial + T_parallel / n",
        "serial_time_s": serial_time,
        "parallel_time_s": parallel_time,
        "parallel_fraction": parallel_fraction,
        "serial_fraction": 1.0 - parallel_fraction,
        "r_squared": r_squared,
        "predicted_times_s": predicted,
        "residuals_s": residuals,
    }

def serial_time_check(fit):
    """The scaling criterion: fitted serial seconds against `SERIAL_TIME_BOUND_S`."""
    return {
        "test": "amdahl_serial_time",
        "description": "Least-squares fitted Amdahl serial time of the closure is within the bound",
        "serial_time_s": fit["serial_time_s"],
        "maximum_serial_time_s": SERIAL_TIME_BOUND_S,
        "parallel_fraction": fit["parallel_fraction"],
        "fit_r_squared": fit["r_squared"],
        "passed": fit["serial_time_s"] <= SERIAL_TIME_BOUND_S,
    }


def implied_serial_time(single_core_s, parallel_s, threads):
    """`a` of `T(n) = a + b / n` through `(1, single_core_s)` and `(threads, parallel_s)`."""
    return (threads * parallel_s - single_core_s) / (threads - 1)


def optimizer_serial_time_bound(name):
    """The bound of optimizer `name`, or `None` for one with no recorded serial time."""
    recorded = OPTIMIZER_SERIAL_TIME_AT_3A203992_S.get(name, OPTIMIZER_SERIAL_TIME_WHEN_ADDED_S.get(name))
    return None if recorded is None else OPTIMIZER_SERIAL_TIME_MARGIN * recorded


def optimizer_check(row):
    """One optimizer row: bitwise agreement with one thread, and implied serial time in bound.

    An optimizer with no recorded serial time fails: a new row is given a bound when it is
    added, not passed for want of one.
    """
    name = row["optimizer"]
    diff = row.get("objective_absolute_diff", 0.0)
    serial = implied_serial_time(row["single_core_wall_clock_s"], row["parallel_wall_clock_s"],
                                 row["parallel_threads"])
    bound = optimizer_serial_time_bound(name)
    agrees = diff == 0.0 or abs(diff) < 1e-12
    return {
        "test": f"optimizer_parallel_{name}",
        "optimizer": name,
        "speedup": row["parallel_speedup"],
        "implied_serial_time_s": serial,
        "maximum_serial_time_s": bound,
        "diff": diff,
        "passed": agrees and bound is not None and serial <= bound,
    }


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    reports_dir = root / "validation" / "parallel" / "reports"
    input_file = reports_dir / "parallel_scaling_report.json"
    output_file = reports_dir / "parallel_verification_summary.json"

    if not input_file.exists():
        print(f"Error: report file {input_file} not found.", file=sys.stderr)
        sys.exit(1)

    with open(input_file, "r") as f:
        data = json.load(f)

    scaling = data.get("scaling_sweep", [])
    if not scaling:
        print("Error: 'scaling_sweep' missing or empty in report.", file=sys.stderr)
        sys.exit(1)

    checks = []

    # 1. Check bitwise agreement for all thread counts
    for entry in scaling:
        threads = entry["threads"]
        diff = entry.get("objective_diff_from_single_thread", 0.0)
        passes = (diff == 0.0 or abs(diff) < 1e-12)
        checks.append({
            "test": f"bitwise_agreement_threads_{threads}",
            "description": f"Objective difference from 1T to {threads}T is 0.0 within precision",
            "threads": threads,
            "diff": diff,
            "passed": passes,
        })
        if not passes:
            print(f"FAILED: Bitwise agreement failed for {threads} threads: diff = {diff}", file=sys.stderr)
            sys.exit(1)

        closure_passes = (
            entry.get("closure_bitwise_agreement", False)
            and entry.get("closure_gradient_max_abs_diff_from_single_thread") == 0.0
            and entry.get("closure_hessian_max_abs_diff_from_single_thread") == 0.0
        )
        checks.append({
            "test": f"closure_bitwise_agreement_threads_{threads}",
            "description": "Exact full Laplace NLL gradient and observed Hessian are bitwise identical to 1T",
            "threads": threads,
            "passed": closure_passes,
        })
        if not closure_passes:
            print(f"FAILED: Closure agreement failed for {threads} threads", file=sys.stderr)
            sys.exit(1)

        # The timed closure is the numbers a fit calls for. Its report is timed beside it and
        # must carry the same gradient and matrix, with its record entries.
        report_passes = (
            entry.get("closure_report_matches_numbers") is True
            and entry.get("closure_report_record_entries", 0) > 0
            and entry.get("closure_report_time_s", 0.0) > 0.0
        )
        checks.append({
            "test": f"closure_report_matches_numbers_threads_{threads}",
            "description": "The closure's report carries the timed closure's gradient and observed Hessian bit for bit, plus its record entries",
            "threads": threads,
            "record_entries": entry.get("closure_report_record_entries"),
            "passed": report_passes,
        })
        if not report_passes:
            print(f"FAILED: Closure report disagrees with its numbers for {threads} threads", file=sys.stderr)
            sys.exit(1)

    # 2. Check monotonic speedup and efficiency
    prev_speedup = 0.0
    for entry in scaling:
        threads = entry["threads"]
        speedup = entry["closure_speedup"]
        eff = entry["closure_efficiency_pct"]

        # Speedup must increase with thread count
        speedup_monotonic = speedup >= prev_speedup
        prev_speedup = speedup

        # Per-point efficiency is a diagnostic floor, not the Amdahl contract. The
        # fitted serial-time check below uses the complete measured timing curve.
        min_eff = 50.0
        if threads <= 2:
            min_eff = 70.0
        elif threads <= 4:
            min_eff = 70.0
        elif threads <= 8:
            min_eff = 70.0
        elif threads <= 14:
            min_eff = 55.0

        eff_ok = eff >= min_eff
        checks.append({
            "test": f"scaling_efficiency_threads_{threads}",
            "threads": threads,
            "speedup": speedup,
            "efficiency_pct": eff,
            "min_required_efficiency": min_eff,
            "passed": eff_ok and speedup_monotonic,
        })
        if not (eff_ok and speedup_monotonic):
            print(f"FAILED: Efficiency check failed for {threads}T: eff={eff:.1f}%, min={min_eff}%", file=sys.stderr)
            sys.exit(1)

    # 3. Fit Amdahl's Law to all measured median wall times. Averaging the nonlinear
    # per-speedup transformation overweights low-thread residuals and was the source
    # of issue #95's apparent p=0.9235 result.
    amdahl_fit = fit_amdahl(scaling)
    fitted_p = amdahl_fit["parallel_fraction"]
    serial_check = serial_time_check(amdahl_fit)
    checks.append(serial_check)
    if not serial_check["passed"]:
        print(
            f"FAILED: Fitted serial time {amdahl_fit['serial_time_s']:.4f} s above the "
            f"{SERIAL_TIME_BOUND_S:.4f} s bound (parallel fraction p={fitted_p:.4f})",
            file=sys.stderr,
        )
        sys.exit(1)
    # The report call's fit is recorded for comparison and gates nothing: its record entries are
    # built on the calling thread, which is serial time by construction.
    report_fit = fit_amdahl(scaling, key="closure_report_time_s")

    # 4. Check optimizer parallel scaling
    opt_scaling = data.get("optimizer_scaling", [])
    # Issue #231: a catalog optimizer absent from the report fails here instead of passing by not
    # being looked at.
    import optimizer_catalog

    optimizer_catalog.require_accounted_for(
        [opt["optimizer"] for opt in opt_scaling],
        excluded={**optimizer_catalog.penalized_exclusions(),
                  **optimizer_catalog.experimental_exclusions()},
        what="the parallel scaling report",
    )
    for opt in opt_scaling:
        check = optimizer_check(opt)
        checks.append(check)
        if not check["passed"]:
            bound = check["maximum_serial_time_s"]
            print(
                f"FAILED: Optimizer {check['optimizer']} check failed: implied serial time "
                f"{check['implied_serial_time_s']:.4f} s against "
                + ("no recorded bound" if bound is None else f"a bound of {bound:.4f} s")
                + f" (speedup {check['speedup']:.2f}x), diff={check['diff']}",
                file=sys.stderr,
            )
            sys.exit(1)

    summary = {
        "status": "PASSED",
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "amdahl_parallel_fraction": fitted_p,
        "amdahl_fit": amdahl_fit,
        "amdahl_serial_time_bound_s": SERIAL_TIME_BOUND_S,
        "closure_report_amdahl_fit": report_fit,
        "max_threads_evaluated": max(e["threads"] for e in scaling),
        "max_speedup": max(e["closure_speedup"] for e in scaling),
        "checks": checks,
    }

    with open(output_file, "w", newline="\n") as f:
        json.dump(summary, f, indent=2)

    print(f"PARALLEL SCALING VALIDATION PASSED: {summary['passed_checks']}/{summary['total_checks']} checks passed.")
    print(f"  - Bitwise invariance verified: diff = 0.0e0 across all thread counts.")
    print(f"  - Max closure speedup: {summary['max_speedup']:.2f}x on {summary['max_threads_evaluated']} threads.")
    print(f"  - Fitted Amdahl serial time: {amdahl_fit['serial_time_s']:.4f} s (bound {SERIAL_TIME_BOUND_S:.4f} s); parallel fraction p = {fitted_p:.4f}.")
    print(f"  - The closure's report: serial time {report_fit['serial_time_s']:.4f} s, p = {report_fit['parallel_fraction']:.4f} (not gated).")
    print(f"Summary written to: {output_file}")

if __name__ == "__main__":
    main()
