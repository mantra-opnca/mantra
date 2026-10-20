#!/usr/bin/env python3
"""Pairs two calibration-ladder reports run against the *same* seed, one from `Rtr` and one from
`fit_joint_simultaneous_experimental` (`--population-optimizer joint-simultaneous`,
`crates/mantra-fit/examples/calibration_ladder.rs`), and reports issue #21 round 2 step 4's
question: convergence-flag reliability, bias, and coverage of the Laplace-at-eta fixed point
against RTR's marginal fit, on the same simulated datasets.

Because both reports are produced by the same seeded harness invocation shape
(`generate_calibration_ladder_events.py` then `calibration_ladder --seed <seed>`), the same
`--seed`/`--replicates`/`--tier6-replicates` on both runs means replicate `i` of tier `t` is
fit to the *identical* simulated dataset under both arms (the keyed-ChaCha8 stream is salted by
the per-tier `run_id`, which does not depend on the population optimizer) — so this script pairs
by `(tier index, replicate index)` directly, not by re-matching on data.

Per AGENTS.md's invariant that estimator failures stay in denominators and reports: a replicate
that failed under either arm is counted in that arm's convergence/failure tally and excluded only
from the paired per-replicate comparison rows (which need both arms' numbers to exist), never
silently dropped from the per-tier summary.

Usage:
    python3 validation/scripts/compare_calibration_ladder_arms.py <root> \
        --rtr-report <path> --joint-report <path> [--output <path>] [--plot]
"""

from __future__ import annotations

import json
import math
import pathlib
import sys


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Same construction as `verify_calibration_ladder.py`'s own helper (duplicated per this
    repo's convention for standalone scripts/examples that cannot share symbols)."""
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
    # Same posture as `verify_calibration_ladder.py`'s `qualifying_records`: `converged` is not a
    # reliable gate (issue #114), so every successful replicate qualifies for bias/coverage.
    return successful_records(tier)


def parameter_bias(records: list[dict]) -> dict[str, list[float]]:
    # `relative_bias_percent` is `null` when the JSON report's `100 * (estimate - truth) / truth`
    # divided by a zero truth (e.g. `omega_covariance[...]` on a fixture whose truth covariance is
    # 0) round-tripped a non-finite float through serde_json, which serializes NaN/Infinity as
    # `null` (JSON has no such literal) -- skipped here rather than passed to `abs()`.
    by_parameter: dict[str, list[float]] = {}
    for record in records:
        for entry in record.get("per_parameter", []):
            value = entry.get("relative_bias_percent")
            if value is None:
                continue
            by_parameter.setdefault(entry["parameter"], []).append(value)
    return by_parameter


def coverage_fraction(records: list[dict], parameter: str) -> tuple[int, int]:
    # Per AGENTS.md's invariant that estimator failures stay in denominators: a non-`"success"`
    # record (e.g. `fit_error`) has no `per_parameter` block to look up, but it is still counted
    # as an uncovered miss on every parameter rather than being excluded from `n` (issue #179).
    successes, n = 0, 0
    for record in records:
        if record.get("status") != "success":
            n += 1
            continue
        for entry in record.get("per_parameter", []):
            if entry["parameter"] != parameter:
                continue
            covered = entry.get("covered_95_empirical")
            if covered is None:
                covered = entry.get("covered_95")
            if covered is None:
                continue
            n += 1
            if covered:
                successes += 1
    return successes, n


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def tier_summary(tier: dict, label: str) -> dict:
    successful = successful_records(tier)
    qualifying = qualifying_records(tier)
    n = len(tier["replicates"])
    converged = sum(1 for r in successful if r.get("converged"))
    bias = parameter_bias(qualifying)
    # `coverage_95` and `convergence_rate` are gates: per AGENTS.md, a `fit_error` (or any
    # non-`"success"`) replicate counts against them rather than being dropped from the
    # denominator (issue #179), unlike the continuous bias/timing stats below which are only
    # well-defined for replicates that actually produced estimates.
    coverage = {
        parameter: {
            "successes": s,
            "n": c,
            "wilson_95_interval": list(wilson_interval(s, c)),
        }
        for parameter in bias
        for s, c in [coverage_fraction(tier["replicates"], parameter)]
    }
    return {
        "label": label,
        "replicates_requested": n,
        "successful": len(successful),
        "converged": converged,
        "convergence_rate": converged / n if n else None,
        "mean_wall_ms": mean([r.get("runtime_ms", 0.0) for r in successful]),
        "mean_iterations": mean([r.get("iterations", 0) for r in successful]),
        "mean_absolute_relative_bias_percent": {
            parameter: mean([abs(v) for v in values]) for parameter, values in bias.items()
        },
        "coverage_95": coverage,
    }


def paired_rows(rtr_tier: dict, joint_tier: dict) -> list[dict]:
    rtr_by_index = {r["replicate"]: r for r in rtr_tier["replicates"]}
    joint_by_index = {r["replicate"]: r for r in joint_tier["replicates"]}
    rows = []
    for index in sorted(set(rtr_by_index) & set(joint_by_index)):
        rtr_r, joint_r = rtr_by_index[index], joint_by_index[index]
        if rtr_r.get("status") != "success" or joint_r.get("status") != "success":
            continue
        rtr_params = {e["parameter"]: e["estimate"] for e in rtr_r.get("per_parameter", [])}
        joint_params = {e["parameter"]: e["estimate"] for e in joint_r.get("per_parameter", [])}
        estimate_diffs = {
            parameter: joint_params[parameter] - rtr_params[parameter]
            for parameter in rtr_params
            if parameter in joint_params
        }
        joint_extra = joint_r.get("joint_simultaneous") or {}
        rows.append(
            {
                "replicate": index,
                "rtr_converged": rtr_r.get("converged"),
                "joint_converged": joint_r.get("converged"),
                "flags_agree": rtr_r.get("converged") == joint_r.get("converged"),
                "objective_gap_joint_minus_rtr": joint_r.get("objective", math.nan)
                - rtr_r.get("objective", math.nan),
                "estimate_diffs": estimate_diffs,
                "wall_ms_ratio_joint_over_rtr": (
                    joint_r.get("runtime_ms", 0.0) / rtr_r["runtime_ms"]
                    if rtr_r.get("runtime_ms")
                    else None
                ),
                "final_eta_distance_to_modes": joint_extra.get("final_eta_distance_to_modes"),
                "trial_evaluations": joint_extra.get("trial_evaluations"),
            }
        )
    return rows


def parse_args() -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path, bool]:
    args = sys.argv[1:]
    root = pathlib.Path(args[0] if args and not args[0].startswith("--") else ".").resolve()

    def opt(name: str, default: str | None) -> str | None:
        if name in args:
            return args[args.index(name) + 1]
        return default

    rtr_report = opt("--rtr-report", None)
    joint_report = opt("--joint-report", None)
    if rtr_report is None or joint_report is None:
        sys.exit("Error: --rtr-report and --joint-report are required")
    output = opt(
        "--output",
        "validation/calibration_ladder/reports/joint_simultaneous_comparison.json",
    )
    plot = "--plot" in args
    rtr_path = pathlib.Path(rtr_report)
    joint_path = pathlib.Path(joint_report)
    output_path = pathlib.Path(output)
    return (
        root / rtr_path if not rtr_path.is_absolute() else rtr_path,
        root / joint_path if not joint_path.is_absolute() else joint_path,
        root / output_path if not output_path.is_absolute() else output_path,
        root,
        plot,
    )


def main() -> None:
    rtr_path, joint_path, output_path, root, plot = parse_args()
    if not rtr_path.exists():
        sys.exit(f"Error: RTR report {rtr_path} not found")
    if not joint_path.exists():
        sys.exit(f"Error: joint-simultaneous report {joint_path} not found")

    rtr_report = json.loads(rtr_path.read_text())
    joint_report = json.loads(joint_path.read_text())

    if rtr_report.get("seed") != joint_report.get("seed"):
        print(
            f"WARNING: seeds differ ({rtr_report.get('seed')} vs {joint_report.get('seed')}) — "
            "the two arms were not fit to the same simulated datasets; pairing is unsound.",
            file=sys.stderr,
        )

    rtr_tiers = {t["tier"]: t for t in rtr_report["tiers"]}
    joint_tiers = {t["tier"]: t for t in joint_report["tiers"]}
    common = sorted(set(rtr_tiers) & set(joint_tiers))
    if set(rtr_tiers) != set(joint_tiers):
        print(
            f"WARNING: tier sets differ (rtr {sorted(rtr_tiers)}, joint {sorted(joint_tiers)})",
            file=sys.stderr,
        )

    tiers_out = []
    for tier_index in common:
        rtr_tier, joint_tier = rtr_tiers[tier_index], joint_tiers[tier_index]
        tiers_out.append(
            {
                "tier": tier_index,
                "name": rtr_tier.get("name"),
                "rtr": tier_summary(rtr_tier, "rtr"),
                "joint_simultaneous": tier_summary(joint_tier, "joint_simultaneous"),
                "paired_replicates": paired_rows(rtr_tier, joint_tier),
            }
        )

    summary = {
        "schema_version": "mantra.joint-simultaneous-comparison/v1alpha1",
        "generator": "validation/scripts/compare_calibration_ladder_arms.py",
        "issue": 21,
        "rtr_report": str(rtr_path.relative_to(root)) if root in rtr_path.parents or rtr_path == root else str(rtr_path),
        "joint_report": str(joint_path.relative_to(root)) if root in joint_path.parents or joint_path == root else str(joint_path),
        "seed": rtr_report.get("seed"),
        "tiers": tiers_out,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(json.dumps(summary, indent=2).encode())
    print(f"wrote {output_path}")

    for tier in tiers_out:
        r, j = tier["rtr"], tier["joint_simultaneous"]
        print(
            f"tier {tier['tier']} ({tier['name']}): rtr converged {r['converged']}/{r['replicates_requested']} "
            f"(mean {r['mean_wall_ms']:.0f} ms, {r['mean_iterations']:.1f} it.); "
            f"joint converged {j['converged']}/{j['replicates_requested']} "
            f"(mean {j['mean_wall_ms']:.0f} ms, {j['mean_iterations']:.1f} it.); "
            f"{len(tier['paired_replicates'])} paired replicates, "
            f"{sum(1 for p in tier['paired_replicates'] if p['flags_agree'])} flag-agreeing"
        )

    if plot:
        plot_comparison(summary, root, output_path.stem)


def plot_comparison(summary: dict, root: pathlib.Path, label: str) -> None:
    """`label` (the `--output` JSON's own file stem, e.g. `joint_simultaneous_comparison_smoke`)
    suffixes both PNG filenames so two comparisons run against different reports never overwrite
    each other's plots — a real collision hit in issue #21 round 6, where a 4-combo sweep's
    `--plot` calls all shared these two fixed filenames and clobbered each other in turn."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assets = root / "validation" / "joint_simultaneous_step" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    bg, card = "#0b1020", "#111827"

    tiers = summary["tiers"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=bg)
    names = [f"tier{t['tier']}" for t in tiers]
    x = list(range(len(tiers)))
    width = 0.35
    for ax, key, title, ylabel in [
        (axes[0], "mean_wall_ms", "Mean wall time per replicate", "ms"),
        (axes[1], "mean_iterations", "Mean outer iterations per replicate", "iterations"),
    ]:
        rtr_values = [t["rtr"][key] or 0.0 for t in tiers]
        joint_values = [t["joint_simultaneous"][key] or 0.0 for t in tiers]
        ax.bar([i - width / 2 for i in x], rtr_values, width=width, color="#60a5fa", label="rtr")
        ax.bar(
            [i + width / 2 for i in x],
            joint_values,
            width=width,
            color="#34d399",
            label="joint_simultaneous",
        )
        ax.set_facecolor(card)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(assets / f"{label}_cost.png", dpi=150, facecolor=bg)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5), facecolor=bg)
    all_parameters = sorted(
        {p for t in tiers for p in t["rtr"]["mean_absolute_relative_bias_percent"]}
    )
    labels, rtr_bars, joint_bars = [], [], []
    for t in tiers:
        for parameter in sorted(t["rtr"]["mean_absolute_relative_bias_percent"]):
            rtr_v = t["rtr"]["mean_absolute_relative_bias_percent"].get(parameter)
            joint_v = t["joint_simultaneous"]["mean_absolute_relative_bias_percent"].get(
                parameter
            )
            if rtr_v is None or joint_v is None:
                continue
            labels.append(f"t{t['tier']}/{parameter}")
            rtr_bars.append(rtr_v)
            joint_bars.append(joint_v)
    xs = list(range(len(labels)))
    ax.bar([i - width / 2 for i in xs], rtr_bars, width=width, color="#60a5fa", label="rtr")
    ax.bar(
        [i + width / 2 for i in xs],
        joint_bars,
        width=width,
        color="#34d399",
        label="joint_simultaneous",
    )
    ax.set_facecolor(card)
    ax.set_title("Mean |relative bias| by tier/parameter", fontsize=10)
    ax.set_ylabel("%")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(assets / f"{label}_bias.png", dpi=150, facecolor=bg)
    plt.close(fig)
    print(f"wrote plots to {assets}")


if __name__ == "__main__":
    main()
