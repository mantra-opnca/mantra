#!/usr/bin/env python3
"""Applies the preregistered decision rule of `validation/global_start/PROTOCOL.md` (issue #306) to
the comparison's runs and writes `validation/global_start/reports/comparison.json`.

Reads `reports/comparison_{held_out,wide_held_out,ablation,seed_quality,stage_6}.jsonl` and
`reports/comparison_calibration.json`. Where the wide-box confirmation ran (amendment 4), its 48 boxes
are the held-out comparison: each search's paired difference from `multistart` decides. Per fixture and pooled: each arm's primary-outcome rate on the
held-out adverse and ordinary starts, its median work and work ratio to arm 2, and each work-matched
arm's paired difference from arm 2 with Newcombe's (1998) method-10 interval; then the
recommendation, the population-management operators' ablation, the seed-quality table and stage 6.

    python3 validation/scripts/analyze_global_start_comparison.py [ROOT]
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402

Z = 1.959963984540054


def wilson(successes, n):
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return (centre - half, centre + half)


def paired_difference(pairs):
    """Newcombe (1998) method 10 for the difference of paired proportions; `pairs` are
    (candidate_success, control_success) booleans on the same start."""
    n = len(pairs)
    a = sum(1 for x, y in pairs if x and y)
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if not x and y)
    d = n - a - b - c
    if n == 0:
        return {"n": 0}
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    denominator = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(denominator) if denominator > 0 else 0.0
    theta = p1 - p2
    lower = theta - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    upper = theta + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return {"n": n, "both": a, "only_candidate": b, "only_control": c, "neither": d,
            "difference": theta, "interval": [max(-1.0, lower), min(1.0, upper)]}


def median(values):
    values = sorted(values)
    if not values:
        return None
    n = len(values)
    return values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])


def load(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rates(runs, key):
    """Per (fixture, set, arm): successes, count, median work."""
    table = {}
    for run in runs:
        if "result" not in run:
            continue
        entry = table.setdefault((run["fixture"], run["set"], run[key]), {"successes": 0, "runs": 0, "work": [], "failed": 0})
        entry["runs"] += 1
        entry["successes"] += bool(run["result"].get("success"))
        entry["failed"] += "failed" in run["result"]
        entry["work"].append(run["result"].get("work", 0))
    return table


def pairs_of(runs, candidate, control, set_name, fixtures=None):
    by = {}
    for run in runs:
        if run.get("set") != set_name or "result" not in run:
            continue
        if fixtures and run["fixture"] not in fixtures:
            continue
        by.setdefault((run["fixture"], run["start"]), {})[run["arm"]] = bool(run["result"].get("success"))
    return [(arms[candidate], arms[control]) for arms in by.values() if candidate in arms and control in arms]


def main():
    root = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), ".")).resolve()
    # `--limited` reads and writes a harness trial's `_limited` files (`--limit N`), never the evidence.
    suffix = "_limited" if "--limited" in sys.argv else ""
    layer = root / "validation" / "global_start"
    protocol = json.loads((layer / "protocol.json").read_text())
    decision = protocol["decision"]
    # A phase run on one fixture (`--fixture NAME`) writes `comparison_<phase>_<NAME>.jsonl`; a phase's
    # runs are its whole-set file and every per-fixture one, in protocol order.
    names = [f["name"] for f in protocol["fixtures"]]

    def phase(name):
        runs = load(layer / "reports" / f"comparison_{name}{suffix}.jsonl")
        for fixture in names:
            runs += load(layer / "reports" / f"comparison_{name}_{fixture}{suffix}.jsonl")
        return runs

    def not_run(runs, name):
        """A gated phase's one `not_run` line, or None where it ran; a mix is stale files."""
        skipped = [run for run in runs if "not_run" in run and "result" not in run]
        if skipped and len(skipped) != len(runs):
            raise SystemExit(f"comparison_{name}: a `not_run` line beside runs; remove the stale file")
        return skipped[0]["not_run"] if skipped else None

    held = phase("held_out")
    wide = phase("wide_held_out")
    ablation = phase("ablation")
    seeds = phase("seed_quality")
    stage_runs = phase("stage_6")
    report = {"protocol_sha256": __import__("hashlib").sha256((layer / "protocol.json").read_bytes()).hexdigest()}

    table = rates(held, "arm")
    control_work = {}
    for (fixture, set_name, arm), entry in table.items():
        if arm == "sobol_multistart":
            control_work[(fixture, set_name)] = median(entry["work"])
    report["arms"] = [
        {"fixture": f, "set": s, "arm": a, "successes": e["successes"], "runs": e["runs"], "failed_runs": e["failed"],
         "rate": e["successes"] / e["runs"] if e["runs"] else None, "interval": wilson(e["successes"], e["runs"]),
         "median_work": median(e["work"]),
         "work_ratio_to_arm_2": (median(e["work"]) / control_work[(f, s)]) if control_work.get((f, s)) else None}
        for (f, s, a), e in sorted(table.items())
    ]
    # The candidates and the decision rule, pooled over every comparison fixture.
    candidates = ["gage_full", "gage_core", "cma_ipop", "cma_ipop_injection", "direct"]
    pooled = {}
    for candidate in candidates:
        adverse = paired_difference(pairs_of(held, candidate, "sobol_multistart", "held_out_adverse"))
        ordinary = paired_difference(pairs_of(held, candidate, "sobol_multistart", "ordinary"))
        works = [r["result"]["work"] for r in held if r.get("arm") == candidate and r.get("set") == "held_out_adverse" and "result" in r]
        control = [r["result"]["work"] for r in held if r.get("arm") == "sobol_multistart" and r.get("set") == "held_out_adverse" and "result" in r]
        ratio = (median(works) / median(control)) if works and control else None
        passes = None
        if adverse.get("n") and ratio is not None:
            passes = (adverse["difference"] >= decision["superiority_percentage_points"] / 100
                      and adverse["interval"][0] > decision["interval_lower_bound_above"]
                      and ratio <= decision["work_ceiling_ratio"]
                      and (not ordinary.get("n") or ordinary["difference"] > decision["noninferiority_percentage_points"] / 100))
        pooled[candidate] = {"adverse": adverse, "ordinary": ordinary, "median_work_ratio": ratio, "passes": passes}
    report["pooled"] = pooled
    # Amendment 3's secondary outcome: the fraction of a search's candidates that could not be scored.
    fractions = {}
    for run in held:
        value = run.get("result", {}).get("failed_candidate_fraction")
        if run.get("set") == "held_out_adverse" and value is not None:
            fractions.setdefault(f"{run['fixture']}|{run['arm']}", []).append(value)
    report["failed_candidate_fraction"] = {key: {"median": median(v), "max": max(v), "runs": len(v)}
                                           for key, v in sorted(fractions.items())}
    algorithms = {"gage": ["gage_full", "gage_core"], "cma_es": ["cma_ipop", "cma_ipop_injection"]}
    if wide:
        # Amendment 4: the held-out comparison is the wide-box confirmation. Arm 2 is the catalog's
        # multistart; the rule has no non-inferiority clause, since no ordinary start runs.
        table = rates(wide, "arm")
        control = {(f, s): median(e["work"]) for (f, s, a), e in table.items() if a == "multistart"}
        arms_table = [
            {"fixture": f, "arm": a, "successes": e["successes"], "runs": e["runs"], "failed_runs": e["failed"],
             "rate": e["successes"] / e["runs"] if e["runs"] else None, "interval": wilson(e["successes"], e["runs"]),
             "median_work": median(e["work"]),
             "median_wall_seconds": median([r["result"].get("wall_seconds", 0) for r in wide
                                            if r["fixture"] == f and r["arm"] == a]),
             "work_ratio_to_multistart": (median(e["work"]) / control[(f, s)]) if control.get((f, s)) else None}
            for (f, s, a), e in sorted(table.items())
        ]
        wide_pooled = {}
        for candidate in ["gage_full", "cma_ipop", "direct"]:
            difference = paired_difference(pairs_of(wide, candidate, "multistart", "wide_held_out"))
            works = [r["result"]["work"] for r in wide if r["arm"] == candidate]
            control_works = [r["result"]["work"] for r in wide if r["arm"] == "multistart"]
            ratio = median(works) / median(control_works) if works and control_works else None
            passes = None
            if difference.get("n") and ratio is not None and candidate != "direct":
                passes = (difference["difference"] >= decision["superiority_percentage_points"] / 100
                          and difference["interval"][0] > decision["interval_lower_bound_above"]
                          and ratio <= decision["work_ceiling_ratio"])
            # Successes over the boxes both arms ran (a box not run is never scored, deviation 1).
            wide_pooled[candidate] = {"paired": difference, "median_work_ratio": ratio, "passes": passes,
                                      "successes": difference.get("both", 0) + difference.get("only_candidate", 0),
                                      "multistart_successes": difference.get("both", 0) + difference.get("only_control", 0)}
        fractions = {}
        for run in wide:
            value = run["result"].get("failed_candidate_fraction")
            if value is not None:
                fractions.setdefault(f"{run['fixture']}|{run['arm']}", []).append(value)
        arms_by_box = {}
        for run in wide:
            arms_by_box.setdefault((run["fixture"], run["start"]), set()).add(run["arm"])
        planned = protocol["wide_confirmation"]["boxes_per_fixture"] * len(
            [f for f in protocol["fixtures"] if f["role"] == "comparison"])
        report["wide"] = {"arms": arms_table, "pooled": wide_pooled, "planned_boxes": planned,
                          "boxes": sum(len(arms) == 4 for arms in arms_by_box.values()),
                          "partial_boxes": sorted(f"{f}/{k}" for (f, k), arms in arms_by_box.items() if len(arms) < 4),
                          "deviations": protocol.get("deviations", []),
                          "failed_candidate_fraction": {key: {"median": median(v), "max": max(v), "runs": len(v)}
                                                        for key, v in sorted(fractions.items())}}
        pooled = {**pooled, **{arm: {**wide_pooled[arm], "adverse": wide_pooled[arm]["paired"]}
                               for arm in ("gage_full", "cma_ipop")}}
        algorithms = {"gage": ["gage_full"], "cma_es": ["cma_ipop"]}
    passing = {name: [arm for arm in arms if pooled[arm]["passes"]] for name, arms in algorithms.items()}
    if passing["gage"] and passing["cma_es"]:
        best = {name: max(arms, key=lambda a: pooled[a]["adverse"]["difference"]) for name, arms in passing.items()}
        gap = pooled[best["gage"]]["adverse"]["difference"] - pooled[best["cma_es"]]["adverse"]["difference"]
        if abs(gap) >= decision["superiority_percentage_points"] / 100:
            recommended = best["gage"] if gap > 0 else best["cma_es"]
        else:
            recommended = min(best.values(), key=lambda a: pooled[a]["median_work_ratio"])
    elif passing["gage"] or passing["cma_es"]:
        arms = passing["gage"] or passing["cma_es"]
        recommended = max(arms, key=lambda a: pooled[a]["adverse"]["difference"])
    else:
        recommended = None
    report["recommendation"] = {
        "recommended": recommended,
        "passing": passing,
        "statement": (f"{recommended} is recommended for adverse starts under the preregistered rule"
                      if recommended else "neither algorithm clears the preregistered rule; both stay opt-in research options, and the negative result is recorded"),
    }
    # The population-management ablation: an operator is on only if removing it costs >= 5 points.
    margin = decision["operator_margin_percentage_points"] / 100
    operators = {}
    for operator in protocol["ablation"]["operators"]:
        pairs = pairs_of(held + ablation, "gage_full", f"gage_full_without_{operator}", "held_out_adverse", protocol["ablation"]["fixtures"])
        difference = paired_difference(pairs)
        on = bool(difference.get("n")) and difference["difference"] >= margin and difference["interval"][0] > 0
        operators[operator] = {**difference, "on_in_recommended_configuration": on}
    skipped = not_run(ablation, "ablation")
    report["ablation"] = {"not_run": skipped} if skipped else operators
    # Seed quality.
    quality = {}
    for run in seeds:
        if run.get("set") != "seed_quality":
            continue
        key = f"{run['fixture']}|{run['arm']}|{run['seed']}"
        entry = quality.setdefault(key, {"successes": 0, "runs": 0, "not_run": 0})
        if "not_run" in run:
            entry["not_run"] += 1
            continue
        entry["runs"] += 1
        entry["successes"] += bool(run["result"].get("success"))
    report["seed_quality"] = quality
    # Stage 6.
    stage = {}
    for variant in ["gage_full_median_ratio", "gage_full_likelihood_profile"]:
        difference = paired_difference(pairs_of(stage_runs, variant, "gage_full", "stage_6"))
        stage[variant] = {**difference, "recommended": bool(difference.get("n")) and difference["difference"] >= margin and difference["interval"][0] > 0}
    skipped = not_run(stage_runs, "stage_6")
    report["stage_6"] = {"not_run": skipped} if skipped else stage
    stamp(report, root)
    output = layer / "reports" / f"comparison{suffix}.json"
    output.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"comparison: {report['recommendation']['statement']}")


if __name__ == "__main__":
    main()
