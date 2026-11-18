#!/usr/bin/env python3
"""Render `validation/importance_em/README.md`'s tables from its reports (issue #304), and fail when
a bound the page states no longer holds. `--check` writes nothing and fails when the page is out of
date.

    python3 validation/scripts/render_importance_em.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

# The bounds the page states.
SLOPE = (-0.8, -0.3)          # log rms distance from exact EM on log S: -1/2 is Monte Carlo error alone
EXACT_ESTIMATE = 0.02         # each seed's end from the exact estimate, chart units
NONLINEAR_RMS = 0.35          # a run's distance from the AGQ fit, rms over coordinates, in standard errors
OBJECTIVE_Z = 4.0             # the final objective from AGQ-15 at the same estimate, in its standard errors
PROBE_Z = 4.0                 # a probe beyond this many standard errors finds the proposal wrong
COVERAGE_MINIMUM = 52         # of 60 seeds within the 95% interval (57 expected; 52 is about three binomial SDs)


def fail(message):
    raise SystemExit(f"validation/importance_em: {message}")


def short(name):
    return name.replace("omega_log_cholesky", "omega")


def threads_table(rows):
    if not all(row["identical_to_one_thread"] for row in rows):
        fail("a result differs between thread counts")
    return table(["threads", "identical to one thread, byte for byte"], ["---:", "---"],
                 [[str(row["threads"]), "yes"] for row in rows])


def exact_em_tables(data):
    low, high = SLOPE
    if not low <= data["log_log_slope"] <= high:
        fail(f"exact EM: slope {data['log_log_slope']:.2f} outside {SLOPE}")
    rows = [[f"{case['draws']}", f"{case['iterates_at_nominal_sample']}",
             f"{case['rms_distance_from_exact_em']:.2e}", f"`{case['stop']}`"]
            for case in data["by_sample"]]
    rows.append(["slope of log rms on log S", "", f"{data['log_log_slope']:.2f}", ""])
    path = table(["draws per subject", "iterates at that sample", "rms distance from exact EM (chart units)",
                  "stop"], ["---:", "---:", "---:", "---"], rows)
    rows = []
    for seed in data["seeds"]:
        if seed["distance_from_exact_estimate"] > EXACT_ESTIMATE:
            fail(f"exact EM, seed {seed['seed']}: {seed['distance_from_exact_estimate']} from the exact estimate")
        rows.append([str(seed["seed"]), f"`{seed['stop']}`", str(seed["iterations"]), f"{seed['draws_evaluated']}",
                     f"{seed['distance_from_exact_estimate']:.4f}"])
    seeds = table(["seed", "stop", "iterates", "draws evaluated", "largest distance from the exact estimate (chart units)"],
                  ["---:", "---", "---:", "---:", "---:"], rows)
    return path, seeds


def ascent_table(data):
    rows, refused = [], 0
    for iteration in data["iterations"]:
        ascents = iteration["ascents"]
        refused += sum(1 for a in ascents if not a["accepted"])
        last = ascents[-1]
        rows.append([str(iteration["iteration"]), " -> ".join(str(a["draws_per_subject"]) for a in ascents),
                     f"{last['delta_q']:.2e}", f"{last['standard_error']:.2e}", f"{last['lower_bound']:+.2e}",
                     f"{last['upper_bound']:.2e}", "yes" if iteration["accepted"] else "no",
                     "-" if iteration["next_draws"] is None else str(iteration["next_draws"])])
    if refused == 0:
        fail("ascent: no step needed a larger sample, so the run shows nothing of the rule")
    rule = data["ascent_rule"]
    head = (f"Starting at {data['starting_draws']} draws per subject, alpha {rule['alpha']}, beta {rule['beta']}, "
            f"gamma {rule['gamma']}, tolerance {rule['tolerance']}; {refused} ascents refused, the stage stopped "
            f"`{data['stop']}` after {data['draws_evaluated']} draws.\n\n")
    return head + table(["iterate", "draws per subject at each ascent", "change in Q", "its standard error",
                         "lower bound", "upper bound", "accepted", "next start"],
                        ["---:", "---", "---:", "---:", "---:", "---:", "---", "---:"], rows)


def nonlinear_tables(cases):
    blocks = []
    for case in cases:
        in_errors = case["distance_scale"].startswith("the Laplace")
        unit = "SE" if in_errors else "chart units"
        rows = []
        for run in case["runs"]:
            if "failed" in run:
                fail(f"{case['case']}, {run['policy']}: {run['failed']}")
            if in_errors and run["rms_from_agq_in_standard_errors"] > NONLINEAR_RMS:
                fail(f"{case['case']}, {run['policy']}: {run['rms_from_agq_in_standard_errors']:.2f} SE from the AGQ fit")
            if not in_errors and run["rms_from_agq_in_standard_errors"] >= case["laplace_rms_from_agq_in_standard_errors"]:
                fail(f"{case['case']}, {run['policy']}: no closer to the AGQ fit than the Laplace fit")
            if abs(run["final_objective_minus_agq_15"]) > OBJECTIVE_Z * run["final_objective_standard_error"]:
                fail(f"{case['case']}, {run['policy']}: the final objective is "
                     f"{run['final_objective_minus_agq_15']:.3f} from AGQ-15")
            rows.append([f"`{run['policy']}`", f"`{run['stop']}`", str(run["iterations"]), str(run["draws_evaluated"]),
                         str(run["laplace_evaluations"]), f"{run['rms_from_agq_in_standard_errors']:.3f}",
                         f"{run['worst_from_agq_in_standard_errors']:.3f}",
                         f"{run['final_objective_minus_agq_15']:+.3f} ± {run['final_objective_standard_error']:.3f}"])
        rows.append(["Laplace fit", "", "", "", "", f"{case['laplace_rms_from_agq_in_standard_errors']:.3f}",
                     f"{case['laplace_worst_from_agq_in_standard_errors']:.3f}", ""])
        blocks.append(
            f"**{case['case']}** ({case['subjects']} subjects; distances from the AGQ-{case['quadrature_nodes']} fit "
            f"in {case['distance_scale']}).\n\n"
            + table(["policy", "stop", "iterates", "draws evaluated", "Laplace evaluations", f"rms distance ({unit})",
                     f"worst coordinate ({unit})", "final objective minus AGQ-15 at the estimate (nats)"],
                    ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows))
    return "\n\n".join(blocks)


def diagnostics_tables(data):
    covering, narrow = data["cases"]
    if not covering["qualified"] or covering["subjects_above_pareto_threshold"] > 0:
        fail("diagnostics: the covering proposal is not qualified or has a Pareto k above the threshold")
    if narrow["qualified"] or narrow["subjects_above_pareto_threshold"] * 2 <= data["subjects"]:
        fail("diagnostics: the narrow proposal is qualified or is named for too few subjects")
    tail = narrow["tail_probe"]
    if abs(tail["objective_difference"]) <= PROBE_Z * tail["standard_error"]:
        fail("diagnostics: the tail probe does not find the narrow proposal")
    rows = []
    for case in data["cases"]:
        def probe(p):
            return f"{p['objective_difference']:+.3f} ± {p['standard_error']:.3f}"
        rows.append([case["proposal"], "yes" if case["qualified"] else "no",
                     f"{case['objective_minus_agq_15']:+.3f} ± {case['standard_error']:.3f}",
                     f"{case['smallest_effective_sample_size']:.0f}", f"{case['largest_pareto_k']:.2f}",
                     f"{case['subjects_above_pareto_threshold']} of {data['subjects']}",
                     probe(case["tail_probe"]), probe(case["mode_probe"])])
    cases = table(["proposal (1000 draws)", "qualified", "estimate minus AGQ-15 (nats)", "smallest effective sample size",
                   "largest Pareto k", f"above k = {covering['pareto_k_threshold']:.2f}", "tail probe (nats)",
                   "mode probe (nats)"], ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    cover = data["coverage"]
    if cover["within_95_percent_interval"] < COVERAGE_MINIMUM:
        fail(f"coverage: {cover['within_95_percent_interval']} of {cover['seeds']} within the 95% interval")
    coverage = table(["seeds", "draws each", "within estimate ± 1.96 SE of AGQ-15", "share"],
                     ["---:", "---:", "---:", "---:"],
                     [[str(cover["seeds"]), str(cover["draws"]), str(cover["within_95_percent_interval"]),
                       f"{cover['within_95_percent_interval'] / cover['seeds']:.3f}"]])
    return cases, coverage


def recovery_table(layer):
    path = layer / "reports" / "recovery.json"
    if not path.exists():
        return "Not yet run: `just on-demand importance-em-recovery`."
    data = json.loads(path.read_text())
    blocks = []
    for case in data["cases"]:
        unit = "SE" if case["distance_scale"].startswith("the Laplace") else "chart units"
        rows = []
        for policy in ["mode_curvature", "moment_adaptation", "hybrid"]:
            runs = [run for run in case["runs"] if run["policy"] == policy]
            ok = [run for run in runs if "failed" not in run]
            stationary = sum(1 for run in ok if run["stop"] == "stationary")
            rms = sorted(run["rms_from_agq_in_standard_errors"] for run in ok)
            median = rms[len(rms) // 2] if rms else float("nan")
            rows.append([f"`{policy}`", str(len(runs)), str(len(runs) - len(ok)), str(stationary),
                         f"{median:.3f}", f"{rms[-1]:.3f}" if rms else "-",
                         f"{sorted(run['laplace_evaluations'] for run in ok)[len(ok) // 2]}" if ok else "-",
                         f"{sorted(run['draws_evaluated'] for run in ok)[len(ok) // 2]}" if ok else "-"])
        rows.append(["Laplace fit", "", "", "", f"{case['laplace_rms_from_agq_in_standard_errors']:.3f}", "", "", ""])
        others = {}
        for run in case["runs"]:
            if "failed" not in run and run["stop"] != "stationary":
                others.setdefault((run["stop"], run["policy"]), []).append(str(run["seed"]))
        stops = "; ".join(f"`{stop}`: `{policy}` seed{'s' if len(seeds) > 1 else ''} {', '.join(seeds)}"
                          for (stop, policy), seeds in sorted(others.items()))
        blocks.append(f"**{case['case']}** (distances in {case['distance_scale']}).\n\n" + table(
            ["policy", "seeds", "failed", "stationary", f"median rms distance ({unit})", f"largest ({unit})",
             "median Laplace evaluations", "median draws evaluated"],
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
            + (f"\n\nThe other stops, all at their last accepted iterate: {stops}." if stops else ""))
    head = f"Run at `{data['head'][:8]}`" + (" on a modified tree" if data.get("working_tree_dirty") else "") + ".\n\n"
    return head + "\n\n".join(blocks)


def nlmixr2_table(layer):
    path = layer / "reports" / "nlmixr2.json"
    if not path.exists():
        return "Not yet run: `just on-demand importance-em-nlmixr2` (needs R with nlmixr2)."
    data = json.loads(path.read_text())
    rows = []
    for policy in sorted({run["policy"] for run in data["mantra"]["importance_em"]}):
        runs = [run for run in data["mantra"]["importance_em"] if run["policy"] == policy]
        rms = sorted(run["rms_from_agq_in_standard_errors"] for run in runs)
        rows.append([f"MANTRA `importance-em`, `{policy}`", str(len(runs)), "0", f"{rms[len(rms) // 2]:.3f}",
                     f"{rms[0]:.3f} to {rms[-1]:.3f}"])
    for method in data["nlmixr2"]["methods"]:
        fits = [fit for fit in data["nlmixr2"]["fits"] if fit["method"] == method]
        ok = [fit for fit in fits if "failed" not in fit]
        rms = sorted(fit["rms_from_agq_in_standard_errors"] for fit in ok)
        rows.append([f"nlmixr2est `{method}`", str(len(fits)), str(len(fits) - len(ok)),
                     f"{rms[len(rms) // 2]:.3f}" if rms else "-",
                     f"{rms[0]:.3f} to {rms[-1]:.3f}" if rms else "-"])
    rows.append(["MANTRA Laplace fit", "", "", f"{data['mantra']['laplace_rms_from_agq_in_standard_errors']:.3f}", ""])
    versions = ", ".join(f"{name} {version}" for name, version in data["versions"].items())
    settings = []
    for method, values in data["nlmixr2"]["settings_in_force"].items():
        shown = ", ".join(f"`{k}` {json.dumps(v)}" for k, v in values.items())
        settings.append(f"- `{method}`: {shown}")
    rules = data["mantra"]["rules"]
    head = (f"Run at `{data['head'][:8]}`" + (" on a modified tree" if data.get("working_tree_dirty") else "")
            + f" with {versions}.\n\n")
    return (head + table(["method", "seeds", "failed", "median rms distance from AGQ-7 (Laplace SE)", "range"],
                         ["---", "---:", "---:", "---:", "---"], rows)
            + "\n\nWhat nlmixr2 ran with, read back from its control objects:\n\n" + "\n".join(settings)
            + f"\n\nWhat MANTRA ran with: {rules['draws']} starting draws, a Student's t proposal, ascent "
              f"alpha {rules['ascent']['alpha']}, beta {rules['ascent']['beta']}, tolerance {rules['ascent']['tolerance']}, "
              f"up to {rules['iterations']} iterates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "importance_em"
    report = json.loads((layer / "reports" / "evidence.json").read_text())
    path, seeds = exact_em_tables(report["exact_em"])
    cases, coverage = diagnostics_tables(report["diagnostics"])
    render(layer / "README.md", {
        "exact_em_path": path,
        "exact_em_seeds": seeds,
        "exact_em_threads": threads_table(report["exact_em"]["thread_invariance"]),
        "ascent": ascent_table(report["ascent"]),
        "nonlinear": nonlinear_tables(report["nonlinear"]),
        "diagnostics": cases,
        "coverage": coverage,
        "recovery": recovery_table(layer),
        "nlmixr2": nlmixr2_table(layer),
    }, args.check, "python3 validation/scripts/render_importance_em.py")


if __name__ == "__main__":
    main()
