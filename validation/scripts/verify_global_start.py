#!/usr/bin/env python3
"""Asserts what `validation/global_start/README.md` (and its smoke slice) states (issue #306).

    python3 validation/scripts/verify_global_start.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

FAILURES = []


def claim(condition, message):
    if not condition:
        FAILURES.append(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "global_start"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())

    claim(study["mode"] == args.mode and oracle["mode"] == args.mode, "the reports are of another tier")
    # The independent oracle re-derived every update, and none differed.
    claim(oracle["passed"] and not oracle["failures"], f"the oracle failed: {oracle['failures'][:3]}")
    for kind in ("cma_update", "cma_sampling", "cma_refusal", "cma_ipop", "gage_breeding", "gage_diversity",
                 "gage_pool", "gage_injection", "gage_reinsertion", "gage_hypermutation", "gage_archive",
                 "gage_initial", "gage_pilot", "gage_reinitial", "ess_child", "ess_walk", "ess_refset",
                 "ess_prune_generations", "ess_stagnation_generations", "ess_walk_improvements",
                 "coop_streams", "coop_sync", "coop_exchange", "coop_received", "coop_threshold_halvings",
                 "coop_reconfigured", "coop_fill_generations"):
        claim(oracle["checks"].get(kind, 0) > 0, f"the oracle ran no {kind} check")
    # Results are bitwise the same on one and four threads.
    for row in study["thread_invariance"]:
        claim(row["identical"], f"{row['optimizer']} differs between thread counts")
    # On S3 every search, polished by rtr, reaches the reference minimum and converges; no two
    # polished fits at one point are called alternative optima.
    for arm in study["s3"]["arms"]:
        claim(arm["reaches_reference"] and arm["converged"], f"S3 {arm['optimizer']} did not reach the reference")
        for p in arm["polished"]:
            claim(p["failure"] is None, f"S3 {arm['optimizer']}: a polish fit failed: {p['failure']}")
    # Unpolished, a search is its own estimator: its result is its best candidate, no local step
    # runs, and it is converged only on a declared stop test.
    for arm in study["s3"]["unpolished"]:
        claim(arm["objective"] == arm["search_best"], f"unpolished {arm['optimizer']}: the result is not the best candidate")
        claim(arm["local_iterations"] == 0, f"unpolished {arm['optimizer']}: a local optimizer ran")
        claim(arm["converged"] == (arm["stop"] in ("objective_flat", "sigma_collapsed")),
              f"unpolished {arm['optimizer']}: converged does not follow the stop")
    # CMA-ES with IPOP reaches a global minimum in every run on every analytic surface the smoke
    # tier holds; no run's budget is exceeded. Over the full tier's twenty seeds a two-dimensional
    # run that misses ends on its budget below the Rastrigin's best local minimum (0.995, amplitude
    # 10): inside the global basin, never converged to another minimum.
    for row in study["analytic"]:
        for run in row["runs"]:
            claim(run["evaluated"] <= row["budget"], f"{row['surface']} {row['algorithm']}: budget exceeded")
        if row["algorithm"] == "cma_es_ipop" and row["dimension"] == 2:
            if args.mode == "smoke":
                claim(row["runs_finding_the_global_minimum"] == len(row["runs"]),
                      f"{row['surface']}: cma_es_ipop missed the global minimum in a run")
            for run in row["runs"]:
                if run["best"] > 0.05:
                    claim(run["stop"] == "budget_exhausted" and run["best"] < 0.995,
                          f"{row['surface']}: a cma_es_ipop run missed the global basin, not only its budget")

    pilot_path = layer / "reports" / "comparison_pilot.json"
    if args.mode == "full" and pilot_path.exists():
        pilot = json.loads(pilot_path.read_text())
        # The visual pilot's successes (a converged fit within 0.01 of the reference), per box and arm,
        # and the fixtures each arm misses.
        misses = {("near", "direct"): {"s3", "calibration_tier2", "tcl_viral"},
                  ("near", "sobol_multistart"): set(), ("near", "cma_ipop"): set(),
                  ("near", "gage_full"): {"tcl_viral", "emax_turnover"},
                  ("wide", "sobol_multistart"): {"emax_turnover"},
                  ("wide", "cma_ipop"): {"full_tmdd", "emax_turnover"},
                  ("wide", "gage_full"): {"full_tmdd", "tcl_viral", "emax_turnover"},
                  ("wide", "direct"): {"calibration_tier2", "full_tmdd", "emax_turnover", "tcl_viral_censored"}}
        wall = {}
        for (scenario, arm), expected in misses.items():
            found = set()
            for name, fixture in pilot["fixtures"].items():
                result = next(a for a in fixture["scenarios"][scenario]["arms"] if a["arm"] == arm)["result"]
                wall[(scenario, arm)] = wall.get((scenario, arm), 0) + result.get("wall_seconds", 0)
                if not result.get("success"):
                    found.add(name)
            claim(found == expected, f"pilot {scenario} {arm} misses {sorted(found)}, the page says {sorted(expected)}")
        emax = {a["arm"]: a["result"] for a in pilot["fixtures"]["emax_turnover"]["scenarios"]["wide"]["arms"]}
        claim(emax["gage_full"]["converged"] is False or emax["gage_full"]["gap"] > 1, "pilot: gage reached Emax wide")
        claim(min(r["gap"] for r in emax.values()) > 200, "pilot: an arm came within 200 nats of Emax's optimum, wide")
        near_gage = next(a for a in pilot["fixtures"]["emax_turnover"]["scenarios"]["near"]["arms"]
                         if a["arm"] == "gage_full")["result"]
        claim(near_gage["gap"] < 1e-6 and not near_gage["converged"], "pilot: gage on Emax near is not the stated case")
        claim(pilot["fixtures"]["tcl_viral_censored"]["scenarios"]["wide"]["arms"][0]["result"].get("objective") is None,
              "pilot: direct rtr evaluated the censored viral fixture at the wide box's centre")
        claim(wall[("wide", "sobol_multistart")] < min(wall[("wide", "gage_full")], wall[("wide", "cma_ipop")]),
              "pilot: the multistart was not the faster in the wide box")
        work = {arm: sum(next(a for a in f["scenarios"]["wide"]["arms"] if a["arm"] == arm)["result"]["work"]
                         for f in pilot["fixtures"].values()) for arm in ("sobol_multistart", "gage_full", "cma_ipop")}
        claim(work["sobol_multistart"] < min(work["gage_full"], work["cma_ipop"]),
              "pilot: the searches spent less work than the multistart in the wide box")

    analysis_path = layer / "reports" / "comparison.json"
    if args.mode == "full" and analysis_path.exists():
        analysis = json.loads(analysis_path.read_text())
        wide = analysis.get("wide")
        claim(wide is not None, "the wide-box confirmation is missing from comparison.json")
        if wide:
            pooled = wide["pooled"]
            # The counts, differences and intervals the page states, on the 41 boxes every arm ran.
            claim(wide["boxes"] == 41 and wide["planned_boxes"] == 48 and wide["partial_boxes"] == ["emax_turnover/1"],
                  "wide: the boxes run are not the page's")
            for arm, k, low, high, ratio in (("gage_full", 13, -0.45, -0.11, 1.25), ("cma_ipop", 14, -0.43, -0.08, 1.25)):
                row = pooled[arm]
                claim(row["successes"] == k and row["multistart_successes"] == 25 and row["paired"]["n"] == 41,
                      f"wide {arm}: successes are not the page's")
                claim(row["paired"]["interval"][1] < 0 and low <= row["paired"]["interval"][0] and row["paired"]["interval"][1] <= high,
                      f"wide {arm}: the interval is not wholly below zero as stated")
                claim(row["median_work_ratio"] <= ratio and row["passes"] is False, f"wide {arm}: work or verdict differs")
            claim((pooled["gage_full"]["paired"]["only_candidate"], pooled["cma_ipop"]["paired"]["only_candidate"]) == (2, 3)
                  and pooled["gage_full"]["paired"]["only_control"] == 14 == pooled["cma_ipop"]["paired"]["only_control"],
                  "wide: the discordant boxes are not the page's")
            rates = {(r["fixture"], r["arm"]): r["successes"] for r in wide["arms"]}
            stated = {("tcl_viral", "multistart"): 5, ("tcl_viral", "gage_full"): 0, ("tcl_viral", "cma_ipop"): 0,
                      ("tcl_viral_censored", "multistart"): 5, ("tcl_viral_censored", "cma_ipop"): 2,
                      ("tcl_viral_censored", "gage_full"): 1, ("full_tmdd", "multistart"): 3,
                      ("full_tmdd", "gage_full"): 1, ("full_tmdd", "cma_ipop"): 1, ("s3", "cma_ipop"): 8,
                      ("s3", "multistart"): 8}
            for key, k in stated.items():
                claim(rates.get(key) == k, f"wide {key}: {rates.get(key)} successes, the page says {k}")
            claim(all(rates.get(("calibration_tier2", arm)) in (3, 4) for arm in ("direct", "multistart", "gage_full", "cma_ipop")),
                  "wide: calibration tier 2 is not the stated draw")
            claim(all(rates.get(("emax_turnover", arm), 0) == 0 for arm in ("direct", "multistart", "gage_full", "cma_ipop")),
                  "wide: an arm solved an Emax box")
            claim(analysis["recommendation"]["recommended"] is None, "wide: a search was recommended")
            claim(all("not_run" in v for v in (analysis["ablation"], analysis["stage_6"])),
                  "the gage-only phases ran though no gage arm passed")

    prover_path = layer / "reports" / "scale_separation.json"
    if args.mode == "full" and prover_path.exists():
        prover = json.loads(prover_path.read_text())["fixtures"]
        proven = {(name, parameter) for name, entry in prover.items()
                  for parameter, verdict in entry["parameters"].items() if "proven" in verdict}
        claim(proven == {("one_compartment_k_v", "V")}, f"prover: proven scales are {sorted(proven)}, the page says only (k, V)'s V")
        claim(all(len(entry["parameters"]) > 0 for entry in prover.values()), "prover: a fixture has no structural parameter")

    if FAILURES:
        for failure in FAILURES:
            print(f"FAILED: {failure}", file=sys.stderr)
        sys.exit(1)
    print(f"global start ({args.mode}): every stated claim holds")


if __name__ == "__main__":
    main()
