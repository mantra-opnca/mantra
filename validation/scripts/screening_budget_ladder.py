#!/usr/bin/env python3
"""The fit-budget ladder of the population screening campaign (issue #50).

On simpler-truth data a nested superset's optimum lies on the subset's boundary (a peripheral
volume walking to infinity, a random-effect variance collapsing), and the fourth full campaign
found such a superset still unconverged at the request's 40-iteration budget, which blocks the
decision under `population_screening_policy/2`. This script asks whether a longer budget converges
it: it runs the study at the highest information level of the full tier, for the scenarios whose
truth is the nested subset, once per budget, and records what every extension candidate's fit says
at its stop, beside the truth candidate's own fit (which converges at 40 and must not move).

    python3 validation/scripts/screening_budget_ladder.py [ROOT] [--budgets 40,100,200,400]
                                                           [--scratch DIR] [--keep-dumps]

It reads `validation/population_screening/protocol.json`, writes one scratch protocol per budget
(the request's `max_iterations` is the only field that differs; no limit, seed or scenario setting
changes), runs `target/release/examples/population_screening_study --mode full` on each with
`MANTRA_SCREENING_STUDY_DUMP` set, and writes
`validation/population_screening/reports/budget_ladder.json`, stamped with the revision
(`evidence_provenance.py`). The scratch runs are never the campaign's report: `limits_apply` is
false in them and they are deleted unless `--keep-dumps` is given.
"""

import argparse
import collections
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = Path("validation") / "population_screening"
SCHEMA = "mantra.population-screening-budget-ladder/v1"
# The scenarios whose truth is a nested subset of another candidate in the space, at the full
# tier's highest information level (the cell the recovery floors are held at).
SCENARIOS = ("iv_truth_1cmt", "iiv_truth_no_ka", "residual_truth_proportional", "negative_3cmt_on_1cmt")
DEFAULT_BUDGETS = (40, 100, 200, 400)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS))
    parser.add_argument("--scratch", default=None, help="where the scratch protocols, studies and dumps go")
    parser.add_argument("--keep-dumps", action="store_true")
    parser.add_argument("--output", default=None, help="the report path (default: the layer's reports/budget_ladder.json)")
    return parser.parse_args()


def highest_information(tier):
    return max(tier["information"], key=lambda i: (i["subjects"] * i["samples"], i["subjects"]))


def scratch_protocol(protocol, budget, information):
    """The campaign's protocol with one cell, the ladder's scenarios and this budget."""
    out = json.loads(json.dumps(protocol))
    out["request"]["max_iterations"] = budget
    out["tiers"]["full"] = {
        "replicates": protocol["tiers"]["full"]["replicates"],
        "information": [information],
        "scenarios": [s for s in protocol["tiers"]["full"]["scenarios"] if s in SCENARIOS],
    }
    return out


def run_study(root, protocol_path, study_path, dump_dir):
    binary = root / "target" / "release" / "examples" / "population_screening_study"
    if not binary.exists():
        sys.exit(f"{binary} is not built: cargo build --release -p mantra-screening --example population_screening_study")
    env = dict(os.environ, MANTRA_SCREENING_STUDY_DUMP=str(dump_dir))
    subprocess.run(
        [str(binary), "--mode", "full", "--protocol", str(protocol_path), "--output", str(study_path)],
        cwd=root, env=env, check=True,
    )


def fit_record(entry):
    """What a candidate's ledger record says of its fit at the stop, or None where it was not fitted."""
    output = entry["stages"]["objective"].get("output")
    if not output:
        return None
    fit = output["fit"]
    uncertainty = (output.get("uncertainty") or {}).get("output") or {}
    spectrum = uncertainty.get("metric_spectrum") or {}
    accuracy = spectrum.get("accuracy") or {}
    estimates = {p["id"]: p["estimate"] for p in (output.get("comparison_result") or {}).get("parameters", [])}
    return {
        "converged": fit["converged"],
        "stopped_at_noise_floor": fit["stopped_at_noise_floor"],
        "unconverged_stop": fit.get("unconverged_stop"),
        "meets_gate": fit["converged"] and not fit["stopped_at_noise_floor"],
        "iterations": fit["iterations"],
        "objective": fit["objective"],
        "metric_outcome": spectrum.get("outcome"),
        "numerically_zero": spectrum.get("numerically_zero"),
        "null_coordinates": null_coordinates(spectrum),
        "fitted_gradient_norm": accuracy.get("fitted_gradient_norm"),
        "reference_gradient_norm": accuracy.get("reference_gradient_norm"),
        "uncertainty_qualified": (uncertainty.get("qualification") or {}).get("qualified"),
        "estimates": estimates,
    }


def null_coordinates(spectrum):
    """The chart coordinate carrying most of each numerically-zero direction, by name."""
    names = spectrum.get("parameters") or []
    out = []
    for direction in spectrum.get("directions") or []:
        if direction.get("sign") != "numerically_zero":
            continue
        vector = direction["vector"]
        index = max(range(len(vector)), key=lambda i: abs(vector[i]))
        out.append({"coordinate": names[index], "weight": abs(vector[index])})
    return out


def added_parameters(extension, truth):
    return sorted(set(extension["estimates"]) - set(truth["estimates"]))


def summarize(records, added):
    """Counts over replicates for one extension at one budget; medians of the added parameters."""
    fitted = [r for r in records if r is not None]
    n = len(records)
    count = lambda key: sum(1 for r in fitted if r[key])  # noqa: E731
    medians = {}
    for name in added:
        values = [r["estimates"][name] for r in fitted if name in r["estimates"]]
        if values:
            medians[name] = statistics.median(values)
    return {
        "replicates": n,
        "fitted": len(fitted),
        "converged": count("converged"),
        "stopped_at_noise_floor": count("stopped_at_noise_floor"),
        "meets_gate": count("meets_gate"),
        "rank_deficient": sum(1 for r in fitted if r["numerically_zero"]),
        "unconverged_stops": dict(sorted(collections.Counter(r["unconverged_stop"] for r in fitted if r["unconverged_stop"]).items())),
        "uncertainty_qualified": sum(1 for r in fitted if r["uncertainty_qualified"]),
        "mean_iterations": statistics.fmean(r["iterations"] for r in fitted) if fitted else None,
        "max_fitted_gradient_norm": max((r["fitted_gradient_norm"] for r in fitted if r["fitted_gradient_norm"] is not None), default=None),
        "added_parameter_medians": medians,
        "null_coordinates": sorted({c["coordinate"] for r in fitted for c in r["null_coordinates"]}),
    }


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    protocol = json.loads((layer / "protocol.json").read_text())
    budgets = [int(b) for b in args.budgets.split(",")]
    information = highest_information(protocol["tiers"]["full"])
    scratch = Path(args.scratch) if args.scratch else Path(tempfile.mkdtemp(prefix="screening-budget-ladder-"))
    scratch.mkdir(parents=True, exist_ok=True)

    per_budget = {}
    for budget in budgets:
        directory = scratch / f"budget_{budget}"
        directory.mkdir(parents=True, exist_ok=True)
        protocol_path = directory / "protocol.json"
        protocol_path.write_bytes((json.dumps(scratch_protocol(protocol, budget, information), indent=1) + "\n").encode())
        study_path = directory / "study.json"
        dump_dir = directory / "dump"
        print(f"== budget {budget}", flush=True)
        run_study(root, protocol_path, study_path, dump_dir)
        per_budget[budget] = (json.loads(study_path.read_text()), dump_dir)

    scenarios = []
    for scenario_id in [s for s in protocol["tiers"]["full"]["scenarios"] if s in SCENARIOS]:
        truth_tuple = next(s["truth_tuple"] for s in protocol["scenarios"] if s["id"] == scenario_id)
        cells = []
        truth_cl_by_budget = {}
        for budget in budgets:
            study, dump_dir = per_budget[budget]
            scenario = next(s for s in study["scenarios"] if s["id"] == scenario_id)
            cell = scenario["cells"][0]
            rows = cell["replicates"]
            truth_cl_by_budget[budget] = [r["truth_cl"] for r in rows]
            by_extension = {}
            truth_records = []
            for row in rows:
                name = f"{scenario_id}_{information['subjects']}x{information['samples']}_{row['replicate']}.json"
                report = json.loads((dump_dir / name).read_text())
                truth_id = row["truth_candidate"]
                truth = next(e for e in report["ledger"] if e["candidate_id"] == truth_id)
                truth_record = fit_record(truth)
                truth_records.append(truth_record)
                for entry in report["ledger"]:
                    if entry["candidate_id"] == truth_id:
                        continue
                    record = fit_record(entry)
                    key = entry["candidate_id"]
                    by_extension.setdefault(key, {"mechanisms": entry["mechanisms"], "records": [], "added": set()})
                    by_extension[key]["records"].append(record)
                    if record is not None and truth_record is not None:
                        by_extension[key]["added"].update(added_parameters(record, truth_record))
            extensions = []
            for candidate, ext in sorted(by_extension.items()):
                added = sorted(ext["added"])
                extensions.append({
                    "candidate": candidate,
                    "mechanisms": ext["mechanisms"],
                    "added_parameters": added,
                    "summary": summarize(ext["records"], added),
                    "replicates": [
                        {"replicate": i, **({} if r is None else {
                            k: v for k, v in r.items() if k != "estimates"
                        }), "added_estimates": None if r is None else {a: r["estimates"].get(a) for a in added}}
                        for i, r in enumerate(ext["records"])
                    ],
                })
            cells.append({
                "budget": budget,
                "truth": summarize(truth_records, []),
                "truth_converged": sum(1 for r in rows if r["truth_converged"]),
                "extensions": extensions,
            })
        scenarios.append({
            "id": scenario_id,
            "truth_tuple": truth_tuple,
            "truth_fit_identical_across_budgets": all(
                truth_cl_by_budget[b] == truth_cl_by_budget[budgets[0]] for b in budgets
            ),
            "cells": cells,
        })

    report = {
        "schema_version": SCHEMA,
        "information": information,
        "replicates": protocol["tiers"]["full"]["replicates"],
        "budgets": budgets,
        "request": {k: v for k, v in protocol["request"].items() if k != "max_iterations"},
        "campaign_budget": protocol["request"]["max_iterations"],
        "scenarios": scenarios,
    }
    evidence_provenance.stamp(report, root)
    output = Path(args.output) if args.output else layer / "reports" / "budget_ladder.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {output}")
    if not args.keep_dumps and not args.scratch:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
