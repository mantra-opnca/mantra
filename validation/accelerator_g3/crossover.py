#!/usr/bin/env python3
"""Issues #425 and #88: where `mantra --device cuda` overtakes the same command on the host's threads.

Each cell runs one command of the shipped binary twice per device, `off` and `cuda`, in fresh
processes, and records each process's wall time, whether the two outputs are the same bytes once wall
times are removed, and the device's own account (items solved there, items left to the engine and
why). A cold time is the whole process; a warm one leaves out the device's start and compilation,
which the binary reports. Nothing is dropped: a cell that fails or times out is a row with its reason.

Standard library only, so that it runs on a machine with the binary and the fixtures alone.

Usage: crossover.py --mantra BIN --models DIR[;DIR] --work DIR --out FILE
                    (--protocol FILE --mode smoke|full |
                     [--subjects 32,256] [--draws 64,1024] [--workloads importance,simulate]
                     [--cases a,b] [--repeats 2] [--limit SECONDS])

A recorded run reads its cells, repeats and limit from the committed protocol; the free grid is for
exploring.
"""

import argparse
import copy
import json
import re
import subprocess
import time
from pathlib import Path

SOLVER = ["--generic-ode-solver-value-only", "tsit45_jet"]
RUN_FIELDS = re.compile(r"(seconds$|^threads$|^execution$)")


def population(events, subjects):
    """The document with its own subjects repeated, under new names, until there are `subjects`."""
    by_subject, order = {}, []
    for record in events["records"]:
        if record["subject"] not in by_subject:
            order.append(record["subject"])
        by_subject.setdefault(record["subject"], []).append(record)
    records, row = [], 0
    for index in range(subjects):
        for record in by_subject[order[index % len(order)]]:
            record = copy.deepcopy(record)
            record["subject"] = f"n{index:06d}"
            row += 1
            if "source_row" in record:
                record["source_row"] = row
            records.append(record)
    return {**events, "records": records}


def without_run_fields(value):
    if isinstance(value, dict):
        return {k: without_run_fields(v) for k, v in value.items() if not RUN_FIELDS.search(k)}
    if isinstance(value, list):
        return [without_run_fields(v) for v in value]
    return value


PROPOSAL = {"kind": "student_t", "degrees_of_freedom": 4.0}


def evaluation(draws):
    return {"seed": 54, "draws": draws, "proposal": PROPOSAL, "proposal_scale": 1.0,
            "minimum_effective_sample_size": 2.0, "population_updates": 0}


def command(workload, model, events, draws, work):
    """The command line of a workload, without its device and output."""
    if workload == "simulate":
        return ["simulate", model, events, "--replicates", str(draws)] + SOLVER
    rules = work / f"{workload}-{draws}.json"
    if workload == "importance":
        rules.write_bytes(json.dumps(evaluation(draws)).encode())
        return ["fit", model, events, "--optimizer", "importance-sampling", "--population-objective",
                "importance-sampling-continuous", "--importance-request", str(rules)] + SOLVER
    if workload == "importance-em":
        rules.write_bytes(json.dumps({
            "seed": 304, "draws": draws, "proposal": PROPOSAL, "proposal_scale": 1.0,
            "proposal_policy": {"kind": "mode_curvature"}, "iterations": 3,
            "ascent": {"alpha": 0.25, "beta": 0.25, "gamma": 0.05, "tolerance": 0.01,
                       "growth_divisor": 3, "maximum_draws": draws},
            "conditional_maximization_steps": 1, "failed_subject": "refuse_iteration",
            "final_evaluation": evaluation(draws)}).encode())
        return ["fit", model, events, "--optimizer", "importance-em", "--population-objective",
                "importance-sampling-em", "--importance-em-request", str(rules)] + SOLVER
    if workload == "npag":
        effects = random_effects(json.loads(Path(model).read_text()))
        rules.write_bytes(json.dumps({
            "box": {"lower": [-1.0] * effects, "upper": [1.0] * effects}, "initial_points": draws,
            "probes": 8, "grid": {"max_cycles": 3}, "shared": {"update": False}}).encode())
        return ["fit", model, events, "--optimizer", "npag", "--population-objective",
                "discrete-mixing-continuous", "--support-request", str(rules)] + SOLVER
    if workload == "cohort":
        protocol = Path(model).parent / "protocol.json"
        rules.write_bytes(json.dumps(cohort(json.loads(Path(model).read_text()),
                                           json.loads(protocol.read_text()), draws)).encode())
        return ["qsp", "cohort", model, str(protocol), str(rules),
                "--ledger", str(work / "ledger.ndjson")] + SOLVER
    raise SystemExit(f"no workload `{workload}`")


def random_effects(model):
    """How many random effects a package has."""
    return sum(len(block["effects"]) for block in model["scientific_model"]["random_effects"])


def cohort(model, protocol, candidates):
    """Candidates over the first six structural parameters, each a factor of five either way, and
    one rule on the first experiment's last output."""
    experiment = protocol["experiments"][0]
    output = experiment["outputs"][0]
    parameters = [p for p in model["scientific_model"]["parameters"]
                  if p["domain"] == "positive" and p.get("role") != "residual"][:6]
    return {"schema_version": "mantra.qsp-cohort-request/v1alpha1", "seed": 11,
            "candidates": candidates,
            "rules": [{"id": "not_negative", "experiment": experiment["id"],
                       "endpoint": output["endpoint"],
                       "read": {"kind": "at", "time": output["times"][-1]}, "lower": 0.0}],
            "axes": [{"parameter": p["id"], "unit": p["unit"]["symbol"], "lower": p["value"] / 5,
                      "upper": p["value"] * 5, "measure": {"kind": "uniform", "chart": "log"}}
                     for p in parameters]}


def run(binary, arguments, device, output, limit):
    start = time.perf_counter()
    try:
        done = subprocess.run([binary, "--device", device, *arguments, "--output", str(output)],
                              capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return {"seconds": limit, "failure": f"over the limit of {limit} s"}
    seconds = time.perf_counter() - start
    found = {"seconds": seconds}
    if done.returncode != 0:
        found["failure"] = done.stderr.strip()[-600:]
    account = re.search(r"(\d+) of (\d+) items solved on the device", done.stderr)
    if account:
        found["solved"], found["items"] = int(account[1]), int(account[2])
    started = re.search(r"started and compiled in ([\d.]+) s", done.stderr)
    if started:
        found["start_seconds"] = float(started[1])
    phases = re.search(
        r"([\d.]+) s before the solves, ([\d.]+) s in them, ([\d.]+) s after", done.stderr
    )
    if phases:
        found["phase_seconds"] = [float(value) for value in phases.groups()]
    left = re.findall(r"^  (\d+) on this machine's threads: (.*)$", done.stderr, re.M)
    if left:
        found["engine"] = {reason: int(items) for items, reason in left}
    return found


def declared(protocol, mode):
    """The protocol's cells in its order: (case, workload, subjects, draws)."""
    return [(block["case"], block["workload"], subjects, draws)
            for block in protocol[mode] for subjects, draws in block["cells"]]


def explored(a):
    return [(case, workload, subjects, draws)
            for case in a.cases.split(",") for subjects in map(int, a.subjects.split(","))
            for workload in a.workloads.split(",") for draws in map(int, a.draws.split(","))]


def directory_of(models, case):
    """The case's directory: under the first of `models` that has it, or a path of its own."""
    for root in models.split(";"):
        if (Path(root) / case / "model.json").exists():
            return Path(root) / case
    raise SystemExit(f"no case `{case}` under {models}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("mantra", "models", "work", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--subjects", default="32,256")
    parser.add_argument("--draws", default="64,1024")
    parser.add_argument("--workloads", default="importance,simulate")
    # A case is a directory of `--models`, or a path of its own (`neural_case.py` writes one).
    parser.add_argument("--cases", default="friberg-myelosuppression,indirect-response-type-1")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--limit", type=float, default=600)
    parser.add_argument("--protocol")
    parser.add_argument("--mode", choices=("smoke", "full"))
    a = parser.parse_args()
    if (a.protocol is None) != (a.mode is None):
        parser.error("--protocol and --mode go together")
    if a.protocol:
        protocol = json.loads(Path(a.protocol).read_text())
        a.repeats, a.limit = protocol["repeats"], protocol["cell_limit_seconds"]
        cells = declared(protocol, a.mode)
    else:
        cells = explored(a)
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    # One row a cell, appended as it ends: a run that stops goes on from where it was.
    done = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    known = {(r["case"], r["workload"], r["subjects"], r["draws"]) for r in done}
    for name, workload, subjects, draws in cells:
        directory = directory_of(a.models, name)
        case = directory.name
        if (case, workload, subjects, draws) in known:
            continue
        model = str(directory / "model.json")
        events = work / f"{case}-{subjects}.json"
        if not events.exists():
            source = json.loads((directory / "events.json").read_text())
            events.write_bytes(json.dumps(population(source, subjects)).encode())
        arguments = command(workload, model, str(events), draws, work)
        row = {"case": case, "workload": workload, "subjects": subjects, "draws": draws}
        outputs = {}
        for device in ("off", "cuda"):
            output = work / f"out-{device}.json"
            output.unlink(missing_ok=True)
            runs = [run(a.mantra, arguments, device, output, a.limit)
                    for _ in range(a.repeats)]
            row[device] = min(runs, key=lambda r: ("failure" in r, r["seconds"]))
            row[device]["all_seconds"] = [r["seconds"] for r in runs]
            if output.exists():
                outputs[device] = without_run_fields(json.loads(output.read_text()))
        row["same_bytes"] = (json.dumps(outputs["off"]) == json.dumps(outputs["cuda"])
                             if len(outputs) == 2 else None)
        warm = row["cuda"]["seconds"] - row["cuda"].get("start_seconds", 0.0)
        # A run that failed has no speed.
        ended = not any("failure" in row[device] for device in ("off", "cuda"))
        row["cold_ratio"] = row["off"]["seconds"] / row["cuda"]["seconds"] if ended else None
        row["warm_ratio"] = row["off"]["seconds"] / warm if ended else None
        with out.open("a", newline="\n") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"{case[:28]:28} {workload:13} {subjects:5} x {draws:6} off "
              f"{row['off']['seconds']:8.2f} cuda {row['cuda']['seconds']:8.2f} "
              + (f"cold x{row['cold_ratio']:.2f} warm x{row['warm_ratio']:.2f} " if ended else "")
              + f"same {row['same_bytes']} "
              + " | ".join(f"{d}: {row[d]['failure'][:160]}" for d in ("off", "cuda")
                           if "failure" in row[d]), flush=True)


if __name__ == "__main__":
    main()
