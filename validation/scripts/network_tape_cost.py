#!/usr/bin/env python3
"""Issue #425: time whole gradients and short fits whose `generic_ode` tape calls a network, the
tape walked and compiled as loops over the weights, under
`validation/kernel_program/network_protocol.json`.

Builds the release `mantra` and the `network_tape_cost` example of `mantra-kernel-jit`, which
asserts that every timed gradient is the walk's bit for bit. Writes
`validation/kernel_program/reports/network_tape_cost.json`. `--quick OUT` runs the two smallest
networks once and writes OUT instead, for looking at the figure before a recorded run;
`--binaries DIR` takes `mantra` and `network_tape_cost` from DIR and builds nothing (with
`--quick` only).

    python3 validation/scripts/network_tape_cost.py ROOT [--quick OUT [--binaries DIR]]
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import neural_fit_scaling_evidence as networks  # noqa: E402
import neural_prediction_evidence as scenario  # noqa: E402
from kernel_program_cost import cpu  # noqa: E402

STUDY = "validation/kernel_program"
FIT_ARMS = {"compiled": {}, "higher_order_walked": {"MANTRA_KERNEL_JIT_MAX_OPERATIONS": "1"},
            "no_jit": {"MANTRA_KERNEL_JIT": "off"}}


def gradient(binary, model, events, entry, repeats, threads, budget):
    """One arm's walked and compiled times, and the peak resident sets of a process of each."""
    command = [binary, "--model", model, "--events", events, "--arm", entry["arm"], "--higher-order",
               entry["stepper"], "--threads", threads]
    results = []
    for extra in (["--repeats", repeats], ["--repeats", 1, "--walked"]):
        out, _, error = networks.run([*command, *extra], timeout=budget["timeout_seconds"],
                                     memory_budget=budget["memory_budget_bytes"])
        if error:
            return {"status": "failed", "error": error}
        results.append(json.loads(out))
    result, walked = results
    if not result["calls_in_program"]:
        raise SystemExit(f"{model.name} {entry['arm']} {entry['stepper']}: no call ran compiled: {result['closed']}")
    result["status"] = "ok"
    result["walked_peak_rss_bytes"] = walked["peak_rss_bytes"]
    return result


def fit(mantra, model, events, prior, declared, threads):
    """Each arm's wall time, its report the same bytes in every arm."""
    seconds, reports, statistics = {}, {}, None
    for arm, settings in FIT_ARMS.items():
        command = [str(mantra), "fit", str(model), str(events), "--optimizer", declared["optimizer"],
                   "--max-iterations", str(declared["max_iterations"]), "--threads", str(threads),
                   "--population-prior", str(prior)]
        start = time.monotonic()
        done = subprocess.run(command, env={**os.environ, **settings}, capture_output=True, text=True)
        seconds[arm] = time.monotonic() - start
        if done.returncode:
            raise SystemExit(f"{' '.join(command)}: {done.stderr[-2000:]}")
        reports[arm] = done.stdout
        if arm == "compiled":
            done = subprocess.run(command, env={**os.environ, "MANTRA_KERNEL_JIT": "stats"}, capture_output=True,
                                  text=True, check=True)
            statistics = [line for line in done.stderr.splitlines() if line.startswith("kernel JIT higher-order")]
    if len(set(reports.values())) != 1:
        raise SystemExit(f"{model.name}: a fit's report moved with how its tapes ran")
    report = json.loads(reports["compiled"])
    return {"seconds": seconds, "statistics": statistics, "iterations": len(report["iterations"]),
            "objective": report["objective"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--quick")
    parser.add_argument("--binaries")
    args = parser.parse_args()
    if args.binaries and not args.quick:
        parser.error("--binaries is for --quick: a recorded run builds what it times")
    root = Path(args.root).resolve()
    protocol_bytes = (root / STUDY / "network_protocol.json").read_bytes()
    workload = json.loads(protocol_bytes)["workload"]
    declared = json.loads((root / "validation/neural_fit_scaling/predeclared_in_rhs.json").read_text())
    if args.binaries:
        mantra, binary = Path(args.binaries) / "mantra", Path(args.binaries) / "network_tape_cost"
    else:
        subprocess.run(["cargo", "build", "--release", "-q", "-p", "mantra-cli", "--bin", "mantra"], check=True, cwd=root)
        subprocess.run(["cargo", "build", "--release", "-q", "-p", "mantra-kernel-jit", "--example",
                        "network_tape_cost"], check=True, cwd=root)
        mantra, binary = root / "target/release/mantra", root / "target/release/examples/network_tape_cost"
    networks.MANTRA = scenario.MANTRA = mantra
    fits = workload["fits"]
    tiers, effects, repeats = workload["tiers"], workload["random_effects"], workload["repeats"]
    if args.quick:
        tiers, effects, repeats, fits = ["i33", "i67"], [1], 1, {**fits, "tiers": ["i33"], "subjects": 4, "threads": [1],
                                                                 "random_effects": 1, "max_iterations": 3}
    gradients, fitted = [], []
    begun = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        def package(tier, q, subjects):
            model, events = folder / f"{tier}q{q}.model.json", folder / f"{tier}q{q}n{subjects}.events.json"
            if not model.exists():
                networks.in_rhs_model(model, declared["tiers"][tier]["hidden"], q, declared)
            if not events.exists():
                networks.in_rhs_events(model, events, declared, tier, q, subjects)
            return model, events

        for entry in workload["gradients"]:
            for tier in (tier for tier in entry["tiers"] if tier in tiers):
                for q in effects:
                    subjects = 2 if args.quick else entry["subjects"]
                    result = gradient(binary, *package(tier, q, subjects), entry, repeats, workload["threads"],
                                      workload["budget"])
                    gradients.append({"tier": tier, "weights": declared["tiers"][tier]["weights"], "random_effects": q,
                                      "stepper": entry["stepper"], **result, "arm": entry["arm"]})
                    print(tier, q, entry["arm"], entry["stepper"], result["status"], f"{time.monotonic() - begun:.0f} s",
                          file=sys.stderr, flush=True)
        for tier in fits["tiers"]:
            model, events = package(tier, fits["random_effects"], fits["subjects"])
            prior = folder / f"{tier}.prior.json"
            networks.weight_prior(model, prior, declared["fits"]["weight_prior_sd"], "FLUX_")
            for threads in fits["threads"]:
                fitted.append({"tier": tier, "weights": declared["tiers"][tier]["weights"], "threads": threads,
                               "subjects": fits["subjects"], **fit(mantra, model, events, prior, fits, threads)})
                print(tier, "fit", threads, f"{time.monotonic() - begun:.0f} s", file=sys.stderr, flush=True)
    report = {
        "issue": 425,
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "machine": {"cpu": cpu(), "logical_cores": os.cpu_count(), "system": platform.system(),
                    "state": "a personal machine, not idle; the fastest of the repeats is kept"},
        "quick": bool(args.quick),
        "bitwise": "every timed gradient equals the walk's, asserted in the binary; every fit's report is the same bytes",
        "gradients": gradients,
        "fits": fitted,
        "study_seconds": time.monotonic() - begun,
    }
    evidence_provenance.stamp(report, root)
    out = Path(args.quick) if args.quick else root / STUDY / "reports/network_tape_cost.json"
    out.write_bytes((json.dumps(report, indent=1, sort_keys=True) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
