#!/usr/bin/env python3
"""Merge allocator-instrumented sidecars into uninstrumented timing reports."""

import json
import pathlib
import sys


def load(path):
    with path.open() as stream:
        return json.load(stream)


def write(path, value):
    with path.open("w", newline="\n") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def merge_large_scale(root):
    timing_path = root / "validation/large_scale/reports/large_scale_validation_benchmark.json"
    memory_path = root / "validation/large_scale/reports/large_scale_memory.json"
    if not timing_path.exists() or not memory_path.exists():
        return
    timing = load(timing_path)
    memory = load(memory_path)
    timing["method"]["memory_measurement"] = memory["method"]["memory_measurement"]

    memory_scaling = {entry["threads"]: entry for entry in memory["scaling_sweep"]}
    for entry in timing["scaling_sweep"]:
        measured = memory_scaling.get(entry["threads"])
        if measured is None:
            continue
        entry["evaluation_memory"] = measured["evaluation_memory"]
        entry["closure_memory"] = measured["closure_memory"]
        entry["closure_report_memory"] = measured["closure_report_memory"]

    memory_optimizers = {entry["optimizer"]: entry for entry in memory["optimizer_scaling"]}
    for entry in timing["optimizer_scaling"]:
        measured = memory_optimizers.get(entry["optimizer"])
        if measured is None:
            continue
        entry["single_core_memory"] = measured["single_core_memory"]
        entry["parallel_memory"] = measured["parallel_memory"]

    memory_regimes = {entry["regime"]: entry for entry in memory["robustness_regimes"]}
    for entry in timing["robustness_regimes"]:
        measured = memory_regimes.get(entry["regime"])
        if measured is not None:
            entry["memory"] = measured["memory"]

    write(timing_path, timing)
    write(root / "validation/parallel/reports/parallel_scaling_report.json", timing)
    memory_path.unlink()
    parallel_sidecar = root / "validation/parallel/reports/parallel_scaling_memory.json"
    if parallel_sidecar.exists():
        parallel_sidecar.unlink()


def merge_optimizer_scaling(root):
    timing_path = root / "validation/optimizer_scaling/reports/optimizer_scaling_benchmark.json"
    memory_path = root / "validation/optimizer_scaling/reports/optimizer_scaling_memory.json"
    if not timing_path.exists() or not memory_path.exists():
        return
    timing = load(timing_path)
    memory = load(memory_path)
    timing["memory_measurement"] = memory["memory_measurement"]
    memory_tiers = {tier["tier"]: tier for tier in memory["tiers"]}
    for tier in timing["tiers"]:
        measured = {
            entry["optimizer"]: entry
            for entry in memory_tiers[tier["tier"]]["optimizers"]
        }
        for entry in tier["optimizers"]:
            entry["memory"] = measured[entry["optimizer"]]["memory"]
    write(timing_path, timing)
    memory_path.unlink()


def merge_adjoint_gradient_backend_round2(root):
    timing_path = (
        root / "validation/adjoint_laplace/reports/gradient_backend_optimizer_scaling_round2.json"
    )
    memory_path = (
        root
        / "validation/adjoint_laplace/reports/gradient_backend_optimizer_scaling_round2_memory.json"
    )
    if not timing_path.exists() or not memory_path.exists():
        return
    timing = load(timing_path)
    memory = load(memory_path)
    timing["memory_measurement"] = memory["memory_measurement"]
    memory_tiers = {tier["tier"]: tier for tier in memory["tiers"]}
    for tier in timing["tiers"]:
        memory_tier = memory_tiers.get(tier["tier"])
        if memory_tier is None:
            # Not every tier is necessarily memory-instrumented (issue #89 round 2 skips its
            # D=19 tier for memory — see the round-2 example's module docs for why).
            continue
        measured = {
            (entry["optimizer"], entry.get("backend")): entry
            for entry in memory_tier["optimizers"]
        }
        for entry in tier["optimizers"]:
            match = measured.get((entry["optimizer"], entry.get("backend")))
            if match is not None and "memory" in match:
                entry["memory"] = match["memory"]
    write(timing_path, timing)
    memory_path.unlink()


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    merge_large_scale(root)
    merge_optimizer_scaling(root)
    merge_adjoint_gradient_backend_round2(root)
    print("Merged peak Rust-heap measurements into benchmark reports.")


if __name__ == "__main__":
    main()
