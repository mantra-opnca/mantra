#!/usr/bin/env python3
"""What live status costs a long command, and that it changes nothing (issue #76).

Runs three representative workloads with the release `mantra` binary, in four status modes:

    off      --progress off
    auto     no status flag, with stdout and stderr captured: the resolver turns status off
    file     --progress on --progress-format jsonl --progress-file F -v --progress-interval 250ms
    stderr   --progress on --progress-destination stderr -v --progress-interval 250ms (captured)

`file` and `stderr` are the most status the CLI will give: verbose, at the shortest interval. Each
workload runs `--repeats` times per mode, the modes interleaved in a rotating order, so drift of
the machine falls on every mode alike. Every run's result file is hashed: a mode that changed one
byte of a result would show here. Writes `validation/cli_progress/reports/cli_progress.json`,
stamped with the revision it ran at (issue #279).

    python3 validation/scripts/cli_progress_overhead.py [ROOT] [--repeats N]
"""

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402

LARGE = "validation/large_scale/fixtures/sparse_multidose_study"
BASIC = "validation/basic/fixtures"

WORKLOADS = {
    "fit (300 subjects, 56,401 records, 10 iterations)": [
        "fit", f"{LARGE}_initial.model.json", f"{LARGE}.events.json",
        "--max-iterations", "10", "--no-uncertainty", "--threads", "4",
    ],
    "simulate (300 subjects x 200 replicates)": [
        "simulate", f"{LARGE}.model.json", f"{LARGE}.events.json",
        "--replicates", "200", "--seed", "11", "--threads", "4",
    ],
    "information (Monte Carlo expected FIM, 2,000 replicates)": [
        "information", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
        "--kind", "monte_carlo_expected_fim", "--samples", "2000",
    ],
}

MODES = ("off", "auto", "file", "stderr")


def mode_flags(mode, status_file):
    verbose = ["--verbosity", "verbose", "--progress-interval", "250ms"]
    return {
        "off": ["--progress", "off"],
        "auto": [],
        "file": ["--progress", "on", "--progress-format", "jsonl",
                 "--progress-file", str(status_file), *verbose],
        "stderr": ["--progress", "on", "--progress-destination", "stderr", *verbose],
    }[mode]


def run(root, binary, args, mode, scratch, index):
    output = scratch / f"result-{mode}-{index}.json"
    status_file = scratch / f"status-{mode}-{index}.jsonl"
    command = [str(binary), *args, "--output", str(output), *mode_flags(mode, status_file)]
    started = time.perf_counter()
    done = subprocess.run(command, cwd=root, capture_output=True)
    elapsed = time.perf_counter() - started
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(command)} failed:\n{done.stderr.decode()}")
    if mode == "file":
        lines = status_file.read_text().splitlines()
    elif mode == "stderr":
        lines = done.stderr.decode().splitlines()
    else:
        lines = done.stderr.decode().splitlines() + done.stdout.decode().splitlines()
    snapshots = None
    if mode == "file":
        snapshots = sum(
            json.loads(line)["event"] in ("progress", "fit_iteration") for line in lines
        )
    return {
        "seconds": elapsed,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "status_lines": len(lines),
        "snapshot_events": snapshots,
        "longest_status_line_bytes": max((len(line.encode()) for line in lines), default=0),
    }


def summarize(runs):
    seconds = [run["seconds"] for run in runs]
    return {
        "median_seconds": statistics.median(seconds),
        "min_seconds": min(seconds),
        "max_seconds": max(seconds),
        "status_lines_max": max(run["status_lines"] for run in runs),
        "longest_status_line_bytes": max(run["longest_status_line_bytes"] for run in runs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary = root / "target" / "release" / "mantra"
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "mantra-cli"], cwd=root, check=True)
    workloads = []
    with tempfile.TemporaryDirectory(prefix="mantra-cli-progress-") as scratch:
        scratch = Path(scratch)
        for label, command in WORKLOADS.items():
            # One unrecorded run, so the first mode does not pay for a cold file cache.
            run(root, binary, command, "off", scratch, "warm")
            runs = {mode: [] for mode in MODES}
            for repeat in range(args.repeats):
                order = MODES[repeat % len(MODES):] + MODES[:repeat % len(MODES)]
                for mode in order:
                    runs[mode].append(run(root, binary, command, mode, scratch, repeat))
            hashes = {run["sha256"] for mode in MODES for run in runs[mode]}
            modes = {mode: summarize(runs[mode]) for mode in MODES}
            off = modes["off"]["median_seconds"]
            for mode in MODES:
                modes[mode]["median_ratio_to_off"] = modes[mode]["median_seconds"] / off
            workloads.append({
                "workload": label,
                "command": command,
                "results_identical": len(hashes) == 1,
                "result_sha256": sorted(hashes),
                "modes": modes,
                "runs": runs,
            })
            print(f"{label}: " + ", ".join(
                f"{mode} {modes[mode]['median_seconds']:.3f}s ({modes[mode]['median_ratio_to_off']:.3f}x)"
                for mode in MODES) + f"; identical: {len(hashes) == 1}")
    report = {
        "schema": "mantra.validation.cli-progress-overhead/v1",
        "repeats": args.repeats,
        "modes": {mode: mode_flags(mode, "F") for mode in MODES},
        "machine": {"system": platform.system(), "machine": platform.machine(),
                    "processor": platform.processor()},
        "workloads": workloads,
    }
    stamp(report, root)
    path = root / "validation" / "cli_progress" / "reports" / "cli_progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
