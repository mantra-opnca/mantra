#!/usr/bin/env python3
"""Stage 0 measurements of `mantra-ui` (issue #189): off-screen runs over declared workloads.

Builds the release binaries, runs `mantra-ui --headless --script --measure` over three workloads
(the golden bundle; the largest committed events document with its model; a live fit's progress
stream, produced here with `mantra fit --progress-file`), reads each run's measurement file and
peak RSS (`/usr/bin/time -l` on macOS, `-v` elsewhere), and writes
validation/tui/reports/stage0_measurements.json, stamped with the revision (issue #279).

    python3 validation/scripts/tui_stage0_measure.py [ROOT]
"""

import json
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402

TERMINAL = "140x45"
SCRIPT = ",".join([
    "tab", "down", "up", "enter", "tab", "tab", "tab",            # focus ring, details
    "palette", "type:subject next", "enter",                     # a subject
    "palette", "type:plot fit", "enter", "right", "right", "left",  # the trace and its cursor
    "palette", "type:plot timeline", "enter",
    "palette", "type:events", "enter", "down", "down", "pagedown", "pageup",
    "palette", "type:plot observations", "enter", "char:l", "char:l",
    "resize:80x24", "resize:140x45",
    "tick", "tick", "tick", "tick", "tick",                      # idle: nothing redraws
])


def run(cmd, cwd, **kwargs):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True, **kwargs)


def hardware():
    if platform.system() == "Darwin":
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        cores = subprocess.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True).stdout.strip()
        return f"{brand} ({cores} cores), macOS {platform.mac_ver()[0]}"
    return f"{platform.processor() or platform.machine()}, {platform.system()} {platform.release()}"


def measure(root, binary, name, paths, out_dir):
    measure_path = out_dir / f"{name}.json"
    time_cmd = ["/usr/bin/time", "-l"] if platform.system() == "Darwin" else ["/usr/bin/time", "-v"]
    cmd = time_cmd + [str(binary), "--headless", TERMINAL, "--theme", "none", "--script", SCRIPT, "--measure", str(measure_path), *map(str, paths)]
    completed = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    if completed.returncode != 0:
        sys.exit(f"{name}: mantra-ui failed:\n{completed.stderr}")
    rss = None
    for line in completed.stderr.splitlines():
        if "maximum resident set size" in line.lower():
            digits = re.findall(r"\d+", line)
            if digits:
                value = int(digits[0])
                rss = value / (1024 * 1024) if platform.system() == "Darwin" else value / 1024
    report = json.loads(measure_path.read_text())
    report.pop("frames_detail", None)
    report["workload"] = " + ".join(Path(p).name for p in paths)
    report["peak_rss_mib"] = rss
    return report


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    run(["cargo", "build", "--release", "-p", "mantra-tui", "-p", "mantra-cli"], root)
    ui = root / "target/release/mantra-ui"
    mantra = root / "target/release/mantra"
    reports = root / "validation/tui/reports"
    reports.mkdir(parents=True, exist_ok=True)
    runs = {}
    with tempfile.TemporaryDirectory(prefix="mantra-tui-measure-") as scratch:
        scratch = Path(scratch)
        runs["golden_bundle"] = measure(root, ui, "golden_bundle", [root / "validation/run-bundle/golden_bundle"], scratch)
        runs["large_events"] = measure(
            root, ui, "large_events",
            [root / "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
             root / "validation/large_scale/fixtures/sparse_multidose_study.events.json"],
            scratch,
        )
        feed = scratch / "fit.progress.jsonl"
        run([
            str(mantra), "fit",
            str(root / "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json"),
            str(root / "validation/large_scale/fixtures/sparse_multidose_study.events.json"),
            "--max-iterations", "20", "--output", str(scratch / "fit.json"),
            "--progress", "on", "--progress-format", "jsonl", "--progress-file", str(feed),
            "--progress-interval", "250ms", "--verbosity", "verbose",
        ], root)
        runs["live_fit_feed"] = measure(root, ui, "live_fit_feed", [feed], scratch)
        runs["live_fit_feed"]["workload"] = "progress stream of a 20-iteration fit on sparse_multidose_study"
        # The monitor over that feed, as a text screenshot beside the committed ones.
        dumped = run([str(ui), "--headless", TERMINAL, "--theme", "none", "--dump", "--frames", "1", str(feed)], root).stdout
        (root / "validation/tui/assets/live-monitor.txt").write_bytes(dumped.encode())
    report = {
        "schema_version": "mantra.tui-stage0-measurements/v1alpha1",
        "terminal": TERMINAL,
        "hardware": hardware(),
        "script_actions": SCRIPT.count(",") + 1,
        "runs": runs,
    }
    stamp(report, root)
    (reports / "stage0_measurements.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps({name: {k: v for k, v in r.items() if k != "workload"} for name, r in runs.items()}, indent=2))


if __name__ == "__main__":
    main()
