"""A job's result is the command's result (issue #189, Stage 2; `docs/job-contract.md`).

Runs each workload five ways and hashes what every way wrote:

    cli        the command run directly, as `validation/cli_progress` runs it
    job        `mantra job submit --wait`: the detached supervisor runs it with the live feed injected
    monitored  the same, with `mantra-ui --headless` tailing the job directory while the command runs
    r          `mantra::mantra_job_submit(wait = TRUE)` from an R session (the package's own supervisor
               start, the same `mantra` executable through MANTRA_CLI)
    project    `mantra project submit --wait` of a step, then `project materialize` of the run record
               (bundle-writing workloads only)

Every file of a bundle but `manifest.json` (which records the bundle id, the time and the argv) is
hashed, and a `--output` result is hashed whole. The report says, per workload and mode, what ran,
what it wrote and whether every mode wrote the same bytes.

    python3 validation/scripts/jobs_byte_identity.py [ROOT]
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402

BASIC = "validation/basic/fixtures"
ORAL = "fixtures"
WORKLOADS = {
    "fit (8 iterations, bundle)": {
        "argv": ["fit", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
                 "--max-iterations", "8", "--no-uncertainty"],
        "result": "bundle",
        "model": f"{BASIC}/simple_initial.model.json",
        "events": f"{BASIC}/simple_population.events.json",
        "step_args": ["--max-iterations", "8", "--no-uncertainty"],
    },
    "simulate (20 replicates, output)": {
        "argv": ["simulate", f"{ORAL}/one_compartment_oral.model.json", f"{ORAL}/one_compartment_oral.events.json",
                 "--replicates", "20", "--seed", "11"],
        "result": "output",
    },
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes_of(result_kind, path):
    """Every file of a bundle but its manifest, or the one output file, by name."""
    if result_kind == "output":
        return {path.name: sha256(path)} if path.is_file() else {}
    out = {}
    for file in sorted(path.rglob("*")):
        if file.is_file() and file.name != "manifest.json":
            out[file.relative_to(path).as_posix()] = sha256(file)
    return out


def run(command, cwd, env=None, check=True):
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    seconds = time.perf_counter() - started
    if check and completed.returncode != 0:
        raise SystemExit(f"{' '.join(str(c) for c in command)}\n{completed.stdout}\n{completed.stderr}")
    return completed, seconds


def result_flag(kind, path):
    return ["--bundle", str(path)] if kind == "bundle" else ["--output", str(path)]


def mode_cli(root, binary, workload, scratch):
    target = scratch / ("bundle" if workload["result"] == "bundle" else "result.json")
    _, seconds = run([binary, *workload["argv"], *result_flag(workload["result"], target)], root)
    return {"ran": True, "seconds": round(seconds, 3), "hashes": hashes_of(workload["result"], target)}


def mode_job(root, binary, workload, scratch):
    jobs = scratch / "jobs"
    target = scratch / ("bundle" if workload["result"] == "bundle" else "result.json")
    completed, seconds = run(
        [binary, "job", "submit", "--jobs-root", str(jobs), "--wait", "--",
         *workload["argv"], *result_flag(workload["result"], target)], root)
    status = json.loads(completed.stdout)
    return {"ran": True, "seconds": round(seconds, 3), "job_state": status["state"],
            "feed_last_event": (status.get("progress") or {}).get("last", {}).get("event"),
            "hashes": hashes_of(workload["result"], target)}


def mode_monitored(root, binary, ui, workload, scratch):
    jobs = scratch / "jobs"
    target = scratch / ("bundle" if workload["result"] == "bundle" else "result.json")
    started = time.perf_counter()
    completed, _ = run(
        [binary, "job", "submit", "--jobs-root", str(jobs), "--",
         *workload["argv"], *result_flag(workload["result"], target)], root)
    status = json.loads(completed.stdout)
    job_dir = Path(status["directory"])
    measure = scratch / "monitor.json"
    # The workspace tails the job directory off-screen while the command runs: 160 frames at the
    # loop's 50 ms idle tick is about eight seconds, longer than either workload.
    monitor = subprocess.Popen(
        [ui, "--headless", "120x40", "--frames", "160", "--dump", "--measure", str(measure), str(job_dir)],
        cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    attached, _ = run([binary, "job", "attach", str(job_dir)], root, check=False)
    final = json.loads(attached.stdout)
    dump, _ = monitor.communicate(timeout=120)
    seconds = time.perf_counter() - started
    frames = json.loads(measure.read_text()) if measure.exists() else {}
    last_screen = dump.strip().splitlines()
    return {"ran": True, "seconds": round(seconds, 3), "job_state": final["state"],
            "monitor_exit": monitor.returncode,
            "monitor_frames": frames.get("frames"),
            "monitor_redraws": frames.get("redraws"),
            "monitor_saw_outcome": any("completed" in line for line in last_screen),
            "hashes": hashes_of(workload["result"], target)}


def r_available(root, binary):
    """Whether Rscript and the mantra package are there, and the package's CLI version."""
    if shutil.which("Rscript") is None:
        return False, "Rscript is not on PATH", None
    probe, _ = run(["Rscript", "-e", "cat(mantra::mantra_command_spec()$version)"], root, check=False)
    if probe.returncode != 0:
        return False, "the mantra R package is not installed (just check-r installs it)", None
    version = probe.stdout.strip()
    cli_version, _ = run([binary, "--version"], root)
    cli_version = cli_version.stdout.strip().split()[-1]
    if version != cli_version:
        return False, f"the R package was built from CLI {version}, this binary is {cli_version}", version
    return True, None, version


def mode_r(root, binary, workload, scratch, available):
    ok, reason, _ = available
    if not ok:
        return {"ran": False, "reason": reason}
    jobs = scratch / "jobs"
    target = scratch / ("bundle" if workload["result"] == "bundle" else "result.json")
    argv = [*workload["argv"], *result_flag(workload["result"], target)]
    quoted = ", ".join(json.dumps(a) for a in argv)
    script = (
        f"status <- mantra::mantra_job_submit(command = c({quoted}), jobs_root = {json.dumps(str(jobs))}, wait = TRUE); "
        "cat(status$state)"
    )
    env = dict(os.environ, MANTRA_CLI=str(binary))
    completed, seconds = run(["Rscript", "-e", script], root, env=env)
    return {"ran": True, "seconds": round(seconds, 3), "job_state": completed.stdout.strip().splitlines()[-1],
            "hashes": hashes_of(workload["result"], target)}


def mode_project(root, binary, workload, scratch):
    if workload["result"] != "bundle":
        return {"ran": False, "reason": "a step runs a bundle-writing command; this workload writes --output"}
    project = scratch / "project"
    started = time.perf_counter()
    run([binary, "project", "init", str(project), "--name", "jobs-evidence"], root)
    run([binary, "project", "add-model", "--project", str(project), workload["model"], "--name", "base"], root)
    run([binary, "project", "add-data", "--project", str(project), workload["events"], "--name", "trial"], root)
    run([binary, "project", "new-step", "--project", str(project), "--revision", "base",
         "--view", "trial", "--command", workload["argv"][0], "s1", "--", *workload["step_args"]], root)
    attempt, _ = run([binary, "project", "submit", "--step", str(project / "steps" / "s1"), "--wait"], root)
    attempt = json.loads(attempt.stdout)
    materialized = scratch / "materialized"
    run([binary, "project", "materialize", "--project", str(project), attempt["run_id"], "--bundle", str(materialized)], root)
    seconds = time.perf_counter() - started
    return {"ran": True, "seconds": round(seconds, 3), "job_state": attempt["execution"]["state"],
            "attempt_id": attempt["attempt_id"], "hashes": hashes_of("bundle", materialized)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "mantra-cli", "-p", "mantra-tui"], cwd=root, check=True)
    suffix = ".exe" if os.name == "nt" else ""
    binary = root / "target" / "release" / f"mantra{suffix}"
    ui = root / "target" / "release" / f"mantra-ui{suffix}"
    available = r_available(root, binary)
    workloads = []
    with tempfile.TemporaryDirectory(prefix="mantra-jobs-evidence-") as temp:
        temp = Path(temp)
        for index, (label, workload) in enumerate(WORKLOADS.items()):
            scratch = temp / f"w{index}"
            modes = {
                "cli": mode_cli(root, binary, workload, scratch / "cli"),
                "job": mode_job(root, binary, workload, scratch / "job"),
                "monitored": mode_monitored(root, binary, ui, workload, scratch / "monitored"),
                "r": mode_r(root, binary, workload, scratch / "r", available),
                "project": mode_project(root, binary, workload, scratch / "project"),
            }
            reference = modes["cli"]["hashes"]
            ran = [name for name, mode in modes.items() if mode["ran"]]
            identical = [name for name in ran if modes[name]["hashes"] == reference]
            workloads.append({
                "workload": label,
                "argv": workload["argv"],
                "result": workload["result"],
                "files_compared": len(reference),
                "modes": modes,
                "modes_ran": ran,
                "modes_identical": identical,
                "identical": bool(reference) and identical == ran,
            })
    report = {
        "schema_version": "mantra.jobs-byte-identity/v1",
        "machine": f"{platform.system()} {platform.machine()}",
        "cli_version": subprocess.run([binary, "--version"], capture_output=True, text=True).stdout.split()[-1],
        "r": {"available": available[0], "reason": available[1], "package_cli_version": available[2]},
        "workloads": workloads,
    }
    stamp(report, root)
    out = root / "validation" / "jobs" / "reports" / "byte_identity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    for workload in workloads:
        print(f"{workload['workload']}: {'identical' if workload['identical'] else 'DIFFERS'} across {workload['modes_identical']}")


if __name__ == "__main__":
    main()
