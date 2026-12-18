#!/usr/bin/env python3
"""The large-trial storage benchmark for projects (issue #291; the storage row of issue #274).

One project, built in a scratch directory:

1. A deterministic synthetic trial (`project_storage_payload.py`): a source CSV with a weight
   covariate and a creatinine clearance series, bound by `mantra bind-data` into a canonical event
   document of at least `--canonical-bytes` and its binding report.
2. `mantra project add-data --source --binding --report`: the four representations registered once.
3. A step, in a `manager-steps/` folder beside the project as an external project manager keeps
   it (`new-step --dir`), whose analysis is a three-point `explore` of the population objective (a
   small output over the whole dataset), and an ordinary `cp -R` of its `source/` before any run.
4. 100 completed run records: the first submitted through `mantra project submit --wait`, 97
   through the run phase of `crates/mantra-project/examples/storage_benchmark.rs` (the calls a
   submitted step makes, with the first run's outputs as templates), and two more submitted from
   copied steps, one edited (a new revision) and one not (the origin's revision reused), each with
   the manager ids its launcher would pass.
5. 100 copies of the step's `source/` with `cp -R`, after the runs, measured one by one; the same
   copy in a project whose data is the 2 KB fixture trial, for the dependence on `D`.
6. `project verify`, `project export`, `project materialize` of one run, `project import`.

Every `mantra` and example process is measured as it ends, before it is reaped: wall time, peak
resident memory (`ru_maxrss`) and the bytes it read from and wrote to the disk
(`proc_pid_rusage`'s `ri_diskio_bytesread` and `ri_diskio_byteswritten`, macOS; reads the page
cache served are not disk reads). The store is measured between phases by walking it: logical
bytes (file lengths) and allocated bytes (`st_blocks * 512`), by part (objects, manifests, jobs,
steps; the manager's folder apart). Writes `validation/project_storage/reports/storage_benchmark.json`, stamped with the
revision (issue #279).

    python3 validation/scripts/project_storage_benchmark.py [ROOT] [--canonical-bytes N]
        [--scratch DIR] [--keep] [--report PATH]
"""

import argparse
import ctypes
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

SCHEMA = "mantra.project-storage-benchmark/v1alpha1"
REPORT = "validation/project_storage/reports/storage_benchmark.json"
MODEL = "fixtures/one_compartment_oral.model.json"
SMALL_EVENTS = "fixtures/one_compartment_oral.events.json"
HELD_REQUEST = "validation/explore/fixtures/cl_held.request.json"
RUNS = 100
COPIES = 100
# Canonical bytes per source CSV byte for this payload, measured; the CSV is sized from it.
CANONICAL_PER_SOURCE = 7.5
SEED = 291


class RusageInfoV2(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
        "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
        "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time",
        "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
        "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten")]


LIBC = ctypes.CDLL(None, use_errno=True) if platform.system() == "Darwin" else None
P_PID, WEXITED, WNOWAIT = 1, 0x4, 0x20


def measured(command, cwd, env=None):
    """Runs `command` and measures it as it ends: wall seconds, peak RSS, disk bytes read and
    written. The child is waited for without being reaped, read, then reaped."""
    out = tempfile.TemporaryFile()
    err = tempfile.TemporaryFile()
    started = time.perf_counter()
    child = subprocess.Popen([str(c) for c in command], cwd=cwd, stdout=out, stderr=err, env=env)
    disk = {"disk_bytes_read": None, "disk_bytes_written": None}
    if LIBC is not None:
        siginfo = ctypes.create_string_buffer(256)
        if LIBC.waitid(P_PID, child.pid, siginfo, WEXITED | WNOWAIT) == 0:
            info = RusageInfoV2()
            if LIBC.proc_pid_rusage(child.pid, 2, ctypes.byref(info)) == 0:
                disk = {"disk_bytes_read": info.ri_diskio_bytesread,
                        "disk_bytes_written": info.ri_diskio_byteswritten}
    _, status, usage = os.wait4(child.pid, 0)
    seconds = time.perf_counter() - started
    child.returncode = os.waitstatus_to_exitcode(status)
    out.seek(0)
    err.seek(0)
    stdout, stderr = out.read().decode(), err.read().decode()
    if child.returncode != 0:
        sys.exit(f"`{' '.join(map(str, command))}` failed ({child.returncode}):\n{stderr}")
    peak = usage.ru_maxrss if platform.system() == "Darwin" else usage.ru_maxrss * 1024
    return stdout, {"seconds": round(seconds, 3), "peak_rss_bytes": peak, **disk}


def tree(path):
    """Logical and allocated bytes and the file count under `path`."""
    logical = allocated = files = 0
    if not path.exists():
        return {"logical_bytes": 0, "allocated_bytes": 0, "files": 0}
    for dirpath, _, names in os.walk(path):
        for name in names:
            st = os.lstat(os.path.join(dirpath, name))
            logical += st.st_size
            allocated += st.st_blocks * 512
            files += 1
    return {"logical_bytes": logical, "allocated_bytes": allocated, "files": files}


def store_size(project):
    parts = {part: tree(project / part) for part in ("objects", "manifests", "jobs", "steps")}
    rest_logical = tree(project)["logical_bytes"] - sum(p["logical_bytes"] for p in parts.values())
    total = tree(project)
    return {"total": total, **parts, "other_logical_bytes": rest_logical}


LARGE = 1 << 20


def objects(project):
    """The store's objects: every one of at least 1 MiB by digest, the rest counted."""
    sizes = [(path.name, path.stat().st_size) for path in (project / "objects/sha256").rglob("*")
             if path.is_file()]
    large = sorted(({"hex": h, "size_bytes": n} for h, n in sizes if n >= LARGE),
                   key=lambda o: (-o["size_bytes"], o["hex"]))
    small = [n for _, n in sizes if n < LARGE]
    return {"count": len(sizes), "logical_bytes": sum(n for _, n in sizes), "large": large,
            "small_count": len(small), "small_logical_bytes": sum(small),
            "largest_small_bytes": max(small, default=0)}


def filesystem(path):
    if platform.system() == "Darwin":
        done = subprocess.run(["stat", "-f", "%T", str(path)], capture_output=True, text=True)
        mount = subprocess.run(["df", str(path)], capture_output=True, text=True).stdout.splitlines()[-1].split()[0]
        info = subprocess.run(["diskutil", "info", mount], capture_output=True, text=True).stdout
        personality = next((l.split(":", 1)[1].strip() for l in info.splitlines() if "File System Personality" in l), None)
        return personality or done.stdout.strip()
    return subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True).stdout.strip()


def hardware():
    if platform.system() == "Darwin":
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        memory = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
        return f"{brand}, {memory >> 30} GiB, macOS {platform.mac_ver()[0]}"
    return f"{platform.processor() or platform.machine()}, {platform.system()} {platform.release()}"


class Benchmark:
    def __init__(self, root, scratch, canonical_bytes):
        self.root = root
        self.scratch = scratch
        self.canonical_bytes = canonical_bytes
        self.mantra = root / "target/release/mantra"
        self.example = root / "target/release/examples/storage_benchmark"
        self.project = scratch / "shared-mantra"
        self.steps = scratch / "manager-steps"
        self.phases = []
        self.growth = []
        self.env = {**os.environ, "MANTRA_CLI": str(self.mantra)}

    def mantra_json(self, *args, phase=None):
        stdout, cost = measured([self.mantra, *args], self.root, self.env)
        if phase is not None:
            self.phases.append({"phase": phase, **cost})
        text = stdout.strip()
        return (json.loads(text) if text.startswith(("{", "[")) else text), cost

    def checkpoint(self, runs, label):
        self.growth.append({"runs": runs, "label": label, **store_size(self.project),
                            "manager_steps": tree(self.steps)})

    def payload(self):
        data = self.scratch / "data"
        source_bytes = int(self.canonical_bytes / CANONICAL_PER_SOURCE * 1.02)
        stdout, cost = measured([sys.executable, self.root / "validation/scripts/project_storage_payload.py",
                                 data, "--source-bytes", source_bytes, "--seed", SEED], self.root)
        generated = json.loads(stdout)
        _, bind = measured([self.mantra, "bind-data", data / "source.csv", "--binding", data / "binding.json",
                            "--output", data / "events.json", "--report-output", data / "report.json"], self.root)
        sizes = {name: (data / file).stat().st_size for name, file in
                 (("source_csv", "source.csv"), ("binding_profile", "binding.json"),
                  ("binding_report", "report.json"), ("canonical_events", "events.json"))}
        digests = {}
        for name, file in (("source_csv", "source.csv"), ("binding_profile", "binding.json"),
                           ("binding_report", "report.json"), ("canonical_events", "events.json")):
            h = hashlib.sha256()
            with open(data / file, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            digests[name] = h.hexdigest()
        if sizes["canonical_events"] < self.canonical_bytes:
            sys.exit(f"the canonical document is {sizes['canonical_events']} bytes, under {self.canonical_bytes}")
        self.data = data
        return {"seed": SEED, "subjects": generated["subjects"], "source_rows": generated["rows"],
                "representations": sizes, "digests": digests, "generate": cost, "bind": bind}

    def register(self):
        p = str(self.project)
        self.mantra_json("project", "init", p, "--name", "storage-benchmark", phase="init")
        model, _ = self.mantra_json("project", "add-model", "--project", p, MODEL, "--name", "base", phase="add-model")
        added, _ = self.mantra_json("project", "add-data", "--project", p, self.data / "events.json",
                                    "--source", self.data / "source.csv", "--binding", self.data / "binding.json",
                                    "--report", self.data / "report.json", "--name", "trial", phase="add-data")
        self.revision = model["revision_id"]
        self.view = added["view"]["view_id"]
        self.checkpoint(0, "registered")
        request = self.scratch / "request.json"
        held = json.loads((self.root / HELD_REQUEST).read_text())
        held["design"]["points_per_axis"] = 3
        held.pop("summaries", None)
        request.write_bytes((json.dumps(held, indent=2) + "\n").encode())
        self.mantra_json("project", "new-step", "--project", p, "surface", "--revision", "base", "--view", "trial",
                         "--command", "explore", "--request", f"request={request}", "--dir", self.steps,
                         phase="new-step")
        self.step = self.steps / "surface"

    def copy(self, source_step, name):
        """`cp -R` of a step's `source/`, the copy boundary, into a new step: what it copied."""
        target = self.steps / name
        target.mkdir(parents=True)
        _, cost = measured(["cp", "-R", source_step / "source", target / "source"], self.root)
        return {"name": name, **tree(target / "source"), "seconds": cost["seconds"]}

    def submit(self, step, label, manager=()):
        before = store_size(self.project)
        attempt, cost = self.mantra_json("project", "submit", "--step", step, "--wait", *manager,
                                         phase=f"submit {label}")
        after = store_size(self.project)
        run = self.mantra_json("project", "show", "--project", str(self.project), attempt["run_id"])[0]["manifest"]
        analysis = self.mantra_json("project", "show", "--project", str(self.project), attempt["analysis_id"])[0]["manifest"]
        return {"label": label, "attempt_id": attempt["attempt_id"], "execution": attempt["execution"]["state"],
                "run_id": attempt["run_id"], "revision_id": analysis["model"],
                "external": attempt.get("external"),
                "events_digest": run["events"]["digest"]["hex"],
                "objects_logical_delta": after["objects"]["logical_bytes"] - before["objects"]["logical_bytes"],
                "manifests_logical_delta": after["manifests"]["logical_bytes"] - before["manifests"]["logical_bytes"],
                "jobs_logical_delta": after["jobs"]["logical_bytes"] - before["jobs"]["logical_bytes"],
                "allocated_delta": after["total"]["allocated_bytes"] - before["total"]["allocated_bytes"],
                **cost}

    def library_runs(self, first, count, templates):
        stdout, cost = measured([self.example, "--project", self.project, "--revision", self.revision,
                                 "--view", self.view, "--events", self.data / "events.json",
                                 "--policy", self.step / "source/runtime-policy.json",
                                 "--request", templates["request"], "--report", templates["report"],
                                 "--points", templates["points"], "--first", first, "--count", count], self.root)
        runs = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        self.phases.append({"phase": f"runs {first}..{first + count - 1}", "runs": count, **cost})
        return runs

    def templates(self, run_id):
        run, _ = self.mantra_json("project", "show", "--project", str(self.project), run_id)
        run = run["manifest"]
        out = {}
        for artifact in run["artifacts"]:
            hexd = artifact["digest"]["hex"]
            out[artifact["name"]] = self.project / "objects/sha256" / hexd[:2] / hexd
        return out

    def run(self):
        report = {"payload": self.payload()}
        self.register()
        report["copy_before_runs"] = self.copy(self.step, "copy-000")
        first_cli = self.submit(self.step, "step")
        self.checkpoint(1, "one submitted run")
        templates = self.templates(first_cli["run_id"])
        library = []
        for first, count, total in ((1, 9, 10), (10, 40, 50), (50, 48, 98)):
            library += self.library_runs(first, count, templates)
            self.checkpoint(total, f"{total} runs")
        copies = [self.copy(self.step, f"copy-{i:03d}") for i in range(1, COPIES + 1)]
        report["copies"] = copies
        edited = self.steps / "copy-001/source/model.json"
        model = json.loads(edited.read_text())
        model["scientific_model"]["parameters"][0]["value"] *= 1.1
        edited.write_bytes((json.dumps(model, indent=2) + "\n").encode())
        cli = [first_cli,
               self.submit(self.steps / "copy-001", "edited copy", ("--manager", "generic", "--manager-step", "copy-001")),
               self.submit(self.steps / "copy-002", "unchanged copy", ("--manager", "generic", "--manager-step", "copy-002"))]
        self.checkpoint(RUNS, f"{RUNS} runs, {COPIES + 1} copies")
        report["cli_submissions"] = cli
        report["library_runs"] = {"count": len(library),
                                  "seconds": [round(r["seconds"], 4) for r in library]}
        report["receipts"] = {name: sorted(p.name for p in (self.steps / name / "output").glob("*"))
                              for name in ("surface", "copy-001", "copy-002", "copy-003")}
        verification, _ = self.mantra_json("project", "verify", "--project", str(self.project), phase="verify")
        export_dir = self.scratch / "archive"
        self.mantra_json("project", "export", "--project", str(self.project), "--archive", export_dir, phase="export")
        bundle_dir = self.scratch / "standalone"
        self.mantra_json("project", "materialize", "--project", str(self.project), first_cli["run_id"],
                         "--bundle", bundle_dir, phase="materialize")
        imported = self.scratch / "imported"
        self.mantra_json("project", "import", "--archive", export_dir, "--into", imported, phase="import")
        report["verification"] = {"valid": verification.get("valid"),
                                  "payload_states": count_states(verification)}
        report["exports"] = {"archive": tree(export_dir), "standalone_bundle": tree(bundle_dir),
                             "imported_project": tree(imported)}
        report["objects"] = objects(self.project)
        report["small_data_copy"] = self.small_data_copy()
        report["phases"] = self.phases
        report["growth"] = self.growth
        return report

    def small_data_copy(self):
        """The same step in a project whose data is the 2 KB fixture trial: its copy, for `D`."""
        project = self.scratch / "small-project"
        steps = self.scratch / "small-steps"
        p = str(project)
        self.mantra_json("project", "init", p, "--name", "small")
        self.mantra_json("project", "add-model", "--project", p, MODEL, "--name", "base")
        self.mantra_json("project", "add-data", "--project", p, SMALL_EVENTS, "--name", "trial")
        self.mantra_json("project", "new-step", "--project", p, "surface", "--revision", "base", "--view", "trial",
                         "--command", "explore", "--request", f"request={self.scratch / 'request.json'}",
                         "--dir", steps)
        target = steps / "copy-000"
        target.mkdir(parents=True)
        measured(["cp", "-R", steps / "surface/source", target / "source"], self.root)
        return {"data_bytes": (self.root / SMALL_EVENTS).stat().st_size, **tree(target / "source")}


def count_states(verification):
    counts = {}
    for payload in verification.get("payloads", []):
        state = payload.get("state", {})
        word = state.get("state") if isinstance(state, dict) else state
        counts[word] = counts.get(word, 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--canonical-bytes", type=int, default=1 << 30)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--report", default=REPORT)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    report = {"schema_version": SCHEMA}
    stamp(report, root)
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "mantra-cli", "-p", "mantra-project",
                    "--example", "storage_benchmark"], cwd=root, check=True)
    scratch = Path(tempfile.mkdtemp(prefix="mantra-storage-", dir=args.scratch))
    try:
        bench = Benchmark(root, scratch, args.canonical_bytes)
        report.update({"hardware": hardware(), "filesystem": filesystem(scratch),
                       "canonical_bytes_requested": args.canonical_bytes, "runs": RUNS, "copies": COPIES})
        report.update(bench.run())
    finally:
        if not args.keep:
            shutil.rmtree(scratch, ignore_errors=True)
    out = root / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
