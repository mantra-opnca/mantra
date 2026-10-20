"""Detached jobs on Windows (issue #292; `docs/job-contract.md` section 3).

Measures, on the machine it runs on, what the Windows supervisor promises:

    submitter_killed        the process that submitted a job (with --wait) is killed; the job runs on
    terminal_closed         the submitter runs inside a kill-on-close job object that allows breakaway,
                            as a terminal or IDE holds its children, and the job object is closed
    terminal_forbids_breakaway
                            the same with a job object that forbids breakaway: the supervisor cannot
                            leave it, ends with it, and the job reads `unknown` until reconciled
    cancel_tree             a cancelled command that started processes of its own: every process of
                            the tree is gone and the exit record says the job was cancelled
    supervisor_killed       the supervisor alone is killed: the job reads `unknown`, the command runs
                            on (the job object is not kill-on-close, as on unix) until reconciled
    byte_identity           the two workloads of `validation/jobs` run directly and as jobs (and as a
                            project step, and from R where the package is installed), hashed

Every process the arms start is ended before the script returns.

    python3 validation/scripts/jobs_windows_detachment.py [ROOT]
"""

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402
import jobs_byte_identity as identity  # noqa: E402

REPORT = Path("validation/jobs/reports/windows_detachment.json")
BASIC = "validation/basic/fixtures"
# Long enough to outlive every step of an arm (about 15 s in release), short enough to finish on
# its own afterwards.
LONG = ["information", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
        "--kind", "monte_carlo_expected_fim", "--samples", "3000"]
# A command that is still computing when it is cancelled.
UNENDING = ["information", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
            "--kind", "monte_carlo_expected_fim", "--samples", "2000000"]

CREATE_NEW_CONSOLE = 0x00000010
CREATE_SUSPENDED = 0x00000004
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9


class IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in
                ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]


class BasicLimits(ctypes.Structure):
    _fields_ = [("per_process_user_time", ctypes.c_longlong), ("per_job_user_time", ctypes.c_longlong),
                ("limit_flags", wintypes.DWORD), ("minimum_working_set", ctypes.c_size_t),
                ("maximum_working_set", ctypes.c_size_t), ("active_process_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t), ("priority_class", wintypes.DWORD),
                ("scheduling_class", wintypes.DWORD)]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", BasicLimits), ("io", IoCounters), ("process_memory_limit", ctypes.c_size_t),
                ("job_memory_limit", ctypes.c_size_t), ("peak_process_memory", ctypes.c_size_t),
                ("peak_job_memory", ctypes.c_size_t)]


def kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    return k


def terminal_job(breakaway):
    """A job object as a terminal holds its children in: kill-on-close, breakaway allowed or not."""
    k = kernel32()
    job = k.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW")
    limits = ExtendedLimits()
    limits.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | (JOB_OBJECT_LIMIT_BREAKAWAY_OK if breakaway else 0)
    if not k.SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                                     ctypes.byref(limits), ctypes.sizeof(limits)):
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject")
    return k, job


def start_in_job(k, job, command, cwd, env=None):
    """Starts `command` suspended, places it in `job`, then resumes it: nothing it starts escapes the
    job except by breakaway."""
    process = subprocess.Popen(command, cwd=cwd, env=env, creationflags=CREATE_SUSPENDED | CREATE_NEW_CONSOLE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not k.AssignProcessToJobObject(job, int(process._handle)):
        process.kill()
        raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject")
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess(int(process._handle))
    return process


def alive(pid):
    out = subprocess.run(["tasklist", "/NH", "/FO", "CSV", "/FI", f"PID eq {pid}"],
                         capture_output=True, text=True).stdout
    return f'"{pid}"' in out


def descendants(pid):
    """Every process whose parent chain reaches `pid`, by the system's own table."""
    rows = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId) $($_.Name)\" }"],
        capture_output=True, text=True).stdout.split("\n")
    children = {}
    names = {}
    for row in rows:
        parts = row.strip().split(" ", 2)
        if len(parts) == 3 and parts[0].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
            names[int(parts[0])] = parts[2]
    found, frontier = [], [pid]
    while frontier:
        for child in children.get(frontier.pop(), []):
            if child not in found and child != pid:
                found.append(child)
                frontier.append(child)
    return [{"pid": p, "name": names.get(p)} for p in found]


def kill(pid, tree=False):
    subprocess.run(["taskkill", "/F", *(["/T"] if tree else []), "/PID", str(pid)], capture_output=True)


def mantra(binary, root, *args, env=None):
    done = subprocess.run([str(binary), *args], cwd=root, env=env, capture_output=True, text=True)
    return done


def status(binary, root, jobs, job_id):
    return json.loads(mantra(binary, root, "job", "status", job_id, "--jobs-root", str(jobs)).stdout)


def wait_for(binary, root, jobs, wanted, limit=60.0, job_id=None):
    """The status of the one job under `jobs` (or `job_id`) once its state is in `wanted`."""
    started = time.monotonic()
    while time.monotonic() - started < limit:
        ids = [job_id] if job_id else [p.name for p in jobs.iterdir()] if jobs.exists() else []
        for one in ids:
            if (jobs / one / "request.json").exists():
                report = status(binary, root, jobs, one)
                if report["state"] in wanted:
                    return report
        time.sleep(0.2)
    raise SystemExit(f"no job under {jobs} reached {wanted} within {limit} s")


def outcome(report):
    exit_record = report.get("exit") or {}
    return {"state": report["state"], "supervisor_alive": report.get("supervisor_alive"),
            "outcome": exit_record.get("outcome"), "cancelled": exit_record.get("cancelled"),
            "result_present": report.get("result_present")}


def arm_submitter_killed(binary, root, scratch):
    jobs, output = scratch / "jobs", scratch / "information.json"
    submitter = subprocess.Popen([str(binary), "job", "submit", "--jobs-root", str(jobs), "--wait", "--",
                                  *LONG, "--output", str(output)], cwd=root, creationflags=CREATE_NEW_CONSOLE,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    running = wait_for(binary, root, jobs, {"running"})
    supervisor = running["supervisor"]["supervisor_pid"]
    kill(submitter.pid)
    submitter.wait()
    survived = alive(supervisor)
    ended = wait_for(binary, root, jobs, {"completed", "failed", "partial", "unknown", "cancelled"}, 300)
    return {"submitter_ended": submitter.poll() is not None, "supervisor_alive_after": survived,
            **outcome(ended)}


def arm_terminal(binary, root, scratch, breakaway):
    jobs, output = scratch / "jobs", scratch / "information.json"
    k, job = terminal_job(breakaway)
    submitter = start_in_job(k, job, [str(binary), "job", "submit", "--jobs-root", str(jobs), "--wait", "--",
                                      *LONG, "--output", str(output)], root)
    running = wait_for(binary, root, jobs, {"running"})
    supervisor = running["supervisor"]["supervisor_pid"]
    child = running["supervisor"]["child_pid"]
    log = (jobs / running["request"]["job_id"] / "supervisor.log").read_text()
    k.CloseHandle(job)  # the terminal closes
    submitter.wait(timeout=30)
    time.sleep(1.0)
    result = {"breakaway_allowed": breakaway, "supervisor_log_notes_no_breakaway": "does not allow breakaway" in log,
              "supervisor_alive_after": alive(supervisor), "command_alive_after": alive(child)}
    if breakaway:
        ended = wait_for(binary, root, jobs, {"completed", "failed", "partial", "unknown", "cancelled"}, 300)
        result.update(outcome(ended))
    else:
        unknown = wait_for(binary, root, jobs, {"unknown"}, 30)
        result.update(outcome(unknown))
        job_id = unknown["request"]["job_id"]
        reconcile = mantra(binary, root, "job", "reconcile", job_id, "--jobs-root", str(jobs),
                           "--reason", "the terminal's job object was closed")
        after = status(binary, root, jobs, job_id)
        result["reconciled"] = reconcile.returncode == 0
        result["after_reconcile"] = outcome(after)
    return result


def arm_cancel_tree(binary, root, scratch):
    """The command is started through a launcher that first starts a process of its own, so the
    command's tree is three processes: the launcher, its sleeper and `mantra`."""
    jobs, output = scratch / "jobs", scratch / "information.json"
    scratch.mkdir(parents=True, exist_ok=True)
    launcher = scratch / "mantra-launcher.cmd"
    launcher.write_bytes((
        "@echo off\r\n"
        "if \"%1\"==\"supervise-job\" (\r\n  \"%MANTRA_REAL%\" %*\r\n  exit /b %errorlevel%\r\n)\r\n"
        "start \"\" /b ping -n 600 127.0.0.1 >nul\r\n"
        "\"%MANTRA_REAL%\" %*\r\n"
    ).encode())
    env = dict(os.environ, MANTRA_CLI=str(launcher), MANTRA_REAL=str(binary))
    submitted = mantra(binary, root, "job", "submit", "--jobs-root", str(jobs), "--",
                       *UNENDING, "--output", str(output), env=env)
    if submitted.returncode != 0:
        raise SystemExit(submitted.stderr)
    running = wait_for(binary, root, jobs, {"running"})
    job_id = running["request"]["job_id"]
    supervisor = running["supervisor"]["supervisor_pid"]
    child = running["supervisor"]["child_pid"]
    tree = []
    started = time.monotonic()
    while time.monotonic() - started < 20:
        tree = descendants(child)
        if any(p["name"] == "PING.EXE" or p["name"].lower() == "ping.exe" for p in tree) and \
                any(p["name"].lower() == "mantra.exe" for p in tree):
            break
        time.sleep(0.2)
    tree_pids = [child, *[p["pid"] for p in tree]]
    before = {pid: alive(pid) for pid in tree_pids}
    cancelled_at = time.monotonic()
    cancelled = json.loads(mantra(binary, root, "job", "cancel", job_id, "--jobs-root", str(jobs), "--wait").stdout)
    seconds = time.monotonic() - cancelled_at
    time.sleep(0.5)
    after = {pid: alive(pid) for pid in tree_pids}
    for pid in tree_pids:
        kill(pid)
    return {"tree": [{"pid": child, "name": "cmd.exe (the launcher)"}, *tree],
            "alive_before_cancel": sum(before.values()), "alive_after_cancel": sum(after.values()),
            "supervisor_alive_after": alive(supervisor), "cancel_seconds": round(seconds, 2),
            "output_written": output.exists(), **outcome(cancelled)}


def arm_supervisor_killed(binary, root, scratch):
    jobs, output = scratch / "jobs", scratch / "information.json"
    submitted = mantra(binary, root, "job", "submit", "--jobs-root", str(jobs), "--",
                       *UNENDING, "--output", str(output))
    if submitted.returncode != 0:
        raise SystemExit(submitted.stderr)
    running = wait_for(binary, root, jobs, {"running"})
    job_id = running["request"]["job_id"]
    supervisor = running["supervisor"]["supervisor_pid"]
    child = running["supervisor"]["child_pid"]
    kill(supervisor)
    time.sleep(0.5)
    unknown = status(binary, root, jobs, job_id)
    command_alive = alive(child)
    reconcile = mantra(binary, root, "job", "reconcile", job_id, "--jobs-root", str(jobs),
                       "--reason", "the supervisor was killed")
    after = status(binary, root, jobs, job_id)
    kill(child, tree=True)
    return {**outcome(unknown), "command_alive_after": command_alive, "reconciled": reconcile.returncode == 0,
            "after_reconcile": {**outcome(after), "lost_reason": ((after.get("exit") or {}).get("outcome") or {}).get("reason")}}


def byte_identity(root, binary, ui, scratch):
    available = identity.r_available(root, binary)
    workloads = []
    for index, (label, workload) in enumerate(identity.WORKLOADS.items()):
        where = scratch / f"w{index}"
        modes = {
            "cli": identity.mode_cli(root, binary, workload, where / "cli"),
            "job": identity.mode_job(root, binary, workload, where / "job"),
            "monitored": identity.mode_monitored(root, binary, ui, workload, where / "monitored"),
            "r": identity.mode_r(root, binary, workload, where / "r", available),
            "project": identity.mode_project(root, binary, workload, where / "project"),
        }
        reference = modes["cli"]["hashes"]
        same = [m for m, v in modes.items() if v["ran"] and v["hashes"] == reference]
        ran = [m for m, v in modes.items() if v["ran"]]
        workloads.append({"workload": label, "result": workload["result"], "files_compared": len(reference),
                          "modes": {m: {k: v for k, v in r.items() if k != "hashes"} for m, r in modes.items()},
                          "modes_identical": same, "identical": bool(reference) and same == ran})
    ok, reason, version = available
    return {"r": {"available": ok, "reason": reason, "package_cli_version": version}, "workloads": workloads}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("jobs_windows_detachment.py measures the Windows supervisor; run it on Windows")
    root = Path(args.root).resolve()
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "mantra-cli", "-p", "mantra-tui"], cwd=root, check=True)
    binary = root / "target" / "release" / "mantra.exe"
    ui = root / "target" / "release" / "mantra-ui.exe"
    cli_version = mantra(binary, root, "--version").stdout.strip().split()[-1]
    with tempfile.TemporaryDirectory(prefix="mantra-jobs-windows-") as temp:
        temp = Path(temp)
        arms = {
            "submitter_killed": arm_submitter_killed(binary, root, temp / "submitter"),
            "terminal_closed": arm_terminal(binary, root, temp / "terminal", breakaway=True),
            "terminal_forbids_breakaway": arm_terminal(binary, root, temp / "no-breakaway", breakaway=False),
            "cancel_tree": arm_cancel_tree(binary, root, temp / "cancel"),
            "supervisor_killed": arm_supervisor_killed(binary, root, temp / "supervisor"),
        }
        identical = byte_identity(root, binary, ui, temp / "identity")
    report = {
        "schema_version": "mantra.validation.jobs-windows/v1",
        "machine": f"{platform.system()} {platform.release()} {platform.machine()}",
        "windows_version": platform.version(),
        "cli_version": cli_version,
        "arms": arms,
        **identical,
    }
    stamp(report, root)
    out = root / REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {REPORT.as_posix()}")


if __name__ == "__main__":
    main()
