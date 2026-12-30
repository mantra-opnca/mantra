#!/usr/bin/env python3
"""On-demand evidence for issue #189, Stage 4: a job run through Slurm over ssh in a container.

    python3 validation/scripts/remote_slurm.py [ROOT]

Builds `validation/remote_execution/docker` from `git archive HEAD` (so the site's `mantra` is the
committed revision), starts it with a fresh key, and through `mantra job submit --profile`, `job
sync` and `job retrieve` runs one fit under four profiles: Slurm read by a pattern and a table,
Slurm read by Lua hooks, Slurm described by one Lua file, and the same site with no manager (`direct`). Each result is compared byte
for byte with the same command run directly at the site, and its estimates with this machine's run.
Then the faults a real site gives: a key the site does not accept, a port nothing listens on, a job
held in Slurm's queue and withdrawn, and a Slurm job cancelled while it runs. Writes
`validation/remote_execution/reports/remote_slurm.json`; needs Docker, here or on another machine:
under `DOCKER_HOST=ssh://NAME` the image is built and run there and its port is tunnelled back.
`--image-only` builds the image, so that a later run finds it, and stops.
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

PORT = 2222
IMAGE = "mantra-slurm-site"
CONTAINER = "mantra-slurm-site-evidence"
MODEL = "validation/basic/fixtures/simple_initial.model.json"
EVENTS = "validation/basic/fixtures/simple_population.events.json"
FIT = ["--max-iterations", "5", "--no-uncertainty"]


def run(args, check=True, **kw):
    result = subprocess.run(args, capture_output=True, text=True, **kw)
    if check and result.returncode != 0:
        raise SystemExit(f"{' '.join(map(str, args))}: {result.stderr.strip()}")
    return result


def engine():
    """The engine's platform, and the build jobs its memory holds at 4 GB each (issue #19: four in a
    virtual machine of 8 GB stopped the engine)."""
    said = run(["docker", "info", "--format", "{{.OSType}}/{{.Architecture}} {{.MemTotal}} {{.NCPU}}"])
    platform, memory, cores = said.stdout.split()
    return platform, max(1, min(8, int(cores), int(memory) // (4 * 1000**3)))


def build_image(root, work):
    context = work / "context"
    shutil.copytree(root / "validation/remote_execution/docker", context)
    # Only what the build reads, so a change to a script or a page keeps the image's cache.
    with open(context / "source.tar", "wb") as tar:
        subprocess.run(["git", "-C", str(root), "archive", "HEAD", "Cargo.toml", "Cargo.lock",
                        "rust-toolchain.toml", "crates", "docs/references"], stdout=tar, check=True)
    platform, jobs = engine()
    run(["docker", "build", "--build-arg", f"BUILD_JOBS={jobs}", "-t", IMAGE, str(context)])
    return platform


def tunnel():
    """The site's port brought here, where the engine is another machine's."""
    host = os.environ.get("DOCKER_HOST", "")
    if not host.startswith("ssh://"):
        return None
    return subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                             "-L", f"127.0.0.1:{PORT}:127.0.0.1:{PORT}", host])


def ssh_argv(key, port=PORT):
    return [
        "ssh", "-p", str(port), "-i", str(key),
        "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
        "-o", "ConnectTimeout=5", "mantra@127.0.0.1",
    ]


def profile(name, transport, manager, hooks=None, header=None):
    document = {
        "schema_version": "mantra.execution-profile/v1alpha1",
        "name": name,
        "transport": {"kind": "command", "argv": transport},
        "site": {
            "staging_root": "/home/mantra/jobs",
            "mantra": "/opt/mantra/bin/mantra",
            "environment": ["export OMP_NUM_THREADS=1"],
            "timeout_seconds": 60,
        },
        "manager": manager,
    }
    if header:
        document["manager"] = dict(manager, script_header=header)
    if hooks:
        document["hooks"] = hooks
    return document


SLURM_TABLE = {
    "kind": "batch",
    "name": "slurm",
    "submit": "sbatch --parsable --job-name={job_id} --output={remote_dir}/manager.out {script}",
    "submit_id_pattern": "^(\\d+)",
    "status": "squeue -h -j {manager_id} -o %T 2>/dev/null || true",
    "status_map": {
        "PENDING": "queued", "CONFIGURING": "queued", "RUNNING": "running", "COMPLETING": "running",
        "COMPLETED": "ended", "FAILED": "ended", "CANCELLED": "ended", "TIMEOUT": "ended",
    },
    "empty_status_is_absent": True,
    "cancel": "scancel {manager_id}",
    "find": "squeue -h -n {job_id} -o %i",
    "resubmit": {"every_seconds": 10, "give_up_after_seconds": 600},
}

SLURM_HOOKS = {
    "kind": "batch",
    "name": "slurm",
    "submit": "sbatch --job-name={job_id} --output={remote_dir}/manager.out {script}",
    "status": "squeue -h -j {manager_id} -o %t 2>/dev/null || true",
    "cancel": "scancel {manager_id}",
    "find": "squeue -h -n {job_id} -o %i",
}


def lua_profile(root, ssh):
    """The committed example profile, with this container's address in place of the cluster's."""
    text = (root / "validation/remote_execution/fixtures/slurm_ssh.lua").read_text()
    address = "{ " + ", ".join(json.dumps(word) for word in ssh) + " }"
    for line, value in (("local root = ", '"/home/mantra/jobs"'), ("local host = ", address)):
        text, count = re.subn(f"^{line}.*$", lambda _: line + value, text, flags=re.MULTILINE)
        if count != 1:
            raise SystemExit(f"slurm_ssh.lua: no one line `{line}`")
    return text


def main():
    arguments = [a for a in sys.argv[1:] if a != "--image-only"]
    root = pathlib.Path(arguments[0] if arguments else ".").resolve()
    if "--image-only" in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as work:
            print(f"built {IMAGE} for {build_image(root, pathlib.Path(work))}")
        return
    mantra = root / "target/release/mantra"
    run(["cargo", "build", "--release", "-p", "mantra-cli"], cwd=root)
    work = pathlib.Path(tempfile.mkdtemp(prefix="mantra-remote-slurm-"))
    keys = work / "keys"
    keys.mkdir()
    run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(keys / "id")])
    run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(keys / "stranger")])
    site_keys = work / "site-keys"
    site_keys.mkdir()
    shutil.copy(keys / "id.pub", site_keys / "authorized_keys")
    started = time.time()
    platform = build_image(root, work)
    build_seconds = time.time() - started
    run(["docker", "rm", "-f", CONTAINER], check=False)
    run(["docker", "create", "--name", CONTAINER, "--hostname", "localhost",
         "-p", f"127.0.0.1:{PORT}:22", IMAGE])
    # Copied, not mounted: the engine may be another machine's.
    run(["docker", "cp", str(site_keys), f"{CONTAINER}:/keys"])
    run(["docker", "start", CONTAINER])
    forwarded = tunnel()
    try:
        report = study(root, work, mantra, keys / "id", keys / "stranger")
    finally:
        logs = run(["docker", "logs", CONTAINER], check=False)
        run(["docker", "rm", "-f", CONTAINER], check=False)
        if forwarded:
            forwarded.terminate()
    report["engine"] = {"platform": platform, "on": "another machine" if forwarded else "this machine"}
    report["build_seconds"] = round(build_seconds, 1)
    report["image"] = IMAGE
    report["site_log_tail"] = (logs.stdout + logs.stderr).strip().splitlines()[-5:]
    evidence_provenance.stamp(report, root)
    path = root / "validation/remote_execution/reports/remote_slurm.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {path}")


def wait_for(predicate, limit, what):
    start = time.time()
    while time.time() - start < limit:
        value = predicate()
        if value:
            return value
        time.sleep(1)
    raise SystemExit(f"timed out waiting for {what}")


def study(root, work, mantra, key, stranger):
    def m(*args, check=True):
        return run([str(mantra), *map(str, args)], check=check, cwd=root)

    ssh = ssh_argv(key)
    wait_for(lambda: run([*ssh, "sinfo -h -o %T"], check=False).stdout.strip() in ("idle", "mixed"), 120,
             "the Slurm node to be idle")
    jobs = work / "jobs"
    hooks_bytes = (root / "validation/remote_execution/docker/hooks.lua").read_bytes()
    shutil.copy(root / "validation/remote_execution/docker/hooks.lua", work / "hooks.lua")
    import hashlib
    profiles = {
        "slurm (pattern and table)": profile("slurm-table", ssh, SLURM_TABLE),
        "slurm (Lua hooks)": profile("slurm-hooks", ssh, SLURM_HOOKS, hooks={
            "lua": "hooks.lua", "sha256": hashlib.sha256(hooks_bytes).hexdigest()}),
        "no manager (direct)": profile("direct", ssh, {"kind": "direct"}),
    }
    paths = {}
    for name, document in profiles.items():
        path = work / f"{document['name']}.json"
        path.write_bytes((json.dumps(document, indent=2)).encode())
        paths[name] = path
    path = work / "slurm.lua"
    path.write_bytes(lua_profile(root, ssh).encode())
    paths["slurm (one Lua file)"] = path

    # The same command run here and run directly at the site.
    here = work / "here"
    m("fit", MODEL, EVENTS, *FIT, "--bundle", here)
    run([*ssh, "mkdir -p /home/mantra/direct"])
    for local in (MODEL, EVENTS):
        data = (root / local).read_bytes()
        run([*ssh, f"cat > /home/mantra/direct/{pathlib.Path(local).name}"], input=data.decode())
    run([*ssh, "cd /home/mantra/direct && /opt/mantra/bin/mantra fit "
               f"{pathlib.Path(MODEL).name} {pathlib.Path(EVENTS).name} {' '.join(FIT)} --bundle run"])

    def site_file(path):
        return run([*ssh, f"cat {path}"]).stdout

    direct_estimates = site_file("/home/mantra/direct/run/estimates.json")
    rows = []
    for name, path in paths.items():
        check = json.loads(m("site", "check", path).stdout)
        result = work / "results" / check["profile"]
        submitted = json.loads(m("job", "submit", "--jobs-root", jobs, "--profile", path, "--",
                                 "fit", MODEL, EVENTS, *FIT, "--bundle", result).stdout)
        job = submitted["request"]["job_id"]
        observed = []

        def synced():
            report = json.loads(m("job", "sync", job, "--jobs-root", jobs).stdout)
            seen = report.get("observation") or {}
            observed.append(f"{seen.get('state')}:{seen.get('raw')}")
            return report if report["state"] in ("completed", "partial", "failed", "cancelled") else None

        ended = wait_for(synced, 600, f"{job} to end")
        retrieved = json.loads(m("job", "retrieve", job, "--jobs-root", jobs).stdout)
        estimates = (result / "estimates.json").read_text()
        local = json.loads((here / "estimates.json").read_text())
        remote = json.loads(estimates)
        record = json.loads((jobs / job / "remote.json").read_text())
        asked = None
        if submitted["remote"].get("manager_job_id") and record.get("resources"):
            asked = run([*ssh, "scontrol show job " + submitted["remote"]["manager_job_id"]
                         + " | grep -oE '(Partition|CPUs/Task|TimeLimit|Comment)=[^ ]+'"], check=False).stdout.split()
        rows.append({
            "profile": name,
            "resources": record.get("resources"),
            "slurm_says": asked,
            "site_check": "usable" if check["usable"] else "not usable",
            "capabilities": check["capabilities"],
            "manager_job_id": submitted["remote"].get("manager_job_id"),
            "submission": submitted["remote"]["submission"],
            "observations": sorted(set(observed)),
            "state": ended["state"],
            "files_retrieved": retrieved["files"],
            "identical_to_the_direct_run_at_the_site": estimates == direct_estimates,
            "max_relative_difference_to_this_machine": max_relative(local, remote),
        })

    faults = []
    # A key the site does not accept.
    stranger_profile = work / "stranger.json"
    stranger_profile.write_bytes((json.dumps(profile("stranger", ssh_argv(stranger), SLURM_TABLE))).encode())
    out = m("job", "submit", "--jobs-root", jobs, "--profile", stranger_profile, "--", "fit", MODEL,
            EVENTS, *FIT, "--bundle", work / "results/stranger", check=False)
    status = json.loads(out.stdout) if out.stdout.strip() else {}
    faults.append({"fault": "a key the site does not accept",
                   "outcome": f"submission {status.get('remote', {}).get('submission')}, job {status.get('state')}",
                   "said": out.stderr.strip().splitlines()[-1] if out.stderr.strip() else ""})
    # A port nothing listens on.
    closed = work / "closed.json"
    closed.write_bytes((json.dumps(profile("closed", ssh_argv(key, port=2299), SLURM_TABLE))).encode())
    out = m("site", "check", closed, check=False)
    check = json.loads(out.stdout)
    faults.append({"fault": "a port nothing listens on (site check)",
                   "outcome": ", ".join(f"{c['name']} {c['outcome']}" for c in check["checks"][:2]),
                   "said": check["checks"][0]["detail"]})
    # A job held in the queue, then withdrawn.
    held = work / "held.json"
    held.write_bytes((json.dumps(profile("held", ssh, SLURM_TABLE, header=["#SBATCH --begin=now+1hour"]))).encode())
    submitted = json.loads(m("job", "submit", "--jobs-root", jobs, "--profile", held, "--", "fit",
                             MODEL, EVENTS, *FIT, "--bundle", work / "results/held").stdout)
    job = submitted["request"]["job_id"]
    queued = json.loads(m("job", "sync", job, "--jobs-root", jobs).stdout)
    cancelled = m("job", "cancel", job, "--jobs-root", jobs)
    final = json.loads(m("job", "status", job, "--jobs-root", jobs).stdout)
    faults.append({"fault": "a job held in Slurm's queue, cancelled",
                   "outcome": f"site said {queued['observation']['raw']} ({queued['observation']['state']}); job {final['state']}",
                   "said": cancelled.stderr.strip().replace("\n", "; ")})
    # A running job cancelled through its cancel file: a simulation long enough to catch running.
    slow = work / "slow.json"
    slow.write_bytes((json.dumps(profile("slow", ssh, SLURM_TABLE))).encode())
    submitted = json.loads(m("job", "submit", "--jobs-root", jobs, "--profile", slow, "--", "simulate",
                             "validation/large_scale/fixtures/sparse_multidose_study.model.json",
                             "validation/large_scale/fixtures/sparse_multidose_study.events.json",
                             "--replicates", "8000", "--seed", "1", "--output", work / "results/slow.json").stdout)
    job = submitted["request"]["job_id"]

    def running():
        state = json.loads(m("job", "sync", job, "--jobs-root", jobs).stdout)["state"]
        if state in ("completed", "partial", "failed"):
            raise SystemExit(f"{job} ended ({state}) before a sync saw it running")
        return state == "running" or None

    wait_for(running, 300, f"{job} to run")
    m("job", "cancel", job, "--jobs-root", jobs)
    passed = []

    def ended_state():
        report = json.loads(m("job", "sync", job, "--jobs-root", jobs).stdout)
        if not passed or passed[-1] != report["state"]:
            passed.append(report["state"])
        return report if report["state"] in ("cancelled", "completed", "partial", "failed") else None

    ended = wait_for(ended_state, 300, f"{job} to end")
    exit_record = json.loads(m("job", "status", job, "--jobs-root", jobs).stdout).get("exit") or {}
    faults.append({"fault": "a running Slurm job cancelled",
                   "outcome": f"job {ended['state']} (states seen: {' > '.join(passed)}); exit record cancelled: {exit_record.get('cancelled')}",
                   "said": (ended.get("observation") or {}).get("raw", "")})
    version = m("--version").stdout.strip()
    return {"schema_version": "mantra.validation-report/remote-slurm",
            "local_mantra": version, "runs": rows, "faults": faults}


def max_relative(a, b):
    """The largest relative difference between the numbers of two estimate documents."""
    worst = 0.0

    def walk(x, y):
        nonlocal worst
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x.keys() & y.keys():
                walk(x[k], y[k])
        elif isinstance(x, list) and isinstance(y, list):
            for u, v in zip(x, y):
                walk(u, v)
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            scale = max(abs(x), abs(y), 1e-300)
            worst = max(worst, abs(x - y) / scale)

    walk(a, b)
    return worst


if __name__ == "__main__":
    main()
