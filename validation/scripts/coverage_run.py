#!/usr/bin/env python3
"""Run the workspace's instrumented tests concurrently, one process per test binary (issue #431).

    coverage_run.py ROOT [--jobs N] [--skip NAME ...] [--package CRATE ...]

`cargo llvm-cov --no-report --workspace --lib --bins --tests` runs the test binaries one after another,
each on its own libtest threads, so a binary with a few long tests holds the whole run while the
machine idles: the run had grown to about four hours. This script builds the same instrumented
binaries once and runs them at most `--jobs` at a time (default: half the logical CPUs), the slowest
first by the times of the last run, so the long binaries start at once and the short ones fill in.

What is measured does not change. The binaries are the ones `cargo test --no-run --workspace --lib
--bins --tests` builds under `cargo llvm-cov show-env`'s instrumentation, in the target directory
`cargo llvm-cov` uses (`target/llvm-cov-target`), so `cargo llvm-cov report` reads them and their
profiles exactly as after `--no-report`. Each binary runs with the working directory and the
`CARGO_MANIFEST_DIR` cargo gives it, on one rayon thread (`RAYON_NUM_THREADS=1`: an instrumented
fit contends on the shared counters), writing its own profiles (`%p` in `LLVM_PROFILE_FILE`), and
with the same `--skip` filters. The profile counts are sums, so the order and the overlap of the
binaries change no count.

Every binary's wall time and exit status go to `target/llvm-cov/binary_times.json`, which the next
run orders by and `coverage_summary.py` records in the report. A binary that fails fails the run,
after every other binary has run, with each failure named.
"""

import argparse
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

TIMES = "target/llvm-cov/binary_times.json"
REPORT = "validation/coverage/reports/coverage.json"
TARGET = "target/llvm-cov-target"


def build_command(packages):
    """`cargo test --no-run` over the workspace, or over the named packages only."""
    scope = [w for p in packages for w in ("-p", p)] if packages else ["--workspace"]
    return ["cargo", "test", "--no-run", *scope, "--lib", "--bins", "--tests", "--message-format=json"]


def parse_env(text):
    """The variables of `cargo llvm-cov show-env --export-prefix`, as a dict."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("export "):
            continue
        key, _, value = line[len("export "):].partition("=")
        words = shlex.split(value) if value else [""]
        out[key] = words[0] if words else ""
    return out


def coverage_env(base, shown, root):
    """`show-env`'s instrumentation, pointed at `cargo llvm-cov`'s own target directory so the
    build, the profiles and `cargo llvm-cov report` agree, as they do after `--no-report`."""
    env = dict(base)
    env.update(shown)
    target = str(Path(root) / TARGET)
    pattern = Path(shown.get("LLVM_PROFILE_FILE", "mantra-%p-%14m.profraw")).name
    env.update({
        "CARGO_TARGET_DIR": target,
        "CARGO_LLVM_COV_TARGET_DIR": target,
        "CARGO_LLVM_COV_BUILD_DIR": target,
        "LLVM_PROFILE_FILE": str(Path(target) / pattern),
        "RAYON_NUM_THREADS": "1",
    })
    return env


def executables(messages):
    """Every test binary of a `cargo test --no-run --message-format=json` build: the executable, its
    package's manifest directory and a name, in build order, each once."""
    out, seen = [], set()
    for line in messages.splitlines():
        if not line.startswith("{"):
            continue
        message = json.loads(line)
        if message.get("reason") != "compiler-artifact" or not message.get("profile", {}).get("test"):
            continue
        executable = message.get("executable")
        if not executable or executable in seen:
            continue
        seen.add(executable)
        target = message["target"]
        kind = target["kind"][0]
        package = message["package_id"]
        manifest = Path(message["manifest_path"]).parent
        name = f"{Path(manifest).name}::{target['name']}" if kind in ("test", "bin") else f"{Path(manifest).name}::lib"
        out.append({"name": name, "executable": executable, "cwd": str(manifest), "package": package})
    return out


def plan(binaries, previous):
    """The order to start them in: slowest first by `previous` (name -> seconds); a binary with no
    time yet starts before every timed one, so a new slow binary is never left to the end."""
    return sorted(binaries, key=lambda b: (b["name"] in previous, -previous.get(b["name"], 0.0), b["name"]))


def previous_times(root):
    """The last run's times: the target file, else what the committed report recorded."""
    for path, read in (
        (Path(root) / TIMES, lambda d: d["binaries"]),
        (Path(root) / REPORT, lambda d: d.get("binaries", [])),
    ):
        try:
            return {b["name"]: b["seconds"] for b in read(json.loads(path.read_text()))}
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return {}


def run_one(binary, env, skips):
    command = [binary["executable"]] + [w for name in skips for w in ("--skip", name)]
    started = time.monotonic()
    result = subprocess.run(
        command, cwd=binary["cwd"], env={**env, "CARGO_MANIFEST_DIR": binary["cwd"]},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    seconds = round(time.monotonic() - started, 1)
    return {"name": binary["name"], "seconds": seconds, "status": result.returncode}, result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--skip", action="append", default=[])
    parser.add_argument("--package", action="append", default=[], help="only these packages (a scoped check)")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()

    shown = subprocess.run(
        ["cargo", "llvm-cov", "show-env", "--export-prefix"], cwd=root, check=True,
        stdout=subprocess.PIPE, text=True,
    ).stdout
    env = coverage_env(os.environ, parse_env(shown), root)
    build = subprocess.run(build_command(arguments.package), cwd=root, env=env, stdout=subprocess.PIPE, text=True)
    if build.returncode != 0:
        sys.exit("coverage_run: the instrumented build failed")
    binaries = plan(executables(build.stdout), previous_times(root))
    print(f"coverage_run: {len(binaries)} test binaries, {arguments.jobs} at a time", flush=True)

    started = time.monotonic()
    records, failures = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=arguments.jobs) as pool:
        futures = {pool.submit(run_one, b, env, arguments.skip): b for b in binaries}
        for future in concurrent.futures.as_completed(futures):
            record, output = future.result()
            records.append(record)
            print(f"  {record['seconds']:8.1f}s  {record['name']}" + ("" if record["status"] == 0 else "  FAILED"), flush=True)
            if record["status"] != 0:
                failures.append((record["name"], output.decode(errors="replace")))
    wall = round(time.monotonic() - started, 1)

    out = root / TIMES
    out.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "jobs": arguments.jobs,
        "wall_seconds": wall,
        "binaries": sorted(records, key=lambda r: (-r["seconds"], r["name"])),
    }
    out.write_bytes((json.dumps(document, indent=1) + "\n").encode())
    print(f"coverage_run: {len(records)} binaries in {wall:.0f} s wall", flush=True)
    for name, output in failures:
        print(f"\n==== {name} failed ====\n{output[-4000:]}", file=sys.stderr)
    if failures:
        sys.exit(f"coverage_run: {len(failures)} test binaries failed: {', '.join(n for n, _ in failures)}")


if __name__ == "__main__":
    main()
