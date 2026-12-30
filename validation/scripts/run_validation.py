#!/usr/bin/env python3
"""Run the `validation-serial` recipe's lines in parallel, in dependency order (issue #174).

`just validation` was one flat list of ~280 commands run one after another, and most of them are
single-threaded studies on a machine with many cores. A command must wait for an earlier one only when
the earlier one wrote what the later one reads or writes (or the later one overwrites what the earlier
one read); otherwise the two are independent. This reads those dependencies from a plan, runs a
command as soon as the ones it waits for are done, longest remaining path first, and keeps the lines
that bracket the run (the build, the gate) alone and in order.

    run_validation.py [ROOT] [--jobs N] [--serial] [--recipe validation-serial]
    run_validation.py [ROOT] --plan FOOTPRINT.json    rewrite validation/dag.json from an audit
    run_validation.py [ROOT] --update-plan [--new LINE LAYERS]   follow a line added, removed or moved
    run_validation.py [ROOT] --check-plan             fail when the recipe and the plan disagree

The plan, `validation/dag.json`, is made from a serial audit that records which files each line wrote
(`time_recipe.py --footprint`). Files are matched by layer (`validation/<dir>`, or one file under
`fixtures/`): a line depends on the latest earlier line that wrote a layer it names or writes, and on every
earlier line that named a layer it writes. A line that wrote nothing and names nothing (a `verify_*` of what
the line before it made) depends on the line before it. The plan is committed with the layers each line
wrote, so a reader sees what runs beside what, and `--check-plan` (in `just check`) fails when the recipe
gained, lost, changed or moved a line, or when a line does not wait, directly or through others, for one
that rule says it must follow (issue #499). Never edit an index by hand: `--update-plan` works all out again. `--serial` runs the recipe in its own order (the same evidence: the
gate holds both to the committed reports).

A study never calls cargo (issue #374): a package selection other than the prologue's is its own
build of the engine, and a relink of `target/release/mantra` mid-run removes it while another study
runs it. The prologue builds every binary, example and release test the studies name and writes their
paths to a manifest; studies run them through `release.py`, which reads it from
`MANTRA_VALIDATION_PREBUILT`. `--check-plan` fails on a cargo line in any study, recipe or script.

Commands share the machine: each gets `RAYON_NUM_THREADS = cores // jobs`, and a thread count never
changes a result (the execution layer's contract). Output goes to `target/validation-logs/NNN.log`, one
per command; the first failing command stops new ones and the run exits non-zero naming it, with the
epilogue (the gate) not run.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evidence_provenance  # noqa: E402
import release  # noqa: E402

PLAN = "validation/dag.json"
# Lines that bracket the run and run alone, in order: before the lanes, after them.
PROLOGUE = ("--begin-validation", "compare_validation_reports.py . --begin", "build_validation_examples.py", "cargo build ")
EPILOGUE = ("render_all.py", "check_evidence_tiers.py", "check_denominator_conservation.py", "--record-validation", "compare_validation_reports.py . --gate")
LAYER = re.compile(r"(?:\$PWD/|\./)?(validation/[A-Za-z0-9_-]+|fixtures/[A-Za-z0-9_.-]+)")


def dump(root):
    return json.loads(
        subprocess.run(["just", "--dump", "--dump-format", "json"], cwd=root, check=True, capture_output=True, text=True).stdout
    )


def lines_of(dumped, name):
    """The command lines of recipe `name`, as `time_recipe.py` sees them: a `just X` line is one
    command (the recipe it calls runs serially inside it), so a footprint audit lines up with the plan."""
    recipe = dumped["recipes"].get(name)
    if recipe is None:
        raise SystemExit(f"no recipe `{name}`")
    if recipe["parameters"] or recipe["dependencies"]:
        raise SystemExit(f"`{name}` takes parameters or has dependencies")
    out = []
    for fragments in recipe["body"]:
        if any(not isinstance(fragment, str) for fragment in fragments):
            raise SystemExit(f"`{name}` interpolates a value")
        text = "".join(fragments).strip()
        if not text or text.startswith("#"):
            continue
        out.append(text.lstrip("@-"))
    return out


def layers_of(text):
    return {match.group(1) for match in LAYER.finditer(text)}


EXAMPLE = re.compile(r"(?:target/release/examples/|--example\s+)([A-Za-z0-9_]+)")
# Code, not evidence: a line that runs a script under it does not read another line's output there.
CODE_LAYERS = {"validation/scripts"}


def hidden_layers(root, dumped, line):
    """The study layers a `just X` line reads without naming them: those its recipe's own lines name,
    and those named in the source of each example they run (a study's inputs are often a constant in
    its example, which no command line shows). A dependency on them is as real as one on a layer the
    line names; without it the line can read another line's output before or after it is rewritten,
    and the gate then sees a result that depends on the schedule."""
    if not line.startswith("just "):
        return set()
    try:
        body = lines_of(dumped, line.split()[1])
    except SystemExit:
        return set()
    layers = set()
    for text in body:
        layers |= layers_of(text)
        for example in EXAMPLE.findall(text):
            for source in sorted(root.glob(f"crates/*/examples/{example}.rs")):
                layers |= layers_of(source.read_text(encoding="utf-8"))
    return {layer for layer in layers if layer.startswith("validation/") and layer not in CODE_LAYERS}


# A cargo build, run or test in a study's command line or a script's argument list.
CARGO_LINE = re.compile(r"\bcargo\s+(?:\+\S+\s+)?(?:-\S+\s+)*(?:build|run|test)\b")
CARGO_LIST = re.compile(r"[\"']cargo[\"']\s*,\s*[\"'](?:build|run|test)[\"']")
SCRIPT = re.compile(r"validation/[A-Za-z0-9_/]+\.py")
JUST = re.compile(r"just ([a-z0-9-]+)")
# The scripts that build or wrap cargo on the studies' behalf.
CARGO_OWNERS = {"validation/scripts/build_validation_examples.py", "validation/scripts/release.py"}


def raw_cargo(root, dumped, lines):
    """(where, text) of each cargo build, run or test a study reaches: in its line, a recipe its line
    calls (`just X`, transitively) or a script any of those lines runs (issue #374)."""
    out, seen, scripts = [], set(), set()

    def visit(where, text):
        if CARGO_LINE.search(text):
            out.append((where, text))
        scripts.update(SCRIPT.findall(text))
        for called in JUST.findall(text):
            if called in seen or called not in dumped["recipes"]:
                continue
            seen.add(called)
            try:
                body = lines_of(dumped, called)
            except SystemExit:
                continue
            for line in body:
                visit(f"recipe `{called}`", line)

    for line in lines:
        visit("validation-serial", line)
    for script in sorted(scripts - CARGO_OWNERS):
        path = root / script
        if path.is_file():
            for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if CARGO_LIST.search(text):
                    out.append((f"{script}:{number}", text.strip()))
    return out


def written_layers(paths):
    return {"/".join(Path(path).parts[:2]) if path.startswith("validation/") else path for path in paths}


def split(lines):
    """(prologue, middle, epilogue) of the flat command list."""
    start = 0
    while start < len(lines) and any(token in lines[start] for token in PROLOGUE):
        start += 1
    end = len(lines)
    while end > start and any(token in lines[end - 1] for token in EPILOGUE):
        end -= 1
    return lines[:start], lines[start:end], lines[end:]


def ordered(entries, hidden=lambda line: set()):
    """The nodes of `entries` (each a command, its seconds and the layers it `writes`, in the recipe's
    order) with what each waits for. The one rule the plan is made, updated and checked by."""
    last_writer = {}  # layer -> index of the latest line that wrote it
    readers = {}  # layer -> indices that named it since it was last written
    nodes = []
    for index, entry in enumerate(entries):
        line, wrote = entry["command"], set(entry["writes"])
        mentioned = layers_of(line) | hidden(line)
        touched = wrote | mentioned
        deps = set()
        for layer in touched:
            if layer in last_writer:
                deps.add(last_writer[layer])  # read after write, write after write
        for layer in wrote:
            deps.update(readers.get(layer, ()))  # write after read
        if not touched and index:
            deps.add(index - 1)  # a verify of what the line before it made
        deps.discard(index)
        for layer in mentioned - wrote:
            readers.setdefault(layer, set()).add(index)
        for layer in wrote:
            last_writer[layer] = index
            readers[layer] = set()
        nodes.append({"command": line, "seconds": entry["seconds"], "writes": sorted(wrote), "after": sorted(deps)})
    return nodes


def build_plan(lines, footprint, hidden=lambda line: set()):
    """The dependency graph of the middle lines, from a serial audit's writes and, for a `just X`
    line, the layers it reads without naming them (`hidden_layers`)."""
    prologue, middle, epilogue = split(lines)
    rows = {row["command"]: row for row in footprint["lines"]}
    missing = [line for line in middle if line not in rows]
    if missing:
        raise SystemExit("the audit did not run these lines, so what they write is not known:\n  " + "\n  ".join(missing))
    entries = [{"command": line, "seconds": round(rows[line].get("seconds", 0.0), 1),
                "writes": written_layers(rows[line].get("writes", []))} for line in middle]
    return {"prologue": prologue, "nodes": ordered(entries, hidden), "epilogue": epilogue}


def update_plan(plan, lines, wrote, hidden=lambda line: set()):
    """The plan after the recipe gained, lost or moved lines: every index is worked out again, none
    by hand. `wrote` gives the layers each new line writes, by the line; a new line without them is
    refused, since a dependency on it could not be known."""
    prologue, middle, epilogue = split(lines)
    known = {node["command"]: node for node in plan["nodes"]}
    entries = []
    for line in middle:
        if line in wrote:
            seconds = known.get(line, {}).get("seconds", 0.0)
            entries.append({"command": line, "seconds": seconds, "writes": wrote[line]})
        elif "writes" in known.get(line, {}):
            entries.append(known[line])
        else:
            raise SystemExit(f"what `{line}` writes is not known: give it as --new LINE LAYER[,LAYER]")
    unused = sorted(set(wrote) - set(middle))
    if unused:
        raise SystemExit("not a line of the recipe; add it there first:\n  " + "\n  ".join(unused))
    return {"prologue": prologue, "nodes": ordered(entries, hidden), "epilogue": epilogue}


def order_faults(plan, hidden=lambda line: set()):
    """Why the plan could run a line before one it must follow (issue #499): a node with no record of
    what it writes, a wait for a later node, or a needed earlier node it does not wait for, directly
    or through others."""
    nodes = plan["nodes"]
    unrecorded = [node["command"] for node in nodes if "writes" not in node]
    if unrecorded:
        return [f"{len(unrecorded)} node(s) do not record what they write, so their order cannot be checked "
                f"(the first: `{unrecorded[0]}`)"]
    out, before = [], []  # before[i]: every node that is done when node i starts
    for index, (node, needed) in enumerate(zip(nodes, ordered(nodes, hidden))):
        late = [j for j in node["after"] if not 0 <= j < index]
        if late:
            out.append(f"`{node['command']}` waits for node(s) {late}, which are not before it")
        reached = set()
        for j in set(node["after"]) - set(late):
            reached |= before[j] | {j}
        before.append(reached)
        out += [f"`{node['command']}` does not wait for `{nodes[j]['command']}`" for j in needed["after"] if j not in reached]
    return out


def critical_path(nodes):
    """Seconds of the longest chain starting at each node (its own time included)."""
    successors = {index: [] for index in range(len(nodes))}
    for index, node in enumerate(nodes):
        for dependency in node["after"]:
            successors[dependency].append(index)
    length = [0.0] * len(nodes)
    for index in range(len(nodes) - 1, -1, -1):
        length[index] = nodes[index]["seconds"] + max((length[s] for s in successors[index]), default=0.0)
    return length


def plan_matches(plan, lines):
    flat = plan["prologue"] + [node["command"] for node in plan["nodes"]] + plan["epilogue"]
    return flat == lines


def environment(dumped, jobs):
    env = dict(os.environ)
    for name, assignment in dumped.get("assignments", {}).items():
        if assignment.get("export") and isinstance(assignment["value"], str):
            env[name] = assignment["value"]
    cores = os.cpu_count() or 1
    if jobs > 1 and "RAYON_NUM_THREADS" not in os.environ:
        env["RAYON_NUM_THREADS"] = str(max(1, cores // jobs))
    return env


class Failure(Exception):
    pass


def run_one(root, shell, env, line, log_path, stop, keep_going=False):
    if stop.is_set():
        return 0.0
    started = time.monotonic()
    with open(log_path, "w", newline="\n") as log:
        log.write(f"### {line}\n")
        log.flush()
        code = subprocess.run([*shell, line], cwd=root, env=env, stdout=log, stderr=log).returncode
    if code != 0:
        if not keep_going:
            stop.set()
        raise Failure(f"exit {code}: {line}  (log: {log_path})")
    return time.monotonic() - started


def run_graph(root, shell, env, nodes, jobs, logs, stop, failures=None):
    """Run `nodes` with at most `jobs` at once; returns the seconds each took. With `failures` (a
    list), a failed command is recorded there and only the commands that depend on it are skipped."""
    priority = critical_path(nodes)
    waiting = {index: set(node["after"]) for index, node in enumerate(nodes)}
    dependents = {index: [] for index in range(len(nodes))}
    for index, node in enumerate(nodes):
        for dependency in node["after"]:
            dependents[dependency].append(index)
    ready = sorted((i for i, deps in waiting.items() if not deps), key=lambda i: -priority[i])
    took = {}
    running = {}
    failure = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        while ready or running:
            while ready and len(running) < jobs and not stop.is_set():
                index = ready.pop(0)
                future = pool.submit(run_one, root, shell, env, nodes[index]["command"], logs / f"{index:03d}.log", stop,
                                     failures is not None)
                running[future] = index
            if not running:
                break
            done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                index = running.pop(future)
                try:
                    took[index] = future.result()
                except Failure as error:
                    if failures is not None:
                        failures.append(str(error))
                    else:
                        failure = failure or error
                    continue
                for follower in dependents[index]:
                    waiting[follower].discard(index)
                    if not waiting[follower]:
                        ready.append(follower)
            ready.sort(key=lambda i: -priority[i])
    if failure:
        raise failure
    if failures is not None:
        skipped = len(nodes) - len(took) - len(failures)
        if skipped:
            failures.append(f"{skipped} command(s) skipped: they depend on a failed one")
    return took


def run_sequence(root, shell, env, lines, logs, stop, name):
    """Run `lines` one after another (the prologue and the epilogue)."""
    started = time.monotonic()
    for number, line in enumerate(lines):
        run_one(root, shell, env, line, logs / f"{name}-{number}.log", stop)
    return time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--recipe", default="validation-serial")
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--plan", metavar="FOOTPRINT", help="rewrite the plan from a time_recipe.py --footprint report")
    parser.add_argument("--check-plan", action="store_true")
    parser.add_argument("--update-plan", action="store_true",
                        help="follow the recipe after a line was added, removed or moved there; every index is worked out again")
    parser.add_argument("--new", nargs=2, action="append", default=[], metavar=("LINE", "LAYERS"),
                        help="with --update-plan: a new line and the layers it writes, comma-separated (`-` for none)")
    parser.add_argument("--keep-going", action="store_true",
                        help="run every study a failure does not block, then the epilogue and the gate; fail at the end")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    dumped = dump(root)
    lines = lines_of(dumped, arguments.recipe)
    hidden = lambda line: hidden_layers(root, dumped, line)  # noqa: E731
    if arguments.new and not arguments.update_plan:
        parser.error("--new goes with --update-plan")
    if arguments.update_plan:
        wrote = {line: set() if layers == "-" else set(layers.split(",")) for line, layers in arguments.new}
        plan = update_plan(json.loads((root / PLAN).read_text()), lines, wrote, hidden)
        (root / PLAN).write_bytes((json.dumps(plan, indent=1) + "\n").encode())
        print(f"{PLAN}: {len(plan['nodes'])} commands")
        return
    if arguments.plan:
        footprint = json.loads(Path(arguments.plan).read_text())
        plan = build_plan(lines, footprint, hidden)
        (root / PLAN).write_bytes((json.dumps(plan, indent=1) + "\n").encode())
        nodes = plan["nodes"]
        path = max(critical_path(nodes), default=0.0)
        total = sum(node["seconds"] for node in nodes)
        edges = sum(len(node["after"]) for node in nodes)
        print(f"{len(nodes)} commands, {edges} dependencies; serial {total / 60:.1f} min, longest chain {path / 60:.1f} min")
        return
    plan = json.loads((root / PLAN).read_text())
    if not plan_matches(plan, lines):
        sys.exit(f"{PLAN} does not match `{arguments.recipe}`, line for line: follow it with --update-plan, or make it "
                 "again (time_recipe.py --footprint, then --plan)"
                 + ("" if arguments.check_plan else ", or run with --serial"))
    faults = order_faults(plan, hidden)
    if faults and not arguments.serial:
        sys.exit("\n".join(f"{PLAN}: {fault}" for fault in faults))
    cargo = raw_cargo(root, dumped, [node["command"] for node in plan["nodes"]])
    if cargo:
        sys.exit("\n".join(f"run_validation: {where} calls cargo; run it through validation/scripts/release.py "
                           f"(issue #374): {text}" for where, text in cargo))
    if arguments.check_plan:
        print(f"run_validation: {PLAN} matches the {len(lines)} lines of `{arguments.recipe}`")
        return
    # just runs recipes in `windows-shell` on Windows (issue #294).
    shell = (dumped["settings"].get("windows_shell") if os.name == "nt" else None) or dumped["settings"]["shell"]
    shell = [shell["command"], *shell["arguments"]] if shell else ["sh", "-cu"]
    # Found on PATH, as just finds it: Windows' own search tries System32 first, where `bash` is WSL's.
    shell[0] = shutil.which(shell[0]) or shell[0]
    jobs = 1 if arguments.serial else (arguments.jobs or min(6, max(2, (os.cpu_count() or 2) // 2)))
    env = environment(dumped, jobs)
    # Issue #321: every study is stamped with the tree the run started from, asked of git once here.
    env.setdefault(evidence_provenance.PIN_VARIABLE, evidence_provenance.pin(root))
    logs = root / "target" / "validation-logs"
    logs.mkdir(parents=True, exist_ok=True)
    for old in logs.glob("*.log"):
        old.unlink()
    stop = threading.Event()
    started = time.monotonic()
    try:
        took = run_sequence(root, shell, env, plan["prologue"], logs, stop, "prologue")
        print(f"prologue: {took / 60:.1f} min", flush=True)
        manifest = root / release.MANIFEST
        if not manifest.is_file():
            sys.exit(f"run_validation: the prologue wrote no {release.MANIFEST}")
        env[release.PREBUILT] = str(manifest)
        studies = time.monotonic()
        nodes = plan["nodes"]
        failures = [] if arguments.keep_going else None
        if arguments.serial:
            for index, node in enumerate(nodes):
                run_one(root, shell, env, node["command"], logs / f"{index:03d}.log", stop)
        else:
            run_graph(root, shell, env, nodes, jobs, logs, stop, failures)
        print(f"studies ({len(nodes)} commands, {1 if arguments.serial else jobs} at a time): "
              f"{(time.monotonic() - studies) / 60:.1f} min", flush=True)
        if failures is None:
            run_sequence(root, shell, env, plan["epilogue"], logs, stop, "epilogue")
        else:
            for number, line in enumerate(plan["epilogue"]):
                try:
                    run_one(root, shell, env, line, logs / f"epilogue-{number}.log", stop, True)
                except Failure as failure:
                    failures.append(str(failure))
    except Failure as failure:
        sys.exit(f"run_validation: {failure}")
    if failures:
        sys.exit("run_validation: kept going past failures:" + "".join(f"\n  {failure}" for failure in failures))
    print(f"run_validation: {(time.monotonic() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
