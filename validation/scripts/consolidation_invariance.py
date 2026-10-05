#!/usr/bin/env python3
"""Issue #231: old-build-versus-new-build invariance of every fit path.

The optimizer-plumbing consolidation is a refactor: except for a handful of separately committed,
documented fixes it must not change a single bit of any fit. This script is the gate that says so.
It builds the `fit_characterization` example and the `mantra` CLI at a baseline commit (in a git
worktree under `target/`) and at the working tree, runs both, and compares byte for byte

  * every case document the example writes (the whole serialized fit result or uncertainty report,
    or the error text, for all eight optimizers, the experimental trust-region variants, the
    occasion / group / group+occasion / group-chain fitters and their uncertainty reports), and
  * the stdout, stderr, exit status and output file of a set of CLI invocations, including the
    `--help` text of every fit command.

Both builds run on this machine, so exact floats are comparable; nothing here is a committed
snapshot. `--expect PATTERN` (repeatable, `fnmatch` against the case name) declares cases that an
intentional-change commit is *supposed* to alter: the run fails if any other case differs, and also
if an expected pattern matches no differing case, so a fix that silently does nothing is caught too.

Usage: consolidation_invariance.py ROOT BASELINE_REV [--expect PATTERN ...] [--filter SUBSTRING]
Writes ROOT/validation/optimizer_consolidation/reports/invariance.json (hashes only, no floats).
"""

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASIC = "validation/basic/fixtures"
CLI_CASES = {
    "cli/help/root": ["--help"],
    "cli/help/fit": ["fit", "--help"],
    "cli/help/fit-occasion": ["fit-occasion", "--help"],
    "cli/help/fit-group": ["fit-group", "--help"],
    "cli/help/fit-group-occasion": ["fit-group-occasion", "--help"],
    "cli/help/uncertainty": ["uncertainty", "--help"],
    "cli/help/sir": ["sir", "--help"],
    "cli/fit/default": [
        "fit", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
        "--threads", "1", "--output", "{out}"],
    "cli/fit/held": [
        "fit", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
        "--held-request", f"{BASIC}/simple_initial.held-request.json", "--threads", "1",
        "--output", "{out}"],
    "cli/fit/advertised-alias": [
        "fit", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
        "--optimizer", "riemannian-trust-region", "--max-iterations", "3", "--no-uncertainty",
        "--threads", "1", "--output", "{out}"],
    "cli/fit/unadvertised-alias": [
        "fit", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
        "--optimizer", "l-bfgs", "--max-iterations", "3", "--no-uncertainty", "--threads", "1",
        "--output", "{out}"],
    "cli/fit/unknown-optimizer": [
        "fit", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
        "--optimizer", "nope"],
    "cli/fit/metric-rejected": [
        "fit", f"{BASIC}/simple_initial.model.json", f"{BASIC}/simple_population.events.json",
        "--optimizer", "bfgs", "--fixed-effect-metric", "eta-zero", "--threads", "1"],
    "cli/fit/occasion-plan-rejected": [
        "fit", "fixtures/one_compartment_oral_iov_formulation.model.json",
        "fixtures/one_compartment_oral_iov.events.json", "--threads", "1"],
    "cli/fit-occasion": [
        "fit-occasion", "fixtures/one_compartment_oral_iov_formulation.model.json",
        "fixtures/one_compartment_oral_iov.events.json", "--max-iterations", "12", "--threads", "1",
        "--output", "{out}"],
    "cli/fit-group": [
        "fit-group", "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json", "--max-iterations", "12",
        "--threads", "1", "--output", "{out}"],
    "cli/fit-group-occasion": [
        "fit-group-occasion", "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json", "--max-iterations", "12",
        "--threads", "1", "--output", "{out}"],
}


def sh(cmd, cwd, env=None, capture=False):
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=capture)
    if result.returncode:
        detail = f"\n{result.stderr[-2000:]}" if capture else ""
        sys.exit(f"command failed in {cwd}: {' '.join(map(str, cmd))}{detail}")
    return result.stdout.strip() if capture else ""


def build(tree, target):
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    sh(["cargo", "build", "-q", "--release", "-p", "mantra-fit", "-p", "mantra-cli",
        "--example", "fit_characterization", "--bin", "mantra"], tree, env)
    return target / "release/examples/fit_characterization", target / "release/mantra"


def run_tree(tree, example, mantra, out, case_filter):
    """Returns {case name: bytes} for one build."""
    library = out / "library"
    cmd = [str(example), "--out", str(library)]
    if case_filter:
        cmd += ["--filter", case_filter]
    sh(cmd, tree)
    cases = {}
    for path in sorted(library.glob("*.json")):
        cases[path.stem.replace("__", "/")] = path.read_bytes()
    if (library / "thread-mismatch").exists():
        sys.exit(f"{tree}: the example reported a 1-vs-4-thread mismatch")
    for name, arguments in CLI_CASES.items():
        if case_filter and case_filter not in name:
            continue
        output = out / (name.replace("/", "__") + ".out.json")
        cmd = [str(mantra)] + [str(output) if a == "{out}" else a for a in arguments]
        result = subprocess.run(cmd, cwd=tree, capture_output=True, text=True)
        document = {
            "returncode": result.returncode,
            # The binary's own path appears in clap's usage line; the two builds live in different
            # directories, so it is the one thing normalized away.
            "stdout": result.stdout.replace(str(mantra), "mantra"),
            "stderr": result.stderr.replace(str(mantra), "mantra"),
            "output": output.read_text() if output.exists() else None,
        }
        cases[name] = json.dumps(document, sort_keys=True).encode()
    return cases


BEGIN, END = "<!-- invariance-table:begin -->", "<!-- invariance-table:end -->"


def write_table(root, report, names, differing):
    """Regenerates the per-group table in the README from this run."""
    groups = {}
    for name in names:
        group = name.split("/")[1] if name.startswith(("cli/", "uncertainty/")) else ""
        key = name.split("/")[0] + (f"/{group}" if group else "")
        total, changed = groups.get(key, (0, 0))
        groups[key] = (total + 1, changed + (name in differing))
    state = "dirty working tree on " if report["working_tree_dirty"] else ""
    lines = [
        BEGIN,
        f"Baseline `{report['baseline'][:10]}` against {state}`{report['head'][:10]}`: "
        f"**{report['identical']} of {report['cases']} cases byte-identical**"
        + (f"; declared intentional differences: {len(report['expected_differences'])}"
           if report["expected_patterns"] else "") + ".",
        "",
        "| Case group | Cases | Identical | Differing |",
        "|---|---:|---:|---:|",
    ]
    for key in sorted(groups):
        total, changed = groups[key]
        lines.append(f"| `{key}` | {total} | {total - changed} | {changed} |")
    lines.append(END)
    readme = root / "validation/optimizer_consolidation/README.md"
    text = readme.read_text()
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        readme.write_text(head + "\n".join(lines) + rest.split(END, 1)[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("baseline")
    parser.add_argument("--expect", action="append", default=[])
    parser.add_argument("--filter", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()

    baseline_rev = sh(["git", "rev-parse", "--verify", f"{args.baseline}^{{commit}}"], root, capture=True)
    head_rev = sh(["git", "rev-parse", "HEAD"], root, capture=True)
    dirty = bool(sh(["git", "status", "--porcelain", "--untracked-files=no"], root, capture=True))

    worktree = root / "target/consolidation-baseline"
    if worktree.exists():
        current = sh(["git", "rev-parse", "HEAD"], worktree, capture=True)
        if current != baseline_rev:
            sh(["git", "checkout", "-q", "--detach", baseline_rev], worktree)
    else:
        sh(["git", "worktree", "add", "-q", "--detach", str(worktree), baseline_rev], root)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # The working tree is built first and its two binaries copied aside, so the comparison is
        # of the tree as it stood when the gate started even if it is edited or rebuilt while the
        # baseline side builds and runs.
        print("building working tree ...", flush=True)
        new_binaries = []
        for binary in build(root, root / "target"):
            new_binaries.append(tmp / binary.name)
            shutil.copy2(binary, new_binaries[-1])

        # A commit's outputs do not change, so the baseline side is built and run once per
        # (commit, filter) and kept under target/.
        cache = root / "target/consolidation-baseline-cases" / f"{baseline_rev}-{args.filter or 'all'}.json"
        if cache.exists():
            print(f"baseline {baseline_rev[:10]}: cached outputs", flush=True)
            baseline = {name: text.encode() for name, text in json.loads(cache.read_text()).items()}
        else:
            print(f"building baseline {baseline_rev[:10]} ...", flush=True)
            baseline_binaries = build(worktree, root / "target/consolidation-baseline-target")
            print("running baseline ...", flush=True)
            baseline = run_tree(worktree, *baseline_binaries, tmp / "baseline", args.filter)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({name: data.decode() for name, data in baseline.items()}))
        print("running working tree ...", flush=True)
        new = run_tree(root, *new_binaries, tmp / "new", args.filter)

        names = sorted(set(baseline) | set(new))
        differing = [n for n in names if baseline.get(n) != new.get(n)]
        if differing:
            keep = root / "target/consolidation-diff"
            shutil.rmtree(keep, ignore_errors=True)
            for side, cases in (("baseline", baseline), ("new", new)):
                (keep / side).mkdir(parents=True)
                for name in differing:
                    if name in cases:
                        (keep / side / (name.replace("/", "__") + ".json")).write_bytes(cases[name])

    expected = [n for n in differing if any(fnmatch.fnmatch(n, p) for p in args.expect)]
    unexpected = [n for n in differing if n not in expected]
    unmatched = [p for p in args.expect if not any(fnmatch.fnmatch(n, p) for n in differing)]

    digest = lambda cases, n: hashlib.sha256(cases[n]).hexdigest() if n in cases else None
    report = {
        "issue": 231,
        "baseline": baseline_rev,
        "head": head_rev,
        "working_tree_dirty": dirty,
        "filter": args.filter,
        "cases": len(names),
        "identical": len(names) - len(differing),
        "expected_differences": expected,
        "expected_patterns": args.expect,
        "unexpected_differences": unexpected,
        "expected_patterns_without_a_difference": unmatched,
        "passed": not unexpected and not unmatched,
        "sha256": {n: {"baseline": digest(baseline, n), "new": digest(new, n)} for n in names},
    }
    # A filtered run is a development aid; only a full run is evidence.
    if not args.filter:
        out_path = root / "validation/optimizer_consolidation/reports/invariance.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=1) + "\n")
        write_table(root, report, names, differing)

    print(f"{report['identical']}/{len(names)} cases identical to {baseline_rev[:10]}")
    for label, items in (("expected difference", expected), ("UNEXPECTED difference", unexpected),
                         ("expected pattern matched nothing", unmatched)):
        for item in items:
            print(f"  {label}: {item}")
    if differing:
        print("differing documents kept under target/consolidation-diff/{baseline,new}/")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
