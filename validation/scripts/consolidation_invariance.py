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
        "fit", "fixtures/one_compartment_oral_iov_formulation.model.json",
        "fixtures/one_compartment_oral_iov.events.json", "--max-iterations", "12", "--threads", "1",
        "--output", "{out}"],
    "cli/fit-group": [
        "fit", "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json", "--max-iterations", "12",
        "--threads", "1", "--output", "{out}"],
    "cli/fit-group-occasion": [
        "fit", "fixtures/one_compartment_iv_bolus_group_iov.model.json",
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


def read_output(path):
    """The text of an output file, or of every file under an output directory (a run bundle)."""
    if path.is_dir():
        return {str(f.relative_to(path)): f.read_text(errors="replace")
                for f in sorted(path.rglob("*")) if f.is_file()}
    return path.read_text(errors="replace") if path.exists() else None


def run_tree(tree, example, mantra, out, case_filter, cli_cases=None, with_example=True,
             normalize_outputs=False):
    """Returns {case name: bytes} for one build. `normalize_outputs` also removes the build's own
    paths from output files (a run bundle's manifest records the command line)."""
    cli_cases = CLI_CASES if cli_cases is None else cli_cases
    cases = {}
    if with_example:
        library = out / "library"
        cmd = [str(example), "--out", str(library)]
        if case_filter:
            cmd += ["--filter", case_filter]
        sh(cmd, tree)
        for path in sorted(library.glob("*.json")):
            cases[path.stem.replace("__", "/")] = path.read_bytes()
        if (library / "thread-mismatch").exists():
            sys.exit(f"{tree}: the example reported a 1-vs-4-thread mismatch")
    out.mkdir(parents=True, exist_ok=True)
    for name, arguments in cli_cases.items():
        if case_filter and case_filter not in name:
            continue
        # `{out}` is the case's first output path, `{out:label}` a further one (a command with
        # several output files, or a run-bundle directory).
        outputs = {}
        cmd = [str(mantra)]
        for argument in arguments:
            if argument == "{out}" or (argument.startswith("{out:") and argument.endswith("}")):
                label = argument[1:-1]
                outputs[label] = out / f"{name.replace('/', '__')}.{label.replace(':', '-')}.json"
                cmd.append(str(outputs[label]))
            else:
                cmd.append(argument)
        result = subprocess.run(cmd, cwd=tree, capture_output=True, text=True)
        # The binary's own path appears in clap's usage line and the output paths in a few
        # messages; the two builds live in different directories, so those are normalized away.
        def normalize(text):
            text = text.replace(str(mantra), "mantra")
            for label, path in outputs.items():
                text = text.replace(str(path), "{" + label + "}")
            return text
        document = {
            "returncode": result.returncode,
            "stdout": normalize(result.stdout),
            "stderr": normalize(result.stderr),
        }
        def output_of(path):
            content = read_output(path)
            if not normalize_outputs or content is None:
                return content
            if isinstance(content, dict):
                return {name: normalize(text) for name, text in content.items()}
            return normalize(content)

        if set(outputs) <= {"out"}:
            # The original #231 document shape, so its cached baselines stay comparable.
            document["output"] = output_of(outputs["out"]) if outputs else None
        else:
            document["outputs"] = {label: output_of(path) for label, path in outputs.items()}
        cases[name] = json.dumps(document, sort_keys=True).encode()
    return cases


BEGIN, END = "<!-- invariance-table:begin -->", "<!-- invariance-table:end -->"


def write_table(readme, report, names, differing, group_of=None):
    """Regenerates the per-group table in the README from this run."""
    def default_group(name):
        group = name.split("/")[1] if name.startswith(("cli/", "uncertainty/")) else ""
        return name.split("/")[0] + (f"/{group}" if group else "")

    group_of = group_of or default_group
    groups = {}
    for name in names:
        key = group_of(name)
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
    if not readme.exists():
        return
    text = readme.read_text()
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        readme.write_bytes((head + "\n".join(lines) + rest.split(END, 1)[1]).encode())


SUITE = {
    "issue": 231,
    "cli_cases": lambda root, mantra: CLI_CASES,
    "with_example": True,
    "report": "validation/optimizer_consolidation/reports/invariance.json",
    "readme": "validation/optimizer_consolidation/README.md",
    "cache": "target/consolidation-baseline-cases",
    "diff": "target/consolidation-diff",
    "group_of": None,
}


def refusals(cases, declared):
    """The cases that end in an error (a command line's exit code, or the error or panic that
    `fit_characterization` writes) and match no pattern of `declared`, then the patterns of
    `declared` that no such case matches. Two builds that refuse a case alike agree on its bytes
    and have compared nothing else."""
    def failed(data):
        try:
            document = json.loads(data)
        except ValueError:
            return False
        return isinstance(document, dict) and (
            document.get("returncode", 0) != 0 or set(document) in ({"error"}, {"panic"}))

    refused = sorted(name for name, data in cases.items() if failed(data))
    return ([n for n in refused if not any(fnmatch.fnmatch(n, p) for p in declared)],
            [p for p in declared if not any(fnmatch.fnmatch(n, p) for n in refused)])


def baseline_worktree(root, baseline_rev):
    """The pinned worktree under target/, checked out at `baseline_rev`. Shared by every suite."""
    worktree = root / "target/consolidation-baseline"
    if worktree.exists():
        current = sh(["git", "rev-parse", "HEAD"], worktree, capture=True)
        if current != baseline_rev:
            sh(["git", "checkout", "-q", "--detach", baseline_rev], worktree)
    else:
        sh(["git", "worktree", "add", "-q", "--detach", str(worktree), baseline_rev], root)
    return worktree


def run(suite, argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("baseline")
    parser.add_argument("--expect", action="append", default=[])
    parser.add_argument("--filter", default=None)
    for flag, options in suite.get("arguments", {}).items():
        parser.add_argument(flag, **options)
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()

    baseline_rev = sh(["git", "rev-parse", "--verify", f"{args.baseline}^{{commit}}"], root, capture=True)
    head_rev = sh(["git", "rev-parse", "HEAD"], root, capture=True)
    dirty = bool(sh(["git", "status", "--porcelain", "--untracked-files=no"], root, capture=True))

    worktree = baseline_worktree(root, baseline_rev)
    # The baseline has its own target directory: sharing the working tree's would rebuild both
    # sides on every run and let one side's artifacts stand in for the other's.
    baseline_target = root / "target/consolidation-baseline-target"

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
        cli_cases = suite["cli_cases"](root, new_binaries[1])
        with_example = suite["with_example"]

        # A commit's outputs do not change, so the baseline side is built and run once per
        # (commit, filter, case list) and kept under target/.
        normalize_outputs = suite.get("normalize_outputs", False)
        case_key = hashlib.sha256(
            json.dumps([cli_cases, normalize_outputs], sort_keys=True).encode()).hexdigest()[:12]
        cache_name = f"{baseline_rev}-{args.filter or 'all'}"
        if cli_cases is not CLI_CASES:
            cache_name += f"-{case_key}"
        cache = root / suite["cache"] / f"{cache_name}.json"
        if cache.exists():
            print(f"baseline {baseline_rev[:10]}: cached outputs", flush=True)
            baseline = {name: text.encode() for name, text in json.loads(cache.read_text()).items()}
        else:
            print(f"building baseline {baseline_rev[:10]} ...", flush=True)
            baseline_binaries = build(worktree, baseline_target)
            print("running baseline ...", flush=True)
            baseline = run_tree(worktree, *baseline_binaries, tmp / "baseline", args.filter,
                                cli_cases, with_example, normalize_outputs)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(json.dumps({name: data.decode() for name, data in baseline.items()}).encode())
        print("running working tree ...", flush=True)
        new = run_tree(root, *new_binaries, tmp / "new", args.filter, cli_cases, with_example,
                       normalize_outputs)
        # Fields that differ between two runs of one build (wall clocks, timestamps) are removed
        # from both sides at comparison time, so a cached baseline stays usable when the list grows.
        if suite.get("scrub"):
            baseline = {name: suite["scrub"](data) for name, data in baseline.items()}
            new = {name: suite["scrub"](data) for name, data in new.items()}

        names = sorted(set(baseline) | set(new))
        differing = [n for n in names if baseline.get(n) != new.get(n)]
        if differing:
            keep = root / suite["diff"]
            shutil.rmtree(keep, ignore_errors=True)
            for side, cases in (("baseline", baseline), ("new", new)):
                (keep / side).mkdir(parents=True)
                for name in differing:
                    if name in cases:
                        (keep / side / (name.replace("/", "__") + ".json")).write_bytes(cases[name])

        # A suite that lists its refusals is held to the list; a filtered run may leave some out.
        undeclared, unrefused = refusals(new, suite["refusals"]) if "refusals" in suite else ([], [])
        if args.filter:
            unrefused = []

        extra = {}
        if suite.get("after"):
            extra = suite["after"](args, root, worktree, baseline_target, baseline, tmp, cli_cases)

    expected = [n for n in differing if any(fnmatch.fnmatch(n, p) for p in args.expect)]
    unexpected = [n for n in differing if n not in expected]
    unmatched = [p for p in args.expect if not any(fnmatch.fnmatch(n, p) for n in differing)]

    digest = lambda cases, n: hashlib.sha256(cases[n]).hexdigest() if n in cases else None
    report = {
        "issue": suite["issue"],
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
        **({"undeclared_refusals": undeclared, "declared_refusals_that_ran": unrefused}
           if "refusals" in suite else {}),
        "passed": not (unexpected or unmatched or undeclared or unrefused) and extra.get("passed", True),
        **{key: value for key, value in extra.items() if key != "passed"},
        "sha256": {n: {"baseline": digest(baseline, n), "new": digest(new, n)} for n in names},
    }
    # A filtered run is a development aid; only a full run is evidence.
    if not args.filter:
        out_path = root / suite["report"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
        write_table(root / suite["readme"], report, names, differing, suite["group_of"])

    print(f"{report['identical']}/{len(names)} cases identical to {baseline_rev[:10]}")
    for label, items in (("expected difference", expected), ("UNEXPECTED difference", unexpected),
                         ("expected pattern matched nothing", unmatched),
                         ("UNDECLARED refusal, nothing compared", undeclared),
                         ("declared refusal that did not refuse", unrefused)):
        for item in items:
            print(f"  {label}: {item}")
    if differing:
        print(f"differing documents kept under {suite['diff']}/{{baseline,new}}/")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    run(SUITE)
