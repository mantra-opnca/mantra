#!/usr/bin/env python3
"""Build the release binaries `just validation` runs, and no others (issue #174).

The recipe used to build every example of the workspace (167 single-codegen-unit, thin-LTO
binaries: 42 minutes after a change to the engine) when it runs 80 of them. This reads the examples
the recipe names, in its own lines, in the recipes it calls (`just X`) and in the Python scripts
those lines run, and builds exactly those with the `mantra` binary.

    build_validation_examples.py [ROOT] [--recipe validation-serial] [--list]

It fails, naming the example, when the recipe or a script names one that does not exist. An example
a script launches by a name built at run time is not seen here: that run fails on the missing
binary, and the name goes in the script as a literal.

Issue #374: it also builds every release test a study runs through `release.py test` (its
`--test NAME`s, and `--lib` of a package), in the same `--workspace` selection as the binaries, so
cargo resolves one set of features and builds `mantra-engine` and `mantra-fit` once. It writes what
it built, binaries, examples and test executables, to `target/release/validation-prebuilt.json`,
which `run_validation.py` hands to the studies (`release.py`). A `--lib` test is its own selection
(cargo builds the unit tests of every selected library), one more build of its package's tree.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

EXAMPLE = re.compile(r"target/release/examples/([A-Za-z0-9_]+)|--example[ =]([A-Za-z0-9_]+)|[\"']--example[\"'],\s*[\"']([A-Za-z0-9_]+)")
SCRIPT = re.compile(r"validation/[A-Za-z0-9_/]+\.py")
MANIFEST = "target/release/validation-prebuilt.json"
# This script and the one that runs what it builds: their own text names no study's target.
OWN = {"validation/scripts/build_validation_examples.py", "validation/scripts/release.py"}
JUST = re.compile(r"just ([a-z0-9-]+)")
# `release.py test -p PACKAGE --test NAME ... | --lib`, in a recipe line or a script's argument list
# once its quotes and commas are dropped.
RELEASE_TEST = re.compile(r"release\.py\s*\)?\s+test\s+-p\s+([A-Za-z0-9_-]+)((?:\s+--test\s+[A-Za-z0-9_]+|\s+--lib)+)")


def names(text):
    return {next(group for group in match.groups() if group) for match in EXAMPLE.finditer(text)}


def recipe_text(dumped, name, seen):
    if name in seen or name not in dumped["recipes"]:
        return ""
    seen.add(name)
    text = []
    for fragments in dumped["recipes"][name]["body"]:
        line = "".join(fragment if isinstance(fragment, str) else "" for fragment in fragments)
        text.append(line)
        for called in JUST.findall(line):
            text.append(recipe_text(dumped, called, seen))
    return "\n".join(text)


def tests_named(text):
    """{(package, target)} of the `release.py test` lines in `text`; `lib` is a package's unit tests."""
    found = set()
    for match in RELEASE_TEST.finditer(re.sub(r"[\"',]", " ", text)):
        package, flags = match.group(1), match.group(2).split()
        found |= {(package, flags[i + 1]) for i, flag in enumerate(flags) if flag == "--test"}
        found |= {(package, "lib")} if "--lib" in flags else set()
    return found


def used(root, recipe):
    """(examples, tests) the recipe runs, in its own lines, the recipes it calls and their scripts."""
    dumped = json.loads(
        subprocess.run(["just", "--dump", "--dump-format", "json"], cwd=root, check=True, capture_output=True, text=True).stdout
    )
    text = recipe_text(dumped, recipe, set())
    found, tests = names(text), tests_named(text)
    for script in sorted(set(SCRIPT.findall(text)) - OWN):
        path = root / script
        if path.is_file():
            source = path.read_text()
            found |= names(source)
            tests |= tests_named(source)
    return found, tests


def existing(root):
    metadata = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--no-deps", "--format-version", "1", "--offline"],
            cwd=root, check=True, capture_output=True, text=True,
        ).stdout
    )
    return {
        target["name"]
        for package in metadata["packages"]
        for target in package["targets"]
        if "example" in target["kind"]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--recipe", default="validation-serial")
    parser.add_argument("--list", action="store_true")
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    wanted, tests = used(root, arguments.recipe)
    missing = sorted(wanted - existing(root))
    if missing:
        sys.exit("the validation recipe names examples that do not exist: " + ", ".join(missing))
    if arguments.list:
        print("\n".join(sorted(wanted) + [f"{package}/{target}" for package, target in sorted(tests)]))
        return
    manifest = {"bins": {}, "examples": {}, "tests": {}, "packages": {}}
    command = ["cargo", "build", "--release", "--workspace", "--bins"]
    for name in sorted(wanted):
        command += ["--example", name]
    print(f"building {len(wanted)} validation examples", flush=True)
    build(root, command, manifest)
    integration = sorted({target for package, target in tests if target != "lib"})
    if integration:
        print(f"building {len(integration)} release tests", flush=True)
        build(root, ["cargo", "test", "--release", "--workspace", "--no-run",
                     *[flag for name in integration for flag in ("--test", name)]], manifest)
    for package in sorted({package for package, target in tests if target == "lib"}):
        print(f"building the unit tests of {package}", flush=True)
        build(root, ["cargo", "test", "--release", "-p", package, "--no-run", "--lib"], manifest)
    for package, target in sorted(tests):
        if f"{package}/{target}" not in manifest["tests"]:
            sys.exit(f"the validation recipe runs test `{target}` of `{package}`, which cargo did not build")
    path = root / MANIFEST
    path.write_bytes((json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode())
    print(f"wrote {path.relative_to(root)}", flush=True)


def build(root, command, manifest):
    """Run a cargo build, recording each executable it reports in `manifest`."""
    process = subprocess.Popen([*command, "--message-format=json-render-diagnostics"], cwd=root,
                               stdout=subprocess.PIPE, text=True)
    for line in process.stdout:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if message.get("reason") != "compiler-artifact" or not message.get("executable"):
            continue
        target, executable = message["target"], message["executable"]
        package = Path(message["manifest_path"]).parent
        name = package_name(message["package_id"])
        manifest["packages"][name] = str(package)
        if message["profile"]["test"]:
            manifest["tests"][f"{name}/{'lib' if 'lib' in target['kind'] else target['name']}"] = executable
        elif "example" in target["kind"]:
            manifest["examples"][target["name"]] = executable
        elif "bin" in target["kind"]:
            manifest["bins"].setdefault(name, {})[target["name"]] = executable
    if process.wait():
        sys.exit(process.returncode)


def package_name(package_id):
    """The package name in a cargo package id: `path+file:///.../mantra-cli#0.1.0` (the directory
    is the name unless the id says `#name@version`) or the older `mantra-cli 0.1.0 (path+...)`."""
    if " " in package_id:
        return package_id.split(" ")[0]
    fragment = package_id.rsplit("#", 1)[-1]
    return fragment.split("@")[0] if "@" in fragment else package_id.rsplit("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]


if __name__ == "__main__":
    main()
