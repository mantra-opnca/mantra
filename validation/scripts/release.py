#!/usr/bin/env python3
"""Build, run or test a release target the way `just validation` provides it (issue #374).

Cargo resolves features once per selection of packages, so `cargo build --release -p mantra-cli` does
not reuse the prologue's `cargo build --release --workspace ...`. Each distinct selection is its own
build of `mantra-engine` and `mantra-fit`. After one change to a core crate, every such line in a
study rebuilt the engine again, one after another behind cargo's build lock: 48.7 min of prologue and
82.2 min of studies, most of it compiling. A relink of `target/release/mantra` in the middle of the
graph also removes it while another study is running it.

A study therefore never calls cargo. It calls this script, which has two modes:

    release.py build -p PACKAGE [--bin NAME | --example NAME]...
    release.py run   -p PACKAGE (--bin NAME | --example NAME) [-- ARGS]
    release.py test  -p PACKAGE (--test NAME... | --lib) [-- ARGS]

- **Under `just validation`.** `run_validation.py` names the prologue's manifest in
  `MANTRA_VALIDATION_PREBUILT`. `build` checks that each named artifact is there. `run` executes the
  prebuilt binary. `test` executes the prebuilt test binaries, as cargo would: from the package's
  directory, with `CARGO_MANIFEST_DIR` set. A target the prologue did not build is an error naming
  it, never a build.
- **Anywhere else** (a recipe run on its own). The same `cargo build|run|test --release -p PACKAGE ...`
  the line used to hold.

`build_validation_examples.py` (the prologue) reads these lines, in recipes and scripts alike, to know
what to build. `run_validation.py --check-plan` refuses a study that calls cargo itself.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PREBUILT = "MANTRA_VALIDATION_PREBUILT"
MANIFEST = "target/release/validation-prebuilt.json"


def parse(argv):
    """(kind, package, bins, examples, tests, lib, args) of a `release.py` command line."""
    if "--" in argv:
        split = argv.index("--")
        argv, args = argv[:split], argv[split + 1:]
    else:
        args = []
    parser = argparse.ArgumentParser(prog="release.py", description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["build", "run", "test"])
    parser.add_argument("-p", "--package", required=True)
    parser.add_argument("--bin", action="append", default=[])
    parser.add_argument("--example", action="append", default=[])
    parser.add_argument("--test", action="append", default=[])
    parser.add_argument("--lib", action="store_true")
    parsed = parser.parse_args(argv)
    if parsed.kind == "run" and len(parsed.bin) + len(parsed.example) != 1:
        parser.error("`run` takes one --bin or one --example")
    if parsed.kind == "test" and not (parsed.test or parsed.lib):
        parser.error("`test` takes --test NAME or --lib")
    if parsed.kind != "test" and (parsed.test or parsed.lib):
        parser.error("--test and --lib belong to `test`")
    if parsed.kind == "test" and (parsed.bin or parsed.example):
        parser.error("`test` runs test targets only")
    if parsed.kind == "build" and args:
        parser.error("`build` takes no arguments after --")
    return parsed.kind, parsed.package, parsed.bin, parsed.example, parsed.test, parsed.lib, args


def cargo_commands(kind, package, bins, examples, tests, lib, args):
    """The cargo command lines a recipe would run outside `just validation`."""
    targets = [flag for name in bins for flag in ("--bin", name)]
    targets += [flag for name in examples for flag in ("--example", name)]
    targets += [flag for name in tests for flag in ("--test", name)]
    targets += ["--lib"] if lib else []
    tail = ["--", *args] if args else []
    return [["cargo", kind, "-q", "--release", "-p", package, *targets, *tail]]


def load_manifest():
    path = os.environ.get(PREBUILT)
    if not path:
        return None
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        sys.exit(f"release.py: {PREBUILT} names {path}, which cannot be read: {error}")


def missing(what):
    sys.exit(f"release.py: the validation prologue did not build {what}; "
             "name it in a recipe or script line `build_validation_examples.py` reads")


def prebuilt_commands(manifest, kind, package, bins, examples, tests, lib, args):
    """(argv, cwd, env) of each prebuilt run; `build` only checks that the artifacts exist."""
    binaries = manifest.get("bins", {}).get(package, {})
    names = bins or (sorted(binaries) if kind == "build" and not examples else [])
    paths = []
    for name in names:
        if name not in binaries:
            missing(f"binary `{name}` of `{package}`")
        paths.append(binaries[name])
    for name in examples:
        path = manifest.get("examples", {}).get(name)
        if path is None:
            missing(f"example `{name}`")
        paths.append(path)
    for path in paths:
        if not Path(path).is_file():
            sys.exit(f"release.py: {path} is in the manifest but missing on disk")
    if kind == "build":
        return []
    if kind == "run":
        return [([paths[0], *args], None, None)]
    tests_built = manifest.get("tests", {})
    directory = manifest.get("packages", {}).get(package)
    if directory is None:
        missing(f"any test of `{package}`")
    env = {**os.environ, "CARGO_MANIFEST_DIR": directory, "CARGO_PKG_NAME": package}
    runs = []
    for key in [f"{package}/{name}" for name in tests] + ([f"{package}/lib"] if lib else []):
        if key not in tests_built:
            missing(f"test `{key}`")
        runs.append(([tests_built[key], *args], directory, env))
    return runs


def main(argv=None):
    command = parse(sys.argv[1:] if argv is None else argv)
    manifest = load_manifest()
    if manifest is None:
        for line in cargo_commands(*command):
            code = subprocess.run(line).returncode
            if code:
                return code
        return 0
    for line, cwd, env in prebuilt_commands(manifest, *command):
        code = subprocess.run(line, cwd=cwd, env=env).returncode
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
