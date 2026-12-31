#!/usr/bin/env python3
"""Issue #425: a code generator and a device runtime stay out of the supported library.

`mantra-kernel-jit` compiles recorded kernel programs to machine code with Cranelift, and
`mantra-kernel-cuda` runs them on a CUDA device through cudarc. Each is an optional back end: the supported library surface (`mantra-api`), the `mantra` binary as it builds
by default, and the R package must build and behave the same without it. This check fails when

- a crate other than `mantra-kernel-jit` names a `cranelift*` dependency, or one other than
  `mantra-kernel-cuda` a `cudarc*` dependency, in any section;
- any of them is reachable through ordinary dependencies from `mantra-api` (any feature),
  from `mantra-cli`'s library with no default feature (what a dependent that turns them off
  links), from `mantra-tui`, or from the R package's manifest with the features it asks for.

The `mantra` binary itself links `mantra-kernel-jit` through `mantra-cli`'s default `kernel-jit` feature and
installs it at start (`src/main.rs`); every compiled step gives the engine's bits.

`mantra-model-text` (issue #503) is fenced the same way: `mantra dsl` is the `mantra` binary's own, and
the R package and the explorer (`mantra-tui`) build without the language. It has no dependency of its
own to keep from other crates, only the crates that may not reach it.

A dev-dependency is not followed: it builds for a crate's own tests and reaches no dependent. An
optional dependency counts where a feature that is on names it.

`--self-test` runs the reachability rule on manifests that break it, so the check cannot pass by
finding nothing.

Usage: check_optional_backends.py [ROOT] [--self-test]
"""

import sys
import tomllib
from pathlib import Path

# Each fenced crate and the prefix of the dependencies only it may name.
BACKENDS = {"mantra-kernel-jit": "cranelift", "mantra-kernel-cuda": "cudarc"}
# What no root below reaches: the back ends, and the model language, an optional part of the binary.
OUTSIDE = (*BACKENDS, "mantra-model-text")
# The crate the self-test's manifests are written about.
FENCED = "mantra-kernel-jit"
R_MANIFEST = "bindings/r/src/rust/Cargo.toml"
SECTIONS = ("dependencies", "build-dependencies")


def tables(manifest, sections):
    """Every dependency table of `sections`, the target-specific ones included."""
    found = [manifest.get(section, {}) for section in sections]
    for target in manifest.get("target", {}).values():
        found.extend(target.get(section, {}) for section in sections)
    return found


def enabled(manifest, requested, default):
    """The features on, closed under `feature = ["other", "dep:name", "name/feature"]`."""
    features = manifest.get("features", {})
    on, pending = set(), list(requested) + (["default"] if default else [])
    while pending:
        name = pending.pop()
        if name in on:
            continue
        on.add(name)
        pending.extend(features.get(name, []))
    return on


def edges(manifest, requested=(), default=True, every_feature=False):
    """`{crate: (features asked of it, its defaults on)}` over the ordinary dependencies in force."""
    on = enabled(manifest, requested, default)
    named = {entry.removeprefix("dep:").split("/")[0].rstrip("?") for entry in on}
    out = {}
    for table in tables(manifest, SECTIONS):
        for name, spec in table.items():
            spec = spec if isinstance(spec, dict) else {}
            crate = spec.get("package", name)
            if spec.get("optional") and not every_feature and name not in named:
                continue
            asked = set(spec.get("features", []))
            asked |= {entry.split("/", 1)[1] for entry in on if entry.startswith(name + "/")}
            previous = out.get(crate, (set(), False))
            out[crate] = (previous[0] | asked, previous[1] or spec.get("default-features", True))
    return out


def reaches(manifests, start, target):
    """The dependency path from a root to `target`, or `None`. `start` is `[(crate, features,
    defaults, every_feature)]`; only workspace crates (those in `manifests`) are followed."""
    pending = [(crate, frozenset(features), default, every, (label,)) for label, crate, features, default, every in start]
    seen = set()
    while pending:
        crate, features, default, every, path = pending.pop()
        if crate == target:
            return path
        key = (crate, features, default, every)
        if key in seen or crate not in manifests:
            continue
        seen.add(key)
        for name, (asked, defaults) in edges(manifests[crate], features, default, every).items():
            pending.append((name, frozenset(asked), defaults, False, path + (name,)))
    return None


def check(root):
    manifests = {}
    problems = []
    for path in sorted((root / "crates").glob("*/Cargo.toml")):
        manifest = tomllib.loads(path.read_text())
        name = manifest["package"]["name"]
        manifests[name] = manifest
        for table in tables(manifest, SECTIONS + ("dev-dependencies",)):
            for dependency, spec in table.items():
                crate = spec.get("package", dependency) if isinstance(spec, dict) else dependency
                for owner, prefix in BACKENDS.items():
                    if crate.startswith(prefix) and name != owner:
                        problems.append(f"crates/{path.parent.name}/Cargo.toml: {crate} is a dependency; "
                                        f"only {owner} depends on {prefix}")
    workspace = tomllib.loads((root / "Cargo.toml").read_text())
    for dependency in workspace.get("workspace", {}).get("dependencies", {}):
        for owner, prefix in BACKENDS.items():
            if dependency.startswith(prefix):
                problems.append(f"Cargo.toml: {dependency} is a workspace dependency; {owner} pins its own")
    roots = [("mantra-api (any feature)", "mantra-api", (), True, True),
             ("mantra-cli (no default features)", "mantra-cli", (), False, False),
             ("mantra-tui", "mantra-tui", (), True, False)]
    r_manifest = root / R_MANIFEST
    if r_manifest.exists():
        manifests["mantra-r"] = tomllib.loads(r_manifest.read_text())
        roots.append(("the R package", "mantra-r", (), True, False))
    for one in roots:
        for owner in OUTSIDE:
            path = reaches(manifests, [one], owner)
            if path:
                problems.append(f"{owner} is reachable: {' -> '.join(path)}")
    return problems


def self_test():
    jit = {"package": {"name": FENCED}}
    leaf = {"package": {"name": "leaf"}}
    cases = {
        "a direct dependency": ({"dependencies": {FENCED: {"path": "x"}}}, True),
        "through another crate": ({"dependencies": {"leaf": {"path": "x"}}}, True),
        "an optional dependency a default feature names": (
            {"dependencies": {FENCED: {"path": "x", "optional": True}},
             "features": {"default": ["jit"], "jit": ["dep:" + FENCED]}}, True),
        "an optional dependency no default feature names": (
            {"dependencies": {FENCED: {"path": "x", "optional": True}}, "features": {"jit": ["dep:" + FENCED]}}, False),
        "a dev-dependency": ({"dev-dependencies": {FENCED: {"path": "x"}}}, False),
    }
    for name, (root_manifest, expected) in cases.items():
        through = dict(leaf, dependencies={FENCED: {"path": "x"}}) if name == "through another crate" else leaf
        manifests = {"root": dict(root_manifest, package={"name": "root"}), "leaf": through, FENCED: jit}
        found = reaches(manifests, [("root", "root", (), True, False)], FENCED) is not None
        if found != expected:
            raise SystemExit(f"check_optional_backends self-test: {name}: reachable={found}, expected {expected}")
    # A feature the dependent asks for by name turns the optional dependency on.
    middle = {"package": {"name": "middle"}, "dependencies": {FENCED: {"path": "x", "optional": True}},
              "features": {"jit": ["dep:" + FENCED]}}
    asking = {"package": {"name": "root"}, "dependencies": {"middle": {"path": "x", "features": ["jit"]}}}
    if reaches({"root": asking, "middle": middle, FENCED: jit}, [("root", "root", (), True, False)], FENCED) is None:
        raise SystemExit("check_optional_backends self-test: a requested feature was not followed")
    # Every feature of the library surface counts, on or not.
    library = {"package": {"name": "root"}, "dependencies": {FENCED: {"path": "x", "optional": True}}}
    if reaches({"root": library, FENCED: jit}, [("root", "root", (), True, True)], FENCED) is None:
        raise SystemExit("check_optional_backends self-test: an optional dependency of the library was not counted")


def main():
    arguments = [argument for argument in sys.argv[1:] if argument != "--self-test"]
    self_test()
    if "--self-test" in sys.argv[1:]:
        print("optional back ends: the self-test's broken manifests are each caught")
        return
    root = Path(arguments[0] if arguments else ".").resolve()
    problems = check(root)
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"optional back ends: {', '.join(OUTSIDE)} are outside the supported library, the explorer "
          "and the R package")


if __name__ == "__main__":
    main()
