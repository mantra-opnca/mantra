#!/usr/bin/env python3
"""Issue #174: which tests run where, stated in the tests themselves.

* An ignored test says why. `#[ignore = "heavy: run with just check-heavy"]` is a test
  `just check-heavy` runs. Any other ignored test is `#[ignore = "on demand: run with just <recipe>"]`,
  is named `on_demand_*` (which `check-heavy` skips) and names a recipe the justfile has. A bare
  `#[ignore]` would be run by `check-heavy` without anyone having decided it should be, which is how a
  timing spike came to rewrite a committed report on every heavy run.
* No doc comment holds a Rust doctest: `just check` runs `--lib --bins --tests`, not `--doc`, so a
  fence that opens without a language tag (or as `rust`) would never run. Use ```text.
* An example with `test = true` is run by `just check` by name, since `--tests` does not build it.

Usage: check_test_rules.py [ROOT]
"""

import re
import sys
from pathlib import Path

HEAVY = "heavy: run with just check-heavy"
ON_DEMAND = re.compile(r"^on demand: run with just ([a-z0-9-]+)$")
IGNORE = re.compile(r"#\[ignore(?:\s*=\s*\"([^\"]*)\")?\s*\]")
FUNCTION = re.compile(r"\bfn\s+(\w+)")
RECIPE = re.compile(r"^([a-z0-9][a-z0-9-]*)(?:\s[^:=]*)?:(?!=)", re.M)
DOC = re.compile(r"^\s*//[/!]\s?(.*)$")


def recipe_body(justfile, name):
    match = re.search(rf"^{re.escape(name)}(?:\s[^:]*)?:\n((?:[ \t]+.*\n|\n)*)", justfile, re.M)
    return match.group(1) if match else ""


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    justfile = (root / "justfile").read_text()
    recipes = set(RECIPE.findall(justfile))
    problems = []
    for source in sorted((root / "crates").rglob("*.rs")):
        relative = source.relative_to(root).as_posix()
        if "/target/" in relative:
            continue
        lines = source.read_text().splitlines()
        fence_open = False
        for index, line in enumerate(lines):
            number = index + 1
            doc = DOC.match(line)
            if doc and doc.group(1).strip().startswith("```"):
                if not fence_open:
                    tag = doc.group(1).strip()[3:].strip()
                    if tag in ("", "rust"):
                        problems.append(f"{relative}:{number}: a doc fence opens as Rust; use ```text")
                fence_open = not fence_open
            code = line.split("//", 1)[0]
            ignore = IGNORE.search(code)
            if not ignore:
                continue
            reason = ignore.group(1)
            name = next(
                (m.group(1) for later in lines[index + 1 : index + 8] if (m := FUNCTION.search(later))),
                None,
            )
            where = f"{relative}:{number}"
            if reason is None:
                problems.append(f"{where}: a bare #[ignore]; state `{HEAVY}` or `on demand: run with just <recipe>`")
            elif reason == HEAVY:
                # `--skip` matches a substring of the test's path.
                if name and "on_demand_" in name:
                    problems.append(f"{where}: `{name}` is heavy, so `check-heavy` must not skip it")
            elif on_demand := ON_DEMAND.match(reason):
                if on_demand.group(1) not in recipes:
                    problems.append(f"{where}: no `just {on_demand.group(1)}` recipe")
                if not (name and name.startswith("on_demand_")):
                    problems.append(f"{where}: an on-demand test is named `on_demand_*` (found `{name}`)")
            else:
                problems.append(f"{where}: unrecognized ignore reason {reason!r}")
    check = recipe_body(justfile, "check")
    for manifest in sorted((root / "crates").glob("*/Cargo.toml")):
        text = manifest.read_text()
        for block in re.findall(r"\[\[example\]\]\n((?:[^\[].*\n?)*)", text):
            name = re.search(r'name\s*=\s*"([^"]+)"', block)
            if name and re.search(r"^test\s*=\s*true", block, re.M):
                if f"--example {name.group(1)}" not in check:
                    problems.append(
                        f"{manifest.relative_to(root)}: example `{name.group(1)}` has tests; "
                        "`just check` must run it by name"
                    )
    if problems:
        sys.exit("test rules:\n  " + "\n  ".join(problems))
    print("test rules: every ignored test states where it runs; no doctest is skipped")


if __name__ == "__main__":
    main()
