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
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

EXAMPLE = re.compile(r"target/release/examples/([A-Za-z0-9_]+)|--example[ =]([A-Za-z0-9_]+)|[\"']--example[\"'],\s*[\"']([A-Za-z0-9_]+)")
SCRIPT = re.compile(r"validation/[A-Za-z0-9_/]+\.py")
JUST = re.compile(r"just ([a-z0-9-]+)")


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


def used(root, recipe):
    dumped = json.loads(
        subprocess.run(["just", "--dump", "--dump-format", "json"], cwd=root, check=True, capture_output=True, text=True).stdout
    )
    text = recipe_text(dumped, recipe, set())
    found = names(text)
    for script in sorted(set(SCRIPT.findall(text))):
        path = root / script
        if path.is_file():
            found |= names(path.read_text())
    return found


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
    wanted = used(root, arguments.recipe)
    missing = sorted(wanted - existing(root))
    if missing:
        sys.exit("the validation recipe names examples that do not exist: " + ", ".join(missing))
    if arguments.list:
        print("\n".join(sorted(wanted)))
        return
    command = ["cargo", "build", "--release", "--workspace", "--bins"]
    for name in sorted(wanted):
        command += ["--example", name]
    print(f"building {len(wanted)} validation examples", flush=True)
    sys.exit(subprocess.run(command, cwd=root).returncode)


if __name__ == "__main__":
    main()
