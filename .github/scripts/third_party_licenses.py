#!/usr/bin/env python3
"""Writes the licence files of every crate linked into `mantra` and `mantra-ui` into one document.

Usage: third_party_licenses.py TARGET_TRIPLE OUTPUT

A crate that ships no licence file is listed with its declared SPDX expression, so none is
silently left out.
"""
import json
import subprocess
import sys
from pathlib import Path

target, output = sys.argv[1], Path(sys.argv[2])
metadata = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", target]))
packages = {p["id"]: p for p in metadata["packages"]}
nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
# The two programs a release distributes.
roots = [i for i, p in packages.items() if p["name"] in ("mantra-cli", "mantra-tui")]

seen, queue = set(), list(roots)
while queue:
    current = queue.pop()
    if current in seen:
        continue
    seen.add(current)
    for dep in nodes[current]["deps"]:
        # A dev-dependency is not linked into the binary.
        if any(kind["kind"] != "dev" for kind in dep["dep_kinds"]):
            queue.append(dep["pkg"])

sections = ["Licences of the crates linked into this build of MANTRA.\n"]
for package in sorted((packages[i] for i in seen), key=lambda p: (p["name"], p["version"])):
    if package["source"] is None:
        continue  # MANTRA's own crates, under LICENSE.
    directory = Path(package["manifest_path"]).parent
    files = sorted(f for f in directory.iterdir() if f.is_file()
                   and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "UNLICENSE")))
    sections.append(f"\n{'=' * 80}\n{package['name']} {package['version']}  "
                    f"({package['license'] or 'licence file only'})\n{package['repository'] or ''}\n")
    for file in files:
        sections.append(f"\n--- {file.name}\n{file.read_text(encoding='utf-8', errors='replace')}")
    if not files:
        sections.append("\nThe crate ships no licence file; its declared licence is above.\n")
output.write_text("".join(sections), encoding="utf-8")
print(f"{len(seen)} crates")
