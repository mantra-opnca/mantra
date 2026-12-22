#!/usr/bin/env python3
"""Fetches the source files `validation/neural_published/sources.json` lists for arm A (issue #448)
into an empty directory outside this repository, and refuses one whose SHA-256 differs. Their licence
allows no copy here.

    python3 -I validation/scripts/neural_published_sources.py DIRECTORY
"""

import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def checked(name, data, expected):
    found = hashlib.sha256(data).hexdigest()
    if found != expected:
        raise SystemExit(f"{name}: SHA-256 {found}, expected {expected}")
    return data


def main():
    target = Path(sys.argv[1]).resolve()
    if target.is_relative_to(ROOT):
        raise SystemExit("choose a directory outside this repository")
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise SystemExit(f"{target} is not empty")
    arm = json.loads((ROOT / "validation/neural_published/sources.json").read_text())["arm_a"]
    for entry in arm["files"]:
        with urllib.request.urlopen(entry["url"], timeout=120) as response:
            data = checked(entry["file"], response.read(), entry["sha256"])
        (target / entry["file"]).write_bytes(data)
    with zipfile.ZipFile(target / "PSP4-14-5-s005.zip") as archive:  # read in place, never unpacked
        inside = {}
        for entry in arm["inside_the_zip"]:
            member, = [n for n in archive.namelist()
                       if n.endswith(entry["file"]) and "__MACOSX" not in n]
            inside[entry["file"]] = checked(entry["file"], archive.read(member), entry["sha256"])
    text = inside["Monolix/theophylline_NODE_model.txt"].decode("utf-8", "replace")
    inputs = re.search(r"input\s*=\s*\{([^}]*)\}", text).group(1).split(",")
    weights = [x.strip() for x in inputs if re.match(r"\s*[wb]", x, re.I)]
    if len(weights) != arm["parameter_count"]["count"]:
        raise SystemExit(f"the Monolix file lists {len(weights)} weights and biases")
    print(f"{len(arm['files'])} files checked; the Monolix file lists {len(weights)} weights and biases")


if __name__ == "__main__":
    main()
