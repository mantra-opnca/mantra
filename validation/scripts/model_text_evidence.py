#!/usr/bin/env python3
"""Every-commit evidence for issue #503: `mantra dsl` on the example library, through the binary.

Every package of every example `examples/models/catalog.toml` lists, and the packages of the golden
run bundles, is exported to text, laid out twice, checked, built again and compared with the file it
came from: declaration by declaration here, and by the semantic hash `mantra inspect-model` gives
both. Then four documents are changed as a faulty translator would change them, and the same
comparison must refuse each. Nothing under `examples/` is written.

    python3 validation/scripts/model_text_evidence.py . [--mantra target/release/mantra]
"""

import argparse
import hashlib
import json
import random
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path

LAYER = Path("validation/model_text")
BUNDLES = "validation/run-bundle"
CURRENT = "mantra.model-package/v1alpha5"


class Mantra:
    def __init__(self, root, binary, scratch):
        self.root, self.binary, self.scratch = root, binary, Path(scratch)

    def __call__(self, *args, text=None, fails=False):
        done = subprocess.run([self.binary, *map(str, args)], cwd=self.root, input=text,
                              capture_output=True, text=True, timeout=60)
        if done.returncode and not fails:
            raise SystemExit(f"mantra {' '.join(map(str, args))}\n{done.stderr}")
        return done.stdout

    def build(self, text):
        return json.loads(self("dsl", "build", "-", text=text))

    def semantic_hash(self, package):
        path = self.scratch / "package.json"
        path.write_bytes(json.dumps(package).encode())
        return json.loads(self("inspect-model", path))["semantic_hash"]


def differences(a, b, at=""):
    """The paths where two JSON values differ. The grammar reads an optional field that is empty as
    one that is left out, so those two are the same here."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(a.keys() | b.keys()):
            one, other = a.get(key), b.get(key)
            if (key not in a or key not in b) and one in (None, [], {}) and other in (None, [], {}):
                continue
            out += differences(one, other, f"{at}/{key}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [path for i, (x, y) in enumerate(zip(a, b)) for path in differences(x, y, f"{at}/{i}")]
    number = (int, float)
    if isinstance(a, number) and isinstance(b, number) and not isinstance(a, bool) and not isinstance(b, bool):
        return [] if float(a) == float(b) else [at]
    return [] if type(a) is type(b) and a == b else [at]


def squeezed(text):
    """The document with no indentation and no alignment. A blank line is the author's, and stays."""
    lines = [re.sub(r" +", " ", line.strip()) if '"' not in line else line.strip() for line in text.splitlines()]
    return "\n".join(lines) + "\n"


def round_trip(mantra, path):
    """One package file through text and back."""
    source = (mantra.root / path).read_text()
    original = json.loads(source)
    text = mantra("dsl", "export", path)
    once = mantra("dsl", "fmt", "-", text=text)
    check = json.loads(mantra("dsl", "check", "--format", "json", "-", text=text, fails=True))
    built = mantra.build(text)
    found = differences(original, built)
    hashes = [mantra.semantic_hash(package) for package in (original, built)]
    return {
        "package": str(path),
        "text_lines": len(text.splitlines()),
        "json_lines": len(json.dumps(original, indent=2).splitlines()),
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "semantic_hash": hashes[0],
        "canonical_digest": check["canonical_digest"],
        "differences": found,
        "checks": {
            "the text checks with no error": check["status"] == "compiles",
            "formatting the export changes nothing": once == text,
            "formatting twice changes nothing": mantra("dsl", "fmt", "-", text=once) == once,
            "a squeezed copy is laid out as the export": mantra("dsl", "fmt", "-", text=squeezed(text)) == text,
            "the rebuilt package is the original": not found,
            "the semantic hash is the original's": hashes[0] == hashes[1] == check["semantic_hash"],
            "a second export is the first": mantra("dsl", "export", "-", text=json.dumps(built)) == text,
        },
    }


def only(text, pattern, change):
    """`text` with `change` made where `pattern` matches; a control that changes nothing is no control."""
    new, count = re.subn(pattern, change, text, flags=re.M)
    if not count or new == text:
        raise SystemExit(f"a control found nothing to change: {pattern}")
    return new


def sorted_parameters(text, _):
    """The rows of each parameter section in the order of their names."""
    blocks = re.split(r"\n\n", text)
    for i, block in enumerate(blocks):
        head, *rows = block.split("\n")
        if head in ("Structural parameters", "Residual parameters"):
            blocks[i] = "\n".join([head, *sorted(rows)])
    return "\n\n".join(blocks)


def redrawn_weights(text, package):
    """Every weight and bias of the package's networks drawn again."""
    draw = random.Random(1)
    ids = [slot["parameter"] for network in package["scientific_model"]["networks"] for layer in network["layers"]
           for name in ("weights", "bias") for slot in layer.get(name) or [] if "parameter" in slot]
    if not ids:
        raise SystemExit("no weight found")
    for name in ids:
        text = only(text, rf"^(    {re.escape(name)} += )\S+", lambda m: f"{m[1]}{draw.uniform(-1, 1):.6f}")
    return text


CONTROLS = [
    ("parameters written in the order of their names", "irt-mixed-item-3pl", sorted_parameters),
    ("a declared covariance factor left out", "frem-covariates",
     lambda text, _: only(text, r"^    factor .*\n", "")),
    ("network weights drawn again", "neural-covariate-effect", redrawn_weights),
    ("a free covariance at zero read as a fixed one", "one-compartment-iv-bolus",
     lambda text, _: only(only(text, r"^    covariance ETA_CL, ETA_V.*\n", ""),
                          r"Structure = dense", "Structure = blocks (ETA_CL), (ETA_V)")),
]


def control(mantra, name, slug, change):
    path = f"examples/models/{slug}/model.json"
    original = json.loads((mantra.root / path).read_text())
    text = change(mantra("dsl", "export", path), original)
    built = mantra.build(text)
    found = differences(original, built)
    return {
        "control": name,
        "package": path,
        "caught": bool(found),
        "differences": len(found),
        "first_difference": found[0] if found else None,
        "semantic_hash_moved": mantra.semantic_hash(original) != mantra.semantic_hash(built),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mantra", default="target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    catalog = tomllib.loads((root / "examples/models/catalog.toml").read_text())
    groups = {}
    for section in catalog["section"]:
        paths = []
        for slug in section["examples"]:
            found = sorted((root / "examples/models" / slug).glob("*model.json"))
            if not found:
                raise SystemExit(f"{slug} is in the catalog and has no package")
            paths += found
        groups[section["title"]] = paths
    groups["Golden run bundles"] = sorted((root / BUNDLES).glob("golden_bundle*/model/package.json"))
    with tempfile.TemporaryDirectory() as scratch:
        mantra = Mantra(root, str(root / args.mantra), scratch)
        cases = [{"group": group, **round_trip(mantra, path.relative_to(root))}
                 for group, paths in groups.items() for path in paths
                 if json.loads(path.read_text())["schema_version"] == CURRENT]
        controls = [control(mantra, *case) for case in CONTROLS]
    listed = sum(map(len, groups.values()))
    failures = [f"{c['package']}: {name}" for c in cases for name, good in c["checks"].items() if not good]
    failures += [f"not caught: {c['control']}" for c in controls if not c["caught"]]
    if len(cases) != listed:
        failures.append(f"{listed - len(cases)} packages are not {CURRENT}")
    if len(groups["Golden run bundles"]) < 3:
        failures.append("fewer than three golden bundles")
    report = {
        "schema_version": "mantra.model-text-evidence/v1",
        "issue": 503,
        "packages": listed,
        "failures": failures,
        "controls": controls,
        "cases": cases,
    }
    path = root / LAYER / "reports" / "model_text.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"{len(cases)} packages, {len(controls)} controls, {len(failures)} failures")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
