#!/usr/bin/env python3
"""Every-commit evidence for issue #503: `mantra dsl` on the example library, through the binary.

Every package of every example `examples/models/catalog.toml` lists, and the packages of the golden
run bundles, is exported to text, laid out twice, checked, built again and compared with the file it
came from: declaration by declaration here, and by the semantic hash `mantra inspect-model` gives
both. Then four documents are changed as a faulty translator would change them, and the same
comparison must refuse each. The documents written with an extension, the committed compositions,
one study of three builds under three sets of settings, and the way back from each of its runs to a
document follow. Last are the documents that are figures (issue #516), each value of which is read here
from its source a second time, and a fit with figures after it beside the same fit without. Nothing
under `examples/` is written.

    python3 validation/scripts/model_text_evidence.py . [--mantra target/release/mantra]
"""

import argparse
import csv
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


def worked_document(mantra, path):
    """A document written by hand with an extension, against the committed package it is of."""
    package = f"examples/models/{path.stem}/model.json"
    original = json.loads((mantra.root / package).read_text())
    core = mantra("dsl", "expand", path)
    found = differences(original, json.loads(mantra("dsl", "build", path)))
    return {"document": str(path), "package": package, "lines": len(path.read_text().splitlines()),
            "core_lines": len(core.splitlines()),
            "checks": {"the document builds to the package": not found,
                       "its core rows build to the package": not differences(original, mantra.build(core))}}


def composition(mantra, path):
    """A composition as documents, against what `mantra compose` makes of it."""
    children = [["--child", f"{child['namespace']}={child['source']}"]
                for child in json.loads((mantra.root / path).read_text())["children"]]
    children = [word for pair in children for word in pair]
    with tempfile.TemporaryDirectory(dir=mantra.scratch) as scratch:
        at = Path(scratch)
        mantra("compose", path, *children, "--output", at / "theirs.json", "--record", at / "their-record.json")
        mantra("dsl", "export", path, *children, "-o", at / "study.mantra")
        mantra("dsl", "build", at / "study.mantra", "-o", at / "ours.json", "--record", at / "our-record.json")
        read = {name: json.loads((at / f"{name}.json").read_text())
                for name in ("theirs", "ours", "their-record", "our-record")}
        return {"composition": str(path), "models": len(children) // 2,
                "lines": len((at / "study.mantra").read_text().splitlines()),
                "checks": {"the document makes the package `mantra compose` makes": read["ours"] == read["theirs"],
                           "and its record": read["our-record"] == read["their-record"]}}


STUDY = """
Data
    Events = "events.json"

Fit settings
    Max iterations = 2
    Uncertainty = none
    Allow fewer subjects than Omega coordinates = yes

Fit settings quick
    Max iterations = 1

Fit settings careful
    ODE relative tolerance = 1e-9

Add lumped occasion variability clearance
    Parameter = CL_i
    Block = IIV
    Variance = 0.05
    Max occasions = 2
    Occasion effects = first_visit, second_visit
    Starts at = each dose
    Before first = reject
    Sharing = independent

Construct FREM size
    Covariate WT = log, reference 70
    Targets = ETA_CL, ETA_V

Build occasions
    Add lumped occasion variability = clearance

Build covariates
    Construct FREM = size
"""
BUILDS, SETS = ("base", "covariates", "occasions"), ("default", "quick", "careful")
RESULTS = ("estimates.json", "subject-results.json", "configuration.json", "runtime-policy.json")


def study(mantra):
    """Three builds under three sets of settings, each fitted from the document, by the command its build
    prints, and from the document its own run is exported as."""
    rows = []
    with tempfile.TemporaryDirectory(dir=mantra.scratch) as scratch:
        at = Path(scratch)
        events = "fixtures/frem/one_compartment_oral_frem.events.json"
        (at / "events.json").write_bytes((mantra.root / events).read_bytes())
        document = at / "study.mantra"
        document.write_bytes((mantra("dsl", "export", "examples/models/one-compartment-oral/model.json") + STUDY).encode())
        packages = {}
        for build in BUILDS:
            for settings in SETS:
                own = at / f"{build}-{settings}"
                chosen = ["--build", build, "--settings", settings]
                mantra("dsl", "fit", document, *chosen, "--out-dir", own / "build", "--bundle", own / "run",
                       "--keep-source")
                package = (own / "build/model.json").read_bytes()
                packages.setdefault(build, set()).add(hashlib.sha256(package).hexdigest())
                manifest = json.loads((own / "build/manifest.json").read_text())
                flags = manifest["fit_command"][4:]
                mantra("fit", own / "build/model.json", at / "events.json", *flags, "--bundle", own / "by-hand")
                mantra("dsl", "export", "--bundle", own / "run", "-o", own / "again.mantra")
                mantra("dsl", "fit", own / "again.mantra", "--bundle", own / "again")
                mantra("dsl", "restore", "--bundle", own / "run", "-o", own / "restored.mantra")

                def same(other):
                    return all((own / "run" / name).read_bytes() == (own / other / name).read_bytes()
                               for name in RESULTS)

                rows.append({
                    "build": build, "settings": settings, "flags": flags,
                    "checks": {
                        "the fit of the build, by hand, is the same": same("by-hand"),
                        "the fit of the run's exported document is the same": same("again"),
                        "the restored document is the one written":
                            (own / "restored.mantra").read_bytes() == document.read_bytes(),
                    }})
    hashes = [next(iter(found)) for found in packages.values() if len(found) == 1]
    return {"runs": rows, "checks": {
        "a set of settings changes no package": len(hashes) == len(BUILDS),
        "each build has its own package": len(set(hashes)) == len(BUILDS),
        "each set has its own flags": all(
            len({tuple(r["flags"]) for r in rows if r["build"] == build}) == len(SETS) for build in BUILDS)}}


CELL = re.compile(r'"([^"]*)"|([^,\s][^,]*)')
INLINE = re.compile(r'^    Column ("[^"]*"|\S+) *= (number|text|category)\((.*)$')


def inline_cells(text):
    """Every column a document has the values of, read from its text here and not by MANTRA."""
    out = {}
    for line in text.splitlines():
        found = INLINE.match(line)
        if not found:
            continue
        name, kind, rest = found.groups()
        # The values end at the bracket that closes them; a level list or a unit comes after.
        depth, end, quoted = 1, 0, False
        for end, c in enumerate(rest):
            quoted ^= c == '"'
            depth += 0 if quoted else (c in "([") - (c in ")]")
            if depth == 0:
                break
        cells = []
        for quote, bare in CELL.findall(rest[:end]):
            word = bare.strip()
            if "=" in word:
                break
            cells.append(None if word == "missing" else quote or (float(word) if kind == "number" else word))
        out[name.strip('"')] = cells
    return out


def figure(mantra, scratch, document, text, source, *options):
    """One figure's document, built and drawn, with its values beside those of `source`."""
    name = Path(document).stem
    built, drawn = scratch / f"{name}.json", scratch / f"{name}.svg"
    mantra("dsl", "build", document, *options, "--output", built)
    mantra("plot", "render", built, "--format", "svg", "--output", drawn)
    made = json.loads(built.read_text())
    columns = {c["name"]: c["values"]["data"] for t in made["tables"] for c in t["columns"]}
    return {
        "figure": name, "title": made["title"],
        # One with options is an object of its kind and them.
        "geometries": sorted({g if isinstance(g, str) else g["kind"] for g in
                              (layer["geom"] for layer in made["layers"])}),
        "values": sum(map(len, columns.values())),
        "checks": {
            "every value is its source's": bool(source) and columns == source,
            "formatting changes nothing": mantra("dsl", "fmt", "-", text=text) == text,
            "it is drawn": drawn.read_text().count("<svg") == 1,
        }}


def figures(mantra):
    """The worked document of each geometry on the reference page, one of a CSV file and one of a fit."""
    page = (mantra.root / "docs/model-text-reference.md").read_text()
    rows = []
    with tempfile.TemporaryDirectory(dir=mantra.scratch) as scratch:
        scratch = Path(scratch)
        for i, text in enumerate(re.findall(r'```text\n(Plot ".*?)```', page, re.S)):
            path = scratch / f"worked-{i + 1:02d}.mantra"
            path.write_bytes(text.encode())
            rows.append(figure(mantra, scratch, path, text, inline_cells(text)))
        own = mantra.root / LAYER / "figures"
        with open(own / "profile.csv", newline="") as file:
            visits = list(csv.DictReader(file))
        rows.append(figure(mantra, scratch, own / "cohort.mantra", (own / "cohort.mantra").read_text(),
                           {key: [float(row[key]) for row in visits] for key in visits[0]}))
        bundle = mantra.root / BUNDLES / "golden_bundle"
        effects = json.loads((bundle / "diagnostics.json").read_text())["eta_shrinkage"]
        rows.append(figure(mantra, scratch, own / "shrinkage.mantra", (own / "shrinkage.mantra").read_text(),
                           {key: [row[key] for row in effects] for key in ("name", "sd_shrinkage_percent")},
                           "--input", f"run={bundle}"))
    return rows


AFTER = """
Data
    Events = "events.json"

Fit settings
    Max iterations = 2
    Uncertainty = none

Build plain

Build drawn
    After fit plot agreement = builder("goodness-of-fit", source = this fit, against = ipred)
    After fit plot effects = file("shrinkage.mantra", run = this fit)
"""


def after_a_fit(mantra):
    """One fit without figures and the same fit with two after it."""
    with tempfile.TemporaryDirectory(dir=mantra.scratch) as scratch:
        at = Path(scratch)
        study_of = mantra.root / "validation/basic/fixtures"
        (at / "events.json").write_bytes((study_of / "simple_population.events.json").read_bytes())
        (at / "shrinkage.mantra").write_bytes((mantra.root / LAYER / "figures/shrinkage.mantra").read_bytes())
        document = at / "study.mantra"
        document.write_bytes((mantra("dsl", "export", study_of / "simple_initial.model.json") + AFTER).encode())
        for build in ("plain", "drawn"):
            mantra("dsl", "fit", document, "--build", build, "--bundle", at / build)
        held = {path: path.read_bytes() for path in (at / "drawn").rglob("*") if path.is_file()}

        def outcomes():
            report = json.loads((at / "drawn-figures/post-fit-figures.json").read_text())
            return {f["name"]: f["outcome"] for f in report["figures"]}

        first = outcomes()
        mantra("dsl", "figures", document, "--build", "drawn", "--bundle", at / "drawn")
        again = outcomes()
        return {
            "the model, the configuration, the estimates and the subject results are the same bytes":
                all((at / "plain" / name).read_bytes() == (at / "drawn" / name).read_bytes()
                    for name in ["model/package.json", *RESULTS]),
            "only the build with figures has any": not (at / "plain-figures").exists(),
            "both figures are drawn": first == {"agreement": "written", "effects": "written"},
            "drawing again from the run changes no figure": set(again.values()) == {"unchanged"},
            "drawing changes no file of the run":
                held == {path: path.read_bytes() for path in (at / "drawn").rglob("*") if path.is_file()},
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
        worked = [worked_document(mantra, path) for path in sorted((root / LAYER / "extensions").glob("*.mantra"))]
        found = [*(root / "validation").glob("**/fixtures/**/*.composition.json"),
                 *(root / "examples/models").glob("*/*.composition.json")]
        composed = [composition(mantra, path.relative_to(root)) for path in sorted(found)]
        fitted = study(mantra)
        drawn, after = figures(mantra), after_a_fit(mantra)
    for row in worked:
        row["document"] = str(Path(row["document"]).relative_to(root))
    listed = sum(map(len, groups.values()))
    failures = [f"{c['package']}: {name}" for c in cases for name, good in c["checks"].items() if not good]
    beside = [*((w["document"], w["checks"]) for w in worked), *((c["composition"], c["checks"]) for c in composed),
              *((f"{r['build']} under {r['settings']}", r["checks"]) for r in fitted["runs"]),
              ("the study", fitted["checks"]), *((f["figure"], f["checks"]) for f in drawn),
              ("figures after a fit", after)]
    failures += [f"{of}: {name}" for of, checks in beside for name, good in checks.items() if not good]
    if len(worked) < 3 or len(composed) < 15:
        failures.append("an extension's document or a composition is missing")
    if len({geometry for f in drawn for geometry in f["geometries"]}) < 16:
        failures.append("a geometry has no worked document")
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
        "extensions": worked,
        "compositions": composed,
        "study": fitted,
        "figures": drawn,
        "after_a_fit": after,
        "cases": cases,
    }
    path = root / LAYER / "reports" / "model_text.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"{len(cases)} packages, {len(controls)} controls, {len(worked)} documents with an extension, "
          f"{len(composed)} compositions, {len(fitted['runs'])} runs, {len(drawn)} figures, "
          f"{len(failures)} failures")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
