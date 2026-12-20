#!/usr/bin/env python3
"""`mantra plot goodness-of-fit` on three diagnostics reports (issue #439): the recorded figures.

Each figure is drawn by the `mantra` binary from a diagnostics report and rendered as PNG. Nothing
is plotted here. The inputs:

- `golden`: the committed golden run bundle (`validation/run-bundle/golden_bundle`), a
  `LaplaceContinuous` fit of the basic one-compartment population; one endpoint, nothing censored.
  It is drawn against PRED, IPRED and CPRED in the light and print themes, and against IPRED on
  log10 axes.
- `parent_metabolite`: `mantra diagnostics` of the two-endpoint parent-metabolite package
  (`validation/multi_endpoint/fixtures`) at its own parameters, the generating values, not a fit.
  Its records hold one censored, one missing and one excluded record. It is drawn against IPRED
  and CPRED, one panel per endpoint.
- `viral_censored`: `mantra diagnostics` of the target-cell-limited viral package
  (`validation/global_start/fixtures/tcl_viral_censored`) at its own parameters, also the generating
  values, not a fit. 93 of its 360 records are below the limit. It is drawn against IPRED on log10
  axes.

Stated before the first run: every figure is drawn; each figure's notes name its prediction kind's
definition and count every record that is not drawn by its state; a second render of each figure
spec is byte-identical to the first. The report records each figure's spec and PNG digests, its
notes and its counts. The figures are what the builder draws at the recorded commit, with the gaps
issue #439 still lists (censored records counted, not drawn).

    goodness_of_fit.py [ROOT]            draw the figures and write the report and README block
    goodness_of_fit.py [ROOT] --check    check the README against the report only
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/goodness_of_fit")
REPORT = LAYER / "reports" / "goodness_of_fit.json"
ASSETS = LAYER / "assets"

INPUTS = {
    "golden": {
        "source": "validation/run-bundle/golden_bundle",
        "kind": "run bundle (a LaplaceContinuous fit)",
    },
    "parent_metabolite": {
        "model": "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json",
        "events": "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json",
        "kind": "diagnostics at the package's own (generating) parameters, not a fit",
    },
    "viral_censored": {
        "model": "validation/global_start/fixtures/tcl_viral_censored.model.json",
        "events": "validation/global_start/fixtures/tcl_viral_censored.events.json",
        "kind": "diagnostics at the package's own (generating) parameters, not a fit",
    },
}

# (input, against, log axes, themes)
FIGURES = [
    ("golden", "pred", False, ["light", "print"]),
    ("golden", "ipred", False, ["light", "print"]),
    ("golden", "cpred", False, ["light", "print"]),
    ("golden", "ipred", True, ["light"]),
    ("parent_metabolite", "ipred", False, ["light"]),
    ("parent_metabolite", "cpred", False, ["light"]),
    ("viral_censored", "ipred", True, ["light"]),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mantra(root, *args):
    binary = str(root / "target" / "release" / "mantra")
    done = subprocess.run([binary, *args], cwd=root, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed:\n{done.stderr}")


def run(root):
    (root / ASSETS).mkdir(parents=True, exist_ok=True)
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    inputs, figures = {}, []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        sources = {}
        for name, spec in INPUTS.items():
            if "source" in spec:
                sources[name] = spec["source"]
                records = json.loads((root / spec["source"] / "diagnostics.json").read_text())["residuals"]
                inputs[name] = {"kind": spec["kind"], "source": spec["source"],
                                "diagnostics_sha256": sha256(root / spec["source"] / "diagnostics.json"),
                                "record_states": dict(sorted(Counter(r["record_state"] for r in records).items())),
                                "endpoints": sorted({r["endpoint"] for r in records if r.get("endpoint")})}
                continue
            diagnostics = scratch / f"{name}.diagnostics.json"
            mantra(root, "diagnostics", spec["model"], spec["events"], "--output", str(diagnostics))
            sources[name] = str(diagnostics)
            records = json.loads(diagnostics.read_text())["residuals"]
            inputs[name] = {
                "kind": spec["kind"],
                "model": spec["model"], "model_sha256": sha256(root / spec["model"]),
                "events": spec["events"], "events_sha256": sha256(root / spec["events"]),
                "record_states": dict(sorted(Counter(r["record_state"] for r in records).items())),
                "endpoints": sorted({r["endpoint"] for r in records if r.get("endpoint")}),
            }
        for name, against, log, themes in FIGURES:
            stem = f"{name}_{against}" + ("_log" if log else "")
            spec_path = scratch / f"{stem}.json"
            mantra(root, "plot", "goodness-of-fit", sources[name], "--against", against,
                   *(["--log"] if log else []), "--output", str(spec_path))
            figure = json.loads(spec_path.read_text())
            pngs = {}
            for theme in themes:
                png = ASSETS / f"{stem}-{theme}.png"
                mantra(root, "plot", "render", str(spec_path), "--format", "png", "--theme", theme,
                       "--output", str(png))
                again = scratch / f"{stem}-{theme}.again.png"
                mantra(root, "plot", "render", str(spec_path), "--format", "png", "--theme", theme,
                       "--output", str(again))
                pngs[theme] = {"file": str(png), "sha256": sha256(root / png),
                               "second_render_identical": sha256(root / png) == sha256(again)}
            figures.append({
                "input": name, "against": against, "log_axes": log,
                "spec_sha256": sha256(spec_path),
                "notes": figure["notes"],
                "renders": pngs,
            })
    report = {
        "schema": "mantra.validation.goodness-of-fit/v1",
        "issue": 439,
        "inputs": inputs,
        "figures": figures,
        "all_second_renders_identical": all(r["second_render_identical"]
                                            for f in figures for r in f["renders"].values()),
    }
    stamp(report, root)
    (root / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    if not report["all_second_renders_identical"]:
        raise SystemExit("a second render differs from the first")


KIND = {"pred": "PRED", "ipred": "IPRED", "cpred": "CPRED"}


def block(report):
    lines = [
        f"Recorded at {describe(report)}. Every second render was "
        + ("byte-identical to the first." if report["all_second_renders_identical"] else "**not** identical.")
        + "",
        "",
        table(
            ["input", "what it is", "record states", "endpoints"],
            ["---", "---", "---", "---"],
            [
                [f"`{name}`", spec["kind"],
                 ", ".join(f"{state} {n}" for state, n in spec["record_states"].items()),
                 ", ".join(f"`{e}`" for e in spec.get("endpoints", [])) or "one"]
                for name, spec in report["inputs"].items()
            ],
        ),
        "",
        table(
            ["figure", "against", "axes", "themes", "records drawn and counted (the figure's notes)"],
            ["---", "---", "---", "---", "---"],
            [
                [f"`{f['input']}`", KIND[f["against"]], "log10" if f["log_axes"] else "linear",
                 ", ".join(f["renders"]), "; ".join(n for n in f["notes"] if "records" in n)]
                for f in report["figures"]
            ],
        ),
        "",
    ]
    for f in report["figures"]:
        title = f"`{f['input']}` against {KIND[f['against']]}" + (" (log10 axes)" if f["log_axes"] else "")
        cells = " ".join(f"![{title}, {theme} theme](assets/{Path(r['file']).name})"
                         for theme, r in f["renders"].items())
        lines += [f"**{title}**", "", cells, ""]
    return "\n".join(lines).rstrip()


def render(root, check):
    report_path = root / REPORT
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "goodness-of-fit:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand goodness-of-fit-figures`")
        return
    report = json.loads(report_path.read_text())
    rendered = replace_block(text, "goodness-of-fit", block(report), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not args.check:
        run(root)
    render(root, args.check)


if __name__ == "__main__":
    main()
