#!/usr/bin/env python3
"""`mantra plot ... --color-by / --facet-by` on the two-arm fixture (issue #441): the recorded figures.

Each figure is drawn by the `mantra` binary and rendered as PNG; nothing is plotted here. The input
is the frozen two-arm fixture (`validation/plotting/fixtures/grouping/two_arm.events.json`, built by
`build_grouping_fixture.py`): sixteen subjects of the oral one-compartment model in two studies by
two arms (A at 100 mg, B at 200 mg), with a weight, records censored at 0.3 mg/L and one missing.
Its diagnostics are `mantra diagnostics` at the package's own (generating) values, not a fit; its
simulation is 50 replicates (seed 441).

Stated before the first run: every figure is drawn; a grouped figure's notes or panel strips state
each group's drawn records by state and, where the source names them, the records it does not draw;
a figure whose marks are a statistic (histogram, QQ, envelope, random-effect distribution) is formed
per group; a second render of each spec is byte-identical to the first.

    grouping_figures.py [ROOT]            draw the figures and write the report and README block
    grouping_figures.py [ROOT] --check    check the README against the report only
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/grouping")
REPORT = LAYER / "reports" / "grouping_figures.json"
ASSETS = LAYER / "assets"
MODEL = "fixtures/one_compartment_oral.model.json"
EVENTS = "validation/plotting/fixtures/grouping/two_arm.events.json"
REPLICATES = 50
SEED = 441

# (stem, plot command, source, grouping and other arguments, themes)
FIGURES = [
    ("gof_color_arm", "goodness-of-fit", "diagnostics",
     ["--against", "ipred", "--log", "--color-by", "ARM"], ["light", "dark", "print"]),
    ("gof_facet_study_arm", "goodness-of-fit", "diagnostics",
     ["--against", "ipred", "--log", "--facet-by", "STUDY,ARM"], ["light", "dark", "print"]),
    ("gof_color_weight", "goodness-of-fit", "diagnostics",
     ["--against", "ipred", "--log", "--color-by", "WT", "--continuous-color"], ["light"]),
    ("residuals_facet_dose_group", "residuals", "diagnostics",
     ["--kind", "iwres", "--facet-by", "dose_group"], ["light"]),
    ("histogram_facet_arm", "residual-histogram", "diagnostics",
     ["--kind", "iwres", "--facet-by", "ARM"], ["light"]),
    ("qq_color_arm", "residual-qq", "diagnostics",
     ["--kind", "iwres", "--color-by", "ARM"], ["light"]),
    ("observations_color_study", "observations", "events",
     ["--color-by", "STUDY"], ["light"]),
    ("random_effects_facet_arm", "random-effects", "diagnostics",
     ["--facet-by", "ARM"], ["light"]),
    ("random_effects_weight_by_arm", "random-effects", "diagnostics",
     ["--view", "covariate", "--covariate", "WT", "--events", EVENTS, "--color-by", "ARM"],
     ["light"]),
    ("simulation_color_arm", "simulation", "simulation",
     ["--color-by", "ARM"], ["light"]),
    ("trajectories_color_dose_group", "trajectories", "simulation",
     ["--color-by", "dose_group", "--limit", "16"], ["light"]),
    ("envelope_color_arm", "envelope", "simulation",
     ["--color-by", "ARM"], ["light", "dark", "print"]),
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mantra(root, *args, stdout=None):
    binary = str(root / "target" / "release" / "mantra")
    done = subprocess.run([binary, *args], cwd=root, capture_output=True)
    if done.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed:\n{done.stderr.decode()}")
    if stdout:
        Path(stdout).write_bytes(done.stdout)


def run(root):
    (root / ASSETS).mkdir(parents=True, exist_ok=True)
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    figures = []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        sources = {"events": EVENTS,
                   "diagnostics": str(scratch / "diagnostics.json"),
                   "simulation": str(scratch / "simulation.json")}
        mantra(root, "diagnostics", MODEL, EVENTS, stdout=sources["diagnostics"])
        mantra(root, "simulate", MODEL, EVENTS, "--replicates", str(REPLICATES), "--seed", str(SEED),
               stdout=sources["simulation"])
        for stem, command, source, args, themes in FIGURES:
            spec_path = scratch / f"{stem}.json"
            events = [] if source == "events" else ["--grouping-events", EVENTS]
            mantra(root, "plot", command, sources[source], *args, *events, "--output", str(spec_path))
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
                "stem": stem, "command": command, "source": source, "arguments": args,
                "spec_sha256": sha256(spec_path),
                "colour": (figure.get("fill") or {}).get("label"),
                "panels": [v["label"] for v in (figure.get("facet") or {}).get("variables", [])]
                + [v["label"] for k in ("rows", "cols")
                   if (v := (figure.get("facet") or {}).get(k))],
                "notes": figure["notes"],
                "panel_notes": [n["text"] for n in figure.get("panel_notes", [])],
                "renders": pngs,
            })
    report = {
        "schema": "mantra.validation.grouping-figures/v1",
        "issue": 441,
        "inputs": {"model": MODEL, "model_sha256": sha256(root / MODEL),
                   "events": EVENTS, "events_sha256": sha256(root / EVENTS),
                   "simulation": {"replicates": REPLICATES, "seed": SEED}},
        "figures": figures,
        "all_second_renders_identical": all(r["second_render_identical"]
                                            for f in figures for r in f["renders"].values()),
    }
    stamp(report, root)
    (root / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    if not report["all_second_renders_identical"]:
        raise SystemExit("a second render differs from the first")


def counts(f):
    group_notes = [n for n in f["notes"] if " = " in n and ("drawn" in n or "in the group" in n)]
    return "; ".join(group_notes + f["panel_notes"]) or "-"


def block(report):
    lines = [
        f"Recorded at {describe(report)}. Every second render was "
        + ("byte-identical to the first." if report["all_second_renders_identical"] else "**not** identical."),
        "",
        table(
            ["figure", "command", "colour", "panels", "themes", "each group's records (notes and strips)"],
            ["---", "---", "---", "---", "---", "---"],
            [
                [f"`{f['stem']}`", f"`{f['command']}`", f["colour"] or "-",
                 " by ".join(f["panels"]) or "-", ", ".join(f["renders"]), counts(f)]
                for f in report["figures"]
            ],
        ),
        "",
    ]
    for f in report["figures"]:
        cells = " ".join(f"![{f['stem']}, {theme} theme](assets/{Path(r['file']).name})"
                         for theme, r in f["renders"].items())
        lines += [f"**`{f['stem']}`** (`mantra plot {f['command']} {' '.join(f['arguments'])}`)", "", cells, ""]
    return "\n".join(lines).rstrip()


def render(root, check):
    report_path = root / REPORT
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "grouping-figures:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand grouping-figures`")
        return
    report = json.loads(report_path.read_text())
    rendered = replace_block(text, "grouping-figures", block(report), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is stale; run `python3 validation/scripts/grouping_figures.py .`")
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
