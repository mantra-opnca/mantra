"""Renders validation/project_storage/README.md's tables and figure from its stamped reports.

`reports/storage_benchmark.json` is the run the page reports; `reports/storage_benchmark_700085ef.json`
is the same benchmark at the commit before the storage layer streamed its payloads (issue #291), kept
for the memory and time columns it is compared in. `--check` writes nothing and fails when the page
is out of date; the figure is drawn only without `--check`.

    python3 validation/scripts/render_project_storage.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import readme_path, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Large-trial project storage (issue #291)"
REPORT = "storage_benchmark.json"
BASELINE = "storage_benchmark_700085ef.json"
FIGURE = "storage-growth.svg"
REPRESENTATIONS = [
    ("source_csv", "Source CSV (raw)"),
    ("binding_profile", "Binding profile"),
    ("binding_report", "Binding report"),
    ("canonical_events", "Canonical event document"),
]


def human(n):
    n = float(n)
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if abs(n) >= scale:
            return f"{n / scale:.2f} {unit}"
    return f"{n:.0f} B"


def exact(n):
    return f"{human(n)} ({int(n):,} B)"


def at(report, runs):
    return next(g for g in report["growth"] if g["runs"] == runs)


def summarize(report):
    """The quantities the page states and `verify_project_storage.py` holds to its rules."""
    reps = report["payload"]["representations"]
    d = sum(reps.values())
    registered = at(report, 0)
    ten, ninety_eight = at(report, 10), at(report, 98)
    final = report["growth"][-1]

    def stored(g):
        return g["objects"]["logical_bytes"] + g["manifests"]["logical_bytes"]

    library_runs = 98 - 10
    r = (stored(ninety_eight) - stored(ten)) / library_runs
    cli = report["cli_submissions"]
    r_cli = sum(c["objects_logical_delta"] + c["manifests_logical_delta"] for c in cli) / len(cli)
    jobs_per_cli = sum(c["jobs_logical_delta"] for c in cli) / len(cli)
    n = report["runs"]
    copies = [report["copy_before_runs"], *report["copies"]]
    s_sizes = sorted({c["logical_bytes"] for c in copies})
    final_logical = final["total"]["logical_bytes"]
    return {
        "d": d,
        "d_registered_logical": registered["objects"]["logical_bytes"],
        "r": r,
        "r_cli": r_cli,
        "jobs_per_cli": jobs_per_cli,
        "n": n,
        "d_plus_nr": d + n * r,
        "n_d_plus_r": n * (d + r),
        "final_logical": final_logical,
        "final_allocated": final["total"]["allocated_bytes"],
        "final_objects_manifests": stored(final),
        "steps_logical": final["steps"]["logical_bytes"],
        "manager_steps_logical": final.get("manager_steps", {}).get("logical_bytes", 0),
        "jobs_logical": final["jobs"]["logical_bytes"],
        "ratio_to_model": final_logical / (d + n * r),
        "ratio_to_copying": final_logical / (n * (d + r)),
        "copy_sizes": s_sizes,
        "s": copies[0]["logical_bytes"],
        "s_allocated": copies[0]["allocated_bytes"],
        "copies_count": len(copies),
        "copies_logical": sum(c["logical_bytes"] for c in copies),
        "copies_allocated": sum(c["allocated_bytes"] for c in copies),
    }


def summary_block(report, s):
    p = report["payload"]
    rows = [
        ["Synthetic trial", f"{p['subjects']:,} subjects, {p['source_rows']:,} source rows, seed {p['seed']}"],
        ["Shared data `D` (four representations, registered once)", exact(s["d"])],
        ["Per-run metadata and results `R` (mean of 88 library runs)", exact(s["r"])],
        ["Runs `N` and copied steps", f"{s['n']} completed run records, {s['copies_count']} copies of one step"],
        ["Store after the runs and copies", f"{exact(s['final_logical'])} logical, {human(s['final_allocated'])} allocated"],
        ["The manager's step folder (101 copies and the step)", human(s["manager_steps_logical"])],
        ["`D + N R`", exact(s["d_plus_nr"])],
        ["`N (D + R)`, a dataset copied per run", exact(s["n_d_plus_r"])],
        ["Store / `(D + N R)`", f"{s['ratio_to_model']:.4f}"],
        ["Store / `N (D + R)`", f"{s['ratio_to_copying']:.4f}"],
        ["One copied step `S`", f"{s['s']:,} B logical in 6 files ({human(s['s_allocated'])} allocated)"],
        ["Machine, filesystem", f"{report['hardware']}; {report['filesystem']}"],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def representations_block(report):
    p = report["payload"]
    objects = {o["hex"]: o["size_bytes"] for o in report["objects"]["large"]}
    rows = []
    for key, label in REPRESENTATIONS:
        hexd = p["digests"][key]
        stored = "one object" if hexd in objects or p["representations"][key] < (1 << 20) else "absent"
        rows.append([label, exact(p["representations"][key]), f"`{hexd[:12]}`", stored])
    o = report["objects"]
    rows.append(["Every other object (models, requests, policies, outputs)",
                 f"{o['small_count']} objects, {human(o['small_logical_bytes'])}", "",
                 f"largest {human(o['largest_small_bytes'])}"])
    return table(["Payload", "Bytes", "Digest", "In the store"], ["---", "---:", "---", "---"], rows)


def growth_block(report, s):
    rows = []
    previous = None
    for g in report["growth"]:
        stored = g["objects"]["logical_bytes"] + g["manifests"]["logical_bytes"]
        added = "" if previous is None else human(stored - previous[1])
        per_run = "" if previous is None or g["runs"] == previous[0] else human((stored - previous[1]) / (g["runs"] - previous[0]))
        rows.append([str(g["runs"]), g["label"], human(g["objects"]["logical_bytes"]), human(g["manifests"]["logical_bytes"]),
                     human(g["jobs"]["logical_bytes"]), human(g.get("manager_steps", g["steps"])["logical_bytes"]),
                     human(g["total"]["logical_bytes"]), human(g["total"]["allocated_bytes"]), added, per_run])
        previous = (g["runs"], stored)
    return table(["Runs", "Point", "Objects", "Manifests", "Jobs", "Manager's steps (outside the store)", "Store total", "Allocated", "Objects + manifests added", "Per run"],
                 ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def copies_block(report, s):
    copies = report["copies"]
    small = report["small_data_copy"]
    rows = [
        ["Before any run (`copy-000`)", f"{report['copy_before_runs']['logical_bytes']:,}", str(report["copy_before_runs"]["files"]), human(report["copy_before_runs"]["allocated_bytes"])],
        ["After 98 runs, first (`copy-001`)", f"{copies[0]['logical_bytes']:,}", str(copies[0]["files"]), human(copies[0]["allocated_bytes"])],
        ["After 98 runs, last (`copy-100`)", f"{copies[-1]['logical_bytes']:,}", str(copies[-1]["files"]), human(copies[-1]["allocated_bytes"])],
        [f"In a project whose data is {small['data_bytes']:,} B", f"{small['logical_bytes']:,}", str(small["files"]), human(small["allocated_bytes"])],
        [f"All {s['copies_count']} copies", f"{s['copies_logical']:,}", str(sum(c["files"] for c in [report["copy_before_runs"], *copies])), human(s["copies_allocated"])],
    ]
    return table(["Copy of `source/` by `cp -R`", "Logical bytes", "Files", "Allocated"], ["---", "---:", "---:", "---:"], rows)


def submissions_block(report):
    canonical = report["payload"]["digests"]["canonical_events"]
    step_revision = report["cli_submissions"][0]["revision_id"]
    rows = []
    for c in report["cli_submissions"]:
        revision = "the step's" if c["revision_id"] == step_revision else "new (`transformed_from`, capture `unknown`)"
        rows.append([c["label"], c["execution"], revision,
                     "✓ the registered document" if c["events_digest"] == canonical else "✕ another object",
                     human(c["objects_logical_delta"]), human(c["manifests_logical_delta"]), human(c["jobs_logical_delta"]),
                     f"{c['seconds']:.1f} s", human(c["peak_rss_bytes"])])
    return table(["Submitted from", "Execution", "Revision", "Events", "Objects added", "Manifests added", "Job directory", "Wall", "Peak RSS of `submit`"],
                 ["---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:"], rows)


PHASE_LABELS = {
    "add-data": "Register the four representations (`add-data`)",
    "verify": "Verify the whole project",
    "export": "Export the project archive",
    "materialize": "Export one run as a standalone bundle",
    "import": "Import the archive into a new project",
}


def phases_block(report, baseline):
    before = {p["phase"]: p for p in baseline["phases"]} if baseline else {}
    rows = []
    for phase in report["phases"]:
        name = phase["phase"]
        if name not in PHASE_LABELS and not name.startswith("runs "):
            continue
        label = PHASE_LABELS.get(name, f"{phase.get('runs')} runs through the run phase ({name[5:]})")
        old = before.get(name)
        rows.append([label, f"{phase['seconds']:.1f} s", human(phase["peak_rss_bytes"]),
                     human(phase["disk_bytes_read"] or 0), human(phase["disk_bytes_written"] or 0),
                     f"{old['seconds']:.1f} s" if old else "", human(old["peak_rss_bytes"]) if old else ""])
    return table(["Phase", "Wall", "Peak RSS", "Disk read", "Disk written", "Wall, before streaming", "Peak RSS, before streaming"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def exports_block(report, s):
    e = report["exports"]
    rows = [
        ["Project archive (`project export`)", human(e["archive"]["logical_bytes"]), str(e["archive"]["files"]), f"{e['archive']['logical_bytes'] / s['final_objects_manifests']:.4f} of the store's objects and manifests"],
        ["One run as a standalone bundle (`project materialize`)", human(e["standalone_bundle"]["logical_bytes"]), str(e["standalone_bundle"]["files"]), "the canonical document and one run's files: `D_canonical + R`"],
        ["The archive imported (`project import`)", human(e["imported_project"]["logical_bytes"]), str(e["imported_project"]["files"]), "the archive's objects and manifests, no jobs or steps"],
    ]
    v = report["verification"]
    rows.append(["`project verify` after the runs", "", "", f"valid: {v['valid']}; " + ", ".join(f"{n} {k}" for k, n in sorted(v["payload_states"].items()))])
    return table(["Export", "Logical bytes", "Files", "What it holds"], ["---", "---:", "---:", "---"], rows)


def figure(report, baseline, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    runs = [g["runs"] for g in report["growth"]]
    total = [g["total"]["logical_bytes"] / (1 << 30) for g in report["growth"]]
    xs = list(range(0, s["n"] + 1))
    left.plot(xs, [(s["d"] + x * s["r"]) / (1 << 30) for x in xs], color=style.TEAL, label="D + N R")
    left.plot(xs[1:], [x * (s["d"] + s["r"]) / (1 << 30) for x in xs[1:]], color=style.ORANGE, label="N (D + R): a dataset per run")
    left.scatter(runs, total, color=style.TEXT_LIGHT, zorder=3, s=18, label="the project store, measured")
    left.set_yscale("log")
    left.set_xlabel("completed run records N")
    left.set_ylabel("GiB (log)")
    left.set_title("Store size as runs are added")
    left.grid(True, which="both")
    left.legend(loc="center right", fontsize=8)
    names = ["add-data", "verify", "export", "materialize", "import"]
    now = {p["phase"]: p["peak_rss_bytes"] / (1 << 20) for p in report["phases"]}
    then = {p["phase"]: p["peak_rss_bytes"] / (1 << 20) for p in baseline["phases"]} if baseline else {}
    ys = range(len(names))
    if then:
        right.barh([y + 0.2 for y in ys], [then.get(n, 0) for n in names], height=0.38, color=style.PURPLE, label="whole-file reads")
    right.barh([y - 0.2 for y in ys], [now[n] for n in names], height=0.38, color=style.BLUE, label="streamed")
    right.set_yticks(list(ys))
    right.set_yticklabels(names)
    right.invert_yaxis()
    right.set_xscale("log")
    right.set_xlabel("peak resident memory, MiB (log)")
    right.set_title("Storage-layer memory by operation")
    right.grid(True, axis="x", which="both")
    right.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def load(root):
    layer = Path(root) / "validation" / "project_storage"
    report = json.loads((layer / "reports" / REPORT).read_text())
    baseline_path = layer / "reports" / BASELINE
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    return layer, report, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer, report, baseline = load(args.root)
    s = summarize(report)
    blocks = {
        "summary": summary_block(report, s),
        "representations": representations_block(report),
        "growth": growth_block(report, s),
        "copies": copies_block(report, s),
        "submissions": submissions_block(report),
        "phases": phases_block(report, baseline),
        "exports": exports_block(report, s),
        "provenance": f"The tables were rendered from `reports/{REPORT}`, computed at {describe(report)}"
        + (f", and `reports/{BASELINE}`, computed at {describe(baseline)}." if baseline else "."),
    }
    path = readme_path(layer, "full")
    before = path.read_text()
    splice_readme_blocks(layer, "full", blocks, TITLE, "project-storage-benchmark")
    if args.check:
        after = path.read_text()
        path.write_bytes(before.encode())
        if after != before:
            raise SystemExit(f"{path} is out of date; run python3 validation/scripts/render_project_storage.py")
    else:
        figure(report, baseline, s, layer / "assets" / FIGURE)


if __name__ == "__main__":
    main()
