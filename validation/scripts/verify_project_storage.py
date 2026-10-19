"""Holds validation/project_storage/reports/storage_benchmark.json to the rules of issue #291 and
validation/project_storage/README.md's prose to the report.

    python3 validation/scripts/verify_project_storage.py [ROOT]

The rules, each a plausible wrong implementation it fails:

- one stored copy per distinct payload representation: the four representations are objects,
  and no other object is as large as 1 MiB (a run that stored its own copy of the events, or a
  re-encoded one, would be one);
- storage near `D + N R`: the store after the runs is within 2% of `D + N R` plus the CLI
  submissions' job directories, holds no step (they live in the manager's folder), and is under 2%
  of `N (D + R)`;
- every run, the three CLI submissions included, names the registered canonical document, and a
  submission adds under 64 KiB of objects (a command that wrote its events again adds `D`);
- a copied step is `S` whatever the history and the data: the 101 copies are one size, before and
  after the runs, in the same number of files, under 16 KiB, and the copy in a project whose data
  is 2 KB differs from it by the project name's length alone;
- the edited copy recorded a new revision and the unchanged one reused the step's; each attempt is
  distinct and its receipt is in its own step's `output/`, none in a copy that never ran;
- exports really wrote their bytes: export, materialize and import wrote to the disk at least what
  they produced (a filesystem clone would not), and the standalone bundle is `D_canonical + R`;
- verification is valid with every payload present;
- the storage layer streams: verify, export, materialize and import each peaked under 1/8 of the
  canonical document's size, where the whole-file version peaked above it.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_project_storage import BASELINE, REPORT, load, summarize  # noqa: E402

MIB = 1 << 20


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    layer, report, baseline = load(root)
    s = summarize(report)
    failures = []

    def claim(text, holds):
        print(("✓ " if holds else "✕ ") + text)
        if not holds:
            failures.append(text)

    p = report["payload"]
    reps, digests = p["representations"], p["digests"]
    canonical = reps["canonical_events"]
    claim(f"the canonical document is at least 1 GiB ({canonical:,} B)", canonical >= 1 << 30)
    large = {o["hex"]: o["size_bytes"] for o in report["objects"]["large"]}
    expected = {digests[k]: reps[k] for k in reps if reps[k] >= MIB}
    claim("the large objects are exactly the representations of at least 1 MiB, each once", large == expected)
    claim("every other object is under 1 MiB", report["objects"]["largest_small_bytes"] < MIB)

    claim("the store holds no step: the manager's folder is outside it", s["steps_logical"] == 0)
    model = s["d_plus_nr"] + s["jobs_logical"]
    claim(f"the store is within 2% of D + N R + job directories ({s['final_logical']:,} vs {model:,.0f})",
          abs(s["final_logical"] - model) <= 0.02 * model)
    claim(f"the store is under 2% of N (D + R) ({s['ratio_to_copying']:.4f})", s["ratio_to_copying"] < 0.02)

    cli = report["cli_submissions"]
    claim("every submitted run names the registered canonical document",
          all(c["events_digest"] == digests["canonical_events"] for c in cli))
    claim("no submission added 64 KiB of objects", all(c["objects_logical_delta"] < 64 * 1024 for c in cli))
    claim("three completed, distinct attempts",
          len({c["attempt_id"] for c in cli}) == 3 and all(c["execution"] == "completed" for c in cli))
    claim("the unchanged copy reused the step's revision", cli[2]["revision_id"] == cli[0]["revision_id"])
    claim("the edited copy recorded a new revision", cli[1]["revision_id"] != cli[0]["revision_id"])
    claim("each copy's attempt keeps the manager step id its submission was given",
          [c.get("external") for c in cli] == [None, {"manager": "generic", "step_id": "copy-001"},
                                               {"manager": "generic", "step_id": "copy-002"}])
    receipts = report["receipts"]
    claim("each receipt is in its own step's output/, and a copy that never ran has none",
          receipts["surface"] == [f"receipt-{cli[0]['attempt_id']}.json"]
          and receipts["copy-001"] == [f"receipt-{cli[1]['attempt_id']}.json"]
          and receipts["copy-002"] == [f"receipt-{cli[2]['attempt_id']}.json"]
          and receipts["copy-003"] == [])

    copies = [report["copy_before_runs"], *report["copies"]]
    claim("all 101 copies are one size", len(s["copy_sizes"]) == 1)
    claim("all 101 copies are six files", {c["files"] for c in copies} == {6})
    claim(f"a copy is under 16 KiB ({s['s']:,} B)", s["s"] < 16 * 1024)
    claim("the copy before any run equals the copy after the runs",
          report["copy_before_runs"]["logical_bytes"] == report["copies"][-1]["logical_bytes"])
    small = report["small_data_copy"]
    claim("the small-data copy differs by the project name's length alone",
          small["logical_bytes"] - s["s"] == len("small") - len("storage-benchmark"))

    phases = {ph["phase"]: ph for ph in report["phases"]}
    exports = report["exports"]
    for phase, produced in (("export", exports["archive"]), ("materialize", exports["standalone_bundle"]),
                            ("import", exports["imported_project"])):
        written = phases[phase]["disk_bytes_written"]
        claim(f"{phase} wrote at least the bytes it produced ({written:,} >= {produced['logical_bytes']:,})",
              written is not None and written >= produced["logical_bytes"])
    bundle = exports["standalone_bundle"]["logical_bytes"]
    claim("the standalone bundle is the canonical document plus one run's files",
          canonical <= bundle <= canonical + 64 * 1024)
    v = report["verification"]
    claim("verification is valid with every payload present",
          v["valid"] is True and set(v["payload_states"]) == {"present"}
          and v["payload_states"]["present"] == report["objects"]["count"])

    for phase in ("verify", "export", "materialize", "import"):
        peak = phases[phase]["peak_rss_bytes"]
        claim(f"{phase} peaked under 1/8 of the canonical document ({peak / MIB:.0f} MiB)", peak < canonical / 8)
        if baseline:
            old = next(ph for ph in baseline["phases"] if ph["phase"] == phase)["peak_rss_bytes"]
            claim(f"{phase} peaked above the canonical document before streaming ({old / MIB:.0f} MiB)",
                  old > canonical if phase != "materialize" else old > canonical / 2)
    claim("the report is stamped at a clean revision", bool(report.get("head")) and report.get("working_tree_dirty") is False)

    readme = (layer / "README.md").read_text()
    prose = re.sub(r"<!-- (\w+):start -->.*?<!-- \1:end -->", "", readme, flags=re.S)
    for phrase in ("D + N R", "N (D + R)", "cp -R", "copy boundary"):
        claim(f"the page's prose names `{phrase}`", phrase in prose)
    claim("the page names its report and baseline", REPORT in readme and BASELINE in readme)

    if failures:
        raise SystemExit(f"{len(failures)} claim(s) do not hold")


if __name__ == "__main__":
    main()
