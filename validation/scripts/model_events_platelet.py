#!/usr/bin/env python3
"""MANTRA's model-event rules against mrgsolve's dynamic-dosing platelet model (issue #326).

The published example (https://github.com/mrgsolve/dynamic-dosing, `model/platelet.mod` and
`model/monitor.h`) doses valemetostat daily as a zero-order infusion into the depot (duration
`D1` and bioavailability `F1` from the model), monitors platelets at clinic visits (weeks 0, 1, 2,
3, then every two weeks) and holds, restarts and steps down the dose on what it measures. MANTRA's
package (`validation/model_events/fixtures/platelet.model.json`) is our own re-expression of the
published equations at the reference covariates: the monitor is four registers (`hold`, `count`,
`epoch`, `term`) set by two guarded rules at a `VISIT` marker, read by the model's dose values.

The mrgsolve files are GPL-2.0 and are never committed here: this script fetches them at a pinned
commit, records their sha256, and runs them from a temporary directory. Both simulators run the
same subjects at the same random effects, drawn here from the published Omega and kept only where
they meet the published truncation (`68 < BASE <= BMAX`, `GAMP <= GAMMAX`), so mrgsolve's rejection
loop never redraws them.

- Slice A (`prediction`): no residual error; each visit reads the platelet prediction.
- Slice B (`measured`): the published proportional error; each visit reads the measured value.
  mrgsolve draws it, and MANTRA is given the same draw (`--supplied-draws`, standardized
  `z = (Y / IPRED - 1) / sigma` at each visit) with `--guard-reads measured`.

Compared per subject: the platelet trajectory at every hour, the hold and the dose in force at
every hour (from MANTRA's recorded `set` events, against mrgsolve's `hold` and `current_dose`), and,
in slice B, the value each visit read.

    model_events_platelet.py [ROOT]            run the study (needs network, R, mrgsolve)
    model_events_platelet.py [ROOT] --check    check the README against the report only
"""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/model_events")
REPORT = LAYER / "reports" / "platelet_mrgsolve.json"
FIXTURE = LAYER / "fixtures" / "platelet.model.json"
R_SCRIPT = Path("validation/scripts/model_events_platelet.R")

REPOSITORY = "https://github.com/mrgsolve/dynamic-dosing"
COMMIT = "abab83da964b49b2db69e7419c2cf5c49c8881c2"
FILES = ["model/platelet.mod", "model/monitor.h"]

SUBJECTS = 8
SEED = 32601
MRGSOLVE_SEED = 10203
SIGMA = math.sqrt(0.0408)
BMAX, BASE_LOW, GAMMAX = 100.0, 68.0, 0.3
UNTIL, END = 168 * 52, 168 * 55
MONMAX = 168 * 52 - 1
# The published Omega: the platelet block (BASE, EC502, GAMP) and the PK diagonal.
OMEGA_PLT = [[0.182, 0.0664, -0.0651], [0.0664, 0.863, -0.332], [-0.0651, -0.332, 0.334]]
OMEGA_PK = [0.0395, 0.850, 0.0445, 0.343, 1.41]
EFFECTS = ["ETA_BASE", "ETA_EC50", "ETA_GAMP", "ECL", "EKA", "ERM", "EF1", "ED1"]
# Agreement the README states (decision gate 5 of issue #326).
TRAJECTORY_TOLERANCE = 1e-4


def visit_times():
    """`check_time` of `monitor.h` with `ADJUST = 1`: 168, 504 and every multiple of 336."""
    return [t for t in range(0, MONMAX + 1) if t in (168, 504) or t % 336 == 0]


def dose_times():
    return list(range(0, UNTIL, 24))


def fetch(directory):
    sources = []
    for name in FILES:
        url = f"https://raw.githubusercontent.com/mrgsolve/dynamic-dosing/{COMMIT}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
        (directory / Path(name).name).write_bytes(body)
        sources.append({"file": name, "url": url, "sha256": hashlib.sha256(body).hexdigest()})
    return sources


def draw_etas():
    """Random effects from the published Omega, kept where they meet the published truncation."""
    import numpy as np

    omega = np.zeros((8, 8))
    omega[:3, :3] = OMEGA_PLT
    for k, v in enumerate(OMEGA_PK):
        omega[3 + k, 3 + k] = v
    rng = np.random.default_rng(SEED)
    kept, drawn = [], 0
    while len(kept) < SUBJECTS:
        eta = rng.multivariate_normal(np.zeros(8), omega)
        drawn += 1
        base = 197.0 * math.exp(eta[0])
        gamp = 0.144 * math.exp(eta[2])
        if BASE_LOW < base <= BMAX and gamp <= GAMMAX:
            kept.append([float(x) for x in eta])
    return kept, drawn


def run_mrgsolve(directory, etas, slice_name):
    etas_csv = directory / f"etas_{slice_name}.csv"
    with etas_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID"] + [f"ETA{k}" for k in range(1, 9)])
        for index, eta in enumerate(etas, start=1):
            writer.writerow([index] + [repr(x) for x in eta])
    out = directory / f"mrgsolve_{slice_name}.csv"
    subprocess.run(["Rscript", str(Path.cwd() / R_SCRIPT), str(directory), str(etas_csv), str(out),
                    slice_name, str(MRGSOLVE_SEED)], check=True)
    rows = {}
    with out.open() as handle:
        for row in csv.DictReader(handle):
            rows.setdefault(int(row["ID"]), []).append({
                "time": float(row["time"]), "platelet": float(row["PLATELET"]),
                "y": float(row["Y"]), "dose": float(row["current_dose"]),
                "hold": float(row["hold"]), "visit": row["visit"] in ("1", "TRUE")})
    return rows


def mantra_events(subjects):
    records = []
    for subject in subjects:
        sid = str(subject)
        for t in visit_times():
            records.append({"subject": sid, "time": float(t), "order": 0, "kind": "series_event",
                            "series": "VISIT"})
        for t in range(0, END + 1):
            records.append({"subject": sid, "time": float(t), "order": 1, "kind": "observation",
                            "value": 1.0})
        for t in dose_times():
            records.append({"subject": sid, "time": float(t), "order": 2, "kind": "dose",
                            "administration": "iv"})
    for row, record in enumerate(records):
        record["source_row"] = row
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "series": [{"id": "VISIT", "value": {"type": "marker"},
                        "missingness": {"policy": "forbidden"}}],
            "records": records}


def mantra_draws(etas, mrgsolve_rows):
    subjects = []
    for index, eta in enumerate(etas, start=1):
        entry = {"subject": str(index), "random_effects": dict(zip(EFFECTS, eta))}
        if mrgsolve_rows is not None:
            entry["residuals"] = [
                {"time": row["time"], "endpoint": "PLT", "kind": "standardized",
                 "value": (row["y"] / row["platelet"] - 1.0) / SIGMA}
                for row in mrgsolve_rows[index] if row["visit"]]
        subjects.append(entry)
    return {"schema": "mantra.simulation-draws/v1alpha1", "subjects": subjects}


def run_mantra(root, directory, events, draws, slice_name):
    events_path = directory / "platelet.events.json"
    events_path.write_bytes((json.dumps(events)).encode())
    draws_path = directory / f"draws_{slice_name}.json"
    draws_path.write_bytes((json.dumps(draws)).encode())
    out = directory / f"mantra_{slice_name}.json"
    command = [str(root / "target/release/mantra"), "simulate", str(root / FIXTURE),
               str(events_path), "--supplied-draws", str(draws_path), "--output", str(out)]
    if slice_name == "prediction":
        command.append("--no-residual-noise")
    else:
        command += ["--guard-reads", "measured", "--seed", str(SEED)]
    started = time.monotonic()
    subprocess.run(command, check=True)
    return json.loads(out.read_text()), time.monotonic() - started


def monitor_dose(hold, count, term):
    """`monitor::dose()`, as `current_dose` captures it."""
    if hold or term:
        return 0.0
    if count < 2:
        return 200.0
    return {2: 150.0, 3: 100.0}.get(int(count), 0.0)


def registers_by_hour(events):
    """The registers in force after each hour's records, from the recorded `set` events."""
    sets = sorted(((e["time"], e["rank"], e["register"], e["value"]) for e in events
                   if e["kind"] == "set" and e["status"] == "applied"))
    state = {"hold": 0.0, "count": 0.0, "epoch": 1.0, "term": 0.0}
    out, k = {}, 0
    for t in range(0, END + 1):
        while k < len(sets) and sets[k][0] <= t:
            state[sets[k][2]] = sets[k][3]
            k += 1
        out[t] = dict(state)
    return out


def compare(mrgsolve_rows, report, slice_name):
    by_subject = {}
    for record in report["records"]:
        by_subject.setdefault(int(record["subject"]), []).append(record)
    events = {int(e["subject"]): e for e in report.get("model_events", [])}
    subjects = []
    for index, rows in sorted(mrgsolve_rows.items()):
        mantra = {r["time"]: r for r in by_subject[index]}
        traced = events[index]
        registers = registers_by_hour(traced["events"])
        worst = 0.0
        hold_mismatch = dose_mismatch = 0
        read_error = 0.0
        holds = 0
        for row in rows:
            t = row["time"]
            m = mantra[t]
            worst = max(worst, abs(m["prediction"] - row["platelet"]) / abs(row["platelet"]))
            r = registers[int(t)]
            dose = monitor_dose(r["hold"], r["count"], r["term"]) if t < UNTIL else 0.0
            hold_mismatch += int(r["hold"] != row["hold"])
            dose_mismatch += int(dose != row["dose"])
            if row["visit"] and slice_name == "measured":
                # The draw each visit read: the measured value over the prediction, `1 + sigma z`
                # (the predictions' own difference is the trajectory column).
                read_error = max(read_error, abs(m["simulated_observation"] / m["prediction"]
                                                  - row["y"] / row["platelet"]))
        holds = sum(1 for e in traced["events"] if e["kind"] == "set" and e["register"] == "hold"
                    and e["value"] == 1.0 and e["status"] == "applied")
        margins = [g["margin"] for g in traced["guards"] if g.get("margin") is not None]
        subjects.append({
            "subject": index, "hours": len(rows), "holds": holds,
            "step_downs": registers[END]["count"], "terminated": registers[END]["term"] == 1.0,
            "max_relative_platelet_difference": worst,
            "hold_mismatches": hold_mismatch, "dose_mismatches": dose_mismatch,
            "max_visit_draw_difference": read_error if slice_name == "measured" else None,
            "smallest_guard_margin": min(margins) if margins else None,
        })
    return subjects


def run(root):
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        sources = fetch(directory)
        etas, drawn = draw_etas()
        version = subprocess.run(
            ["Rscript", "-e", 'cat(as.character(packageVersion("mrgsolve")))'],
            check=True, capture_output=True, text=True).stdout.strip()
        subprocess.run(["cargo", "build", "-q", "--release", "-p", "mantra-cli"], check=True,
                       cwd=root)
        events = mantra_events(range(1, len(etas) + 1))
        slices = {}
        for slice_name in ("prediction", "measured"):
            rows = run_mrgsolve(directory, etas, slice_name)
            draws = mantra_draws(etas, rows if slice_name == "measured" else None)
            report, seconds = run_mantra(root, directory, events, draws, slice_name)
            slices[slice_name] = {"mantra_seconds": seconds,
                                  "subjects": compare(rows, report, slice_name)}
    out = {
        "schema": "mantra.validation.model-events-platelet/v1",
        "sources": {"repository": REPOSITORY, "commit": COMMIT, "license": "GPL-2.0",
                    "files": sources, "committed": False},
        "mrgsolve": version,
        "settings": {"ADJUST": 1, "BMAX": BMAX, "UNTIL": UNTIL, "end": END, "delta": 1,
                     "subjects": SUBJECTS, "seed": SEED, "mrgsolve_seed": MRGSOLVE_SEED,
                     "etas_drawn": drawn, "sigma": SIGMA},
        "tolerance": {"platelet_relative": TRAJECTORY_TOLERANCE},
        "slices": slices,
        "seconds": time.monotonic() - started,
    }
    stamp(out, root)
    verify(out)
    (root / REPORT).write_bytes((json.dumps(out, indent=2) + "\n").encode())
    return out


def verify(report):
    for name, block in report["slices"].items():
        for subject in block["subjects"]:
            if subject["hold_mismatches"] or subject["dose_mismatches"]:
                raise SystemExit(f"{name}: subject {subject['subject']}'s monitor differs from "
                                 "mrgsolve's")
            if subject["max_relative_platelet_difference"] > report["tolerance"]["platelet_relative"]:
                raise SystemExit(f"{name}: subject {subject['subject']}'s platelets differ by "
                                 f"{subject['max_relative_platelet_difference']:.2e}")
            read = subject["max_visit_draw_difference"]
            if read is not None and read > 1e-12:
                raise SystemExit(f"{name}: subject {subject['subject']}'s visits read a draw "
                                 f"{read:.2e} away from mrgsolve's")
    if not any(s["holds"] for b in report["slices"].values() for s in b["subjects"]):
        raise SystemExit("no subject was ever held: the study does not exercise the monitor")


def sci(x):
    return "-" if x is None else f"{x:.2e}"


def block(report):
    rows = []
    for name, slice_block in report["slices"].items():
        for s in slice_block["subjects"]:
            rows.append([name, str(s["subject"]), str(s["holds"]), f"{s['step_downs']:g}",
                         "yes" if s["terminated"] else "no",
                         f"{s['hold_mismatches']} / {s['dose_mismatches']}",
                         sci(s["max_relative_platelet_difference"]),
                         sci(s["max_visit_draw_difference"]),
                         f"{s['smallest_guard_margin']:.3f}" if s["smallest_guard_margin"] is not None else "-"])
    text = table(
        ["slice", "subject", "holds", "step-downs", "stopped", "hold / dose hours differing",
         "platelets (max rel.)", "visit draw (max abs.)", "smallest decisive margin"],
        ["---", "---:", "---:", "---:", "---", "---:", "---:", "---:", "---:"],
        rows,
    )
    hours = report["slices"]["prediction"]["subjects"][0]["hours"]
    sources = ", ".join(f"`{f['file']}` (sha256 `{f['sha256'][:12]}`)" for f in report["sources"]["files"])
    text += (
        f"\n\n{report['settings']['subjects']} subjects, {hours} hours each, mrgsolve "
        f"{report['mrgsolve']} on {sources} at commit `{report['sources']['commit'][:12]}` "
        f"(GPL-2.0, fetched at run time and not committed). Random effects from the published "
        f"Omega, {report['settings']['etas_drawn']} drawn to keep {report['settings']['subjects']} "
        f"within the truncation. The platelets agree within "
        f"{report['tolerance']['platelet_relative']:g} relative at every hour; every hour's hold and "
        f"dose agree; in the measured slice each visit reads mrgsolve's own draw (the measured value "
        f"over the prediction, `1 + sigma z`, within rounding). MANTRA revision: "
        f"{describe(report)}."
    )
    return text


def render(root, check):
    report_path = root / REPORT
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "model-events-platelet:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand model-events-platelet`")
        return
    report = json.loads(report_path.read_text())
    verify(report)
    rendered = replace_block(text, "model-events-platelet", block(report), readme)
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
