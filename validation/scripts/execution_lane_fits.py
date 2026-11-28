#!/usr/bin/env python3
"""Issue #17, stage 3: wall time of fits with their kernel passes in lanes against the same fits
without.

`mantra fit --lanes N` asks the runtime to carry N subjects through one kernel pass. It may not
change a result, and this script checks that it does not while it measures what it does to wall
time: one build (the working tree's release binary), each fit run with no lanes and with 2, 4 and
8, interleaved within a repetition, medians with the raw samples kept. The outputs are compared
with the record of lane use removed, so a row cannot be faster by computing something else, and
that record (passes offered to lanes, passes taken in them) is kept per row: a fit whose kernel
has no lane form is in the table as what a request costs where it reaches nothing.

The fits are those of `execution_prepared_timing.py`, so a row here reads against the rows of the
earlier steps, two seeded cohorts of the #16 pooled design, so that the fit of the large study is
not the only one large enough for the pass to be most of the work, two fits by adaptive
Gauss-Hermite quadrature, a mixture, and (stage 4) fits of two linear compartmental systems
stepped by a matrix exponential. A sweep then varies the
number of subjects and the records per subject apart, on 1, 8 and 14 threads, to show where lanes
pay. Run it on an idle machine.

Usage: execution_lane_fits.py ROOT
Writes ROOT/validation/execution/reports/execution_lane_fits.json.
"""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidation_invariance as base  # noqa: E402
from execution_prepared_timing import CASES  # noqa: E402

LANES = [None, 2, 4, 8]
THREADS = [1, 8]
SWEEP_THREADS = [1, 8, 14]
LARGE = "validation/large_scale/fixtures"
LARGE_MODEL = f"{LARGE}/sparse_multidose_study_initial.model.json"
# The seeded cohorts of the #16 pooled design (`execution_baseline --write-cohort`), written at
# measurement time and not checked in.
POOLED = [300, 1000]
# The subject counts of the adaptive quadrature benchmark's `matrix_exponential` cell
# (`execution_baseline --write-quadrature-cell`), written at measurement time too.
MATRIX_EXPONENTIAL_CELLS = [24, 96]
# The sweep: one population with long records cut to its first subjects, and two with short
# records copied end to end, so that subjects and records per subject vary apart.
# (label, model, events, how, sizes, fit arguments, repetitions)
SWEEP = [
    ("the 300-subject study, first subjects", LARGE_MODEL,
     f"{LARGE}/sparse_multidose_study.events.json", "first", [25, 50, 100, 200, 300],
     ["--max-iterations", "3"], 5),
    ("the 48-subject population, copies", "validation/geometric_uncertainty/fixtures/"
     "positive_initial.model.json", "validation/geometric_uncertainty/fixtures/"
     "population.events.json", "copies", [1, 2, 4, 8, 12], ["--max-iterations", "6"], 7),
    ("the 60-subject covariate population, copies", "validation/covariates/fixtures/"
     "initial_covariate.model.json", "validation/covariates/fixtures/population.events.json",
     "copies", [1, 4, 12], ["--max-iterations", "6"], 7),
]


def without_lane_records(result):
    """A fit result without what records its use of lanes."""
    result.pop("lanes", None)
    for iteration in result["iterations"]:
        evaluations = iteration.get("evaluations", {})
        evaluations.pop("passes_offered_to_lanes", None)
        evaluations.pop("passes_in_lanes", None)
    return result


def first_subjects(document, count):
    """The event document of the first `count` subjects of `document`."""
    kept = []
    for record in document["records"]:
        if record["subject"] not in kept:
            if len(kept) == count:
                continue
            kept.append(record["subject"])
    kept = set(kept)
    return dict(document, records=[r for r in document["records"] if r["subject"] in kept])


def copies(document, count):
    """`document` end to end `count` times, each copy's subjects named apart."""
    records = []
    for copy in range(count):
        for record in document["records"]:
            records.append(dict(record, subject=f"{record['subject']}-copy{copy}",
                                source_row=len(records)))
    return dict(document, records=records)


def measure(root, binary, name, arguments, threads, repetitions, output):
    """One fit at one thread count with no lanes and with each lane count, interleaved."""
    samples = {lanes: [] for lanes in LANES}
    results = {}
    for _ in range(repetitions):
        for lanes in LANES:
            output.unlink(missing_ok=True)
            command = [str(binary), *arguments, "--threads", str(threads),
                       "--output", str(output)]
            if lanes is not None:
                command += ["--lanes", str(lanes)]
            start = time.perf_counter()
            done = subprocess.run(command, cwd=root, capture_output=True,
                                  env=dict(os.environ))
            samples[lanes].append(time.perf_counter() - start)
            if done.returncode or not output.exists():
                sys.exit(f"{name} failed with {lanes} lanes: "
                         f"{done.stderr.decode()[-400:]}")
            results[lanes] = json.loads(output.read_text())
    use = {lanes: results[lanes].get("lanes") for lanes in LANES}
    plain = without_lane_records(results[None])
    row = {
        "threads": threads,
        "repetitions": repetitions,
        "per_subject_s": statistics.median(samples[None]),
        "lanes": [{
            "lanes": lanes,
            "time_s": statistics.median(samples[lanes]),
            "samples_s": samples[lanes],
            "passes_offered": use[lanes]["passes_offered"],
            "passes_in_lanes": use[lanes]["passes_in_lanes"],
            "output_identical": without_lane_records(results[lanes]) == plain,
        } for lanes in LANES[1:]],
        "per_subject_samples_s": samples[None],
        "per_subject_reports_no_lanes": use[None] is None,
    }
    print(f"{name:72s} threads {threads:2d}  per subject {row['per_subject_s']:7.3f} s  "
          + "  ".join(f"{cell['lanes']} lanes {cell['time_s']:7.3f} s "
                      f"({row['per_subject_s'] / cell['time_s']:.2f}x, "
                      f"{cell['passes_in_lanes']}/{cell['passes_offered']}, "
                      f"identical {cell['output_identical']})"
                      for cell in row["lanes"]), flush=True)
    return row


def main():
    root = Path(sys.argv[1]).resolve()
    binary = base.build(root, root / "target")[1]
    base.sh(["cargo", "build", "-q", "--release", "-p", "mantra-fit", "--example",
             "execution_baseline"], root)
    cohort = root / "target/release/examples/execution_baseline"
    rows, sweep = [], []
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "fit.json"
        # The single-level fits only: the occasion-level ones run `mantra fit` too since issue #185,
        # whose structured fitters refuse a lane count by name.
        cases = [(name, binds, arguments, repetitions)
                 for name, (binds, arguments, _, repetitions) in CASES.items()
                 if arguments[0] == "fit" and not name.startswith("fit-occasion")]
        for subjects in POOLED:
            events = Path(tmp) / f"pooled_{subjects}.events.json"
            base.sh([str(cohort), "--write-cohort", str(subjects), "--to", str(events)], root)
            cases.append((f"fit, pooled design, {subjects:,} subjects", "nothing",
                          ["fit", LARGE_MODEL, str(events), "--no-uncertainty",
                           "--max-iterations", "3"], 3))
        # The adaptive Gauss-Hermite objective, whose closure takes the same pass at each mode
        # and then visits its grid's nodes per subject.
        scaling = "validation/optimizer_scaling/fixtures"
        cases += [
            ("fit by adaptive quadrature (3 nodes), no covariate, 300 subjects", "nothing",
             ["fit", LARGE_MODEL, f"{LARGE}/sparse_multidose_study.events.json",
              "--no-uncertainty", "--max-iterations", "3", "--agq-nodes", "3"], 3),
            ("fit by adaptive quadrature (2 nodes), two compartments, 16 subjects", "nothing",
             ["fit", f"{scaling}/tier4_2cmt_mammillary_initial.model.json",
              f"{scaling}/tier4_2cmt_mammillary.events.json", "--no-uncertainty",
              "--max-iterations", "3", "--agq-nodes", "2"], 5),
        ]
        # A linear compartmental system stepped by its matrix exponential (stage 4): the
        # seven-compartment parent and metabolite system of `validation/multi_endpoint`, and the
        # two-compartment, two-endpoint cell the adaptive quadrature benchmarks of issue #252
        # were timed on, written here at 24 and 96 subjects.
        multi = "validation/multi_endpoint/fixtures"
        cases.append(
            ("fit, matrix exponential, seven compartments, two endpoints, 12 subjects", "nothing",
             ["fit", f"{multi}/parent_metabolite_two_endpoint_initial.model.json",
              f"{multi}/parent_metabolite_two_endpoint.population.events.json",
              "--no-uncertainty", "--max-iterations", "3"], 3))
        for subjects in MATRIX_EXPONENTIAL_CELLS:
            model = Path(tmp) / f"cell_{subjects}.model.json"
            events = Path(tmp) / f"cell_{subjects}.events.json"
            base.sh([str(cohort), "--write-quadrature-cell", str(subjects), "--model", str(model),
                     "--to", str(events)], root)
            cell = f"matrix exponential, two endpoints, {subjects} subjects"
            cases += [
                (f"fit, {cell}", "nothing",
                 ["fit", str(model), str(events), "--no-uncertainty", "--max-iterations", "3"], 5),
                (f"fit by adaptive quadrature (3 nodes), {cell}", "nothing",
                 ["fit", str(model), str(events), "--no-uncertainty", "--max-iterations", "3",
                  "--agq-nodes", "3"], 5),
            ]
        # A population mixture, whose closure takes a pass per class at that class's mode. No
        # mixture population is checked in: this one is the two subjects of the oral fixture at
        # 40 dose levels, with their observations spread by up to 3%, which gives the fit work
        # to time and nothing to estimate.
        oral = json.loads((root / "fixtures/one_compartment_oral.events.json").read_text())
        records = []
        for copy in range(40):
            for record in oral["records"]:
                record = dict(record, subject=f"{record['subject']}-{copy:02d}",
                              source_row=len(records))
                if record.get("kind") == "dose" and record.get("amount"):
                    record["amount"] *= 1 + 0.02 * copy
                if record.get("kind") == "observation":
                    record["value"] *= 1 + 0.03 * ((copy * 7) % 11 - 5) / 5
                records.append(record)
        mixture_events = Path(tmp) / "mixture_80.events.json"
        mixture_events.write_bytes(json.dumps(dict(oral, records=records)).encode())
        cases.append(
            ("fit, two-class mixture, 80 subjects (two subjects at 40 dose levels)", "nothing",
             ["fit", "validation/population_mixture/fixtures/two_class_recovery.model.json",
              str(mixture_events), "--no-uncertainty", "--max-iterations", "5"], 3))
        for name, binds, arguments, repetitions in cases:
            for threads in THREADS:
                row = measure(root, binary, name, arguments, threads, repetitions, output)
                shown = " ".join(a if not a.startswith(tmp) else Path(a).name for a in arguments)
                rows.append({"case": name, "binds": binds, "arguments": shown, **row})

        for label, model, events, how, sizes, extra, repetitions in SWEEP:
            document = json.loads((root / events).read_text())
            for size in sizes:
                cut = first_subjects(document, size) if how == "first" else copies(document, size)
                path = Path(tmp) / "sweep.events.json"
                path.write_bytes(json.dumps(cut).encode())
                subjects = len({record["subject"] for record in cut["records"]})
                for threads in SWEEP_THREADS:
                    row = measure(root, binary, f"{label}: {subjects}",
                                  ["fit", model, str(path), "--no-uncertainty", *extra], threads,
                                  repetitions, output)
                    sweep.append({"population": label, "subjects": subjects,
                                  "records": len(cut["records"]), **row})
    report = {
        "issue": 17,
        "stage": 3,
        "head": base.sh(["git", "rev-parse", "HEAD"], root, capture=True),
        "working_tree_dirty": bool(base.sh(["git", "status", "--porcelain", "--", "crates"], root,
                                           capture=True)),
        "logical_cores": os.cpu_count(),
        "method": "one release build; each fit with no lanes and with 2, 4 and 8, interleaved "
                  "within a repetition; medians, raw samples kept; outputs compared without the "
                  "record of lane use",
        "rows": rows,
        "sweep": sweep,
    }
    out = root / "validation/execution/reports/execution_lane_fits.json"
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
