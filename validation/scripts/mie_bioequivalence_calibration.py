#!/usr/bin/env python3
"""The repeated-study calibration of the MIE bioequivalence procedure (issue #237), on demand.

Chen et al. (2024)'s grid on the crossover analogue: four designs (24 or 40 subjects; 10, 5 or 3
samples per period), the low and the high variability, true GMR 0.80 and 1.25 (type-I error) and
0.90 (power), 500 studies a cell. Each arm is its own design request, run by `mantra
design-mie-be` with its own checkpoint so it can be run, interrupted and resumed apart:

* `geometric`: the geometric uncertainty (1000 draws), the typical-subject target (the paper's);
* `sir`: SIR with the paper's schedule (six iterations of 2000 candidates, 1000 resamples), at
  its strictest failure rule: no failed candidate evaluation allowed, and the failures tested
  (`maximum_failure_fraction` 0, `failed_evaluations` tested). SIR's default allows 1%; this is
  the setting the committed runs used, declared so that a change of default cannot move them;
* `population`: the geometric uncertainty (200 draws), the population target (100 virtual
  subjects, shared occasion pairing), on the rich and the very sparse designs.

The type-I acceptance region is computed from Binomial(500, 0.05) at 95% (3.2%-7.0%), as the
paper's. Every study, failed or not, is in its cell's denominator.

`--reduced` runs an arm on two designs (n24_rich, n40_very_sparse) at 100 studies a cell, written
under `calibration_<arm>_reduced` names: every method end to end, not a calibration.

    python3 validation/scripts/mie_bioequivalence_calibration.py ROOT --arm geometric|sir|population
        [--reduced] [--replicates N] [--threads T]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import generate_mie_bioequivalence_fixtures as fixtures  # noqa: E402

DESIGNS = [
    ("n40_rich", [20, 20], fixtures.RICH),
    ("n24_rich", [12, 12], fixtures.RICH),
    ("n24_sparse", [12, 12], fixtures.SPARSE),
    ("n40_very_sparse", [20, 20], fixtures.VERY_SPARSE),
]
TRUTHS = [
    (f"{variability}_{label}", f"truth_{variability}_{label}.model.json", role, gmr)
    for variability in ("low", "high")
    for label, role, gmr in (("080", "null_lower", 0.8), ("125", "null_upper", 1.25),
                             ("090", "alternative", 0.9))
]


# The reduced run (`--reduced`): every arm on the sparsest and the richest 24/40-subject designs at
# 100 studies a cell. It shows each provider working end to end on the paper's truths; at 100 studies a
# cell its type-I interval is too wide to calibrate (about 2-11% around 5%), so its reports and request
# carry their own names (`calibration_<arm>_reduced.*`) and never stand in for the full grid.
REDUCED_DESIGNS = ("n24_rich", "n40_very_sparse")
REDUCED_REPLICATES = 100


def arm_request(arm, replicates, reduced=False):
    if arm == "geometric":
        arms = [{"id": "geometric", "provider": {"kind": "geometric", "draws": 1000}}]
        target, designs = {"kind": "typical"}, DESIGNS
        pairing = None
    elif arm == "sir":
        stages = [{"candidates": 2000, "resamples": 1000}] * 6
        arms = [{"id": "sir", "provider": {"kind": "sir", "request": {
            "schema_version": "mantra.sir-request/v1alpha1",
            "proposal_source": "expected_product_geometry", "schedule": stages,
            "maximum_failure_fraction": 0.0}}}]
        target, designs = {"kind": "typical"}, DESIGNS
        pairing = None
    else:
        arms = [{"id": "geometric_population",
                 "provider": {"kind": "geometric", "draws": 200}}]
        target = {"kind": "population", "virtual_subjects": 100}
        designs = [DESIGNS[1], DESIGNS[3]]
        pairing = "shared"
    if reduced:
        designs = [d for d in designs if d[0] in REDUCED_DESIGNS]
    request = fixtures.design_request(
        candidates=[{"id": i, "subjects_per_sequence": n, "schedule": s} for i, n, s in designs],
        truths=[{"id": i, "model": m, "role": r, "true_gmr": g} for i, m, r, g in TRUTHS],
        replicates=replicates,
        arms=arms,
        seed=23701,
    )
    request["analysis"]["mie"] = fixtures.mie_request(target, pairing)
    request["selection"] = "minimum_total_subjects"
    return request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--arm", required=True, choices=["geometric", "sir", "population"])
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--reduced", action="store_true",
                        help="two designs at 100 studies a cell, written under `_reduced` names")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    replicates = args.replicates or (REDUCED_REPLICATES if args.reduced else 500)
    stem = f"calibration_{args.arm}{'_reduced' if args.reduced else ''}"
    root = Path(args.root).resolve()
    fixtures.main(root, simulated_study=False)
    layer = root / "validation/mie_bioequivalence"
    request = arm_request(args.arm, replicates, args.reduced)
    request_path = layer / "fixtures" / f"{stem}.request.json"
    request_path.write_bytes((json.dumps(request, indent=2) + "\n").encode())
    # The checkpoint is a working file, never evidence: a resumed run reports what a fresh one does.
    checkpoint = root / "target" / f"mie-be-{stem.replace('_', '-')}-{replicates}.ndjson"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    out = layer / "reports" / f"{stem}.json"
    command = [str(root / "target/release/mantra"), "design-mie-be",
               str(layer / "fixtures/analysis.model.json"), str(request_path),
               "--checkpoint", str(checkpoint), "--output", str(out)]
    if args.threads:
        command += ["--threads", str(args.threads)]
    started = time.time()
    subprocess.run(command, check=True)
    report = json.loads(out.read_text())
    report["seconds"] = round(time.time() - started, 1)
    evidence_provenance.stamp(report, root)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out} in {report['seconds']} s")


if __name__ == "__main__":
    main()
