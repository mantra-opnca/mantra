#!/usr/bin/env python3
"""Bitwise invariance of non-`generic_ode` kernels under the noise-aware mode search (issue #253).

Usage: noise_floor_analytical_invariance.py REPO_ROOT --baseline-binary PATH

`objective_noise_floor` is exactly 0.0 off `generic_ode`, so the noise step must never engage there. This runs
`evaluate-population` (full-dimension and identifiability-subspace searches) and a short `fit` on every analytical,
matrix-exponential and mammillary fixture pair with the landed binary and a binary built from the commit before the
change, and requires byte-identical output. Fixtures are classified by the kernel their model declares, not by name:
`generic_ode` pairs are positive controls (the noise step is allowed to engage there, and at least one pair must differ,
otherwise the comparison could not detect a change at all). The one field stage 2 added to `fit` output (`laplace_gradient_backend`) is removed before comparing. Exit status is non-zero if a non-`generic_ode` pair differs
or no control differs. Writes validation/generic_ode_speed/reports/noise_floor_analytical_invariance.json.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--baseline-binary", required=True)
args = ap.parse_args()
root = Path(args.root).resolve()
landed, baseline = root / "target/release/mantra", Path(args.baseline_binary).resolve()
fx = root / "fixtures"

PAIRS = [
    ("one_compartment_oral", "one_compartment_oral"),
    ("two_compartment_iv_bolus", "two_compartment_iv_bolus"),
    ("two_compartment_matrix_exponential", "two_compartment_matrix_exponential"),
    ("mammillary_two_compartment", "mammillary_two_compartment"),
    ("mammillary_three_compartment", "mammillary_three_compartment"),
    ("mammillary_dual_absorption", "mammillary_dual_absorption"),
    ("one_compartment_iv_bolus_michaelis_menten", "one_compartment_iv_bolus_michaelis_menten"),
    ("one_compartment_michaelis_menten_multi_dose", "one_compartment_michaelis_menten_multi_dose"),
    ("one_compartment_zero_order_elimination_multi_dose", "one_compartment_zero_order_elimination_multi_dose"),
    ("parent_metabolite_enterohepatic", "parent_metabolite_enterohepatic"),
]
CMDS = [
    ("evaluate-population", []),
    ("evaluate-population", ["--unidentifiable-eta-policy", "shrink-to-prior-mean"]),  # the subspace search path
    ("fit", ["--optimizer", "lbfgs", "--threads", "1", "--max-iterations", "30", "--no-uncertainty"]),
]


def canonical(blob):
    """The output bytes, minus `fit`'s `laplace_gradient_backend` (issue #253 stage 2 added it to `FitResult`; the
    baseline binary predates it). Re-serialised with sorted keys, so only values are compared, not whitespace."""
    try:
        doc = json.loads(blob)
    except ValueError:
        return blob
    if isinstance(doc, dict):
        doc.pop("laplace_gradient_backend", None)
    return json.dumps(doc, sort_keys=True).encode()


def run(binary, cmd, model, events, extra, out):
    argv = [str(binary), cmd, str(model), str(events)] + extra + ["--output", str(out)]
    proc = subprocess.run(argv, capture_output=True, text=True)
    return proc.returncode, canonical(out.read_bytes()) if out.exists() else b"", proc.stderr.strip().splitlines()[-1:] or [""]


def kernel_kinds(model_path):
    sm = json.loads(model_path.read_text())["scientific_model"]
    return sorted({c["kind"] for c in sm.get("structural_components", sm.get("components", []))})


rows, ok, control_differs = [], True, False
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    for model, events in PAIRS:
        m, e = fx / f"{model}.model.json", fx / f"{events}.events.json"
        if not (m.exists() and e.exists()):
            rows.append({"model": model, "skipped": "fixture missing"})
            continue
        kinds = kernel_kinds(m)
        control = "generic_ode" in kinds
        for cmd, extra in CMDS:
            codes, blobs = [], []
            for name, binary in (("baseline", baseline), ("landed", landed)):
                code, blob, err = run(binary, cmd, m, e, extra, d / f"{name}.json")
                (d / f"{name}.json").unlink(missing_ok=True)
                codes.append(code)
                blobs.append(blob)
            same = codes[0] == codes[1] and blobs[0] == blobs[1]
            if control:
                control_differs |= not same
            else:
                ok &= same
            rows.append({"model": model, "kernels": kinds, "role": "positive_control" if control else "invariant",
                         "command": cmd, "flags": extra, "exit_codes": codes, "bytes": len(blobs[1]),
                         "sha256": hashlib.sha256(blobs[1]).hexdigest()[:16], "bitwise_identical": same})
            print(("same" if same else "DIFF"), "control" if control else "invariant", model, cmd, extra, flush=True)

out = root / "validation/generic_ode_speed/reports/noise_floor_analytical_invariance.json"
out.write_bytes((json.dumps({"non_generic_ode_all_identical": ok, "a_generic_ode_control_differs": control_differs,
                           "rows": rows}, indent=1) + "\n").encode())
print("non-generic_ode all bitwise identical:", ok, "| a generic_ode control differs:", control_differs)
sys.exit(0 if ok and control_differs else 1)
