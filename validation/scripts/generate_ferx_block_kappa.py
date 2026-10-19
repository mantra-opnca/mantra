#!/usr/bin/env python3
"""Derive the correlated-kappa case `warfarin_iov_block_kappa` from `warfarin_iov` (issue #23). Usage: generate_ferx_block_kappa.py REPO_ROOT

`warfarin_iov` has one kappa on CL. This case adds a second, correlated one: KAPPA_V on V, with
`Pi = [[0.01, 0.004], [0.004, 0.006]]` (correlation 0.52), so the occasion covariance is a dense 2 x 2 block on both sides: FeRx's
`block_kappa (KAPPA_CL, KAPPA_V) = [lower triangle]` and a two-effect MANTRA occasion block with a dense covariance. Everything else
(data, doses, occasions, subject-level Omega, residual model, comparison points) is copied from `warfarin_iov`, so the only change is
the one declared here. The case is derived, not an upstream fixture: it carries no upstream file hash for the model, and the
`ferx_modification` and `mantra_modification` fields say what was edited. No FeRx checkout is needed.
"""
import json
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
cases = root / "validation/ferx/cases"
src, dst = cases / "warfarin_iov", cases / "warfarin_iov_block_kappa"
TRUTH = [[0.01, 0.004], [0.004, 0.006]]
START = [[0.02, 0.0], [0.0, 0.012]]  # a diagonal, doubled start: the off-diagonal must be estimated

for sub in ("ferx", "mantra"):
    (dst / sub).mkdir(parents=True, exist_ok=True)
shutil.copy(src / "ferx/data.csv", dst / "ferx/data.csv")
shutil.copy(src / "mantra/events.json", dst / "mantra/events.json")

# FeRx model: block_kappa over (KAPPA_CL, KAPPA_V), V carries its kappa.
text = (src / "ferx/model.ferx").read_text()
assert "kappa KAPPA_CL ~ 0.01" in text and "V  = TVV  * exp(ETA_V)" in text
text = text.replace("kappa KAPPA_CL ~ 0.01", "block_kappa (KAPPA_CL, KAPPA_V) = [0.01, 0.004, 0.006]")
text = text.replace("V  = TVV  * exp(ETA_V)", "V  = TVV  * exp(ETA_V + KAPPA_V)")
text = "# Derived from warfarin_iov for issue #23: a second, correlated kappa (KAPPA_V on V) makes the occasion covariance a dense 2x2 block_kappa.\n" + text
(dst / "ferx/model.ferx").write_bytes(text.encode())

# MANTRA template: a two-effect occasion block with a dense covariance, V_i carries KAPPA_V.
template = json.loads((src / "mantra/model.template.json").read_text())
sm = template["scientific_model"]
sm["id"] = "warfarin-iov-block-kappa"
block = sm["random_effects"][1]
block["effects"] = ["KAPPA_CL", "KAPPA_V"]
block["covariance"] = TRUTH
v = next(p for p in sm["individual_parameters"] if p["id"] == "V1_i")
exp_arg = v["expression"]["args"][1]["arg"]
assert exp_arg == {"op": "random_effect", "id": "ETA_V"}
v["expression"]["args"][1]["arg"] = {"op": "add", "args": [{"op": "random_effect", "id": "ETA_V"}, {"op": "random_effect", "id": "KAPPA_V"}]}
(dst / "mantra/model.template.json").write_bytes((json.dumps(template, indent=2) + "\n").encode())

# Points: truth at init, a diagonal start at the perturbed points.
points = json.loads((src / "points.json").read_text())
for p in points:
    new = TRUTH if p["id"].startswith("init") else START
    p["mantra"]["covariance_iov"] = new
    p["ferx"]["omega_iov"] = new
(dst / "points.json").write_bytes((json.dumps(points, indent=2) + "\n").encode())

mapping = json.loads((src / "mapping.json").read_text())
mapping["case"] = "warfarin_iov_block_kappa"
mapping["ferx_modification"] = ("derived from warfarin_iov: `kappa KAPPA_CL ~ 0.01` becomes `block_kappa (KAPPA_CL, KAPPA_V) = [0.01, 0.004, 0.006]` and V = TVV * exp(ETA_V + KAPPA_V); "
                                "no upstream file carries this model, so the model hash below is the parent's and does not describe this file")
mapping["mantra_modification"] = ("derived from warfarin_iov: the occasion block gains KAPPA_V with Pi = [[0.01, 0.004], [0.004, 0.006]] and V1_i = TVV * exp(ETA_V + KAPPA_V)")
mapping["event_semantics"] = ("IOV on CL and V with correlated kappas (correlation 0.52): the OCC column (one value per dose) becomes a dose-triggered occasion block with independent draws of the "
                              "two-vector kappa per occasion; two occasions per subject")
mapping["occasion_covariance"] = {"form": "variance/covariance", "effects": ["KAPPA_CL", "KAPPA_V"], "structure": "dense (FeRx block_kappa, lower triangle row-major)"}
mapping["population_derivative_points"] = ["init_mode"]
(dst / "mapping.json").write_bytes((json.dumps(mapping, indent=2) + "\n").encode())
print("wrote", dst.relative_to(root))
