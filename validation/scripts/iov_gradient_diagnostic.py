#!/usr/bin/env python3
"""Why MANTRA's occasion population gradient differs from FeRx's finite-difference gradient (issue #23). Usage: iov_gradient_diagnostic.py REPO_ROOT

`ferx_fixed_point` reports, for an occasion model, the population gradient of `population_occasion_laplace_nll_closure`: the exact
conditional term plus a central finite difference of the Laplace log-determinant. Until issue #257 the default re-solved the
conditional mode at every perturbed point (step 1e-4); the default now differences along the implicit-function-theorem mode path with
no re-solve (`MANTRA_LOGDET_CANDIDATE=resolve` restores the old arm for comparison). With the old default, on the occasion
fixture `warfarin_iov` at the `init_mode` comparison point one Omega coordinate (`omega_log_cholesky_2_2`) is off by ~5e-3 while the
other ten agree to ~1e-6, in `warfarin_iov_uneven` by the same amount, and in `warfarin_iov_bloq` all coordinates are off by ~3e-4.

This script separates the causes with a reference that involves neither tool's gradient: a fourth-order central finite difference of
MANTRA's *own objective* along each chart coordinate. It then recomputes MANTRA's gradient with the log-determinant candidate, finite-difference
step and the conditional-mode tolerance varied (`MANTRA_LOGDET_CANDIDATE`, `MANTRA_LOGDET_FD_STEP`, `MANTRA_ETA_TOLERANCE`) and reports the worst coordinate error
against that reference for each setting, plus the worst gap to FeRx's chart finite difference (from the fixed-point rows).
Writes validation/ferx/reports/iov_gradient_diagnostic.json.
"""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
sys.argv = [sys.argv[0], str(root)]
import run_ferx_fixed_point as rf  # noqa: E402  (model writing, chart perturbation helpers, binary paths)

ferx = root / "validation/ferx"
CASES = ["warfarin_iov", "warfarin_iov_uneven", "warfarin_iov_bloq"]
RESOLVE = {"MANTRA_LOGDET_CANDIDATE": "resolve"}
SETTINGS = [("linearized mode, default (step 1e-4, default mode tolerance)", {}),
            ("linearized mode, step 1e-5", {"MANTRA_LOGDET_FD_STEP": "1e-5"}),
            ("linearized mode, step 1e-3", {"MANTRA_LOGDET_FD_STEP": "1e-3"}),
            ("linearized mode, mode tolerance 1e-12", {"MANTRA_ETA_TOLERANCE": "1e-12"}),
            ("re-solved modes (pre-#257 default), step 1e-4", {**RESOLVE}),
            ("re-solved modes, step 1e-5", {**RESOLVE, "MANTRA_LOGDET_FD_STEP": "1e-5"}),
            ("re-solved modes, step 1e-3", {**RESOLVE, "MANTRA_LOGDET_FD_STEP": "1e-3"}),
            ("re-solved modes, mode tolerance 1e-12", {**RESOLVE, "MANTRA_ETA_TOLERANCE": "1e-12"}),
            ("re-solved modes, step 1e-3, mode tolerance 1e-12", {**RESOLVE, "MANTRA_LOGDET_FD_STEP": "1e-3", "MANTRA_ETA_TOLERANCE": "1e-12"})]


def chol(om):
    n = len(om)
    L = [[0.0] * n for _ in range(n)]
    for a in range(n):
        for b in range(a + 1):
            s = om[a][b] - sum(L[a][k] * L[b][k] for k in range(b))
            L[a][b] = math.sqrt(s) if a == b else s / L[b][b]
    return L


def recompose(L):
    n = len(L)
    return [[sum(L[a][k] * L[b][k] for k in range(n)) for b in range(n)] for a in range(n)]


def moved_point(point, name, delta, mapping):
    """The comparison point with MANTRA chart coordinate `name` moved by `delta` (the same chart the gradient is reported in)."""
    p = copy.deepcopy(point)
    mp = p["mantra"]
    if name.startswith("log_"):
        base = name[4:]
        mp["parameters"][base] *= math.exp(delta)
    elif name.startswith(("omega_log_cholesky_", "pi_log_cholesky_")):
        key = "covariance_iov" if name.startswith("pi_") else "covariance"
        _, _, _, i, j = name.split("_")
        i, j = int(i), int(j)
        L = chol(mp[key])
        if i == j:
            L[i][i] *= math.exp(delta)
        else:
            L[i][j] += delta
        mp[key] = recompose(L)
    else:
        mp["parameters"][name] += delta
    return p


def run_example(case, template, point, env_extra, tmp, tag):
    m = Path(tmp) / f"{tag}.json"
    m.write_bytes(json.dumps(rf.mantra_model(template, point)).encode())
    env = {**os.environ, **env_extra}
    res = subprocess.run([str(rf.MANTRA_BIN), str(m), str(case / "mantra/events.json"), "zero"], capture_output=True, text=True, env=env)
    return json.loads(res.stdout[res.stdout.find("{"):])


out = {"schema": "mantra.ferx-iov-gradient-diagnostic/v1", "reference": "fourth-order central finite difference (h = 5e-3) of MANTRA's own objective along each chart coordinate",
       "cases": []}
with tempfile.TemporaryDirectory(prefix="iov_grad_") as tmp:
    for name in CASES:
        case = ferx / "cases" / name
        template = json.loads((case / "mantra/model.template.json").read_text())
        mapping = json.loads((case / "mapping.json").read_text())
        point = {p["id"]: p for p in json.loads((case / "points.json").read_text())}["init_mode"]
        rows = [json.loads(l) for l in (ferx / f"reports/{name}.rows.jsonl").read_text().splitlines()]
        ferx_fd = {r["index"]: r["value"] for r in rows if r["quantity"] == "population_gradient" and r["tool"] == "ferx"}
        base = run_example(case, template, point, {"FERX_POPULATION_DERIVATIVES": "1"}, tmp, "base")
        g = base["population_gradient"]["gradient"]["gradient"]
        names = g["parameters"]
        h = 5e-3
        ref = {}
        for coord in names:
            f = lambda d, t: run_example(case, template, moved_point(point, coord, d, mapping), {}, tmp, f"{coord}.{t}")["objective"]  # noqa: E731
            ref[coord] = (f(-2 * h, "m2") - 8 * f(-h, "m1") + 8 * f(h, "p1") - f(2 * h, "p2")) / (12 * h)
        entry = {"case": name, "point": "init_mode", "coordinates": names, "reference_objective_fd": ref, "settings": []}
        for label, env in SETTINGS:
            doc = run_example(case, template, point, {"FERX_POPULATION_DERIVATIVES": "1", **env}, tmp, "setting")
            gg = doc["population_gradient"]["gradient"]["gradient"]
            vals = dict(zip(gg["parameters"], gg["values"]))
            err_ref = {c: abs(vals[c] - ref[c]) for c in names}
            err_ferx = {c: abs(vals[c] - ferx_fd[c]) for c in names if c in ferx_fd}
            worst = max(err_ref, key=err_ref.get)
            entry["settings"].append({"setting": label, "env": env, "max_abs_error_vs_objective_fd": err_ref[worst], "worst_coordinate": worst,
                                      "second_worst_abs_error_vs_objective_fd": sorted(err_ref.values())[-2],
                                      "max_abs_difference_to_ferx_chart_fd": max(err_ferx.values()) if err_ferx else None})
            print(f"{name:22s} {label:42s} max |grad - objective FD| = {err_ref[worst]:.2e} at {worst}; max |grad - FeRx FD| = {max(err_ferx.values()):.2e}", flush=True)
        ferx_vs_ref = {c: abs(ferx_fd[c] - ref[c]) for c in names if c in ferx_fd}
        entry["ferx_chart_fd_vs_objective_fd_max_abs"] = max(ferx_vs_ref.values())
        out["cases"].append(entry)
(ferx / "reports/iov_gradient_diagnostic.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
print("wrote reports/iov_gradient_diagnostic.json")
