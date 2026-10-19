#!/usr/bin/env python3
"""Precision sweeps behind the issue #23 tolerances (on-demand; writes
validation/ferx/reports/ferx_precision_sweeps.json).

(a) FeRx finite-difference step sweep: max error of FeRx's FD score/Hessian (FERX_FD_SCALE times
    the harness base step) against MANTRA's exact score/Hessian at the same eta.
(b) ODE solver error: each tool's generic_ode Q_i against the exact analytical-kernel twin.
(c) Chart-FD scatter of FeRx's population gradient on three_cpt_iv (the evidence for the fd_noisy class).
Usage: ferx_precision_sweeps.py REPO_ROOT
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import run_ferx_fixed_point as R  # noqa: E402  (module has no side effects without a case arg)

R.root = root
cases = root / "validation/ferx/cases"
out = {"fd_step_sweep": [], "ode_solver_error": [], "chart_fd_scatter": []}

with tempfile.TemporaryDirectory() as tmp:
    for name, point_id in (("warfarin_laplace", "perturbed_mode"), ("warfarin_block_omega_laplace", "perturbed_mode"),
                           ("three_cpt_iv", "init_eta0"), ("two_cpt_oral_cov", "init_eta0")):
        case = cases / name
        template = json.loads((case / "mantra/model.template.json").read_text())
        point = next(p for p in json.loads((case / "points.json").read_text()) if p["id"] == point_id)
        mt = R.run_mantra(case, template, point, tmp)
        fp = {**point["ferx"], "eta": {str(m["subject"]): m["eta"] for m in mt["subjects"]}, "agq_nodes": []}
        (Path(tmp) / "p.json").write_bytes(json.dumps(fp).encode())
        for scale in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
            env = {**os.environ, "FERX_FD_SCALE": str(scale)}
            fx = json.loads(subprocess.run([str(R.FERX_BIN), str(case / "ferx/model.ferx"), str(case / "ferx/data.csv"),
                                            str(Path(tmp) / "p.json")], capture_output=True, text=True, env=env).stdout)
            byid = {str(s["subject"]): s for s in fx["subjects"]}
            worst_h = worst_s = 0.0
            for ms in mt["subjects"]:
                fs = byid[str(ms["subject"])]
                for i, row in enumerate(ms["hessian"]):
                    worst_s = max(worst_s, abs(fs["score"][i] - ms["score"][i]))
                    for j, v in enumerate(row):
                        worst_h = max(worst_h, abs(fs["hessian"][i][j] - v) / max(1.0, abs(v)))
            out["fd_step_sweep"].append({"case": name, "point": point_id, "step_scale": scale,
                                         "max_rel_hessian_error": worst_h, "max_abs_score_error": worst_s})

    # (c) chart-FD scatter of FeRx's population gradient: the two coordinates with the largest MANTRA/FeRx gap.
    case = cases / "three_cpt_iv"
    R.MAPPING = json.loads((case / "mapping.json").read_text())
    point = next(p for p in json.loads((case / "points.json").read_text()) if p["id"] == "init_eta0")
    mt = R.run_mantra(case, json.loads((case / "mantra/model.template.json").read_text()), point, tmp)
    R.WARM_START = {str(m["subject"]): m["mode"]["eta"] for m in mt["subjects"]}
    fx = R.run_ferx(case, {**point["ferx"], "eta": "zero", "agq_nodes": []}, tmp, "scatter")
    nobs = sum(x["n_obs"] for x in fx["subjects"])
    grad = {r["index"]: r["value"] for r in (json.loads(line) for line in (root / "validation/ferx/reports/three_cpt_iv.rows.jsonl").read_text().splitlines())
            if r["point"] == "init_eta0" and r["quantity"] == "population_gradient" and r["tool"] == "mantra"}
    for coord in ("log_TVV3", "log_TVV1"):
        out["chart_fd_scatter"].append({"case": "three_cpt_iv", "point": "init_eta0", "coordinate": coord, "mantra_exact": grad[coord],
                                        "ferx_fd_by_step": {str(h): R.ferx_chart_derivative(case, R.MAPPING, point, coord, tmp, nobs, h=h)
                                                            for h in (5e-4, 1e-3, 2.5e-3, 5e-3)}})

    ref = {}
    for tool_case, label in (("warfarin_laplace", "analytical"), ("warfarin_ode_laplace", "ode_tight"),
                             ("warfarin_ode_laplace_as_shipped", "ode_as_shipped")):
        rows = [json.loads(line) for line in (root / f"validation/ferx/reports/{tool_case}.rows.jsonl").read_text().splitlines()]
        ref[label] = {(r["tool"], r["point"], r["quantity"], r["subject"], json.dumps(r["index"])): r["value"]
                      for r in rows if r["objective_id"] == "laplace_exact_hessian_n1" and isinstance(r["value"], float)}
    for label in ("ode_tight", "ode_as_shipped"):
        for tool in ("mantra", "ferx"):
            for q in ("q_at_eta", "score", "hessian", "laplace_subject"):
                worst_abs = worst_rel = 0.0
                for k, v in ref[label].items():
                    if k[0] == tool and k[2] == q:
                        # The analytical twin at the SAME point is exact for both tools; use the
                        # MANTRA analytical value as the common reference.
                        exact = ref["analytical"][("mantra",) + k[1:]]
                        worst_abs = max(worst_abs, abs(v - exact))
                        worst_rel = max(worst_rel, abs(v - exact) / max(1.0, abs(exact)))
                out["ode_solver_error"].append({"arm": label, "tool": tool, "quantity": q,
                                                "max_abs_vs_analytical": worst_abs, "max_rel_vs_analytical": worst_rel})
(root / "validation/ferx/reports/ferx_precision_sweeps.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())
print(json.dumps(out, indent=1)[:3500])
