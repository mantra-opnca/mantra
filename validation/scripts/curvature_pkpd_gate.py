#!/usr/bin/env python3
"""PKPD strong-nonlinearity gate for curvature/geodesic diagnostics (issue #48).

`python3 validation/scripts/curvature_pkpd_gate.py .` runs the predeclared 9-scenario design in
validation/curvature_geometry/README.md (residual scale x IC50 anchor): per scenario it simulates a
dataset, runs `mantra geometry` with the curvature request, runs `mantra explore` for the
nuisance-profiled LaplaceContinuous NLL along log IC50, and writes
validation/curvature_geometry/reports/pkpd_gate.json (`mle` mode: pkpd_gate_mle.json). The report
records the run's wall time (`wall_seconds`) and is stamped with the revision it ran at
(`evidence_provenance.py`). On-demand (`just curvature-pkpd-gate`), not part of `just validation`.
The plots and the gate verdict are produced from that JSON by
validation/scripts/curvature_geometry_evidence.py; the cost the README states is rendered from the
recorded wall times by render_curvature_geometry.py.
"""
import copy
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BIN = ROOT / "target/release/mantra"
DIR = ROOT / "validation/curvature_geometry"
MODEL = json.loads((DIR / "fixtures/pkpd_irm.model.json").read_text())
MODE = sys.argv[2] if len(sys.argv) > 2 else "data"  # "data" (v1, truth anchor) or "mle" (v2)
assert MODE in ("data", "mle")
SCALES = [1.0, 3.0, 10.0]
IC50S = [10.0, 100.0, 1000.0] if MODE == "data" else [10.0, 30.0, 100.0, 300.0]
DELTA = 0.7
SEED = 7
OBS_TIMES = [0.5, 1, 2, 4, 8, 12, 24]
N_SUBJECTS = 6


def run(*args):
    subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


def template():
    recs, row = [], 0
    for s in range(1, N_SUBJECTS + 1):
        recs.append(dict(subject=f"s{s}", time=0.0, order=0, source_row=row, kind="dose",
                         administration="iv", amount=100.0 * (0.5 + 0.4 * s)))
        row += 1
        for t in OBS_TIMES:
            for ep in ("CONC", "RESP"):
                recs.append(dict(subject=f"s{s}", time=float(t), order=None, source_row=row,
                                 kind="observation", endpoint=ep, value=1.0))
                row += 1
    return dict(schema_version="mantra.events/v1alpha5",
                units={"time": "h", "amount": "mg", "concentration": "mg/L"}, records=recs)


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = rank(x), rank(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return num / den if den else float("nan")


def scenario(tmp, s, ic50):
    tag = f"s{s:g}_ic{ic50:g}"
    model = copy.deepcopy(MODEL)
    for p in model["scientific_model"]["parameters"]:
        if p["id"] == "IC50":
            p["value"] = ic50
        if p["id"].startswith("SIGMA_"):
            p["value"] *= s
    mpath = tmp / f"{tag}.model.json"
    mpath.write_bytes(json.dumps(model).encode())
    tpath = tmp / "template.json"
    tpath.write_bytes(json.dumps(template()).encode())
    sim = tmp / f"{tag}.sim.json"
    run("simulate", mpath, tpath, "--seed", SEED, "--with-variability", "--output", sim)
    obs = {(r["subject"], r["time"], r["endpoint"]): r["simulated_observation"]
           for r in json.loads(sim.read_text())["records"]}
    ev = template()
    for r in ev["records"]:
        if r["kind"] == "observation":
            r["value"] = obs[(r["subject"], r["time"], r["endpoint"])]
    epath = tmp / f"{tag}.events.json"
    epath.write_bytes(json.dumps(ev).encode())

    fit_info = None
    if MODE == "mle":
        fit = tmp / f"{tag}.fit.json"
        run("fit", mpath, epath, "--output", fit)
        fr = json.loads(fit.read_text())
        model["scientific_model"] = fr["model"]
        mpath.write_bytes(json.dumps(model).encode())
        fit_info = {"converged": fr["converged"], "objective": fr["objective"], "iterations": len(fr["iterations"]),
                    "fitted_ic50": next(p["value"] for p in fr["model"]["parameters"] if p["id"] == "IC50")}

    geom = tmp / f"{tag}.geometry.json"
    run("geometry", mpath, epath, "--request", DIR / "fixtures/mm.curvature-request.json", "--output", geom)
    g = json.loads(geom.read_text())
    c = g.get("curvature") or {}
    eig = g["spectrum"]["eigenvalues"]
    sect = [e["value"] for e in c.get("sectional", []) if e.get("value") is not None]
    weak = [w for w in g.get("weak_direction_probes", []) if w["scaling"] == "fixed_chart_radius"]
    weak = max(weak, key=lambda w: w["direction_index"]) if weak else None
    straight = None
    if weak:
        ch = {b["sign"]: b["objective_change"] for b in weak["branches"] if b.get("objective_change") is not None}
        if 1 in ch and -1 in ch and (abs(ch[1]) + abs(ch[-1])) > 0:
            straight = abs(ch[1] - ch[-1]) / (abs(ch[1]) + abs(ch[-1]))
    departure = None
    gp = g.get("geodesic_probes") or {}
    deps = []
    for p in gp.get("probes", []):
        for b in p.get("branches", []):
            if b.get("status") == "ok" and b.get("endpoint"):
                v = [t * b["achieved_affine_time"] for t in b["initial_tangent"]]
                line = [x0 + dv for x0, dv in zip(b["initial_coordinates"], v)]
                num = math.sqrt(sum((e - l) ** 2 for e, l in zip(b["endpoint"], line)))
                den = math.sqrt(sum(dv * dv for dv in v))
                deps.append(num / den if den else float("nan"))
    if deps:
        departure = max(deps)

    req = {"schema_version": "mantra.surface-exploration-request/v1alpha1", "anchor": {"kind": "model"},
           "axes": [{"coordinate": "log_IC50", "range": {"kind": "chart_offset_from_anchor", "min": -DELTA, "max": DELTA}}],
           "nuisance_treatment": {"kind": "profiled", "profile": {"gradient_tolerance": 2e-2}},
           "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
           "design": {"kind": "tensor_grid", "points_per_axis": 7},
           "summaries": [{"kind": "profile_confidence_set", "evaluand": "population_nll", "level": 0.95}]}
    rpath = tmp / f"{tag}.profile.request.json"
    rpath.write_bytes(json.dumps(req).encode())
    out = tmp / f"{tag}.profile.json"
    bundle = tmp / f"{tag}.bundle"
    run("explore", mpath, epath, rpath, "--bundle", bundle, "--overwrite", "--output", out)
    rep = json.loads(out.read_text())
    pts = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
    pts.sort(key=lambda p: p["axis_values"][0])
    vals = [p["value"] for p in pts]
    mid = vals[len(vals) // 2]
    dm, dp = vals[0] - mid, vals[-1] - mid
    asym = abs(dp - dm) / (dp + dm) if (dp + dm) > 0 else None
    return {
        "tag": tag, "residual_scale": s, "ic50": ic50, "fit": fit_info,
        "geometry_status": g["status"], "curvature_status": c.get("status"),
        "scalar_curvature": c.get("scalar_curvature"), "refined_scalar_curvature": c.get("refined_scalar_curvature"),
        "scalar_stable": c.get("scalar_stable"),
        "max_abs_sectional": max((abs(v) for v in sect), default=None), "sectional": sect,
        "lambda_min": min(eig), "lambda_max": max(eig),
        "log10_condition": math.log10(max(eig) / min(eig)) if min(eig) > 0 else None,
        "straight_probe_asymmetry": straight, "geodesic_departure": departure,
        "geodesics_completed": gp.get("completed_branches"), "geodesics_attempted": gp.get("attempted_branches"),
        "profile_axis_offsets": [p["axis_values"][0] - pts[len(pts) // 2]["axis_values"][0] for p in pts],
        "profile_values": vals, "profile_delta_minus": dm, "profile_delta_plus": dp,
        "profile_asymmetry": asym,
        "profile_denominators": rep["denominators"],
        "profile_crossings": [rep["summaries"][0].get("lower_crossing"), rep["summaries"][0].get("upper_crossing")],
    }


def main():
    rows = []
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for s in SCALES:
            for ic50 in IC50S:
                r = scenario(tmp, s, ic50)
                print(r["tag"], r["geometry_status"], r["scalar_curvature"], r["profile_asymmetry"], flush=True)
                rows.append(r)
    out = {"design": {"anchor": MODE, "residual_scales": SCALES, "ic50_anchors": IC50S, "profile_delta": DELTA, "seed": SEED,
                      "subjects": N_SUBJECTS, "observation_times": OBS_TIMES, "gradient_tolerance": 2e-2},
           "wall_seconds": time.monotonic() - started,
           "scenarios": rows}
    evidence_provenance.stamp(out, ROOT)
    (DIR / ("reports/pkpd_gate.json" if MODE == "data" else "reports/pkpd_gate_mle.json")).write_bytes(json.dumps(out, indent=1).encode())


if __name__ == "__main__":
    main()
