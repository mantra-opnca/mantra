#!/usr/bin/env python3
"""Predeclared weak-direction probe gate (issue #47).

`python3 validation/scripts/weak_direction_probes_gate.py .` runs the 12-scenario design declared in
validation/weak_direction_probes/README.md *before this script was run*: per scenario it simulates a
dataset, fits it (`mantra fit`), runs `mantra geometry` twice at the fitted model (observed Laplace
Hessian with profile probes; expected FIM with the issue #48 curvature/geodesic request), runs
`mantra explore` for the nuisance-profiled LaplaceContinuous NLL along log IC50, and records every raw
number the gate needs in validation/weak_direction_probes/reports/gate.json. Verdicts, tables and
plots are produced from that JSON by weak_direction_probes_evidence.py. On-demand (`just
weak-direction-probes-gate`), not part of `just validation`.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weak_direction_probes_common as common  # noqa: E402
from weak_direction_probes_common import IC50S, N_SUBJECTS, OBS_TIMES, SCALES, SEED  # noqa: E402,F401

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = common.paths(ROOT)["dir"]
CURV = common.paths(ROOT)["curv"]
DELTA = 0.7
PROFILE_POINTS_PER_SIDE = 3
PROFILE_GRADIENT_TOLERANCE = 2e-2


def run(*args):
    common.mantra(ROOT, *args)


def template():
    return common.template()


def observed_request():
    r = json.loads((CURV / "fixtures/mm.curvature-request.json").read_text())
    r.pop("curvature")
    r["information_kind"] = "population_laplace_nll_observed_hessian"
    r["finite_difference_step"] = 1e-4
    r["weak_direction_count"] = 1
    r["profile_probes"] = {"points_per_side": PROFILE_POINTS_PER_SIDE,
                           "gradient_tolerance": PROFILE_GRADIENT_TOLERANCE}
    return r


def spectrum(g):
    eig = g["spectrum"]["eigenvalues"]
    lo, hi = min(eig), max(eig)
    return {"lambda_min": lo, "lambda_max": hi,
            "log10_condition": math.log10(hi / lo) if lo > 0 else None}


def weakest(probes, scaling):
    mine = [p for p in probes if p["scaling"] == scaling]
    return max(mine, key=lambda p: p["direction_index"]) if mine else None


def straight_asymmetry(probe):
    ch = {b["sign"]: b["objective_change"] for b in probe["branches"] if b.get("objective_change") is not None}
    if 1 in ch and -1 in ch and (abs(ch[1]) + abs(ch[-1])) > 0:
        return abs(ch[1] - ch[-1]) / (abs(ch[1]) + abs(ch[-1]))
    return None


def geodesic_departure(g):
    deps = []
    for p in (g.get("geodesic_probes") or {}).get("probes", []):
        for b in p.get("branches", []):
            if b.get("status") == "ok" and b.get("endpoint"):
                v = [t * b["achieved_affine_time"] for t in b["initial_tangent"]]
                line = [x0 + dv for x0, dv in zip(b["initial_coordinates"], v)]
                num = math.sqrt(sum((e - l) ** 2 for e, l in zip(b["endpoint"], line)))
                den = math.sqrt(sum(dv * dv for dv in v))
                deps.append(num / den if den else float("nan"))
    return max(deps) if deps else None


def scenario(tmp, s, ic50):
    tag = common.scenario_tag(s, ic50)
    model = common.scenario_model(ROOT, s, ic50)
    mpath, epath = common.anchor_events(ROOT, tmp, tag, model)

    fit = tmp / f"{tag}.fit.json"
    run("fit", mpath, epath, "--output", fit)
    fr = json.loads(fit.read_text())
    model["scientific_model"] = fr["model"]
    mpath.write_bytes(json.dumps(model).encode())
    summaries = fr["uncertainty"]["parameter_summaries"]
    ic50_summary = next(x for x in summaries if x["descriptor"]["parameter"] == "IC50")
    fit_info = {"converged": fr["converged"], "objective": fr["objective"],
                "uncertainty_status": fr["uncertainty"]["status"],
                "fitted_ic50": next(p["value"] for p in fr["model"]["parameters"] if p["id"] == "IC50"),
                "log_ic50_wald_variance": ic50_summary["coordinate"]["variance"]}

    # Observed-Hessian run: straight + profile probes (the curvature the Wald interval inverts).
    opath = tmp / f"{tag}.observed.request.json"
    opath.write_bytes(json.dumps(observed_request()).encode())
    og = tmp / f"{tag}.observed.json"
    run("geometry", mpath, epath, "--request", opath, "--output", og)
    obs_report = json.loads(og.read_text())
    straight_o = weakest(obs_report["weak_direction_probes"], "unit_information_distance")
    straight_o_fixed = weakest(obs_report["weak_direction_probes"], "fixed_chart_radius")
    profile_o = weakest(obs_report.get("profile_probes", []), "unit_information_distance")
    profile_o_fixed = weakest(obs_report.get("profile_probes", []), "fixed_chart_radius")

    # Expected-FIM run with the #48 curvature request: geodesics and the #48 baselines.
    eg = tmp / f"{tag}.expected.json"
    run("geometry", mpath, epath, "--request", CURV / "fixtures/mm.curvature-request.json", "--output", eg)
    exp_report = json.loads(eg.read_text())
    straight_e = weakest(exp_report["weak_direction_probes"], "fixed_chart_radius")

    # Outcome: the profile along log IC50 from `mantra explore`.
    req = {"schema_version": "mantra.surface-exploration-request/v1alpha1", "anchor": {"kind": "model"},
           "axes": [{"coordinate": "log_IC50", "range": {"kind": "chart_offset_from_anchor", "min": -DELTA, "max": DELTA}}],
           "nuisance_treatment": {"kind": "profiled", "profile": {"gradient_tolerance": PROFILE_GRADIENT_TOLERANCE}},
           "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
           "design": {"kind": "tensor_grid", "points_per_axis": 7},
           "summaries": []}
    rpath = tmp / f"{tag}.profile.request.json"
    rpath.write_bytes(json.dumps(req).encode())
    out = tmp / f"{tag}.profile.json"
    bundle = tmp / f"{tag}.bundle"
    run("explore", mpath, epath, rpath, "--bundle", bundle, "--overwrite", "--output", out)
    rep = json.loads(out.read_text())
    pts = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
    pts.sort(key=lambda p: p["axis_values"][0])
    mid = pts[len(pts) // 2]
    ends_ok = all(p["value"] is not None for p in (pts[0], mid, pts[-1]))
    d_minus = pts[0]["value"] - mid["value"] if ends_ok else None
    d_plus = pts[-1]["value"] - mid["value"] if ends_ok else None
    v = fit_info["log_ic50_wald_variance"]
    wald = DELTA ** 2 / (2 * v) if v and v > 0 else None
    outcome = None
    if ends_ok and wald and (d_plus + d_minus) > 0:
        outcome = abs(math.log((d_plus + d_minus) / (2 * wald)))

    def loadings(direction):
        if not direction:
            return None
        top = max(direction, key=lambda d: abs(d["value"]))
        ic50 = next((d["value"] for d in direction if d["parameter"] == "log_IC50"), None)
        return {"dominant": top["parameter"], "dominant_loading": top["value"], "log_ic50_loading": ic50}

    def qratio(probe):
        return ((probe or {}).get("quadratic_check") or {}).get("ratio")

    def ratio_dev(x):
        return None if x is None else abs(x - 1.0)

    return {
        "tag": tag, "residual_scale": s, "ic50": ic50, "fit": fit_info,
        "observed_status": obs_report["status"], "expected_status": exp_report["status"],
        "observed_diagnostics": [d["code"] for d in obs_report["diagnostics"]],
        "expected_diagnostics": [d["code"] for d in exp_report["diagnostics"]],
        "observed_spectrum": spectrum(obs_report), "expected_spectrum": spectrum(exp_report),
        "straight_ratio": qratio(straight_o),
        "straight_ratio_fixed": qratio(straight_o_fixed),
        "straight_capped": (straight_o or {}).get("capped"),
        "profile_ratio": (profile_o or {}).get("symmetric_mean_over_prediction"),
        "profile_ratio_fixed": (profile_o_fixed or {}).get("symmetric_mean_over_prediction"),
        "profile_status": (profile_o or {}).get("status"),
        "weakest_direction": loadings((profile_o or {}).get("unit_direction")),
        "profile_error": (profile_o or {}).get("error"),
        "profile_denominators": (profile_o or {}).get("denominators"),
        "profile_points": [{"t": p["t"], "status": p["status"], "change": p["change_from_profile_at_zero"],
                            "predicted": p["quadratic_prediction"]} for p in (profile_o or {}).get("points", [])],
        "geodesic_departure": geodesic_departure(exp_report),
        "geodesics_completed": (exp_report.get("geodesic_probes") or {}).get("completed_branches"),
        "geodesics_attempted": (exp_report.get("geodesic_probes") or {}).get("attempted_branches"),
        "straight_probe_asymmetry": straight_asymmetry(straight_e) if straight_e else None,
        "P_straight": ratio_dev(qratio(straight_o)),
        "P_profile": ratio_dev((profile_o or {}).get("symmetric_mean_over_prediction")),
        "wald_deficit": wald, "profile_d_minus": d_minus, "profile_d_plus": d_plus,
        "outcome": outcome,
        "outcome_profile_denominators": rep["denominators"],
        "outcome_profile_values": [p["value"] for p in pts],
    }


def main():
    rows = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for s in SCALES:
            for ic50 in IC50S:
                r = scenario(tmp, s, ic50)
                print(r["tag"], r["observed_status"], r["expected_status"], r["P_straight"], r["P_profile"],
                      r["geodesic_departure"], r["outcome"], flush=True)
                rows.append(r)
    out = {"design": {"anchor": "mle", "residual_scales": SCALES, "ic50_anchors": IC50S, "outcome_delta": DELTA,
                      "seed": SEED, "subjects": N_SUBJECTS, "observation_times": OBS_TIMES,
                      "profile_points_per_side": PROFILE_POINTS_PER_SIDE,
                      "gradient_tolerance": PROFILE_GRADIENT_TOLERANCE},
           "scenarios": rows}
    (DIR / "reports/gate.json").write_bytes(json.dumps(out, indent=1).encode())


if __name__ == "__main__":
    main()
