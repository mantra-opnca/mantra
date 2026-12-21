#!/usr/bin/env python3
"""Model reduction by manifold boundaries against independent references (issue #445).

`mantra reduce trace` and `mantra reduce limit` (`docs/model-reduction.md`) on three models whose
fixtures are under `validation/model_reduction/fixtures/`:

1. A sum of two exponentials, `y = (A1 exp(-K1 t) + A2 exp(-K2 t)) / V`, with a slow second phase.
   Its scaled predictions, Jacobian and Hessians are closed forms here. The reference geodesic is
   the Levi-Civita one: Christoffel symbols from the analytic derivatives of the metric `J'J`,
   integrated by scipy's DOP853. MANTRA integrates the embedded form through an SVD with exact
   dual derivatives and its own Dormand-Prince pair, so the two share no step. The vanishing
   rate `K2 -> 0` is applied as a rewrite and its child calibrated again by scipy's least squares.
   Two comparators stand beside the geodesic: the straight weak direction `c0 + tau v0` and a
   profile of the prediction-matching cost along `log K2` (Maiwald et al. 2016), both computed
   here and reported, never gated.
2. A PK/PD model with an Emax effect. The limit `EMAX, EC50 -> inf` with `EMAX / EC50` finite is
   a supplied linear child; it is accepted on a lower dose and rejected on a high one, where the
   effect saturates.
3. A reaction network with a fast equilibrium `A <-> B` and a slow `B -> C`. The limit `KF, KR ->
   inf` with `KF / KR` finite is a supplied lumped child; it is accepted on a later dosing
   experiment and rejected on a protected reading of `B` taken before the equilibrium is reached.
   The parent is solved here by scipy's Radau, the child in closed form.

Then: each boundary again under tighter tolerances and from nearby anchors (the same outcome and
the same weakest direction), and the trace and the limit report at 1, 2 and 8 threads (the same
bytes).

Criteria, stated before the first run (`CRITERIA`).

    model_reduction.py [ROOT]            run the study and write the report and figures
    model_reduction.py [ROOT] --check    check the README against the report only
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/model_reduction")
FIXTURES = LAYER / "fixtures"
REPORT = LAYER / "reports" / "model_reduction.json"
ASSETS = LAYER / "assets"
FLAGS = ["--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-12"]
TIGHT_FLAGS = ["--generic-ode-rtol", "1e-12", "--generic-ode-atol", "1e-14"]
CRITERIA = {
    # The anchor's singular values, relative to the largest, and its weakest direction.
    "anchor_singular_values": 1e-8,
    "weakest_direction_cosine": 1 - 1e-9,
    # MANTRA's singular values at each of its path points against the closed-form Jacobian there,
    # relative to the largest.
    "path_singular_values": 1e-6,
    # The coordinates against the Levi-Civita path, where the reference metric's condition number
    # is at most `reference_condition` (beyond it the Christoffel form loses the digits the
    # embedded form keeps).
    "geodesic_coordinates": 1e-5,
    "reference_condition": 1e8,
    # The boundary's decline confirmed by the closed-form Jacobian at MANTRA's boundary point.
    "boundary_decline_slack": 1.01,
    # Each calibrated child parameter against scipy's least squares, relative.
    "calibration_relative": 1e-4,
    # The validation rows' parent and child predictions against the references, relative.
    "predictions_relative": 1e-6,
    # A boundary traced again (tighter, or from a nearby anchor): its weakest direction's cosine.
    "stability_cosine": 0.99,
}


def run(mantra, *args):
    completed = subprocess.run([mantra, *map(str, args)], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(map(str, args[:2]))} failed: {completed.stderr}")
    return completed.stderr


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace(mantra, tmp, model, protocol, request, name, flags=FLAGS, threads=None):
    out = tmp / f"{name}.trace.json"
    extra = ["--threads", threads] if threads else []
    run(mantra, "reduce", "trace", *flags, *extra, model, protocol, request, "--output", out)
    return out


def limit(mantra, tmp, model, protocol, request, trace_path, declaration, name, supplied=None,
          threads=None):
    declaration = dict(declaration, trace_sha256=sha256(trace_path))
    path = tmp / f"{name}.limit.json"
    path.write_bytes(json.dumps(declaration).encode())
    out = tmp / f"{name}.report.json"
    child = tmp / f"{name}.child.json"
    extra = ["--reduced-package", supplied] if supplied else []
    extra += ["--threads", threads] if threads else []
    run(mantra, "reduce", "limit", *FLAGS, *extra, model, protocol, request, trace_path, path,
        "--child", child, "--output", out)
    return out, child


def branch(trace_doc, sign):
    return next(b for b in trace_doc["branches"] if b["sign"] == sign)


def estimates(report):
    return {e["name"]: e["value"] for e in report["calibration"]["estimates"]}


def verdict(row, gates):
    if row.get("full") is None or row.get("child") is None:
        return "failed" if row["protected"] else "unavailable"
    error = abs(row["child"] - row["full"])
    ok = error <= row["tolerance"] and error / row["scale"] <= gates["max_scaled_error"]
    return "passed" if ok else "failed"


def oriented(direction):
    direction = np.asarray(direction, dtype=float)
    return direction if direction[np.argmax(np.abs(direction))] > 0 else -direction


# ---------------------------------------------------------------------------------------------
# 1. The sum of exponentials, in closed form.

SUMEXP_TIMES = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
SUMEXP_SCALE = 0.01
SUMEXP_V = 1.0


def sumexp_terms(c, times=SUMEXP_TIMES):
    """Each phase's `a exp(-k t)` and its chart indices, at log coordinates `c`."""
    a1, k1, a2, k2 = np.exp(c)
    return [(a1 * np.exp(-k1 * times), k1, 0, 1), (a2 * np.exp(-k2 * times), k2, 2, 3)]


def sumexp_r(c, times=SUMEXP_TIMES):
    return sum(f for f, *_ in sumexp_terms(c, times)) / SUMEXP_V / SUMEXP_SCALE


def sumexp_jacobian(c):
    J = np.zeros((len(SUMEXP_TIMES), 4))
    for f, k, ia, ik in sumexp_terms(c):
        J[:, ia] = f
        J[:, ik] = -k * SUMEXP_TIMES * f
    return J / SUMEXP_V / SUMEXP_SCALE


def sumexp_hessians(c):
    """`H[m]`, the Hessian of residual `m` in the log chart."""
    H = np.zeros((len(SUMEXP_TIMES), 4, 4))
    t = SUMEXP_TIMES
    for f, k, ia, ik in sumexp_terms(c):
        H[:, ia, ia] = f
        H[:, ia, ik] = H[:, ik, ia] = -k * t * f
        H[:, ik, ik] = (k * k * t * t - k * t) * f
    return H / SUMEXP_V / SUMEXP_SCALE


def levi_civita_acceleration(c, v):
    """`-Gamma^k_ij v^i v^j` from the analytic metric and its derivatives."""
    J, H = sumexp_jacobian(c), sumexp_hessians(c)
    g = J.T @ J
    # dg[l, i, j] = d g_ij / d c_l
    dg = np.einsum("mil,mj->lij", H, J) + np.einsum("mi,mjl->lij", J, H)
    # Gamma_kij (lowered) = 1/2 (d_i g_jk + d_j g_ik - d_k g_ij)
    lowered = 0.5 * (np.einsum("ijk->kij", dg) + np.einsum("jik->kij", dg) - dg)
    return -np.linalg.solve(g, np.einsum("kij,i,j->k", lowered, v, v)), np.linalg.cond(g)


def sumexp_geodesic(c0, v0, times):
    def rhs(_, y):
        return np.concatenate([y[4:], levi_civita_acceleration(y[:4], y[4:])[0]])

    solution = solve_ivp(rhs, (0.0, times[-1]), np.concatenate([c0, v0]), method="DOP853",
                         rtol=1e-12, atol=1e-12, t_eval=times)
    return solution.y[:4].T, solution.status


def sumexp_section(mantra, tmp, gates):
    model = FIXTURES / "sum_of_exponentials.model.json"
    protocol = FIXTURES / "sum_of_exponentials.protocol.json"
    request = FIXTURES / "sum_of_exponentials.request.json"
    started = time.perf_counter()
    path = trace(mantra, tmp, model, protocol, request, "sumexp")
    seconds = time.perf_counter() - started
    doc = read(path)
    labels = [c["parameter"] for c in doc["chart"]]
    assert labels == ["A1", "K1", "A2", "K2"], labels
    c0 = np.array([c["anchor_coordinate"] for c in doc["chart"]])
    _, s, wt = np.linalg.svd(sumexp_jacobian(c0))
    weakest = oriented(wt[-1])
    anchor = {
        "singular_values": doc["anchor"]["singular_values"],
        "reference": s.tolist(),
        "relative": float(np.max(np.abs(np.array(doc["anchor"]["singular_values"]) - s)) / s[0]),
        "weakest_cosine": float(abs(np.dot(weakest, doc["anchor"]["weakest_direction"]))),
    }
    branches = {}
    for b in doc["branches"]:
        sign = 1.0 if b["sign"] == "plus" else -1.0
        v0 = sign * weakest / s[-1]
        points = b["points"]
        times = np.array([p["time"] for p in points])
        mantra_coordinates = np.array([p["coordinates"] for p in points])
        # The singular values at MANTRA's own points, from the closed form.
        path_error = 0.0
        conditions = []
        for p in points:
            reference = np.linalg.svd(sumexp_jacobian(np.array(p["coordinates"])), compute_uv=False)
            path_error = max(path_error, float(np.max(np.abs(np.array(p["singular_values"]) - reference)) / reference[0]))
            conditions.append(float((reference[0] / reference[-1]) ** 2))
        compared = [i for i, k in enumerate(conditions) if k <= CRITERIA["reference_condition"]]
        last = compared[-1] if compared else 0
        reference_coordinates, status = sumexp_geodesic(c0, v0, times[: last + 1])
        coordinate_error = float(np.max(np.abs(reference_coordinates - mantra_coordinates[: last + 1])))
        # The straight weak direction to the same affine time.
        tau = np.linspace(0.0, times[-1], 200)
        r0 = sumexp_r(c0)
        straight = []
        for t in tau:
            c = c0 + t * v0
            sv = np.linalg.svd(sumexp_jacobian(c), compute_uv=False)
            straight.append({"time": float(t), "decline": float(sv[-1] / s[-1]),
                             "displacement": float(np.linalg.norm(sumexp_r(c) - r0))})
        entry = {
            "outcome": b["outcome"],
            "length": b["length"],
            "accepted_steps": b["accepted_steps"],
            "max_speed_drift": b["max_speed_drift"],
            "points": len(points),
            "path_singular_values": path_error,
            "compared_points": last + 1,
            "reference_status": int(status),
            "geodesic_coordinates": coordinate_error,
            "geodesic": [{"time": p["time"], "decline": p["singular_values"][-1] / s[-1],
                          "displacement": p["displacement"], "coordinates": p["coordinates"]}
                         for p in points],
            "straight": straight,
        }
        if b.get("boundary"):
            end = np.array(points[-1]["coordinates"])
            sv = np.linalg.svd(sumexp_jacobian(end), compute_uv=False)
            entry["boundary"] = {
                "time": b["boundary"]["time"],
                "reference_decline": float(sv[-1] / s[-1]),
                "values": {l["label"]: l["value"] for l in b["boundary"]["loads"]},
                "loads": {l["label"]: l["velocity_load"] for l in b["boundary"]["loads"]},
            }
        branches[b["sign"]] = entry

    # The rewrite K2 = 0 on the branch along which K2 falls.
    falling = next(sign for sign, b in branches.items() if b["geodesic"][-1]["coordinates"][3] < c0[3])
    declaration = {
        "schema_version": "mantra.reduction-limit/v1alpha1", "branch": falling,
        "description": "K2 -> 0 with A2 finite: the slow phase is flat over the window",
        "assumptions": ["K2 t << 1 at every protected time"],
        "limit": {"kind": "rewrite", "substitutions": [{"parameter": "K2", "value": 0.0}]},
        "approach": {"parameters": [{"parameter": "K2", "direction": "vanishing"}],
                     "factors": [10.0, 100.0, 1000.0]},
    }
    report_path, child_path = limit(mantra, tmp, model, protocol, request, path, declaration, "sumexp")
    report = read(report_path)
    got = estimates(report)
    r0 = sumexp_r(c0)

    def child_r(x, times=SUMEXP_TIMES):
        a1, k1, a2 = np.exp(x)
        return (a1 * np.exp(-k1 * times) + a2) / SUMEXP_V / SUMEXP_SCALE

    start = np.log([got_start["value"] for got_start in report["candidate"]["starts"]])
    fit = least_squares(lambda x: child_r(x) - r0, start, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    ref = dict(zip(["A1", "K1", "A2"], np.exp(fit.x)))
    calibration = max(abs(got[k] - ref[k]) / abs(ref[k]) for k in ref)
    rows, prediction_error, verdicts_equal = [], 0.0, True
    x = np.log([got[k] for k in ["A1", "K1", "A2"]])
    for row in report["validation"]["rows"]:
        t = np.array([row["time"]])
        full = float(sumexp_r(c0, t)[0] * SUMEXP_SCALE)
        child = float(child_r(x, t)[0] * SUMEXP_SCALE)
        prediction_error = max(prediction_error, abs(row["full"] - full) / abs(full),
                               abs(row["child"] - child) / abs(child))
        verdicts_equal &= verdict(row, gates["sumexp"]) == row["status"]
        rows.append({k: row[k] for k in ["experiment", "endpoint", "time", "tolerance", "full", "child", "status"]})

    # The profile comparator along log K2, the others matched to the anchor's predictions.
    k2_end = branches[falling]["boundary"]["values"]["log_K2"] if "boundary" in branches[falling] else 1e-5
    profile = []
    x = c0[:3].copy()
    for lk2 in np.linspace(c0[3], np.log(k2_end), 25):
        res = least_squares(lambda y: sumexp_r(np.append(y, lk2)) - r0, x, xtol=1e-14, ftol=1e-14)
        x = res.x
        profile.append({"log_K2": float(lk2), "cost": float(0.5 * np.sum(res.fun ** 2))})
    return {
        "seconds": round(seconds, 2),
        "anchor": anchor,
        "branches": branches,
        "profile_end_cost": profile[-1]["cost"],
        "limit": {
            "branch": falling,
            "status": report["qualification"]["status"],
            "reasons": report["qualification"]["reasons"],
            "approach": report["approach"],
            "estimates": got,
            "reference_estimates": ref,
            "calibration_relative": float(calibration),
            "prediction_matching_cost": report["calibration"]["prediction_matching_cost"],
            "rows": rows,
            "predictions_relative": float(prediction_error),
            "verdicts_equal": bool(verdicts_equal),
            "child_written": child_path.exists(),
        },
        "profile": profile,
    }


# ---------------------------------------------------------------------------------------------
# 2. PK/PD, in closed form.

PKPD_TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]


def pkpd_conc(cl, v, dose, t):
    return dose / v * np.exp(-cl / v * np.asarray(t))


def pkpd_parent(p, dose, endpoint, t):
    c = pkpd_conc(p["CL"], p["V"], dose, t)
    if endpoint == "CONC":
        return c
    return p["E0"] + p["EMAX"] * c / (p["EC50"] + c)


def pkpd_child(p, dose, endpoint, t):
    c = pkpd_conc(p["CL"], p["V"], dose, t)
    return c if endpoint == "CONC" else p["E0"] + p["S"] * c


PKPD_PARENT = {"CL": 1.0, "V": 10.0, "E0": 1.0, "EMAX": 2.0, "EC50": 20.0}
PKPD_DOSES = {"design": 10.0, "low_dose": 5.0, "high_dose": 400.0}
PKPD_LIMIT = {
    "schema_version": "mantra.reduction-limit/v1alpha1", "branch": "plus",
    "description": "EMAX and EC50 diverge together with EMAX/EC50 finite: a linear effect",
    "assumptions": ["C << EC50 at every protected time"],
    "limit": {"kind": "supplied",
              "map": [{"parameter": "S", "coefficient": 1.0, "powers": {"EMAX": 1.0, "EC50": -1.0}}],
              "objects": [{"kind": "endpoint", "parent": "EFFECT", "child": "EFFECT", "note": "E0 + S C"}]},
    "approach": {"parameters": [{"parameter": "EMAX", "direction": "diverging"},
                                {"parameter": "EC50", "direction": "diverging"}],
                 "factors": [10.0, 100.0, 1000.0]},
}

# ---------------------------------------------------------------------------------------------
# 3. The fast equilibrium: the parent by Radau, the lumped child in closed form.

NET_PARENT = {"KF": 50.0, "KR": 25.0, "KC": 0.2, "V": 2.0}
NET_TIMES = [1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
NET_DOSES = {"design": [(0.0, 10.0)], "second_dose": [(0.0, 4.0), (12.0, 6.0)], "early": [(0.0, 10.0)]}
NET_LIMIT = {
    "schema_version": "mantra.reduction-limit/v1alpha1", "branch": "plus",
    "description": "KF and KR diverge with KF/KR finite: A and B lump into one total",
    "assumptions": ["1/(KF+KR) is short against every protected time"],
    "limit": {"kind": "supplied",
              "map": [{"parameter": "K", "coefficient": 1.0, "powers": {"KF": 1.0, "KR": -1.0}}],
              "objects": [{"kind": "state", "parent": "A", "child": "T", "note": "lumped A + B"},
                          {"kind": "state", "parent": "B", "child": "T", "note": "B = K/(1+K) T"},
                          {"kind": "state", "parent": "C", "child": "C"},
                          {"kind": "reaction", "parent": "binding", "note": "at equilibrium"},
                          {"kind": "reaction", "parent": "conversion", "note": "KC K/(1+K) T"}]},
    "approach": {"parameters": [{"parameter": "KF", "direction": "diverging"},
                                {"parameter": "KR", "direction": "diverging"}],
                 "factors": [10.0, 100.0, 1000.0]},
}


def net_parent(p, doses, endpoint, times):
    times = np.atleast_1d(np.asarray(times, dtype=float))

    def rhs(_, x):
        a, b, _c = x
        return [p["KR"] * b - p["KF"] * a, p["KF"] * a - p["KR"] * b - p["KC"] * b, p["KC"] * b]

    out = np.empty_like(times)
    edges = [d[0] for d in doses] + [np.inf]
    state = np.zeros(3)
    for i, (t_dose, amount) in enumerate(doses):
        state = state.copy()
        state[0] += amount
        inside = [j for j, t in enumerate(times) if t_dose < t <= edges[i + 1]]
        stop = edges[i + 1] if np.isfinite(edges[i + 1]) else max([times[j] for j in inside] + [t_dose])
        if stop > t_dose:
            solution = solve_ivp(rhs, (t_dose, stop), state, method="Radau", rtol=1e-12, atol=1e-14,
                                 dense_output=True)
            for j in inside:
                x = solution.sol(times[j])
                out[j] = (x[1] if endpoint == "B_CONC" else x[2]) / p["V"]
            state = solution.y[:, -1]
    return out


def net_child(p, doses, endpoint, times):
    times = np.atleast_1d(np.asarray(times, dtype=float))
    f = p["K"] / (1.0 + p["K"])
    rate = p["KC"] * f
    total = np.zeros_like(times)
    converted = np.zeros_like(times)
    for t_dose, amount in doses:
        dt = np.clip(times - t_dose, 0.0, None)
        on = times > t_dose
        total += np.where(on, amount * np.exp(-rate * dt), 0.0)
        converted += np.where(on, amount * (1.0 - np.exp(-rate * dt)), 0.0)
    return (f * total if endpoint == "B_CONC" else converted) / p["V"]


def context_section(mantra, tmp, gates, name, model, child_model, protocol, request, declaration,
                    parent_fn, child_fn, parent_values, doses, design_times, free, held):
    """One supplied limit in one validation context, checked against the references."""
    path = trace(mantra, tmp, model, protocol, request, name)
    doc = read(path)
    plus = branch(doc, "plus")
    report_path, child_path = limit(mantra, tmp, model, protocol, request, path, declaration, name,
                                    supplied=child_model)
    report = read(report_path)
    got = estimates(report)
    endpoints = sorted({q["endpoint"] for q in read(request)["qois"]})
    scale = read(request)["qois"][0]["scale"]

    def residuals(x):
        p = dict(zip(free, np.exp(x)), **held)
        out = []
        for endpoint in endpoints:
            out.append((child_fn(p, doses["design"], endpoint, design_times)
                        - parent_fn(parent_values, doses["design"], endpoint, design_times)) / scale)
        return np.concatenate(out)

    starts = {s["name"]: s["value"] for s in report["candidate"]["starts"]}
    fit = least_squares(residuals, np.log([starts[k] for k in free]), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    ref = dict(zip(free, np.exp(fit.x)))
    calibration = max(abs(got[k] - ref[k]) / abs(ref[k]) for k in free)
    child_values = dict({k: got[k] for k in free}, **held)
    rows, prediction_error, verdicts_equal = [], 0.0, True
    for row in report["validation"]["rows"]:
        experiment = row["experiment"]
        full = float(parent_fn(parent_values, doses[experiment], row["endpoint"], [row["time"]])[0])
        child = float(child_fn(child_values, doses[experiment], row["endpoint"], [row["time"]])[0])
        prediction_error = max(prediction_error, abs(row["full"] - full) / abs(full),
                               abs(row["child"] - child) / abs(child))
        verdicts_equal &= verdict(row, gates) == row["status"]
        rows.append({k: row[k] for k in ["experiment", "endpoint", "time", "tolerance", "full", "child", "status"]})
    return {
        "trace": {"outcome": plus["outcome"], "length": plus["length"],
                  "max_speed_drift": plus["max_speed_drift"],
                  "loads": {l["label"]: l["velocity_load"] for l in plus["boundary"]["loads"]}
                  if plus.get("boundary") else None,
                  "other_branch": branch(doc, "minus")["outcome"]},
        "candidate": {"valid": report["candidate"]["valid"], "parent": report["candidate"]["parent"],
                      "child": report["candidate"]["child"]},
        "approach": report["approach"],
        "status": report["qualification"]["status"],
        "reasons": report["qualification"]["reasons"],
        "estimates": got,
        "reference_estimates": ref,
        "calibration_relative": float(calibration),
        "design_max_scaled_error": report["calibration"]["design_max_scaled_error"],
        "rows": rows,
        "predictions_relative": float(prediction_error),
        "verdicts_equal": bool(verdicts_equal),
        "child_written": child_path.exists(),
        "child_values": child_values,
    }


# ---------------------------------------------------------------------------------------------
# Stability and threads.


def weakest_at_boundary(doc, sign):
    b = branch(doc, sign)
    if not b.get("boundary"):
        return b["outcome"], None
    return b["outcome"], np.array([l["weakest_load"] for l in b["boundary"]["loads"]])


def tightened(request_path, tmp, name):
    request = read(request_path)
    for key in ["relative_tolerance", "absolute_tolerance", "min_step"]:
        request["trace"][key] /= 10.0
    path = tmp / f"{name}.tight.request.json"
    path.write_bytes(json.dumps(request).encode())
    return path


def nudged(model_path, tmp, name, factor):
    package = read(model_path)
    for p in package["scientific_model"]["parameters"]:
        if p["role"] == "structural" and p["id"] != "V":
            p["value"] *= factor
    path = tmp / f"{name}.{factor:g}.model.json"
    path.write_bytes(json.dumps(package).encode())
    return path


def stability(mantra, tmp, name, model, protocol, request, sign):
    base_outcome, base = weakest_at_boundary(read(trace(mantra, tmp, model, protocol, request, name)), sign)
    rows = []
    variants = [("tighter tolerances", model, tightened(request, tmp, name), TIGHT_FLAGS)]
    for factor in [0.95, 1.05]:
        variants.append((f"anchor x{factor:g}", nudged(model, tmp, name, factor), request, FLAGS))
    for label, m, r, flags in variants:
        outcome, direction = weakest_at_boundary(read(trace(mantra, tmp, m, protocol, r, f"{name}-{label[:6]}", flags)), sign)
        cosine = float(abs(np.dot(direction, base))) if direction is not None and base is not None else None
        rows.append({"variant": label, "outcome": outcome, "baseline_outcome": base_outcome, "cosine": cosine})
    return rows


def thread_invariance(mantra, tmp):
    model = FIXTURES / "fast_equilibrium.model.json"
    protocol = FIXTURES / "fast_equilibrium.protocol.json"
    request = FIXTURES / "fast_equilibrium_late.request.json"
    traces, reports = [], []
    for threads in [1, 2, 8]:
        path = trace(mantra, tmp, model, protocol, request, f"threads{threads}", threads=threads)
        traces.append(path.read_bytes())
        report_path, _ = limit(mantra, tmp, model, protocol, request, path, NET_LIMIT, f"threads{threads}",
                               supplied=FIXTURES / "fast_equilibrium_lumped.model.json", threads=threads)
        reports.append(report_path.read_bytes())
    return {"threads": [1, 2, 8], "traces_identical": all(t == traces[0] for t in traces),
            "reports_identical": all(r == reports[0] for r in reports)}


def run_study(root_dir, mantra):
    gates = {
        "sumexp": read(root_dir / FIXTURES / "sum_of_exponentials.request.json")["gates"],
        "pkpd": read(root_dir / FIXTURES / "pkpd_low_dose.request.json")["gates"],
        "net": read(root_dir / FIXTURES / "fast_equilibrium_late.request.json")["gates"],
    }
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        f = root_dir / FIXTURES
        sumexp = sumexp_section(mantra, tmp, gates)
        pkpd = {
            context: context_section(
                mantra, tmp, gates["pkpd"], f"pkpd-{context}", f / "pkpd_emax.model.json",
                f / "pkpd_linear.model.json", f / "pkpd.protocol.json", f / f"pkpd_{context}.request.json",
                PKPD_LIMIT, pkpd_parent, pkpd_child, PKPD_PARENT, PKPD_DOSES, PKPD_TIMES,
                ["CL", "V", "E0", "S"], {})
            for context in ["low_dose", "high_dose"]
        }
        net = {
            context: context_section(
                mantra, tmp, gates["net"], f"net-{context}", f / "fast_equilibrium.model.json",
                f / "fast_equilibrium_lumped.model.json", f / "fast_equilibrium.protocol.json",
                f / f"fast_equilibrium_{context}.request.json", NET_LIMIT,
                lambda p, d, e, t: net_parent(p, d, e, t), net_child, NET_PARENT,
                {k: v for k, v in NET_DOSES.items()}, NET_TIMES, ["K", "KC"], {"V": 2.0})
            for context in ["late", "early"]
        }
        stable = {
            "sum_of_exponentials": stability(mantra, tmp, "sumexp-stab", f / "sum_of_exponentials.model.json",
                                             f / "sum_of_exponentials.protocol.json",
                                             f / "sum_of_exponentials.request.json", sumexp["limit"]["branch"]),
            "fast_equilibrium": stability(mantra, tmp, "net-stab", f / "fast_equilibrium.model.json",
                                          f / "fast_equilibrium.protocol.json",
                                          f / "fast_equilibrium_late.request.json", "plus"),
        }
        threads = thread_invariance(mantra, tmp)
    report = {
        "schema": "mantra.validation.model-reduction/v1",
        "flags": FLAGS,
        "criteria": CRITERIA,
        "seconds": round(time.perf_counter() - started, 1),
        "sum_of_exponentials": sumexp,
        "pkpd": pkpd,
        "fast_equilibrium": net,
        "stability": stable,
        "thread_invariance": threads,
    }
    report["holds"] = verdicts(report)
    stamp(report, root_dir)
    (root_dir / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root_dir / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figures(root_dir, report)


def verdicts(report):
    c = report["criteria"]
    s = report["sum_of_exponentials"]
    out = {
        "anchor_singular_values": s["anchor"]["relative"] <= c["anchor_singular_values"],
        "anchor_weakest_direction": s["anchor"]["weakest_cosine"] >= c["weakest_direction_cosine"],
    }
    for sign, b in s["branches"].items():
        out[f"sumexp_{sign}_path_singular_values"] = b["path_singular_values"] <= c["path_singular_values"]
        out[f"sumexp_{sign}_geodesic"] = b["geodesic_coordinates"] <= c["geodesic_coordinates"]
        if "boundary" in b:
            decline = report["sum_of_exponentials"]["branches"][sign]["boundary"]["reference_decline"]
            out[f"sumexp_{sign}_boundary_confirmed"] = decline <= 1e-3 * c["boundary_decline_slack"]
    lim = s["limit"]
    out["sumexp_limit_accepted"] = lim["status"] == "accepted" and lim["child_written"]
    out["sumexp_calibration"] = lim["calibration_relative"] <= c["calibration_relative"]
    out["sumexp_predictions"] = lim["predictions_relative"] <= c["predictions_relative"]
    out["sumexp_verdicts"] = lim["verdicts_equal"]
    expected = {("pkpd", "low_dose"): "accepted", ("pkpd", "high_dose"): "rejected",
                ("fast_equilibrium", "late"): "accepted", ("fast_equilibrium", "early"): "rejected"}
    for (model, context), status in expected.items():
        r = report[model][context]
        key = f"{model}_{context}"
        out[f"{key}_boundary"] = r["trace"]["outcome"] == "boundary_candidate"
        out[f"{key}_status"] = r["status"] == status and r["child_written"] == (status == "accepted")
        out[f"{key}_calibration"] = r["calibration_relative"] <= c["calibration_relative"]
        out[f"{key}_predictions"] = r["predictions_relative"] <= c["predictions_relative"]
        out[f"{key}_verdicts"] = r["verdicts_equal"]
    for model, rows in report["stability"].items():
        for row in rows:
            out[f"stability_{model}_{row['variant']}"] = (
                row["outcome"] == row["baseline_outcome"] == "boundary_candidate"
                and row["cosine"] is not None and row["cosine"] >= c["stability_cosine"])
    t = report["thread_invariance"]
    out["threads"] = t["traces_identical"] and t["reports_identical"]
    return out


def figures(root_dir, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    assets = root_dir / ASSETS
    assets.mkdir(parents=True, exist_ok=True)

    s = report["sum_of_exponentials"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    for (sign, b), colour in zip(sorted(s["branches"].items()), [style.TEAL, style.ORANGE]):
        g = b["geodesic"]
        left.semilogy([p["time"] for p in g], [p["decline"] for p in g], color=colour,
                      label=f"{sign} branch, geodesic")
        left.semilogy([p["time"] for p in b["straight"]], [p["decline"] for p in b["straight"]],
                      color=colour, ls="--", label=f"{sign} branch, straight line")
    left.axhline(1e-3, color=style.TEXT_MUTED, lw=1, ls=":", label="declared decline")
    left.set_xlabel("affine time along the branch")
    left.set_ylabel("smallest singular value / anchor's")
    left.legend(fontsize=7)
    falling = s["branches"][s["limit"]["branch"]]
    profile = s["profile"]
    right.plot([p["log_K2"] for p in profile], [p["cost"] for p in profile], color=style.PURPLE,
               label="profile of the matching cost")
    right.axhline(s["limit"]["prediction_matching_cost"], color=style.TEAL, lw=1, ls="--",
                  label="the K2 = 0 child's calibrated cost")
    right.set_xlabel("ln K2 (1/h)")
    right.set_ylabel("prediction-matching cost")
    right.set_title(f"{s['limit']['branch']} branch ends at K2 = {falling["boundary"]["values"]["log_K2"]:.1e} 1/h"
                    if "boundary" in falling else "")
    right.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(assets / "sum_of_exponentials.svg")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [
        ("pkpd", "low_dose", "EFFECT", pkpd_parent, pkpd_child, PKPD_PARENT, PKPD_DOSES, np.linspace(0.05, 14, 200), False),
        ("pkpd", "high_dose", "EFFECT", pkpd_parent, pkpd_child, PKPD_PARENT, PKPD_DOSES, np.linspace(0.05, 14, 200), False),
        ("fast_equilibrium", "late", "B_CONC", net_parent, net_child, NET_PARENT, NET_DOSES, np.linspace(0.05, 24, 200), False),
        ("fast_equilibrium", "early", "B_CONC", net_parent, net_child, NET_PARENT, NET_DOSES, np.geomspace(1e-3, 8, 200), True),
    ]
    for ax, (model, context, endpoint, parent_fn, child_fn, parent_values, doses, grid, log_x) in zip(axes.flat, panels):
        r = report[model][context]
        experiment = next(row["experiment"] for row in r["rows"])
        ax.plot(grid, parent_fn(parent_values, doses[experiment], endpoint, grid), color=style.TEXT_MUTED,
                lw=2, label="parent")
        ax.plot(grid, child_fn(r["child_values"], doses[experiment], endpoint, grid), color=style.TEAL,
                ls="--", label="calibrated child")
        for status, marker, colour in [("passed", "o", style.TEAL), ("failed", "X", style.ORANGE)]:
            pts = [row for row in r["rows"] if row["endpoint"] == endpoint and row["status"] == status]
            if pts:
                ax.plot([p["time"] for p in pts], [p["full"] for p in pts], marker, color=colour, ms=8,
                        label=f"validation QoI, {status}")
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel("time (h)")
        ax.set_ylabel(endpoint)
        ax.set_title(f"{model.replace('_', ' ')}, {experiment}: {r['status']}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(assets / "contexts.svg")
    plt.close(fig)


def block(report):
    holds = report["holds"]
    c = report["criteria"]
    s = report["sum_of_exponentials"]
    yes = lambda key: "yes" if holds[key] else "no"  # noqa: E731
    rows = [
        ["anchor singular values", f"{s['anchor']['relative']:.1e}", f"at most {c['anchor_singular_values']:.0e}", yes("anchor_singular_values")],
        ["anchor weakest direction, cosine", f"{s['anchor']['weakest_cosine']:.12f}", f"at least 1 - {1 - c['weakest_direction_cosine']:.0e}", yes("anchor_weakest_direction")],
    ]
    for sign, b in sorted(s["branches"].items()):
        rows.append([f"{sign} branch: singular values on the path", f"{b['path_singular_values']:.1e}",
                     f"at most {c['path_singular_values']:.0e}", yes(f"sumexp_{sign}_path_singular_values")])
        rows.append([f"{sign} branch: coordinates against Levi-Civita ({b['compared_points']} of {b['points']} points)",
                     f"{b['geodesic_coordinates']:.1e}", f"at most {c['geodesic_coordinates']:.0e}", yes(f"sumexp_{sign}_geodesic")])
        if "boundary" in b:
            rows.append([f"{sign} branch: decline at the boundary, closed form", f"{b['boundary']['reference_decline']:.2e}",
                         f"at most {1e-3 * c['boundary_decline_slack']:.2e}", yes(f"sumexp_{sign}_boundary_confirmed")])
    lim = s["limit"]
    rows += [
        ["K2 = 0 rewrite accepted and written", lim["status"], "accepted", yes("sumexp_limit_accepted")],
        ["K2 = 0 child against scipy's least squares", f"{lim['calibration_relative']:.1e}", f"at most {c['calibration_relative']:.0e}", yes("sumexp_calibration")],
        ["K2 = 0 validation predictions", f"{lim['predictions_relative']:.1e}", f"at most {c['predictions_relative']:.0e}", yes("sumexp_predictions")],
    ]
    crows = []
    for model, contexts in [("pkpd", ["low_dose", "high_dose"]), ("fast_equilibrium", ["late", "early"])]:
        for context in contexts:
            r = report[model][context]
            key = f"{model}_{context}"
            ok = all(holds[f"{key}_{k}"] for k in ["boundary", "status", "calibration", "predictions", "verdicts"])
            failed = [row for row in r["rows"] if row["status"] == "failed"]
            worst = max(failed, key=lambda row: abs(row["child"] - row["full"]), default=None)
            crows.append([
                model.replace("_", " "), context, r["trace"]["outcome"].replace("_", " "),
                f"{r['candidate']['parent']['free_parameters']} to {r['candidate']['child']['free_parameters']}",
                r["status"],
                f"{worst['endpoint']} at {worst['time']:g} h: {worst['full']:.3g} against {worst['child']:.3g}" if worst else "none",
                f"{r['calibration_relative']:.1e}", f"{r['predictions_relative']:.1e}", "yes" if ok else "no",
            ])
    srows = []
    for model, entries in report["stability"].items():
        for row in entries:
            srows.append([model.replace("_", " "), row["variant"], row["outcome"].replace("_", " "),
                          f"{row['cosine']:.4f}" if row["cosine"] is not None else "none",
                          yes(f"stability_{model}_{row['variant']}")])
    t = report["thread_invariance"]
    lines = [
        f"Recorded at {describe(report)}, MANTRA under `{' '.join(report['flags'])}`, "
        f"{report['seconds']:.0f} s in all.",
        "",
        "**Sum of exponentials.** MANTRA's trace against the closed form and the Levi-Civita geodesic:",
        "",
        table(["check", "measured", "criterion", "holds"], ["---", "---", "---", "---"], rows),
        "",
        "![The sum of exponentials](assets/sum_of_exponentials.svg)",
        "",
        f"The profile of the matching cost along `ln K2` ends at {s['profile_end_cost']:.3f} at the "
        f"boundary's rate; the K2 = 0 child's calibrated cost is "
        f"{s['limit']['prediction_matching_cost']:.3f}.",
        "",
        "**Supplied limits in context.** Each child is calibrated to the parent's anchor predictions on "
        "the design QoIs and gated on one held-out experiment. The calibration and the validation "
        "predictions are checked against the study's own references:",
        "",
        table(["model", "context", "trace", "free parameters", "child", "worst failing QoI (parent against child)",
               "calibration", "predictions", "holds"],
              ["---", "---", "---", "---", "---", "---", "---:", "---:", "---"], crows),
        "",
        "![Parent and child in each context](assets/contexts.svg)",
        "",
        "**Stability.** Each boundary traced again:",
        "",
        table(["model", "variant", "outcome", "weakest direction, cosine", "holds"],
              ["---", "---", "---", "---:", "---"], srows),
        "",
        f"At {', '.join(map(str, t['threads']))} threads the traces are "
        f"{'byte-identical' if t['traces_identical'] else 'NOT identical'} and the limit reports "
        f"{'byte-identical' if t['reports_identical'] else 'NOT identical'}.",
    ]
    return "\n".join(lines)


def render(root_dir, check):
    report_path = root_dir / REPORT
    readme = root_dir / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "model-reduction:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand model-reduction`")
        return
    report = json.loads(report_path.read_text())
    assert report["holds"] == verdicts(report), "the verdicts are not the report's numbers"
    rendered = replace_block(text, "model-reduction", block(report), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mantra", default="target/release/mantra", help="the binary to run")
    args = parser.parse_args()
    root_dir = Path(args.root).resolve()
    if not args.check:
        run_study(root_dir, str((root_dir / args.mantra).resolve()))
    render(root_dir, args.check)


if __name__ == "__main__":
    main()
