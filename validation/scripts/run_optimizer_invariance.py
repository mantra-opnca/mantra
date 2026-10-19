#!/usr/bin/env python3
"""Production paired-fixture study for issue #42 (optimizer invariance), fixed-point + fits.

Authors scientifically equivalent model pairs, runs the production hook
(`crates/mantra-fit/examples/optimizer_invariance.rs`) on each authoring, and checks the coordinate
transformation laws with a Jacobian derived *here*, independently of the engine:

    g_B = J' g_A      G_B = J' G_A J      J d_B = d_A      (x = A coords, z = B coords, J = dx/dz)

Pairs (fit coordinates: fixed effects on their domain chart, Omega log-Cholesky, residual log):
  units          h/mg/L vs min/ng/mL (validation/units)       J = I, constant coordinate shift
  log_authored   positive CL/V/Ka vs held reference * exp(real log-ratio)      J = I
  raw_vs_log     positive CL/V/Ka (log chart) vs real CL/V/Ka (raw)           J = diag(1/theta)
  logit_bounded  bounded Ka vs real logit through expit                       J = I
  omega_swap_q2  q=2 Omega, eta order (CL,V) vs (V,CL)  -> nonlinear log-Cholesky chart change

`Declared expectation` = whether the metric *construction* commutes with the chart change in exact
arithmetic (dense expected-information blocks do; a diagonal block dropped across a nonlinear chart
change does not). It is fixed before the run and never adjusted to the result.
"""
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evidence_tier  # noqa: E402

if len(sys.argv) != 3 or sys.argv[2] not in evidence_tier.MODES:
    sys.exit("usage: run_optimizer_invariance.py ROOT smoke|full")
ROOT = Path(sys.argv[1]).resolve()
MODE = sys.argv[2]
EXE = os.environ.get("MANTRA_INVARIANCE_EXE", str(ROOT / "target/release/examples/optimizer_invariance"))
OUT = ROOT / "validation" / "optimizer_invariance"
FIX = OUT / "fixtures"
REPORTS = OUT / "reports"
FIXED_POINT_TOL = 1e-7  # compiled-model pairs (issue acceptance gate)
RIDGES = [0.0, 1e-12, 1e-8, 1e-4, 1e-2]
SLOPE_TARGET, SLOPE_TOL = 2.0, 0.15  # declared before the run; fitted on alpha = 2^-k, k >= SLOPE_K_MIN
SLOPE_K_MIN = 4
# Mapped differences at rounding level carry no order information. The level is the two
# authorings' own: their gradients agree to about `3e-13` of their norm at the same point
# (`gradient_pullback_rel_err`), and a step of size one then moves a natural-scale value by that
# much of a unit, which this sweep reads against a floor of `1e-3` for a value near zero (an
# off-diagonal covariance): up to about `1e-11`. It was `1e-12` while the Omega coordinates'
# gradient was a function of the whitened mode alone and carried none of the observation term's
# rounding; since issue #278 it is the observation term's derivative there too, as it always was
# in the fixed and residual coordinates.
SLOPE_NOISE_FLOOR = 1e-10
DEFAULT_RIDGE = 1e-6  # FitConfig::default().metric_ridge
KINDS = ["natural_gradient", "fisher", "rtr_metric"]

H_TO_MIN, L_TO_ML, MG_TO_NG = 60.0, 1000.0, 1e6
CONC = MG_TO_NG / L_TO_ML


def load(path):
    return json.loads((ROOT / path).read_text())


def save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(doc, indent=1) + "\n").encode())


def run_example(*args):
    out = subprocess.run([EXE, *map(str, args)], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{args}: {out.stderr[-400:]}")
    return json.loads(out.stdout)


# ------------------------------------------------------------------ model authoring
def param(ident, value, unit, domain, role="structural"):
    return {"id": ident, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def ind_expr(model, ident):
    return next(p for p in model["scientific_model"]["individual_parameters"] if p["id"] == ident)


def set_param(model, ident, **kw):
    p = next(p for p in model["scientific_model"]["parameters"] if p["id"] == ident)
    p.update(kw)


def fixed(i):
    return {"op": "fixed", "id": i}


def eta(i):
    return {"op": "exp", "arg": {"op": "random_effect", "id": i}}


def held_doc(ids):
    return {"schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": i} for i in ids]}


def build_pairs():
    base = load("validation/units/fixtures/fit/h_mg_per_L.model.json")
    events = load("validation/units/fixtures/fit/h_mg_per_L.events.json")
    pairs = []
    n_fixed, n_omega, n_res = 3, 6, 2

    # 1. units
    pairs.append(dict(
        name="units", A=(base, events, None),
        B=(load("validation/units/fixtures/fit/min_ng_per_mL.model.json"),
           load("validation/units/fixtures/fit/min_ng_per_mL.events.json"), None),
        J=np.eye(11), shift=np.array([math.log(L_TO_ML / H_TO_MIN), math.log(L_TO_ML),
                                      math.log(1 / H_TO_MIN)] + [0.0] * 6
                                     + [math.log(CONC), 0.0]),
        commute={k: True for k in KINDS},
        note="unit rescaling of a positive (log-chart) coordinate is a constant shift; J = I"))

    # 2. log-authored positive
    b = copy.deepcopy(base)
    sm = b["scientific_model"]
    units = {"CL": "L/h", "V": "L", "Ka": "1/h"}
    refs = {p["id"]: p["value"] for p in sm["parameters"] if p["id"] in units}
    keep = [p for p in sm["parameters"] if p["id"] not in units]
    new = [param(f"LOG{i}", 0.0, "1", "real") for i in units]
    new += [param(f"{i}_REF", refs[i], units[i], "positive") for i in units]
    sm["parameters"] = new + keep
    for ip, i in (("CL_i", "CL"), ("V_i", "V"), ("Ka_i", "Ka")):
        eta_name = {"CL": "ETA_CL", "V": "ETA_V", "Ka": "ETA_KA"}[i]
        ind_expr(b, ip)["expression"] = {"op": "multiply", "args": [
            {"op": "multiply", "args": [fixed(f"{i}_REF"), {"op": "exp", "arg": fixed(f"LOG{i}")}]},
            eta(eta_name)]}
    pairs.append(dict(
        name="log_authored", A=(base, events, None), B=(b, events, held_doc([f"{i}_REF" for i in units])),
        J=np.eye(11),
        shift=np.array([-math.log(refs[i]) for i in units] + [0.0] * 8),
        commute={k: True for k in KINDS},
        note="log-ratio authored through exp with a held reference; same chart coordinate up to a shift"))

    # 3. raw vs log chart
    b = copy.deepcopy(base)
    for i in units:
        set_param(b, i, domain="real")
    theta = np.array([refs["CL"], refs["V"], refs["Ka"]])
    J = np.eye(11)
    for k in range(3):
        J[k, k] = 1.0 / theta[k]  # x = ln(theta) (A) vs z = theta (B): dx/dz
    pairs.append(dict(
        name="raw_vs_log", A=(base, events, None), B=(b, events, None), J=J,
        shift=np.array([np.nan] * 3 + [0.0] * 8), theta_shift=theta,
        commute={k: True for k in KINDS},
        note="raw real fixed effects vs the positive domain's log chart: nonconstant Jacobian diag(1/theta)"))

    # 4. bounded vs logit-authored
    lo, hi = 0.2, 3.0
    a = copy.deepcopy(base)
    set_param(a, "Ka", domain={"bounded": {"lower": lo, "upper": hi}})
    b = copy.deepcopy(base)
    sm = b["scientific_model"]
    ka = refs["Ka"]
    sm["parameters"] = [p for p in sm["parameters"] if p["id"] != "Ka"]
    p_ka = [param("LOGIT_KA", math.log((ka - lo) / (hi - ka)), "1", "real"),
            param("KA_LO", lo, "1/h", "positive"), param("KA_RANGE", hi - lo, "1/h", "positive")]
    ids = [p["id"] for p in sm["parameters"]]
    sm["parameters"] = sm["parameters"][:2] + p_ka + sm["parameters"][2:]
    ind_expr(b, "Ka_i")["expression"] = {"op": "multiply", "args": [
        {"op": "add", "args": [fixed("KA_LO"), {"op": "multiply", "args": [
            fixed("KA_RANGE"), {"op": "expit", "arg": fixed("LOGIT_KA")}]}]}, eta("ETA_KA")]}
    pairs.append(dict(
        name="logit_bounded", A=(a, events, None), B=(b, events, held_doc(["KA_LO", "KA_RANGE"])),
        J=np.eye(11), shift=np.zeros(11), commute={k: True for k in KINDS},
        note="bounded domain (logit chart) vs a real logit through expit; identical coordinate"))
    return pairs


def q2_pair(base, events):
    def q2(model, order):
        m = copy.deepcopy(model)
        sm = m["scientific_model"]
        cov = {("ETA_CL", "ETA_CL"): 0.055, ("ETA_V", "ETA_V"): 0.028,
               ("ETA_CL", "ETA_V"): 0.02, ("ETA_V", "ETA_CL"): 0.02}
        sm["random_effects"][0]["effects"] = order
        sm["random_effects"][0]["covariance"] = [[cov[(r, c)] for c in order] for r in order]
        ind_expr(m, "Ka_i")["expression"] = fixed("Ka")
        return m
    A, B = q2(base, ["ETA_CL", "ETA_V"]), q2(base, ["ETA_V", "ETA_CL"])
    n_omega = 3

    def lc(S):  # log-Cholesky coordinates, row-major lower triangle (independent of the engine)
        L = np.linalg.cholesky(S)
        return np.array([np.log(L[0, 0]), L[1, 0], np.log(L[1, 1])])

    def chain(zc):  # B coordinates (complex) -> A coordinates, via Sigma
        a, b_, c = zc
        L = [[np.exp(a), 0], [b_, np.exp(c)]]
        S_B = np.array([[L[0][0] ** 2, L[0][0] * L[1][0]], [L[1][0] * L[0][0], L[1][0] ** 2 + L[1][1] ** 2]])
        S_A = S_B[::-1, ::-1]  # permute (V,CL) -> (CL,V)
        # complex-safe 2x2 log-Cholesky
        l00 = np.sqrt(S_A[0, 0])
        l10 = S_A[1, 0] / l00
        l11 = np.sqrt(S_A[1, 1] - l10 * l10)
        return np.array([np.log(l00), l10, np.log(l11)])

    z0 = lc(np.array([[0.028, 0.02], [0.02, 0.055]]))
    Jo = np.zeros((3, 3))
    for j in range(3):
        zc = z0.astype(complex)
        zc[j] += 1e-30j
        Jo[:, j] = chain(zc).imag / 1e-30
    n = 3 + 3 + 2
    J = np.eye(n)
    J[3:6, 3:6] = Jo
    # coordinate map for the expected starting point
    return dict(name="omega_swap_q2", A=(A, events, None), B=(B, events, None), J=J,
                omega_map=chain, omega_z0=z0,
                commute={"natural_gradient": False, "fisher": True, "rtr_metric": True},
                note="q=2 Omega with a genuine off-diagonal, eta order swapped: the log-Cholesky chart "
                     "changes nonlinearly (no coordinate permutation)")


# ------------------------------------------------------------------ fixed-point checks
def reg_from_policy(kind, raw, blocks, ridge):
    """Documented production regularization, reconstructed independently for the solve residual."""
    G = np.array(raw, float)
    R = G.copy()
    p, o, r = blocks
    edges = np.cumsum([0, p, o, r])
    for b in range(3):
        lo, hi = edges[b], edges[b + 1]
        diag_block = kind == "natural_gradient" and b > 0
        for i in range(lo, hi):
            if diag_block:
                m = max(abs(G[i, i]), 1e-8)
                R[i, i] = m + ridge * max(m, 1.0)
            else:
                R[i, i] = G[i, i] + ridge * max(abs(G[i, i]), 1.0)
    return R


def relerr(a, b, floor=1.0):
    return float(np.linalg.norm(a - b) / max(floor, np.linalg.norm(b)))


def analyse(pair, kind, oa, ob, J, ridge):
    ga, gb = np.array(oa["gradient"]), np.array(ob["gradient"])
    da, db = np.array(oa["direction"]), np.array(ob["direction"])
    if kind == "rtr_metric":
        Ma, Mb = np.array(oa["regularized_metric"]), np.array(ob["regularized_metric"])
        Ra, Rb = Ma, Mb
    else:
        Ma, Mb = np.array(oa["raw_metric"]), np.array(ob["raw_metric"])
        Ra = reg_from_policy(kind, Ma, oa["block_sizes"], ridge)
        Rb = reg_from_policy(kind, Mb, ob["block_sizes"], ridge)
    mapped = J @ db
    Gpull = J.T @ Ma @ J
    denom = np.sqrt((mapped @ Ra @ mapped) * (da @ Ra @ da))
    ev = np.linalg.eigvalsh(0.5 * (Rb + Rb.T))
    wrong_J = relerr(db, da)  # deliberately omit the Jacobian: false-invariance control
    eu_map = relerr(J @ gb, ga)  # Euclidean gradient direction: d = g
    return {
        "gradient_pullback_rel_err": relerr(gb, J.T @ ga),
        "metric_pullback_rel_err": relerr(Mb, Gpull, floor=1e-300) if ridge == 0.0 or kind != "rtr_metric" else relerr(Mb, Gpull),
        "direction_rel_err": relerr(mapped, da),
        "metric_cosine": float(mapped @ Ra @ da / denom) if denom > 0 else None,
        "directional_derivative_A": float(ga @ da),
        "directional_derivative_B": float(gb @ db),
        "solve_residual_A": relerr(Ra @ da, ga),
        "solve_residual_B": relerr(Rb @ db, gb),
        "min_eigenvalue_B": float(ev[0]),
        "condition_B": float(ev[-1] / ev[0]) if ev[0] > 0 else None,
        "metric_symmetry_err_B": float(np.linalg.norm(Rb - Rb.T)),
        "control_omit_jacobian_direction_err": wrong_J,
        "control_euclidean_direction_err": eu_map,
    }


def tensorial_ridge(pair, oa, ob, J, ridge, kind):
    """Direction with the reference regularizer R_B = J' R_A J (R_A = production policy in A)."""
    if kind == "rtr_metric":
        return None
    Ma = np.array(oa["raw_metric"])
    ga = np.array(oa["gradient"])
    gb = np.array(ob["gradient"])
    Ra = reg_from_policy(kind, Ma, oa["block_sizes"], ridge)
    RA = Ra - Ma  # regularizer added in A's coordinates
    Gb = J.T @ Ma @ J + J.T @ RA @ J
    db = np.linalg.solve(Gb, gb)
    da = np.linalg.solve(Ra, ga)
    return relerr(J @ db, da)


def fixed_point_section(pairs):
    rows = []
    for pair in pairs:
        files = {}
        for side in ("A", "B"):
            model, events, held = pair[side]
            stem = f"{pair['name']}_{side}"
            save(FIX / f"{stem}.model.json", model)
            save(FIX / f"{stem}.events.json", events)
            if held:
                save(FIX / f"{stem}.held-request.json", held)
            files[side] = (FIX / f"{stem}.model.json", FIX / f"{stem}.events.json",
                           FIX / f"{stem}.held-request.json" if held else None)
        # coordinate consistency of the matched start
        for ridge in RIDGES + [DEFAULT_RIDGE]:
            outs = {}
            for side in ("A", "B"):
                m, e, h = files[side]
                extra = ["--held-request", h] if h else []
                outs[side] = run_example("fixed-point", m, e, "--ridge", ridge, *extra)
            if ridge == 0.0:
                check_start(pair, outs)
            eff = {side: rtr_effective_ridge(outs[side]) for side in ("A", "B")}
            for kind in KINDS:
                oa, ob = outs["A"][kind], outs["B"][kind]
                if "error" in oa or "error" in ob:
                    rows.append({"pair": pair["name"], "kind": kind, "ridge": ridge,
                                 "error": oa.get("error") or ob.get("error")})
                    continue
                r = analyse(pair, kind, oa, ob, pair["J"], ridge)
                t = tensorial_ridge(pair, oa, ob, pair["J"], ridge, kind)
                rows.append({"pair": pair["name"], "kind": kind, "ridge": ridge,
                             "declared_commute": pair["commute"][kind],
                             "tensorial_regularizer_direction_rel_err": t, **r,
                             **({"rtr_effective_ridge": eff, "rtr_ridge_escalated":
                                 {sd: (eff[sd] is not None and eff[sd] > 2.0 * ridge + 1e-14)
                                  for sd in eff}} if kind == "rtr_metric" else {})})
    return rows


def rtr_effective_ridge(out):
    """Ridge the RTR assembler actually applied: `(G_reg_ii - G_ii) / max(|G_ii|, 1)` against the
    same dense expected-information blocks the Fisher construction reports unregularized. Equal to
    the configured ridge unless the Cholesky-failure escalation (x10, up to 5 times) fired."""
    rtr, fisher = out.get("rtr_metric", {}), out.get("fisher", {})
    if "error" in rtr or "error" in fisher or not rtr.get("regularized_metric"):
        return None
    reg, raw = np.array(rtr["regularized_metric"]), np.array(fisher["raw_metric"])
    d = np.diag(raw)
    return float(np.max((np.diag(reg) - d) / np.maximum(np.abs(d), 1.0)))


def step_sweep_section(pairs):
    """Fixed-step retraction sweep x - 2^-k d on the production models. Trial points of the two
    authorings are compared on the natural scale; for a declared-commuting metric the directions
    map to first order, so the trial points agree to O(alpha^2): fitted log-log slope 2."""
    rows = []
    for pair in pairs:
        sweeps = {}
        for side in ("A", "B"):
            m, e, h = files_for(pair, side)
            extra = ["--held-request", h] if h else []
            sweeps[side] = run_example("step-sweep", m, e, "--ridge", 0.0, *extra)
        for kind in KINDS:
            diffs, alphas = [], []
            for ra, rb in zip(sweeps["A"][kind], sweeps["B"][kind]):
                if "error" in ra or "error" in rb:
                    diffs.append(None)
                    alphas.append(ra["alpha"])
                    continue
                sa, sb = sci_vector(ra["model"], pair, "A"), sci_vector(rb["model"], pair, "B")
                diffs.append(float(np.max(np.abs(sa - sb) / np.maximum(np.abs(sa), 1e-3))))
                alphas.append(ra["alpha"])
            usable = [(a, d) for a, d in zip(alphas, diffs)
                      if d is not None and d > SLOPE_NOISE_FLOOR and a <= 2.0 ** -SLOPE_K_MIN]
            slope = None
            if len(usable) >= 3:
                slope = float(np.polyfit(np.log([a for a, _ in usable]), np.log([d for _, d in usable]), 1)[0])
            rows.append({"pair": pair["name"], "kind": kind,
                         "declared_commute": pair["commute"][kind],
                         "alphas": alphas, "mapped_trial_difference": diffs,
                         "fitted_slope": slope,
                         "coincident": all(d is not None and d <= SLOPE_NOISE_FLOOR for d in diffs)})
    return rows


def check_start(pair, outs):
    """The two authorings must start at the same scientific point (independent of J)."""
    za, zb = np.array(outs["A"]["fisher"]["coordinates"]), np.array(outs["B"]["fisher"]["coordinates"])
    diff = zb - za
    if pair["name"] == "raw_vs_log":
        theta = pair["theta_shift"]
        err = max(abs(np.log(zb[:3]) - za[:3]).max(), abs(diff[3:]).max())
        pair["start_consistency_err"] = float(err)
        return
    if pair["name"] == "omega_swap_q2":
        mapped = pair["omega_map"](zb[3:6].astype(complex)).real
        err = max(abs(mapped - za[3:6]).max(), abs(zb[:3] - za[:3]).max(), abs(zb[6:] - za[6:]).max())
        pair["start_consistency_err"] = float(err)
        return
    pair["start_consistency_err"] = float(abs(diff - pair["shift"]).max())


# ------------------------------------------------------------------ fit-level study
def expit(u):
    return 1.0 / (1.0 + math.exp(-u))


def sci_vector(model, pair, side):
    """Scientific-scale parameter vector in authoring A's units (independent mapping)."""
    ps = {p["id"]: p["value"] for p in model["parameters"]}
    cov = np.array(model["random_effects"][0]["covariance"], float)
    name = pair["name"]
    if side == "A":
        cl, v, ka = ps["CL"], ps["V"], ps["Ka"]
        sa, sp = ps["SIGMA_ADD"], ps["SIGMA_PROP"]
    elif name == "units":
        cl, v, ka = ps["CL"] / (L_TO_ML / H_TO_MIN), ps["V"] / L_TO_ML, ps["Ka"] * H_TO_MIN
        sa, sp = ps["SIGMA_ADD"] / CONC, ps["SIGMA_PROP"]
    elif name == "log_authored":
        cl, v, ka = (ps[f"{i}_REF"] * math.exp(ps[f"LOG{i}"]) for i in ("CL", "V", "Ka"))
        sa, sp = ps["SIGMA_ADD"], ps["SIGMA_PROP"]
    elif name == "raw_vs_log":
        cl, v, ka = ps["CL"], ps["V"], ps["Ka"]
        sa, sp = ps["SIGMA_ADD"], ps["SIGMA_PROP"]
    elif name == "logit_bounded":
        cl, v = ps["CL"], ps["V"]
        ka = ps["KA_LO"] + ps["KA_RANGE"] * expit(ps["LOGIT_KA"])
        sa, sp = ps["SIGMA_ADD"], ps["SIGMA_PROP"]
    elif name == "omega_swap_q2":
        cl, v, ka = ps["CL"], ps["V"], ps["Ka"]
        sa, sp = ps["SIGMA_ADD"], ps["SIGMA_PROP"]
        cov = cov[::-1, ::-1]
    lower = [cov[i, j] for i in range(len(cov)) for j in range(i + 1)]
    return np.array([cl, v, ka, sa, sp, *lower])


def n_observations(events):
    return sum(1 for r in events["records"] if r["kind"] == "observation")


def objective_constant(pair, side):
    return n_observations(pair["A"][1]) * math.log(CONC) if (pair["name"] == "units" and side == "B") else 0.0


def files_for(pair, side):
    stem = f"{pair['name']}_{side}"
    held = FIX / f"{stem}.held-request.json"
    return (FIX / f"{stem}.model.json", FIX / f"{stem}.events.json", held if held.exists() else None)


def run_fit(pair, side, optimizer, ridge=None, max_iterations=60):
    m, e, h = files_for(pair, side)
    args = ["fit", m, e, "--optimizer", optimizer, "--max-iterations", max_iterations]
    if ridge is not None:
        args += ["--ridge", ridge]
    if h:
        args += ["--held-request", h]
    return run_example(*args)


def stop_reason(fit):
    if "error" in fit:
        return "error"
    if fit["converged"]:
        return "converged"
    last = fit["iterations"][-1] if fit["iterations"] else {}
    return f"not_converged:{last.get('rejection_reason', 'max_iterations')}"


def trace_summary(trace):
    """Accepted/rejected iterations, rejection reasons, trust radii, curvature fallbacks and the
    evaluation counts the production trace carries (issue #42)."""
    reasons = {}
    for it in trace:
        r = it.get("rejection_reason")
        if r:
            reasons[r] = reasons.get(r, 0) + 1
    radii = [it["trust_region_radius"] for it in trace if it.get("trust_region_radius") is not None]
    totals = {k: sum(it.get("evaluations", {}).get(k, 0) for it in trace)
              for k in ("objective", "trial", "gradient", "metric")}
    return {"accepted": sum(1 for it in trace if it["step"] > 0 and not it.get("rejection_reason")),
            "rejected": sum(reasons.values()), "rejection_reasons": reasons,
            "radius_min": min(radii) if radii else None, "radius_max": max(radii) if radii else None,
            "curvature_fallbacks": sum(1 for it in trace if it.get("used_curvature_fallback")),
            "evaluations": totals}


def fit_pair_record(pair, optimizer, ridge=None, max_iterations=60):
    fa = run_fit(pair, "A", optimizer, ridge, max_iterations)
    fb = run_fit(pair, "B", optimizer, ridge, max_iterations)
    rec = {"pair": pair["name"], "optimizer": optimizer, "ridge": ridge,
           "stop_reason": {"A": stop_reason(fa), "B": stop_reason(fb)},
           "failed": {"A": "error" in fa, "B": "error" in fb},
           "wall_ms": {"A": fa.get("wall_ms"), "B": fb.get("wall_ms")}}
    if "error" in fa or "error" in fb:
        rec["error"] = {"A": fa.get("error"), "B": fb.get("error")}
        return rec, fa, fb
    ca, cb = objective_constant(pair, "A"), objective_constant(pair, "B")
    sa, sb = sci_vector(fa["model"], pair, "A"), sci_vector(fb["model"], pair, "B")
    ia, ib = fa["iterations"], fb["iterations"]
    common = min(len(ia), len(ib))
    traj = [abs((ia[k]["objective"] - ca) - (ib[k]["objective"] - cb)) for k in range(common)]
    step_rel = [abs(ia[k]["step"] - ib[k]["step"]) / max(abs(ia[k]["step"]), 1e-12) for k in range(common)]
    radius = [abs(ia[k]["trust_region_radius"] - ib[k]["trust_region_radius"])
              / max(abs(ia[k]["trust_region_radius"]), 1e-12)
              for k in range(common) if ia[k].get("trust_region_radius") is not None
              and ib[k].get("trust_region_radius") is not None]
    rec.update({
        "converged": {"A": fa["converged"], "B": fb["converged"]},
        "iterations": {"A": len(ia), "B": len(ib)},
        "final_natural_rel_diff": float(np.max(np.abs(sa - sb) / np.maximum(np.abs(sa), 1e-3))),
        "final_objective_diff_after_constant": abs((fa["objective"] - ca) - (fb["objective"] - cb)),
        "objective_constant_removed": {"A": ca, "B": cb},
        "max_objective_trajectory_diff": max(traj) if traj else None,
        "max_relative_step_diff": max(step_rel) if step_rel else None,
        "max_relative_radius_diff": max(radius) if radius else None,
        "rejected_iterations": {"A": sum(1 for x in ia if x.get("rejection_reason")),
                                "B": sum(1 for x in ib if x.get("rejection_reason"))},
        "coordinate_gradient_norm_at_stop": {"A": ia[-1]["gradient_norm"] if ia else None,
                                             "B": ib[-1]["gradient_norm"] if ib else None},
        "final_objective": {"A": fa["objective"], "B": fb["objective"]},
        "trace_summary": {"A": trace_summary(ia), "B": trace_summary(ib)},
    })
    return rec, fa, fb


def final_point_norms(pair, side, fit, tag):
    """Coordinate and Riemannian gradient norm at a fit's final point (Fisher block metric)."""
    m, e, h = files_for(pair, side)
    package = json.loads(m.read_text())
    package["scientific_model"] = fit["model"]
    tmp = REPORTS / "_tmp" / f"{pair['name']}_{side}_{tag}.model.json"
    save(tmp, package)
    extra = ["--held-request", h] if h else []
    out = run_example("fixed-point", tmp, e, "--ridge", 0.0, *extra)["fisher"]
    if "error" in out:
        return {"error": out["error"]}
    g = np.array(out["gradient"])
    G = np.array(out["raw_metric"])
    return {"coordinate_gradient_norm": float(np.linalg.norm(g)),
            "riemannian_gradient_norm": float(math.sqrt(g @ np.linalg.solve(G, g)))}


PRIMARY = ["rtr", "natural-gradient", "fisher"]
CONTROLS = ["euclidean", "bfgs"]


def fit_section(pairs):
    max_it = 30 if MODE == "smoke" else 60
    records, paths, stops = [], [], []
    optimizers = PRIMARY + CONTROLS
    for pair in pairs:
        for opt in optimizers:
            rec, fa, fb = fit_pair_record(pair, opt, max_iterations=max_it)
            if "error" not in rec and opt in PRIMARY:
                rec["final_point_norms"] = {"A": final_point_norms(pair, "A", fa, opt),
                                            "B": final_point_norms(pair, "B", fb, opt)}
            records.append(rec)
        if MODE == "full":  # iterate-by-iterate mapped distance via deterministic prefixes
            for opt in PRIMARY:
                dists, rnorms = [], []
                for k in range(1, 9):
                    fa, fb = run_fit(pair, "A", opt, None, k), run_fit(pair, "B", opt, None, k)
                    if "error" in fa or "error" in fb:
                        dists.append(None)
                        rnorms.append(None)
                        continue
                    na, nb = (final_point_norms(pair, "A", fa, f"{opt}_k{k}"),
                              final_point_norms(pair, "B", fb, f"{opt}_k{k}"))
                    rnorms.append({"A": na, "B": nb})
                    sa, sb = sci_vector(fa["model"], pair, "A"), sci_vector(fb["model"], pair, "B")
                    dists.append(float(np.max(np.abs(sa - sb) / np.maximum(np.abs(sa), 1e-3))))
                paths.append({"pair": pair["name"], "optimizer": opt, "mapped_distance_after_k": dists,
                              "gradient_norms_after_k": rnorms})
    ridge_rows = []
    if MODE == "full":
        for pair in pairs:
            if pair["name"] not in ("units", "raw_vs_log", "omega_swap_q2"):
                continue
            for opt in PRIMARY:
                for ridge in RIDGES:
                    rec, _, _ = fit_pair_record(pair, opt, ridge=ridge, max_iterations=max_it)
                    ridge_rows.append(rec)
    return records, paths, ridge_rows


def thread_invariance(pairs):
    """Bitwise comparison of production output across thread counts (wall time excluded)."""
    rows = []
    for pair in pairs:
        for side in ("A", "B"):
            m, e, h = files_for(pair, side)
            extra = ["--held-request", h] if h else []
            outs = {}
            for threads in (1, 4):
                env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
                fp = subprocess.run([EXE, "fixed-point", str(m), str(e), "--ridge", "0", *map(str, extra)],
                                    capture_output=True, text=True, env=env).stdout
                ft = json.loads(subprocess.run(
                    [EXE, "fit", str(m), str(e), "--optimizer", "rtr", "--max-iterations", "30", *map(str, extra)],
                    capture_output=True, text=True, env=env).stdout)
                ft.pop("wall_ms", None)
                outs[threads] = (fp, json.dumps(ft, sort_keys=True))
            rows.append({"pair": pair["name"], "side": side, "threads": [1, 4],
                         "fixed_point_bitwise_equal": outs[1][0] == outs[4][0],
                         "rtr_fit_bitwise_equal": outs[1][1] == outs[4][1]})
    return rows


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    base = load("validation/units/fixtures/fit/h_mg_per_L.model.json")
    events = load("validation/units/fixtures/fit/h_mg_per_L.events.json")
    pairs = build_pairs() + [q2_pair(base, events)]
    rows = fixed_point_section(pairs)
    report = {
        "tolerance": FIXED_POINT_TOL,
        "pairs": [{"name": p["name"], "note": p["note"],
                   "start_consistency_err": p.get("start_consistency_err"),
                   "declared_commute": p["commute"]} for p in pairs],
        "fixed_point": rows,
    }
    (REPORTS / "production_fixed_point.json").write_bytes(json.dumps(report, indent=1).encode())
    sweep = step_sweep_section(pairs)
    (REPORTS / "production_step_sweep.json").write_bytes(json.dumps(
        {"target_slope": SLOPE_TARGET, "tolerance": SLOPE_TOL, "k_min": SLOPE_K_MIN,
         "noise_floor": SLOPE_NOISE_FLOOR, "rows": sweep}, indent=1).encode())
    records, paths, ridge_rows = fit_section(pairs)
    threads = thread_invariance(pairs)
    shutil.rmtree(REPORTS / "_tmp", ignore_errors=True)
    # The oracle, fixed-point and step-sweep reports above do not depend on the tier; the fits do.
    evidence_tier.report_path(REPORTS, "production_fits", MODE).write_bytes(json.dumps(
        {"mode": MODE, "fits": records, "paths": paths, "ridge_fits": ridge_rows,
         "thread_invariance": threads}, indent=1).encode())
    n_fail = sum(1 for r in records + ridge_rows if any(r["failed"].values()))
    print(f"fits: {len(records)} pair-fits, {len(ridge_rows)} ridge-fits, {n_fail} with a failed side, "
          f"thread-bitwise: {all(t['fixed_point_bitwise_equal'] and t['rtr_fit_bitwise_equal'] for t in threads)}")
    bad = [r for r in rows if "error" in r]
    gated = [r for r in rows if r.get("ridge") == 0.0 and r.get("declared_commute")]
    fail = [r for r in gated if r["direction_rel_err"] > FIXED_POINT_TOL]
    print(f"fixed-point: {len(rows)} rows, {len(bad)} errors, {len(fail)}/{len(gated)} declared-commuting rows over tol")
    for r in bad + fail:
        print("  -", r["pair"], r["kind"], r.get("error") or f"direction_rel_err={r['direction_rel_err']:.2e}")


if __name__ == "__main__":
    main()
