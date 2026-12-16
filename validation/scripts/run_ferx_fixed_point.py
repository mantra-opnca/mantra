#!/usr/bin/env python3
"""Issue #23 fixed-point runner: evaluate MANTRA and FeRx at identical declared points and write
immutable per-quantity rows to validation/ferx/reports/<case>.rows.jsonl.

On-demand (needs the FeRx harness built with nightly; deliberately not part of `just validation`).
Usage: run_ferx_fixed_point.py REPO_ROOT CASE [CASE...]
"""
import copy
import json
import os
import math
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "validation/scripts"))
import ferx_analytic  # noqa: E402

FERX_BIN = root / "validation/ferx/harness/target/release/ferx-fixed-point"
MANTRA_BIN = root / "target/release/examples/ferx_fixed_point"
LOG2PI = math.log(2 * math.pi)


def sh(cmd, env=None):
    out = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env)
    if out.returncode != 0:
        raise RuntimeError(f"{cmd}: {out.stderr[-2000:]}")
    return json.loads(out.stdout)


def mantra_model(template, point):
    m = copy.deepcopy(template)
    sm = m["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in point["mantra"]["parameters"]:
            p["value"] = point["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = point["mantra"]["covariance"]
    if "covariance_iov" in point["mantra"]:
        sm["random_effects"][1]["covariance"] = point["mantra"]["covariance_iov"]
    return m


def run_mantra(case, template, point, tmp):
    path = Path(tmp) / f"{point['id']}.model.json"
    path.write_bytes(json.dumps(mantra_model(template, point)).encode())
    solver = json.loads((case / "mapping.json").read_text()).get("mantra_ode_solver")
    env = {**os.environ, "FERX_POPULATION_DERIVATIVES": "1", **({"MANTRA_ODE_SOLVER": solver} if solver else {})}
    return sh([MANTRA_BIN, path, case / "mantra/events.json", point["eta"]], env=env)


def run_ferx(case, ferx_point, tmp, tag):
    path = Path(tmp) / f"{tag}.ferx.point.json"
    path.write_bytes(json.dumps(ferx_point).encode())
    scale = json.loads((case / "mapping.json").read_text()).get("ferx_fd_scale")
    env = {**os.environ, "FERX_FD_SCALE": str(scale)} if scale else None
    return sh([FERX_BIN, case / "ferx/model.ferx", case / "ferx/data.csv", path], env=env)


WARM_START = None  # MANTRA's conditional modes at the base point, set per point by rows_for_point


def ferx_objective(case, ferx_point, tmp, tag, n_obs_total):
    """FeRx's exact one-node Laplace objective; its mode search is warm-started at MANTRA's mode
    (FD stencils only), so that one subject's cold start landing elsewhere cannot corrupt a derivative."""
    out = run_ferx(case, {**ferx_point, "eta": "mode", "agq_nodes": [], "ebe_start": WARM_START}, tmp, tag)
    o = next(o for o in out["objectives"] if o["objective_id"] == "laplace_exact_hessian_n1")
    # Unavailable only when FeRx's FD Hessian at its own mode is not positive definite (as-shipped ODE arm).
    v = o["value_jitter_removed"] if o["value_jitter_removed"] is not None else o["value"]
    return v + 0.5 * n_obs_total * LOG2PI


def logdet_from_matrix(h):
    n = len(h)
    a = [row[:] for row in h]
    ld = 0.0
    for i in range(n):  # Cholesky
        for j in range(i + 1):
            s = a[i][j] - sum(a[i][k] * a[j][k] for k in range(j))
            if i == j:
                if s <= 0:
                    return None
                a[i][j] = math.sqrt(s)
                ld += 2 * math.log(a[i][j])
            else:
                a[i][j] = s / a[j][j]
    return ld


# Issue #222: MANTRA's named lower-Laplace objectives against FeRx's own methods at the same
# parameter point, each tool at its own conditional mode. `fo_emulation` is FeRx's FOCE formula at
# eta_hat = 0 (FeRx has no FO method), so its rows say so.
LOWER_LAPLACE = [
    # (objective_id, MANTRA key, FeRx key, FeRx label)
    ("fo_gaussian", "first_order_gaussian", "fo_emulation",
     "emulation: FeRx foce_subject_nll at eta_hat = 0 with the eta Jacobian at zero (FeRx has no FO method)"),
    ("foce_conditional_gaussian", "first_order_conditional_gaussian", "foce",
     "FeRx foce_subject_nll, interaction off (residual variance at f(eta = 0))"),
    ("focei_expected_curvature", "expected_curvature", "focei",
     "FeRx foce_subject_nll, interaction on (Almquist expected-curvature Laplace)"),
]


def lower_laplace_rows(add, mt, fx):
    ferx_by_id = {str(fs["subject"]): fs for fs in fx["subjects"]}
    for oid, mkey, fkey, label in LOWER_LAPLACE:
        block = (mt.get("lower_laplace") or {}).get(mkey)
        if block is None or "error" in block:
            # An explicit MANTRA refusal (censored records, an occasion-level plan) is recorded.
            add("mantra", oid, "evaluation_error", None,
                reason=(block or {}).get("error", "not evaluated")[:400])
            continue
        total_m, total_f, complete = 0.0, 0.0, True
        for ms in block["subjects"]:
            sid = ms["subject"]
            fs = ferx_by_id[str(sid)]
            ll = fs.get("lower_laplace") or {}
            value = ll.get(fkey)
            norm = 0.5 * fs["n_obs"] * LOG2PI
            add("mantra", oid, "subject_nll", ms["value"], sid)
            if value is None:
                complete = False
                add("ferx", oid, "subject_nll", None, sid, label=label,
                    unavailable_reason=ll.get(f"{fkey}_unavailable_reason") or ll.get("unavailable_reason"))
            else:
                add("ferx", oid, "subject_nll", value + norm, sid, normalization_offset=norm, label=label)
                total_f += value + norm
            total_m += ms["value"]
        add("mantra", oid, "objective_total", block["objective"])
        if complete:
            add("ferx", oid, "objective_total", total_f, label=label)
        else:
            add("ferx", oid, "objective_total", None, label=label,
                unavailable_reason="a subject's FeRx term is unavailable (see its subject_nll row)")


def rows_for_point(case, template, mapping, point, tmp):
    rows = []
    base = {"case": mapping["case"], "point": point["id"], "eta_at": point["eta"]}

    def add(tool, objective_id, quantity, value, subject=None, index=None, **extra):
        rows.append({**base, "tool": tool, "objective_id": objective_id, "quantity": quantity,
                     "subject": subject, "index": index, "value": value, **extra})

    try:
        mt = run_mantra(case, template, point, tmp)
    except RuntimeError as e:
        # An explicit MANTRA refusal is a recorded outcome, never a skipped point.
        add("mantra", "laplace_exact_hessian_n1", "evaluation_error", None, reason=str(e).splitlines()[-2][:400])
        return rows
    global WARM_START
    WARM_START = {str(m["subject"]): m["mode"]["eta"] for m in mt["subjects"]}
    fpoint = copy.deepcopy(point["ferx"])
    # Both tools are evaluated at the same eta: MANTRA's own eta (zero, or its conditional mode).
    fpoint["eta"] = {str(m["subject"]): m["eta"] for m in mt["subjects"]}
    fx = run_ferx(case, fpoint, tmp, point["id"])
    oid = "laplace_exact_hessian_n1"
    n_obs_total = 0
    fx_by_id = {str(fs["subject"]): fs for fs in fx["subjects"]}
    assert len(fx_by_id) == len(fx["subjects"]) == len(mt["subjects"]), "subject sets differ"
    for ms in mt["subjects"]:
        sid = ms["subject"]
        fs = fx_by_id[str(sid)]
        n_obs, q = fs.get("n_quantified", fs["n_obs"]), len(ms["eta"])
        n_obs_total += n_obs
        norm = 0.5 * (n_obs + q) * LOG2PI
        add("mantra", oid, "q_at_eta", ms["q"], sid)
        add("ferx", oid, "q_at_eta", fs["q"] + norm, sid, normalization_offset=norm)
        for i in range(q):
            add("mantra", oid, "score", ms["score"][i], sid, i)
            add("ferx", oid, "score", fs["score"][i], sid, i, h_source=fx["h_source"])
            for j in range(q):
                add("mantra", oid, "hessian", ms["hessian"][i][j], sid, [i, j])
                add("ferx", oid, "hessian", fs["hessian"][i][j], sid, [i, j], h_source=fx["h_source"])
            add("mantra", oid, "mode_eta", ms["mode"]["eta"][i], sid, i)
            add("ferx", oid, "mode_eta", fs["mode"]["eta"][i], sid, i)
        add("mantra", oid, "mode_q", ms["mode"]["q"], sid)
        add("ferx", oid, "mode_q", fs["mode"]["q"] + norm, sid, normalization_offset=norm)
        add("mantra", oid, "mode_gradient_norm", ms["mode"]["gradient_norm"], sid)
        # Since the repin this is the harness's own norm of the finite-difference score at FeRx's mode:
        # FeRx stopped reporting its mode's gradient norm after 4a9510fe.
        add("ferx", oid, "mode_gradient_norm", fs["mode"]["grad_norm"], sid)
        add("mantra", oid, "mode_converged", ms["mode"]["converged"], sid)
        add("ferx", oid, "mode_converged", fs["mode"]["converged"], sid)
        add("mantra", oid, "log_det_hessian", ms["mode"]["log_det_hessian"], sid)
        ld = fs["mode"]["log_det_hessian"]
        add("ferx", oid, "log_det_hessian", ld if ld is not None else None, sid, h_source=fx["h_source"],
            **({"unavailable_reason": "FD conditional Hessian at FeRx's mode is not positive definite"} if ld is None else {}))
        # Subject Laplace term Q + log|H|/2 - q/2 log 2pi, rebuilt from FeRx's FD Hessian.
        ferx_lap = None if ld is None else fs["mode"]["q"] + 0.5 * ld + 0.5 * n_obs * LOG2PI
        add("mantra", oid, "laplace_subject", ms["mode"]["laplace_nll"], sid)
        add("ferx", oid, "laplace_subject", ferx_lap, sid, h_source=fx["h_source"],
            **({"unavailable_reason": "FD conditional Hessian at FeRx's mode is not positive definite"} if ld is None else {}))
    mobj = mt["objective"]
    add("mantra", oid, "objective_total", mobj)
    fobj = next(o["value"] for o in fx["objectives"] if o["objective_id"] == oid)
    add("ferx", oid, "objective_total", fobj + 0.5 * n_obs_total * LOG2PI,
        normalization_offset=0.5 * n_obs_total * LOG2PI)
    fjr = next(o["value_jitter_removed"] for o in fx["objectives"] if o["objective_id"] == oid)
    jc = next(o["jitter_correction"] for o in fx["objectives"] if o["objective_id"] == oid)
    add("mantra", oid, "objective_total_jitter_removed", mobj)
    add("ferx", oid, "objective_total_jitter_removed", None if fjr is None else fjr + 0.5 * n_obs_total * LOG2PI, jitter_correction=jc,
        **({"unavailable_reason": "FD Hessian at FeRx's mode is not positive definite for some subject"} if fjr is None else {}),
        note="agq_population_nll n=1. At the old pin FeRx factored H + diag(max(1e-6|H_ii|, 1e-10)) and the harness removed that term; "
             "upstream factors a positive-definite anchor unjittered since its #2538, so the correction is zero")
    lower_laplace_rows(add, mt, fx)
    gn = next(o["value"] for o in fx["objectives"] if o["objective_id"] == "focei_gauss_newton")
    add("ferx", "focei_gauss_newton", "objective_total", gn + 0.5 * n_obs_total * LOG2PI,
        note="named approximation-difference arm, never pooled with the exact-Hessian objective")
    for o in fx["objectives"]:
        if o["objective_id"].startswith("agq_exact_hessian_n"):
            add("ferx", o["objective_id"], "objective_total", o["value"] + 0.5 * n_obs_total * LOG2PI)

    if "analytic" in point:
        a = point["analytic"]
        data = json.loads((case / "data.json").read_text())
        tot = 0.0
        mt_by_id = {str(m["subject"]): m for m in mt["subjects"]}
        for sid, ys in data["subjects"]:
            ms = mt_by_id[str(sid)]
            r = ferx_analytic.subject(data["times"], ys, a["mu"], a["omega"], a["sigma"])
            eta = ms["eta"][0]
            add("analytic", oid, "q_at_eta", r["q"](eta), sid)
            add("analytic", oid, "score", r["score"](eta), sid, 0)
            add("analytic", oid, "hessian", r["hessian"], sid, [0, 0])
            add("analytic", oid, "mode_eta", r["eta_hat"], sid, 0)
            add("analytic", oid, "mode_q", r["q_hat"], sid)
            add("analytic", oid, "log_det_hessian", r["log_h"], sid)
            add("analytic", oid, "laplace_subject", r["laplace"], sid)
            tot += r["marginal_nll"]
        add("analytic", oid, "objective_total", tot, note="exact Gaussian marginal")
        add("analytic", oid, "objective_total_jitter_removed", tot, note="exact Gaussian marginal")

    # Population gradient and fixed-effect observed Hessian of the declared objective, by central
    # differences of FeRx's own objective (it exposes neither), mapped into MANTRA's chart.
    pg = mt["population_gradient"]
    # The population derivatives do not depend on the comparison point's eta (the modes are found inside), so a case may
    # name the points that carry them: an occasion case's FeRx finite differences cost hundreds of objective evaluations.
    carries = MAPPING.get("population_derivative_points")
    if "gradient" in pg and (carries is None or point["id"] in carries):
        g = pg["gradient"]["gradient"]
        for name, mval in zip(g["parameters"], g["values"]):
            fval = ferx_chart_derivative(case, mapping, point, name, tmp, n_obs_total, h=1e-2 * mapping.get("fd_chart_scale", 0.5))
            add("mantra", oid, "population_gradient", mval, None, name, chart=g["chart"])
            add("ferx", oid, "population_gradient", fval, None, name, chart=g["chart"],
                gradient_source="central_fd_of_agq_population_nll")
        oh = mt["observed_negative_hessian"]
        for a_i, pa in enumerate(oh["parameters"]):
            for b_i, pb in enumerate(oh["parameters"]):
                add("mantra", oid, "observed_negative_hessian", oh["values"][a_i][b_i], None, [pa, pb],
                    chart=oh["chart"])
                if b_i <= a_i:
                    fval = ferx_chart_hessian(case, mapping, point, pa, pb, tmp, n_obs_total, h=2e-2 * mapping.get("fd_chart_hessian_scale", mapping.get("fd_chart_scale", 0.5)))
                    for idx in ([pa, pb], [pb, pa]) if a_i != b_i else ([pa, pb],):
                        add("ferx", oid, "observed_negative_hessian", fval, None, idx, chart=oh["chart"],
                            hessian_source="fourth_order_fd_of_agq_population_nll")
    return rows


def perturbed(point, name, delta):
    """FeRx point with MANTRA chart parameter `name` moved by `delta` (chart units)."""
    fp = copy.deepcopy(point["ferx"])
    fp["eta"] = "mode"
    fp["agq_nodes"] = []
    base = name[4:] if name.startswith("log_") else name
    pm = next((p for p in MAPPING["parameters"] if p["mantra"] == base), None)
    if pm is not None and "sigma" in pm["ferx"]:
        assert name.startswith("log_"), f"residual parameters are on the log chart, got {name}"
        fp["sigma"][pm["ferx"]["sigma"]] *= math.exp(delta)
    elif name.startswith(("omega_log_cholesky_", "pi_log_cholesky_")):
        # `pi_*` is the occasion (kappa) covariance, FeRx's `omega_iov`; `omega_*` the subject-level Omega.
        target = "omega_iov" if name.startswith("pi_") else "omega"
        _, _, _, i, j = name.split("_")
        i, j = int(i), int(j)
        om = fp[target]
        n = len(om)
        L = [[0.0] * n for _ in range(n)]
        for a in range(n):
            for b in range(a + 1):
                s = om[a][b] - sum(L[a][k] * L[b][k] for k in range(b))
                L[a][b] = math.sqrt(s) if a == b else s / L[b][b]
        if i == j:
            L[i][i] *= math.exp(delta)
        else:
            L[i][j] += delta
        fp[target] = [[sum(L[a][k] * L[b][k] for k in range(n)) for b in range(n)] for a in range(n)]
    else:
        theta = pm["ferx"]["theta"]
        log_chart = name.startswith("log_")
        fp["theta"][theta] = fp["theta"][theta] * math.exp(delta) if log_chart else fp["theta"][theta] + delta
    return fp


def ferx_chart_derivative(case, mapping, point, name, tmp, n_obs, h=1e-2):
    """Fourth-order central first derivative of FeRx's objective along chart coordinate `name`."""
    f = lambda d, t: ferx_objective(case, perturbed(point, name, d), tmp, f"{point['id']}.g.{name}.{t}", n_obs)  # noqa: E731
    return (f(-2 * h, "m2") - 8 * f(-h, "m1") + 8 * f(h, "p1") - f(2 * h, "p2")) / (12 * h)


def ferx_chart_hessian(case, mapping, point, na, nb, tmp, n_obs, h=2e-2):
    """Fourth-order central second derivative (diagonal) / tensor mixed derivative (off-diagonal)."""
    def at(da, db, tag):
        fp = perturbed(point, na, da)
        if nb is not None and nb != na:
            fp = perturbed({**point, "ferx": fp}, nb, db)
        return ferx_objective(case, fp, tmp, f"{point['id']}.h.{na}.{nb}.{tag}", n_obs)
    if na == nb:
        return (-at(2 * h, 0, "p2") + 16 * at(h, 0, "p1") - 30 * at(0, 0, "0") + 16 * at(-h, 0, "m1") - at(-2 * h, 0, "m2")) / (12 * h * h)
    w = {-2: 1 / 12, -1: -8 / 12, 1: 8 / 12, 2: -1 / 12}
    # d/dx d/dy f via the 4th-order first-derivative stencil in each axis (centre weight 0).
    return sum(wi * wj * at(i * h, j * h, f"{i}_{j}") for i, wi in w.items() for j, wj in w.items()) / (h * h)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        case = root / "validation/ferx/cases" / name
        MAPPING = json.loads((case / "mapping.json").read_text())
        template = json.loads((case / "mantra/model.template.json").read_text())
        points = json.loads((case / "points.json").read_text())
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            for point in points:
                rows += rows_for_point(case, template, MAPPING, point, tmp)
        out = root / "validation/ferx/reports" / f"{name}.rows.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())
        print(f"{name}: {len(rows)} rows -> {out}")
