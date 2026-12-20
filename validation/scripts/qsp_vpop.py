#!/usr/bin/env python3
"""Virtual patients, virtual populations and protocol-output sensitivity against an independent
reference (issue #329, slice 4; docs/qsp-vpop.md).

The model is the closed binding `L + R <-> C` (`fixtures/reactions/binding.model.json`), whose
complex concentration has a closed form: with totals `l` and `r` and `KD = KOFF / KON`, the roots
of `c^2 - (l + r + KD) c + l r` are `c1 < c2`, and from `c0` the complex is
`c1 + u0 D e^(-a t) / (D - u0 + u0 e^(-a t))` with `u0 = c0 - c1`, `D = c2 - c1` and
`a = KON D`. Every reference value below is that closed form in NumPy; none reads MANTRA's code.

The protocol: `equilibrium` (a Newton start, no intervention) and `dosed` (a Newton start, a
ligand dose at 0.5 h). The cases:

1. cohort: `mantra qsp cohort` over log-uniform KON and KOFF with an affinity constraint and two
   rules (the equilibrium complex, and the dosed response's maximum). Each candidate's status is
   recomputed from its point by the closed form, and each accepted output against it;
2. virtual populations: `mantra qsp vpop` on targets computed from a "true" population (log-normal
   KON and KOFF, the cohort's rules applied, 200 000 draws), calibrated on the equilibrium alone
   and on the equilibrium with the early dosed response, the late dosed response held out. Each
   weighting is checked against an independent primal solve (L-BFGS-B over the softmax of the
   weights), its targets against the weights times the closed form, and its ESS against its
   weights. A target near the edge of the reachable range with a small error is the concentrated
   case (named `degenerate` under the floor); a target outside it is refused;
3. a held-out intervention: `mantra qsp simulate --vpop` under a protocol with a larger dose, the
   weighted mean and quantiles of each VP's paired response (dosed minus equilibrium) against the
   closed form under the same weights. VPs that hold the same equilibrium (the same KD) and answer
   the dose differently are counted and drawn;
4. sensitivity: `mantra qsp sensitivity` of the dosed response at 1.5 h over log KON, log KOFF and
   log V, by Morris (trajectory and radial) and Saltelli-Sobol designs. Each point's value is
   recomputed by the closed form at the point's natural values, and Morris's mu, mu* and sigma and
   Sobol's indices are recomputed from the point table by the study's own estimators;
5. threads: the cohort's ledger, the VPop simulation and the Morris points at 1, 2 and 8 threads.

Tolerances, stated before the first run (`TOLERANCES`).

    qsp_vpop.py [ROOT]            run the study and write the report and figures
    qsp_vpop.py [ROOT] --check    check the README against the report only
"""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, root

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/qsp_vpop")
REPORT = LAYER / "reports" / "qsp_vpop.json"
ASSETS = LAYER / "assets"
BINDING = Path("fixtures/reactions/binding.model.json")
FLAGS = ["--generic-ode-rtol", "1e-11", "--generic-ode-atol", "1e-14"]

# Stated before the first run.
TOLERANCES = {
    # Ledger outputs, VPop simulation values and sensitivity points against the closed form
    # (relative, floor 1e-12).
    "values": 1e-7,
    # Weights against the independent primal solve, relative to the largest weight.
    "weights": 1e-6,
    # The spread of the primal's gradient at MANTRA's weights over what its declared stop test
    # allows (added after the first run, with the reference's polish; `optimality`).
    "optimality": 1.0,
    # The primal objective at MANTRA's weights against the independent solve's (relative).
    "objective": 1e-9,
    # A reported weighted target, ESS or weighted summary against the weights and the closed form
    # (relative).
    "summaries": 1e-7,
    # Morris mu, mu* and sigma and Sobol' indices recomputed from the points (relative to the
    # largest mu* or absolute for an index).
    "statistics": 1e-6,
}
FLOOR = 1e-12
DOSE_TIME = 0.5
DOSE = 3.0
HIGH_DOSE = 6.0
DOSED_TIMES = [0.75, 1.5, 3.0, 6.0]
CANDIDATES = 500
SEED = 20261220
N_CLINICAL = 120  # the size of the clinical cohort the targets' standard errors stand for
TRUTH = {"KON": (0.5, 0.6), "KOFF": (0.2, 0.6)}  # median and sd of the log
TRUTH_DRAWS = 200_000
NEWTON = {"policy": "equilibrated", "method": "newton", "residual_tolerance": 1e-13,
          "absolute_floor": 1e-12, "max_iterations": 100}

# ---- the reference -----------------------------------------------------------------------------


def roots(kon, koff, l_total, r_total):
    kd = koff / kon
    s = l_total + r_total + kd
    disc = np.sqrt(s * s - 4.0 * l_total * r_total)
    c1 = 2.0 * l_total * r_total / (s + disc)
    return c1, (s + disc) / 2.0


def relax(kon, koff, l_total, r_total, c0, t):
    """The complex `t` after it stood at `c0` under totals `l_total` and `r_total`."""
    c1, c2 = roots(kon, koff, l_total, r_total)
    d = c2 - c1
    u0 = c0 - c1
    e = np.exp(-kon * d * t)
    return c1 + u0 * d * e / (d - u0 + u0 * e)


def complex_at(p, experiment, times, dose=DOSE):
    """The complex concentration of an experiment at `times`: a Newton start, and for `dosed` a
    ligand dose of `dose` nmol at 0.5 h."""
    l0, r0 = p["L0"], p["R0"]
    start, _ = roots(p["KON"], p["KOFF"], l0, r0)
    out = []
    for t in times:
        if experiment == "equilibrium" or t < DOSE_TIME:
            out.append(start + 0.0 * t)
        else:
            out.append(relax(p["KON"], p["KOFF"], l0 + dose / p["V"], r0, start, t - DOSE_TIME))
    return np.array(out)


def rules_of(p):
    """The cohort's rules, read the way the request declares them."""
    eq = complex_at(p, "equilibrium", [0.0])[0]
    peak = complex_at(p, "dosed", DOSED_TIMES).max(axis=0)
    return {"bound_complex": eq, "dosed_peak": peak}


RULES = {"bound_complex": (1.8, None), "dosed_peak": (None, 2.4)}
BOX = {"KON": (0.05, 5.0), "KOFF": (0.02, 2.0)}
AFFINITY = 2.0


def status_of(p):
    if not all(lo <= p[k] <= hi for k, (lo, hi) in BOX.items()) or p["KOFF"] / p["KON"] > AFFINITY:
        return "impossible_bounds"
    values = rules_of(p)
    held = all((lo is None or values[k] >= lo) and (hi is None or values[k] <= hi)
               for k, (lo, hi) in RULES.items())
    return "accepted" if held else "implausible"


def truth_population(base):
    rng = np.random.default_rng(SEED)
    p = dict(base)
    for k, (median, sd) in TRUTH.items():
        p[k] = median * np.exp(sd * rng.standard_normal(TRUTH_DRAWS))
    inside = np.ones(TRUTH_DRAWS, bool)
    for k, (lo, hi) in BOX.items():
        inside &= (p[k] >= lo) & (p[k] <= hi)
    inside &= p["KOFF"] / p["KON"] <= AFFINITY
    values = rules_of(p)
    for k, (lo, hi) in RULES.items():
        if lo is not None:
            inside &= values[k] >= lo
        if hi is not None:
            inside &= values[k] <= hi
    kept = {k: (v[inside] if isinstance(v, np.ndarray) else v) for k, v in p.items()}
    return kept, int(inside.sum())


def primal(a_rows, b, se, lam, w):
    e = a_rows @ w - b
    n = len(w)
    positive = w > 0
    return 0.5 * np.sum((e / se) ** 2) + lam * np.sum(w[positive] * np.log(n * w[positive]))


def reference_weights(a_rows, b, se, lam):
    """The primal over the simplex through the softmax of free logits, by L-BFGS-B with its exact
    gradient: an independent route to the weights."""
    n = a_rows.shape[1]

    def value_and_gradient(theta):
        z = theta - theta.max()
        log_w = z - np.log(np.exp(z).sum())  # the log-softmax, finite where a weight underflows
        w = np.exp(log_w)
        e = a_rows @ w - b
        g_w = a_rows.T @ (e / se**2) + lam * (np.log(n) + log_w + 1.0)
        g_theta = w * (g_w - w @ g_w)
        value = 0.5 * np.sum((e / se) ** 2) + lam * np.sum(w * (np.log(n) + log_w))
        return value, g_theta

    result = minimize(value_and_gradient, np.zeros(n), jac=True, method="L-BFGS-B",
                      options={"maxiter": 100_000, "ftol": 1e-300, "gtol": 1e-14, "maxcor": 50})
    z = result.x - result.x.max()
    w = np.exp(z) / np.exp(z).sum()
    # Polish: at the primal's minimizer its gradient is constant over the simplex, so
    # w = softmax(-A' (rho / se) / lambda) with rho the normalized residuals (A w - b) / se. Solve
    # that fixed point in rho by Powell's hybrid method from L-BFGS-B's residuals (added after the
    # first run, where L-BFGS-B alone stopped short on the concentrated case).
    def weights_of(rho):
        z = -(a_rows.T @ (rho / se)) / lam
        z -= z.max()
        return np.exp(z) / np.exp(z).sum()

    polished = root(lambda rho: (a_rows @ weights_of(rho) - b) / se - rho, (a_rows @ w - b) / se,
                    method="hybr", options={"xtol": 1e-15})
    candidate = weights_of(polished.x)
    if primal(a_rows, b, se, lam, candidate) <= primal(a_rows, b, se, lam, w):
        w = candidate
    return w, primal(a_rows, b, se, lam, w)


def optimality(a_rows, b, se, lam, w):
    """The spread of the primal's gradient over the VPs at `w` (zero at the minimizer, the only
    point where it is, by strict convexity), over the spread MANTRA's declared stop test allows:
    with `w = softmax(-A'r / lambda)` the gradient of VP `i` is `sum_t a_ti d_t` plus a constant,
    `d_t = (e_t - se_t^2 r_t) / se_t^2`, and a KKT residual of `1e-10` standard errors bounds
    `|d_t|` by `1e-10 / se_t`; so the spread is at most `1e-10 sum_t range_t(a) / se_t`. Plus a
    rounding floor of `1e-12` of the gradient's terms. At most one where the weights meet the stop
    test."""
    positive = w > 0
    e = a_rows @ w - b
    fit = (a_rows.T @ (e / se**2))[positive]
    entropy = lam * (np.log(len(w) * w[positive]) + 1.0)
    g = fit + entropy
    centre = np.sum(w[positive] * g) / np.sum(w[positive])
    a_kept = a_rows[:, positive]
    allowed = 1e-10 * np.sum((a_kept.max(axis=1) - a_kept.min(axis=1)) / se)
    floor = 1e-12 * (np.max(np.abs(fit)) + np.max(np.abs(entropy)))
    return float(np.max(np.abs(g - centre)) / (allowed + floor))


def weighted_inverse_cdf(values, weights, p):
    """The smallest value whose weighted ECDF reaches `p` (type 1 at equal weights)."""
    order = np.argsort(values, kind="stable")
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    total = w.sum()
    cumulative = np.cumsum(w)
    index = int(np.searchsorted(cumulative, p * total - 1e-12 * total, side="left"))
    return float(v[min(index, len(v) - 1)])


def deviation(mine, reference, floor=FLOOR):
    mine, reference = np.asarray(mine, float), np.asarray(reference, float)
    return float(np.max(np.abs(mine - reference) / np.maximum(np.abs(reference), floor), initial=0.0))


# ---- MANTRA ------------------------------------------------------------------------------------


def run(args, what, expect_failure=False):
    result = subprocess.run(args, capture_output=True, text=True)
    if expect_failure:
        if result.returncode == 0:
            raise SystemExit(f"{what} was expected to be refused and was not")
        return result.stderr
    if result.returncode != 0:
        raise SystemExit(f"{what} failed:\n{result.stderr}")
    return result.stderr


def experiment(eid, times, interventions=()):
    return {"id": eid, "condition": "baseline", "split": "calibration", "initial_state": NEWTON,
            "interventions": list(interventions), "outputs": [{"endpoint": "COMPLEX", "times": times}]}


def dose(amount):
    return {"time": DOSE_TIME, "order": 1, "action": {"kind": "dose", "administration": "iv", "amount": amount}}


def protocol(pid, experiments):
    return {"schema_version": "mantra.qsp-protocol/v1alpha1", "id": pid,
            "context_of_use": {"question": "How does a ligand dose move the bound complex across a VPop?",
                               "intended_outputs": ["complex concentration"]},
            "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
            "conditions": [{"id": "baseline", "values": {}}], "experiments": experiments}


COHORT_PROTOCOL = protocol("binding-cohort", [experiment("equilibrium", [0.0]),
                                              experiment("dosed", DOSED_TIMES, [dose(DOSE)])])
SIMULATION_PROTOCOL = protocol("binding-high-dose", [experiment("equilibrium", DOSED_TIMES),
                                                     experiment("dosed_high", DOSED_TIMES, [dose(HIGH_DOSE)])])
QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def cohort_request():
    return {
        "schema_version": "mantra.qsp-cohort-request/v1alpha1",
        "axes": [{"parameter": k, "unit": u, "lower": BOX[k][0], "upper": BOX[k][1],
                  "measure": {"kind": "uniform", "chart": "log"}}
                 for k, u in (("KON", "L/(nmol.h)"), ("KOFF", "1/h"))],
        "constraints": [{"id": "affinity", "expression": {
            "op": "divide", "numerator": {"op": "fixed", "id": "KOFF"},
            "denominator": {"op": "fixed", "id": "KON"}}, "upper": AFFINITY}],
        "rules": [
            {"id": "bound_complex", "experiment": "equilibrium", "endpoint": "COMPLEX",
             "read": {"kind": "at", "time": 0.0}, "lower": RULES["bound_complex"][0]},
            {"id": "dosed_peak", "experiment": "dosed", "endpoint": "COMPLEX",
             "read": {"kind": "maximum_over", "times": DOSED_TIMES}, "upper": RULES["dosed_peak"][1]},
        ],
        "candidates": CANDIDATES,
        "seed": SEED,
    }


def read_ledger(path):
    lines = path.read_bytes().decode().splitlines()
    return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]


def output_of(row, experiment_id, time):
    for out in row["outputs"]:
        if out["experiment"] == experiment_id and out["endpoint"] == "COMPLEX":
            return out["values"][out["times"].index(time)]
    raise KeyError((experiment_id, time))


def target(tid, experiment_id, time, split, statistic):
    return {"id": tid, "experiment": experiment_id, "endpoint": "COMPLEX", "time": time, "split": split,
            "statistic": statistic}


def truth_targets(truth):
    eq = complex_at(truth, "equilibrium", [0.0])[0]
    dosed = complex_at(truth, "dosed", DOSED_TIMES)
    n = N_CLINICAL

    def mean(values):
        return {"kind": "mean", "value": float(values.mean()), "standard_error": float(values.std() / np.sqrt(n))}

    def quantile(values, p):
        return {"kind": "quantile", "probability": p, "value": float(np.quantile(values, p)),
                "probability_standard_error": float(np.sqrt(p * (1 - p) / n))}

    band = (2.2, 2.5)
    fraction = float(((eq >= band[0]) & (eq <= band[1])).mean())
    baseline = [
        target("eq_mean", "equilibrium", 0.0, "calibration", mean(eq)),
        target("eq_q25", "equilibrium", 0.0, "calibration", quantile(eq, 0.25)),
        target("eq_q75", "equilibrium", 0.0, "calibration", quantile(eq, 0.75)),
        target("eq_high", "equilibrium", 0.0, "calibration",
               {"kind": "fraction", "lower": band[0], "upper": band[1], "value": fraction,
                "standard_error": float(np.sqrt(fraction * (1 - fraction) / n))}),
    ]
    early = mean(dosed[0])
    late = mean(dosed[2])
    return {
        "equilibrium_only": baseline + [target("dosed_early", "dosed", 0.75, "held_out", early),
                                        target("dosed_late", "dosed", 3.0, "held_out", late)],
        "with_early_response": baseline + [target("dosed_early", "dosed", 0.75, "calibration", early),
                                           target("dosed_late", "dosed", 3.0, "held_out", late)],
    }


def a_row(statistic, values):
    kind = statistic["kind"]
    if kind == "mean":
        return values, statistic["value"], statistic["standard_error"]
    if kind == "quantile":
        return (values <= statistic["value"]).astype(float), statistic["probability"], \
            statistic["probability_standard_error"]
    lo, hi = statistic.get("lower"), statistic.get("upper")
    inside = np.ones_like(values, bool)
    if lo is not None:
        inside &= values >= lo
    if hi is not None:
        inside &= values <= hi
    return inside.astype(float), statistic["value"], statistic["standard_error"]


def check_vpop(name, request, vpop, accepted, reference_outputs):
    """The weighting against the independent primal solve and the closed form.

    The weighting problem is the one MANTRA solved: each target's per-VP terms from the ledger's
    outputs (checked against the closed form on their own, `cohort: outputs`). Built from the
    closed form instead, a mean target's terms differ by the solve's ~1e-10, which divided by
    `se^2` is far larger than the stop test (found on the first runs). The weighted targets are
    then held to the closed form as well."""
    candidates = [w["candidate"] for w in vpop["weights"]]
    w = np.array([w["weight"] for w in vpop["weights"]])
    assert candidates == [row["candidate"] for row in accepted], "the VPop's VPs are not the accepted ones"
    by_candidate = {row["candidate"]: row for row in accepted}
    rows = {"calibration": [], "all": []}
    for t in request["targets"]:
        values = np.array([output_of(by_candidate[c], t["experiment"], t["time"]) for c in candidates])
        closed = np.array([reference_outputs[c][(t["experiment"], t["time"])] for c in candidates])
        a, b, se = a_row(t["statistic"], values)
        a_closed, _, _ = a_row(t["statistic"], closed)
        rows["all"].append((t, a, a_closed, b, se))
        if t["split"] == "calibration":
            rows["calibration"].append((a, b, se))
    a_cal = np.array([r[0] for r in rows["calibration"]])
    b_cal = np.array([r[1] for r in rows["calibration"]])
    se_cal = np.array([r[2] for r in rows["calibration"]])
    lam = request["regularization"]
    w_ref, objective_ref = reference_weights(a_cal, b_cal, se_cal, lam)
    objective = primal(a_cal, b_cal, se_cal, lam, w)
    reported = {t["id"]: t for t in vpop["targets"]}
    targets = []
    worst = 0.0
    for t, a, a_closed, b, se in rows["all"]:
        mine = reported[t["id"]]
        worst = max(worst, deviation([mine["weighted"]], [float(a @ w)]))
        worst = max(worst, deviation([mine["unweighted"]], [float(a.mean())]))
        worst = max(worst, deviation([mine["weighted"]], [float(a_closed @ w)]))
        worst = max(worst, deviation([mine["unweighted"]], [float(a_closed.mean())]))
        targets.append({"id": t["id"], "split": t["split"], "statistic": t["statistic"]["kind"], "target": b,
                        "standard_error": se, "weighted": mine["weighted"], "unweighted": mine["unweighted"],
                        "normalized_residual": mine["normalized_residual"],
                        "unweighted_normalized_residual": (float(a.mean()) - b) / se})
    ess = 1.0 / np.sum(w**2)
    return {
        "case": name,
        "status": vpop["status"],
        "regularization": lam,
        "ess_floor": request["ess_floor"],
        "accepted": len(w),
        "effective_sample_size": vpop["effective_sample_size"],
        "maximum_weight": vpop["maximum_weight"],
        "iterations": vpop["solver"]["iterations"],
        "duality_gap": vpop["solver"]["duality_gap"],
        "kkt_residual": vpop["solver"]["kkt_residual"],
        "weights": float(np.max(np.abs(w - w_ref)) / np.max(w_ref)),
        "optimality": optimality(a_cal, b_cal, se_cal, lam, w),
        "zero_weights": int(np.sum(w == 0.0)),
        "objective": abs(objective - objective_ref) / max(abs(objective_ref), FLOOR),
        "objective_mantra": float(objective),
        "objective_reference": float(objective_ref),
        "summaries": max(worst, deviation([vpop["effective_sample_size"]], [ess])),
        "targets": targets,
        "candidates": candidates,
        "weight_values": w.tolist(),
    }


def explore_request(design, summary, axes):
    return {
        "schema_version": "mantra.surface-exploration-request/v1alpha1",
        "anchor": {"kind": "model"},
        "axes": [{"coordinate": c, "range": {"kind": "chart_offset_from_anchor", "min": lo, "max": hi}}
                 for c, lo, hi in axes],
        "nuisance_treatment": {"kind": "held_at_anchor"},
        "evaluands": [{"id": "q", "kind": "supplied_quantity",
                       "supplied": {"name": "protocol_output:dosed/COMPLEX@1.5", "likelihood_scale": False}}],
        "design": design,
        "summaries": [summary],
    }


AXES = [("log_KON", -1.0, 1.0), ("log_KOFF", -1.0, 1.0), ("log_V", -0.5, 0.5)]
DESIGNS = {
    "morris_trajectory": ({"kind": "morris", "scheme": {"kind": "trajectory", "levels": 4, "jump": 2},
                           "trajectories": 24, "seed": 11},
                          {"kind": "morris_elementary_effects", "evaluand": "q"}),
    "morris_radial": ({"kind": "morris", "scheme": {"kind": "radial"}, "trajectories": 24, "seed": 12},
                      {"kind": "morris_elementary_effects", "evaluand": "q"}),
    "saltelli_sobol": ({"kind": "saltelli_sobol", "log2_points": 8, "replicates": 4, "seed": 13},
                       {"kind": "sobol_indices", "evaluand": "q"}),
}


def read_points(path):
    lines = path.read_bytes().decode().splitlines()
    return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]


def natural_point(base, names, values):
    p = dict(base)
    for name, value in zip(names, values):
        if name in p:
            p[name] = value
    return p


def morris_reference(points, values, widths, scheme):
    """mu, mu* and sigma per axis from the point table: each step's change over its unit move."""
    effects = {i: [] for i in range(len(widths))}
    by_trajectory = {}
    for point, value in zip(points, values):
        by_trajectory.setdefault(point["replicate"], []).append((point["sequence_index"], point, value))
    for steps in by_trajectory.values():
        steps.sort(key=lambda s: s[0])
        base = steps[0]
        for k in range(1, len(steps)):
            previous = base if scheme == "radial" else steps[k - 1]
            delta = (np.array(steps[k][1]["axis_values"]) - np.array(previous[1]["axis_values"])) / widths
            moved = np.flatnonzero(np.abs(delta) > 1e-12)
            assert len(moved) == 1, f"a step moved {len(moved)} axes"
            i = int(moved[0])
            effects[i].append((steps[k][2] - previous[2]) / delta[i])
    out = []
    for i in range(len(widths)):
        e = np.array(effects[i])
        out.append({"mu": float(e.mean()), "mu_star": float(np.abs(e).mean()), "sigma": float(e.std(ddof=1)),
                    "effects": len(e)})
    return out


def sobol_reference(points, values, d):
    """Saltelli (2010) first order with a pooled-mean centring and Jansen's total, per replicate,
    averaged over replicates."""
    replicates = {}
    for point, value in zip(points, values):
        replicates.setdefault(point["replicate"], {}).setdefault(point["sequence_index"], {})[point["role"]] = value
    first, total = [], []
    for rows in replicates.values():
        keys = sorted(rows)
        a = np.array([rows[k]["A"] for k in keys])
        b = np.array([rows[k]["B"] for k in keys])
        roles = sorted(r for r in rows[keys[0]] if r.startswith("AB:"))
        mean = np.concatenate([a, b]).mean()
        variance = np.concatenate([a, b]).var(ddof=1)
        f_i, t_i = [], []
        for role in sorted(roles, key=lambda r: [c for c, _, _ in AXES].index(r[3:])):
            ab = np.array([rows[k][role] for k in keys])
            f_i.append(np.mean((b - mean) * (ab - a)) / variance)
            t_i.append(np.mean((a - ab) ** 2) / (2 * variance))
        first.append(f_i)
        total.append(t_i)
    return np.mean(first, axis=0), np.mean(total, axis=0)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_study(root_dir, mantra):
    model = root_dir / BINDING
    package = json.loads(model.read_text())
    base = {p["id"]: p["value"] for p in package["scientific_model"]["parameters"]}
    truth, truth_kept = truth_population(base)
    report = {"schema": "mantra.validation.qsp-vpop/v1", "issue": 329, "flags": FLAGS, "tolerances": TOLERANCES}
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "cohort_protocol.json").write_bytes(json.dumps(COHORT_PROTOCOL).encode())
        (work / "simulation_protocol.json").write_bytes(json.dumps(SIMULATION_PROTOCOL).encode())
        (work / "cohort_request.json").write_bytes(json.dumps(cohort_request()).encode())

        # 1. The cohort, at 1, 2 and 8 threads.
        ledgers = {}
        for threads in (1, 2, 8):
            run([mantra, "qsp", "cohort", str(model), str(work / "cohort_protocol.json"),
                 str(work / "cohort_request.json"), *FLAGS, "--threads", str(threads),
                 "--ledger", str(work / f"ledger_{threads}.ndjson"), "--output", str(work / f"cohort_{threads}.json")],
                f"the cohort at {threads} threads")
            ledgers[threads] = sha(work / f"ledger_{threads}.ndjson")
        cohort = json.loads((work / "cohort_8.json").read_text())
        header, rows = read_ledger(work / "ledger_8.ndjson")
        status_mismatch = []
        reference_outputs = {}
        output_worst = 0.0
        points = []
        for row in rows:
            p = dict(base, KON=row["point"][0], KOFF=row["point"][1])
            expected = status_of(p)
            got = row["status"] if isinstance(row["status"], str) else row["status"]["kind"]
            if got != expected:
                status_mismatch.append({"candidate": row["candidate"], "mantra": got, "reference": expected})
            points.append({"candidate": row["candidate"], "KON": row["point"][0], "KOFF": row["point"][1],
                           "status": got})
            if got == "accepted":
                ref = {("equilibrium", 0.0): float(complex_at(p, "equilibrium", [0.0])[0])}
                for t, v in zip(DOSED_TIMES, complex_at(p, "dosed", DOSED_TIMES)):
                    ref[("dosed", t)] = float(v)
                reference_outputs[row["candidate"]] = ref
                for (e, t), v in ref.items():
                    output_worst = max(output_worst, deviation([output_of(row, e, t)], [v]))
        accepted = [row for row in rows if row["candidate"] in reference_outputs]
        report["cohort"] = {
            "candidates": len(rows), "counts": cohort["counts"], "rules": cohort["rules"],
            "status_mismatches": status_mismatch, "values": output_worst,
            "ledger_sha256": cohort["ledger_sha256"],
            "threads": {str(k): v for k, v in ledgers.items()},
            "points": points,
        }

        # 2. The virtual populations.
        requests = truth_targets(truth)
        reachable = np.array([reference_outputs[r["candidate"]][("equilibrium", 0.0)] for r in accepted])
        requests["concentrated"] = [target("eq_edge", "equilibrium", 0.0, "calibration",
                                           {"kind": "mean", "value": float(np.quantile(reachable, 0.99)),
                                            "standard_error": 1e-4})]
        regularization = {"equilibrium_only": 1.0, "with_early_response": 1.0, "concentrated": 1e-4}
        vpops = []
        weights_for_simulation = None
        for name, targets in requests.items():
            request = {"schema_version": "mantra.qsp-vpop-request/v1alpha1", "ledger_sha256": cohort["ledger_sha256"],
                       "targets": targets, "regularization": regularization[name], "ess_floor": 25.0}
            (work / f"vpop_{name}.request.json").write_bytes(json.dumps(request).encode())
            run([mantra, "qsp", "vpop", str(work / "ledger_8.ndjson"), str(work / f"vpop_{name}.request.json"),
                 "--output", str(work / f"vpop_{name}.json")], f"the VPop {name}")
            vpop = json.loads((work / f"vpop_{name}.json").read_text())
            vpops.append(check_vpop(name, request, vpop, accepted, reference_outputs))
            if name == "with_early_response":
                weights_for_simulation = work / f"vpop_{name}.json"
        uncovered = copy.deepcopy(requests["equilibrium_only"])
        uncovered[0]["statistic"]["value"] = float(reachable.max() + 0.01)
        request = {"schema_version": "mantra.qsp-vpop-request/v1alpha1", "ledger_sha256": cohort["ledger_sha256"],
                   "targets": uncovered, "regularization": 1.0, "ess_floor": 25.0}
        (work / "vpop_uncovered.request.json").write_bytes(json.dumps(request).encode())
        refusal = run([mantra, "qsp", "vpop", str(work / "ledger_8.ndjson"), str(work / "vpop_uncovered.request.json"),
                       "--output", str(work / "vpop_uncovered.json")], "the uncovered VPop", expect_failure=True)
        report["vpops"] = vpops
        report["zero_coverage"] = {"target": uncovered[0]["statistic"]["value"],
                                   "reachable_maximum": float(reachable.max()),
                                   "refused": "is not covered" in refusal,
                                   "message": refusal.strip().splitlines()[-1]}
        report["truth"] = {"draws": TRUTH_DRAWS, "kept": truth_kept, "log_normal": TRUTH,
                           "clinical_cohort": N_CLINICAL}

        # 3. The held-out intervention, at 1 and 8 threads.
        simulations = {}
        for threads in (1, 8):
            run([mantra, "qsp", "simulate", str(model), str(work / "simulation_protocol.json"), *FLAGS,
                 "--threads", str(threads), "--vpop", str(weights_for_simulation),
                 "--ledger", str(work / "ledger_8.ndjson"), "--quantiles", ",".join(map(str, QUANTILES)),
                 "--contrast", "dosed_high:equilibrium", "--output", str(work / f"simulation_{threads}.json")],
                f"the VPop simulation at {threads} threads")
            simulations[threads] = sha(work / f"simulation_{threads}.json")
        simulation = json.loads((work / "simulation_8.json").read_text())
        report["simulation"] = check_simulation(simulation, base, simulations)

        # 4. Sensitivity, Morris points at 1 and 8 threads.
        sensitivity = {}
        for name, (design, summary) in DESIGNS.items():
            (work / f"{name}.request.json").write_bytes(json.dumps(explore_request(design, summary, AXES)).encode())
            hashes = []
            for threads in ((1, 8) if name == "morris_trajectory" else (8,)):
                run([mantra, "qsp", "sensitivity", str(model), str(work / "cohort_protocol.json"),
                     str(work / f"{name}.request.json"), *FLAGS, "--threads", str(threads),
                     "--experiment", "dosed", "--endpoint", "COMPLEX", "--time", "1.5",
                     "--points", str(work / f"{name}_{threads}.points.ndjson"),
                     "--output", str(work / f"{name}_{threads}.json")], f"the {name} sensitivity")
                hashes.append(sha(work / f"{name}_{threads}.points.ndjson"))
            result = json.loads((work / f"{name}_8.json").read_text())
            _, table_rows = read_points(work / f"{name}_8.points.ndjson")
            sensitivity[name] = check_sensitivity(name, result, table_rows, base, hashes)
        report["sensitivity"] = sensitivity
    report["holds"] = verdicts(report)
    report["expectations"] = expectations(report)
    stamp(report, root_dir)
    (root_dir / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root_dir / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figures(root_dir, report)
    if not all(report["holds"].values()):
        print(f"checks that do not hold: {[k for k, v in report['holds'].items() if not v]}", file=sys.stderr)


def check_simulation(simulation, base, hashes):
    vps = [vp for vp in simulation["vps"] if vp.get("failure") is None]
    weights = np.array([vp["weight"] for vp in vps])
    worst_value = 0.0
    responses = {t: [] for t in DOSED_TIMES}
    equilibria = []
    kd = []
    kon = []
    for vp in vps:
        p = dict(base, KON=vp["point"][0], KOFF=vp["point"][1])
        eq = complex_at(p, "equilibrium", DOSED_TIMES)
        high = complex_at(p, "dosed_high", DOSED_TIMES, dose=HIGH_DOSE)
        for out in vp["outputs"]:
            expected = eq if out["experiment"] == "equilibrium" else high
            worst_value = max(worst_value, deviation(out["values"], expected))
        for t, h, e in zip(DOSED_TIMES, high, eq):
            responses[t].append(h - e)
        equilibria.append(eq[0])
        kd.append(p["KOFF"] / p["KON"])
        kon.append(p["KON"])
    worst_summary = 0.0
    summaries = []
    for contrast in simulation["contrasts"]:
        t = contrast["time"]
        values = np.array(responses[t])
        mean = float(weights @ values / weights.sum())
        quantiles = [weighted_inverse_cdf(values, weights, q) for q in QUANTILES]
        worst_summary = max(worst_summary, deviation([contrast["mean"]], [mean]))
        worst_summary = max(worst_summary, deviation([q["value"] for q in contrast["quantiles"]], quantiles))
        summaries.append({"time": t, "mean": contrast["mean"], "quantiles": [q["value"] for q in contrast["quantiles"]],
                          "unweighted_mean": float(values.mean())})
    # VPs that hold the same equilibrium (within 0.5 %) and answer the dose differently.
    equilibria = np.array(equilibria)
    early = np.array(responses[DOSED_TIMES[0]])
    order = np.argsort(equilibria)
    pairs, spread = 0, 0.0
    for i, j in zip(order[:-1], order[1:]):
        if abs(equilibria[j] - equilibria[i]) <= 0.005 * equilibria[i]:
            pairs += 1
            spread = max(spread, abs(early[j] - early[i]) / max(abs(early[i]), abs(early[j])))
    return {
        "estimand": simulation["estimand"],
        "vps": len(simulation["vps"]),
        "failed_weight": sum(vp["weight"] for vp in simulation["vps"] if vp.get("failure") is not None),
        "values": worst_value,
        "summaries": worst_summary,
        "contrasts": summaries,
        "threads": {str(k): v for k, v in hashes.items()},
        "baseline_equivalent_pairs": pairs,
        "baseline_equivalent_largest_response_difference": spread,
        "scatter": {"equilibrium": equilibria.tolist(), "early_response": early.tolist(),
                    "log_kon": np.log10(kon).tolist(), "weight": weights.tolist()},
    }


def check_sensitivity(name, result, rows, base, hashes):
    exploration = result["exploration"]
    names = exploration["natural_parameter_names"]
    values, expected = [], []
    for row in rows:
        p = natural_point(base, names, row["natural_values"])
        values.append(row["value"])
        expected.append(float(complex_at(p, "dosed", [1.5])[0]))
    out = {"design": name, "points": len(rows), "values": deviation(values, expected),
           "threads": hashes, "threads_identical": len(set(hashes)) == 1}
    summary = exploration["summaries"][0]
    widths = np.array([hi - lo for _, lo, hi in AXES])
    if name.startswith("morris"):
        reference = morris_reference(rows, expected, widths, "radial" if "radial" in name else "trajectory")
        scale = max(r["mu_star"] for r in reference)
        worst = 0.0
        factors = []
        for factor, ref in zip(summary["factors"], reference):
            for key in ("mu", "mu_star", "sigma"):
                worst = max(worst, abs(factor[key] - ref[key]) / scale)
            factors.append({"id": factor["id"], "mu": factor["mu"], "mu_star": factor["mu_star"],
                            "sigma": factor["sigma"], "reference": ref, "effects": factor["effects_evaluated"]})
        out.update({"statistics": worst, "factors": factors})
    else:
        first, total = sobol_reference(rows, expected, len(AXES))
        worst = 0.0
        indices = []
        for index, f, t in zip(summary["indices"], first, total):
            mine_f = index["first_order"]["mean"] if isinstance(index["first_order"], dict) else index["first_order"]
            mine_t = index["total"]["mean"] if isinstance(index["total"], dict) else index["total"]
            worst = max(worst, abs(mine_f - f), abs(mine_t - t))
            indices.append({"coordinate": index["coordinate"], "first_order": mine_f, "total": mine_t,
                            "reference": [float(f), float(t)]})
        out.update({"statistics": worst, "indices": indices})
    return out


CHECKS = ["values", "weights", "objective", "summaries", "statistics"]


def verdicts(report):
    t = report["tolerances"]
    out = {
        "cohort: every status": not report["cohort"]["status_mismatches"],
        "cohort: outputs": report["cohort"]["values"] <= t["values"],
        "cohort: ledger at 1, 2 and 8 threads": len(set(report["cohort"]["threads"].values())) == 1,
        "zero coverage: refused": report["zero_coverage"]["refused"],
        "simulation: values": report["simulation"]["values"] <= t["values"],
        "simulation: weighted summaries": report["simulation"]["summaries"] <= t["summaries"],
        "simulation: 1 and 8 threads": len(set(report["simulation"]["threads"].values())) == 1,
    }
    for vpop in report["vpops"]:
        for key in ("weights", "optimality", "objective", "summaries"):
            out[f"vpop {vpop['case']}: {key}"] = vpop[key] <= t[key]
        expected = "degenerate" if vpop["case"] == "concentrated" else "weighted"
        out[f"vpop {vpop['case']}: status {expected}"] = vpop["status"] == expected
    for name, s in report["sensitivity"].items():
        out[f"{name}: values"] = s["values"] <= t["values"]
        out[f"{name}: statistics"] = s["statistics"] <= t["statistics"]
        if len(s["threads"]) > 1:
            out[f"{name}: 1 and 8 threads"] = s["threads_identical"]
    return {k: bool(v) for k, v in out.items()}


EXPECTATION = "calibrating on the early dosed response brings the held-out late response closer than the equilibrium alone"


def expectations(report):
    """Perturbation validation, stated before the run. Not a check of MANTRA: a statement about
    what the toy's targets determine, recorded whether or not it is met."""
    late = {v["case"]: next(t for t in v["targets"] if t["id"] == "dosed_late") for v in report["vpops"]
            if v["case"] != "concentrated"}
    return {EXPECTATION: bool(abs(late["with_early_response"]["normalized_residual"])
                              < abs(late["equilibrium_only"]["normalized_residual"]))}


# ---- figures and README ------------------------------------------------------------------------


def figures(root_dir, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    assets = root_dir / ASSETS
    assets.mkdir(parents=True, exist_ok=True)

    # The cohort over its axes, with the analytic boundaries.
    fig, ax = plt.subplots(figsize=(9, 6.5))
    colours = {"accepted": style.TEAL, "implausible": style.ORANGE, "impossible_bounds": style.TEXT_LIGHT}
    labels = {"accepted": "accepted", "implausible": "implausible (a rule)", "impossible_bounds": "outside the constraint"}
    points = report["cohort"]["points"]
    for status in ("impossible_bounds", "implausible", "accepted"):
        chosen = [p for p in points if p["status"] == status]
        ax.scatter([p["KON"] for p in chosen], [p["KOFF"] for p in chosen], s=10, color=colours[status],
                   label=f"{labels[status]} ({len(chosen)})")
    kon = np.geomspace(*BOX["KON"], 200)
    ax.plot(kon, AFFINITY * kon, color=style.TEXT_MUTED, ls="--", lw=1, label=f"KOFF / KON = {AFFINITY:g}")
    grid_kon, grid_koff = np.meshgrid(np.geomspace(*BOX["KON"], 300), np.geomspace(*BOX["KOFF"], 300))
    base = json.loads((root_dir / BINDING).read_text())
    p = {q["id"]: q["value"] for q in base["scientific_model"]["parameters"]}
    p.update(KON=grid_kon, KOFF=grid_koff)
    rules = rules_of(p)
    ax.contour(grid_kon, grid_koff, rules["bound_complex"], levels=[RULES["bound_complex"][0]],
               colors=[style.PURPLE], linewidths=1.2)
    ax.contour(grid_kon, grid_koff, rules["dosed_peak"], levels=[RULES["dosed_peak"][1]],
               colors=[style.BLUE], linewidths=1.2)
    ax.plot([], [], color=style.PURPLE, label=f"equilibrium complex = {RULES['bound_complex'][0]:g} (closed form)")
    ax.plot([], [], color=style.BLUE, label=f"dosed peak = {RULES['dosed_peak'][1]:g} (closed form)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("KON (L/(nmol.h))")
    ax.set_ylabel("KOFF (1/h)")
    ax.set_title(f"Cohort of {report['cohort']['candidates']}: statuses against the closed-form boundaries")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(assets / "cohort.svg")
    plt.close(fig)

    # The weightings: each target's normalized residual, unweighted and weighted.
    cases = [v for v in report["vpops"] if v["case"] != "concentrated"]
    fig, axes = plt.subplots(1, len(cases), figsize=(11, 4), sharey=True)
    for ax, case in zip(axes, cases):
        ids = [t["id"] for t in case["targets"]]
        y = np.arange(len(ids))
        ax.scatter([t["unweighted_normalized_residual"] for t in case["targets"]], y, marker="o",
                   facecolors="none", edgecolors=style.TEXT_MUTED, label="uniform weights")
        cal = [t["split"] == "calibration" for t in case["targets"]]
        res = [t["normalized_residual"] for t in case["targets"]]
        ax.scatter([r for r, c in zip(res, cal) if c], [k for k, c in zip(y, cal) if c], color=style.TEAL,
                   label="VPop: calibration target")
        ax.scatter([r for r, c in zip(res, cal) if not c], [k for k, c in zip(y, cal) if not c], color=style.ORANGE,
                   marker="D", label="VPop: held out")
        ax.axvspan(-2, 2, color=style.TEXT_LIGHT, alpha=0.25, lw=0)
        ax.axvline(0, color=style.TEXT_MUTED, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(ids)
        ax.set_xlabel("(weighted - target) / standard error")
        ax.set_title(f"{case['case'].replace('_', ' ')}: ESS {case['effective_sample_size']:.0f} of {case['accepted']}")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(assets / "vpop.svg")
    plt.close(fig)

    # Baseline-equivalent VPs and the dose.
    s = report["simulation"]["scatter"]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    weight = np.array(s["weight"])
    sc = ax.scatter(s["equilibrium"], s["early_response"], c=s["log_kon"], s=8 + 3000 * weight, cmap="viridis",
                    edgecolors="none")
    fig.colorbar(sc, ax=ax, label="log10 KON")
    ax.set_xlabel("equilibrium complex (nmol/L)")
    ax.set_ylabel(f"response at {DOSED_TIMES[0]:g} h to {HIGH_DOSE:g} nmol (nmol/L)")
    ax.set_title(f"{report['simulation']['baseline_equivalent_pairs']} neighbouring pairs within 0.5 % at baseline; "
                 f"responses differ by up to {100 * report['simulation']['baseline_equivalent_largest_response_difference']:.0f} %"
                 "\nmarker area: the VP's weight", fontsize=9)
    fig.tight_layout()
    fig.savefig(assets / "response.svg")
    plt.close(fig)

    # Morris against the study's own estimator.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axes, ("morris_trajectory", "morris_radial")):
        for colour, factor in zip(style.SERIES, report["sensitivity"][name]["factors"]):
            ax.scatter(factor["mu_star"], factor["sigma"], color=colour, s=40, label=f"{factor['id']} (MANTRA)")
            ax.scatter(factor["reference"]["mu_star"], factor["reference"]["sigma"], color=colour, marker="x", s=80,
                       label=f"{factor['id']} (reference)")
        ax.set_xlabel("mu* (per unit of the axis's range)")
        ax.set_title(name.replace("_", " "))
    axes[0].set_ylabel("sigma")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(assets / "morris.svg")
    plt.close(fig)


def block(report):
    t = report["tolerances"]
    rows = []
    c = report["cohort"]
    rows.append(["cohort", "statuses recomputed from the points", f"{len(c['status_mismatches'])} differ", "none",
                 "yes" if not c["status_mismatches"] else "no"])
    rows.append(["cohort", "accepted outputs", f"{c['values']:.1e}", f"{t['values']:.0e}",
                 "yes" if c["values"] <= t["values"] else "no"])
    rows.append(["cohort", "ledger at 1, 2 and 8 threads", "identical" if len(set(c["threads"].values())) == 1 else "differ",
                 "identical", "yes" if len(set(c["threads"].values())) == 1 else "no"])
    for v in report["vpops"]:
        for key in ("weights", "optimality", "objective", "summaries"):
            rows.append([f"vpop {v['case']}", key, f"{v[key]:.1e}", f"{t[key]:.0e}", "yes" if v[key] <= t[key] else "no"])
        rows.append([f"vpop {v['case']}", "status", v["status"],
                     "degenerate" if v["case"] == "concentrated" else "weighted",
                     "yes" if report["holds"][f"vpop {v['case']}: status "
                                              f"{'degenerate' if v['case'] == 'concentrated' else 'weighted'}"] else "no"])
    z = report["zero_coverage"]
    rows.append(["zero coverage", f"target {z['target']:.3f} above the reachable {z['reachable_maximum']:.3f}",
                 "refused" if z["refused"] else "accepted", "refused", "yes" if z["refused"] else "no"])
    s = report["simulation"]
    rows.append(["simulate --vpop", "VP outputs", f"{s['values']:.1e}", f"{t['values']:.0e}",
                 "yes" if s["values"] <= t["values"] else "no"])
    rows.append(["simulate --vpop", "weighted contrast mean and quantiles", f"{s['summaries']:.1e}",
                 f"{t['summaries']:.0e}", "yes" if s["summaries"] <= t["summaries"] else "no"])
    rows.append(["simulate --vpop", "1 and 8 threads", "identical" if len(set(s["threads"].values())) == 1 else "differ",
                 "identical", "yes" if len(set(s["threads"].values())) == 1 else "no"])
    for name, r in report["sensitivity"].items():
        rows.append([name, "point values", f"{r['values']:.1e}", f"{t['values']:.0e}",
                     "yes" if r["values"] <= t["values"] else "no"])
        rows.append([name, "statistics from the points", f"{r['statistics']:.1e}", f"{t['statistics']:.0e}",
                     "yes" if r["statistics"] <= t["statistics"] else "no"])
        if len(r["threads"]) > 1:
            rows.append([name, "points at 1 and 8 threads", "identical" if r["threads_identical"] else "differ",
                         "identical", "yes" if r["threads_identical"] else "no"])
    late = {v["case"]: next(x for x in v["targets"] if x["id"] == "dosed_late") for v in report["vpops"]
            if v["case"] != "concentrated"}
    expectation_rows = [[case, f"{x['unweighted_normalized_residual']:+.2f}", f"{x['normalized_residual']:+.2f}"]
                        for case, x in late.items()]
    counts = ", ".join(f"{k} {v}" for k, v in c["counts"].items() if v)
    contrast_rows = [[f"{x['time']:g}", f"{x['unweighted_mean']:.4f}", f"{x['mean']:.4f}",
                      " / ".join(f"{q:.4f}" for q in x["quantiles"])] for x in s["contrasts"]]
    morris_rows = []
    for name in ("morris_trajectory", "morris_radial"):
        for f in report["sensitivity"][name]["factors"]:
            morris_rows.append([name.replace("morris_", ""), f["id"], f"{f['mu']:+.4f}", f"{f['mu_star']:.4f}",
                                f"{f['sigma']:.4f}", str(f["effects"])])
    sobol_rows = [[i["coordinate"], f"{i['first_order']:.3f}", f"{i['total']:.3f}"]
                  for i in report["sensitivity"]["saltelli_sobol"]["indices"]]
    lines = [
        f"Recorded at {describe(report)}, MANTRA under `{' '.join(report['flags'])}`. The cohort: {counts}. "
        f"The true population kept {report['truth']['kept']} of {report['truth']['draws']} draws; the targets' "
        f"standard errors stand for a clinical cohort of {report['truth']['clinical_cohort']}.",
        "",
        table(["case", "quantity", "largest deviation or outcome", "tolerance", "holds"],
              ["---", "---", "---:", "---:", "---"], rows),
        "",
        f"Perturbation validation (stated before the run, not a check of MANTRA): {EXPECTATION}: "
        f"**{'met' if report['expectations'][EXPECTATION] else 'not met'}**. The held-out late response "
        "(3 h after the dose), as (value - target) / standard error:",
        "",
        table(["weighting", "uniform weights", "VPop"], ["---", "---:", "---:"], expectation_rows),
        "",
        "![The cohort](assets/cohort.svg)",
        "",
        "![The weightings](assets/vpop.svg)",
        "",
        f"The paired response to {HIGH_DOSE:g} nmol (dosed minus equilibrium, the same VP), under the "
        "`with_early_response` weights (quantiles at " + ", ".join(f"{q:g}" for q in QUANTILES) + "):",
        "",
        table(["time (h)", "uniform mean", "weighted mean", "weighted quantiles"], ["---:", "---:", "---:", "---"],
              contrast_rows),
        "",
        "![Baseline-equivalent VPs answer the dose differently](assets/response.svg)",
        "",
        table(["scheme", "axis", "mu", "mu*", "sigma", "effects"], ["---", "---", "---:", "---:", "---:", "---:"],
              morris_rows),
        "",
        table(["axis", "first order", "total"], ["---", "---:", "---:"], sobol_rows),
        "",
        "![Morris: MANTRA against the study's estimator](assets/morris.svg)",
    ]
    return "\n".join(lines)


def render(root_dir, check):
    report_path = root_dir / REPORT
    readme = root_dir / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "qsp-vpop:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand qsp-vpop`")
        return
    report = json.loads(report_path.read_text())
    assert report["holds"] == verdicts(report), "the verdicts are not the report's numbers"
    assert report["expectations"] == expectations(report), "the expectation is not the report's numbers"
    rendered = replace_block(text, "qsp-vpop", block(report), readme)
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
