#!/usr/bin/env python3
"""Boundary reduction of a population predictive law against independent references (issue #446).

`docs/nlme-model-reduction.md`, phase 1: `mantra-qsp`'s library calls, through the example driver
`population_reduction`, on three models. Everything they are compared with is computed here, from
closed-form predictions, by numpy and scipy:

1. A linear mixed model with irregular records and a correlated intercept and slope. Its law is
   Gaussian exactly. The reference geodesic is the Levi-Civita one: the closed-form law's tangents by
   complex steps, the metric's derivatives by an eighth-order rule, and scipy's DOP853.
2. `y = BASE + GAIN eta^2 + e`, whose derivative in `eta` is zero at zero: the first-order law
   does not see the effect. The marginal law is a one-dimensional integral.
3. A two-compartment intravenous bolus with correlated random effects on CL and V1 and a weak
   distribution clearance. The child has none. The parent's and each child's marginal laws are
   integrated on a grid of the two effects and compared on the held-out regimens.

The settings, gates and criteria are `fixtures/protocol.json`, committed before the scored run.

    nlme_model_reduction.py [ROOT] --mode smoke|full            run, write the report, figure, page
    nlme_model_reduction.py [ROOT] --mode smoke|full --check    check the page against the report
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

LAYER = Path("validation/nlme_model_reduction")
STEM = "nlme_model_reduction"
RECIPE = "on-demand nlme-model-reduction"
TITLE = "Boundary reduction of a population predictive law"
DRIVER = "target/debug/examples/population_reduction"


def read(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------------------------
# The driver


def job(folder, protocol, name, threads, tight=False):
    case = protocol["cases"][name]
    request = json.loads(json.dumps(protocol["request"]))
    request.update(discovery=case["templates"], real_scales=case["real_scales"])
    if case["held"]:
        request["held"] = {"schema_version": "mantra.held-parameter-request/v1alpha1",
                           "held": [{"kind": "parameter", "id": h} for h in case["held"]]}
    if tight:
        request["trace"]["relative_tolerance"] /= 10
        request["trace"]["absolute_tolerance"] /= 10
        request["field"]["stencil_step"] /= 2
    return {"model": str(folder / case["model"]), "discovery": str(folder / case["discovery"]),
            "validation": str(folder / case["validation"]), "request": request,
            "limits": case["limits"], "gates": case["gates"], "threads": threads,
            "solver": protocol["solver"]}


def run(driver, tmp, name, declared):
    source, out = tmp / f"{name}.job.json", tmp / f"{name}.out.json"
    source.write_bytes(json.dumps(declared).encode())
    done = subprocess.run([str(driver), str(source), str(out)], capture_output=True, text=True,
                          timeout=900)
    if done.returncode:
        raise SystemExit(f"{name}: the driver failed: {done.stderr[-2000:]}")
    return out.read_bytes()


# ---------------------------------------------------------------------------------------------
# Closed-form predictions. Parameters are natural values by name; `L` is the effects' factor.


def templates_of(path):
    subjects = {}
    for r in read(path)["records"]:
        s = subjects.setdefault(r["subject"], {"doses": [], "times": []})
        if r["kind"] == "dose":
            s["doses"].append((r["time"], r["amount"]))
        else:
            s["times"].append(r["time"])
    return subjects


def two_compartment(cl, v1, q, v2, template):
    k10, k12, k21 = cl / v1, q / v1, q / v2
    total = k10 + k12 + k21
    root = np.sqrt(total * total - 4 * k10 * k21)
    fast, slow = (total + root) / 2, (total - root) / 2
    out = []
    for t in template["times"]:
        value = 0.0
        for start, amount in template["doses"]:
            if start <= t:
                s = t - start
                value = value + amount / v1 / (fast - slow) * (
                    (fast - k21) * np.exp(-fast * s) + (k21 - slow) * np.exp(-slow * s))
        out.append(value)
    return np.array(out)


def one_compartment(cl, v1, template):
    return np.array([sum(amount / v1 * np.exp(-cl / v1 * (t - start))
                         for start, amount in template["doses"] if start <= t)
                     for t in template["times"]])


def predict(model, p, eta, template):
    """The individual prediction at the random effects `eta` (one entry per latent effect)."""
    if model == "linear":
        return p["A"] + eta[0] + (p["B"] + eta[1]) * np.array(template["times"])
    if model == "linear_merged":
        t = np.array(template["times"])
        return p["A"] + eta[0] + (p["B"] + p["SLOPE_LOADING"] * eta[0]) * t
    if model == "square":
        return (p["BASE"] + p["GAIN"] * eta[0] * eta[0]) * np.ones(len(template["times"]))
    if model == "square_none":
        return p["BASE"] * np.ones(len(template["times"]))
    if model == "pk":
        return two_compartment(p["CL"] * np.exp(eta[0]), p["V1"] * np.exp(eta[1]), p["Q"],
                               p["V2"], template)
    if model == "pk_child":
        return one_compartment(p["CL"] * np.exp(eta[0]), p["V1"] * np.exp(eta[1]), template)
    if model == "pk_no_volume":
        return one_compartment(p["CL"] * np.exp(eta[0]), p["V1"], template)
    raise ValueError(model)


# Each model's chart: the coordinates in the package's order, and how they read.
FIXED = {"linear": ["A", "B"], "linear_merged": ["A", "B", "SLOPE_LOADING"], "square": ["BASE"],
         "square_none": ["BASE"], "pk": ["log_CL", "log_V1", "log_Q"],
         "pk_child": ["log_CL", "log_V1"], "pk_no_volume": ["log_CL", "log_V1"]}
EFFECTS = {"linear": 2, "linear_merged": 1, "square": 1, "square_none": 0, "pk": 2, "pk_child": 2,
           "pk_no_volume": 1}
CONSTANTS = {"square": {"GAIN": 0.6}, "pk": {"V2": 30.0}}


def unpack(model, c):
    """`(parameters, sigma, L)` at chart coordinates `c` (`[fixed; ln sigma; log-Cholesky]`)."""
    fixed, q = FIXED[model], EFFECTS[model]
    p = dict(CONSTANTS.get(model, {}))
    for name, value in zip(fixed, c):
        p[name.removeprefix("log_")] = np.exp(value) if name.startswith("log_") else value
    rest = c[len(fixed) + 1:]
    lower = np.zeros((q, q), dtype=np.asarray(c).dtype)
    k = 0
    for i in range(q):
        for j in range(i + 1):
            lower[i, j] = np.exp(rest[k]) if i == j else rest[k]
            k += 1
    return p, np.exp(c[len(fixed)]), lower


def eta_jacobian(model, p, template):
    """An eighth-order central rule, which stays complex-analytic in the parameters."""
    q, h = EFFECTS[model], 1e-2
    columns = []
    for k in range(q):
        total = 0.0
        for m, w in ((1, 4 / 5), (2, -1 / 5), (3, 4 / 105), (4, -1 / 280)):
            e = np.zeros(q)
            e[k] = m * h
            total = total + w * (predict(model, p, e, template) - predict(model, p, -e, template))
        columns.append(total / h)
    n = len(template["times"])
    return np.array(columns).T if q else np.zeros((n, 0))


def law(model, c, template):
    c = np.asarray(c)
    p, sigma, lower = unpack(model, c)
    mean = predict(model, p, np.zeros(max(EFFECTS[model], 2)), template)
    z = eta_jacobian(model, p, template) @ lower
    return mean, z @ z.T + sigma * sigma * np.eye(len(mean))


def tangents(model, c, template):
    """Whitened rows of the law's derivative, whose Gram matrix is the full information."""
    c = np.asarray(c, dtype=float)
    mean, cov = law(model, c, template)
    factor = np.linalg.cholesky(cov)
    n = len(mean)
    lower = [(i, j) for i in range(n) for j in range(i + 1)]
    columns = []
    for a in range(len(c)):
        step = c.astype(complex)
        step[a] += 1e-30j
        dm, dv = (x.imag / 1e-30 for x in law(model, step, template))
        s = np.linalg.solve(factor, np.linalg.solve(factor, dv).T)
        columns.append(np.concatenate([
            np.linalg.solve(factor, dm),
            [s[i, j] / np.sqrt(2) if i == j else s[i, j] for i, j in lower]]))
    return np.array(columns).T


def design_rows(model, c, templates, weights, units):
    return np.vstack([np.sqrt(w) * tangents(model, np.asarray(c), t) * units
                      for t, w in zip(templates, weights)])


def kl(a, b):
    (m0, v0), (m1, v1) = a, b
    l0, l1 = np.linalg.cholesky(v0), np.linalg.cholesky(v1)
    m = np.linalg.solve(l1, l0)
    e = np.linalg.solve(l1, m0 - m1)
    return 0.5 * ((m * m).sum() + e @ e - len(m0)) - np.log(np.diag(m)).sum()


# ---------------------------------------------------------------------------------------------
# Checks of the first-order part


def chart_of(trace):
    units = np.array([c["unit"] for c in trace["chart"]])
    return units, np.array([c["anchor"] for c in trace["chart"]]) * units


def law_errors(model, c, templates, laws, units):
    """The largest relative error of the driver's means, covariances and informations."""
    worst_law = worst_information = 0.0
    for declared in laws:
        t = templates[declared["subject"]]
        mean, cov = law(model, c, t)
        scale = np.sqrt(np.diag(cov).max())
        worst_law = max(worst_law, np.abs(mean - declared["mean"]).max() / scale,
                        np.abs(cov - declared["covariance"]).max() / scale**2)
        if units is not None:
            rows = tangents(model, c, t) * units
            info = rows.T @ rows
            worst_information = max(worst_information, np.abs(
                info - np.array(declared["information"])).max() / np.abs(info).max())
    return worst_law, worst_information


def path_errors(model, branch, templates, weights, units):
    """MANTRA's singular values at every path point against the closed form's there."""
    worst, first, last = 0.0, None, None
    for point in branch["branch"]["points"]:
        c = np.array(point["coordinates"]) * units
        s = np.linalg.svd(design_rows(model, c, templates, weights, units), compute_uv=False)
        worst = max(worst, np.abs(s - point["singular_values"]).max() / s[0])
        first, last = (s if first is None else first), s
    return worst, last[-1] / first[-1]


def reference_metric(model, x, templates, weights, units):
    """`G` of the closed-form law and its derivatives by an eighth-order rule."""
    rows = design_rows(model, x * units, templates, weights, units)
    g = rows.T @ rows
    d = np.zeros((len(x),) * 3)
    h = 0.02
    for l in range(len(x)):
        for m, w in ((1, 4 / 5), (2, -1 / 5), (3, 4 / 105), (4, -1 / 280)):
            for sign in (1, -1):
                y = x.copy()
                y[l] += sign * m * h
                r = design_rows(model, y * units, templates, weights, units)
                d[l] += sign * w * (r.T @ r) / h
    return g, d


def geodesic_error(model, trace, branch, templates, weights, units):
    """The largest coordinate difference, in chart units, from the Levi-Civita path."""
    points = branch["branch"]["points"]
    p = len(units)

    def rhs(_, y):
        x, v = y[:p], y[p:]
        g, d = reference_metric(model, x, templates, weights, units)
        # Gamma_l = d_i g_lj v^i v^j - 1/2 d_l g_ij v^i v^j
        lowered = np.einsum("ilj,i,j->l", d, v, v) - 0.5 * np.einsum("lij,i,j->l", d, v, v)
        return np.concatenate([v, -np.linalg.solve(g, lowered)])

    x0 = np.array(points[0]["coordinates"])
    v0 = np.array(trace["anchor"]["weakest_direction"])
    v0 = v0 if branch["branch"]["sign"] == "plus" else -v0
    times = np.array([q["time"] for q in points])
    # A path starts at unit metric speed, so its parameter is its length.
    g, _ = reference_metric(model, x0, templates, weights, units)
    v0 = v0 / np.sqrt(v0 @ g @ v0)
    solved = solve_ivp(rhs, (0, times[-1]), np.concatenate([x0, v0]), method="DOP853",
                       rtol=1e-9, atol=1e-11, t_eval=times)
    if not solved.success:
        return None
    return float(np.abs(solved.y[:p].T - [q["coordinates"] for q in points]).max())


def child_coordinates(model, projection):
    """The calibrated child's chart coordinates, `[fixed; ln sigma; log-Cholesky]`."""
    return np.array([np.log(c["value"]) if c["name"].startswith("log_") else c["value"]
                     for c in projection["coordinates"]])


def projection_check(parent, c, child, templates, weights, start, found):
    """scipy's own minimum of the weighted forward divergence from the child's limit values."""
    full = [law(parent, c, t) for t in templates]

    def cost(x):
        try:
            return sum(w * kl(f, law(child, x, t)) for w, f, t in zip(weights, full, templates))
        except np.linalg.LinAlgError:
            return np.inf

    best = minimize(cost, start, method="BFGS", options={"gtol": 1e-9})
    best = minimize(cost, best.x, method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-15, "maxiter": 20000, "maxfev": 20000})
    return {"divergence": float(best.fun), "divergence_at_mantra": float(cost(found)),
            "largest_coordinate_difference": float(np.abs(best.x - found).max())}


# ---------------------------------------------------------------------------------------------
# The marginal law, by quadrature


def effect_grid(q, half_width, nodes):
    w = np.linspace(-half_width, half_width, nodes)
    weight = np.exp(-w * w / 2) / np.sqrt(2 * np.pi) * (w[1] - w[0])
    if q == 0:
        return np.zeros((0, 1)), np.ones(1)
    if q == 1:
        return w[None, :], weight
    a, b = np.meshgrid(w, w, indexing="ij")
    return np.stack([a.ravel(), b.ravel()]), np.outer(weight, weight).ravel()


def individual(model, p, eta, template):
    """Predictions over a grid of effects: records by nodes."""
    out = predict_grid(model, p, eta, template)
    return np.broadcast_to(out, (len(template["times"]), max(eta.shape[1], 1)))


def predict_grid(model, p, eta, template):
    rows = []
    for i in range(len(template["times"])):
        one = {"doses": template["doses"], "times": [template["times"][i]]}
        rows.append(np.broadcast_to(predict(model, p, eta, one).reshape(1, -1)
                                    if model.startswith("pk") else
                                    np.atleast_1d(scalar(model, p, eta)).reshape(1, -1),
                                    (1, eta.shape[1])))
    return np.vstack(rows)


def scalar(model, p, eta):
    if model == "square":
        return p["BASE"] + p["GAIN"] * eta[0] ** 2
    return np.array([p["BASE"]])


class Marginal:
    """The records' marginal law at `c`: a mixture of the residual's normal over the effects."""

    def __init__(self, model, c, template, settings):
        p, self.sigma, lower = unpack(model, np.asarray(c, dtype=float))
        w, self.weight = effect_grid(EFFECTS[model], settings["half_width"], settings["nodes"])
        eta = lower @ w if EFFECTS[model] else np.zeros((1, 1))
        # The dropped nodes hold less than 1e-9 of the prior in all.
        kept = self.weight > 1e-15
        self.f, self.weight = individual(model, p, eta, template)[:, kept], self.weight[kept]

    def moments(self):
        mean = self.f @ self.weight
        centred = self.f - mean[:, None]
        return mean, (centred * self.weight) @ centred.T + self.sigma**2 * np.eye(len(mean))

    def density(self, i, y, scale=1.0, at=slice(None)):
        s = self.sigma * scale
        z = (y[:, None] - self.f[i][at][None, :]) / s
        return np.exp(-z * z / 2) / (np.sqrt(2 * np.pi) * s)

    def marginal(self, i, y, scale=1.0):
        return np.concatenate([self.density(i, part, scale) @ self.weight
                               for part in np.array_split(y, len(y) // 200 + 1)])

    def pair(self, i, j, yi, yj):
        return sum((self.density(i, yi, at=part) * self.weight[part]) @ self.density(j, yj, at=part).T
                   for part in np.array_split(np.arange(len(self.weight)), 16))


def grid_of(laws, i, step, reach=None):
    """Points over both laws' support at `step` residual SDs, or within `reach` SDs of the mean."""
    sigma = min(l.sigma for l in laws)
    low = min(l.f[i].min() - 10 * l.sigma for l in laws)
    high = max(l.f[i].max() + 10 * l.sigma for l in laws)
    if reach:
        mean, cov = laws[0].moments()
        sd = np.sqrt(cov[i, i])
        low, high = max(low, mean[i] - reach * sd), min(high, mean[i] + reach * sd)
    return np.linspace(low, high, int(np.ceil((high - low) / (step * sigma))) + 1)


def divergence_on(p, q, step):
    keep = p > 1e-290
    return float((p[keep] * np.log(p[keep] / np.maximum(q[keep], 1e-300))).sum() * step)


def cumulative(y, density, fine):
    """The distribution function on `fine`, from the density's spline."""
    return CubicSpline(y, density).antiderivative()(fine)


def compare_marginals(full, child, gates, settings):
    """Record by record, the dependence, and the joint law of the first and last record."""
    rows = []
    m0, v0 = full.moments()
    m1, v1 = child.moments()
    sd = np.sqrt(np.diag(v0))
    mass = 0.0
    for i in range(len(m0)):
        y = grid_of([full, child], i, settings["record_step"])
        a, b = full.marginal(i, y), child.marginal(i, y)
        mass = max(mass, abs(a.sum() * (y[1] - y[0]) - 1))
        fine = np.linspace(y[0], y[-1], 20 * len(y))
        below_a, below_b = cumulative(y, a, fine), cumulative(y, b, fine)
        cut = np.interp(gates["tail"], below_a, fine)
        rows.append({
            "kl": divergence_on(a, b, y[1] - y[0]),
            "quantile_error_sd": max(float(abs(np.interp(q, below_a, fine) - np.interp(q, below_b, fine)))
                                     / sd[i] for q in gates["quantiles"]),
            "tail_error": abs(float(np.interp(cut, fine, below_b)) - gates["tail"])})
    last = len(m0) - 1
    yi, yj = (grid_of([full, child], i, settings["pair_step"], settings["pair_reach"])
              for i in (0, last))
    joint = divergence_on(full.pair(0, last, yi, yj), child.pair(0, last, yi, yj),
                          (yi[1] - yi[0]) * (yj[1] - yj[0]))
    correlation = np.abs(v0 / np.outer(sd, sd)
                         - v1 / np.sqrt(np.outer(np.diag(v1), np.diag(v1)))).max()
    out = {"kl": max(r["kl"] for r in rows), "pair_kl": joint,
           "quantile_error_sd": max(r["quantile_error_sd"] for r in rows),
           "tail_error": max(r["tail_error"] for r in rows),
           "correlation_error": float(correlation), "mass_error": mass}
    out["passed"] = bool(
        out["kl"] <= gates["max_kl"] and out["pair_kl"] <= gates["max_pair_kl"]
        and out["quantile_error_sd"] <= gates["max_quantile_error_sd"]
        and out["tail_error"] <= gates["max_tail_error"]
        and out["correlation_error"] <= gates["max_correlation_error"])
    return out


def law_against_marginal(model, c, template, settings):
    """How far the first-order law itself is from the marginal law it stands for."""
    exact = Marginal(model, c, template, settings)
    mean, cov = exact.moments()
    m, v = law(model, np.asarray(c, dtype=float), template)
    sd = np.sqrt(np.diag(cov))
    worst = 0.0
    for i in range(len(m)):
        y = grid_of([exact], i, settings["record_step"])
        s = np.sqrt(v[i, i])
        q = np.exp(-((y - m[i]) / s) ** 2 / 2) / (np.sqrt(2 * np.pi) * s)
        worst = max(worst, divergence_on(exact.marginal(i, y), q, y[1] - y[0]))
    return {"mean_error_sd": float(np.abs((m - mean) / sd).max()),
            "log_sd_ratio": float(np.abs(np.log(np.sqrt(np.diag(v)) / sd)).max()),
            "record_kl": worst}


def squared_section(c, template, settings):
    """The `eta^2` model. The records are exchangeable given the effect, so their mean, with
    standard error `sigma / sqrt(n)`, carries the whole divergence."""
    n = len(template["times"])
    fine = dict(settings, nodes=20 * settings["nodes"] + 1)
    full = Marginal("square", c, template, fine)
    root = 1 / np.sqrt(n)
    y = np.linspace(c[0] - 12 * full.sigma * root, c[0] + 45.0, 24001)
    step = y[1] - y[0]

    def density(l):
        return l.marginal(0, y, root)

    p = density(full)
    # The child without the effect is one normal, the same under both laws.
    s = full.sigma * root
    log_none = -((y - c[0]) / s) ** 2 / 2 - np.log(np.sqrt(2 * np.pi) * s)
    keep = p > 1e-290
    lost = float((p[keep] * (np.log(p[keep]) - log_none[keep])).sum() * step)
    mean = float((p * y).sum() * step)
    sd = float(np.sqrt((p * (y - mean) ** 2).sum() * step))
    log_gauss = -((y - mean) / sd) ** 2 / 2 - np.log(np.sqrt(2 * np.pi) * sd)
    matched = float((p[keep] * (np.log(p[keep]) - log_gauss[keep])).sum() * step)
    above = y > mean + 3 * sd
    h = 1e-3
    up, down = (density(Marginal("square", [*c[:2], c[2] + d], template, fine)) for d in (h, -h))
    safe = p > 1e-200
    score = (up[safe] - down[safe]) / (2 * h) / p[safe]
    return {"mass_error": abs(float(p.sum() * step) - 1), "divergence_of_no_effect": lost,
            "root_information_of_effect": float(np.sqrt((score**2 * p[safe]).sum() * step)),
            "mean": mean, "sd": sd, "matched_gaussian_divergence": matched,
            "tail_beyond_3_sd": float(p[above].sum() * step),
            "matched_gaussian_tail": float(np.exp(log_gauss[above]).sum() * step)}


# ---------------------------------------------------------------------------------------------
# The study

PARENTS = {"linear_mixed": "linear", "eta_squared": "square", "two_compartment": "pk"}
CHILDREN = {("linear_mixed", "merged"): "linear_merged",
            ("eta_squared", "no_effect"): "square_none",
            ("two_compartment", "no_distribution"): "pk_child",
            ("two_compartment", "no_volume_variability"): "pk_no_volume"}


def limit_start(child, c):
    """The child at the limit itself, from the parent's coordinates."""
    if child == "linear_merged":
        a, b, s, l11, l21, _ = c
        return np.array([a, b, l21 / np.exp(l11), s, l11])
    if child == "square_none":
        return np.array(c[:2])
    keep = [0, 1, 3, 4, 5, 6] if child == "pk_child" else [0, 1, 3, 4]
    return np.array(c)[keep]


def branch_row(b, vanishing):
    q = b["branch"]
    end = q["points"][-1] if q["points"] else None
    refinement = q.get("refinement")
    return {"sign": q["sign"], "outcome": q["outcome"], "stop": b["stop"], "detail": q["detail"],
            "accepted_steps": q["accepted_steps"], "rejected_steps": q["rejected_steps"],
            "length": q["length"], "speed_drift": q["max_speed_drift"],
            "stencil_error": b["max_stencil_error"],
            "displacement": end and end["displacement"],
            "refined_length": refinement and refinement["length"],
            "moved": [m for m in b["movement"] if m["direction"] != "finite"],
            "vanishing": vanishing in [m["label"] for m in b["movement"]
                                       if m["direction"] == "vanishing"],
            "path": [[p["time"], p["singular_values"][-1], p["displacement"]]
                     for p in q["points"]]}


def case_section(root, driver, tmp, protocol, name, smoke):
    folder = root / LAYER / "fixtures"
    case, criteria = protocol["cases"][name], protocol["criteria"]
    settings = protocol["quadrature"]["smoke" if smoke else "full"]
    threads = criteria["threads"][:2] if smoke else criteria["threads"]
    outputs = [run(driver, tmp, f"{name}-{n}", job(folder, protocol, name, n)) for n in threads]
    out = json.loads(outputs[0])
    trace, model = out["trace"], PARENTS[name]
    units, c = chart_of(trace)
    discovery = templates_of(folder / case["discovery"])
    held_out = templates_of(folder / case["validation"])
    designs = [discovery[t["subject"]] for t in case["templates"]]
    weights = [t["weight"] for t in case["templates"]]
    law_error, information_error = law_errors(model, c, discovery, out["discovery_laws"], units)
    held_error, held_information = law_errors(model, c, held_out, out["validation_laws"], units)
    section = {"threads": threads, "identical_across_threads": len(set(outputs)) == 1,
               "coordinates": [x["label"] for x in trace["chart"]],
               "anchor": trace["anchor"], "gram_disagreement": trace["gram_disagreement"],
               "comparator": trace["comparator"],
               "law_error": max(law_error, held_error),
               "information_error": max(information_error, held_information), "branches": [],
               "limits": {}}
    for b in trace["branches"]:
        row = branch_row(b, case["vanishing"])
        if b["branch"]["points"]:
            row["path_error"], row["reference_decline"] = path_errors(
                model, b, designs, weights, units)
            if row["outcome"] == "boundary_candidate":
                row["geodesic_error"] = geodesic_error(model, trace, b, designs, weights, units)
        section["branches"].append(row)
    if case["vanishing"] and not smoke:
        tight = json.loads(run(driver, tmp, f"{name}-tight",
                               dict(job(folder, protocol, name, 2, tight=True), limits={})))
        section["tighter"] = [branch_row(b, case["vanishing"]) for b in tight["trace"]["branches"]]
        for row, b, base in zip(section["tighter"], tight["trace"]["branches"],
                                trace["branches"]):
            if b["branch"]["points"] and base["branch"]["points"]:
                ends = [design_rows(model, np.array(x["branch"]["points"][-1]["coordinates"])
                                    * units, designs, weights, units) for x in (b, base)]
                u = [np.linalg.svd(e)[2][-1] for e in ends]
                row["cosine"] = float(abs(u[0] @ u[1]))
    for limit, found in out["limits"].items():
        reduction = found["reduction"]
        candidate = reduction["candidate"]
        row = {"valid": candidate["valid"], "refusals": candidate["refusals"],
               "parameters": [candidate["parent"]["free_parameters"],
                              (candidate.get("child") or {}).get("free_parameters")],
               "approach": reduction.get("approach"), "projection": reduction.get("projection"),
               "contexts": {}}
        section["limits"][limit] = row
        if not found["gates"]:
            continue
        child = CHILDREN[name, limit]
        x = child_coordinates(child, reduction["projection"])
        row["reference_projection"] = projection_check(
            model, c, child, designs, weights, limit_start(child, c), x)
        row["child_law_error"] = law_errors(child, x, held_out, found["laws"], None)[0]
        for context in found["gates"]["contexts"]:
            entry = {"status": context["status"], "requested": context["requested"],
                     "templates": []}
            for t in context["templates"]:
                template = held_out[t["subject"]]
                item = {"subject": t["subject"], "status": t["status"],
                        **{k: t.get(k) for k in ("kl", "mean_error", "log_sd_ratio",
                                                 "correlation_error")},
                        "reference_kl": float(kl(law(model, c, template), law(child, x, template)))}
                if name == "two_compartment":
                    laws = [Marginal(m, y, template, settings) for m, y in ((model, c), (child, x))]
                    item["marginal"] = compare_marginals(*laws, protocol["marginal_gates"], settings)
                    half = dict(settings, nodes=(settings["nodes"] - 1) // 2 + 1)
                    coarse = compare_marginals(
                        *(Marginal(m, y, template, half) for m, y in ((model, c), (child, x))),
                        protocol["marginal_gates"], settings)
                    # Each change over the larger of the value and its gate.
                    gates = protocol["marginal_gates"]
                    item["marginal"]["refinement"] = max(
                        abs(item["marginal"][k] - coarse[k])
                        / max(item["marginal"][k], gates[f"max_{k}"])
                        for k in ("kl", "pair_kl", "quantile_error_sd", "tail_error",
                                  "correlation_error"))
                entry["templates"].append(item)
            row["contexts"][context["name"]] = entry
    if name == "two_compartment":
        section["first_order_against_marginal"] = {
            s: law_against_marginal(model, c, t, settings)
            for s, t in {**discovery, **held_out}.items()}
    if name == "eta_squared":
        section["marginal"] = squared_section(c, designs[0], settings)
    return section


def checks(report, protocol):
    """Every criterion with what was found; a failure is recorded, never dropped."""
    k, rows = protocol["criteria"], []

    def add(case, name, value, bound, ok):
        rows.append({"case": case, "check": name, "value": value, "bound": bound,
                     "passed": bool(ok)})

    def at_most(case, name, value, bound):
        add(case, name, value, bound, value is not None and value <= bound)

    for case, s in report["cases"].items():
        add(case, "same bytes at every thread count", s["threads"], "identical",
            s["identical_across_threads"])
        at_most(case, "mean and covariance", s["law_error"], k["law_relative"])
        at_most(case, "information", s["information_error"], k["information_relative"])
        candidates = [b for b in s["branches"] if b["outcome"] == "boundary_candidate"]
        for b in s["branches"]:
            if "path_error" in b:
                at_most(case, f"singular values along the {b['sign']} branch", b["path_error"],
                        k["path_singular_values"])
        for b in candidates:
            at_most(case, "the boundary branch against the Levi-Civita path", b["geodesic_error"],
                    k["geodesic_coordinates"])
            at_most(case, "decline at the boundary, by the closed form", b["reference_decline"],
                    0.02 * k["boundary_decline_slack"])
        if protocol["cases"][case]["vanishing"]:
            add(case, "one boundary, along the declared coordinate", len(candidates), 1,
                len(candidates) == 1 and candidates[0]["vanishing"])
        else:
            add(case, "no boundary", len(candidates), 0, not candidates)
            add(case, "false null named by the comparator", s["comparator"]["false_null"], True,
                s["comparator"]["false_null"])
            at_most(case, "quadrature mass", s["marginal"]["mass_error"], k["quadrature_mass"])
        for b, t in zip(s["branches"], s.get("tighter", [])):
            if b["outcome"] == "boundary_candidate":
                add(case, "tighter trace: same outcome and direction", t.get("cosine"),
                    k["stability_cosine"], t["outcome"] == b["outcome"]
                    and t["cosine"] >= k["stability_cosine"])
                at_most(case, "tighter trace: relative change of length",
                        abs(t["length"] / b["length"] - 1), k["stability_length_relative"])
        for limit, expected in protocol["cases"][case]["expected"].items():
            found = s["limits"][limit]
            add(case, f"{limit}: valid candidate", found["valid"], expected["valid"],
                found["valid"] == expected["valid"])
            if "reference_projection" in found:
                r = found["reference_projection"]
                at_most(case, f"{limit}: calibration against scipy",
                        r["largest_coordinate_difference"], k["projection_coordinates"])
                at_most(case, f"{limit}: child's laws", found["child_law_error"],
                        k["law_relative"])
            for context, status in expected.items():
                if context == "valid":
                    continue
                entry = found["contexts"][context]
                add(case, f"{limit}: {context} context", entry["status"], status,
                    entry["status"] == status)
                at_most(case, f"{limit}: {context} divergences",
                        max(abs(t["kl"] - t["reference_kl"]) for t in entry["templates"]),
                        k["gate_divergence_absolute"])
                refined = [t["marginal"] for t in entry["templates"] if "marginal" in t]
                if refined:
                    at_most(case, f"{limit}: {context} quadrature mass",
                            max(m["mass_error"] for m in refined), k["quadrature_mass"])
                    at_most(case, f"{limit}: {context} quadrature refinement",
                            max(m["refinement"] for m in refined), k["quadrature_refinement"])
    return rows


def number(value):
    if value is None:
        return "none"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ", ".join(map(str, value)) if isinstance(value, list) else str(value)
    if isinstance(value, int):
        return str(value)
    return f"{value:.3g}"


def word(value):
    return str(value).replace("_", " ")


def findings(report):
    """What the numbers say, each sentence written from them."""
    square = report["cases"]["eta_squared"]
    m = square["marginal"]
    kl = square["limits"]["no_effect"]["contexts"]["design"]["templates"][0]["kl"]
    out = ["**Findings.**", "",
           "- *A false null.* Without its random effect the eta-squared model loses "
           f"{number(kl)} under the first-order law, and its gates accept the child. Under the "
           f"marginal law the loss is {number(m['divergence_of_no_effect'])}. A Gaussian with the "
           "marginal law's own mean and variance still loses "
           f"{number(m['matched_gaussian_divergence'])}, and holds "
           f"{number(m['matched_gaussian_tail'])} beyond 3 SD where the marginal law holds "
           f"{number(m['tail_beyond_3_sd'])}."]
    pk = report["cases"].get("two_compartment")
    if not pk:
        return out
    rows = [t for f in pk["limits"].values() for e in f["contexts"].values()
            for t in e["templates"]]
    agree = sum((t["status"] == "passed") == t["marginal"]["passed"] for t in rows)
    matched = pk["limits"]["no_distribution"]["contexts"]["matched"]["templates"]
    # On a template of two records the pair divergence is the joint law's, as the gate's is.
    two = next(t for t in matched if t["subject"] == "dose_400_sparse")
    own = [v["record_kl"] for v in pk["first_order_against_marginal"].values()]
    unfinished = [b for b in pk["branches"] if b["outcome"] != "boundary_candidate"]
    return out + [
        "- *The compiled child without distribution* is accepted on the matched regimens and "
        "rejected on the late and repeated ones. The control without the volume's variability is "
        f"rejected on both. The marginal laws give the same verdict on {agree} of {len(rows)} "
        "template rows.",
        "- *The first-order divergence can be far too small.* On the two-record template "
        f"`{two['subject']}` it is {number(two['kl'])}; the marginal laws' is "
        f"{number(two['marginal']['pair_kl'])}. Both are below the gate.",
        "- *The first-order law is itself an approximation as large as the gate.* The parent's law "
        f"differs from its own marginal law by {number(min(own))} to {number(max(own))} on a single "
        "record. The child's gate of 0.02 compares two laws with the same error, and says nothing "
        "about that error.",
        *(f"- *The {b['sign']} branch has no result.* It stopped at length {number(b['length'])}: "
          f"{word(b['stop'])}. No boundary is claimed there." for b in unfinished)]


def blocks(report, protocol):
    out = [f"Computed at {describe(report)}, mode `{report['mode']}`.", "", *findings(report), "",
           "**Branches.**", ""]
    out.append(table(
        ["model", "branch", "outcome", "stop", "went to a limit", "steps", "length",
         "speed drift", "stencil error"], [":--"] * 5 + ["--:"] * 4,
        [[word(case), b["sign"], word(b["outcome"]), word(b["stop"]),
          ", ".join(f"`{m['label']}` {m['direction']}" for m in b["moved"]) or "none",
          str(b["accepted_steps"]), number(b["length"]), number(b["speed_drift"]),
          number(b["stencil_error"])]
         for case, s in report["cases"].items() for b in s["branches"]]))
    out += ["", "**Children, by the first-order law's gates.** The largest value over a context's "
            "templates.", ""]
    rows = []
    for case, s in report["cases"].items():
        for limit, found in s["limits"].items():
            head = [word(case), word(limit), " to ".join(number(x) for x in found["parameters"])]
            if not found["contexts"]:
                rows.append(head + ["none", "refused", "", "", "", ""])
            for name, entry in found["contexts"].items():
                worst = [max((t[k] or 0.0) for t in entry["templates"])
                         for k in ("kl", "mean_error", "log_sd_ratio", "correlation_error")]
                rows.append(head + [name, word(entry["status"]), *map(number, worst)])
    out.append(table(["model", "limit", "free parameters", "context", "gate", "divergence",
                      "mean error (SD)", "log SD ratio", "correlation error"],
                     [":--"] * 5 + ["--:"] * 4, rows))
    pk = report["cases"].get("two_compartment")
    if pk:
        out += ["", "**The same children, by quadrature of the marginal laws.**", ""]
        rows = []
        for limit, found in pk["limits"].items():
            for name, entry in found["contexts"].items():
                for t in entry["templates"]:
                    m = t["marginal"]
                    rows.append([word(limit), name, f"`{t['subject']}`", t["status"],
                                 "passed" if m["passed"] else "failed", number(m["kl"]),
                                 number(m["pair_kl"]), number(m["quantile_error_sd"]),
                                 number(m["tail_error"]), number(m["correlation_error"])])
        out.append(table(["limit", "context", "template", "first-order gate", "marginal gate",
                          "record divergence", "pair divergence", "quantile error (SD)",
                          "tail error", "correlation error"], [":--"] * 5 + ["--:"] * 5, rows))
        out += ["", "**The first-order law of the parent against its own marginal law.**", ""]
        out.append(table(["template", "mean error (SD)", "log SD ratio", "record divergence"],
                         [":--"] + ["--:"] * 3,
                         [[f"`{s}`", number(v["mean_error_sd"]), number(v["log_sd_ratio"]),
                           number(v["record_kl"])]
                          for s, v in pk["first_order_against_marginal"].items()]))
    square = report["cases"]["eta_squared"]
    m = square["marginal"]
    weakest = square["comparator"]["directions"][0]
    out += ["", "**The effect the linearization misses.**", "", table(
        ["quantity", "value"], [":--", "--:"], [
            ["root information of the effect, first-order law", number(weakest["first_order"])],
            ["the same under `PriorMomentGaussianContinuous`", number(weakest["comparator"])],
            ["the same under the marginal law (quadrature)",
             number(m["root_information_of_effect"])],
            ["divergence of the child without the effect, first-order law",
             number(square["limits"]["no_effect"]["contexts"]["design"]["templates"][0]["kl"])],
            ["divergence of that child, marginal law", number(m["divergence_of_no_effect"])],
            ["divergence of the Gaussian with the marginal's mean and variance",
             number(m["matched_gaussian_divergence"])],
            ["probability beyond 3 SD, marginal law", number(m["tail_beyond_3_sd"])],
            ["probability beyond 3 SD, that Gaussian", number(m["matched_gaussian_tail"])]])]
    failed = [r for r in report["checks"] if not r["passed"]]
    out += ["", f"**Criteria.** {len(report['checks']) - len(failed)} of {len(report['checks'])} "
            "passed.", "", table(["model", "check", "found", "criterion", "result"],
                                 [":--", ":--", "--:", "--:", ":--"],
                                 [[word(r["case"]), word(r["check"]), number(r["value"]),
                                   number(r["bound"]), "passed" if r["passed"] else "**failed**"]
                                  for r in report["checks"]])]
    figure = evidence_tier.asset_name("reduction", "png", report["mode"])
    out += ["", f"![The boundary branches, the gates and the marginal laws](assets/{figure})"]
    return {"results": "\n".join(out)}


def figure(root, report, protocol, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    pk = report["cases"].get("two_compartment")
    width = 16 if pk else 11
    fig, axes = plt.subplots(1, 3 if pk else 2, figsize=(width, 4.8), layout="constrained")
    ax = axes[0]
    for (case, label), colour in zip((("linear_mixed", "linear: slope SD given intercept"),
                                      ("two_compartment", "PK: distribution clearance Q")),
                                     (style.TEAL, style.ORANGE)):
        if case not in report["cases"]:
            continue
        b = next(x for x in report["cases"][case]["branches"]
                 if x["outcome"] == "boundary_candidate")
        path_points = np.array(b["path"])
        ax.plot(path_points[:, 0], path_points[:, 1] / path_points[0, 1],
                "o-", ms=3, color=colour, label=label)
    ax.axhline(0.02, color=style.TEXT_MUTED, lw=1, ls="--", label="declared decline (0.02)")
    ax.set(yscale="log", xlabel="metric length from the anchor",
           ylabel="weakest singular value / anchor's", title="The boundary branches")
    ax.legend(fontsize=8, loc="upper right")

    folder = root / LAYER / "fixtures"
    settings = protocol["quadrature"]["smoke" if report["mode"] == "smoke" else "full"]
    if pk:
        ax = axes[1]
        labels, first, marginal, limits = [], [], [], []
        for limit, found in pk["limits"].items():
            for entry in found["contexts"].values():
                for t in entry["templates"]:
                    labels.append(t["subject"].replace("_", " "))
                    first.append(t["kl"])
                    marginal.append(t["marginal"]["pair_kl"])
                    limits.append(limit)
        y = np.arange(len(labels))[::-1]
        ax.scatter(first, y, color=style.TEAL, s=45, label="first-order law, all records")
        ax.scatter(marginal, y, color=style.ORANGE, s=45, marker="D",
                   label="marginal law, first and last record")
        ax.axvline(0.02, color=style.TEXT_MUTED, lw=1, ls="--", label="gate (0.02)")
        ax.axhline(3.5, color=style.BORDER_CARD, lw=1)
        ax.set_yticks(y, labels, fontsize=8)
        ax.set(xscale="log", xlabel="divergence of the child from the parent",
               title="Held-out templates", ylim=(-0.6, 9.6))
        ax.text(0.02, 7.55 / 10.2, "Q = 0", transform=ax.transAxes, fontsize=9,
                color=style.TEXT_LIGHT)
        ax.text(0.02, 3.55 / 10.2, "Q = 0, no volume IIV", transform=ax.transAxes, fontsize=9,
                color=style.TEXT_LIGHT)
        ax.legend(fontsize=8, loc="upper right", ncols=1)

    ax = axes[-1]
    square = report["cases"]["eta_squared"]
    c = [2.0, np.log(0.3), np.log(0.8)]
    template = next(iter(templates_of(folder / "eta_squared.events.json").values()))
    full = Marginal("square", c, template, dict(settings, nodes=4001))
    y = np.linspace(0.5, 7.0, 600)
    m = square["marginal"]
    first_order = np.exp(-((y - 2.0) / 0.3) ** 2 / 2) / (np.sqrt(2 * np.pi) * 0.3)
    # One record has the residual's variance, not a third of it.
    sd = np.sqrt(m["sd"] ** 2 + 0.09 * (1 - 1 / 3))
    matched = np.exp(-((y - m["mean"]) / sd) ** 2 / 2) / (np.sqrt(2 * np.pi) * sd)
    ax.plot(y, full.marginal(0, y), color=style.TEAL, lw=2, label="marginal law (quadrature)")
    ax.plot(y, first_order, color=style.ORANGE, lw=1.6, ls="--",
            label="first-order law = child without the effect")
    ax.plot(y, matched, color=style.PURPLE, lw=1.6, ls=":", label="Gaussian, same mean and SD")
    ax.set(yscale="log", ylim=(1e-5, 3), xlabel="one record y", ylabel="density",
           title=r"$y = \mathrm{BASE} + \mathrm{GAIN}\,\eta^2 + e$: a false null")
    ax.legend(fontsize=8, loc="upper right")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".", type=Path)
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--driver", type=Path, default=Path(DRIVER))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    folder = root / LAYER
    protocol = read(folder / "fixtures" / "protocol.json")
    source = evidence_tier.report_path(folder / "reports", STEM, args.mode)
    if args.check:
        evidence_tier.check_readme_blocks(folder, args.mode, blocks(read(source), protocol), TITLE,
                                          RECIPE, f"{STEM}.py")
        return
    smoke = args.mode == "smoke"
    with tempfile.TemporaryDirectory() as scratch:
        report = {"mode": args.mode, "cases": {
            name: case_section(root, (root / args.driver).resolve(), Path(scratch), protocol, name,
                               smoke)
            for name in protocol["cases"] if not (smoke and name == "two_compartment")}}
    report["checks"] = checks(
        report, {**protocol, "cases": {n: protocol["cases"][n] for n in report["cases"]}})
    report = stamp(report, root)
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figure(root, report, protocol,
           evidence_tier.asset_path(folder / "assets", "reduction", "png", args.mode))
    evidence_tier.splice_readme_blocks(folder, args.mode, blocks(report, protocol), TITLE, RECIPE)
    failed = [r for r in report["checks"] if not r["passed"]]
    for r in failed:
        print(f"criterion not met: {r}", file=sys.stderr)
    print(f"{len(report['checks']) - len(failed)} of {len(report['checks'])} criteria met")


if __name__ == "__main__":
    main()
