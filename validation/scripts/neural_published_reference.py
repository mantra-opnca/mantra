"""Issue #448, arm A: an independent Python reference of the low-dimensional neural ODE of Bräm et al.
(doi:10.1002/psp4.13265, equations 15 and 16). It shares no code with MANTRA.

    dA/dt = -d fA1(t) - fA2(A)                        A(0) = d
    dC/dt =  d fA1(t) + fA2(A) + fC1(C) + d fC2(t)    C(0) = 0

Each function is one hidden layer of five units. A network of a state has weights, biases and one
output bias (16 parameters). A network of time has input weight -w^2 and no output bias (15), so the
model has 2 * 16 + 2 * 15 = 62 parameters. `d` is the dose in mg/kg.

`exact_flow` is the exact solution of the ReLU model: between two changes of the active units the
system is affine in (A, C, t), so each piece is a matrix exponential. `integrate` is an adaptive
Runge-Kutta solve of any form. They check each other.
"""

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq, minimize

UNITS = 5
# (network, reads, has output bias), in the order the source model lists its parameters.
NETWORKS = (("AT", "time", False), ("AA", "depot", True), ("CC", "central", True),
            ("CT", "time", False))


def parameter_names():
    names = []
    for net, _, output_bias in NETWORKS:
        names += [f"{net}_W1_{i}" for i in range(1, UNITS + 1)]
        names += [f"{net}_B1_{i}" for i in range(1, UNITS + 1)]
        names += [f"{net}_W2_{i}" for i in range(1, UNITS + 1)]
        names += [f"{net}_B2"] if output_bias else []
    return names


NAMES = parameter_names()


def layers(values):
    """{network: (slopes, biases, output weights, output bias)}; a time network's slope is -w^2."""
    p, nets = dict(zip(NAMES, values, strict=True)), {}
    for net, reads, output_bias in NETWORKS:
        w1, b1, w2 = (np.array([p[f"{net}_{k}_{i}"] for i in range(1, UNITS + 1)])
                      for k in ("W1", "B1", "W2"))
        nets[net] = (-w1**2 if reads == "time" else w1, b1, w2,
                     p[f"{net}_B2"] if output_bias else 0.0)
    return nets


def relu(z):
    return np.maximum(z, 0.0)


def scaled_softplus(scale):
    """scale * ln(1 + exp(z / scale)), which exceeds max(z, 0) by at most scale * ln 2, at z = 0."""
    return lambda z: scale * np.logaddexp(0.0, z / scale)


def unit_inputs(nets, t, depot, central):
    read = {"time": t, "depot": depot, "central": central}
    return {net: nets[net][0] * read[reads] + nets[net][1] for net, reads, _ in NETWORKS}


def fluxes(nets, t, depot, central, activation=relu):
    return {net: float(nets[net][2] @ activation(z)) + nets[net][3]
            for net, z in unit_inputs(nets, t, depot, central).items()}


def rhs(nets, dose, activation=relu):
    def f(t, y):
        g = fluxes(nets, t, y[0], y[1], activation)
        absorbed = dose * g["AT"] + g["AA"]
        return np.array([-absorbed, absorbed + g["CC"] + dose * g["CT"]])
    return f


def time_kinks(nets, end):
    kinks = set()
    for net in ("AT", "CT"):
        slope, bias, _, _ = nets[net]
        for s, b in zip(slope, bias):
            if s < 0 and 0 < -b / s < end:
                kinks.add(-b / s)
    return sorted(kinks)


def integrate(values, dose, times, activation=relu, rtol=1e-11, atol=1e-13):
    """(A, C) at `times`, stopping at every instant a time unit switches off."""
    nets, times = layers(values), np.asarray(times, float)
    f, y, t0 = rhs(nets, dose, activation), np.array([dose, 0.0]), 0.0
    out = np.full((len(times), 2), np.nan)
    out[times == 0] = y
    for t1 in time_kinks(nets, times.max()) + [times.max()]:
        inside = (times > t0) & (times <= t1)
        s = solve_ivp(f, (t0, t1), y, method="DOP853", rtol=rtol, atol=atol,
                      t_eval=np.unique(np.append(times[inside], t1)))
        if not s.success:
            raise ArithmeticError(s.message)
        out[inside] = s.y.T[np.searchsorted(s.t, times[inside])]
        y, t0 = s.y[:, -1], t1
    return out


def exact_flow(values, dose, times):
    """The ReLU model's exact solution, piece by piece, on the augmented state (A, C, t, 1)."""
    nets, times = layers(values), np.asarray(times, float)
    signs = {"AT": (-dose, dose), "AA": (-1.0, 1.0), "CC": (0.0, 1.0), "CT": (0.0, dose)}
    column = {"time": 2, "depot": 0, "central": 1}
    rows = [np.eye(4)[column[reads]] * s + np.eye(4)[3] * b
            for net, reads, _ in NETWORKS for s, b in zip(nets[net][0], nets[net][1])]
    rows = np.array(rows)
    weight = [(signs[net], w) for net, _, _ in NETWORKS for w in nets[net][2]]
    y, end = np.array([dose, 0.0, 0.0, 1.0]), times.max()
    out = np.full((len(times), 2), np.nan)
    out[times == 0] = y[:2]
    for _ in range(10_000):
        if y[2] >= end:
            return out

        def generator(active):
            m = np.zeros((4, 4))
            m[2, 3] = 1.0
            for net, _, _ in NETWORKS:
                m[0, 3] += signs[net][0] * nets[net][3]
                m[1, 3] += signs[net][1] * nets[net][3]
            for on, r, (s, w) in zip(active, rows, weight):
                if on:
                    m[0] += s[0] * w * r
                    m[1] += s[1] * w * r
            return m

        # A unit exactly at its kink contributes nothing yet; its rate decides which side it enters.
        z = rows @ y
        at_kink = np.abs(z) < 1e-12 * (1 + np.abs(rows) @ np.abs(y))
        m = generator((z > 0) & ~at_kink)
        active = np.where(at_kink, rows @ m @ y > 0, z > 0)
        m = generator(active)
        span = end - y[2]
        step = min(span, 0.05)
        reached = 0.0
        hit = None
        while reached < span and hit is None:
            upper = min(span, reached + step)
            crossed = []
            for r, on, kink in zip(rows, active, at_kink):
                def g(h, r=r):
                    return r @ (expm(m * h) @ y)
                low = max(reached, 1e-9) if kink else reached
                a, b = g(low), g(upper)
                if (b > 0) != on and (a > 0) == on:
                    crossed.append(brentq(g, low, upper, xtol=1e-15, rtol=1e-14))
            if crossed:
                hit = max(min(crossed), 1e-14)
            reached = upper
        h = span if hit is None else hit
        for k in np.flatnonzero((times > y[2]) & (times <= y[2] + h * (1 + 1e-15))):
            out[k] = (expm(m * (times[k] - y[2])) @ y)[:2]
        t = y[2]
        y = expm(m * h) @ y
        y[2] = end if hit is None else t + h
    raise ArithmeticError("more than 10000 activation changes")


def slope_of(activation, scale):
    """The activation and its derivative. At a ReLU's kink the derivative is taken as zero."""
    if activation == "relu":
        return relu, lambda z: (z > 0).astype(float)
    return scaled_softplus(scale), lambda z: 1 / (1 + np.exp(-np.clip(z / scale, -700, 700)))


def predict_with_sensitivities(values, dose, times, activation="relu", scale=None,
                               rtol=1e-8, atol=1e-10):
    """The concentration at `times` and its derivative with respect to each of the 62 parameters."""
    act, slope = slope_of(activation, scale)
    nets, index = layers(values), {n: i for i, n in enumerate(NAMES)}
    p = dict(zip(NAMES, values, strict=True))
    places = {net: (index[f"{net}_W1_1"], index[f"{net}_B1_1"], index[f"{net}_W2_1"],
                    index.get(f"{net}_B2")) for net, _, _ in NETWORKS}
    signs = {"AT": (-dose, dose), "AA": (-1.0, 1.0), "CC": (0.0, 1.0), "CT": (0.0, dose)}
    raw = {net: np.array([p[f"{net}_W1_{i}"] for i in range(1, UNITS + 1)])
           for net, _, _ in NETWORKS}
    n = len(NAMES)

    def f(t, flat):
        y, s = flat[:2], flat[2:].reshape(2, n)
        dy, ds = np.zeros(2), np.zeros((2, n))
        for net, reads, _ in NETWORKS:
            slopes, bias, w2, b2 = nets[net]
            x = {"time": t, "depot": y[0], "central": y[1]}[reads]
            z = slopes * x + bias
            h, d = act(z), slope(z)
            g = np.zeros(n)
            a, b, c, e = places[net]
            g[a:a + UNITS] = w2 * d * (-2 * raw[net] * t if reads == "time" else x)
            g[b:b + UNITS] = w2 * d
            g[c:c + UNITS] = h
            if e is not None:
                g[e] = 1.0
            if reads != "time":
                g += (w2 * d) @ slopes * s[0 if reads == "depot" else 1]
            out = w2 @ h + b2
            for k in (0, 1):
                dy[k] += signs[net][k] * out
                ds[k] += signs[net][k] * g
        return np.concatenate([dy, ds.ravel()])

    times = np.asarray(times, float)
    start = np.concatenate([[dose, 0.0], np.zeros(2 * n)])
    s = solve_ivp(f, (0, times.max()), start, method="DOP853", rtol=rtol, atol=atol, t_eval=times)
    if not s.success:
        raise ArithmeticError(s.message)
    return s.y[1], s.y[2 + n:].T


def conditional_mode(values, sds, sigma_add, sigma_prop, subject, activation="relu", scale=None,
                     starts=()):
    """The mode of p(eta | the subject's records) for additive effects `values + eta`, eta_k having
    SD `sds[name]`, and residual variance `sigma_add^2 + (sigma_prop prediction)^2`. The search runs
    from zero and from each of `starts`; the lowest value is returned as (eta, value, converged)."""
    names = list(sds)
    where, sd = np.array([NAMES.index(n) for n in names]), np.array([sds[n] for n in names])
    observed = np.asarray(subject["values"], float)

    def objective(x):
        full = np.array(values, float)
        full[where] += sd * x
        try:
            c, dc = predict_with_sensitivities(full, subject["dose"], subject["times"], activation,
                                               scale)
        except ArithmeticError:
            return 1e10, np.zeros_like(x)
        v = sigma_add**2 + (sigma_prop * c) ** 2
        r = c - observed
        by_c = r / v + sigma_prop**2 * c / v * (1 - r**2 / v)
        return (0.5 * np.sum(r**2 / v + np.log(2 * np.pi * v)) + 0.5 * x @ x,
                (by_c @ dc)[where] * sd + x)

    best = None
    for start in (np.zeros(len(names)), *(np.asarray(s) / sd for s in starts)):
        found = minimize(objective, start, jac=True, method="L-BFGS-B",
                         options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-6})
        if best is None or found.fun < best.fun:
            best = found
    return sd * best.x, float(best.fun), bool(np.abs(best.jac).max() < 1e-3)


# The four activation ranges of Table S1, in h, mg/kg, mg/L and h.
RANGES = {"AT": (0.5, 3.5), "AA": (0.0, 4.0), "CC": (0.5, 10.0), "CT": (0.5, 20.0)}
WEIGHT_POOL = (-0.3, -0.2, -0.2, -0.1, -0.1, -0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.3)


def initial_values(seed):
    """Starting values by the paper's text (equations 6 to 8, Table S1): input and output weights
    from the discrete pool without replacement, and each bias placed so its unit switches at a point
    drawn uniformly in the network's range. For a time unit that is `b = +w^2 t_act`."""
    rng, out = np.random.default_rng(seed), []
    for net, reads, output_bias in NETWORKS:
        w1 = rng.choice(WEIGHT_POOL, UNITS, replace=False)
        w2 = rng.choice(WEIGHT_POOL, UNITS, replace=False)
        points = rng.uniform(*RANGES[net], UNITS)
        out += [*w1, *(w1**2 * points if reads == "time" else -w1 * points), *w2]
        out += [rng.choice(WEIGHT_POOL)] if output_bias else []
    return np.array(out)


def script_bias_convention(values):
    """The same draw with the sign the supplement's R script gives the time biases: `b = -w^2 t_act`."""
    return np.array([-v if n.startswith(("AT_B1", "CT_B1")) else v
                     for n, v in zip(NAMES, values, strict=True)])


def active_fractions(values, points=2001):
    """For each network, the share of its units active anywhere in its declared input range, and the
    mean share active over that range."""
    out = {}
    nets = layers(values)
    for net, _, _ in NETWORKS:
        z = np.outer(np.linspace(*RANGES[net], points), nets[net][0]) + nets[net][1]
        out[net] = {"ever": float((z > 0).any(0).mean()), "mean": float((z > 0).mean())}
    return out


def mse(predicted, observed):
    return float(np.mean((np.asarray(predicted) - np.asarray(observed)) ** 2))


def mrae(predicted, observed):
    """Equation 14, in percent. An observation of zero has no relative error: it is refused."""
    predicted, observed = np.asarray(predicted), np.asarray(observed)
    if (observed == 0).any():
        raise ValueError("a relative error of a zero observation is undefined")
    return float(100 * np.median(np.abs((predicted - observed) / observed)))


def oral_two_compartment(ka, cl, v1, q, v2, dose, times):
    """The mechanistic baseline's concentration, by a matrix exponential (dose in mg/kg)."""
    m = np.array([[-ka, 0, 0], [ka, -(cl + q) / v1, q / v2], [0, q / v1, -q / v2]])
    return np.array([(expm(m * t) @ np.array([dose, 0, 0]))[1] / v1 for t in times])


assert len(NAMES) == 62 and math.isclose(scaled_softplus(0.1)(0.0), 0.1 * math.log(2))
