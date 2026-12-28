"""Issue #337: the study's own mathematics, in NumPy, independent of MANTRA.

The oral one-compartment model with a corrected elimination rate,

    D' = -ka D,   A' = ka D - kref exp(eta_k + r(s)) A,   s = A / (V exp(eta_v) Cref),   y = s Cref + e,

is solved by the classical Runge-Kutta method on a fixed grid whose steps end at every dose and
sampling time, for many draws at once. The kernels, the feature map (through `numpy.linalg.solve`,
never a stored factor of the program's), the other two bases and the reference posterior are here.
"""

import itertools
import math
from functools import cached_property

import numpy as np

CREF = 5.0  # mg/L
STEP = 0.2  # h, at most; halving it moves no concentration by 2e-4 mg/L, a thousandth of the residual SD
FASTEST = 2 / STEP  # 1/h, inside the fourth-order method's stability limit of 2.8 / step


def kernel(name, amplitude, length, s, t):
    d = np.abs(np.asarray(s, float)[..., None] - np.asarray(t, float)) / length
    if name == "squared_exponential":
        return amplitude ** 2 * np.exp(-d ** 2 / 2)
    return amplitude ** 2 * (1 + math.sqrt(5) * d + 5 * d ** 2 / 3) * np.exp(-math.sqrt(5) * d)


class GaussianProcess:
    """`r(s) = (k(s, Z) - k(s0, Z)) a`, `a = L^-T w`."""

    def __init__(self, spec):
        self.spec = spec
        z = np.array(spec["inducing"])
        self.args = (spec["kernel"], spec["amplitude"], spec["length_scale"])
        self.gram = kernel(*self.args, z, z)
        self.at_anchor = kernel(*self.args, [spec["anchor"]], z)[0] if spec["anchor"] is not None else 0 * z
        self.size = len(z)

    @cached_property
    def lower(self):
        """Taken only where it is used: a set of features too close for a factor is the program's to refuse."""
        return np.linalg.cholesky(self.gram)

    def natural(self, w):
        return np.linalg.solve(self.lower.T, np.atleast_2d(w).T).T

    def curve(self, a, s):
        """`a` is `(draws, M)`; `s` is `(draws,)` or `(draws, points)`."""
        s = np.asarray(s, float)
        basis = kernel(*self.args, s, self.spec["inducing"]) - self.at_anchor
        return np.einsum("...m,...m->...", basis, a if s.ndim == 1 else a[:, None, :])


class Spline:
    """`r(s) = a_1 u + a_2 u^2 + a_3 u^3 + sum_k a_{3+k} (u - c_k)_+^3`, `u = s / top`: a cubic
    truncated-power basis with independent Gaussian coefficients, zero at `s = 0`."""

    def __init__(self, spec):
        self.spec, self.sd, self.size = spec, np.array(spec["sd"]), len(spec["sd"])

    def natural(self, w):
        return np.atleast_2d(w) * self.sd

    def curve(self, a, s):
        u = np.asarray(s, float) / self.spec["top"]
        columns = [u, u ** 2, u ** 3] + [np.maximum(u - c, 0) ** 3 for c in self.spec["knots"]]
        return np.einsum("...m,...m->...", np.stack(columns, -1), a if u.ndim == 1 else a[:, None, :])


class Network:
    """`r(s) = sum_j v_j (tanh(b_j + w_j u) - tanh(b_j))`, `u = s / top`: one layer, zero at 0."""

    def __init__(self, spec):
        self.spec, self.sd, self.size = spec, np.array(spec["sd"]), len(spec["sd"])

    def natural(self, w):
        return np.atleast_2d(w) * self.sd

    def curve(self, a, s):
        u = np.asarray(s, float) / self.spec["top"]
        a = a if u.ndim == 1 else a[:, None, :]
        out = 0.0
        for j in range(self.size // 3):
            v, b, w = a[..., 3 * j], a[..., 3 * j + 1], a[..., 3 * j + 2]
            out = out + v * (np.tanh(b + w * u) - np.tanh(b))
        return out


BASES = {"finite_feature_gp": GaussianProcess, "spline": Spline, "network": Network}


def basis(spec):
    return BASES[spec["basis"]](spec)


def saturable(km):
    """The log-rate correction of an elimination `kref A / (1 + C / km)`."""
    return lambda s: -np.log1p(np.asarray(s) * CREF / km)


def induced(depth, center, width):
    """A drop of the log rate by `depth` within a few `width` of `center`, zero at `s = 0`."""
    at_zero = 1 / (1 + math.exp(center / width))
    return lambda s: -depth * (1 / (1 + np.exp(-(np.asarray(s) - center) / width)) - at_zero)


def solve(ka, kref, volume, curve, doses, times, step=STEP):
    """`(concentrations (draws, times), areas (draws, times))`. `ka`, `kref`, `volume` are arrays of
    one value a draw, `curve(s)` the draws' log-rate correction, `doses` `(time, amount)`. A dose at
    a sampling time is given after the sample."""
    n = len(volume)
    depot, central, area = np.zeros(n), np.zeros(n), np.zeros(n)
    out, areas = np.empty((n, len(times))), np.empty((n, len(times)))
    stops = sorted({0.0, *times, *(t for t, _ in doses)})

    # A fitted curve is unbounded beyond its data. A rate over `FASTEST` empties the volume within a
    # step either way, and is held there, where the explicit steps are stable.
    ceiling = np.log(FASTEST / kref)

    def slope(depot, central):
        gone = kref * np.exp(np.minimum(curve(central / volume / CREF), ceiling)) * central
        absorbed = ka * depot
        return -absorbed, absorbed - gone, central / volume

    def reach(at):
        for j, t in enumerate(times):
            if t == at:
                out[:, j], areas[:, j] = central / volume, area
        for t, amount in doses:
            if t == at:
                depot[:] += amount

    reach(stops[0])
    for a, b in itertools.pairwise(stops):
        count = max(1, math.ceil((b - a) / step - 1e-9))
        h = (b - a) / count
        for _ in range(count):
            k1 = slope(depot, central)
            k2 = slope(depot + h / 2 * k1[0], central + h / 2 * k1[1])
            k3 = slope(depot + h / 2 * k2[0], central + h / 2 * k2[1])
            k4 = slope(depot + h * k3[0], central + h * k3[1])
            depot = depot + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            new = central + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            area = area + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            central = new
        reach(b)
    return out, areas


def factor(packed, k):
    """A structured block's `(mean, lower factor)` from the program's flat vector."""
    packed = np.asarray(packed, float)
    lower = np.zeros((k, k))
    lower[np.tril_indices(k)] = packed[k:]
    lower[np.diag_indices(k)] = np.exp(np.diag(lower))
    return packed[:k], lower


def log_mean_exp(v, axis=None):
    top = np.max(v, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    out = top + np.log(np.mean(np.exp(v - top), axis=axis, keepdims=True))
    return out.item() if axis is None else np.squeeze(out, axis)


def reference_posterior(field, subjects, psi, posterior, rng, draws=400, inner=16, widen=1.3):
    """The exact posterior of the field at the conventional parameters `psi`, by importance
    sampling nested as the model is: `w` from a widened `q(w)`, and within each `w` every subject's
    effects from its widened conditional. The likelihoods are this module's own.

    `subjects`: `[{doses, times, y}]`. Returns weighted draws of `w` and their effective size."""
    m = field.size
    mean, lower = factor(posterior["global"], m)
    z = rng.standard_normal((draws, m)) / np.sqrt(rng.chisquare(8, (draws, 1)) / 8)
    w = mean + widen * z @ lower.T
    total = -0.5 * (w ** 2).sum(1) + (8 + m) / 2 * np.log1p((z ** 2).sum(1) / 8)
    a = field.natural(w)
    for own, subject in zip(posterior["subjects"], subjects):
        b, t = factor(own["local"], 2)
        coupling = np.array(own["coupling"])
        e = rng.standard_normal((draws, inner, 2)) / np.sqrt(rng.chisquare(8, (draws, inner, 1)) / 8)
        xi = b + ((w - mean) @ coupling.T)[:, None, :] + widen * e @ t.T
        flat = xi.reshape(-1, 2)
        each = np.repeat(a, inner, axis=0)
        c, _ = solve(np.full(len(flat), psi["KA"]), psi["KREF"] * np.exp(psi["omega"][0] * flat[:, 0]),
                     psi["V"] * np.exp(psi["omega"][1] * flat[:, 1]), lambda s, each=each: field.curve(each, s),
                     subject["doses"], subject["times"])
        log = (-0.5 * ((subject["y"] - c) ** 2).sum(1) / psi["sigma"] ** 2
               - len(subject["y"]) * math.log(psi["sigma"]) - 0.5 * (flat ** 2).sum(1)
               + 5 * np.log1p((e.reshape(-1, 2) ** 2).sum(1) / 8))
        total = total + log_mean_exp(np.where(np.isfinite(log), log, -np.inf).reshape(draws, inner), axis=1)
    weight = np.exp(total - total.max())
    weight /= weight.sum()
    return {"w": w, "weight": weight, "ess": float(1 / (weight ** 2).sum())}


def weighted_quantile(values, weight, probabilities):
    """Of each column of `values`."""
    order = np.argsort(values, axis=0)
    out = np.empty((len(probabilities), values.shape[1]))
    for c in range(values.shape[1]):
        ranked = order[:, c]
        cumulative = np.cumsum(weight[ranked]) - 0.5 * weight[ranked]
        out[:, c] = np.interp(probabilities, cumulative, values[ranked, c])
    return out
