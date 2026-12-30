"""The shortest-distance law of issue #501 in NumPy, for the evidence of `docs/geometric-residuals.md`.

It shares nothing with the engine: the curve is a closed form sampled as a fine polyline, the
nearest point is the exact nearest point of every one of its pieces, and the normalizer is a plain
trapezoid sum on a fixed grid of responses. `WRONG` holds the wrong laws a check has to catch.
"""

import numpy as np

LOG_ROOT_TWO_PI = 0.5 * np.log(2.0 * np.pi)


def oral(cl, v, ka, dose=100.0, lag=0.0):
    """The concentration after one oral dose, as a function of time."""
    ke = cl / v

    def curve(t):
        t = np.maximum(np.asarray(t, float) - lag, 0.0)
        return dose * ka / (v * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))

    return curve


class Law:
    """The law about `curve` on `[start, end]`, with `T` and `S` the declared scales."""

    def __init__(self, curve, start, end, time_scale, response_scale, pieces=4000):
        # Half the points crowd toward the start, where an absorption phase bends.
        even = np.linspace(0.0, 1.0, pieces // 2 + 1)
        self.u = start + (end - start) * np.unique(np.concatenate([even, even**3]))
        self.f = curve(self.u)
        self.curve, self.T, self.S = curve, time_scale, response_scale

    def nearest(self, t, y, within=np.inf):
        """The squared distance of each `(t, y)` and the time of its nearest point, `y` an array.

        `within` leaves out the pieces wholly farther than that in scaled time: what is returned is
        then right wherever the distance is under it, and no smaller than it elsewhere.
        """
        y = np.atleast_1d(np.asarray(y, float)) / self.S
        near = (self.u[1:] >= t - within * self.T) & (self.u[:-1] <= t + within * self.T)
        u0, f0 = self.u[:-1][near] / self.T, self.f[:-1][near] / self.S
        du, df = np.diff(self.u)[near] / self.T, np.diff(self.f)[near] / self.S
        length = du * du + df * df
        squared, foot = np.empty(len(y)), np.empty(len(y))
        dt = t / self.T - u0
        for i in range(0, len(y), 64):
            dy = y[i:i + 64, None] - f0
            along = np.clip((dt * du + dy * df) / length, 0.0, 1.0)
            away = (dt - along * du) ** 2 + (dy - along * df) ** 2
            k = np.argmin(away, axis=1)
            rows = np.arange(len(k))
            squared[i:i + 64] = away[rows, k]
            foot[i:i + 64] = (u0[k] + along[rows, k] * du[k]) * self.T
        return squared, foot

    def grid(self, t, s, points=1201):
        """Responses and their unnormalized density, out to where it is under `exp(-40)`."""
        reach = 9.0 * s
        near = np.abs(self.u - t) <= reach * self.T
        near = np.append(self.f[near], self.curve(t))
        y = np.linspace(near.min() - reach * self.S, near.max() + reach * self.S, points)
        return y, np.exp(-0.5 * self.nearest(t, y, reach)[0] / s**2)

    def at(self, t, s, points=1201):
        """What the law is at one time: `log Z`, mean, standard deviation, and its table."""
        y, kernel = self.grid(t, s, points)
        step = y[1] - y[0]
        z = kernel.sum() * step
        mean = (y * kernel).sum() * step / z
        variance = ((y - mean) ** 2 * kernel).sum() * step / z
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (kernel[1:] + kernel[:-1])) * step]) / z
        return {"log_z": np.log(z), "mean": mean, "sd": np.sqrt(variance), "y": y, "cdf": cdf}

    def nll(self, t, y, s, points=1201):
        """`-ln p(y | t)` of each response."""
        return 0.5 * self.nearest(t, y)[0] / s**2 + self.at(t, s, points)["log_z"]

    def cdf(self, t, y, s, points=1201):
        table = self.at(t, s, points)
        return np.interp(y, table["y"], table["cdf"])

    def draw(self, t, s, uniform):
        table = self.at(t, s)
        return np.interp(uniform, table["cdf"], table["y"])


def _energy_alone(law, t, y, s):
    return 0.5 * law.nearest(t, y)[0] / s**2


def _tangent(law, t, y, s):
    h = 1e-5
    slope = (law.curve(t + h) - law.curve(max(t - h, 0.0))) / (t + h - max(t - h, 0.0))
    sd = s * np.hypot(law.S, slope * law.T)
    return 0.5 * ((y - law.curve(t)) / sd) ** 2 + np.log(sd) + LOG_ROOT_TWO_PI


def _foot_held(law, t, y, s):
    squared, foot = law.nearest(t, y)
    along = (t - foot) / law.T / s
    return 0.5 * squared / s**2 - 0.5 * along**2 + np.log(s * law.S) + LOG_ROOT_TWO_PI


WRONG = {
    "normalizer left out": _energy_alone,
    "tangent at the recorded time": _tangent,
    "nearest point held in the normalizer": _foot_held,
}
