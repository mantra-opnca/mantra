"""The exact marginal law of small discrete, count and event-time designs (issue #57).

One subject has `n` exchangeable records of one endpoint (or one event time), a treatment arm
`x` in {0, 1} and one random effect `ETA ~ N(0, exp(2 w))` on the linear predictor
`l = B0 + ETA + B1 x`. Everything here is by complete enumeration: a subject's records enter
through their sufficient statistic, so its outcomes are few, and each outcome's probability and
gradient are integrals over the random effect by a Gauss-Hermite rule fixed far past convergence.
An event time is continuous, and is summed over a Gauss-Legendre rule and its censored outcome.
Nothing is shared with MANTRA but the chart: fixed effects, cutpoints and `w`, the logarithm of the
random effect's standard deviation.
"""

import math

import numpy as np
from scipy.special import expit, gammaln

NODES = 120
_x, _w = np.polynomial.hermite_e.hermegauss(NODES)
Z, ZW = _x, _w / _w.sum()
HORIZON = 24.0

# The cells, fixed before the study ran. `x` moves the predictor by B1 on the logit, log or
# log-hazard scale; the ordinal cells' location has no B0, which their first cutpoint is.
CELLS = {
    "binary_even": dict(family="binary", records=8, B0=0.0, B1=0.7, OMEGA=0.5),
    "binary_sparse": dict(family="binary", records=8, B0=-2.4, B1=0.7, OMEGA=0.5),
    "binary_rare": dict(family="binary", records=8, B0=-3.8, B1=0.7, OMEGA=0.5),
    "binary_wide": dict(family="binary", records=8, B0=0.0, B1=0.7, OMEGA=4.0),
    "binary_two": dict(family="binary", records=2, B0=-1.0, B1=0.7, OMEGA=1.0),
    "binary_one": dict(family="binary", records=1, B0=-1.0, B1=0.7, OMEGA=1.0),
    "ordinal_even": dict(family="ordinal", records=5, C1=-0.7, D2=1.4, B1=0.7, OMEGA=0.8),
    "ordinal_rare": dict(family="ordinal", records=5, C1=2.2, D2=1.4, B1=0.7, OMEGA=0.8),
    "count_rich": dict(family="count", records=4, B0=1.0, B1=0.4, OMEGA=0.2),
    "count_rare": dict(family="count", records=4, B0=-2.5, B1=0.4, OMEGA=0.5),
    "event_common": dict(family="event", records=1, B0=math.log(0.12), B1=0.7, OMEGA=0.5),
    "event_rare": dict(family="event", records=1, B0=math.log(0.004), B1=0.7, OMEGA=0.5),
}


def names(cell):
    return ["C1", "D2", "B1", "OMEGA"] if CELLS[cell]["family"] == "ordinal" else ["B0", "B1", "OMEGA"]


def truth(cell):
    """The chart coordinates: D2 and the effect's standard deviation logged."""
    c = CELLS[cell]
    chart = {"D2": lambda v: math.log(v), "OMEGA": lambda v: 0.5 * math.log(v)}
    return np.array([chart.get(name, float)(c[name]) for name in names(cell)])


def count_limit(cell, theta, x):
    """A count past which the marginal tail is below 1e-14."""
    t = dict(zip(names(cell), theta))
    mean = math.exp(t["B0"] + t["B1"] * x + 7.5 * math.exp(t["OMEGA"]))
    return int(1.5 * CELLS[cell]["records"] * mean + 60)


def _outcomes(cell, theta, x, at):
    """Per outcome: a label, its measure, `ln P(outcome | z)` over the nodes and the gradient of
    that in the chart. The counts listed are those `at` reaches."""
    family, n = CELLS[cell]["family"], CELLS[cell]["records"]
    t = dict(zip(names(cell), theta))
    sd = math.exp(t["OMEGA"])
    # A predictor past 100 has no probability left to move; the cap keeps its rate finite.
    l = np.clip(t.get("B0", 0.0) + t["B1"] * x + sd * Z, -100.0, 100.0)

    def with_predictor(d):
        # d is d lnP / dl per node; the effect moves l by sd z per unit of w.
        lead = [d] if "B0" in t else []
        return lead + [d * x, d * sd * Z]

    if family == "binary":
        p = expit(l)
        for s in range(n + 1):
            choose = gammaln(n + 1) - gammaln(s + 1) - gammaln(n - s + 1)
            lp = choose + s * -np.logaddexp(0, -l) + (n - s) * -np.logaddexp(0, l)
            yield s, 1.0, lp, with_predictor(s - n * p)
    elif family == "count":
        mean = n * np.exp(l)
        for s in range(count_limit(cell, at, x)):
            yield s, 1.0, s * np.log(mean) - mean - gammaln(s + 1), with_predictor(s - mean)
    elif family == "ordinal":
        c1, c2 = t["C1"], t["C1"] + math.exp(t["D2"])
        # Written so that a category whose probability underflows at a far node keeps a finite
        # logarithm and score: the middle one is F(c2)(1 - F(c1))(1 - exp(c1 - c2)).
        f1, f2 = expit(c1 - l), expit(c2 - l)
        below, above = (lambda v: -np.logaddexp(0, -v)), (lambda v: -np.logaddexp(0, v))
        gap = -math.expm1(c1 - c2)
        log_p = [below(c1 - l), below(c2 - l) + above(c1 - l) + math.log(gap), above(c2 - l)]
        low = np.exp(below(c1 - l) - below(c2 - l)) / gap  # F'(c1) over the middle probability
        high = np.exp(above(c2 - l) - above(c1 - l)) / gap  # F'(c2) over it
        dl = [f1 - 1, low - high, f2]
        dc1 = [1 - f1, high - low, -f2]
        dc2 = [np.zeros_like(l), high, -f2]
        d2 = math.exp(t["D2"])
        for a in range(n + 1):
            for b in range(n + 1 - a):
                k = (a, b, n - a - b)
                lp = gammaln(n + 1) + sum(kj * pj - gammaln(kj + 1) for kj, pj in zip(k, log_p))
                dot = lambda d: sum(kj * dj for kj, dj in zip(k, d))  # noqa: E731
                yield k, 1.0, lp, [dot(dc1), d2 * dot(dc2), *with_predictor(dot(dl))]
    else:
        h = np.exp(l)
        u, w = np.polynomial.legendre.leggauss(80)
        for ui, wi in zip(u, w):
            time = 0.5 * HORIZON * (1 + ui)
            yield time, 0.5 * HORIZON * wi, l - h * time, with_predictor(1 - h * time)
        yield math.inf, 1.0, -h * HORIZON, with_predictor(-h * HORIZON)


def law(cell, theta, x, at=None):
    """Outcomes with their measure, marginal probability (a density for a time) and its gradient.
    `at` fixes which counts are listed, where two laws are compared outcome by outcome."""
    labels, measure, p, dp = [], [], [], []
    for label, m, lp, gradient in _outcomes(cell, theta, x, theta if at is None else at):
        f = ZW * np.exp(lp)
        labels.append(label)
        measure.append(m)
        p.append(f.sum())
        dp.append([(f * np.broadcast_to(g, f.shape)).sum() for g in gradient])
    return labels, np.array(measure), np.array(p), np.array(dp)


def expected_information(cell, theta, subjects):
    """The exact Fisher information of `subjects` subjects, half in each arm."""
    total = 0.0
    for x in (0.0, 1.0):
        _, m, p, dp = law(cell, theta, x)
        keep = p > 1e-280
        total = total + (dp[keep] * (m[keep] / p[keep])[:, None]).T @ dp[keep]
    return 0.5 * subjects * total


def total_probability(cell, theta):
    return [float((m * p).sum()) for _, m, p, _ in (law(cell, theta, x) for x in (0.0, 1.0))]


def score(cell, theta, data):
    """The exact marginal score of `data`, a list of (x, outcome) (an event's time or infinity)."""
    theta = np.asarray(theta, float)
    total = np.zeros(len(theta))
    if CELLS[cell]["family"] == "event":
        t = dict(zip(names(cell), theta))
        sd = math.exp(t["OMEGA"])
        x = np.array([d[0] for d in data])
        time = np.array([d[1] for d in data])
        seen = np.isfinite(time)
        at = np.where(seen, time, HORIZON)
        l = t["B0"] + t["B1"] * x[:, None] + sd * Z[None, :]
        h = np.exp(l)
        lp = seen[:, None] * l - h * at[:, None]
        d = seen[:, None] - h * at[:, None]
        f = ZW * np.exp(lp)
        share = f / f.sum(1, keepdims=True)
        per = (share * d).sum(1)
        return np.array([per.sum(), (per * x).sum(), (share * d * sd * Z).sum()])
    for arm in (0.0, 1.0):
        labels, _, p, dp = law(cell, theta, arm)
        index = {label: i for i, label in enumerate(labels)}
        for x, outcome in data:
            if x == arm:
                i = index[outcome]
                total += dp[i] / p[i]
    return total


def observed_information(cell, theta, data):
    """Minus the derivative of the exact score, by Richardson-extrapolated central differences."""
    theta = np.asarray(theta, float)
    columns = []
    for i in range(len(theta)):
        estimates = []
        for h in (2e-3, 1e-3):
            step = np.zeros(len(theta))
            step[i] = h
            estimates.append((score(cell, theta + step, data) - score(cell, theta - step, data)) / (2 * h))
        columns.append(-(4 * estimates[1] - estimates[0]) / 3)
    hessian = np.array(columns)
    return 0.5 * (hessian + hessian.T)


def draw(cell, subjects, rng):
    """`subjects` subjects, half in each arm: (arm, the records in order)."""
    c = CELLS[cell]
    t = dict(zip(names(cell), truth(cell)))
    out = []
    for i in range(subjects):
        x = float(i % 2)
        l = t.get("B0", 0.0) + t["B1"] * x + math.exp(t["OMEGA"]) * rng.standard_normal()
        n = c["records"]
        if c["family"] == "binary":
            y = (rng.random(n) < expit(l)).astype(int).tolist()
        elif c["family"] == "count":
            y = rng.poisson(math.exp(l), n).tolist()
        elif c["family"] == "ordinal":
            cuts = [expit(t["C1"] - l), expit(t["C1"] + math.exp(t["D2"]) - l)]
            y = (1 + (rng.random((n, 1)) > np.array([cuts])).sum(1)).tolist()
        else:
            time = rng.exponential(math.exp(-l))
            y = [time if time < HORIZON else math.inf]
        out.append((x, y))
    return out


def sufficient(cell, subjects):
    """`draw`'s subjects as (arm, outcome), the outcomes of `law`."""
    family = CELLS[cell]["family"]
    if family == "event":
        return [(x, y[0]) for x, y in subjects]
    if family == "ordinal":
        return [(x, tuple(y.count(k) for k in (1, 2, 3))) for x, y in subjects]
    return [(x, sum(y)) for x, y in subjects]


def scalar_curvature(cell, theta, h):
    """The scalar curvature of the exact Fisher-Rao metric of one subject at `theta`, by central
    differences of the metric at step `h`. That of `N` subjects is this over `N`."""
    theta = np.asarray(theta, float)
    d = len(theta)
    memo = {}

    def g(shift):
        if shift not in memo:
            memo[shift] = expected_information(cell, theta + h * np.array(shift), 1)
        return memo[shift]

    def moved(*axes):
        shift = [0] * d
        for axis, sign in axes:
            shift[axis] += sign
        return g(tuple(shift))

    base = moved()
    inverse = np.linalg.inv(base)
    first = np.array([(moved((k, 1)) - moved((k, -1))) / (2 * h) for k in range(d)])
    second = np.empty((d, d, d, d))
    for k in range(d):
        for m in range(d):
            if k == m:
                second[k, k] = (moved((k, 1)) - 2 * base + moved((k, -1))) / h**2
            else:
                second[k, m] = (moved((k, 1), (m, 1)) - moved((k, 1), (m, -1))
                                - moved((k, -1), (m, 1)) + moved((k, -1), (m, -1))) / (4 * h**2)
    # first[k][i][j] = d_k g_ij; Christoffel symbols of the first kind, lower[l][i][j].
    lower = 0.5 * (first.transpose(2, 0, 1) + first.transpose(2, 1, 0) - first)
    # R_abcd = (d_b d_c g_ad + d_a d_d g_bc - d_a d_c g_bd - d_b d_d g_ac) / 2
    #          + g^ef (G_e,bc G_f,ad - G_e,bd G_f,ac), positive on a sphere.
    riemann = 0.5 * (np.einsum("bcad->abcd", second) + np.einsum("adbc->abcd", second)
                     - np.einsum("acbd->abcd", second) - np.einsum("bdac->abcd", second))
    riemann += np.einsum("ef,ebc,fad->abcd", inverse, lower, lower)
    riemann -= np.einsum("ef,ebd,fac->abcd", inverse, lower, lower)
    return float(np.einsum("ac,bd,abcd->", inverse, inverse, riemann))


def divergence(cell, theta, other):
    """One subject's Kullback-Leibler divergence of the law at `other` from the one at `theta`."""
    total = 0.0
    for x in (0.0, 1.0):
        _, m, p, _ = law(cell, theta, x)
        _, _, q, _ = law(cell, other, x, at=theta)
        keep = p > 1e-280
        # The terms q - p sum to zero and keep every term of a small divergence positive.
        r = q[keep] / p[keep]
        total += 0.5 * float((m[keep] * p[keep] * (r - 1 - np.log(r))).sum())
    return total


def wald_departure(cell, theta, subjects, z=1.959963984540054):
    """How far the likelihood is from the quadratic a Wald interval assumes: per coordinate and
    side, the expected drop of the loglikelihood of `subjects` subjects at the interval's limit
    (the other coordinates where the quadratic puts them) over the `z^2 / 2` it should be."""
    covariance = np.linalg.inv(expected_information(cell, theta, subjects))
    out = []
    for i in range(len(theta)):
        step = z * covariance[:, i] / math.sqrt(covariance[i, i])
        out.append([subjects * divergence(cell, theta, theta + side * step) / (0.5 * z * z)
                    for side in (-1, 1)])
    return out


def unit_diagonal(matrix):
    scale = 1 / np.sqrt(np.diag(matrix))
    return matrix * np.outer(scale, scale)


def smallest_unit_eigenvalue(matrix):
    """The smallest eigenvalue at unit diagonal; `None` where a diagonal entry is not positive,
    which already says the matrix is no information."""
    if not np.isfinite(matrix).all() or (np.diag(matrix) <= 0).any():
        return None
    return float(np.linalg.eigvalsh(unit_diagonal(matrix))[0])


def factor(candidate, exact):
    """The largest ratio between two informations in any direction (infinite where the candidate
    is not positive definite), and the candidate's relative eigenvalues."""
    root = np.linalg.inv(np.linalg.cholesky(exact))
    values = np.linalg.eigvalsh(root @ candidate @ root.T)
    if values[0] <= 0:
        return math.inf, values
    return float(max(values[-1], 1 / values[0])), values


def efficient(matrix, keep):
    """The information of the coordinates `keep` with the others estimated too."""
    rest = [i for i in range(len(matrix)) if i not in keep]
    block = matrix[np.ix_(keep, keep)]
    if not rest:
        return block
    cross = matrix[np.ix_(keep, rest)]
    return block - cross @ np.linalg.solve(matrix[np.ix_(rest, rest)], cross.T)


def self_check():
    """The enumeration against itself: probabilities sum to one, the information is the brute sum
    over every record vector where that is feasible, and the curvature is right on a known metric.
    """
    import itertools

    for cell in CELLS:
        assert all(abs(p - 1) < 1e-9 for p in total_probability(cell, truth(cell))), cell
    cell, theta = "binary_two", truth("binary_two")
    b0, b1, w = theta
    total = np.zeros((3, 3))
    for x in (0.0, 1.0):
        for y in itertools.product((0, 1), repeat=2):
            l = b0 + b1 * x + math.exp(w) * Z
            f = ZW * np.prod([np.where(v, expit(l), 1 - expit(l)) for v in y], axis=0)
            d = sum(y) - 2 * expit(l)
            dp = np.array([(f * d).sum(), (f * d * x).sum(), (f * d * math.exp(w) * Z).sum()])
            total += 0.5 * np.outer(dp, dp) / f.sum()
    assert np.allclose(total, expected_information(cell, theta, 1), rtol=1e-10)
    # A normal's mean and log-sd have constant curvature -1/2, scalar curvature -1.
    normal = lambda _c, t, _n: np.diag([math.exp(-2 * t[1]), 2.0])  # noqa: E731
    module = globals()
    kept = module["expected_information"]
    module["expected_information"] = normal
    try:
        assert abs(scalar_curvature("binary_two", np.array([0.3, 0.2]), 1e-3) + 1.0) < 1e-4
    finally:
        module["expected_information"] = kept


if __name__ == "__main__":
    self_check()
    for cell in CELLS:
        theta = truth(cell)
        info = expected_information(cell, theta, 200)
        values = np.linalg.eigvalsh(unit_diagonal(info))
        se = np.sqrt(np.diag(np.linalg.pinv(info)))
        line = f"{cell:14} smallest {values[0]:9.2e}  se {np.round(se, 3)}"
        if values[0] > 1e-8:
            r = [scalar_curvature(cell, theta, h) for h in (2e-2, 1e-2)]
            line += f"  R {r[0]:.3g} {r[1]:.3g}"
        print(line)
