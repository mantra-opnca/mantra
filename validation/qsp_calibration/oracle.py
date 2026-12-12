"""An independent oracle for the QSP demonstrator (issue #329, docs/qsp.md).

The ligand-receptor-signal model's right-hand side is written here by hand from its build script,
not read from the package, and solved by scipy's Radau at rtol 1e-10. Nothing in this file calls
MANTRA. It provides trajectories, both objectives and their reference values.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp

RTOL = 1e-10
ATOL = 1e-12

# The demonstrator's estimated parameters, in the package's order.
PARAMETERS = ("KON", "KOFF", "KINT", "KSYN", "KDEG", "KACT", "KS", "FI")


def rhs(_t, y, p):
    lig, rec, cpx, sig = y
    v = p["V"]
    bind = p["KON"] * lig * rec / v
    kact = p["KACT"] * (1.0 - p["INHIB"] * p["FI"])
    return [
        -bind + p["KOFF"] * cpx,
        p["KSYN"] * v - p["KDEG"] * rec - bind + p["KOFF"] * cpx,
        bind - (p["KOFF"] + p["KINT"]) * cpx,
        kact * cpx / v - p["KS"] * sig,
    ]


def initial_state(p):
    return [p["L0"] * p["V"], p["KSYN"] / p["KDEG"] * p["V"], 0.0, 0.0]


def trajectory(p, times, doses=()):
    """COMPLEX (C/V) and SIGNAL (S) at `times`; `doses` are (time, amount into L) bolus pairs.

    A record at a dose's time reads the state before the dose: the demonstrator orders its
    samples there before the dose (lower `order`s than the dose's 10; docs/qsp.md, "The compile
    path").
    """
    times = sorted({float(t) for t in times})
    dose_at = {}
    for d_time, amount in doses:
        dose_at[float(d_time)] = dose_at.get(float(d_time), 0.0) + float(amount)
    stops = sorted({*times, *dose_at})
    y = np.array(initial_state(p), dtype=float)
    t_now = 0.0
    out = {}
    for stop in stops:
        if stop > t_now:
            sol = solve_ivp(rhs, (t_now, stop), y, method="Radau", rtol=RTOL, atol=ATOL, args=(p,))
            if not sol.success:
                raise RuntimeError(sol.message)
            y = sol.y[:, -1].copy()
            t_now = stop
        if stop in times:
            out[stop] = (y[2] / p["V"], y[3])
        y[0] += dose_at.get(stop, 0.0)
    return out


def proportional_normal_nll(y, h, sigma_prop):
    """-log N(y; h, (sigma_prop * h)^2), constants included."""
    sd = sigma_prop * abs(h)
    return 0.5 * math.log(2.0 * math.pi) + math.log(sd) + 0.5 * ((y - h) / sd) ** 2
