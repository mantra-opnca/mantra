#!/usr/bin/env python3
"""An independent sequential interacting multiple-model filter (issue #293, `docs/segmented-iov.md`
section 10; Bayard and Jelliffe 2004), for the one-compartment IV model the IMM study uses:
`CL_i = CL exp(ETA_CL)`, `V_i = V exp(ETA_V)`, bolus and zero-order infusion doses, additive normal
error. Nothing of MANTRA's algorithm: its own closed form, interval by interval, its own mixing,
scoring and update. It shares the serialized documents only.

    from imm_reference import filter_subject
"""

import math

import numpy as np


def individual(parameters, eta):
    return parameters["CL"] * math.exp(eta[0]), parameters["V"] * math.exp(eta[1])


def advance(amount, dt, k, rate):
    """`dA/dt = rate - k A` over `dt` from `amount`."""
    if dt <= 0.0:
        return amount
    decay = math.exp(-k * dt)
    return amount * decay + rate / k * (1.0 - decay)


def doses_of(records):
    """`(start, length, amount)` of every dose: a bolus has length zero."""
    out = []
    for r in records:
        if r["kind"] != "dose":
            continue
        start = r["time"] + r.get("lag", 0.0)
        if r.get("duration"):
            length = r["duration"]
        elif r.get("rate"):
            length = r["amount"] / r["rate"]
        else:
            length = 0.0
        out.append((start, length, r["amount"] * r.get("bioavailability", 1.0)))
    return out


def amount_between(amount, t0, t1, k, doses):
    """The amount at `t1` from `amount` at `t0`, every dose's bolus or infusion applied, with each
    piece between consecutive breakpoints solved exactly. A bolus at `t0` is already in `amount`."""
    breaks = sorted({t0, t1, *[s for s, _, _ in doses if t0 < s < t1],
                     *[s + l for s, l, _ in doses if l > 0 and t0 < s + l < t1]})
    for a, b in zip(breaks, breaks[1:]):
        rate = sum(m / l for s, l, m in doses if l > 0 and s <= a and b <= s + l + 1e-12)
        amount = advance(amount, b - a, k, rate)
        amount += sum(m for s, l, m in doses if l == 0 and s == b and b < t1)
    return amount


def filter_subject(parameters, sigma, points, weights, records, grid, p_jump):
    """The filter over one subject's records (sorted in execution order, doses before a
    simultaneous observation unless their `order` says otherwise). Returns one entry per update:
    `(time, probabilities, log predictive density, [(time, predictive mean, filtered mean)])`."""
    n = len(points)
    prior = np.array(weights, dtype=float)
    prior /= prior.sum()
    pi = np.full((n, n), p_jump / (n - 1) if n > 1 else 0.0)
    np.fill_diagonal(pi, 1.0 - p_jump)
    doses = doses_of(records)
    if grid == "each_observation":
        ends = [i for i, r in enumerate(records) if r["kind"] == "observation"]
    else:
        ends = [i - 1 for i, r in enumerate(records) if r["kind"] == "dose" and i > 0]
        ends.append(len(records) - 1)
        ends = sorted(set(ends))
    mu = prior.copy()
    states = np.zeros(n)
    t_previous = None
    previous = -1
    out = []
    for end in ends:
        c = pi.T @ mu
        x0 = np.zeros(n)
        for j in range(n):
            if t_previous is None:
                x0[j] = 0.0
            elif c[j] > 0.0:
                x0[j] = float(np.dot(pi[:, j] * mu, states)) / c[j]
            else:
                x0[j] = states[j]
        segment = records[previous + 1:end + 1]
        t_start = segment[0]["time"] if t_previous is None else t_previous
        observations = [r for r in segment if r["kind"] == "observation"]
        predictions = np.zeros((n, len(observations)))
        nll = np.zeros(n)
        end_state = np.zeros(n)
        for j in range(n):
            cl, v = individual(parameters, points[j])
            k = cl / v
            # Boluses at the start of an interval, at or after its own records' start.
            amount = x0[j]
            t = t_start
            o = 0
            for r in segment:
                amount = amount_between(amount, t, r["time"], k, doses)
                t = r["time"]
                if r["kind"] == "dose" and r["time"] + r.get("lag", 0.0) == t and not doses_of([r])[0][1]:
                    amount += doses_of([r])[0][2]
                elif r["kind"] == "observation":
                    prediction = amount / v
                    predictions[j, o] = prediction
                    residual = r["value"] - prediction
                    nll[j] += 0.5 * math.log(2 * math.pi * sigma ** 2) + 0.5 * residual ** 2 / sigma ** 2
                    o += 1
            end_state[j] = amount
        with np.errstate(divide="ignore"):
            log_w = np.log(c) - nll
        top = log_w.max()
        log_total = top + math.log(np.exp(log_w - top).sum())
        filtered = np.exp(log_w - log_total)
        out.append((records[end]["time"], filtered.tolist(), log_total,
                    [(r["time"], float(c @ predictions[:, i]), float(filtered @ predictions[:, i]))
                     for i, r in enumerate(observations)]))
        mu = filtered
        states = end_state
        t_previous = records[end]["time"]
        previous = end
    return out
