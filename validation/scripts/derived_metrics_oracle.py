#!/usr/bin/env python3
"""Independent numpy/scipy reference for the derived-metrics reports (issue #64).

`python3 validation/scripts/derived_metrics_oracle.py .`

Every trajectory here is an analytic solution or a scipy `solve_ivp` solution written from the
model equations and the event document — nothing calls MANTRA. The metric definitions are
re-implemented with different numerics from the Rust reducers: scipy `quad` with declared kinks,
dense grids with bounded scalar refinement, and `brentq` for crossings. The comparison table it
writes is the evidence `validation/derived_metrics/README.md` embeds.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, optimize

GRID = 4001


# --------------------------------------------------------------------------- inputs

def params(model_path):
    model = json.loads(Path(model_path).read_text())["scientific_model"]
    return {p["id"]: p["value"] for p in model["parameters"]}


def subject_records(events_path):
    document = json.loads(Path(events_path).read_text())
    by_subject = {}
    for record in document["records"]:
        by_subject.setdefault(record["subject"], []).append(record)
    return by_subject


# --------------------------------------------------------------------------- trajectories

class Trajectory:
    """`value(t, side)` plus the times where the trajectory jumps, kinks or changes dynamics."""

    def __init__(self, jumps, kinks=()):
        self.jumps = sorted(set(jumps))
        self.kink_times = sorted(set(kinks))

    def value(self, t, side="after"):
        raise NotImplementedError

    def flat_intervals(self, level, lo, hi):
        return []


class Oral(Trajectory):
    def __init__(self, p, doses, eta):
        self.cl = p["CL"] * math.exp(eta[0])
        self.v = p["V"] * math.exp(eta[1])
        self.ka = p["KA"] * math.exp(eta[2]) if "KA" in p else p["Ka"] * math.exp(eta[2])
        self.doses = doses
        super().__init__([t for t, _ in doses])

    def value(self, t, side="after"):
        k = self.cl / self.v
        total = 0.0
        for time, amount in self.doses:
            if time < t or (time == t and side == "after"):
                tau = t - time
                total += amount * self.ka / (self.v * (self.ka - k)) * (
                    math.exp(-k * tau) - math.exp(-self.ka * tau)
                )
        return total


class ZeroOrder(Trajectory):
    def __init__(self, p, doses):
        self.k0, self.v = p["K0"], p["V"]
        self.doses = sorted(doses)
        depletions = []
        amount, time = 0.0, 0.0
        for dose_time, dose_amount in self.doses:
            amount = max(amount - self.k0 * (dose_time - time), 0.0)
            time = dose_time
            amount += dose_amount
            depletions.append(dose_time + amount / self.k0)
        self.depletions = depletions
        super().__init__([t for t, _ in self.doses], kinks=depletions)

    def value(self, t, side="after"):
        amount, time = 0.0, 0.0
        for dose_time, dose_amount in self.doses:
            if dose_time > t or (dose_time == t and side == "before"):
                break
            amount = max(amount - self.k0 * (dose_time - time), 0.0) + dose_amount
            time = dose_time
        return max(amount - self.k0 * (t - time), 0.0) / self.v

    def flat_intervals(self, level, lo, hi):
        if level != 0.0:
            return []
        out = []
        for i, depleted in enumerate(self.depletions):
            nxt = self.doses[i + 1][0] if i + 1 < len(self.doses) else math.inf
            a, b = max(depleted, lo), min(nxt, hi)
            if b > a:
                out.append((a, b))
        return out


class StepCovariate(Trajectory):
    def __init__(self, p, doses, series):
        self.p, self.doses, self.series = p, doses, sorted(series)
        super().__init__([t for t, _ in doses] + [t for t, _ in series])

    def cl(self, t):
        weight = None
        for time, value in self.series:
            if time <= t:
                weight = value
        return self.p["CL"] * (weight / 70.0) ** self.p["THETA_ALLO"]

    def value(self, t, side="after"):
        # State is continuous across a covariate change: integrate the decay piecewise.
        (dose_time, dose_amount), = self.doses
        amount, time = dose_amount, dose_time
        marks = [s for s, _ in self.series if dose_time < s < t] + [t]
        for mark in marks:
            amount *= math.exp(-(self.cl(time) / self.p["V"]) * (mark - time))
            time = mark
        return amount / self.p["V"]


class IndirectResponse(Trajectory):
    def __init__(self, p, doses, endpoint):
        (dose_time, amount), = doses
        assert dose_time == 0.0

        def rhs(_t, y):
            conc = y[0] / p["V"]
            return [
                -(p["CL"] / p["V"]) * y[0],
                p["KIN"] * (1.0 - p["IMAX"] * conc / (p["IC50"] + conc)) - p["KOUT"] * y[1],
            ]

        self.solution = integrate.solve_ivp(
            rhs, (0.0, 200.0), [amount, p["KIN"] / p["KOUT"]],
            method="DOP853", rtol=1e-13, atol=1e-13, dense_output=True,
        )
        self.index = {"CONC": 0, "RESP": 1}[endpoint]
        super().__init__([0.0])

    def value(self, t, side="after"):
        return float(self.solution.sol(t)[self.index])


class ODERegimen(Trajectory):
    """A periodic regimen simulated with scipy `solve_ivp` (rtol 1e-12) — no MANTRA kernel."""

    STATE = {"iv": ["central"], "oral": ["central", "depot"], "two_comp": ["Central", "Peripheral"],
             "pd": ["Central", "Response"]}

    def __init__(self, p, kind, regimen, cycles, endpoint):
        self.kind, self.p, self.endpoint = kind, p, endpoint
        self.tau = regimen["period"]
        names = self.STATE[kind]
        self.names = names
        y0 = {"iv": [p.get("A0", 0.0)], "oral": [0.0, 0.0], "two_comp": [0.0, 0.0],
              "pd": [0.0, p.get("KIN", 0.0) / p.get("KOUT", 1.0)]}[kind]
        events = sorted(((k * self.tau + a["offset"], a) for k in range(cycles)
                         for a in regimen["cycle"]), key=lambda e: e[0])
        end = cycles * self.tau
        times = sorted({t for t, _ in events})
        self.intervals, self.y_initial = [], list(y0)
        y, now = list(y0), 0.0
        for t in times + [end]:
            if t > now:
                sol = integrate.solve_ivp(self.rhs, (now, t), y, method="DOP853", rtol=1e-12,
                                          atol=1e-14, dense_output=True)
                self.intervals.append((now, t, sol))
                y = list(sol.y[:, -1])
                now = t
            for et, action in events:
                if et == t and action["kind"] == "dose":
                    y[self.dose_index(action)] += action["amount"]
            if t < end:
                self.starts = getattr(self, "starts", []) + [t]
        # `now` intervals start post-event: rebuild post-event start states are implicit in sol
        super().__init__(times)

    def dose_index(self, action):
        if self.kind == "oral":
            return 1 if action["administration"] == "extravascular" else 0
        return 0

    def rhs(self, _t, y):
        p = self.p
        if self.kind == "iv":
            return [-(p["CL"] / p["V"]) * y[0]]
        if self.kind == "oral":
            ka, k = p["Ka"], p["CL"] / p["V"]
            return [ka * y[1] - k * y[0], -ka * y[1]]
        if self.kind == "two_comp":
            k10, k12, k21 = p["CL"] / p["V1"], p["Q"] / p["V1"], p["Q"] / p["V2"]
            return [-(k10 + k12) * y[0] + k21 * y[1], k12 * y[0] - k21 * y[1]]
        conc = y[0] / p["V"]
        return [-(p["CL"] / p["V"]) * y[0],
                p["KIN"] * (1 - p["IMAX"] * conc / (p["IC50"] + conc)) - p["KOUT"] * y[1]]

    def state_at(self, t, side="after"):
        last = len(self.intervals) - 1
        for i, (a, b, sol) in enumerate(self.intervals):
            # an interval starts post-event, so `after` at a shared boundary belongs to the next one
            if a <= t < b or (i == last and t == b):
                if t == a and side == "before":
                    if i == 0:
                        return list(self.y_initial)
                    pa, pb, psol = self.intervals[i - 1]
                    return list(psol.sol(pb))
                return list(sol.sol(t))
        raise ValueError(t)

    def output(self, y):
        p = self.p
        if self.kind in ("iv", "oral"):
            return y[0] / p["V"]
        if self.kind == "two_comp":
            return y[0]
        return y[1] if self.endpoint == "RESP" else y[0]

    def value(self, t, side="after"):
        return self.output(self.state_at(t, side))


def regimen_evidence(case, request, report, traj_factory):
    """Independent convergence bookkeeping: own boundary states, own residuals, own analysed cycle."""
    regimen = request["regimen"]
    burn_in = regimen["burn_in"]
    tau = regimen["period"]
    if burn_in["kind"] == "fixed_cycles":
        return burn_in["count"] - 1, None, False
    cycles = burn_in["maximum_cycles"] + 1
    traj = traj_factory(cycles)
    atol, rtol = burn_in["absolute_tolerance"], burn_in["relative_tolerance"]
    states = [traj.state_at(k * tau, "before") for k in range(cycles)]
    history = [max(abs(a - b) / (atol + rtol * abs(a)) for a, b in zip(states[k], states[k - 1]))
               for k in range(1, cycles)]
    below, analysed = 0, burn_in["maximum_cycles"]
    converged = False
    for k, r in enumerate(history, start=1):
        below = below + 1 if r <= 1.0 else 0
        if below >= burn_in["consecutive_cycles"]:
            analysed, converged = k, True
            break
    return analysed, history, converged


# --------------------------------------------------------------------------- metric reference

def segments(traj, start, end, side, end_side=None):
    end_side = end_side or side
    cuts = [t for t in traj.jumps + traj.kink_times if start < t < end]
    edges = [start] + sorted(set(cuts)) + [end]
    jumps = set(traj.jumps)
    segs = [(a, b, "after", "before") for a, b in zip(edges, edges[1:])]
    points = []
    if start in jumps and side == "before":
        points.append((start, "before"))
    if end in jumps and end_side == "after" and end > start:
        points.append((end, "after"))
    return segs, points


def reference_metric(traj, spec, window, side, scale, end_side=None):
    """Returns dict(status, value, time) for one metric on a continuous trajectory."""
    start, end = window
    segs, points = segments(traj, start, end, side, end_side)
    f = lambda t, s="after": scale * traj.value(t, s)  # noqa: E731
    kind = spec["kind"]
    if kind == "value_at_time":
        return {"status": "ok", "value": f(spec["time"], spec.get("event_side", "after")), "time": None}
    if kind in ("integral", "time_weighted_average", "integral_to_infinity"):
        total = 0.0
        for a, b, _, _ in segs:
            pts = [k for k in traj.kink_times if a < k < b]
            total += integrate.quad(lambda t: f(t), a, b, epsabs=1e-13, epsrel=1e-13,
                                    limit=500, points=pts or None)[0]
        if kind == "integral_to_infinity":
            # Issue #237: an independent quadrature of the same trajectory to infinity, never
            # the generator MANTRA certifies its tail from.
            total += integrate.quad(lambda t: f(t), end, np.inf, epsabs=1e-13, epsrel=1e-13,
                                    limit=500)[0]
        value = total / (end - start) if kind == "time_weighted_average" else total
        return {"status": "ok", "value": value, "time": None}
    # sampled points along the path for extrema / crossings / durations
    grids = []
    for a, b, left, right in segs:
        ts = np.linspace(a, b, GRID)
        ys = np.array([f(t) for t in ts[1:-1]])
        ys = np.concatenate([[f(a, left)], ys, [f(b, right)]])
        grids.append((ts, ys))
    for t, s in points:
        grids.append((np.array([t]), np.array([f(t, s)])))
    if kind in ("maximum", "minimum", "time_of_maximum", "time_of_minimum"):
        sign = 1.0 if "maximum" in kind else -1.0
        cands = []
        for ts, ys in grids:
            sc = sign * ys
            for i in range(len(ts)):
                left = sc[i - 1] if i > 0 else -np.inf
                right = sc[i + 1] if i + 1 < len(ts) else -np.inf
                if sc[i] >= left and sc[i] >= right:
                    t_best, s_best = ts[i], sc[i]
                    if 0 < i < len(ts) - 1:
                        res = optimize.minimize_scalar(
                            lambda t: -sign * f(t), bounds=(ts[i - 1], ts[i + 1]),
                            method="bounded", options={"xatol": 1e-13})
                        if -res.fun * 1.0 >= s_best:
                            t_best, s_best = res.x, -res.fun
                    plateau = (0 < i < len(ts) - 1 and abs(sc[i - 1] - sc[i]) < 1e-12
                               and abs(sc[i + 1] - sc[i]) < 1e-12)
                    cands.append((t_best, s_best, plateau))
        best = max(c[1] for c in cands)
        tied = [c for c in cands if abs(c[1] - best) <= 1e-8 + 1e-6 * abs(best)]
        value = sign * best
        if kind in ("maximum", "minimum"):
            return {"status": "ok", "value": value, "time": None}
        if any(c[2] for c in tied):
            return {"status": "flat_plateau", "value": value, "time": None}
        times = [c[0] for c in tied]
        tie = spec["tie"]
        return {"status": "ok", "value": value, "time": min(times) if tie == "first" else max(times)}
    threshold = spec["threshold"]
    # ordered (time, g, segment) trace; two consecutive entries of different segments are a jump
    trace = []
    for index, (ts, ys) in enumerate(grids):
        for t, y in zip(ts, ys):
            trace.append((t, y - threshold, index))
    crossings = []
    last = None
    for i, (t, g, seg) in enumerate(trace):
        sign = 0 if abs(g) <= 1e-9 else (1 if g > 0 else -1)
        if sign == 0:
            continue
        if last is not None and sign != last[1]:
            j = last[0]
            if i == j + 1:
                if trace[j][2] != seg:
                    ct = t  # a jump across a boundary crosses at the boundary time
                else:
                    ct = optimize.brentq(lambda x: f(x) - threshold, trace[j][0], t, xtol=1e-14)
            else:
                ct = trace[j + 1][0]  # a run of exact-threshold samples starts at its first node
            crossings.append((ct, sign > 0))
        last = (i, sign)
    if kind == "first_crossing":
        want = spec["direction"]
        for ct, rising in crossings:
            if want == "either" or (want == "rising") == rising:
                return {"status": "ok", "value": None, "time": ct}
        return {"status": "no_crossing", "value": None, "time": None}
    above = kind == "duration_above"
    non_strict = spec["boundary"] == "non_strict"
    total = 0.0
    for a, b, _, _ in segs:
        pieces = sorted({a, b} | {c for c, _ in crossings if a < c < b}
                        | {k for k in traj.kink_times if a < k < b})
        flats = traj.flat_intervals(threshold, a, b)
        for lo, hi in zip(pieces, pieces[1:]):
            mid = 0.5 * (lo + hi)
            g = f(mid) - threshold
            g = g if above else -g
            in_flat = any(x <= mid <= y for x, y in flats)
            if in_flat:
                total += (hi - lo) if non_strict else 0.0
            elif g > 0:
                total += hi - lo
    return {"status": "ok", "value": total, "time": None}


def sampled_reference(traj, spec, request):
    trajectory = request["trajectory"]
    side = trajectory.get("event_side", "after")
    ts = np.array(trajectory["times"])
    ys = np.array([request["target"].get("scale", {}).get("factor", 1.0) * traj.value(t, side)
                   for t in ts])
    kind = spec["kind"]
    if kind == "integral":
        return {"status": "ok", "value": float(np.trapz(ys, ts)), "time": None}
    if kind in ("maximum", "time_of_maximum"):
        i = int(np.argmax(ys))
        return {"status": "ok", "value": float(ys[i]),
                "time": float(ts[i]) if kind == "time_of_maximum" else None}
    threshold = spec["threshold"]
    g = ys - threshold
    if kind == "first_crossing":
        for i in range(len(g) - 1):
            if g[i] < 0 <= g[i + 1] and spec["direction"] in ("rising", "either"):
                return {"status": "ok", "value": None,
                        "time": float(ts[i] + (ts[i + 1] - ts[i]) * (-g[i]) / (g[i + 1] - g[i]))}
        return {"status": "no_crossing", "value": None, "time": None}
    if kind == "duration_above":
        total = 0.0
        for i in range(len(g) - 1):
            a, b, w = g[i], g[i + 1], ts[i + 1] - ts[i]
            if a > 0 and b > 0:
                total += w
            elif a > 0 >= b:
                total += w * a / (a - b)
            elif a <= 0 < b:
                total += w * b / (b - a)
        return {"status": "ok", "value": float(total), "time": None}
    raise ValueError(kind)


# --------------------------------------------------------------------------- cases

def build_trajectory(case, subject, records, p, request):
    doses = [(r["time"], r["amount"]) for r in records
             if r["kind"] in ("dose", "bolus_dose", "extravascular_dose") and r.get("amount")]
    kind = case["trajectory"]
    if kind == "oral":
        return Oral(p, doses, case.get("eta", [0.0, 0.0, 0.0]))
    if kind == "zero_order":
        return ZeroOrder(p, doses)
    if kind == "step_covariate":
        series = [(r["time"], r["value"]) for r in records if r["kind"] == "series_event"]
        return StepCovariate(p, doses, series)
    if kind == "indirect_response":
        return IndirectResponse(p, doses, request["target"]["endpoint"])
    raise ValueError(kind)


def compare(root):
    root = Path(root)
    manifest = json.loads((root / "validation/derived_metrics/fixtures/cases.json").read_text())
    rows = []
    steady_rows = []
    for case in manifest["cases"]:
        if case.get("layer") not in (None, "regimen"):
            continue
        request = json.loads((root / case["request_path"]).read_text())
        report = json.loads((root / case["report_path"]).read_text())
        p = params(root / case["model"])
        records = subject_records(root / case["events"])
        scale = request["target"].get("scale", {}).get("factor", 1.0)
        trajectory = request["trajectory"]
        regimen_info = None
        if case.get("layer") == "regimen":
            regimen = request["regimen"]
            factory = lambda cycles: ODERegimen(  # noqa: E731
                p, case["regimen_kind"], regimen, cycles, request["target"]["endpoint"])
            analysed, history, converged = regimen_evidence(case, request, report, factory)
            total_cycles = (regimen["burn_in"]["count"] if regimen["burn_in"]["kind"] == "fixed_cycles"
                            else regimen["burn_in"]["maximum_cycles"] + 1)
            regimen_info = {"t0": analysed * regimen["period"], "traj": factory(total_cycles),
                            "history": history, "analysed": analysed, "converged": converged}
        if regimen_info:
            evidence = report["results"][0]["steady_state"]
            criterion = evidence.get("criterion")
            big = []
            if criterion and regimen_info["history"]:
                for mine, theirs in zip(criterion["residual_history"], regimen_info["history"]):
                    if mine > 1e3:
                        big.append(abs(mine - theirs) / abs(theirs))
            expected_converged = regimen_info["converged"]
            steady_rows.append({
                "case": case["id"], "policy": evidence["policy"],
                "mantra_converged": evidence["converged"], "oracle_converged": expected_converged,
                "mantra_analysed_cycle": round(evidence["analysed_cycle_start"] / request["regimen"]["period"]),
                "oracle_analysed_cycle": regimen_info["analysed"],
                "max_relative_residual_difference": max(big) if big else None,
                "residuals_compared": len(big),
                "passed": bool(
                    evidence["converged"] == expected_converged
                    and abs(round(evidence["analysed_cycle_start"] / request["regimen"]["period"])
                            - regimen_info["analysed"]) <= 1
                    and (not big or max(big) < 1e-4)),
            })
        for result in report["results"]:
            if regimen_info:
                traj = regimen_info["traj"]
            else:
                traj = build_trajectory(case, result["subject"], records[result["subject"]], p, request)
            for metric in result["metrics"]:
                spec = next(m for m in request["metrics"] if m["id"] == metric["id"])
                if trajectory["kind"] == "sampled_prediction":
                    ref = sampled_reference(traj, spec, request)
                elif regimen_info:
                    t0 = regimen_info["t0"]
                    shifted = dict(spec)
                    if spec["kind"] == "value_at_time":
                        shifted["time"] = spec["time"] + t0
                    ref = reference_metric(
                        traj, shifted, (trajectory["window"]["start"] + t0, trajectory["window"]["end"] + t0),
                        trajectory.get("event_side"), scale, trajectory.get("end_event_side"))
                    if ref["time"] is not None:
                        ref["time"] -= t0
                    if case.get("expect_not_converged") and ref["status"] == "ok":
                        ref["status"] = "not_converged"
                else:
                    ref = reference_metric(
                        traj, spec, (trajectory["window"]["start"], trajectory["window"]["end"]),
                        trajectory.get("event_side"), scale)
                errors = []
                for key in ("value", "time"):
                    got, want = metric.get(key), ref[key]
                    if (got is None) != (want is None):
                        errors.append(math.inf)
                    elif got is not None:
                        errors.append(abs(got - want) / max(1.0, abs(want)))
                error = max(errors) if errors else 0.0
                rows.append({
                    "case": case["id"], "subject": result["subject"], "metric": metric["id"],
                    "kind": spec["kind"], "mantra_status": metric["status"],
                    "oracle_status": ref["status"],
                    "mantra_value": metric.get("value"), "oracle_value": ref["value"],
                    "mantra_time": metric.get("time"), "oracle_time": ref["time"],
                    "error": error, "tolerance": case["tolerance"],
                    "evaluations": metric["certificate"]["evaluations"],
                    "passed": bool(metric["status"] == ref["status"] and error <= case["tolerance"]),
                })
    return rows, steady_rows


# --------------------------------------------------------------------------- distributions

QUANTILE_PROBABILITIES = (0.05, 0.25, 0.5, 0.75, 0.95)
WINDOW = 24.0
THRESHOLD = 2.0


def bateman_metrics(cl, v, ka, dose):
    """Closed-form oral metrics over [0, WINDOW], vectorised over draws (arrays)."""
    k = cl / v
    coef = dose * ka / (v * (ka - k))
    auc = coef * ((1 - np.exp(-k * WINDOW)) / k - (1 - np.exp(-ka * WINDOW)) / ka)
    tmax = np.minimum(np.log(ka / k) / (ka - k), WINDOW)
    conc = lambda t: coef * (np.exp(-k * t) - np.exp(-ka * t))  # noqa: E731
    cmax = conc(tmax)
    # time above the threshold: one rising and (if it falls back inside the window) one falling root
    lo, hi = np.zeros_like(k), tmax.copy()
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        below = conc(mid) < THRESHOLD
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    rise = 0.5 * (lo + hi)
    lo, hi = tmax.copy(), np.full_like(k, WINDOW)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        above = conc(mid) > THRESHOLD
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    fall = np.where(conc(np.full_like(k, WINDOW)) > THRESHOLD, WINDOW, 0.5 * (lo + hi))
    above_time = np.where(cmax > THRESHOLD, fall - rise, 0.0)
    return {"auc_0_24": auc, "cmax": cmax, "tmax": tmax, "time_above_2": above_time}


def statistics(values):
    return {"mean": float(np.mean(values)),
            **{f"q{int(p * 100):02d}": float(np.quantile(values, p)) for p in QUANTILE_PROBABILITIES}}


def mantra_statistics(summary):
    out = {"mean": summary["mean"]}
    for probability, value in summary["quantiles"]:
        out[f"q{int(round(probability * 100)):02d}"] = value
    return out


def population_sample(case, root, n=100_000, seed=1234):
    """(cl, v, ka) arrays per subject-independent draw for the population layer."""
    model = json.loads((root / case["model"]).read_text())["scientific_model"]
    p = params(root / case["model"])
    omega = np.array(model["random_effects"][0]["covariance"])
    eta = np.random.default_rng(seed).multivariate_normal(np.zeros(len(omega)), omega, size=n)
    ka = p.get("Ka", p.get("KA")) * (np.exp(eta[:, 2]) if eta.shape[1] > 2 else 1.0)
    return [(p["CL"] * np.exp(eta[:, 0]), p["V"] * np.exp(eta[:, 1]), ka)]


def uncertainty_samples(case, root, per_draw=20_000, seed=4321):
    report = json.loads((root / case["uncertainty_report"]).read_text())
    rng = np.random.default_rng(seed)
    samples = []
    for draw in report["draws"]:
        cl, v, ka, _sa, _sp, var_cl, cov, var_v = draw["natural_values"]
        eta = rng.multivariate_normal([0.0, 0.0], [[var_cl, cov], [cov, var_v]], size=per_draw)
        samples.append((cl * np.exp(eta[:, 0]), v * np.exp(eta[:, 1]), np.full(per_draw, ka)))
    return samples


def bootstrap_se(groups, layer, size, replicates=300, seed=99):
    """Standard error of each statistic for a MANTRA-sized sample, by resampling the oracle."""
    rng = np.random.default_rng(seed)
    collected = []
    for _ in range(replicates):
        if layer == "population":
            sample = rng.choice(groups[0], size=size)
        else:
            draws = rng.integers(0, len(groups), size=len(groups))
            inner = size // len(groups)
            sample = np.concatenate([rng.choice(groups[d], size=inner) for d in draws])
        collected.append(statistics(sample))
    return {key: float(np.std([c[key] for c in collected], ddof=1)) for key in collected[0]}


def distribution_rows(root):
    root = Path(root)
    manifest = json.loads((root / "validation/derived_metrics/fixtures/cases.json").read_text())
    rows, controls = [], []
    for case in manifest["cases"]:
        layer = case.get("layer")
        if layer not in ("population", "parameter_uncertainty"):
            continue
        report = json.loads((root / case["report_path"]).read_text())
        records = subject_records(root / case["events"])
        samples = population_sample(case, root) if layer == "population" else uncertainty_samples(case, root)
        for summary in report["population_summaries"]:
            (_, dose), = [(t, a) for t, a in
                          [(r["time"], r["amount"]) for r in records[summary["subject"]]
                           if r["kind"] == "dose"]]
            groups = [bateman_metrics(cl, v, ka, dose)[summary["metric_id"]] for cl, v, ka in samples]
            pooled = np.concatenate(groups)
            oracle = statistics(pooled)
            size = summary["summarised"]
            se = bootstrap_se(groups if layer != "population" else [pooled], layer, size)
            got = mantra_statistics(summary)
            for key, value in got.items():
                z = (value - oracle[key]) / se[key] if se[key] > 0 else 0.0
                rows.append({"case": case["id"], "layer": layer, "subject": summary["subject"],
                             "metric": summary["metric_id"], "statistic": key, "mantra": value,
                             "oracle": oracle[key], "standard_error": se[key], "z": z,
                             "requested": summary["requested"], "evaluated": summary["evaluated"],
                             "failed": summary["failed"], "summarised": summary["summarised"],
                             "passed": bool(abs(z) <= case["tolerance"]
                                            and summary["summarised"] == summary["requested"])})
        # the negative control: a metric of the mean curve is not the mean of per-draw metrics
        # every parameter draw contributes, so the mean curve averages the same population the
        # per-draw metrics were pooled over
        per = max(1, 20000 // len(samples))
        cl = np.concatenate([g[0][:per] for g in samples])
        v = np.concatenate([g[1][:per] for g in samples])
        ka = np.concatenate([g[2][:per] for g in samples])
        idx = slice(0, len(cl))
        t = np.linspace(0.0, WINDOW, 2401)[:, None]
        k = cl[idx] / v[idx]
        curve = (dose * ka[idx] / (v[idx] * (ka[idx] - k)) * (np.exp(-k * t) - np.exp(-ka[idx] * t))).mean(axis=1)
        pooled_cmax = np.concatenate(
            [bateman_metrics(c, vv, kk, dose)["cmax"] for c, vv, kk in samples])
        subject_summary = next(s for s in report["population_summaries"]
                               if s["metric_id"] == "cmax" and s["subject"] == "subject-1")
        controls.append({"case": case["id"], "mean_of_per_draw_cmax_mantra": subject_summary["mean"],
                         "mean_of_per_draw_cmax_oracle": float(pooled_cmax.mean()),
                         "cmax_of_mean_curve": float(curve.max()),
                         "difference": subject_summary["mean"] - float(curve.max())})
    return rows, controls


def main(root):
    rows, steady_rows = compare(root)
    distributions, controls = distribution_rows(root)
    out = Path(root) / "validation/derived_metrics/reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "oracle_comparison.json").write_bytes((json.dumps(rows, indent=1, default=float) + "\n").encode())
    (out / "steady_state_comparison.json").write_bytes((json.dumps(steady_rows, indent=1) + "\n").encode())
    (out / "distribution_comparison.json").write_bytes(
        (json.dumps({"rows": distributions, "mean_curve_controls": controls}, indent=1) + "\n").encode())
    failed = [r for r in rows if not r["passed"]] + [r for r in steady_rows if not r["passed"]]
    bad = [r for r in distributions if not r["passed"]]
    print(f"{len(rows) - len([r for r in rows if not r['passed']])}/{len(rows)} derived-metric rows agree with the oracle; "
          f"{sum(r['passed'] for r in steady_rows)}/{len(steady_rows)} steady-state convergence records agree")
    print(f"{len(distributions) - len(bad)}/{len(distributions)} distribution statistics within "
          f"tolerance of the independent population reference")
    for c in controls:
        print("mean-curve control", c["case"], "mean per-draw Cmax %.4f vs Cmax of mean curve %.4f"
              % (c["mean_of_per_draw_cmax_mantra"], c["cmax_of_mean_curve"]))
        if c["difference"] <= 0.02:
            bad.append(c)
    for r in failed:
        print("FAIL", r)
    for r in bad:
        print("FAIL", r)
    return 1 if failed or bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
