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


# --------------------------------------------------------------------------- metric reference

def segments(traj, start, end, side):
    cuts = [t for t in traj.jumps + traj.kink_times if start < t < end]
    edges = [start] + sorted(set(cuts)) + [end]
    jumps = set(traj.jumps)
    segs = [(a, b, "after", "before") for a, b in zip(edges, edges[1:])]
    points = []
    if start in jumps and side == "before":
        points.append((start, "before"))
    if end in jumps and side == "after" and end > start:
        points.append((end, "after"))
    return segs, points


def reference_metric(traj, spec, window, side, scale):
    """Returns dict(status, value, time) for one metric on a continuous trajectory."""
    start, end = window
    segs, points = segments(traj, start, end, side)
    f = lambda t, s="after": scale * traj.value(t, s)  # noqa: E731
    kind = spec["kind"]
    if kind == "value_at_time":
        return {"status": "ok", "value": f(spec["time"], spec.get("event_side", "after")), "time": None}
    if kind in ("integral", "time_weighted_average"):
        total = 0.0
        for a, b, _, _ in segs:
            pts = [k for k in traj.kink_times if a < k < b]
            total += integrate.quad(lambda t: f(t), a, b, epsabs=1e-13, epsrel=1e-13,
                                    limit=500, points=pts or None)[0]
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
    for case in manifest["cases"]:
        request = json.loads((root / case["request_path"]).read_text())
        report = json.loads((root / case["report_path"]).read_text())
        p = params(root / case["model"])
        records = subject_records(root / case["events"])
        scale = request["target"].get("scale", {}).get("factor", 1.0)
        trajectory = request["trajectory"]
        for result in report["results"]:
            traj = build_trajectory(case, result["subject"], records[result["subject"]], p, request)
            for metric in result["metrics"]:
                spec = next(m for m in request["metrics"] if m["id"] == metric["id"])
                if trajectory["kind"] == "sampled_prediction":
                    ref = sampled_reference(traj, spec, request)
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
    return rows


def main(root):
    rows = compare(root)
    out = Path(root) / "validation/derived_metrics/reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "oracle_comparison.json").write_text(json.dumps(rows, indent=1, default=float) + "\n")
    failed = [r for r in rows if not r["passed"]]
    print(f"{len(rows) - len(failed)}/{len(rows)} derived-metric rows agree with the oracle")
    for r in failed:
        print("FAIL", r["case"], r["subject"], r["metric"], r["mantra_status"], r["oracle_status"],
              r["mantra_value"], r["oracle_value"], r["mantra_time"], r["oracle_time"], r["error"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
