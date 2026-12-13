"""Independent oracle for the conventional (Coleman-Li) trust region (issue #413).

Replays the trace `crates/mantra-fit/examples/conventional_trust_region_trace.rs` writes. For every
iteration it takes MANTRA's iterate and radius, recomputes the step from the problem's own
derivatives (written here again, never read from the trace), and compares the trial point, the
step's length, the proposal kind, the agreement ratio, the decision, the next radius and the
gradient measure the stop reads. It also checks that each fit ends at the problem's known
constrained optimum.

The algorithm is written from Coleman and Li (1996) and fides 0.8.2's documented rules: the affine
scaling by distance to the bound the gradient points at, the model augmented by `diag(|g| dv)`, the
two-dimensional subspace solved exactly, the step-back at `theta`, and the gradient and truncated
re-solve alternatives when a step meets the box. It shares no code with MANTRA: NumPy's LAPACK
eigensolver and QR stand where MANTRA uses its Jacobi eigensolver and Gram-Schmidt.

    uv run python3 validation/conventional_trust_region/oracle.py TRACE [--report OUT]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

THETA_MAX = 0.95
ACCEPT_ABOVE = 0.0
SHRINK_AT_OR_BELOW = 0.25
GROW_AT_OR_ABOVE = 0.75
SHRINK_FACTOR = 0.25
GROW_FACTOR = 2.0
INTERIOR_FRACTION = 0.9

# Tolerances: two exact subproblem solves by different eigensolvers agree to about 1e-12 of the
# step; a ratio is compared only where the predicted decrease is resolvable against rounding of
# the objective.
STEP_TOLERANCE = 1e-8
RATIO_TOLERANCE = 1e-6
MEASURE_TOLERANCE = 1e-6
OPTIMUM_TOLERANCE = 1e-7


# ---- the problems, written again from their definitions ------------------------------------


def rosenbrock(z):
    x, y = z
    r = y - x * x
    f = (1 - x) ** 2 + 100 * r * r
    g = np.array([-2 * (1 - x) - 400 * x * r, 200 * r])
    h = np.array([[2 - 400 * r + 800 * x * x, -400 * x], [-400 * x, 200.0]])
    return f, g, h, np.eye(2)


A = np.array([[1.0, 2, 0], [0, 1, 1], [1, 0, 1], [2, 1, 1]])
B = np.array([1.0, -2, 3, -1])


def least_squares(x):
    r = A @ x - B
    return 0.5 * r @ r, A.T @ r, A.T @ A, A.T @ A


PROBLEMS = {
    # name: (objective, the constrained optimum known in closed form)
    "rosenbrock_box": (rosenbrock, np.array([0.8, 0.64])),
    "nonnegative_least_squares": (least_squares, np.array([1.0 / 3.0, 0.0, 0.0])),
}


# ---- the step --------------------------------------------------------------------------------


def trust_region_exact(g, h, delta):
    """min g's + s'hs/2 subject to |s| <= delta, by eigendecomposition and bisection."""
    lam, q = np.linalg.eigh(0.5 * (h + h.T))
    gq = q.T @ g

    def step(mu):
        return -q @ (gq / (lam + mu))

    if lam[0] > 0 and np.linalg.norm(step(0.0)) <= delta:
        return step(0.0)
    lo = max(0.0, -lam[0])
    if np.all(np.abs(gq[lam <= lam[0] + 1e-14 * max(1, abs(lam[-1]))]) < 1e-300):
        # The hard case: the step to the boundary along the lowest eigenvector completes it.
        base = -q @ np.where(lam + lo > 0, gq / np.where(lam + lo > 0, lam + lo, 1), 0)
        rest = math.sqrt(max(delta * delta - base @ base, 0.0))
        return base + rest * q[:, 0]
    lo += 1e-14 * max(1.0, abs(lam[-1]))
    hi = lo + np.linalg.norm(g) / delta + abs(lam[-1])
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.linalg.norm(step(mid)) > delta:
            lo = mid
        else:
            hi = mid
    return step(hi)


def orthonormal(columns):
    q, r = np.linalg.qr(np.column_stack(columns))
    keep = np.abs(np.diag(r)) > 1e-12 * max(1.0, np.abs(r).max())
    return q[:, keep]


def affine_scaling(x, g, lower, upper):
    """Coleman and Li's v and dv: the distance to the side the gradient points at."""
    v = np.empty_like(x)
    dv = np.empty_like(x)
    for i in range(len(x)):
        side = upper[i] if g[i] < 0 else lower[i]
        if math.isfinite(side):
            v[i], dv[i] = x[i] - side, 1.0
        else:
            v[i], dv[i] = (1.0 if g[i] >= 0 else -1.0), 0.0
    return v, dv


def conventional_step(x, g, h, unit, lower, upper, delta):
    """The step in chart coordinates and what the trace records of it."""
    xs, gs, hs = x / unit, g * unit, h * np.outer(unit, unit)
    lo, hi = lower / unit, upper / unit
    v, dv = affine_scaling(xs, gs, lo, hi)
    d = np.sqrt(np.abs(v))
    sg = d * gs
    hhat = d[:, None] * hs * d[None, :] + np.diag(np.abs(gs) * dv)
    theta = max(THETA_MAX, 1 - np.linalg.norm(v * gs, np.inf))
    n = len(x)

    def solve(basis, s0, ss0, kind):
        if basis.shape[1] == 0:
            ss = np.zeros(n)
        else:
            radius = math.sqrt(max(delta * delta - ss0 @ ss0, 0.0))
            ss = basis @ trust_region_exact(
                basis.T @ (hhat @ ss0 + sg), basis.T @ hhat @ basis, radius
            )
        s = d * ss
        xb = xs + s0
        with np.errstate(divide="ignore", invalid="ignore"):
            br = np.where(s != 0, np.maximum((hi - xb) / s, (lo - xb) / s), np.inf)
        alpha = max(0.0, min(1.0, theta * br.min()))
        total = alpha * ss + ss0
        return {
            "basis": basis, "s0": s0, "ss0": ss0, "og_ss": ss, "og_s": s, "br": br,
            "blocking": np.where(br == br.min())[0], "alpha": alpha, "kind": kind,
            "ss": total, "s": alpha * s + s0,
            "model": sg @ total + 0.5 * total @ hhat @ total,
        }

    zero = np.zeros(n)
    lam, vectors = np.linalg.eigh(0.5 * (hhat + hhat.T))
    if lam.min() > -np.spacing(1) * np.abs(lam).max():
        newton = -np.linalg.pinv(hhat, rcond=np.spacing(1)) @ sg
        if np.linalg.norm(newton) < delta:
            basis = (newton / np.linalg.norm(newton))[:, None]
        else:
            basis = orthonormal([newton, sg])
    else:
        basis = orthonormal([vectors[:, 0], d * np.where(sg >= 0, 1.0, -1.0)])
    first = solve(basis, zero, zero, "subspace")
    proposals = [first]
    if first["alpha"] < 1.0 and n > 1:
        proposals.append(solve((sg / np.linalg.norm(sg))[:, None], zero, zero, "gradient"))
        previous = first
        while True:
            s0, ss0 = previous["s0"].copy(), previous["ss0"].copy()
            i = previous["blocking"]
            s0[i] += theta * previous["br"][i] * previous["og_s"][i]
            ss0[i] += theta * previous["br"][i] * previous["og_ss"][i]
            reduced = previous["basis"].copy()
            reduced[i, :] = 0
            rows = (reduced != 0).any(axis=1)
            basis = np.zeros((n, 0))
            if rows.any():
                u, sv, _ = np.linalg.svd(reduced[rows], full_matrices=False)
                keep = sv > sv.max() * max(reduced.shape) * np.spacing(1) if sv.size else []
                basis = np.zeros((n, int(np.sum(keep))))
                basis[rows] = u[:, keep]
            current = solve(basis, s0, ss0, "truncated")
            proposals.append(current)
            if basis.shape[1] == 0 or current["alpha"] == 1.0:
                break
            previous = current
    best = min(proposals, key=lambda p: p["model"])  # the first on a tie
    proposal_norm = np.linalg.norm(best["og_ss"] + best["ss0"])
    return {
        "step": unit * best["s"],
        "predicted": -best["model"],
        "augmentation": 0.5 * best["ss"] @ (dv * np.abs(gs) * best["ss"]),
        "step_norm": float(np.linalg.norm(best["ss"])),
        "interior": bool(proposal_norm < INTERIOR_FRACTION * delta),
        "kind": best["kind"],
        # Each kind's lowest model value, to tell a tie from a different choice.
        "models": {kind: min(p["model"] for p in proposals if p["kind"] == kind)
                   for kind in {p["kind"] for p in proposals}},
    }


def stop_measure(x, g, metric, unit, lower, upper):
    """sqrt(sg' M^-1 sg), M = D G D + diag(|g| dv), in coordinates scaled by the units."""
    xs, gs = x / unit, g * unit
    ms = metric * np.outer(unit, unit)
    v, dv = affine_scaling(xs, gs, lower / unit, upper / unit)
    d = np.sqrt(np.abs(v))
    sg = d * gs
    m = d[:, None] * ms * d[None, :] + np.diag(np.abs(gs) * dv)
    return float(math.sqrt(sg @ np.linalg.solve(m, sg)))


def next_radius(delta, rho, step, maximum):
    shrunk = min(delta * SHRINK_FACTOR, step["step_norm"] * SHRINK_FACTOR)
    if rho is None:
        return shrunk
    if rho >= GROW_AT_OR_ABOVE and not step["interior"]:
        return min(delta * GROW_FACTOR, maximum)
    if rho <= SHRINK_AT_OR_BELOW:
        return shrunk
    return delta


# ---- the replay ------------------------------------------------------------------------------


def side(values, infinite):
    return np.array([infinite if v is None else float(v) for v in values])


def relative(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(1.0, np.abs(b))))


def replay(trace, config):
    objective, optimum = PROBLEMS[trace["problem"]]
    unit = np.array(trace["unit"], dtype=float)
    lower = side(trace["lower"], -math.inf)
    upper = side(trace["upper"], math.inf)
    result = trace["result"]
    iterations = result["iterations"]
    x = np.array(trace["start"], dtype=float)
    ridge = config["metric_ridge"]
    worst = {"step": 0.0, "step_norm": 0.0, "ratio": 0.0, "radius": 0.0, "measure": 0.0}
    failures = []
    unresolved = 0
    ties = 0
    for k, entry in enumerate(iterations):
        f, g, h, metric = objective(x)
        metric = metric + np.diag(ridge * np.abs(np.diag(metric)))
        measure = stop_measure(x, g, metric, unit, lower, upper)
        worst["measure"] = max(worst["measure"], abs(measure - entry["gradient_norm"])
                               / max(1.0, measure))
        delta = entry["radius"]
        step = conventional_step(x, g, h, unit, lower, upper, delta)
        trial = x + step["step"]
        worst["step"] = max(worst["step"], relative(entry["trial_natural"], trial))
        worst["step_norm"] = max(worst["step_norm"],
                                 abs(entry["step_norm"] - step["step_norm"]) / max(1.0, delta))
        if entry["subproblem"] != step["kind"]:
            # Two proposals whose model values agree to rounding are a tie, which either may win.
            best = step["models"][step["kind"]]
            other = step["models"].get(entry["subproblem"], math.inf)
            if abs(other - best) > 1e-12 * max(1.0, abs(best)):
                failures.append(f"iteration {k}: kind {entry['subproblem']} against {step['kind']}")
            else:
                ties += 1
        f_trial = objective(np.array(entry["trial_natural"]))[0]
        actual = f - f_trial
        rho = (actual - step["augmentation"]) / step["predicted"] if step["predicted"] > 0 else 0.0
        resolvable = step["predicted"] > 1e-9 * max(1.0, abs(f))
        if resolvable:
            worst["ratio"] = max(worst["ratio"], abs(entry["rho"] - rho) / max(1.0, abs(rho)))
            if (rho > ACCEPT_ABOVE) != entry["accepted"]:
                failures.append(f"iteration {k}: accepted {entry['accepted']} against rho {rho}")
        else:
            unresolved += 1
        # The radius rule applied to the trace's own ratio and decision.
        if k + 1 < len(iterations):
            expected = next_radius(delta, entry["rho"], step, config["maximum_radius"])
            worst["radius"] = max(worst["radius"],
                                  abs(iterations[k + 1]["radius"] - expected) / max(1.0, delta))
        if entry["accepted"]:
            x = np.array(entry["trial_natural"], dtype=float)
    distance = relative(result["natural"], optimum)
    for name, tolerance in (("step", STEP_TOLERANCE), ("step_norm", STEP_TOLERANCE),
                            ("ratio", RATIO_TOLERANCE), ("radius", STEP_TOLERANCE),
                            ("measure", MEASURE_TOLERANCE)):
        if worst[name] > tolerance:
            failures.append(f"{name}: worst relative difference {worst[name]:.3e} > {tolerance}")
    if not result["converged"]:
        failures.append(f"not converged: {result['reason']}")
    if distance > OPTIMUM_TOLERANCE:
        failures.append(f"ends {distance:.3e} from the known optimum")
    return {
        "problem": trace["problem"],
        "iterations": len(iterations),
        "accepted": sum(1 for e in iterations if e["accepted"]),
        "kinds": {kind: sum(1 for e in iterations if e["subproblem"] == kind)
                  for kind in ("subspace", "gradient", "truncated")},
        "ratios_unresolved": unresolved,
        "kind_ties": ties,
        "worst_relative": worst,
        "distance_to_optimum": distance,
        "reason": result["reason"],
        "failures": failures,
        "passed": not failures,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--report")
    args = parser.parse_args()
    document = json.loads(Path(args.trace).read_text())
    checks = [replay(trace, document["config"]) for trace in document["traces"]]
    report = {"schema": "mantra.conventional-trust-region-oracle/v1alpha1", "checks": checks,
              "passed": all(c["passed"] for c in checks)}
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        Path(args.report).write_bytes(text.encode())
    for c in checks:
        print(f"{c['problem']}: {c['iterations']} iterations, {c['kinds']}, worst "
              + ", ".join(f"{k} {v:.1e}" for k, v in c["worst_relative"].items())
              + f"; {'passed' if c['passed'] else 'FAILED: ' + '; '.join(c['failures'])}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
