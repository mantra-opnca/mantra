#!/usr/bin/env python3
"""Stage 3's qualification (issue #293, `docs/segmented-iov.md` section 7, RQ5).

`SegmentedIovOrderedTimeLaplace` puts each count's cut times in the latent vector as `u ~ N(0, I_K)`
pushed onto the uniform order statistics of the window. On a linear-Gaussian model the occasion and
subject effects integrate exactly given the cut times, so the subject's exact Stage 3 marginal of
each count is an integral over the cut times alone:

    p_K(y) = integral over ordered tau of N(y; R x, omega^2 x x' + pi^2 Z(tau) Z(tau)' + sigma^2 I)
             * K! / L'^K

computed here by adaptive quadrature in one (`K = 1`) or two (`K = 2`) dimensions, with the
sample times as breakpoints, where the integrand has its kinks. The fixture is section 2's
`linear_slope`: `A' = R + eta + kappa`, the state observed, so a cut at `tau` changes the slope at
`tau` itself. Two designs: `sparse`, a sample every 2 h (section 2's), and `dense`, every 0.5 h
over the same window.

Against it: MANTRA's Laplace term of each count (`mantra inspect-segmentation --ordered-time`) and
adaptive Gauss-Hermite with 3 nodes over every latent effect (`--agq-nodes 3`); each mode at a
record (a kink) and each count with separated modes is counted. Stage 1's mixture over the record
grid is beside it. Writes `validation/segmented_iov/reports/ordered_time[_smoke].json`.

    python3 validation/scripts/segmented_iov_ordered_time.py [ROOT] --mode smoke|full
"""

import argparse
import itertools
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402
from segmented_iov_exact import model as exact_model  # noqa: E402

LAYER = "validation/segmented_iov"
R, OMEGA2, PI2, SIGMA = 1.0, 0.04, 0.09, 0.3
COUNT_LAW = [0.5, 0.3, 0.2]
DELTA = 0.5
DESIGNS = {"sparse": [2.0 * t for t in range(10)], "dense": [0.5 * t for t in range(37)]}
# The subjects' truths: eta, a kappa per segment, the change times (continuous, between samples).
SUBJECTS = [(0.1, [0.0], []), (-0.2, [0.1, -0.5], [9.3]), (0.05, [-0.2, 0.4, -0.3], [5.4, 12.7]),
            (0.25, [0.0, 0.35], [3.1]), (-0.1, [0.0], []), (0.0, [0.3, -0.3, 0.2], [7.6, 14.2])]
TIERS = {"smoke": {"designs": ["sparse"], "subjects": 3, "agq": False},
         "full": {"designs": ["sparse", "dense"], "subjects": 6, "agq": True}}


def trajectory(times, eta, kappas, cuts):
    values, state = [], 0.0
    for i, t in enumerate(times):
        if i > 0:
            state += integral_rate(times[i - 1], t, eta, kappas, cuts)
        values.append(state)
    return values


def integral_rate(t0, t1, eta, kappas, cuts):
    """The integral of `R + eta + kappa(t)` over `[t0, t1]`, `kappa` switching at each cut."""
    edges = [t0, *[c for c in cuts if t0 < c < t1], t1]
    total = 0.0
    for a, b in zip(edges, edges[1:]):
        segment = sum(1 for c in cuts if c <= 0.5 * (a + b))
        total += (R + eta + kappas[segment]) * (b - a)
    return total


def events(times, subjects):
    rng = np.random.default_rng(20261209)
    records, row = [], 0
    for s, (eta, kappas, cuts) in enumerate(subjects):
        for t, value in zip(times, trajectory(times, eta, kappas, cuts)):
            records.append({"subject": f"s{s}", "time": t, "order": 0, "source_row": row,
                            "kind": "observation", "value": round(value + SIGMA * rng.normal(), 8)})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


# ------------------------------------------------------------------------------------------------
# The exact marginal of each count
# ------------------------------------------------------------------------------------------------


def log_gaussian(y, times, cuts):
    """`ln N(y; R x, V(tau))`: the slope's design `x` and the segments' `Z(tau)`, each column the
    time spent in its segment up to each record."""
    t = np.array(times)
    x = t - t[0]
    edges = [t[0], *cuts]
    Z = np.zeros((len(t), len(cuts) + 1))
    for s in range(len(cuts) + 1):
        start = edges[s]
        end = cuts[s] if s < len(cuts) else np.inf
        Z[:, s] = np.clip(np.minimum(t, end) - start, 0.0, None)
    V = OMEGA2 * np.outer(x, x) + PI2 * Z @ Z.T + SIGMA ** 2 * np.eye(len(t))
    sign, logdet = np.linalg.slogdet(V)
    r = y - R * x
    return -0.5 * (len(t) * math.log(2 * math.pi) + logdet + r @ np.linalg.solve(V, r))


def exact_count(y, times, k):
    """`-ln p_K(y)` by quadrature over the restricted window's ordered cut times."""
    a, b = times[0], times[-1]
    span = (b - a) - (k + 1) * DELTA
    if k == 0:
        return -log_gaussian(y, times, [])
    # A scale for the integrand: its largest value over a grid.
    grid = np.linspace(0.0, span, 241)
    if k == 1:
        top = max(log_gaussian(y, times, [a + DELTA + g]) for g in grid)

        def f(g):
            return math.exp(log_gaussian(y, times, [a + DELTA + g]) - top)

        points = [t - a - DELTA for t in times if 0.0 < t - a - DELTA < span]
        value, error = integrate.quad(f, 0.0, span, points=points, limit=500, epsabs=0.0,
                                      epsrel=1e-10)
        return -(math.log(value / span) + top), error / value
    top = max(log_gaussian(y, times, [a + DELTA + g1, a + 2 * DELTA + g2])
              for g1, g2 in itertools.combinations(grid[::4], 2))

    def inner(g1):
        def f(g2):
            return math.exp(log_gaussian(y, times, [a + DELTA + g1, a + 2 * DELTA + g2]) - top)
        points = [t - a - 2 * DELTA for t in times if g1 < t - a - 2 * DELTA < span]
        return integrate.quad(f, g1, span, points=points or None, limit=500, epsabs=0.0,
                              epsrel=1e-9)[0]

    points = [t - a - DELTA for t in times if 0.0 < t - a - DELTA < span]
    value, error = integrate.quad(inner, 0.0, span, points=points, limit=500, epsabs=0.0,
                                  epsrel=1e-8)
    return -(math.log(2.0 * value / span ** 2) + top), error / value


# ------------------------------------------------------------------------------------------------


def run(root, mode):
    tier = TIERS[mode]
    designs = {}
    with tempfile.TemporaryDirectory(prefix="segmented-iov-ordered-time-") as scratch:
        directory = Path(scratch)
        request = directory / "ordered-time.json"
        request.write_bytes(json.dumps({"window_start": "state_start",
                                        "min_separation": DELTA}).encode())
        seg_request = directory / "segmentation.json"
        seg_request.write_bytes(json.dumps({
            "schema_version": "mantra.segmentation-request/v1alpha1",
            "support": {"candidates": {"kind": "before_records", "kinds": ["observation"]},
                        "min_records_per_segment": 2, "min_included_observations_per_segment": 1,
                        "max_configurations": 2000},
            "analysis": {"kind": "mixture"}}).encode())
        model_path = directory / "model.json"
        model_path.write_bytes(json.dumps(exact_model("linear_slope", R, OMEGA2, PI2, SIGMA)).encode())
        for design in tier["designs"]:
            times = DESIGNS[design]
            document = events(times, SUBJECTS[:tier["subjects"]])
            events_path = directory / f"{design}.events.json"
            events_path.write_bytes(json.dumps(document).encode())

            def inspect(*extra):
                done = subprocess.run(
                    [str(root / "target/release/mantra"), "inspect-segmentation", str(model_path),
                     str(events_path), *extra], capture_output=True, text=True, cwd=root)
                if done.returncode != 0:
                    raise RuntimeError(done.stderr.strip().splitlines()[-1])
                return json.loads(done.stdout)

            laplace = inspect("--ordered-time", str(request))
            agq = inspect("--ordered-time", str(request), "--agq-nodes", "3") if tier["agq"] else None
            stage1 = inspect("--segmentation-request", str(seg_request), "--top", "1")
            by_subject = {}
            for record in document["records"]:
                by_subject.setdefault(record["subject"], []).append(record["value"])
            rows = []
            for s in laplace["subjects"]:
                y = np.array(by_subject[s["subject"]])
                counts = []
                for c in s["counts"]:
                    exact = exact_count(y, times, c["count"])
                    exact_value, quadrature_error = (exact if isinstance(exact, tuple) else (exact, 0.0))
                    a_count = None
                    if agq is not None:
                        a_subject = next(x for x in agq["subjects"] if x["subject"] == s["subject"])
                        a_count = a_subject["counts"][c["count"]]["laplace_nll"]
                    counts.append({
                        "count": c["count"], "exact_nll": exact_value,
                        "quadrature_relative_error": quadrature_error,
                        "laplace_nll": c["laplace_nll"], "agq3_nll": a_count,
                        "laplace_error": None if c["laplace_nll"] is None else c["laplace_nll"] - exact_value,
                        "agq3_error": None if a_count is None else a_count - exact_value,
                        "cut_times": c["cut_times"], "at_record": c["at_record"],
                        "separated_modes": c["separated_modes"], "failed_seeds": len(c["failed_seeds"]),
                        "seeds": c["seeds"]})
                logs = [math.log(p) - c["exact_nll"] for p, c in zip(COUNT_LAW, counts)]
                top = max(logs)
                exact_mixture = -(top + math.log(sum(math.exp(v - top) for v in logs)))
                s1 = next(x for x in stage1["subjects"] if x["subject"] == s["subject"])
                rows.append({"subject": s["subject"], "counts": counts,
                             "exact_mixture_nll": exact_mixture,
                             "laplace_mixture_nll": s["mixture_nll"],
                             "stage1_mixture_nll": s1["mixture_nll"]})
                print(design, s["subject"], [(c["count"], round(c["laplace_error"] or 0, 4),
                                              None if c["agq3_error"] is None else round(c["agq3_error"], 4),
                                              c["at_record"]) for c in counts], flush=True)
            designs[design] = {"times": times, "subjects": rows}
    return {"schema": "mantra.validation.segmented-iov-ordered-time/v1", "issue": 293, "mode": mode,
            "model": {"R": R, "omega2": OMEGA2, "pi2": PI2, "sigma": SIGMA},
            "count_law": COUNT_LAW, "min_separation": DELTA, "designs": designs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    report = run(root, arguments.mode)
    path = report_path(root / LAYER / "reports", "ordered_time", arguments.mode)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
