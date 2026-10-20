#!/usr/bin/env python3
"""Independent checks of the uncertainty-failure study (issue #106).

Reads `validation/uncertainty_failure/reports/study{_smoke}.json` and, with NumPy alone (no
mantra code), checks that each named outcome is what the numbers say it is:

1. Spectrum. `numpy.linalg.eigh` of the reported unregularized metric in chart units reproduces
   the reported eigenvalues, and the declared rank tolerance reproduces the reported inertia. A
   disagreement would be an eigensolver or bookkeeping defect, not a property of the model.
2. Ridge. Where a ridge was taken, the reported coordinate covariance is the NumPy inverse of the
   unregularized metric plus that ridge, and the metric with the previous ridge of the schedule is
   not positive definite: the ridge is the first that factors, not an arbitrary one.
3. Ridge sweep. The variance along a direction the metric does not inform scales as one over the
   ridge (it is the ridge's), while the variance along the identified directions does not move.
4. Analytic null. Where the model has one (S1 exactly, S3 by symmetry), the reported weakest
   direction is the analytic one, and the unregularized metric annihilates it.
5. Objective profiles (objective evaluations only, no curvature code). Along S1's exact null
   curve the objective is constant to rounding; along a straight line in its weakest direction it
   grows as the fourth power of the step, not the second (a null direction of a curved valley).
   At S3 it falls on both sides with the reported negative curvature (a saddle). At S0 it rises
   with the reported smallest eigenvalue. At S4 it rises on both sides where the observed
   Hessian is negative: there the Hessian is not the objective's curvature.
6. Categories. Each method's reported category follows from its spectrum and qualification.

Writes `reports/oracle{_smoke}.json`; exits non-zero on any failed check.

    python3 validation/scripts/verify_uncertainty_failure_oracle.py [ROOT] --mode smoke|full
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

EIGENVALUE_AGREEMENT = 1e-9
NULL_RELATIVE_TOLERANCE = 1e-10
RIDGES = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
ANGLE_TOLERANCE = 1e-3
NULL_CURVE_TOLERANCE = 1e-9
CURVATURE_AGREEMENT = 0.02
INVARIANCE_RIDGE = 1e-5


def scaled(spectrum):
    a = np.array(spectrum["unregularized_values"], dtype=float)
    s = np.sqrt([u["unit_squared"] for u in spectrum["units"]])
    return a, s, a * np.outer(s, s)


def floors(spectrum):
    return np.array([
        1.0 / u["unit_squared"] if u["basis"] == "chart_unit" else 0.0 for u in spectrum["units"]
    ])


def ridged(a, ridge, floor):
    out = a.copy()
    out[np.diag_indices_from(out)] += ridge * np.maximum(np.abs(np.diag(a)), floor)
    return out


def factors(matrix):
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def classify(values, vectors, s, reference, tolerance):
    """Sign classes (positive, negative, zero, indeterminate) of the eigenpairs of `D A D`. With a
    reference `R` (issue #297) a direction is classed by `v' D R D v`, and one the reference
    resolves is indeterminate where the metric is no closer to it than it is to zero."""
    def sign(x):
        return "negative" if x < -tolerance else "zero" if x <= tolerance else "positive"
    if reference is None:
        return [sign(x) for x in values]
    r = reference * np.outer(s, s)
    classes = []
    for k, value in enumerate(values):
        resolved = float(vectors[:, k] @ r @ vectors[:, k])
        cls = sign(resolved)
        if cls != "zero" and abs(value - resolved) >= abs(resolved):
            cls = "indeterminate"
        classes.append(cls)
    return classes


def reference_of(spectrum):
    accuracy = spectrum.get("accuracy")
    return None if accuracy is None else np.array(accuracy["reference_values"], dtype=float)


def check_spectrum(spectrum, checks, label):
    a, s, b = scaled(spectrum)
    values, vectors = np.linalg.eigh(0.5 * (b + b.T))
    reported = np.array([d["eigenvalue"] for d in spectrum["directions"]])
    scale = np.max(np.abs(values))
    error = float(np.max(np.abs(values - reported)) / scale)
    checks.append({"check": f"{label}: eigenvalues agree with numpy.linalg.eigh", "value": error,
                   "bound": EIGENVALUE_AGREEMENT, "pass": error <= EIGENVALUE_AGREEMENT})
    tolerance = NULL_RELATIVE_TOLERANCE * scale
    classes = classify(values, vectors, s, reference_of(spectrum), tolerance)
    inertia = tuple(classes.count(c) for c in ("positive", "negative", "zero", "indeterminate"))
    expected = (spectrum["positive"], spectrum["negative"], spectrum["numerically_zero"],
                spectrum.get("indeterminate", 0))
    against = "its reference" if spectrum.get("accuracy") else "the declared tolerance"
    checks.append({"check": f"{label}: inertia by {against} (positive, negative, zero, indeterminate)",
                   "value": list(inertia), "bound": list(expected), "pass": inertia == expected})
    return a, s


def check_ridge(method, checks, label):
    spectrum = method["metric_spectrum"]
    ridge = spectrum["effective_relative_ridge"]
    a, _, _ = scaled(spectrum)
    floor = floors(spectrum)
    if ridge == 0.0:
        return
    covariance = method.get("coordinate_covariance")
    # Geometry reports read their covariance off the metric; SIR's is the resample's.
    if label.split(" ")[-1].startswith("geometry") and covariance is not None:
        inverse = np.linalg.inv(ridged(a, ridge, floor))
        c = np.array(covariance)
        error = float(np.max(np.abs(inverse - c)) / np.max(np.abs(inverse)))
        checks.append({"check": f"{label}: coordinate covariance is the inverse of the metric at its ridge",
                       "value": error, "bound": 1e-8, "pass": error <= 1e-8})
    previous = 0.0 if spectrum["attempts"] == 2 else ridge / 10.0
    if previous == 0.0 and spectrum["factors_unregularized"]:
        # Issue #297: a metric that factors as it is takes the ridge for a direction it does not
        # resolve, never for its factorization.
        unresolved = spectrum["numerically_zero"] + spectrum.get("indeterminate", 0) + spectrum["negative"]
        checks.append({"check": f"{label}: a metric that factors as it is took the ridge for a direction it does not resolve",
                       "value": unresolved, "bound": "> 0", "pass": unresolved > 0})
        return
    previous_matrix = ridged(a, previous, floor)
    smallest = float(np.min(np.linalg.eigvalsh(previous_matrix)))
    relative = smallest / float(np.max(np.abs(np.linalg.eigvalsh(previous_matrix))))
    checks.append({"check": f"{label}: the previous ridge of the schedule leaves the metric not positive definite (ridge {previous:g})",
                   "value": relative, "bound": 1e-12, "pass": relative <= 1e-12})


def ridge_sweep(spectrum):
    """Variance (in chart units) along the weakest direction and along every direction above the null cutoff, as
    the ridge varies, with each identified direction's first-order predicted relative change per
    unit of ridge, `d_k / lambda_k` (`d_k` the ridge's diagonal along the direction)."""
    a, s, b = scaled(spectrum)
    floor = floors(spectrum)
    values, vectors = np.linalg.eigh(0.5 * (b + b.T))
    lift = np.maximum(np.abs(np.diag(a)), floor)
    tolerance = NULL_RELATIVE_TOLERANCE * np.max(np.abs(values))
    # The variance along an eigenvector `v` of `D A D` is that of the chart-unit coordinate
    # `v' D^-1 x`: the functional `D^-1 v` on the raw coordinates, so it is `1 / lambda` unregularized.
    directions = []
    for k in range(len(values)):
        v = vectors[:, k]
        directions.append((v / s, values[k], float((s * v) @ (lift * (s * v)))))
    weakest = directions[0][0]
    identified = [(w, lam, d) for w, lam, d in directions if lam > tolerance]
    unregularized = None
    if spectrum["outcome"] == "positive_definite":
        unregularized = float(weakest @ np.linalg.inv(a) @ weakest)
    rows = []
    for ridge in RIDGES:
        matrix = ridged(a, ridge, floor)
        if not factors(matrix):
            rows.append({"ridge": ridge, "factors": False})
            continue
        c = np.linalg.inv(matrix)
        rows.append({"ridge": ridge, "factors": True, "weakest_variance": float(weakest @ c @ weakest),
                     "identified_variances": [float(w @ c @ w) for w, _, _ in identified]})
    return {"rows": rows, "unregularized_weakest_variance": unregularized,
            "weakest_eigenvalue": float(directions[0][1]), "weakest_lift": directions[0][2],
            "identified_sensitivity": [d / lam for _, lam, d in identified]}


def check_sweep(sweep, kind, checks, label):
    usable = [row for row in sweep["rows"] if row["factors"]]
    if len(usable) < 2:
        return
    if kind == "null":
        # The variance along the null is 1 / (lambda + ridge d): it scales as 1/ridge where the
        # ridge's lift is at least a hundred times the metric's own value along the direction (the
        # ridge sets it to 1%). That value is the evaluation's error at an exact null, of a size and
        # sign that differ by platform (issue #297), so the decades it leaves vary too.
        floor = 100.0 * abs(sweep["weakest_eigenvalue"])
        dominated = [row for row in usable if row["ridge"] * sweep["weakest_lift"] >= floor]
        if len(dominated) < 2:
            return
        first, last = dominated[0], dominated[-1]
        slope = math.log(last["weakest_variance"] / first["weakest_variance"]) / math.log(last["ridge"] / first["ridge"])
        checks.append({"check": f"{label}: variance along the null direction scales as 1/ridge (log-log slope)",
                       "value": slope, "bound": -1.0, "pass": abs(slope + 1.0) < 0.05})
        # An identified direction moves by about ridge * d_k / lambda_k: across the decades where that
        # is below 1e-3 it does not move, while the null direction's variance changes a thousandfold.
        within = [row for row in usable if row["ridge"] <= INVARIANCE_RIDGE]
        tested = [k for k, sensitivity in enumerate(sweep["identified_sensitivity"])
                  if sensitivity * INVARIANCE_RIDGE <= 1e-3]
        change = max((abs(within[-1]["identified_variances"][k] / within[0]["identified_variances"][k] - 1.0)
                      for k in tested), default=0.0)
        checks.append({"check": f"{label}: variances along the identified directions the ridge barely touches do not move with it (largest relative change, ridge 1e-8 to 1e-5, {len(tested)} of {len(sweep['identified_sensitivity'])} directions)",
                       "value": change, "bound": 2e-3, "pass": bool(tested) and change <= 2e-3})
    elif kind == "identified":
        smallest = usable[0]
        error = abs(smallest["weakest_variance"] / sweep["unregularized_weakest_variance"] - 1.0)
        checks.append({"check": f"{label}: the smallest ridge leaves the weakest direction's variance where the unregularized metric puts it (relative change at ridge 1e-8)",
                       "value": error, "bound": 1e-3, "pass": error <= 1e-3})


def angle(direction, analytic):
    u = np.array(direction) / np.linalg.norm(direction)
    v = np.array(analytic) / np.linalg.norm(analytic)
    return float(math.acos(min(1.0, abs(float(u @ v)))))


def check_analytic(scenario, method, checks, label):
    analytic = scenario.get("analytic_null_direction")
    if not analytic:
        return
    spectrum = method["metric_spectrum"]
    a, s, _ = scaled(spectrum)
    names = spectrum["parameters"]
    vector = np.array([analytic.get(name, 0.0) for name in names])
    weakest = s * np.array(spectrum["directions"][0]["vector"])
    value = angle(weakest, vector)
    checks.append({"check": f"{label}: weakest direction is the analytic null direction (radians)",
                   "value": value, "bound": ANGLE_TOLERANCE, "pass": value <= ANGLE_TOLERANCE})
    unit = vector / np.linalg.norm(vector)
    image = a @ unit
    if spectrum["negative"] > 0:
        # Indefinite: the analytic direction is the eigenvector of the negative eigenvalue.
        residual = float(np.linalg.norm(image - (unit @ image) * unit) / np.linalg.norm(a, 2))
        checks.append({"check": f"{label}: the analytic direction is an eigenvector of the unregularized metric (|A u - (u'Au) u| / |A|)",
                       "value": residual, "bound": 1e-6, "pass": residual <= 1e-6})
        negative = float(unit @ image) < 0
        checks.append({"check": f"{label}: the metric is negative along the analytic direction",
                       "value": float(unit @ image), "bound": "< 0", "pass": negative})
    else:
        annihilation = float(np.linalg.norm(image) / np.linalg.norm(a, 2))
        checks.append({"check": f"{label}: the unregularized metric annihilates the analytic direction (|A u| / |A|)",
                       "value": annihilation, "bound": 1e-6, "pass": annihilation <= 1e-6})
        reference = reference_of(spectrum)
        if reference is not None:
            # Issue #297: what decides the null is the reference's value along the direction (its
            # Rayleigh quotient in chart units, what the classification reads), which is below the
            # rank tolerance whatever sign the metric's own evaluation errors give it.
            r = reference * np.outer(s, s)
            along = vector / s
            along = along / np.linalg.norm(along)
            resolved = float(abs(along @ r @ along) / np.max(np.abs(np.linalg.eigvalsh(0.5 * (r + r.T)))))
            checks.append({"check": f"{label}: the reference's value along the analytic direction is within the rank tolerance (|u' R u| / max |lambda|, chart units)",
                           "value": resolved, "bound": NULL_RELATIVE_TOLERANCE,
                           "pass": resolved <= NULL_RELATIVE_TOLERANCE})


def profile_curvatures(profile):
    points = {p["step"]: p.get("delta_objective") for p in profile["points"]}
    return points


def check_profiles(scenario, checks):
    sid = scenario["id"]
    observed = scenario["methods"]["geometry_full_observed_laplace_hessian"]
    profile = scenario.get("weakest_observed_direction_profile")
    if profile is None or "metric_spectrum" not in observed:
        return
    weakest = observed["metric_spectrum"]["directions"][0]["eigenvalue"]
    points = profile_curvatures(profile)
    # The study's objective is the negative log-likelihood; the metric is its Hessian, so a unit
    # step along an eigenvector changes it by lambda s^2 / 2.
    small = [s for s in (0.01, -0.01) if points.get(s) is not None]
    implied = [2.0 * points[s] / s ** 2 for s in small]
    if sid in ("S0", "S3"):
        error = max(abs(x / weakest - 1.0) for x in implied)
        checks.append({"check": f"{sid}: objective along the weakest direction has the reported curvature (2 dObj / s^2 at s = +-0.01 vs lambda)",
                       "value": error, "bound": CURVATURE_AGREEMENT, "pass": error <= CURVATURE_AGREEMENT})
    if sid == "S3":
        falls = all(points[s] < 0 for s in points if points[s] is not None)
        checks.append({"check": "S3: objective falls on both sides of the fitted point along the negative direction (a saddle)",
                       "value": falls, "bound": True, "pass": falls})
    if sid == "S4" and weakest < 0:
        rises = all(points[s] > 0 for s in (0.01, -0.01) if points.get(s) is not None)
        checks.append({"check": "S4: along the observed Hessian's negative direction the objective rises on both sides: it is not the objective's local curvature where a conditional Hessian is nearly singular",
                       "value": rises, "bound": True, "pass": rises})
    if sid == "S1":
        order = math.log(points[0.1] / points[0.01]) / math.log(10.0)
        checks.append({"check": "S1: along the straight weakest line the objective grows as step^4 (order from s = 0.01 to 0.1)",
                       "value": order, "bound": 4.0, "pass": abs(order - 4.0) < 0.2})
        curve = scenario["analytic_null_curve_profile"]
        largest = max(abs(p["delta_objective"]) for p in curve["points"])
        checks.append({"check": "S1: objective is constant along the exact null curve (F, CL, V scaled together; max |dObj| up to step 0.3)",
                       "value": largest, "bound": NULL_CURVE_TOLERANCE, "pass": largest <= NULL_CURVE_TOLERANCE})


def check_category(method, checks, label):
    if "metric_spectrum" not in method:
        ok = method["covariance"] == "unavailable" and bool(method.get("error"))
        checks.append({"check": f"{label}: unavailable with a named error", "value": method["covariance"],
                       "bound": "unavailable", "pass": ok})
        return
    outcome = method["metric_spectrum"]["outcome"]
    expected = ("regularized" if outcome.startswith("regularized")
                else "estimated" if method["qualified"] else "unqualified")
    checks.append({"check": f"{label}: category follows from spectrum and qualification", "value": method["covariance"],
                   "bound": expected, "pass": method["covariance"] == expected})
    if method["qualified"]:
        ok = outcome == "positive_definite"
        checks.append({"check": f"{label}: a qualified report has a positive definite metric of full rank",
                       "value": outcome, "bound": "positive_definite", "pass": ok})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "uncertainty_failure"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    checks = []
    sweeps = {}
    for scenario in study["scenarios"]:
        check_profiles(scenario, checks)
        for name, method in scenario["methods"].items():
            label = f"{scenario['id']} {name}"
            check_category(method, checks, label)
            if "metric_spectrum" not in method:
                continue
            spectrum = method["metric_spectrum"]
            check_spectrum(spectrum, checks, label)
            check_ridge(method, checks, label)
            check_analytic(scenario, method, checks, label)
            if name.startswith("geometry"):
                sweep = ridge_sweep(spectrum)
                sweeps[label] = sweep
                kind = ("null" if spectrum["numerically_zero"] > 0 and spectrum["negative"] == 0
                        and spectrum.get("indeterminate", 0) == 0
                        else "identified" if spectrum["outcome"] == "positive_definite" else None)
                if kind:
                    check_sweep(sweep, kind, checks, label)
    failed = [c for c in checks if not c["pass"]]
    out = {
        "schema": "mantra.validation.uncertainty-failure-oracle/v1",
        "mode": args.mode,
        "study_head": study.get("head"),
        "checks": checks,
        "ridge_sweeps": sweeps,
        "passed": len(checks) - len(failed),
        "failed": len(failed),
    }
    report_path(layer / "reports", "oracle", args.mode).write_bytes((json.dumps(out, indent=2) + "\n").encode())
    for check in failed:
        print(f"FAILED {check['check']}: {check['value']} (bound {check['bound']})")
    print(f"uncertainty-failure oracle ({args.mode}): {len(checks) - len(failed)} of {len(checks)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
