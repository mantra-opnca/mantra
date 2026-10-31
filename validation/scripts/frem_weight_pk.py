"""The neonatal weight/paracetamol example of issue #212, after Krzyzanski et al. (2019, AAPS J
21:68), with the paper's time-varying weight rates (issue #303, Stage 8): an independent simulator,
the event documents each analysis reads, and the fixtures the exactness checks read.

The simulator shares nothing with the engine. Time is in hours on a signed axis whose origin is the
first dose; each subject is born `PNA0` hours earlier (24 to 96 h), where its state starts. With
`t` the postnatal age (time since birth), body weight follows the paper's turnover model

    dBW/dt = kin(t) - kout(t) BW,  BW(0) = BW0_i,
    kin(t)  = H(t - TLAG_i) KINBASE_i exp(KINPNA t),
    kout(t) = KOUTMAX t^-HILL / (T50^-HILL + t^-HILL) + KOUTBASE exp(KOUTPNA t),

with `H` the unit step (the paper's exact switch, the truth here) and `TLAG_i = TLAGV exp(eta)`.
The loss rate's Hill term is the paper's Eq. 9, `T50^HILL / (T50^HILL + t^HILL)`: near `KOUTMAX` at
birth and gone after about two days, so the weight falls and then, once the input starts, regains.
Paracetamol follows `dA/dt = I(t) - CL(t)/V(t) A`, `CL(t) = CL0 (BW(t)/BWREF)^BWCL exp(eta_CL)`,
`V(t) = V0 (BW(t)/BWREF)^BWV exp(eta_V)`, observed as `A/V(t)` with proportional error; weights
are observed with additive error. Both states are integrated together by scipy's DOP853 method at
a relative tolerance of 1e-12, from one boundary (birth, the switch, an infusion's start or end, a
record) to the next. The integrator is explicit so that a population is the same in every process.

`width` simulates instead the model's declared approximation of the switch (issue #303:
`kin` blended linearly over `[TLAG_i - W/2, TLAG_i + W/2]`), with the blend's corners as
boundaries: the exactness page compares the engine's smoothed model with it, and the exact switch
with the exact model.

What the paper has and this does not: the covariates on the weight model (gestational age, sex,
delivery mode; every subject here has the vaginal-delivery lag), and its random effects on
`KOUTMAX`, `KOUTBASE` and `T50`. `KOUTBASE` is the printed 4.82e-7 1/h (`KOUTBASE_READINGS`).
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

TRUTH = {
    "wt.W0": 3.61, "wt.KINBASE": 0.00173, "wt.KINPNA": 0.00479, "wt.KOUTMAX": 0.00199,
    "wt.KOUTBASE": 4.82e-7, "wt.KOUTPNA": 0.0448, "wt.T50": 46.3, "wt.HILL": 5.98,
    "wt.TLAGV": 48.0, "wt.SIGMA_BW": 0.1345,
    "pk.CL0": 0.556, "pk.V0": 3.51, "pk.BWCL": 1.67, "pk.BWV": 1.11, "pk.BWREF": 3.226,
    "pk.SIGMA_PROP": 0.166,
}
# The paper's Table III prints `koutbase` 4.82e-7 1/h with a footnote that the code carried it as
# 0.0001 theta. The two readings differ in what `kout` does after about a week of life; the page
# reports how far apart they put the weights over this design.
KOUTBASE_READINGS = {"printed": 4.82e-7, "scaled": 4.82e-11}
# (wt.ETA_BW0, wt.ETA_KIN, wt.ETA_TLAG, pk.ETA_CL, pk.ETA_V): diagonal, the paper's values.
EFFECTS = ["wt.ETA_BW0", "wt.ETA_KIN", "wt.ETA_TLAG", "pk.ETA_CL", "pk.ETA_V"]
OMEGA = np.diag([0.00962, 0.0841, 0.01, 0.0925, 0.0315])
SMOOTHING_WIDTH_H = 6.0
DOSE_MG = 40.0
INFUSION_H = 0.5
INTERVAL_H = 8.0
DOSES = 9
PK_AFTER_FIRST = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0]
PK_AFTER_LAST = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0]
UNITS = {"time": "h", "amount": "mg", "concentration": "mg/L"}
TIMELINE = {"origin": {"name": "first_dose",
                       "description": "the first paracetamol infusion; birth is a BIRTH marker "
                                      "24 to 96 h earlier, where the state starts"}}
BIRTH_SERIES = {"id": "BIRTH", "value": {"type": "marker"}, "missingness": {"policy": "forbidden"}}


def kin_factor(t, tlag, width):
    """The switch's weight at postnatal age `t`: the step, or its declared linear blend."""
    if width is None:
        return 1.0 if t >= tlag else 0.0
    return min(1.0, max(0.0, (t - tlag) / width + 0.5))


def subject_solution(theta, bw0, kinbase, tlag, eta_cl, eta_v, first, times, width=None):
    """`(BW(t), C(t))` at postnatal ages `times`, for a subject first dosed at age `first`."""
    th = theta
    starts = [first + k * INTERVAL_H for k in range(DOSES)]
    rate = DOSE_MG / INFUSION_H
    switch = [tlag] if width is None else [tlag - width / 2, tlag + width / 2]
    boundaries = sorted({0.0, *[s for s in switch if s > 0.0], *starts,
                         *[s + INFUSION_H for s in starts], *times})

    def cl_v(t, bw):
        r = bw / th["pk.BWREF"]
        return (th["pk.CL0"] * r ** th["pk.BWCL"] * np.exp(eta_cl),
                th["pk.V0"] * r ** th["pk.BWV"] * np.exp(eta_v))

    def rhs_on(lo, hi):
        mid = 0.5 * (lo + hi)
        infusing = any(s <= mid < s + INFUSION_H for s in starts)
        # The step's side is that of the interval (boundaries split it); the blend is evaluated.
        step = kin_factor(mid, tlag, None) if width is None else None

        def rhs(t, y):
            bw, a = y
            factor = step if step is not None else kin_factor(t, tlag, width)
            kin = factor * kinbase * np.exp(th["wt.KINPNA"] * t)
            fading = 1.0 / (1.0 + (t / th["wt.T50"]) ** th["wt.HILL"])
            kout = th["wt.KOUTMAX"] * fading + th["wt.KOUTBASE"] * np.exp(th["wt.KOUTPNA"] * t)
            cl, v = cl_v(t, bw)
            return [kin - kout * bw, (rate if infusing else 0.0) - cl / v * a]
        return rhs

    state = np.array([bw0, 0.0])
    at = {0.0: state.copy()}
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        # An explicit first step, so DOP853's own first-step estimate never probes the right-hand
        # side far outside the piece, where `exp(KOUTPNA t)` overflows.
        solution = solve_ivp(rhs_on(lo, hi), (lo, hi), state, method="DOP853",
                             rtol=1e-12, atol=1e-14, first_step=min(hi - lo, 0.5))
        state = solution.y[:, -1].copy()
        at[hi] = state.copy()
    out_bw, out_c = [], []
    for t in times:
        bw, a = at[t]
        out_bw.append(float(bw))
        out_c.append(float(a / cl_v(t, bw)[1]))
    return np.array(out_bw), np.array(out_c)


def design(rng, weights):
    """One subject's schedule in postnatal age: first dose at 24.05 to 96.05 h, nine 30-min
    infusions every 8 h; concentrations after the first and the last dose; weights daily from birth
    (`rich`) or at birth and at the first dose only (`sparse`, the paper's).

    The first dose is drawn on a 0.1-h grid and moved 0.05 h, so no dose or infusion end falls on a
    whole hour. The switch instant `TLAG_i` and its smoothing window's corners are whole hours where
    a mode search starts (every effect at zero: 48, 45 and 51 h), and a moving instant that falls
    exactly at a dose is refused for that subject, its derivative there being one-sided (issue #303).
    """
    first = round(float(np.round(rng.uniform(24.0, 96.0), 1)) + 0.05, 2)
    last = first + (DOSES - 1) * INTERVAL_H
    pk = [first + h for h in PK_AFTER_FIRST] + [last + h for h in PK_AFTER_LAST]
    if weights == "rich":
        wt = list(np.arange(0.0, pk[-1] + 1e-9, 24.0))
    else:
        wt = [0.0, first]
    return first, [first + k * INTERVAL_H for k in range(DOSES)], pk, wt


def simulate(seed, subjects, weights, theta=None, width=None):
    """A population, every time on the event axis (age minus the age at the first dose)."""
    theta = dict(TRUTH if theta is None else theta)
    rng = np.random.default_rng(seed)
    population = []
    for index in range(subjects):
        first, doses, pk_ages, wt_ages = design(rng, weights)
        eta = rng.multivariate_normal(np.zeros(len(EFFECTS)), OMEGA)
        bw0 = theta["wt.W0"] * np.exp(eta[0])
        kinbase = theta["wt.KINBASE"] * np.exp(eta[1])
        tlag = theta["wt.TLAGV"] * np.exp(eta[2])
        ages = sorted(set(wt_ages) | set(pk_ages))
        bw, conc = subject_solution(theta, bw0, kinbase, tlag, eta[3], eta[4], first, ages, width)
        by_age = {a: (b, c) for a, b, c in zip(ages, bw, conc)}
        true_wt = np.array([by_age[a][0] for a in wt_ages])
        true_conc = np.array([by_age[a][1] for a in pk_ages])
        observed_wt = true_wt + theta["wt.SIGMA_BW"] * rng.standard_normal(len(wt_ages))
        observed_conc = true_conc * (1.0 + theta["pk.SIGMA_PROP"] *
                                     rng.standard_normal(len(pk_ages)))
        axis = lambda ages_: [round(a - first, 10) for a in ages_]  # noqa: E731
        population.append({
            "id": f"N{index + 1:03d}", "birth": round(-first, 10), "first_dose_age": first,
            "doses": axis(doses), "pk_times": axis(pk_ages), "conc": observed_conc.tolist(),
            "true_conc": true_conc.tolist(), "wt_times": axis(wt_ages), "wt": observed_wt.tolist(),
            "true_wt": true_wt.tolist(), "eta": eta.tolist(), "bw0": bw0, "kinbase": kinbase,
            "tlag": tlag,
        })
    return population


def _dose(subject, time):
    return {"subject": subject, "time": time, "order": None, "source_row": 0, "kind": "dose",
            "administration": "iv", "amount": DOSE_MG, "rate": DOSE_MG / INFUSION_H,
            "duration": INFUSION_H}


def _record(subject, time, kind, **fields):
    return {"subject": subject, "time": time, "order": None, "source_row": 0, "kind": kind,
            **fields}


def _origin(s, birth_marker=True):
    """Each subject's state starts at birth, which a model reading its age sees as the `BIRTH`
    marker."""
    out = [_record(s["id"], s["birth"], "state_start")]
    if birth_marker:
        out.append(_record(s["id"], s["birth"], "series_event", series="BIRTH"))
    return out


# Records sharing a time are ordered explicitly, each kind its own order: the state start, birth,
# a weight (a value in force, a measurement or a weight observation), the samples (a trough is
# taken before the dose; the simulator's value at an infusion boundary is the one before the
# infusion starts), then the dose.
_ORDER = {"state_start": -4, "birth": -3, "weight": -2, "sample": -1, "dose": 0}


def _class(record):
    if record["kind"] == "series_event" and record.get("series") == "BIRTH":
        return "birth"
    if record["kind"] in ("series_event", "covariate_measurement", "covariate_value") or \
            record.get("endpoint") == "BW_OBS":
        return "weight"
    return {"state_start": "state_start", "dose": "dose"}.get(record["kind"], "sample")


def _sorted(records):
    from collections import Counter
    shared = Counter((r["subject"], r["time"]) for r in records)
    for record in records:
        if shared[(record["subject"], record["time"])] > 1:
            record["order"] = _ORDER[_class(record)]
    records.sort(key=lambda r: (r["subject"], r["time"],
                                r["order"] if r["order"] is not None else 1, r["source_row"]))
    for row, record in enumerate(records):
        record["source_row"] = row
    return records


def _document(records, birth_marker=True, **declarations):
    out = {"schema_version": "mantra.events/v1alpha5", "timeline": TIMELINE, "units": UNITS}
    series = list(declarations.pop("series", []))
    if birth_marker:
        series.insert(0, BIRTH_SERIES)
    if series:
        out["series"] = series
    out.update(declarations)
    out["records"] = _sorted(records)
    return out


def _weight_declaration(lower=0.0):
    return {"id": "BW", "value": {"type": "numeric", "unit": "kg", "lower": lower},
            "missingness": {"policy": "forbidden"}}


def _responses(s, endpoint, weight_endpoint=None):
    records = [_dose(s["id"], t) for t in s["doses"]]
    records += [_record(s["id"], t, "observation", endpoint=endpoint, value=v)
                for t, v in zip(s["pk_times"], s["conc"])]
    if weight_endpoint:
        records += [_record(s["id"], t, "observation", endpoint=weight_endpoint, value=v)
                    for t, v in zip(s["wt_times"], s["wt"])]
    return records


def joint_events(population, endpoint="pk.CONC"):
    """The joint model's document: every weight a `covariate_measurement` of `BW`."""
    records = []
    for s in population:
        records += _origin(s) + _responses(s, endpoint)
        records += [_record(s["id"], t, "covariate_measurement", covariate="BW", value=v)
                    for t, v in zip(s["wt_times"], s["wt"])]
    return _document(records, measured_covariates=[_weight_declaration()])


def composition_events(population):
    """The composition's document, for `mantra compose-stage`: weights as observations of the
    weight child's endpoint, concentrations of the PK child's (bare names, which the stage
    qualifies)."""
    records = []
    for s in population:
        records += _origin(s) + _responses(s, "CONC", weight_endpoint="BW_OBS")
    return _document(records)


def weight_events(population):
    """The weight child's own document: its weights alone (the plug-in's upstream fit)."""
    records = []
    for s in population:
        records += _origin(s)
        records += [_record(s["id"], t, "observation", endpoint="BW_OBS", value=v)
                    for t, v in zip(s["wt_times"], s["wt"])]
    return _document(records)


def baseline_events(population):
    """The baseline-only control: one `covariate_value` of `BW` per subject, the last weight
    recorded at or before the first dose, held for the whole record."""
    records = []
    for s in population:
        known = [v for t, v in zip(s["wt_times"], s["wt"]) if t <= 0.0]
        records += _origin(s, birth_marker=False) + _responses(s, "CONC")
        records.append(_record(s["id"], s["birth"], "covariate_value", covariate="BW",
                               value=known[-1]))
    return _document(records, birth_marker=False, covariates=[_weight_declaration()])


def interpolation_events(population):
    """The interpolation control: every weight a value of the `BW` series, which the model
    interpolates linearly between measurements (flat outside them)."""
    records = []
    for s in population:
        records += _origin(s, birth_marker=False) + _responses(s, "CONC")
        records += [_record(s["id"], t, "series_event", series="BW", value=v)
                    for t, v in zip(s["wt_times"], s["wt"])]
    return _document(records, birth_marker=False, series=[_weight_declaration()])


# --- The weight child (issue #303, Stage 8) -------------------------------------------------------

def _fixed(i):
    return {"op": "fixed", "id": i}


def _mul(*args):
    return {"op": "multiply", "args": list(args)}


def _exp(arg):
    return {"op": "exp", "arg": arg}


AGE = {"op": "time_since", "anchor": {"kind": "marker", "series": "BIRTH"}, "select": "first",
       "side": "after", "unit": {"symbol": "h"}}


def weight_model(width=SMOOTHING_WIDTH_H):
    """The weight child: the paper's turnover model, its age read as `time_since` the `BIRTH`
    marker, and the delayed input as a `select` on that age against `TLAG_i`, a switch instant
    that moves with `ETA_TLAG`. `width` declares the switch's smoothing (hours); `None` keeps the
    exact switch."""
    def parameter(i, value, unit, role="structural"):
        return {"id": i, "value": value, "unit": {"symbol": unit}, "domain": "positive",
                "role": role}

    t = TRUTH
    # The paper's Hill term `t^-HILL / (T50^-HILL + t^-HILL)` as `1 / (1 + r^HILL)` with
    # `r = age / T50`: a power of a time needs a literal exponent, a power of a ratio does not.
    hill = {"op": "pow", "base": {"op": "divide", "numerator": AGE, "denominator": _fixed("T50")},
            "exponent": _fixed("HILL")}
    kin = {"op": "select", "cmp": "ge", "lhs": AGE, "rhs": {"op": "individual", "id": "TLAG_i"},
           "then": _mul({"op": "individual", "id": "KINBASE_i"},
                        _exp(_mul(_fixed("KINPNA"), AGE))),
           "otherwise": {"op": "constant", "value": 0.0}}
    if width is not None:
        kin["smoothing"] = {"width": width, "unit": {"symbol": "h"}}
    kout = {"op": "add", "args": [
        _mul(_fixed("KOUTMAX"), {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
                                 "denominator": {"op": "add", "args": [
                                     {"op": "constant", "value": 1.0}, hill]}}),
        _mul(_fixed("KOUTBASE"), _exp(_mul(_fixed("KOUTPNA"), AGE)))]}
    individual = [
        ("BW0_i", "kg", "W0", "ETA_BW0"), ("KINBASE_i", "kg/h", "KINBASE", "ETA_KIN"),
        ("TLAG_i", "h", "TLAGV", "ETA_TLAG")]
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "neonate-weight-turnover" + ("" if width is not None else "-exact-switch"),
            "parameters": [
                parameter("W0", t["wt.W0"], "kg"), parameter("KINBASE", t["wt.KINBASE"], "kg/h"),
                parameter("KINPNA", t["wt.KINPNA"], "1/h"),
                parameter("KOUTMAX", t["wt.KOUTMAX"], "1/h"),
                parameter("KOUTBASE", t["wt.KOUTBASE"], "1/h"),
                parameter("KOUTPNA", t["wt.KOUTPNA"], "1/h"), parameter("T50", t["wt.T50"], "h"),
                parameter("HILL", t["wt.HILL"], "1"), parameter("TLAGV", t["wt.TLAGV"], "h"),
                parameter("SIGMA_BW", t["wt.SIGMA_BW"], "kg", role="residual")],
            "random_effects": [{
                "id": "IIV", "effects": ["ETA_BW0", "ETA_KIN", "ETA_TLAG"],
                "covariance": [[float(OMEGA[i, j]) for j in range(3)] for i in range(3)],
                "structure": {"kind": "block_diagonal",
                              "blocks": [["ETA_BW0"], ["ETA_KIN"], ["ETA_TLAG"]]}}],
            "individual_parameters": [
                {"id": i, "unit": {"symbol": u},
                 "expression": _mul(_fixed(p), _exp({"op": "random_effect", "id": e}))}
                for i, u, p, e in individual],
            "components": [{
                "kind": "generic_ode", "id": "WTM", "compartments": ["BW"],
                "derivatives": [{"op": "subtract", "left": kin,
                                 "right": _mul(kout, {"op": "state", "id": "BW"})}],
                "initial_state": {"BW": {"source": "individual", "id": "BW0_i"}},
                "dosing": {"mode": "direct", "dose_compartment": "BW"}}],
            "endpoints": [{
                "id": "BW_OBS", "component": "WTM", "prediction": {"compartment": {"id": "BW"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_BW"}}],
            "interface": {"inputs": [], "outputs": [{
                "id": "BWO", "unit": {"symbol": "kg"}, "expression": {"op": "state", "id": "BW"}}]},
        },
        "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {},
    }


# --- Fixtures --------------------------------------------------------------------------------------

FIXTURES = "validation/frem/longitudinal/fixtures/weight_pk"
REFERENCE_SEED = 20261024
REFERENCE_SUBJECTS = 8
TRAJECTORY = {
    "covariate": "BW", "state": "wt.BW", "endpoint": "wt.BW_OBS", "scale": "identity",
    "domain": "positive", "effects": ["wt.ETA_BW0", "wt.ETA_KIN", "wt.ETA_TLAG"],
    "associated_effects": [], "structural": True, "structural_parameters": ["pk.BWCL", "pk.BWV"],
    "time_origin": {"anchor": "state_start"},
    # On the event axis: every birth lies 24 to 96 h before the first dose.
    "window": {"start": -100.0, "end": 300.0},
}


def _dump(value):
    return (json.dumps(value, indent=1) + "\n").encode()


def _without_smoothing(node):
    """`node` with every `select`'s declared smoothing removed: the exact switch."""
    if isinstance(node, dict):
        return {k: _without_smoothing(v) for k, v in node.items()
                if not (k == "smoothing" and node.get("op") == "select")}
    if isinstance(node, list):
        return [_without_smoothing(v) for v in node]
    return node


def fixtures(root, mantra):
    """Every file under `FIXTURES` this module writes, as `{name: bytes}`: the weight child; the
    composition, flattened by `mantra compose`, and its record; the FREM package (the flattened
    model and its `frem` trajectory) and its exact-switch twin (the same package with the switch's
    declared smoothing removed, nothing else); the reference population's joint document; and
    its truths at the true random effects, under the exact switch and under the smoothing."""
    import subprocess
    import tempfile
    root = Path(root)
    fixture = root / FIXTURES
    out = {"weight.model.json": _dump(weight_model())}
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / "weight.model.json").write_bytes(out["weight.model.json"])
        inspected = subprocess.run([str(mantra), "inspect-model", str(scratch / "weight.model.json")],
                                   check=True, capture_output=True, text=True)
        composition = json.loads((fixture / "weight_pk.composition.json").read_text())
        for child in composition["children"]:
            if child["namespace"] == "wt":
                child["semantic_hash"] = json.loads(inspected.stdout)["semantic_hash"]
        out["weight_pk.composition.json"] = (json.dumps(composition, indent=2) + "\n").encode()
        (scratch / "composition.json").write_bytes(out["weight_pk.composition.json"])
        subprocess.run([str(mantra), "compose", str(scratch / "composition.json"),
                        "--child", f"wt={scratch / 'weight.model.json'}",
                        "--child", f"pk={fixture / 'pk.model.json'}",
                        "--output", str(scratch / "composed.json"),
                        "--record", str(scratch / "record.json")],
                       check=True, capture_output=True, cwd=root)
        composed = json.loads((scratch / "composed.json").read_text())
        record = json.loads((scratch / "record.json").read_text())
    out["weight_pk.composed.model.json"] = _dump(composed)
    out["weight_pk.composition-record.json"] = _dump(record)
    frem = json.loads(json.dumps(composed))
    frem["scientific_model"]["id"] = "neonate-weight-paracetamol-frem"
    frem["scientific_model"]["frem"] = {"trajectories": [TRAJECTORY]}
    out["weight_pk_frem.model.json"] = _dump(frem)
    exact = _without_smoothing(frem)
    exact["scientific_model"]["id"] = "neonate-weight-paracetamol-frem-exact-switch"
    out["weight_pk_frem_exact_switch.model.json"] = _dump(exact)
    exact_population = simulate(REFERENCE_SEED, REFERENCE_SUBJECTS, "rich")
    smoothed_population = simulate(REFERENCE_SEED, REFERENCE_SUBJECTS, "rich",
                                   width=SMOOTHING_WIDTH_H)
    out["weight_pk.events.json"] = _dump(joint_events(exact_population))
    subjects = []
    for exact_s, smoothed_s in zip(exact_population, smoothed_population):
        assert exact_s["eta"] == smoothed_s["eta"]
        subjects.append({k: exact_s[k] for k in ("id", "birth", "doses", "pk_times", "true_conc",
                                                  "wt_times", "true_wt", "eta")}
                        | {"smoothed_conc": smoothed_s["true_conc"],
                           "smoothed_wt": smoothed_s["true_wt"]})
    out["reference.json"] = _dump({
        "schema_version": "mantra.frem-weight-pk-reference/v1alpha2",
        "description": (
            f"{REFERENCE_SUBJECTS} subjects of the weight/paracetamol example, simulated by "
            f"validation/scripts/frem_weight_pk.py (seed {REFERENCE_SEED}, rich weights): true "
            f"random effects ({', '.join(EFFECTS)}), and the weight and concentration at every "
            "record time at the truth, integrated by scipy's DOP853 at a relative tolerance of "
            "1e-12: `true_*` under the paper's exact switch, `smoothed_*` under the switch's "
            f"declared smoothing (width {SMOOTHING_WIDTH_H:g} h)."),
        "truth": TRUTH, "smoothing_width_h": SMOOTHING_WIDTH_H, "subjects": subjects})
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true",
                        help="fail if a committed fixture differs from what this writes")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    written = fixtures(root, root / "target/release/mantra")
    stale = [name for name, data in written.items()
             if not (root / FIXTURES / name).exists() or (root / FIXTURES / name).read_bytes() != data]
    if args.check:
        if stale:
            raise SystemExit(f"frem_weight_pk: {', '.join(stale)} differ from what "
                             "`frem_weight_pk.py` writes; rerun it without --check")
        print(f"frem_weight_pk: {len(written)} fixtures are what the generator writes")
        return
    for name in stale:
        (root / FIXTURES / name).write_bytes(written[name])
    print(f"frem_weight_pk: wrote {len(stale)} of {len(written)} fixtures")


if __name__ == "__main__":
    main()
