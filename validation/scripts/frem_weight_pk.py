"""The neonatal weight/paracetamol example of issue #212, Stage 2, after Krzyzanski et al. (2019,
AAPS J 21:68): an independent simulator and the event documents each analysis reads.

The simulator shares nothing with the engine. Body weight follows the turnover model
`dBW/dt = KIN_i - KOUT BW` from `BW(0) = BW0_i`, whose closed form
`BW(t) = KIN_i/KOUT + (BW0_i - KIN_i/KOUT) exp(-KOUT t)` is evaluated directly; paracetamol
follows `dA/dt = I(t) - CL(t)/V(t) A` with `CL(t) = CL0 (BW(t)/BWREF)^BWCL exp(eta_CL)` and
`V(t) = V0 (BW(t)/BWREF)^BWV exp(eta_V)`, integrated by scipy's DOP853 method at a relative
tolerance of 1e-12 from one infusion boundary to the next, and observed as `A/V(t)` with
proportional error. Weights are observed with additive error.

The integrator is explicit so that a population is the same in every process. scipy's Radau,
used until 2026-10-25, moved its results in the last digits from one process to the next (its
small matrix products and factorizations go through OpenBLAS, whose rounding there depends on
where the arrays sit in memory), so the every-commit recovery slice did not rerun exactly. The
problem is not stiff, and the two agree to about 1e-10 relative.

What the paper has and this does not: time-varying input and loss rates (a delayed, exponentially
growing `k_in(t)` and a saturating `k_out(t)`, giving the postnatal weight dip and regain), the
covariates on them (gestational age, sex, delivery mode), and time measured from birth through the
postnatal age at the first dose. Here the rates are constant (the grammar has no time leaf, so a
time-varying rate would need a clock state, which a trajectory may not read), and time is measured
from birth. The PK model, its parameters, the weight measurement error and the dosing are the
paper's; `KIN` and `KOUT` are chosen for a gain of about 30 g a day from the paper's 3.61 kg.
"""
import numpy as np
from scipy.integrate import solve_ivp

TRUTH = {
    "wt.W0": 3.61, "wt.KIN": 0.0085, "wt.KOUT": 0.002, "wt.SIGMA_BW": 0.135,
    "pk.CL0": 0.556, "pk.V0": 3.51, "pk.BWCL": 1.67, "pk.BWV": 1.11, "pk.BWREF": 3.226,
    "pk.SIGMA_PROP": 0.166,
}
# (wt.ETA_BW0, wt.ETA_KIN, pk.ETA_CL, pk.ETA_V): diagonal, as the paper's.
OMEGA = np.diag([0.00962, 0.0841, 0.0925, 0.0315])
DOSE_MG = 40.0
INFUSION_H = 0.5
INTERVAL_H = 8.0
DOSES = 9
PK_AFTER_FIRST = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0]
PK_AFTER_LAST = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 24.0]
UNITS = {"time": "h", "amount": "mg", "concentration": "mg/L"}


def weight(t, bw0, kin, kout):
    steady = kin / kout
    return steady + (bw0 - steady) * np.exp(-kout * np.asarray(t, dtype=float))


def concentrations(times, first_dose, bw0, kin, theta, eta_cl, eta_v):
    """`A(t)/V(t)` at `times` (all at or after `first_dose`), by DOP853 across every infusion
    boundary."""
    kout = theta["wt.KOUT"]
    ref = theta["pk.BWREF"]

    def cl_v(t):
        r = weight(t, bw0, kin, kout) / ref
        cl = theta["pk.CL0"] * r ** theta["pk.BWCL"] * np.exp(eta_cl)
        v = theta["pk.V0"] * r ** theta["pk.BWV"] * np.exp(eta_v)
        return cl, v

    starts = [first_dose + k * INTERVAL_H for k in range(DOSES)]
    boundaries = sorted(set(starts + [s + INFUSION_H for s in starts] + list(times)))
    rate = DOSE_MG / INFUSION_H

    def rhs(t, a):
        cl, v = cl_v(t)
        infusing = any(s <= t < s + INFUSION_H for s in starts)
        return [(rate if infusing else 0.0) - cl / v * a[0]]

    amount = {}
    a = 0.0
    previous = first_dose
    for boundary in boundaries:
        if boundary > previous:
            # The interval's infusion state is that of its midpoint: boundaries split every change.
            solution = solve_ivp(rhs, (previous, boundary), [a], method="DOP853",
                                 rtol=1e-12, atol=1e-14)
            a = float(solution.y[0, -1])
        amount[boundary] = a
        previous = boundary
    return np.array([amount[t] / cl_v(t)[1] for t in times])


def design(rng, weights):
    """One subject's schedule: first dose 24 to 96 h after birth, nine 30-min infusions every
    8 h; concentrations after the first and the last dose; weights daily from birth (`rich`) or at
    birth and at the first dose only (`sparse`, the paper's)."""
    first = float(np.round(rng.uniform(24.0, 96.0), 1))
    last = first + (DOSES - 1) * INTERVAL_H
    pk = [first + h for h in PK_AFTER_FIRST] + [last + h for h in PK_AFTER_LAST]
    end = pk[-1]
    if weights == "rich":
        wt = list(np.arange(0.0, end + 1e-9, 24.0))
    else:
        wt = [0.0, first]
    return first, [first + k * INTERVAL_H for k in range(DOSES)], pk, wt


def simulate(seed, subjects, weights, theta=None):
    """A population: per subject its design, true random effects, weights and concentrations."""
    theta = dict(TRUTH if theta is None else theta)
    rng = np.random.default_rng(seed)
    population = []
    for index in range(subjects):
        first, doses, pk_times, wt_times = design(rng, weights)
        eta = rng.multivariate_normal(np.zeros(4), OMEGA)
        bw0 = theta["wt.W0"] * np.exp(eta[0])
        kin = theta["wt.KIN"] * np.exp(eta[1])
        true_wt = weight(wt_times, bw0, kin, theta["wt.KOUT"])
        observed_wt = true_wt + theta["wt.SIGMA_BW"] * rng.standard_normal(len(wt_times))
        conc = concentrations(pk_times, first, bw0, kin, theta, eta[2], eta[3])
        observed_conc = conc * (1.0 + theta["pk.SIGMA_PROP"] * rng.standard_normal(len(conc)))
        population.append({
            "id": f"N{index + 1:03d}", "first_dose": first, "doses": doses,
            "pk_times": pk_times, "conc": observed_conc.tolist(), "true_conc": conc.tolist(),
            "wt_times": wt_times, "wt": observed_wt.tolist(), "true_wt": true_wt.tolist(),
            "eta": eta.tolist(), "bw0": bw0, "kin": kin,
        })
    return population


def _dose(subject, time, row):
    return {"subject": subject, "time": time, "order": 0, "source_row": row, "kind": "dose",
            "administration": "iv", "amount": DOSE_MG, "rate": DOSE_MG / INFUSION_H,
            "duration": INFUSION_H}


def _order_at_doses(records):
    """Records that share a time are ordered explicitly, each kind its own order: a weight first
    (a series value in force, a measurement or a weight observation), then the samples (a trough is taken before the dose; the simulator's value at an infusion
    boundary is the one before the infusion starts), then the dose."""
    from collections import Counter
    shared = Counter((r["subject"], r["time"]) for r in records)
    for record in records:
        if shared[(record["subject"], record["time"])] > 1:
            weight = record["kind"] in ("series_event", "covariate_measurement") or \
                record.get("endpoint") == "BW_OBS"
            record["order"] = 0 if record["kind"] == "dose" else (-2 if weight else -1)
    return records


def _sorted(records):
    _order_at_doses(records)
    records.sort(key=lambda r: (r["subject"], r["time"], r["order"] if r["order"] is not None else 1,
                                r["source_row"]))
    for row, record in enumerate(records):
        record["source_row"] = row
    return records


def _weight_declaration(lower=0.0):
    return {"id": "BW", "value": {"type": "numeric", "unit": "kg", "lower": lower},
            "missingness": {"policy": "forbidden"}}


def joint_events(population, endpoint="pk.CONC"):
    """The joint model's document: every weight a `covariate_measurement` of `BW`."""
    records = []
    for s in population:
        for t in s["doses"]:
            records.append(_dose(s["id"], t, 0))
        for t, v in zip(s["wt_times"], s["wt"]):
            records.append({"subject": s["id"], "time": t, "order": None, "source_row": 0,
                            "kind": "covariate_measurement", "covariate": "BW", "value": v})
        for t, v in zip(s["pk_times"], s["conc"]):
            records.append({"subject": s["id"], "time": t, "order": None, "source_row": 0,
                            "kind": "observation", "endpoint": endpoint, "value": v})
    return {"schema_version": "mantra.events/v1alpha5", "units": UNITS,
            "measured_covariates": [_weight_declaration()], "records": _sorted(records)}


def composition_events(population):
    """The composition's document, for `mantra compose-stage`: weights as observations of the
    weight child's endpoint, concentrations of the PK child's (bare names, which the stage
    qualifies)."""
    records = []
    for s in population:
        for t in s["doses"]:
            records.append(_dose(s["id"], t, 0))
        for t, v in zip(s["wt_times"], s["wt"]):
            records.append({"subject": s["id"], "time": t, "order": None, "source_row": 0,
                            "kind": "observation", "endpoint": "BW_OBS", "value": v})
        for t, v in zip(s["pk_times"], s["conc"]):
            records.append({"subject": s["id"], "time": t, "order": None, "source_row": 0,
                            "kind": "observation", "endpoint": "CONC", "value": v})
    return {"schema_version": "mantra.events/v1alpha5", "units": UNITS,
            "records": _sorted(records)}


def weight_events(population):
    """The weight child's own document: its weights alone (the plug-in's upstream fit)."""
    records = []
    for s in population:
        for t, v in zip(s["wt_times"], s["wt"]):
            records.append({"subject": s["id"], "time": t, "order": None, "source_row": 0,
                            "kind": "observation", "endpoint": "BW_OBS", "value": v})
    return {"schema_version": "mantra.events/v1alpha5", "units": UNITS,
            "records": _sorted(records)}


def baseline_events(population):
    """The baseline-only control: one `covariate_value` of `BW` per subject, the last weight
    recorded at or before the first dose, held for the whole record."""
    records = []
    for s in population:
        known = [v for t, v in zip(s["wt_times"], s["wt"]) if t <= s["first_dose"]]
        records.append({"subject": s["id"], "time": 0.0, "order": None, "source_row": 0,
                        "kind": "covariate_value", "covariate": "BW", "value": known[-1]})
        for t in s["doses"]:
            records.append(_dose(s["id"], t, 0))
        for t, v in zip(s["pk_times"], s["conc"]):
            records.append({"subject": s["id"], "time": t, "order": None, "source_row": 0,
                            "kind": "observation", "endpoint": "CONC", "value": v})
    return {"schema_version": "mantra.events/v1alpha5", "units": UNITS,
            "covariates": [_weight_declaration()], "records": _sorted(records)}


def interpolation_events(population):
    """The interpolation control: every weight a value of the `BW` series, which the model
    interpolates linearly between measurements (flat outside them)."""
    records = []
    for s in population:
        for t in s["doses"]:
            records.append(_dose(s["id"], t, 0))
        for t, v in zip(s["wt_times"], s["wt"]):
            records.append({"subject": s["id"], "time": t, "order": None, "source_row": 0,
                            "kind": "series_event", "series": "BW", "value": v})
        for t, v in zip(s["pk_times"], s["conc"]):
            records.append({"subject": s["id"], "time": t, "order": None, "source_row": 0,
                            "kind": "observation", "endpoint": "CONC", "value": v})
    declaration = _weight_declaration()
    return {"schema_version": "mantra.events/v1alpha5", "units": UNITS,
            "series": [declaration], "records": _sorted(records)}
