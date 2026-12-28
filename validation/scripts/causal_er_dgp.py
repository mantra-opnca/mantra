"""The independent data-generating process of the causal exposure-response study (issue #281).

A NumPy transcription of the discrete-time process of Braniff (2026), Supporting Information A, and
of `sim_step` in the paper's supplementary code (`functions.R`): per interval, in order, biomarker,
dose, PK, outcome. Nothing here calls MANTRA: the truth this process produces is the interventional
risk computed from the process's own hazards, and the observed data it writes are what MANTRA is
then asked to analyse.

Issue #338 extends the process, each extension off by default so the paper's scenarios are
unchanged: dynamic regimes (an exposure rule or a dose rule on the drawn biomarker), a modified
treatment policy (the natural exposure shifted) and a binned stochastic intervention (the natural
exposure drawn within a bin by rejection), a per-interval log-normal dose multiplier (`dose_lsd`, so
the exposure has a continuous conditional law), and a competing event drawn first within each
interval from its own logistic hazard (`comp_0`, `comp_b`).

Two deliberate deviations from the paper's code, both stated in the study README:

* Concentrations are generated at the observation times the fit reads (`t_i + k / 2.001`, the
  paper's own data times, chosen there to avoid a tie with the next dose), where the paper's code
  generated them at `t_i + k / 2` and recorded them at the shifted times.
* NumPy's generator is not R's, so a replicate is never the paper's replicate; the paper's tables are
  matched in distribution only.
"""

from dataclasses import dataclass, field, replace

import numpy as np

# Parameters of SI Tables S1-S4, and the derived PK targets of `run_dose.R` / `run_pk.R`.
COMMON = {
    "dose_lsd": 0.0,
    "comp_0": None,
    "comp_b": 0.0,
    "hl_targ": 1.0,
    "cl_targ": 10.0,
    "ss_hl": 4.0,
    "a_frac": 0.5,
    "a_low": 10.0,
    "a_high": 20.0,
    "b0_lmu": 0.0,
    "b0_lsd": 0.25,
    "v0_lsd": 0.1,
    "c_sd": 0.05,
}

SCENARIOS = {
    "dose": {
        **COMMON,
        "ie50": 1.5,
        "kb": 0.25,
        "b_sd": 0.25,
        "gamma_0": -3.0,
        "gamma_b": 4.0,
        "cl0_lsd": 0.2,
        "phi_b": 0.0,
        "alpha_0": -3.5,
        "alpha_b": 3.0,
        "alpha_e": 0.25,
    },
    "pk": {
        **COMMON,
        "ie50": 5.0,
        "kb": 0.15,
        "b_sd": 0.2,
        "gamma_0": -4.0,
        "gamma_b": 0.0,
        "cl0_lsd": 0.1,
        "phi_b": 1.0,
        "alpha_0": -2.0,
        "alpha_b": -4.0,
        "alpha_e": -0.5,
    },
}

N_INTERVALS = 10
EXPOSURE_LEVELS = (0.5, 1.0, 1.5, 2.0, 2.5)
EVALUATION_LEVELS = (1.0, 2.0)
OBSERVATION_OFFSETS = tuple(k / 2.001 for k in range(3))
BIOMARKER_FLOOR = 0.001


def derived(param):
    k = np.log(2.0) / param["hl_targ"]
    v = param["cl_targ"] / k
    e_ref = (param["a_frac"] * param["a_low"] + (1 - param["a_frac"]) * param["a_high"]) / param[
        "cl_targ"
    ]
    return {"v0_median": v, "cl0_median": param["cl_targ"], "e_ref": e_ref}


@dataclass
class Population:
    """One simulated population: baseline draws and, per arm of `interventions`, the trajectories.

    Arrays are `[arm][subject, interval]`; arm 0 is the natural course (`None`).
    """

    scenario: str
    interventions: tuple
    b0: np.ndarray
    v0: np.ndarray
    cl0: np.ndarray
    dose: np.ndarray
    biomarker: list = field(default_factory=list)
    interrupted: list = field(default_factory=list)
    given: list = field(default_factory=list)
    clearance: list = field(default_factory=list)
    exposure: list = field(default_factory=list)
    hazard: list = field(default_factory=list)
    event: list = field(default_factory=list)
    # Issue #338: the competing event's hazard and indicator (empty arrays without one), and per
    # binned arm the subject-intervals whose rejection sampling found no draw in the bin.
    competing_hazard: list = field(default_factory=list)
    competing: list = field(default_factory=list)
    bin_misses: list = field(default_factory=list)
    # Natural course only: true concentrations at the observation offsets and their observations.
    concentration_true: np.ndarray = None
    concentration_observed: np.ndarray = None


def arm_kind(level):
    """`None` (natural course), a constant level, or a regime dictionary's `kind`."""
    if level is None:
        return "natural"
    if isinstance(level, dict):
        return level["kind"]
    return "constant"


def fires(regime, b):
    if regime["comparison"] == "lt":
        return b < regime["threshold"]
    return b > regime["threshold"]


def simulate(scenario, n, rng, interventions=(None, *EXPOSURE_LEVELS), param=None, bin_tries=200):
    """Simulates `n` subjects under every arm of `interventions` from shared baseline draws.

    An arm is `None` (the natural course), a constant exposure level, or a regime dictionary:
    `{"kind": "exposure_rule", "baseline": e, "threshold": c, "comparison": "lt"|"gt", "then": e'}`
    sets the interval's exposure after the biomarker is drawn; `{"kind": "dose_rule", "threshold",
    "comparison", "then": "hold" | fraction}` replaces the natural interruption by the rule on the
    assigned dose and runs the PK; `{"kind": "shift", "delta": d}` runs the natural mechanism and
    shifts the exposure (the biomarker and hazard read the shifted value and the shifted
    concentration carries over); `{"kind": "bin", "level": e, "half_width":
    h}` draws the natural mechanism by rejection until the exposure lies in `[e - h, e + h]`.
    """
    p = dict(SCENARIOS[scenario]) if param is None else dict(param)
    d = derived(p)
    b0_med = np.exp(p["b0_lmu"])
    b0 = np.exp(rng.normal(p["b0_lmu"], p["b0_lsd"], n))
    v0 = np.exp(rng.normal(np.log(d["v0_median"]), p["v0_lsd"], n))
    cl0 = np.exp(rng.normal(np.log(d["cl0_median"]), p["cl0_lsd"], n))
    n_low = int(round(n * p["a_frac"]))
    dose = rng.permutation(np.r_[np.full(n_low, p["a_low"]), np.full(n - n_low, p["a_high"])])
    pop = Population(scenario, tuple(interventions), b0, v0, cl0, dose)
    offsets = np.asarray(OBSERVATION_OFFSETS)
    for arm, level in enumerate(interventions):
        b = np.empty((n, N_INTERVALS))
        interrupted = np.zeros((n, N_INTERVALS), dtype=bool)
        given = np.empty((n, N_INTERVALS))
        clearance = np.empty((n, N_INTERVALS))
        exposure = np.empty((n, N_INTERVALS))
        hazard = np.empty((n, N_INTERVALS))
        event = np.zeros((n, N_INTERVALS), dtype=bool)
        kind = arm_kind(level)
        competing_hazard = np.empty((n, N_INTERVALS))
        competing = np.zeros((n, N_INTERVALS), dtype=bool)
        misses = np.zeros((n, N_INTERVALS), dtype=bool)
        if kind == "natural":
            c_true = np.empty((n, N_INTERVALS, offsets.size))
            c_obs = np.empty((n, N_INTERVALS, offsets.size))
        residual = np.zeros(n)
        for i in range(N_INTERVALS):
            # Biomarker (P_B): baseline at interval 1, then the indirect-response recursion.
            if i == 0:
                b[:, i] = b0
            else:
                setpoint = b0 / (1.0 + exposure[:, i - 1] / p["ie50"])
                mu = setpoint - (setpoint - b[:, i - 1]) * np.exp(-p["kb"])
                b[:, i] = np.maximum(rng.normal(mu, p["b_sd"] * mu), BIOMARKER_FLOOR)
            # The natural dose mechanism: interruption (none at interval 1) and the dose multiplier.
            pi = np.zeros(n)
            if i > 0:
                pi = 1.0 / (1.0 + np.exp(-(p["gamma_0"] + p["gamma_b"] * (b0_med - b[:, i]))))

            def natural_dose(mask):
                m = int(mask.sum())
                if p.get("dose_mode") == "titration":
                    # Issue #338: a continuous titration on the biomarker (the dose lowered as the
                    # biomarker falls, with a normal multiplier) in place of the binary
                    # interruption, so the exposure's conditional law is unimodal and a regular
                    # regime's density ratios are defined.
                    mult = 1.0 - p["dose_b"] * (b0_med - b[mask, i]) + rng.normal(0.0, p["dose_sd"], m)
                    amount = dose[mask] * np.maximum(mult, p.get("dose_floor", 0.5))
                    if i == 0 and p.get("loading") == "steady_state":
                        # A loading dose: the first interval starts at the steady state of the
                        # assigned dose, so its exposure is distributed like the later intervals'.
                        amount = amount / (1.0 - np.exp(-(clearance[mask, i] / v0[mask])))
                    return np.zeros(m, dtype=bool), amount
                inter = rng.random(m) < pi[mask] if i > 0 else np.zeros(m, dtype=bool)
                mult = np.exp(rng.normal(0.0, p["dose_lsd"], m)) if p["dose_lsd"] > 0 else np.ones(m)
                return inter, np.where(inter, 0.0, dose[mask] * mult)

            clearance[:, i] = cl0 * 2.0 ** (-(b0_med - b[:, i]) * p["phi_b"])
            k = clearance[:, i] / v0

            def pk(given_i):
                c_start = residual + given_i / v0
                return c_start, c_start * v0 / clearance[:, i] * (1.0 - np.exp(-k))

            if kind == "constant":
                interrupted[:, i], given[:, i] = natural_dose(np.ones(n, dtype=bool))
                c_start, _ = pk(given[:, i])
                exposure[:, i] = level
            elif kind == "exposure_rule":
                interrupted[:, i], given[:, i] = natural_dose(np.ones(n, dtype=bool))
                c_start, _ = pk(given[:, i])
                exposure[:, i] = np.where(fires(level, b[:, i]), level["then"], level["baseline"])
            elif kind == "dose_rule":
                fired = fires(level, b[:, i])
                amount = 0.0 if level["then"] == "hold" else dose * float(level["then"])
                interrupted[:, i] = fired
                given[:, i] = np.where(fired, amount, dose)
                c_start, exposure[:, i] = pk(given[:, i])
            elif kind == "bin":
                lower, upper = level["level"] - level["half_width"], level["level"] + level["half_width"]
                pending = np.ones(n, dtype=bool)
                inter_i = np.zeros(n, dtype=bool)
                given_i = np.zeros(n)
                for _ in range(bin_tries):
                    if not pending.any():
                        break
                    inter, g = natural_dose(pending)
                    trial_given = given_i.copy()
                    trial_given[pending] = g
                    _, e_trial = pk(trial_given)
                    accept = pending & (e_trial >= lower) & (e_trial <= upper)
                    inter_i[accept] = inter[accept[pending]]
                    given_i[accept] = trial_given[accept]
                    pending &= ~accept
                # A subject-interval with no accepted draw keeps its last proposal: a positivity
                # failure of the bin, counted.
                if pending.any():
                    misses[pending, i] = True
                    inter, g = natural_dose(pending)
                    inter_i[pending] = inter
                    given_i[pending] = g
                interrupted[:, i], given[:, i] = inter_i, given_i
                c_start, exposure[:, i] = pk(given[:, i])
            else:  # natural course and the shift
                interrupted[:, i], given[:, i] = natural_dose(np.ones(n, dtype=bool))
                c_start, exposure[:, i] = pk(given[:, i])
                if kind == "natural":
                    c_true[:, i, :] = c_start[:, None] * np.exp(-k[:, None] * offsets[None, :])
                    c_obs[:, i, :] = rng.normal(c_true[:, i, :], p["c_sd"] * c_true[:, i, :])
                elif kind == "shift":
                    # The shift is of the realized exposure, as a dose adjustment: the concentration
                    # that carries over into the next interval is the shifted one, so the natural
                    # mechanism of the next interval reads the intervened history (the modified
                    # treatment policy's natural value under the intervened past).
                    exposure[:, i] = exposure[:, i] + level["delta"]
                    c_start = c_start + level["delta"] * clearance[:, i] / (v0 * (1.0 - np.exp(-k)))
            residual = c_start * np.exp(-k)
            # The competing event (issue #338), decided first within the interval.
            if p["comp_0"] is not None:
                competing_hazard[:, i] = 1.0 / (
                    1.0 + np.exp(-(p["comp_0"] + p["comp_b"] * (b0_med - b[:, i])))
                )
                competing[:, i] = rng.random(n) < competing_hazard[:, i]
            # Outcome (P_R).
            hazard[:, i] = 1.0 / (
                1.0
                + np.exp(
                    -(
                        p["alpha_0"]
                        + p["alpha_e"] * (exposure[:, i] - d["e_ref"])
                        + p["alpha_b"] * (b0_med - b[:, i])
                    )
                )
            )
            event[:, i] = (rng.random(n) < hazard[:, i]) & ~competing[:, i]
        pop.biomarker.append(b)
        pop.interrupted.append(interrupted)
        pop.given.append(given)
        pop.clearance.append(clearance)
        pop.exposure.append(exposure)
        pop.hazard.append(hazard)
        pop.event.append(event)
        pop.competing_hazard.append(competing_hazard if p["comp_0"] is not None else np.zeros((n, 0)))
        pop.competing.append(competing)
        pop.bin_misses.append(misses)
        if kind == "natural":
            pop.concentration_true = c_true
            pop.concentration_observed = c_obs
    return pop


def subset(pop, index):
    """The subjects `index` of `pop`, in that order."""
    pick = lambda arrays: [a[index] for a in arrays]
    return replace(
        pop,
        b0=pop.b0[index],
        v0=pop.v0[index],
        cl0=pop.cl0[index],
        dose=pop.dose[index],
        biomarker=pick(pop.biomarker),
        interrupted=pick(pop.interrupted),
        given=pick(pop.given),
        clearance=pick(pop.clearance),
        exposure=pick(pop.exposure),
        hazard=pick(pop.hazard),
        event=pick(pop.event),
        competing_hazard=pick(pop.competing_hazard),
        competing=pick(pop.competing),
        bin_misses=pick(pop.bin_misses),
        concentration_true=pop.concentration_true[index],
        concentration_observed=pop.concentration_observed[index],
    )


def sample_trial(pop, n, rng):
    """`n` subjects drawn without replacement, stratified by assigned dose (each dose's share of
    the population, rounded; the last dose takes the remainder)."""
    doses = np.unique(pop.dose)
    strata = [np.flatnonzero(pop.dose == d) for d in doses]
    counts = [int(round(n * s.size / pop.dose.size)) for s in strata[:-1]]
    counts.append(n - sum(counts))
    index = np.concatenate([rng.choice(s, c, replace=False) for s, c in zip(strata, counts)])
    return subset(pop, index)


def followed(pop):
    """Per subject, the number of natural-course intervals observed: censored at the first event
    (of either cause)."""
    ended = pop.event[0] | pop.competing[0]
    first = np.where(ended.any(axis=1), ended.argmax(axis=1) + 1, N_INTERVALS)
    return first


def arm_key(level):
    """The report's name of an arm: the level, or the regime's id."""
    return level["id"] if isinstance(level, dict) else level


def truth(pop):
    """Per intervention level: the within-sample interventional cumulative risk by interval.

    Each subject's risk under the intervention is `1 - prod(1 - Pr)` over its own counterfactual
    hazards; the sample ACERC is their mean (SI E).
    """
    out = {}
    for arm, level in enumerate(pop.interventions):
        if level is None:
            continue
        survival = np.cumprod(1.0 - pop.hazard[arm], axis=1)
        out[arm_key(level)] = (1.0 - survival).mean(axis=0)
    return out


def truth_competing(pop):
    """Per arm: the primary event's cumulative incidence by interval with the competing event
    decided first in each interval (the total effect), the competing event's incidence, and the
    controlled direct effect (the competing hazard set to zero, which is `truth`)."""
    out = {}
    for arm, level in enumerate(pop.interventions):
        if level is None or pop.competing_hazard[arm].shape[1] == 0:
            continue
        q, r = pop.hazard[arm], pop.competing_hazard[arm]
        stay = (1.0 - r) * (1.0 - q)
        entering = np.concatenate([np.ones((q.shape[0], 1)), np.cumprod(stay, axis=1)[:, :-1]], axis=1)
        primary = np.cumsum(entering * (1.0 - r) * q, axis=1).mean(axis=0)
        competing = np.cumsum(entering * r, axis=1).mean(axis=0)
        out[arm_key(level)] = {
            "total_effect": primary.tolist(),
            "competing": competing.tolist(),
            "controlled_direct_effect": (1.0 - np.cumprod(1.0 - q, axis=1)).mean(axis=0).tolist(),
        }
    return out


def subject_ids(n):
    return [f"S{j + 1:04d}" for j in range(n)]


def events_document(pop, observations=(0, 1, 2), missing_biomarker=None, follow=None,
                    events=True, competing_series="D"):
    """The observed natural course as a `mantra.events/v1alpha5` document.

    Per observed interval `i` (starting at `t = i - 1`): a dose record unless interrupted, the
    concentration observations at `observations` (indices into `OBSERVATION_OFFSETS`), the biomarker
    `B` and the event indicator `R` as series records at the interval start, and per subject the
    baseline biomarker `B0` and assigned dose `ARM` as covariates. Records after a subject's first
    event are not written. `missing_biomarker[j, i]` drops a biomarker record, `follow[j]` ends a
    subject's follow-up earlier (administrative censoring), and `events=False` writes every event
    indicator as 0 (a data set the hazard cannot be fit to). With a competing event in the process
    its indicator is written as the series `competing_series` beside `R` (issue #338).
    """
    has_competing = pop.competing_hazard[0].shape[1] > 0
    n = pop.b0.size
    n_obs = followed(pop) if follow is None else np.minimum(followed(pop), follow)
    records = []
    row = 0
    orders = {}

    def add(record):
        # Every record sharing a timestamp carries an explicit, distinct order: series values, then
        # the dose, then the observation at the dose instant (which reads the post-dose state).
        nonlocal row
        record["source_row"] = row
        row += 1
        if record.pop("ordered", False):
            key = (record["subject"], record["time"])
            record["order"] = orders.get(key, 0)
            orders[key] = record["order"] + 1
        else:
            record["order"] = None
        records.append(record)

    for j, sid in enumerate(subject_ids(n)):
        add({"subject": sid, "time": 0.0, "ordered": True, "kind": "covariate_value",
             "covariate": "B0", "value": float(pop.b0[j])})
        add({"subject": sid, "time": 0.0, "ordered": True, "kind": "covariate_value",
             "covariate": "ARM", "value": float(pop.dose[j])})
        for i in range(int(n_obs[j])):
            t = float(i)
            if i == 0 or missing_biomarker is None or not missing_biomarker[j, i]:
                add({"subject": sid, "time": t, "ordered": True, "kind": "series_event",
                     "series": "B", "value": float(pop.biomarker[0][j, i])})
            add({"subject": sid, "time": t, "ordered": True, "kind": "series_event",
                 "series": "R", "value": float(pop.event[0][j, i]) if events else 0.0})
            if has_competing:
                add({"subject": sid, "time": t, "ordered": True, "kind": "series_event",
                     "series": competing_series, "value": float(pop.competing[0][j, i])})
            if not pop.interrupted[0][j, i]:
                add({"subject": sid, "time": t, "ordered": True, "kind": "dose",
                     "administration": "iv", "amount": float(pop.given[0][j, i])})
            for k in observations:
                offset = OBSERVATION_OFFSETS[k]
                add({"subject": sid, "time": t + offset, "ordered": k == 0,
                     "kind": "observation",
                     "value": float(pop.concentration_observed[j, i, k])})
    series = [
        {"id": "B", "value": {"type": "numeric", "unit": "1", "lower": 0.0},
         "missingness": {"policy": "forbidden"}},
        {"id": "R", "value": {"type": "numeric", "unit": "1", "lower": 0.0, "upper": 1.0},
         "missingness": {"policy": "forbidden"}},
    ]
    if has_competing:
        series.append({"id": competing_series,
                       "value": {"type": "numeric", "unit": "1", "lower": 0.0, "upper": 1.0},
                       "missingness": {"policy": "forbidden"}})
    return {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": series,
        "covariates": [
            {"id": "B0", "value": {"type": "numeric", "unit": "1", "lower": 0.0},
             "missingness": {"policy": "forbidden"}},
            {"id": "ARM", "value": {"type": "numeric", "unit": "mg", "lower": 0.0},
             "missingness": {"policy": "forbidden"}},
        ],
        "records": records,
    }


def person_interval_rows(pop, exposure=None):
    """The observed person-interval table, censored at the first event, as dictionaries.

    `exposure` replaces the true natural-course exposure (an imputed one, `[subject, interval]`).
    """
    n = pop.b0.size
    n_obs = followed(pop)
    e = pop.exposure[0] if exposure is None else exposure
    rows = []
    for j, sid in enumerate(subject_ids(n)):
        for i in range(int(n_obs[j])):
            rows.append({
                "id": sid, "interval": i + 1, "arm": float(pop.dose[j]), "b0": float(pop.b0[j]),
                "b": float(pop.biomarker[0][j, i]), "e": float(e[j, i]),
                "e_true": float(pop.exposure[0][j, i]), "r": int(pop.event[0][j, i]),
                "interrupted": int(pop.interrupted[0][j, i]),
                "cl": float(pop.clearance[0][j, i]),
            })
    return rows
