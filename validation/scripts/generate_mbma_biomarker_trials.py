#!/usr/bin/env python3
"""The worked MBMA example: an indirect-response biomarker meta-analysis (issue #206).

Writes, under validation/mbma/fixtures/:

  biomarker_meta_analysis.events.json               the published summaries of 20 trial arms
  biomarker_meta_analysis.model.json                the model, started away from the truth
  biomarker_meta_analysis.naive.model.json          the naive "read every value as a mean" control
  biomarker_meta_analysis.truth.json                the values that generated the data
  biomarker_meta_analysis.trial_nested.events.json  the same scenario, redrawn with a real
                                                     trial-level effect baked into the data
  biomarker_meta_analysis.trial_nested.model.json   `.model.json` plus a declared trial-level block
  biomarker_meta_analysis.trial_nested.truth.json   the values that generated the trial-nested data

**The scenario.** A drug suppresses production of a biomarker. Each published arm reports the
biomarker over time for a group of patients, not one patient — and, as real meta-analyses do, the
trials do not all report the same summary. Some publish a **mean and SD** with a count of patients
below their assay's limit of quantification; others publish a **median and interquartile range**
with that count. Both describe the same biomarker with the same between-patient SD, so they cannot
be split across two endpoints: endpoints own disjoint residual parameters (issue #46). One
`aggregate_likelihood` scores both, with each term guarded on the reporting style it describes.

**The model.** Turnover with inhibition of production, driven by a drug whose PK is taken as known:

    dDrug/dt      = -KE * Drug
    dBiomarker/dt = KOUT * (R0 * IC50 / (IC50 + Drug) - Biomarker),   Biomarker(0) = R0

so the biomarker falls from its baseline toward `R0 * IC50/(IC50 + Drug)` at the turnover rate and
recovers as the drug washes out. `R0`, `KOUT`, `IC50` and the between-patient SD `SIGMA_ADD` are
estimated; `KE` is a known constant.

The patient-level data are drawn and summarised **here**, by scipy and numpy, never by MANTRA's own
simulation: each arm's underlying patients are drawn around that arm's true trajectory, censored at
that trial's own LLOQ, and summarised the way its publication would. So the data owe nothing to the
likelihood being fitted.

**Trial-level variability (issue #81 axis 1).** `biomarker_meta_analysis.model.json`/
`.naive.model.json` and their committed recovery evidence are untouched by this addition — same
seed, same data-generating process as before. A **separate** scenario,
`biomarker_meta_analysis.trial_nested.*`, redraws the same structure with an additional genuine
trial-level draw `KAPPA_TRIAL` (one value per trial, shared by its 5 arms, nested inside each arm's
own `ETA_R0` draw) baked into the data, and a model that declares it via a `TRIAL` categorical
covariate and a group-level (`RandomEffectLevel::Group`) random-effect block — the motivating real
meta-analysis scenario axis 1 was deferred to, reusing this worked example rather than a toy. It
must be a separate dataset, not a superset flag on the same one: MANTRA's own execution/information/
fit paths (`mantra_engine::simulate_subject` included) reject a group-bearing plan outright
(`reject_group_level_random_effects`, issue #81 axis 1 phase 2) — so `.trial_nested.model.json`
cannot be fit yet, and generating its data from the *original* dataset's RNG stream would silently
retarget `.model.json`'s own committed recovery numbers at data whose extra variance component it
cannot see (`OMEGA_R0` recovered high by design, not by defect). This fixture instead proves the
extended model *compiles* and resolves group membership correctly, not that it fits; a recovery
test is future work.
"""
import json
import pathlib
import sys

import numpy as np
import scipy
from scipy import integrate, stats

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "validation/mbma/fixtures"

# Truth.
R0 = 100.0
KOUT = 0.35
IC50 = 60.0
KE = 0.15
SIGMA_ADD = 12.0
OMEGA_R0 = 0.15
# Between-trial variability on the baseline (issue #81 axis 1), used only by the trial-nested
# scenario below: one draw per trial, shared by its 5 arms, on top of each arm's own OMEGA_R0
# draw. Not yet fit by any production path (Stage 2b rejects every group-level block outright), so
# this is provenance for a future recovery test.
OMEGA_TRIAL = 0.10
# Starting values: every estimated parameter is off, and none by the same factor.
START = {"R0": 135.0, "KOUT": 0.70, "IC50": 20.0, "SIGMA_ADD": 22.0, "OMEGA_R0": 0.22}
TRIAL_START = dict(START, OMEGA_TRIAL=0.18)

DOSES = [0.0, 10.0, 30.0, 100.0, 300.0]
# Day 0 is the baseline every trial publishes before dosing; it is what pins `R0`.
TIMES = [0.0, 3.0, 7.0, 14.0, 28.0]
TRIALS = 4
# Trials alternate between the two reporting styles, and the assays differ with them: a trial
# reporting quartiles here also ran the more sensitive assay, which is why its records censor less.
MEAN_LLOQ = 40.0
QUANTILE_LLOQ = 22.0
ARM_SIZES = [64, 38, 120, 45, 86]
SEED = 20260922
TRIAL_NESTED_SEED = 20260930


def trajectory(dose, r0, times):
    """The true mean biomarker at `times` for one arm, by numerical integration."""

    def derivative(_t, state):
        drug, biomarker = state
        return [-KE * drug, KOUT * (r0 * IC50 / (IC50 + drug) - biomarker)]

    solution = integrate.solve_ivp(
        derivative, (0.0, max(times)), [dose, r0], t_eval=times, rtol=1e-10, atol=1e-12
    )
    return solution.y[1]


def quantile(sample, probability):
    """The order statistic at continuous rank `p*(n+1)`, interpolated — the convention
    `mbma_order_statistic_summary` scores, and what a trial computing quartiles does."""
    ordered = np.sort(sample)
    rank = probability * (len(sample) + 1)
    low, high = int(np.floor(rank)), int(np.ceil(rank))
    low, high = np.clip([low, high], 1, len(sample))
    weight = rank - np.floor(rank)
    return float(ordered[low - 1] * (1.0 - weight) + ordered[high - 1] * weight)


def missing():
    return {"missing": "not_reported"}


def generate(seed, include_trial_effect):
    """Draws and summarises one full 4-trial x 5-arm scenario. `include_trial_effect` bakes a real
    per-trial `kappa_trial` draw into each arm's baseline (issue #81 axis 1) and emits a `TRIAL`
    covariate record per arm; the resulting `records`/`arms` are otherwise identical in shape."""
    rng = np.random.default_rng(seed)
    records = []
    arms = []
    row = 0
    for trial in range(TRIALS):
        reports_quantiles = trial % 2 == 1
        lloq = QUANTILE_LLOQ if reports_quantiles else MEAN_LLOQ
        trial_id = f"T{trial + 1:02d}"
        # One draw per trial, shared by all 5 of its arms -- genuinely nests the arm-level
        # baseline draw below inside a trial-level tier, unlike `ETA_R0` alone.
        kappa_trial = OMEGA_TRIAL * rng.standard_normal() if include_trial_effect else 0.0
        for index, dose in enumerate(DOSES):
            arm = f"{trial_id}-D{int(dose)}"
            size = ARM_SIZES[(trial + index) % len(ARM_SIZES)]
            # Each arm carries its own baseline, on top of its trial's shared draw when one is
            # requested: the between-arm variability the model's `ETA_R0` describes, nested (in
            # the trial-nested scenario) within the between-trial variability `KAPPA_TRIAL`
            # describes. A meta-analysis has no patient-level link between arms, so arm is the
            # finest level a random effect can be at; trial is the coarsest this example
            # demonstrates.
            baseline = R0 * np.exp(kappa_trial + OMEGA_R0 * rng.standard_normal())
            if include_trial_effect:
                records.append(
                    {
                        "subject": arm,
                        "time": 0.0,
                        # A covariate value carries no "in force" semantics, so it never makes an
                        # otherwise-unambiguous timestamp ambiguous even without an explicit order.
                        "order": None,
                        "source_row": row,
                        "kind": "covariate_value",
                        "covariate": "TRIAL",
                        "value": trial_id,
                    }
                )
                row += 1
            # The placebo arm has no dose record at all: a dose of nothing is not an event, and
            # the drug compartment simply starts empty.
            if dose > 0.0:
                records.append(
                    {
                        "subject": arm,
                        "time": 0.0,
                        # The baseline summary is measured before dosing, so it takes the earlier
                        # slot and the dose the later one — stated explicitly, because they share
                        # a time.
                        "order": 1,
                        "source_row": row,
                        "kind": "dose",
                        "administration": "iv",
                        "amount": dose,
                    }
                )
                row += 1
            truth = trajectory(dose, baseline, TIMES)
            for time, mean in zip(TIMES, truth):
                sample = rng.normal(mean, SIGMA_ADD, size)
                below = int((sample < lloq).sum())
                statistics = {
                    "n": float(size),
                    "n_blq": float(below),
                    "lloq": lloq,
                }
                if reports_quantiles:
                    # A trial reporting quartiles can only do so while its first quartile is
                    # above the assay's limit; the conditional-binomial term below relies on that
                    # too, and the generator refuses to publish a summary its own data do not
                    # support.
                    q1 = quantile(sample, 0.25)
                    if q1 <= lloq:
                        raise SystemExit(
                            f"arm {arm} at t={time} has its first quartile at or below the "
                            "assay limit"
                        )
                    statistics["q1"] = q1
                    statistics["q3"] = quantile(sample, 0.75)
                    statistics["sd"] = missing()
                    value = quantile(sample, 0.5)
                else:
                    retained = sample[sample >= lloq]
                    if retained.size < 2:
                        raise SystemExit(
                            f"arm {arm} at t={time} retained fewer than two patients"
                        )
                    statistics["sd"] = float(retained.std(ddof=1))
                    statistics["q1"] = missing()
                    statistics["q3"] = missing()
                    value = float(retained.mean())
                records.append(
                    {
                        "subject": arm,
                        "time": time,
                        "order": 0 if time == 0.0 else None,
                        "source_row": row,
                        "kind": "aggregate_observation",
                        "value": value,
                        "statistics": statistics,
                    }
                )
                row += 1
            arms.append(
                {
                    "arm": arm,
                    "trial": trial_id,
                    "dose": dose,
                    "size": size,
                    "reports": "quantiles" if reports_quantiles else "mean",
                    "lloq": lloq,
                    **({"kappa_trial": kappa_trial} if include_trial_effect else {}),
                    "baseline": baseline,
                    "truth": list(map(float, truth)),
                }
            )
    return records, arms


def numeric(unit, lower=None):
    value = {"type": "numeric", "unit": unit}
    if lower is not None:
        value["lower"] = lower
    return value


def events_document(records, include_trial_covariate):
    document = {
        "schema_version": "mantra.events/v1alpha5",
        "summary_statistics": [
            # `n`, the BLQ count and the assay limit are reported by every trial; the summaries
            # themselves are reported by one style or the other, and a trial that did not
            # publish one *says so* rather than leaving the key out.
            {"id": "n", "value": numeric("1", 1.0), "missingness": {"policy": "forbidden"}},
            {"id": "n_blq", "value": numeric("1", 0.0), "missingness": {"policy": "forbidden"}},
            {"id": "lloq", "value": numeric("ng/mL", 0.0), "missingness": {"policy": "forbidden"}},
        ]
        + [
            {
                "id": statistic,
                "value": numeric("ng/mL", 0.0),
                "missingness": {"policy": "explicit_states", "states": ["not_reported"]},
            }
            for statistic in ("sd", "q1", "q3")
        ],
        "records": records,
    }
    if include_trial_covariate:
        # Declared time-invariant categorical covariate naming which trial an arm belongs to
        # (issue #81 axis 1): the group-level random-effect block's own key, resolved once per
        # arm, never inferred.
        document["covariates"] = [
            {
                "id": "TRIAL",
                "value": {
                    "type": "categorical",
                    "levels": [f"T{t + 1:02d}" for t in range(TRIALS)],
                },
                "missingness": {"policy": "forbidden"},
            }
        ]
    return document


# ---- the model ---------------------------------------------------------------------------------


def op(name, **fields):
    return {"op": name, **fields}


def constant(value):
    return op("constant", value=value)


def individual(name):
    return op("individual", id=name)


def summary(name):
    return op("summary", id=name)


def has_summary(name):
    return op("has_summary", id=name)


def fixed(name):
    return op("fixed", id=name)


def mul(*args):
    return op("multiply", args=list(args))


def add(*args):
    return op("add", args=list(args))


def sub(left, right):
    return op("subtract", left=left, right=right)


def div(numerator, denominator):
    return op("divide", numerator=numerator, denominator=denominator)


def log(arg):
    return op("log", arg=arg)


def lgamma(arg):
    return op("lgamma", arg=arg)


def log_ndtr(arg):
    return op("log_ndtr", arg=arg)


def standardised(value):
    """`(value - prediction) / sigma`, the argument every normal tail here is taken at."""
    return div(sub(value, op("prediction")), fixed("SIGMA_ADD"))


def quantile_blq_term():
    """The exact count of patients below the assay limit, *conditional on the reported first
    quartile* — a term written by hand beside the two named composites.

    Given the first quartile `X_(r) = q1` with `r = 0.25(n+1)`, the `a = r - 1` patients below it
    are i.i.d. from the same normal truncated to `(-inf, q1)`, so the number of them below the
    assay limit `c` is exactly Binomial(`a`, `F(c)/F(q1)`). That conditioning is the point: the
    unconditional Binomial(`n`, `F(c)`) would double-count the information the quartiles already
    carry, and the two disagree whenever censoring bites.
    """
    a = sub(mul(constant(0.25), add(summary("n"), constant(1.0))), constant(1.0))
    m = op("observation")
    ln_f_limit = log_ndtr(standardised(summary("lloq")))
    ln_f_q1 = log_ndtr(standardised(summary("q1")))
    ln_p = sub(ln_f_limit, ln_f_q1)
    # ln(1 - p) as ln(F(q1) - F(c)) - ln F(q1): a difference of tails rather than `1 - exp(...)`,
    # the same shape the order-statistic density already uses for its spacings.
    ln_one_minus_p = sub(
        log(sub(op("exp", arg=ln_f_q1), op("exp", arg=ln_f_limit))),
        ln_f_q1,
    )
    log_choose = sub(
        sub(lgamma(add(a, constant(1.0))), lgamma(add(m, constant(1.0)))),
        lgamma(add(sub(a, m), constant(1.0))),
    )
    return {
        "kind": "custom",
        "parameters": ["SIGMA_ADD"],
        "observed_nll": op(
            "negate",
            arg=add(log_choose, mul(m, ln_p), mul(sub(a, m), ln_one_minus_p)),
        ),
    }


def naive_likelihood():
    """The control: what a modeller writes today. Every published value is treated as a mean of `n`
    patients — the medians included, as the Wan/Luo conversion would — with no correction for the
    patients below each assay's limit. It is the same structural model and the same data; only the
    scoring of what a trial reported differs."""
    return {
        "kind": "sample_size_scaled",
        "n": {"kind": "event", "statistic": "n"},
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
    }


def model(values, likelihood=None, include_trial_block=False):
    error = {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}
    likelihood = likelihood or {
        "kind": "aggregate_likelihood",
        "terms": [
            # A trial that published a mean also published an SD, so `has_summary("sd")` is what
            # "this arm reported a mean" means in the data.
            {
                "id": "reported_mean",
                "when": has_summary("sd"),
                "observation": {"kind": "value"},
                "likelihood": {
                    "kind": "mbma_truncated_summary",
                    "error": error,
                    "sample_size": "n",
                    "censoring": {"count": "n_blq", "threshold": "lloq"},
                },
            },
            {
                "id": "reported_quartiles",
                "when": has_summary("q1"),
                "observation": {"kind": "value"},
                "likelihood": {
                    "kind": "mbma_order_statistic_summary",
                    "error": error,
                    "sample_size": "n",
                    "quantiles": [
                        {"probability": 0.25, "statistic": "q1"},
                        {"probability": 0.5},
                        {"probability": 0.75, "statistic": "q3"},
                    ],
                },
            },
            {
                "id": "quartile_trial_blq_count",
                "when": has_summary("q1"),
                "observation": {"kind": "summary", "statistic": "n_blq"},
                "likelihood": quantile_blq_term(),
            },
        ],
    }
    random_effects = [
        {
            "id": "BTV",
            "effects": ["ETA_R0"],
            "covariance": [[values.get("OMEGA_R0", OMEGA_R0) ** 2]],
        }
    ] + (
        [
            {
                "id": "IOT",
                "effects": ["KAPPA_TRIAL"],
                "covariance": [[values.get("OMEGA_TRIAL", OMEGA_TRIAL) ** 2]],
                "level": {"group": {"covariate": "TRIAL"}},
            }
        ]
        if include_trial_block
        else []
    )
    r0_random_effect = (
        add(
            op("random_effect", id="ETA_R0"),
            op("random_effect", id="KAPPA_TRIAL"),
        )
        if include_trial_block
        else op("random_effect", id="ETA_R0")
    )
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "mbma-biomarker-meta-analysis",
            "parameters": [
                {
                    "id": "R0",
                    "value": values["R0"],
                    "unit": {"symbol": "ng/mL"},
                    "domain": "positive",
                    "role": "structural",
                },
                {
                    "id": "KOUT",
                    "value": values["KOUT"],
                    "unit": {"symbol": "1/d"},
                    "domain": "positive",
                    "role": "structural",
                },
                {
                    "id": "IC50",
                    "value": values["IC50"],
                    "unit": {"symbol": "mg"},
                    "domain": "positive",
                    "role": "structural",
                },
                {
                    "id": "SIGMA_ADD",
                    "value": values["SIGMA_ADD"],
                    "unit": {"symbol": "ng/mL"},
                    "domain": "positive",
                    "role": "residual",
                },
            ],
            "random_effects": random_effects,
            "individual_parameters": [
                {
                    "id": "R0_i",
                    "unit": {"symbol": "ng/mL"},
                    "expression": mul(fixed("R0"), op("exp", arg=r0_random_effect)),
                },
                {"id": "KOUT_i", "unit": {"symbol": "1/d"}, "expression": fixed("KOUT")},
                {"id": "IC50_i", "unit": {"symbol": "mg"}, "expression": fixed("IC50")},
            ],
            "components": [
                {
                    "kind": "generic_ode",
                    "id": "PD",
                    "compartments": ["Drug", "Biomarker"],
                    "derivatives": [
                        op("negate", arg=mul(constant(KE), op("state", id="Drug"))),
                        mul(
                            individual("KOUT_i"),
                            sub(
                                div(
                                    mul(individual("R0_i"), individual("IC50_i")),
                                    add(individual("IC50_i"), op("state", id="Drug")),
                                ),
                                op("state", id="Biomarker"),
                            ),
                        ),
                    ],
                    "dosing": {"mode": "direct", "dose_compartment": "Drug"},
                    "initial_state": {"Biomarker": {"source": "individual", "id": "R0_i"}},
                }
            ],
            "endpoints": [
                {
                    "id": "biomarker",
                    "component": "PD",
                    "prediction": {"compartment": {"id": "Biomarker"}},
                    "likelihood": likelihood,
                }
            ],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


OUT.mkdir(parents=True, exist_ok=True)


def write_scenario(seed, include_trial_effect, suffix):
    records, arms = generate(seed, include_trial_effect)
    events = events_document(records, include_trial_covariate=include_trial_effect)
    censored = [
        record["statistics"]["n_blq"] / record["statistics"]["n"]
        for record in records
        if record["kind"] == "aggregate_observation"
    ]
    truth_values = {"R0": R0, "KOUT": KOUT, "IC50": IC50, "SIGMA_ADD": SIGMA_ADD}
    start_values = TRIAL_START if include_trial_effect else START
    truth = {
        "generator": "validation/scripts/generate_mbma_biomarker_trials.py",
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "seed": seed,
        "ke": KE,
        "omega_r0": OMEGA_R0,
        "truth": truth_values,
        "start": start_values,
        "doses": DOSES,
        "times": TIMES,
        "mean_lloq": MEAN_LLOQ,
        "quantile_lloq": QUANTILE_LLOQ,
        "arms": arms,
    }
    if include_trial_effect:
        truth["omega_trial"] = OMEGA_TRIAL
    entries = [
        (f"biomarker_meta_analysis{suffix}.events.json", events),
        (
            f"biomarker_meta_analysis{suffix}.model.json",
            model(start_values, include_trial_block=include_trial_effect),
        ),
        (f"biomarker_meta_analysis{suffix}.truth.json", truth),
    ]
    if not include_trial_effect:
        entries.append(
            (
                "biomarker_meta_analysis.naive.model.json",
                model(start_values, naive_likelihood()),
            )
        )
    for name, payload in entries:
        (OUT / name).write_bytes((json.dumps(payload, indent=1) + "\n").encode())

    summaries = [record for record in records if record["kind"] == "aggregate_observation"]
    quantile_arms = sum(1 for arm in arms if arm["reports"] == "quantiles")
    label = f"biomarker_meta_analysis{suffix}"
    print(
        f"wrote {OUT}/{label}.*: {len(arms)} arms "
        f"({quantile_arms} reporting quartiles, {len(arms) - quantile_arms} reporting means), "
        f"{len(summaries)} published summaries, censored fraction "
        f"{min(censored):.0%}-{max(censored):.0%} (mean {np.mean(censored):.0%})"
    )


write_scenario(SEED, include_trial_effect=False, suffix="")
write_scenario(TRIAL_NESTED_SEED, include_trial_effect=True, suffix=".trial_nested")
