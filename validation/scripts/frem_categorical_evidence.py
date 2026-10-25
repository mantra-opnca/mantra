#!/usr/bin/env python3
"""Categorical FREM covariates (issue #302): recovery against two naive controls.

`python3 validation/scripts/frem_categorical_evidence.py . --mode smoke|full` simulates populations
with numpy from known models (closed-form one-compartment oral PK; nothing of the engine generates
data) and, per replicate, runs the workflow as a user would: `mantra frem construct` from the base
model and the declared covariates, `mantra fit` (the default `Rtr` and its default uncertainty),
`mantra frem report`.

**Nominal arm.** A four-level nominal covariate RACE (W, B, A, O with probabilities 0.5, 0.3, 0.15,
0.05; W the reference) under the general location model: each level shifts ETA_CL, ETA_V and the
log-weight coordinate, and the within-cell joint block is shared. A fifth of the categories and of
the weights are missing completely at random, and the sparse level O is just above the
construction's `minimum_cell_subjects` (5) in a population of 250 (about ten subjects record it; a
replicate where fewer than five do is refused by construction, by design, and counted apart from
the failures). Per replicate the same data are
fitted twice more, as the two naive treatments the issue rules out:

* **Gaussian dummies** (the surrogate of the Pharmpy and PMXFrem tutorials): three 0/1 indicator
  columns, each a continuous FREM covariate with its proportion as its mean, all missing where the
  category is. Its level contrasts are the mutually adjusted coefficients of the dummies, the
  contrast adjusted for the weight.
* **Independent per-dummy thresholds**: each indicator its own binary covariate under the
  threshold model, fitted one at a time. Its contrast for a level is that indicator's "1 against
  0", so the level against every other level, not against the reference.

For each, the probability the fitted law puts on impossible combinations (two indicators at once):
by Monte Carlo of the fitted Gaussian rounded at one half for the dummies, by the product of the
fitted marginals for the independent thresholds, and exactly zero under the general location model,
whose cells are the only outcomes.

**Ordinal arm.** A three-level ordinal covariate SEV under the latent threshold model, its latent
coordinate correlated with ETA_CL and the weight, a fifth missing. The thresholds, the latent's
covariance with ETA_CL and the level contrasts are reported. `LaplaceContinuous` is not exact with
a rectangle probability in the integrand, so this arm's bias includes the approximation's.

Every estimand's bias, relative bias, Monte Carlo SE, RMSE and the coverage of the delta-method 95%
interval are reported against tolerances declared before the run, failed and unconverged fits in
the denominators. The full tier (`just frem-categorical-recovery`, on demand) runs 100 replicates per
arm; the smoke tier (`just validation`) runs 2 and writes only smoke-marked files.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
parser.add_argument("--replicates", type=int)
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
DIR = ROOT / "validation/frem/categorical"
REP, ASSETS = DIR / "reports", DIR / "assets"
BASE = ROOT / "validation/frem/fixtures/base.model.json"
WORK = ROOT / "target/frem_categorical" / MODE
for d in (REP, ASSETS, WORK):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
REPLICATES = args.replicates or (2 if SMOKE else 100)
SUBJECTS = 250
MAX_ITERATIONS = "300"
DOSE = 100.0
TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
THETA = {"CL": 4.0, "V": 20.0, "Ka": 1.2, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1}
MISSING = 0.2

# ---- the nominal arm ----------------------------------------------------------------------------
LEVELS = ["W", "B", "A", "O"]
PI = np.array([0.5, 0.3, 0.15, 0.05])
# Each level's shift of (ETA_CL, ETA_V, Z_WT); W's is zero.
SHIFT = {"W": [0.0, 0.0, 0.0], "B": [0.25, 0.0, -0.10], "A": [-0.20, 0.15, -0.15], "O": [0.40, -0.10, 0.05]}
# The within-cell joint block over (ETA_CL, ETA_V, ETA_KA, Z_WT); ETA_KA a group of its own.
SD = np.array([0.3, 0.25, 0.4, 0.2])
CORR = np.array([
    [1.0, 0.2, 0.0, 0.6],
    [0.2, 1.0, 0.0, 0.5],
    [0.0, 0.0, 1.0, 0.0],
    [0.6, 0.5, 0.0, 1.0],
])
OMEGA = CORR * np.outer(SD, SD)
MU_WT = 0.05

# ---- the ordinal arm ----------------------------------------------------------------------------
SEVERITY = ["mild", "moderate", "severe"]
TAU = np.array([-0.5, 0.8])
# The joint factor over (ETA_CL, ETA_V, ETA_KA, Z_WT, L_SEV): the latent row's diagonal is one.
FACTOR = np.zeros((5, 5))
FACTOR[:4, :4] = np.linalg.cholesky(OMEGA)
FACTOR[4] = [0.6, 0.0, 0.0, 0.3, 1.0]
OMEGA_ORDINAL = FACTOR @ FACTOR.T

# Declared before the run: what the general location and threshold models must meet. The controls
# carry no verdict: they are what the issue rules out.
TOLERANCES = {
    "location_relative_bias": 0.15,
    "coverage": [0.88, 0.99],
    "failure_rate": 0.05,
}


def write_json(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1) + "\n").encode())


def run(command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True)


def pk_records(sid, eta, rng, row):
    cl = THETA["CL"] * np.exp(eta[0])
    v = THETA["V"] * np.exp(eta[1])
    ka = THETA["Ka"] * np.exp(eta[2])
    records = [{"subject": sid, "time": 0.0, "order": None, "source_row": row, "kind": "dose",
                "administration": "extravascular", "amount": DOSE}]
    row += 1
    k = cl / v
    for t in TIMES:
        mean = DOSE / v * ka / (ka - k) * (np.exp(-k * t) - np.exp(-ka * t))
        sd = np.sqrt(THETA["SIGMA_ADD"] ** 2 + (THETA["SIGMA_PROP"] * mean) ** 2)
        records.append({"subject": sid, "time": t, "order": None, "source_row": row,
                        "kind": "observation", "value": float(mean + rng.normal(0.0, sd))})
        row += 1
    return records, row


def covariate(sid, row, name, value):
    record = {"subject": sid, "time": 0.0, "order": None, "source_row": row,
              "kind": "covariate_value", "covariate": name}
    if value is None:
        record["missing"] = "not_recorded"
    else:
        record["value"] = value
    return record


MISSINGNESS = {"policy": "explicit_states", "states": ["not_recorded"]}


def events_document(records, covariates):
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": covariates, "records": records}


def simulate_nominal(replicate):
    """The population, as recorded, and as each control records the category."""
    rng = np.random.default_rng([302_000, replicate])
    levels = rng.choice(4, size=SUBJECTS, p=PI)
    draws = rng.multivariate_normal(np.zeros(4), OMEGA, SUBJECTS)
    shifts = np.array([SHIFT[LEVELS[l]] for l in levels])
    eta = draws[:, :3].copy()
    eta[:, 0] += shifts[:, 0]
    eta[:, 1] += shifts[:, 1]
    z = MU_WT + shifts[:, 2] + draws[:, 3]
    seen_level = rng.uniform(size=SUBJECTS) > MISSING
    seen_weight = rng.uniform(size=SUBJECTS) > MISSING
    documents = {"general_location": [], "dummies": [], "per_dummy": []}
    rows = {key: 0 for key in documents}
    for i in range(SUBJECTS):
        sid = f"s{i + 1:03d}"
        level = LEVELS[levels[i]] if seen_level[i] else None
        weight = round(float(70.0 * np.exp(z[i])), 4) if seen_weight[i] else None
        pk, _ = pk_records(sid, eta[i], rng, 0)
        for key in documents:
            records = documents[key]
            row = rows[key]
            records.append(covariate(sid, row, "WT", weight))
            row += 1
            for k, name in enumerate(LEVELS[1:], start=1):
                if key == "general_location":
                    break
                indicator = None if level is None else (1.0 if level == name else 0.0)
                if key == "per_dummy" and indicator is not None:
                    indicator = str(int(indicator))
                records.append(covariate(sid, row, f"D_{name}", indicator))
                row += 1
            if key == "general_location":
                records.append(covariate(sid, row, "RACE", level))
                row += 1
            for record in pk:
                records.append({**record, "source_row": row})
                row += 1
            rows[key] = row
    weight_declaration = {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.5},
                          "missingness": MISSINGNESS}
    out = {
        "general_location": events_document(documents["general_location"], [
            weight_declaration,
            {"id": "RACE", "value": {"type": "categorical", "levels": LEVELS}, "missingness": MISSINGNESS}]),
        "dummies": events_document(documents["dummies"], [weight_declaration] + [
            {"id": f"D_{n}", "value": {"type": "numeric", "unit": "1"}, "missingness": MISSINGNESS}
            for n in LEVELS[1:]]),
        "per_dummy": events_document(documents["per_dummy"], [weight_declaration] + [
            {"id": f"D_{n}", "value": {"type": "categorical", "levels": ["0", "1"]}, "missingness": MISSINGNESS}
            for n in LEVELS[1:]]),
    }
    out["levels"] = levels
    return out


def simulate_ordinal(replicate):
    rng = np.random.default_rng([302_500, replicate])
    u = rng.standard_normal((SUBJECTS, 5))
    x = u @ FACTOR.T
    eta, z, latent = x[:, :3], MU_WT + x[:, 3], x[:, 4]
    level = (latent[:, None] > TAU[None, :]).sum(axis=1)
    seen_level = rng.uniform(size=SUBJECTS) > MISSING
    seen_weight = rng.uniform(size=SUBJECTS) > MISSING
    records, row = [], 0
    for i in range(SUBJECTS):
        sid = f"s{i + 1:03d}"
        records.append(covariate(sid, row, "WT", round(float(70.0 * np.exp(z[i])), 4) if seen_weight[i] else None))
        row += 1
        records.append(covariate(sid, row, "SEV", SEVERITY[level[i]] if seen_level[i] else None))
        row += 1
        pk, row = pk_records(sid, eta[i], rng, row)
        records.extend(pk)
    return events_document(records, [
        {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.5}, "missingness": MISSINGNESS},
        {"id": "SEV", "value": {"type": "categorical", "levels": SEVERITY}, "missingness": MISSINGNESS}])


def workflow(work, events, request):
    """construct, fit, report; the fit and the report, or an error."""
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / "events.json", events)
    write_json(work / "request.json", request)
    steps = [
        ["frem", "construct", BASE, work / "events.json", "--request", work / "request.json",
         "--package", work / "frem.model.json", "--overwrite"],
        ["fit", work / "frem.model.json", work / "events.json", "--output", work / "fit.json",
         "--max-iterations", MAX_ITERATIONS],
        ["frem", "report", work / "frem.model.json", work / "events.json", "--fit-result",
         work / "fit.json", "--output", work / "report.json"],
    ]
    for step, command in zip(("construct", "fit", "report"), steps):
        result = run([MANTRA] + command)
        if result.returncode != 0:
            return None, f"{step}: {result.stderr[-400:]}"
    return (json.loads((work / "fit.json").read_text()),
            json.loads((work / "report.json").read_text())), None


def request(covariates=(), categorical=()):
    return {"schema_version": "mantra.frem-construction-request/v1alpha1",
            "covariates": list(covariates), "categorical": list(categorical),
            "targets": ["ETA_CL", "ETA_V"]}


WEIGHT = {"covariate": "WT", "transform": {"kind": "log", "reference": 70.0}}


def estimate(value):
    return {"estimate": value["estimate"], "se": value.get("standard_error")}


def nominal_truth():
    b = OMEGA[0, 3] / OMEGA[3, 3]
    truth = {}
    for name in LEVELS[1:]:
        cl, v, wt = SHIFT[name]
        truth[f"shift[ETA_CL,{name}]"] = cl
        truth[f"shift[ETA_V,{name}]"] = v
        truth[f"shift[Z_WT,{name}]"] = wt
        truth[f"adjusted[ETA_CL,{name}|WT]"] = cl - b * wt
    for name, p in zip(LEVELS, PI):
        truth[f"probability[{name}]"] = p
    truth["coefficient[ETA_CL,WT]"] = b
    return truth


def impossible_mass_gaussian(fit):
    """The fitted dummies' Gaussian, rounded at one half: the probability of two or more ones."""
    sm = fit["model"]
    names = [f"Z_D_{n}" for n in LEVELS[1:]]
    block = sm["random_effects"][0]
    lower = np.array(block["covariance_cholesky"]) if block.get("covariance_cholesky") else None
    omega = lower @ lower.T if lower is not None else np.array(block["covariance"])
    index = [block["effects"].index(n) for n in names]
    mean = np.array([next(p["value"] for p in sm["parameters"] if p["id"] == f"MU_D_{n}") for n in LEVELS[1:]])
    draws = np.random.default_rng(302).multivariate_normal(mean, omega[np.ix_(index, index)], 200_000)
    return float(((draws > 0.5).sum(axis=1) >= 2).mean())


def nominal_replicate(index):
    work = WORK / "nominal" / f"r{index:03d}"
    documents = simulate_nominal(index)
    # The draws themselves: each level's proportion among all the subjects, as an ideal estimator
    # that saw every category would estimate it.
    outcome = {"replicate": index, "status": "ok", "estimates": {}, "controls": {},
               "drawn": {name: float((documents["levels"] == k).mean()) for k, name in enumerate(LEVELS)}}
    fitted, error = workflow(work / "general_location", documents["general_location"], request(
        [WEIGHT], [{"covariate": "RACE", "reference": "W"}]))
    if fitted is None:
        status = "refused_sparse" if "minimum_cell_subjects" in error else "failed"
        return {**outcome, "status": status, "error": error}
    fit, report = fitted
    outcome["converged"] = bool(fit.get("converged"))
    section = report["categorical"]
    race = section["covariates"][0]
    for contrast in race["contrasts"]:
        if contrast["against"] != "W":
            continue
        name = contrast["level"]
        for effect in contrast["effects"]:
            outcome["estimates"][f"shift[{effect['effect']},{name}]"] = estimate(effect["shift"])
            if effect["effect"] == "ETA_CL":
                adjusted = next(a for a in effect["adjusted"] if a["subset"] == ["WT"])
                outcome["estimates"][f"adjusted[ETA_CL,{name}|WT]"] = estimate(adjusted["shift"])
        coordinate = next(c for c in contrast["coordinates"] if c["covariate"] == "WT")
        outcome["estimates"][f"shift[Z_WT,{name}]"] = estimate(coordinate["shift"])
    for level in race["level_probabilities"]:
        outcome["estimates"][f"probability[{level['level']}]"] = estimate(level["probability"])
    marginal = next(s for s in report["subsets"] if s["kind"] == "marginal" and s["subset"] == ["WT"])
    outcome["estimates"]["coefficient[ETA_CL,WT]"] = estimate(marginal["effects"][0]["coefficients"][0])

    # Control (a): Gaussian dummies.
    fitted, error = workflow(work / "dummies", documents["dummies"], request(
        [WEIGHT] + [{"covariate": f"D_{n}", "transform": {"kind": "identity", "reference": 0.0}}
                    for n in LEVELS[1:]]))
    if fitted is None:
        outcome["controls"]["dummies"] = {"status": "failed", "error": error}
    else:
        fit, report = fitted
        everything = next(s for s in report["subsets"] if s["kind"] == "all")
        cl = everything["effects"][0]
        control = {"status": "ok", "converged": bool(fit.get("converged")), "estimates": {},
                   "impossible_mass": impossible_mass_gaussian(fit)}
        for name in LEVELS[1:]:
            position = everything["subset"].index(f"D_{name}")
            control["estimates"][f"adjusted[ETA_CL,{name}|WT]"] = estimate(cl["coefficients"][position])
        outcome["controls"]["dummies"] = control

    # Control (b): independent per-dummy thresholds, one fit each.
    control = {"status": "ok", "estimates": {}, "converged": True}
    marginals = []
    for name in LEVELS[1:]:
        fitted, error = workflow(work / f"per_dummy_{name}", documents["per_dummy"], request(
            [WEIGHT], [{"covariate": f"D_{name}", "reference": "0", "model": "threshold"}]))
        if fitted is None:
            control = {"status": "failed", "error": error}
            break
        fit, report = fitted
        control["converged"] &= bool(fit.get("converged"))
        ordinal = report["categorical"]["ordinal"][0]
        effect = ordinal["contrasts"][0]["effects"][0]
        control["estimates"][f"shift[ETA_CL,{name}]"] = estimate(effect["shift"])
        marginals.append(ordinal["level_probabilities"][1]["probability"]["estimate"])
    if control["status"] == "ok":
        p = np.array(marginals)
        none = np.prod(1 - p)
        one = sum(p[k] * np.prod(np.delete(1 - p, k)) for k in range(len(p)))
        control["impossible_mass"] = float(1.0 - none - one)
    outcome["controls"]["per_dummy"] = control
    return outcome


def ordinal_truth():
    sd = np.sqrt(OMEGA_ORDINAL[4, 4])
    bounds = [(-np.inf, TAU[0]), (TAU[0], TAU[1]), (TAU[1], np.inf)]
    p = [norm.cdf(b / sd) - norm.cdf(a / sd) for a, b in bounds]
    means = [sd * (norm.pdf(a / sd) - norm.pdf(b / sd)) / q for (a, b), q in zip(bounds, p)]
    slope = OMEGA_ORDINAL[0, 4] / OMEGA_ORDINAL[4, 4]
    return {"threshold[1]": TAU[0], "threshold[2]": TAU[1],
            "probability[mild]": p[0], "probability[moderate]": p[1], "probability[severe]": p[2],
            "contrast[ETA_CL,moderate]": slope * (means[1] - means[0]),
            "contrast[ETA_CL,severe]": slope * (means[2] - means[0])}


def ordinal_replicate(index):
    work = WORK / "ordinal" / f"r{index:03d}"
    outcome = {"replicate": index, "status": "ok", "estimates": {}}
    fitted, error = workflow(work, simulate_ordinal(index), request(
        [WEIGHT], [{"covariate": "SEV", "reference": "mild", "model": "threshold"}]))
    if fitted is None:
        return {**outcome, "status": "failed", "error": error}
    fit, report = fitted
    outcome["converged"] = bool(fit.get("converged"))
    ordinal = report["categorical"]["ordinal"][0]
    for t, value in enumerate(ordinal["thresholds"], start=1):
        outcome["estimates"][f"threshold[{t}]"] = estimate(value)
    for level in ordinal["level_probabilities"]:
        outcome["estimates"][f"probability[{level['level']}]"] = estimate(level["probability"])
    for contrast in ordinal["contrasts"]:
        effect = contrast["effects"][0]
        outcome["estimates"][f"contrast[ETA_CL,{contrast['level']}]"] = estimate(effect["shift"])
    return outcome


def summarize(outcomes, truth, estimates_of, verdict):
    ok = [o for o in outcomes if o.get("status") == "ok"]
    refused = [o for o in outcomes if o.get("status") == "refused_sparse"]
    outcomes = [o for o in outcomes if o.get("status") != "refused_sparse"]
    rows = {}
    for name, t in truth.items():
        values = [estimates_of(o).get(name) for o in ok]
        values = [v for v in values if v is not None]
        if not values:
            continue
        series = np.array([v["estimate"] for v in values])
        bias = float(series.mean() - t)
        entry = {"truth": float(t), "replicates": len(series), "mean": float(series.mean()),
                 "bias": bias, "relative_bias": bias / abs(t) if t != 0 else None,
                 "monte_carlo_se": float(series.std(ddof=1) / np.sqrt(len(series))) if len(series) > 1 else None,
                 "rmse": float(np.sqrt(((series - t) ** 2).mean()))}
        hits = [abs(v["estimate"] - t) <= 1.96 * v["se"] for v in values if v.get("se") is not None]
        if hits:
            entry["coverage"] = float(np.mean(hits))
        if verdict and not SMOKE:
            within = (entry["relative_bias"] is not None and abs(entry["relative_bias"]) <= TOLERANCES["location_relative_bias"]) \
                or (entry["monte_carlo_se"] is not None and abs(bias) <= 2 * entry["monte_carlo_se"])
            entry["verdict"] = {"bias": bool(within)}
            if "coverage" in entry:
                lo, hi = TOLERANCES["coverage"]
                entry["verdict"]["coverage"] = bool(lo <= entry["coverage"] <= hi)
        rows[name] = entry
    return {"replicates": len(outcomes), "refused_sparse": len(refused),
            "failed": len(outcomes) - len(ok),
            "unconverged": sum(1 for o in ok if not o.get("converged", True)),
            "failures": [o.get("error") for o in outcomes if o.get("status") != "ok"][:5],
            "estimands": rows}


def draw_control(outcomes):
    """How the simulated draws themselves sit against the truth: each level's proportion among
    all of a replicate's subjects (every category, none missing), its mean over the replicates and
    the coverage of its binomial Wald interval. A coverage short of nominal here is the draws', and
    an estimator that sees a fifth fewer categories cannot do better."""
    rows = {}
    for name, p in zip(LEVELS, PI):
        drawn = np.array([o["drawn"][name] for o in outcomes])
        se = np.sqrt(drawn * (1 - drawn) / SUBJECTS)
        rows[name] = {"truth": float(p), "mean": float(drawn.mean()),
                      "coverage": float(np.mean(np.abs(drawn - p) <= 1.96 * se)),
                      "replicates": int(len(drawn))}
    return rows


def main():
    if not MANTRA.exists():
        raise SystemExit(f"{MANTRA} is missing: cargo build --release -p mantra-cli")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        nominal = list(pool.map(nominal_replicate, range(REPLICATES)))
        ordinal = list(pool.map(ordinal_replicate, range(REPLICATES)))
    truth = nominal_truth()
    report = {
        "schema_version": "mantra.frem-categorical-recovery/v1alpha1",
        "mode": MODE,
        "subjects": SUBJECTS,
        "missing_fraction": MISSING,
        "tolerances": TOLERANCES,
        "nominal": {
            "levels": LEVELS, "probabilities": PI.tolist(), "shifts": SHIFT,
            "general_location": summarize(nominal, truth, lambda o: o["estimates"], True),
            "dummies": summarize([o["controls"].get("dummies", {"status": "failed"}) for o in nominal
                                  if o["status"] == "ok"], truth, lambda o: o["estimates"], False),
            "per_dummy": summarize([o["controls"].get("per_dummy", {"status": "failed"}) for o in nominal
                                    if o["status"] == "ok"], truth, lambda o: o["estimates"], False),
            "draw_control": draw_control(nominal),
            "impossible_mass": {
                key: [o["controls"][key]["impossible_mass"] for o in nominal
                      if o["status"] == "ok" and o["controls"].get(key, {}).get("status") == "ok"]
                for key in ("dummies", "per_dummy")},
        },
        "ordinal": {
            "levels": SEVERITY, "thresholds": TAU.tolist(),
            "threshold_model": summarize(ordinal, ordinal_truth(), lambda o: o["estimates"], True),
        },
    }
    if not SMOKE:
        evidence_provenance.stamp(report, ROOT)
    write_json(evidence_tier.report_path(REP, "recovery", MODE), report)
    plot(report)


def plot(report):
    style.use()
    names = [f"adjusted[ETA_CL,{n}|WT]" for n in LEVELS[1:]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    series = [("general location", report["nominal"]["general_location"], style.TEAL),
              ("Gaussian dummies", report["nominal"]["dummies"], style.ORANGE)]
    width = 0.35
    for offset, (label, summary, color) in enumerate(series):
        values = [summary["estimands"].get(n, {}).get("bias", np.nan) for n in names]
        errors = [1.96 * (summary["estimands"].get(n, {}).get("monte_carlo_se") or 0.0) for n in names]
        ax.bar(np.arange(len(names)) + (offset - 0.5) * width, values, width, yerr=errors, color=color, label=label)
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.set_xticks(range(len(names)), [f"{n} vs W" for n in LEVELS[1:]])
    ax.set_ylabel("bias of the CL contrast adjusted for weight")
    ax.set_title("Level contrasts on ETA_CL")
    ax.legend(fontsize=8)
    ax = axes[1]
    masses = report["nominal"]["impossible_mass"]
    labels = ["general location", "Gaussian dummies", "per-dummy thresholds"]
    values = [0.0, np.mean(masses["dummies"]) if masses["dummies"] else np.nan,
              np.mean(masses["per_dummy"]) if masses["per_dummy"] else np.nan]
    ax.bar(labels, values, color=[style.TEAL, style.ORANGE, style.ORANGE])
    ax.set_ylabel("probability of two levels at once")
    ax.set_title("Mass on impossible combinations")
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "recovery", "png", MODE), dpi=110)
    plt.close(fig)


main()
