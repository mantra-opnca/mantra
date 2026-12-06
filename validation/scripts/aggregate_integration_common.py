"""Issue #207: what the aggregate-integration study's scripts share.

The generator and the reference integrals are numpy alone and share nothing with MANTRA: the
Emax regression in closed form, individuals drawn one by one, and tensor Gauss-Hermite rules of
high order for the reference moments.
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANTRA = Path(os.environ.get("MANTRA_BIN", ROOT / "target" / "release" / "mantra"))
LAYER = ROOT / "validation" / "aggregate_integration"
FIXTURES = LAYER / "fixtures"
EMAX_MODEL = FIXTURES / "emax.model.json"
OBJECTIVE = "AggregateMomentGaussianNestedQuadrature"

DESCRIPTION_SCHEMA = "mantra.population-description/v1alpha1"
REQUEST_SCHEMA = "mantra.aggregation-request/v1alpha1"

# The fixture's values: the truth every simulated trial is drawn at unless a cell says otherwise.
TRUTH = {"E0": 10.0, "EMAX": 30.0, "ED50": 20.0, "THETA_WT": 0.75, "SIGMA": 5.0,
         "var_emax": 0.09, "var_ed50": 0.16, "var_arm": 0.01, "var_study": 0.04}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, indent=1):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=indent, sort_keys=True) + "\n")


def digest(value):
    """sha256 of a JSON value with its keys sorted."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def frozen_digest(protocol):
    return digest({k: v for k, v in protocol.items() if k != "frozen_digest"})


def run(argv, threads=None):
    """Runs the `mantra` binary; the completed process and the seconds it took."""
    argv = [str(a) for a in argv]
    if threads is not None:
        argv += ["--threads", str(threads)]
    started = time.perf_counter()
    result = subprocess.run([str(MANTRA), *argv], capture_output=True, text=True)
    return result, time.perf_counter() - started


def last_words(result):
    lines = [line for line in result.stderr.strip().splitlines() if line.strip()]
    return lines[-1][:400] if lines else f"exit {result.returncode}"


def model_at(path, truth, start=None):
    """The Emax package with its values at `truth` (or `start`, for a fit's starting point)."""
    package = read_json(EMAX_MODEL)
    values = dict(truth)
    values.update(start or {})
    science = package["scientific_model"]
    for parameter in science["parameters"]:
        parameter["value"] = values[parameter["id"]]
    for block, key in (("IIV", None), ("BETWEEN_ARM", "var_arm"), ("BETWEEN_STUDY", "var_study")):
        entry = next(b for b in science["random_effects"] if b["id"] == block)
        if key is None:
            entry["covariance"] = [[values["var_emax"], 0.0], [0.0, values["var_ed50"]]]
        else:
            entry["covariance"] = [[values[key]]]
    write_json(path, package)
    return path


def effect(truth, dose, wt, eta_emax, eta_ed50, shared):
    """The individual's mean response: the model, in closed form."""
    ed50 = truth["ED50"] * (wt / 70.0) ** truth["THETA_WT"] * np.exp(eta_ed50)
    return truth["E0"] * np.exp(shared) + truth["EMAX"] * np.exp(eta_emax) * dose / (ed50 + dose)


def simulate_trials(rng, truth, design):
    """Individuals of every arm of every study, one row each.

    `design["studies"]` is a list of `{"doses": [...], "n": int, "wt_mean": m, "wt_sd": s}` with
    the weight law on the log scale; `design.get("wt_shape")` is `lognormal` (the declared law) or
    `bimodal` (two lognormal halves with the same log mean and variance: a law the description
    then misdeclares).
    """
    rows = []
    for s, study in enumerate(design["studies"]):
        k_study = rng.normal(0.0, np.sqrt(truth["var_study"]))
        for a, dose in enumerate(study["doses"]):
            k_arm = rng.normal(0.0, np.sqrt(truth["var_arm"]))
            n = study["n"]
            if design.get("wt_shape", "lognormal") == "bimodal":
                side = np.where(rng.random(n) < 0.5, -1.0, 1.0)
                spread = 0.3 * study["wt_sd"]
                offset = np.sqrt(max(study["wt_sd"] ** 2 - spread ** 2, 0.0))
                log_wt = study["wt_mean"] + side * offset + rng.normal(0.0, spread, n)
            else:
                log_wt = rng.normal(study["wt_mean"], study["wt_sd"], n)
            wt = np.exp(log_wt)
            eta = rng.normal(0.0, 1.0, (n, 2)) * np.sqrt([truth["var_emax"], truth["var_ed50"]])
            mean = effect(truth, dose, wt, eta[:, 0], eta[:, 1], k_study + k_arm)
            y = mean + rng.normal(0.0, truth["SIGMA"], n)
            for i in range(n):
                rows.append({"study": f"S{s}", "arm": f"S{s}A{a}", "dose": float(dose),
                             "wt": float(wt[i]), "y": float(y[i]), "id": f"S{s}A{a}I{i}"})
    return rows


def _head(subject, study, arm, dose, wt):
    return [
        {"subject": subject, "time": 0.0, "kind": "covariate_value", "covariate": "STUDY", "value": study},
        {"subject": subject, "time": 0.0, "kind": "covariate_value", "covariate": "ARM", "value": arm},
        {"subject": subject, "time": 0.0, "kind": "covariate_value", "covariate": "DOSE", "value": dose},
        {"subject": subject, "time": 0.0, "kind": "covariate_value", "covariate": "WT", "value": wt},
        {"subject": subject, "time": 0.0, "kind": "dose", "administration": "iv", "amount": 1.0, "order": 0},
    ]


def events(rows, individual_studies):
    """The event document: studies in `individual_studies` keep their individuals' records, every
    other study's arms report a mean and a sample size. Returns it with each summarized arm's
    `(study, n, mean, sd of log weight)`."""
    records = []
    arms = {}
    for row in rows:
        if row["study"] in individual_studies:
            records += _head(row["id"], row["study"], row["arm"], row["dose"], row["wt"])
            records.append({"subject": row["id"], "time": 0.0, "kind": "observation",
                            "value": row["y"], "order": 1})
        else:
            arms.setdefault(row["arm"], []).append(row)
    summaries = {}
    for arm, members in arms.items():
        first = members[0]
        log_wt = np.log([m["wt"] for m in members])
        summaries[arm] = {"study": first["study"], "n": len(members), "dose": first["dose"],
                          "log_wt_mean": float(log_wt.mean()),
                          "log_wt_sd": float(log_wt.std(ddof=1))}
        # An arm's own weight record is its reported typical value (a model that reads a
        # covariate needs one from every subject); the arm's law replaces it.
        records += _head(arm, first["study"], arm, first["dose"],
                         float(np.exp(log_wt.mean())))
        records.append({"subject": arm, "time": 0.0, "kind": "aggregate_observation",
                        "value": float(np.mean([m["y"] for m in members])), "order": 1,
                        "statistics": {"n": float(len(members))}})
    for index, record in enumerate(records):
        record["source_row"] = index
        record.setdefault("order", None)
    studies = sorted({row["study"] for row in rows})
    arm_labels = sorted({row["arm"] for row in rows})
    document = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "STUDY", "value": {"type": "categorical", "levels": studies},
             "missingness": {"policy": "forbidden"}},
            {"id": "ARM", "value": {"type": "categorical", "levels": arm_labels},
             "missingness": {"policy": "forbidden"}},
            {"id": "DOSE", "value": {"type": "numeric", "unit": "mg", "lower": 0.0},
             "missingness": {"policy": "forbidden"}},
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0},
             "missingness": {"policy": "forbidden"}},
        ],
        "summary_statistics": [{"id": "n", "value": {"type": "numeric", "unit": "1", "lower": 1.0},
                                "missingness": {"policy": "forbidden"}}],
        "records": records,
    }
    return document, summaries


def description(summaries, law="reported", design=None):
    """Each summarized arm's weight law: `reported` reads the arm's own reported log mean and SD
    (an estimated law), `true` the design's (a known one)."""
    arms = []
    for arm, summary in summaries.items():
        if law == "true":
            study = design["studies"][int(summary["study"][1:])]
            mean, sd, provenance = study["wt_mean"], study["wt_sd"], {"kind": "known"}
        else:
            mean, sd = summary["log_wt_mean"], summary["log_wt_sd"]
            provenance = {"kind": "estimated", "from": "the arm's reported log-weight mean and SD"}
        arms.append({
            "subject": arm,
            "law": {"kind": "multivariate_normal", "covariates": [{"id": "WT", "scale": "log"}],
                    "mean": [mean], "covariance": [[sd * sd]]},
            "provenance": provenance,
            "sampling": "random_population",
        })
    return {"schema_version": DESCRIPTION_SCHEMA, "arms": arms}


def request(method, shared_order=None, individual_order=None, seed=207, audit=None,
            estimated_law="plug_in"):
    value = {"schema_version": REQUEST_SCHEMA, "method": method, "sample_size": "n", "seed": seed,
             "estimated_law": estimated_law}
    if shared_order is not None:
        value["shared_rule"] = {"kind": "centred", "order": shared_order}
    if individual_order is not None:
        value["individual_rule"] = {"order": individual_order}
    if audit is not None:
        value["audit"] = audit
    return value


def reference_moments(truth, dose, wt_mean, wt_sd, order=80):
    """`E[m]` and `E[v] + Var[m]` of one individual of an arm at shared effects zero, by a tensor
    Gauss-Hermite rule of `order` nodes over the log weight and the two subject effects."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(order)
    weights = weights / weights.sum()
    u, a, b = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    w = weights[:, None, None] * weights[None, :, None] * weights[None, None, :]
    m = effect(truth, dose, np.exp(wt_mean + wt_sd * u), np.sqrt(truth["var_emax"]) * a,
               np.sqrt(truth["var_ed50"]) * b, 0.0)
    mean = float((w * m).sum())
    return mean, float((w * m * m).sum() - mean * mean + truth["SIGMA"] ** 2)
