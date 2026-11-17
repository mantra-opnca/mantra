"""The causal exposure-response study (issue #281): MANTRA's g-formula against interventional truth.

For each scenario of Braniff (2026) (dose-mediated and PK-mediated confounding), a reference
population is simulated by the independent data-generating process (`causal_er_dgp.py`) under the
natural course and every constant exposure level. Each replicate samples a trial, fits the popPK
model with `mantra fit`, runs `mantra causal-er` on it (two grids: the unit grid and a two-unit
grid, the discretization sensitivity), and runs on the same imputed exposures the independent
g-formula (`causal_er_oracle.py`), the paper's eight naive comparators and two wrong
implementations. Truth is each sampled trial's own interventional risk (SI E).

Extra fixtures: no time-varying confounding, a positivity stress ladder, sparse PK, missing
biomarker values with administrative censoring, and a replicate that fails and stays in its
denominator. Writes `validation/causal_er/reports/study[_smoke].json`.

    uv run python3 validation/scripts/causal_er_evidence.py . --mode smoke|full
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import causal_er_dgp as dgp  # noqa: E402
import causal_er_models as models  # noqa: E402
import causal_er_oracle as oracle  # noqa: E402
import causal_er_requests as requests  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

LEVELS = list(dgp.EXPOSURE_LEVELS)
EVALUATION = dgp.EVALUATION_LEVELS
TIERS = {
    "smoke": {"reference": 4000, "replicates": 3, "subjects": 100, "extra_replicates": 1,
              "ladder": (0.0, 4.0, 8.0, 12.0), "workers": 4, "draws": 10},
    "full": {"reference": 25000, "replicates": 250, "subjects": 200, "extra_replicates": 20,
             "ladder": (0.0, 4.0, 8.0, 12.0), "workers": 4, "draws": 10},
}
SEED = 281


def grids():
    return [
        {"id": "unit", "boundaries": [float(i) for i in range(dgp.N_INTERVALS + 1)]},
        {"id": "two_unit", "boundaries": [float(i) for i in range(0, dgp.N_INTERVALS + 1, 2)]},
    ]


def run_mantra(binary, scenario, trial_doc, request, workdir, threads=2):
    """`mantra fit` then `mantra causal-er`; the report, or the stage that failed and why."""
    workdir = Path(workdir)
    model = workdir / "model.json"
    events = workdir / "events.json"
    fit = workdir / "fit.json"
    req = workdir / "request.json"
    out = workdir / "report.json"
    model.write_bytes(json.dumps(models.model_package(scenario)).encode())
    events.write_bytes(json.dumps(trial_doc).encode())
    req.write_bytes(json.dumps(request).encode())
    for stage, argv in (
        ("pop_pk_fit", [binary, "fit", str(model), str(events), "--threads", str(threads),
                        "--output", str(fit)]),
        ("causal_er", [binary, "causal-er", str(model), str(events), str(req), "--fit", str(fit),
                       "--threads", str(threads), "--output", str(out)]),
    ):
        done = subprocess.run(argv, capture_output=True, text=True)
        if done.returncode != 0:
            lines = done.stderr.strip().splitlines()
            return None, {"stage": stage, "reason": lines[-1] if lines else "no message"}
    return json.loads(out.read_text()), None


def horizon(curve):
    return {c["level"]: c["acerc"] for c in curve}


def replicate(binary, scenario, reference, n, index, draws, request_kwargs=None, writer=None,
              param_seed=0):
    rng = np.random.default_rng([SEED, param_seed, index])
    trial = dgp.sample_trial(reference, n, rng)
    truth = {level: float(v[-1]) for level, v in dgp.truth(trial).items()}
    truth_curve = {level: list(map(float, v)) for level, v in dgp.truth(trial).items()}
    doc = writer(trial, rng) if writer else dgp.events_document(trial)
    kwargs = {"draws": draws, "grids": grids(), "seed": 1000 + index}
    kwargs.update(request_kwargs or {})
    request = requests.request(scenario, **kwargs)
    request["outputs"] = {"person_interval_rows": True}
    with tempfile.TemporaryDirectory(prefix="causal_er_") as workdir:
        report, failure = run_mantra(binary, scenario, doc, request, workdir)
    out = {"index": index, "truth": truth, "truth_curve": truth_curve, "failure": failure}
    if report is None:
        return out
    primary = report["grids"][0]
    out["mantra"] = horizon(primary["curve"])
    out["mantra_curve"] = {c["level"]: c["cumulative_risk"] for c in primary["curve"]}
    out["mantra_mc_se"] = {c["level"]: c["mc_standard_error"] for c in primary["curve"]}
    out["mantra_contrast"] = primary["contrasts"][0]
    out["grid_shift"] = report["grid_sensitivity"][0]["acerc_shift"] if report["grid_sensitivity"] else []
    out["positivity"] = {p["level"]: p["verdict"] for p in primary["positivity"]}
    out["positivity_intervals"] = {
        p["level"]: [i["verdict"] for i in p["intervals"]] for p in primary["positivity"]
    }
    out["table"] = {k: v for k, v in primary["table"].items() if k != "excluded_rows"}
    out["excluded_rows"] = primary["table"]["excluded_rows"]
    out["nuisance"] = {
        f["role"]: dict(zip(f["parameters"], f["estimates"])) for f in primary["nuisance_fits"]
    }
    t = oracle.table(primary["rows"])
    e_true = {}
    for j, sid in enumerate(dgp.subject_ids(trial.b0.size)):
        for i in range(dgp.N_INTERVALS):
            e_true[(sid, i + 1)] = float(trial.exposure[0][j, i])
    errors = [r["exposure"] / e_true[(r["subject"], r["interval"])] - 1.0
              for r in primary["rows"] if r["exposure"] is not None]
    out["exposure_relative_error"] = {
        "mean": float(np.mean(errors)), "rms": float(np.sqrt(np.mean(np.square(errors)))),
    }
    orng = np.random.default_rng([SEED, param_seed, index, 1])
    try:
        g = oracle.gformula(t, LEVELS, dgp.N_INTERVALS, draws, orng)
        out["oracle"] = dict(zip(LEVELS, (c[-1] for c in g["curves"])))
        out["oracle_transition"] = list(map(float, g["transition"]))
        gn = oracle.gformula(t, LEVELS, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, param_seed, index, 1]), transition="gnls")
        out["oracle_gnls"] = dict(zip(LEVELS, (c[-1] for c in gn["curves"])))
        frozen = oracle.gformula(t, LEVELS, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, param_seed, index, 1]), frozen=True)
        out["mutant_frozen_mediator"] = dict(zip(LEVELS, (c[-1] for c in frozen["curves"])))
        current = oracle.gformula(t, LEVELS, dgp.N_INTERVALS, draws, np.random.default_rng([SEED, param_seed, index, 1]), exposure="current")
        out["mutant_current_exposure"] = dict(zip(LEVELS, (c[-1] for c in current["curves"])))
        out["comparators"] = {k: dict(zip(LEVELS, v)) for k, v in oracle.comparators(t, LEVELS, dgp.N_INTERVALS).items()}
    except Exception as error:  # noqa: BLE001 - an oracle failure is recorded, never hidden
        out["oracle_failure"] = repr(error)
    return out


def run_set(binary, scenario, reference, tier, count, label, param_seed=0, **kwargs):
    with ThreadPoolExecutor(max_workers=tier["workers"]) as pool:
        futures = [
            pool.submit(replicate, binary, scenario, reference, tier["subjects"], i, tier["draws"],
                        param_seed=param_seed, **kwargs)
            for i in range(count)
        ]
        results = [f.result() for f in futures]
    print(f"{scenario}/{label}: {sum(r['failure'] is None for r in results)}/{count} replicates", flush=True)
    return results


def characteristics(reference):
    """Per assigned dose and interval: mean and 2.5/97.5% of the natural course's concentration at
    the interval start, exposure, biomarker and clearance among subjects still at risk, the fraction
    at risk and the interruption rate (the paper's Figures 2 and 4)."""
    n_obs = dgp.followed(reference)
    out = {}
    for dose in sorted(set(reference.dose.tolist())):
        arm = reference.dose == dose
        series = {}
        for name, values in (
            ("concentration", reference.concentration_true[:, :, 0]),
            ("exposure", reference.exposure[0]),
            ("biomarker", reference.biomarker[0]),
            ("clearance", reference.clearance[0]),
        ):
            rows = []
            for i in range(dgp.N_INTERVALS):
                at_risk = arm & (n_obs > i)
                v = values[at_risk, i]
                rows.append([float(np.mean(v)), float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))])
            series[name] = rows
        series["at_risk"] = [float(np.mean(n_obs[arm] > i)) for i in range(dgp.N_INTERVALS)]
        series["interruption"] = [
            float(np.mean(reference.interrupted[0][arm & (n_obs > i), i])) for i in range(dgp.N_INTERVALS)
        ]
        out[str(dose)] = series
    return out


def positivity_boxes(reference):
    """Per interval and baseline-biomarker tertile, the five-number summary of the natural course's
    exposure among subjects still at risk (the paper's Figures S1 and S2)."""
    n_obs = dgp.followed(reference)
    out = []
    for i in range(dgp.N_INTERVALS):
        at_risk = n_obs > i
        b = reference.biomarker[0][at_risk, i]
        e = reference.exposure[0][at_risk, i]
        cuts = np.quantile(b, [1 / 3, 2 / 3])
        tertile = np.digitize(b, cuts)
        out.append([
            [float(q) for q in np.quantile(e[tertile == k], [0.025, 0.25, 0.5, 0.75, 0.975])]
            for k in range(3)
        ])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    tier = TIERS[args.mode]
    binary = str(root / "target/release/mantra")
    started = time.time()
    study = {"schema": "mantra.causal-er-study/v1", "mode": args.mode, "tier": tier,
             "levels": LEVELS, "evaluation_levels": list(EVALUATION), "scenarios": {}}
    for k, scenario in enumerate(("dose", "pk")):
        reference = dgp.simulate(scenario, tier["reference"], np.random.default_rng([SEED, k]))
        study["scenarios"][scenario] = {
            "reference_truth": {level: list(map(float, v)) for level, v in dgp.truth(reference).items()},
            "characteristics": characteristics(reference),
            "positivity_boxes": positivity_boxes(reference),
            "replicates": run_set(binary, scenario, reference, tier, tier["replicates"], "main", param_seed=k),
        }
    extras = {}
    r = tier["extra_replicates"]
    # No time-varying confounding: the biomarker neither drives interruptions nor the hazard.
    param = dict(dgp.SCENARIOS["dose"], gamma_b=0.0, alpha_b=0.0)
    reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 10]), param=param)
    extras["no_confounding"] = run_set(binary, "dose", reference, tier, r, "no_confounding", param_seed=10)
    # Positivity stress: stronger biomarker-driven interruption.
    ladder = []
    for j, gamma in enumerate(tier["ladder"]):
        param = dict(dgp.SCENARIOS["dose"], gamma_b=gamma)
        reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 20 + j]), param=param)
        ladder.append({"gamma_b": gamma, "replicates": run_set(binary, "dose", reference, tier, r, f"gamma_b={gamma}", param_seed=20 + j)})
    extras["positivity_ladder"] = ladder
    # Sparse PK: one concentration per interval, 20% error.
    param = dict(dgp.SCENARIOS["dose"], c_sd=0.2)
    reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 30]), param=param)
    extras["sparse_pk"] = run_set(
        binary, "dose", reference, tier, r, "sparse_pk", param_seed=30,
        writer=lambda trial, rng: dgp.events_document(trial, observations=(1,)),
    )
    # Missing biomarker values (10% of intervals after the first) and administrative censoring of
    # 20% of subjects at a uniformly drawn interval.
    reference = dgp.simulate("dose", tier["reference"], np.random.default_rng([SEED, 40]))

    def missing_and_censored(trial, rng):
        n = trial.b0.size
        missing = rng.random((n, dgp.N_INTERVALS)) < 0.1
        follow = np.where(rng.random(n) < 0.2, rng.integers(2, dgp.N_INTERVALS, n), dgp.N_INTERVALS)
        return dgp.events_document(trial, missing_biomarker=missing, follow=follow)

    extras["missing_and_censored"] = run_set(
        binary, "dose", reference, tier, r, "missing_and_censored", param_seed=40,
        writer=missing_and_censored,
    )
    # A replicate whose events are all written as 0: its hazard cannot be fit, and it stays in the
    # denominator with the stage it failed in.
    extras["failed_replicate"] = run_set(
        binary, "dose", reference, tier, 1, "failed_replicate", param_seed=50,
        writer=lambda trial, rng: dgp.events_document(trial, events=False),
    )
    study["extras"] = extras
    study["seconds"] = round(time.time() - started, 1)
    out = evidence_tier.report_path(root / "validation/causal_er/reports", "study", args.mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    evidence_provenance.stamp(study, root)
    out.write_bytes((json.dumps(study, indent=1, default=float) + "\n").encode())
    print(f"wrote {out} in {study['seconds']} s")


if __name__ == "__main__":
    main()
