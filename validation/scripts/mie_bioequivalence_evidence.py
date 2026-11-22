#!/usr/bin/env python3
"""Evidence of the MIE bioequivalence analysis and design evaluator (issue #237).

Runs the real `mantra` binary on the crossover analogue's fixtures
(`validation/mie_bioequivalence/fixtures`, written by `generate_mie_bioequivalence_fixtures.py`)
and checks what it reports against an independent NumPy reading of the same draws:

* the fit of the observed study and its geometric and SIR uncertainty;
* `mantra mie-be` under the typical-subject target and the population target with each occasion
  pairing, each draw's GMR replayed in closed form from the draw's natural values;
* the adversarial table: each plausible wrong implementation the issue lists, shown to differ
  from what MANTRA computes or to be refused by name;
* the design evaluator's smoke request on one and four threads, and resumed from a partial
  checkpoint;
* the per-study cost of the full calibration (fit, geometric uncertainty and analysis; SIR).

`--mode full` runs the same at the paper's sizes (1000 geometric draws, SIR's six iterations of 2000
candidates), by `just mie-be-calibration` on a clean tree. The repeated-study calibration is not
run here: each arm is its own recipe (`mie_bioequivalence_calibration.py`), and this page renders
what has run.

    python3 validation/scripts/mie_bioequivalence_evidence.py ROOT --mode smoke|full
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import generate_mie_bioequivalence_fixtures as fixtures  # noqa: E402

DOSE = fixtures.DOSE


def run(binary, *args, check=True):
    completed = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True)
    if check and completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(map(str, args))} failed:\n{completed.stderr}")
    return completed


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode())


# ---- the independent closed form -----------------------------------------------------------

def oral(cl, v, ka, f):
    """`(cmax over [0, 24], AUC 0-24, AUC 0-inf)` of one oral dose, written from the formulas."""
    k = cl / v
    scale = f * DOSE * ka / (v * (ka - k))
    tmax = min(math.log(ka / k) / (ka - k), 24.0)
    cmax = scale * (math.exp(-k * tmax) - math.exp(-ka * tmax))
    auc = scale * ((1 - math.exp(-k * 24.0)) / k - (1 - math.exp(-ka * 24.0)) / ka)
    return np.array([cmax, auc, f * DOSE / cl])


def typical_gmrs(draws, names, with_sequence=False):
    """Each draw's typical-subject test/reference ratio of every metric."""
    out = []
    for natural in draws:
        p = dict(zip(names, natural))
        seq = p["LF_SEQ"] if with_sequence else 0.0
        ka_seq = p["LKA_SEQ"] if with_sequence else 0.0
        test = oral(p["CL"], p["V"], p["KA"] * math.exp(p["LKA_TRT"] + ka_seq),
                    math.exp(p["LF_TRT"] + seq))
        reference = oral(p["CL"], p["V"], p["KA"] * math.exp(ka_seq), math.exp(seq))
        out.append(test / reference)
    return np.array(out)


def draws_of(report):
    """The natural values of every draw of an uncertainty report, in order."""
    return [draw["natural_values"] for draw in report["draws"]]


def names_of(report):
    return [descriptor["parameter"] for descriptor in report["parameters"]]


def max_relative(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def gmr_matrix(report):
    return np.array([[metric["gmr"] for metric in draw["metrics"]] for draw in report["draws"]])


def interval_check(report, gmrs):
    """MANTRA's interval endpoints against NumPy's type-7 quantiles of the oracle GMRs."""
    level = report["request"]["interval"]["confidence_level"]
    alpha = (1 - level) / 2
    rows = []
    for index, metric in enumerate(report["metrics"]):
        lower, upper = np.quantile(gmrs[:, index], [alpha, 1 - alpha], method="linear")
        rows.append({
            "metric": metric["metric"],
            "mantra": [metric["lower"], metric["upper"]],
            "oracle": [float(lower), float(upper)],
            "max_relative_difference": max_relative([metric["lower"], metric["upper"]],
                                                    [lower, upper]),
            "verdict": metric["verdict"],
        })
    return rows


def mie_be(binary, fx, request, fit, out, *extra):
    run(binary, "mie-be", fx / "analysis.model.json", fx / "study_n24_rich.events.json", request,
        "--fit", fit, "--scenario", fx / "scenario.events.json", "--output", out, *extra)
    return load(out)


def strip_threads(report):
    report = json.loads(json.dumps(report))
    report["streams"]["threads"] = None
    return report


def adversarial(binary, fx, scratch, fit, typical, populations, held, study):
    """Each wrong implementation of the issue's list against what MANTRA computes."""
    rows = []
    names = names_of(load(fit)["uncertainty"])
    natural = draws_of(load(fit)["uncertainty"])
    mantra = gmr_matrix(typical)

    def row(name, caught, detail):
        rows.append({"wrong_implementation": name, "caught": bool(caught), "detail": detail})

    # Independent test/reference occasion effects where the pairing is shared: under shared
    # pairing every subject's AUC-to-infinity ratio is exp(LF_TRT); independent ones scatter it.
    shared = populations["shared"]
    independent = populations["independent"]
    lf = np.array([dict(zip(names, value))["LF_TRT"] for value in natural])
    shared_auc = np.array([draw["metrics"][2]["gmr"] for draw in shared["draws"]])
    independent_auc = np.array([draw["metrics"][2]["gmr"] for draw in independent["draws"]])
    row("test/reference random effects drawn independently when the policy says paired",
        max_relative(shared_auc, np.exp(lf[: len(shared_auc)])) < 1e-9
        and max_relative(independent_auc, np.exp(lf[: len(independent_auc)])) > 1e-4,
        f"shared: AUC0-inf GMR = exp(LF_TRT) to {max_relative(shared_auc, np.exp(lf[:len(shared_auc)])):.1e};"
        f" independent: off by up to {max_relative(independent_auc, np.exp(lf[:len(independent_auc)])):.2e}")

    # Sequence and period effects left active in the counterfactual.
    with_sequence = typical_gmrs(natural, names, with_sequence=True)
    row("sequence/period effects left active in the neutral counterfactual",
        max_relative(mantra, typical_gmrs(natural, names)) < 1e-7
        and max_relative(mantra, with_sequence) > 1e-3,
        f"MANTRA matches the reference-level closed form to "
        f"{max_relative(mantra, typical_gmrs(natural, names)):.1e}; with LF_SEQ/LKA_SEQ active "
        f"it would be off by {max_relative(mantra, with_sequence):.2e}")

    # Ratio of means for the geometric mean of paired ratios.
    pairs = independent["draws"][0]["metrics"][0]["pairs"]
    test = np.array([p["test"] for p in pairs])
    reference = np.array([p["reference"] for p in pairs])
    paired = math.exp(np.mean(np.log(test) - np.log(reference)))
    ratio_of_means = float(np.mean(test) / np.mean(reference))
    gmr0 = independent["draws"][0]["metrics"][0]["gmr"]
    row("ratio of means substituted for the geometric mean of paired ratios",
        abs(gmr0 - paired) < 1e-9 * paired and abs(ratio_of_means - paired) > 1e-6 * paired,
        f"draw 0 Cmax: MANTRA {gmr0:.6f} = paired GMR {paired:.6f}; ratio of means "
        f"{ratio_of_means:.6f}")

    # Metric of the mean curve for the geometric mean of per-subject metrics: an independent
    # NumPy population of the first draw, with independent occasion effects on F under test and
    # reference (the independent pairing), so the subjects' ratios differ.
    p = dict(zip(names, natural[0]))
    rng = np.random.default_rng(237)
    etas = rng.normal(0, [math.sqrt(0.04), math.sqrt(0.01), math.sqrt(0.04), 0.1, 0.1],
                      size=(200, 5))
    times = np.linspace(0, 24, 4801)

    def curve(eta, trt):
        cl, v = p["CL"] * math.exp(eta[0]), p["V"] * math.exp(eta[1])
        ka = p["KA"] * math.exp(p["LKA_TRT"] * trt + eta[2])
        f = math.exp(p["LF_TRT"] * trt + eta[3 + trt])
        k = cl / v
        return f * DOSE * ka / (v * (ka - k)) * (np.exp(-k * times) - np.exp(-ka * times))

    mean_t = np.mean([curve(e, 1) for e in etas], axis=0)
    mean_r = np.mean([curve(e, 0) for e in etas], axis=0)
    of_mean_curve = mean_t.max() / mean_r.max()
    per_subject = math.exp(np.mean([math.log(curve(e, 1).max() / curve(e, 0).max()) for e in etas]))
    row("metric of the mean curve substituted for the GMR of per-subject metrics",
        abs(of_mean_curve - per_subject) > 1e-3 * per_subject,
        f"200 NumPy subjects at draw 0 with independent occasion effects on F (sd 0.1): Cmax of "
        f"the mean curves {of_mean_curve:.5f}, GMR of per-subject Cmax {per_subject:.5f} (what "
        "the kernel reduces, the ratio-of-means row)")

    # Inner subjects pooled across outer draws.
    pooled = np.concatenate([
        np.log([q["test"] for q in d["metrics"][0]["pairs"]])
        - np.log([q["reference"] for q in d["metrics"][0]["pairs"]])
        for d in independent["draws"]])
    pooled_interval = np.exp(np.quantile(pooled, [0.05, 0.95]))
    mantra_interval = [independent["metrics"][0]["lower"], independent["metrics"][0]["upper"]]
    row("inner subjects pooled across outer parameter draws",
        pooled_interval[1] - pooled_interval[0] > 2 * (mantra_interval[1] - mantra_interval[0]),
        f"Cmax interval of the per-draw GMRs [{mantra_interval[0]:.4f}, {mantra_interval[1]:.4f}];"
        f" of pooled subject ratios [{pooled_interval[0]:.4f}, {pooled_interval[1]:.4f}]")

    # Failed draws dropped from the denominator: a report whose draw failed keeps it.
    unqualified_fit = load(fit)
    broken = json.loads(json.dumps(unqualified_fit["uncertainty"]))
    broken["draws"][1]["status"] = "failed"
    broken["draws"][1]["coordinates"] = None
    broken["draws"][1]["error"] = "a draw the provider could not evaluate"
    broken_path = scratch / "failed-draw.json"
    write(broken_path, broken)
    failed = mie_be(binary, fx, fx / "typical.mie-request.json", fit, scratch / "failed.json",
                    "--parameter-uncertainty-report", broken_path)
    row("failed fits/draws/metrics dropped from denominators",
        failed["denominators"]["draws_requested"] == len(broken["draws"])
        and failed["denominators"]["draws_without_plan"] == 1
        and failed["decision"]["verdict"] == "indeterminate",
        f"{failed['denominators']['draws_without_plan']} of "
        f"{failed['denominators']['draws_requested']} draws without a plan stays in the "
        f"denominator; the decision is {failed['decision']['verdict']}")

    # A finite horizon labelled AUC to infinity.
    auc_24 = mantra[:, 1]
    auc_inf = mantra[:, 2]
    typical_tail = [m for m in typical["draws"][0]["metrics"]]
    row("a finite horizon mislabelled AUC0-inf",
        max_relative(auc_inf, np.exp(lf)) < 1e-7 and max_relative(auc_24, auc_inf) > 1e-6,
        f"AUC0-inf GMR = exp(LF_TRT) to {max_relative(auc_inf, np.exp(lf)):.1e} (the certified "
        f"tail); the window's AUC0-24 GMR differs by up to {max_relative(auc_24, auc_inf):.1e}")
    del typical_tail

    # The observed sample maximum mislabelled model Cmax.
    observed = {}
    for record in study["records"]:
        if record["kind"] == "observation":
            period = 0 if record["time"] < fixtures.WASHOUT else 1
            key = (record["subject"], period)
            observed[key] = max(observed.get(key, 0.0), record["value"])
    sample_max = float(np.mean(list(observed.values())))
    fitted = load(fit)
    p = {q["id"]: q["value"] for q in fitted["model"]["parameters"]}
    model_cmax = oral(p["CL"], p["V"], p["KA"], 1.0)[0]
    row("observed sample maximum mislabelled model Cmax",
        abs(sample_max - model_cmax) > 1e-3 * model_cmax
        and typical["request"]["metrics"][0]["trajectory"]["kind"] == "continuous_prediction",
        f"mean observed sample maximum {sample_max:.5f} mg/L; typical model Cmax of the "
        f"reference at the fitted point {model_cmax:.5f} mg/L; the request refuses a sampled "
        "trajectory")

    # A typical-subject result labelled population.
    row("a typical-subject result labelled population",
        typical["estimand"]["target"] == "typical"
        and shared["estimand"]["target"] == "population"
        and typical["estimand"]["virtual_subjects"] == 1,
        f"typical report: target `{typical['estimand']['target']}`, one virtual subject; "
        f"population report: target `{shared['estimand']['target']}`, "
        f"{shared['estimand']['virtual_subjects']} virtual subjects")

    # Unqualified uncertainty accepted without the opt-in.
    unqualified = json.loads(json.dumps(unqualified_fit["uncertainty"]))
    unqualified["qualification"]["qualified"] = False
    unqualified_path = scratch / "unqualified.json"
    write(unqualified_path, unqualified)
    refused = run(binary, "mie-be", fx / "analysis.model.json", fx / "study_n24_rich.events.json",
                  fx / "typical.mie-request.json", "--fit", fit, "--scenario",
                  fx / "scenario.events.json", "--parameter-uncertainty-report", unqualified_path,
                  check=False)
    row("unqualified uncertainty accepted without opt-in",
        refused.returncode != 0 and "unqualified" in refused.stderr,
        refused.stderr.strip().splitlines()[-1] if refused.stderr.strip() else "no message")

    # Treatment effects applied to an undeclared disposition parameter.
    narrow = load(fx / "typical.mie-request.json")
    narrow["effects"]["absorption_parameters"] = ["F_i"]
    narrow_path = scratch / "narrow.json"
    write(narrow_path, narrow)
    refused = run(binary, "mie-be", fx / "analysis.model.json", fx / "study_n24_rich.events.json",
                  narrow_path, "--fit", fit, "--scenario", fx / "scenario.events.json",
                  check=False)
    row("treatment effects applied to undeclared parameters",
        refused.returncode != 0 and "reaches `Ka_i`" in refused.stderr,
        refused.stderr.strip().splitlines()[-1] if refused.stderr.strip() else "no message")

    # Changed results across thread counts.
    one = mie_be(binary, fx, fx / "population_shared.mie-request.json", fit,
                 scratch / "threads1.json", "--threads", 1)
    four = mie_be(binary, fx, fx / "population_shared.mie-request.json", fit,
                  scratch / "threads4.json", "--threads", 4)
    row("changed results across thread counts",
        strip_threads(one) == strip_threads(four),
        "the population report on one and four threads is identical (the recorded thread count "
        "aside)")

    # An overall pass when a required primary metric fails.
    tight = load(fx / "typical.mie-request.json")
    cmax_lower = typical["metrics"][0]["lower"]
    auc_lower = min(typical["metrics"][1]["lower"], typical["metrics"][2]["lower"])
    tight["limits"]["lower"] = 0.5 * (cmax_lower + auc_lower) if cmax_lower < auc_lower else cmax_lower
    tight["monte_carlo"]["resolution"] = "report_only"
    tight_path = scratch / "tight.json"
    write(tight_path, tight)
    split = mie_be(binary, fx, tight_path, fit, scratch / "tight-report.json")
    verdicts = [metric["verdict"] for metric in split["metrics"]]
    row("an overall BE pass when a required primary metric fails",
        "fail" in verdicts and "pass" in verdicts and split["decision"]["verdict"] == "fail",
        f"with the lower limit at {tight['limits']['lower']:.5f} the metrics are {verdicts}; "
        f"the decision is {split['decision']['verdict']}")
    del held
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    smoke = args.mode == "smoke"
    binary = root / "target/release/mantra"
    fixtures.main(root)
    fx = root / "validation/mie_bioequivalence/fixtures"
    reports = root / "validation/mie_bioequivalence/reports"
    started = time.time()
    study = {"schema_version": "mantra.mie-bioequivalence-evidence/v1", "mode": args.mode}
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        held = fx / "independent_iiv.held-request.json"
        draws = 200 if smoke else 1000
        fit = scratch / "fit.json"
        t0 = time.time()
        run(binary, "fit", fx / "analysis.model.json", fx / "study_n24_rich.events.json",
            "--held-request", held, "--uncertainty-draws", draws, "--output", fit)
        fit_seconds = time.time() - t0
        fitted = load(fit)
        uncertainty = fitted["uncertainty"]
        study["fit"] = {
            "latent_structure": fitted["latent_structure"],
            "converged": fitted["converged"],
            "objective": fitted["objective"],
            "estimates": {p["id"]: p["value"] for p in fitted["model"]["parameters"]},
            "uncertainty_qualified": uncertainty["qualification"]["qualified"],
            "draws": len(uncertainty["draws"]),
        }

        # SIR: the paper's schedule in full, a short one in the smoke tier.
        stages = ([{"candidates": 400, "resamples": 200}] * 2 if smoke
                  else [{"candidates": 2000, "resamples": 1000}] * 6)
        sir_request = scratch / "sir.json"
        write(sir_request, {"schema_version": "mantra.sir-request/v1alpha1",
                            "proposal_source": "expected_product_geometry", "schedule": stages})
        sir_report = scratch / "sir-report.json"
        t0 = time.time()
        run(binary, "sir", fx / "analysis.model.json", fx / "study_n24_rich.events.json",
            "--fit-result", fit, "--request", sir_request, "--output", sir_report)
        sir_seconds = time.time() - t0
        sir = load(sir_report)

        analyses = {}
        t0 = time.time()
        analyses["typical_geometric"] = mie_be(binary, fx, fx / "typical.mie-request.json", fit,
                                               scratch / "typical.json")
        mie_seconds = time.time() - t0
        # The smoke tier's short SIR schedule may not qualify; its analysis then takes the
        # recorded opt-in, which the report carries.
        sir_mie = fx / "typical.mie-request.json"
        if not sir["uncertainty"]["qualification"]["qualified"]:
            opted = load(sir_mie)
            opted["allow_unqualified_uncertainty"] = True
            sir_mie = scratch / "typical-sir.request.json"
            write(sir_mie, opted)
        analyses["typical_sir"] = mie_be(binary, fx, sir_mie, fit, scratch / "typical-sir.json",
                                         "--sir-report", sir_report)
        populations = {}
        for pairing in ("zero", "shared", "independent"):
            request = load(fx / f"population_{pairing}.mie-request.json")
            request["report_subject_metrics"] = pairing == "independent"
            if smoke:
                request["target"]["virtual_subjects"] = 20
            path = scratch / f"population-{pairing}.request.json"
            write(path, request)
            populations[pairing] = mie_be(binary, fx, path, fit, scratch / f"pop-{pairing}.json")
            analyses[f"population_{pairing}_geometric"] = populations[pairing]

        # The oracle replay of every typical draw.
        oracle = {}
        for label, source in (("geometric", uncertainty), ("sir", sir["uncertainty"])):
            report = analyses[f"typical_{label}"]
            gmrs = typical_gmrs(draws_of(source), names_of(source))
            oracle[label] = {
                "draws": len(gmrs),
                "max_relative_gmr_difference": max_relative(gmr_matrix(report), gmrs),
                "intervals": interval_check(report, gmrs),
            }
        study["oracle"] = oracle
        study["analyses"] = {
            label: {
                "provider": report["uncertainty"]["provider"],
                "target": report["estimand"]["target"],
                "virtual_subjects": report["estimand"]["virtual_subjects"],
                "iov_pairing": report["estimand"].get("iov_pairing"),
                "decision": report["decision"]["verdict"],
                "metrics": [{k: m.get(k) for k in ("metric", "lower", "median", "upper",
                                                    "verdict", "draws_successful")}
                            | {"lower_monte_carlo": m["lower_monte_carlo"],
                               "upper_monte_carlo": m["upper_monte_carlo"]}
                            for m in report["metrics"]],
                "denominators": report["denominators"],
            }
            for label, report in analyses.items()
        }
        study["sir"] = {
            "qualified": sir["uncertainty"]["qualification"]["qualified"],
            "candidate_counts": sir["candidate_counts"],
            "stages": stages,
        }
        study["draw_gmrs"] = {
            label: gmr_matrix(analyses[f"typical_{label}"]).tolist()
            for label in ("geometric", "sir")
        }
        study["adversarial"] = adversarial(binary, fx, scratch, fit, analyses["typical_geometric"],
                                           populations, held,
                                           load(fx / "study_n24_rich.events.json"))

        # The design evaluator: thread invariance and resume.
        design = fx / "design_smoke.request.json"
        outputs = {}
        t0 = time.time()
        for threads in (1, 4):
            out = scratch / f"design-{threads}.json"
            run(binary, "design-mie-be", fx / "analysis.model.json", design, "--threads", threads,
                "--output", out)
            outputs[threads] = load(out)
        design_seconds = (time.time() - t0) / 2
        checkpoint = scratch / "checkpoint.ndjson"
        run(binary, "design-mie-be", fx / "analysis.model.json", design, "--checkpoint", checkpoint,
            "--output", scratch / "design-checkpointed.json")
        lines = checkpoint.read_text().splitlines()
        checkpoint.write_bytes(("\n".join(lines[: len(lines) // 2]) + "\n").encode())
        run(binary, "design-mie-be", fx / "analysis.model.json", design, "--checkpoint", checkpoint,
            "--output", scratch / "design-resumed.json")
        resumed = load(scratch / "design-resumed.json")
        design_report = outputs[1]
        studies = len(design_report["outcomes"])
        study["design"] = {
            "outcomes": studies,
            "thread_invariant": outputs[1] == outputs[4],
            "resumed_equals_fresh": resumed == outputs[1],
            "checkpoint_lines_kept": len(lines) // 2,
            "characteristics": [
                {k: c[k] for k in ("arm", "candidate", "truth", "role", "studies",
                                   "status_counts", "be_passes", "be_rate", "be_interval")}
                for c in design_report["characteristics"]],
            "assessments": [{k: a[k] for k in ("arm", "candidate", "verdict", "reasons")}
                            for a in design_report["assessments"]],
            "selections": design_report["selections"],
            "identifiability": design_report["identifiability"],
        }
        write(reports / evidence_tier.report_path("", "design_report", args.mode).name,
              design_report)
        if not smoke:
            # Strong scaling of the kernel: the population analysis (1000 draws x 50 virtual
            # subjects x 2 formulations) per thread count, the report bitwise the same throughout.
            scaling = []
            reference = None
            for threads in (1, 2, 4, 8, None):
                extra = ("--threads", threads) if threads else ()
                t0 = time.time()
                report = mie_be(binary, fx, fx / "population_shared.mie-request.json", fit,
                                scratch / f"scaling-{threads}.json", *extra)
                seconds = time.time() - t0
                stripped = strip_threads(report)
                reference = reference or stripped
                scaling.append({"threads": threads or "all", "seconds": round(seconds, 2),
                                "identical": stripped == reference})
            study["kernel_scaling"] = scaling
        study["cost"] = {
            "seconds_fit_and_geometric_uncertainty": round(fit_seconds, 3),
            "seconds_mie_typical": round(mie_seconds, 3),
            "seconds_sir": round(sir_seconds, 3),
            "seconds_design_smoke": round(design_seconds, 3),
            "design_smoke_studies": studies // max(1, len(design_report["request"]["arms"])),
        }
    study["seconds"] = round(time.time() - started, 1)
    evidence_provenance.stamp(study, root)
    out = evidence_tier.report_path(reports, "study", args.mode)
    write(out, study)
    print(f"wrote {out} in {study['seconds']} s")


if __name__ == "__main__":
    main()
