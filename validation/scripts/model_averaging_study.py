#!/usr/bin/env python3
"""Issue #322: what model averaging does to a dose choice and to a bioequivalence decision, over
repeated simulated studies.

- `dose`: a placebo-controlled study of a direct effect of an intravenous bolus. Three candidate
  shapes (linear, Emax, steep sigmoid) are fitted to each study; the truth is one of them. The same
  studies are averaged again with the true shape left out. The target is the time-averaged effect
  over 0-12 h above placebo of the typical subject, and the smallest listed dose that reaches a
  threshold.
- `bioequivalence`: a 2x2 crossover analysed by three candidates, the true one among them, with the
  true ratio at the upper limit (type I error) and well inside (power).

The data are simulated here in NumPy from closed forms, never by MANTRA, and every truth is a
closed form or a quadrature of one. A study that gives no answer is counted against the procedure.

    model_averaging_study.py ROOT --mode smoke|full [--binary PATH] [--output DIR] [--check | --render]
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import generate_mie_bioequivalence_fixtures as crossover  # noqa: E402

LAYER = "validation/model_averaging"
RECIPE = "on-demand model-averaging"
SEED = 322
SETTINGS = {
    "smoke": {"dose_studies": 2, "be_studies": 2, "draws": 100, "bootstrap": 5, "workers": 3, "threads": 4},
    "full": {"dose_studies": 100, "be_studies": 100, "draws": 500, "bootstrap": 50, "workers": 6, "threads": 2},
}

# ---- The dose arm: C(t) = dose / V exp(-k t), effect = E0 + shape(C).
V, K, HORIZON = 20.0, 0.2, 12.0
TRUE = {"E0": 10.0, "EMAX": 20.0, "EC50": 1.5, "SD": 4.0}
OMEGA = {"E0": 0.04, "SIZE": 0.09}  # variances of the log of the baseline and of the effect's size
START = {"E0": 8.0, "SLOPE": 3.0, "EMAX": 15.0, "EC50": 2.5, "SD": 2.0}
HILL = 3.0
DOSED = [0.0, 10.0, 30.0, 100.0]
SCENARIOS = [10.0, 15.0, 22.0, 32.0, 47.0, 68.0, 100.0]
THRESHOLD = 5.0
SCHEDULES = {"rich": (12, [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]), "sparse": (8, [1.0, 4.0, 10.0])}
SHAPES = ["linear", "emax", "sigmoid"]


def shape(kind, c, p):
    if kind == "linear":
        return p * c
    power = 1.0 if kind == "emax" else HILL
    return TRUE["EMAX"] * c**power / (p**power + c**power)


def true_effect(kind, dose):
    """The typical subject's time-averaged effect above placebo, by Gauss-Legendre quadrature."""
    x, w = np.polynomial.legendre.leggauss(60)
    t = 0.5 * HORIZON * (x + 1.0)
    return float(0.5 * w @ shape(kind, dose / V * np.exp(-K * t), TRUE["EC50"]))


def smallest_dose(effects):
    """The first listed dose that reaches the threshold; None where none does."""
    return next((d for d, e in zip(SCENARIOS, effects) if e >= THRESHOLD), None)


def dose_study(kind, schedule, seed):
    per_arm, times = SCHEDULES[schedule]
    rng = np.random.default_rng([SEED, 1, SHAPES.index(kind), list(SCHEDULES).index(schedule), seed])
    records = []

    def push(subject, **record):
        records.append({"subject": subject, "order": None, "source_row": len(records), **record})

    subject_number = 0
    for dose in DOSED:
        for _ in range(per_arm):
            subject = f"s{subject_number:03d}"
            subject_number += 1
            e0 = TRUE["E0"] * math.exp(rng.normal(0.0, math.sqrt(OMEGA["E0"])))
            size = math.exp(rng.normal(0.0, math.sqrt(OMEGA["SIZE"])))
            push(subject, time=0.0, kind="covariate_value", covariate="ARM", value=dose)
            records[-1]["order"] = 0
            if dose > 0.0:
                push(subject, time=0.0, kind="dose", administration="iv", amount=dose)
                records[-1]["order"] = 1
            for t in times:
                effect = e0 + size * shape(kind, dose / V * math.exp(-K * t), TRUE["EC50"])
                push(subject, time=t, kind="observation", value=effect + rng.normal(0.0, TRUE["SD"]))
    return dose_events(records)


def dose_events(records):
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "1"},
            "covariates": [{"id": "ARM", "value": {"type": "numeric", "unit": "mg", "lower": 0.0,
                                                  "upper": 1000.0},
                            "missingness": {"policy": "forbidden"}}],
            "records": records}


def dose_model(binary, path, kind):
    def edit(*arguments):
        run([binary, "model", arguments[0], path, *arguments[1:]])

    edit("new", "--id", f"dose-{kind}", "--force")
    def scaled(name, unit, effect, variance):
        edit("add-structural", name, START[name], "--unit", unit, "--individual", f"{name}_i", "--effect", effect,
             "--variance", variance, "--mapping", "exponential", "--block", "IIV")

    scaled("E0", "1", "ETA_E0", OMEGA["E0"])
    c = f"(A1 / {V})"
    if kind == "linear":
        scaled("SLOPE", "L/mg", "ETA_SIZE", OMEGA["SIZE"])
        effect = f"SLOPE_i * {c}"
    else:
        scaled("EMAX", "1", "ETA_SIZE", OMEGA["SIZE"])
        edit("add-parameter", "EC50", START["EC50"], "--unit", "mg/L")
        # The ratio is raised, so that no concentration in its own unit is.
        ratio = f"({c} / EC50)" + (f" ^ {HILL}" if kind == "sigmoid" else "")
        effect = f"EMAX_i * {ratio} / (1.0 + {ratio})"
    edit("add-component", "generic_ode", "PKPD", "--state", "A1", "--derivative", f"A1=-{K} * A1",
         "--dosing", "direct:A1")
    edit("add-output", "EFFECT", "--expression", f"E0_i + {effect}", "--unit", "1")
    edit("add-endpoint", "EFF", "--component", "PKPD", "--prediction", "output=EFFECT", "--unit", "1",
         "--likelihood", "additive_normal", "--new-residual", f"sigma_add=SD={START['SD']}:1",
         "--require", "compiles")


def dose_target():
    return {
        "kind": "derived_metric", "endpoint": "EFF", "unit": "1",
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": HORIZON},
                       "event_side": "after"},
        "metric": {"id": "effect", "kind": "time_weighted_average"},
        "template": {"path": "template.events.json"},
        "scenarios": [{"id": "placebo", "value": 0.0, "dose": 0.0},
                      *({"id": f"{d:g} mg", "value": d, "dose": d} for d in SCENARIOS)],
        "population": {"kind": "typical"},
        "contrast": {"kind": "difference", "reference": "placebo"},
        "statistic": {"kind": "mean"},
    }


# ---- The bioequivalence arm: the crossover of `validation/mie_bioequivalence`.
BE_CANDIDATES = ["true_structure", "power_residual", "no_absorption_variability"]
BE_TRUTHS = {"at_limit": 1.25, "inside": 1.05}
BE_PER_SEQUENCE = 12


def be_model(kind):
    package = crossover.model("low", {})
    model = package["scientific_model"]
    model["id"] = f"crossover-{kind.replace('_', '-')}"
    iiv = model["random_effects"][0]
    if kind == "no_absorption_variability":
        iiv["effects"] = ["ETA_CL", "ETA_V"]
        iiv["covariance"] = [row[:2] for row in iiv["covariance"][:2]]
        terms = model["individual_parameters"][2]["expression"]["args"][1]["arg"]["args"]
        terms.remove({"op": "random_effect", "id": "ETA_KA"})
    elif kind == "power_residual":
        model["parameters"].append({"id": "POWER", "value": 0.8, "unit": {"symbol": "1"}, "domain": "positive",
                                    "role": "residual"})
        model["endpoints"][0]["likelihood"] = {"kind": "power_normal", "sigma_prop": "SIGMA_PROP", "power": "POWER"}
    return package


def held_cells(package):
    effects = package["scientific_model"]["random_effects"][0]["effects"]
    return {"schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "covariance_cell", "block": "IIV", "effects": [a, b]}
                     for i, a in enumerate(effects) for b in effects[i + 1:]]}


# ---- Running.
def run(arguments):
    result = subprocess.run([str(a) for a in arguments], capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(str(a) for a in arguments[1:3])}: {result.stderr.strip()[-400:]}")
    return result.stdout


def write(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1) + "\n").encode())


def request(candidates, weights, target, uncertainty, refits, decision, strata):
    def candidate(name):
        entry = {"id": name, "model": {"path": f"{name}.model.json"}, "refit": refits.get(name, {})}
        if weights == "aic_relative":
            entry["fit"] = {"path": f"{name}.fit.json"}
        return entry

    method = {"method": weights}
    if weights == "bootstrap_selection":
        method.update(replicates=refits["replicates"], criterion="aic", failed_fit="select_among_converged",
                      strata=strata)
    out = {
        "schema_version": "mantra.model-averaging-request/v1alpha1",
        "candidates": [candidate(name) for name in candidates],
        "weights": method, "target": target, "parameter_uncertainty": uncertainty,
        # Bootstrap selection says what a failed refit does by its own `failed_fit`.
        "failures": {"max_failed_draw_fraction": 0.1,
                     **({"failed_candidate": "exploratory_survivors"} if weights == "aic_relative" else {})},
        "seed": SEED,
        "prespecification": {"declared": True, "statement": "the candidates, target, weights and rule were "
                             "fixed in this script before any study was simulated"},
    }
    if decision:
        out["decision"] = decision
    return out


def pin(value, folder):
    """Every file a request names, held to its digest."""
    if isinstance(value, dict):
        if set(value) == {"path"}:
            value["sha256"] = hashlib.sha256((folder / value["path"]).read_bytes()).hexdigest()
        for part in value.values():
            pin(part, folder)
    elif isinstance(value, list):
        for part in value:
            pin(part, folder)


def average(binary, folder, stem, body, threads):
    """One averaging report, or the reason there is none."""
    pin(body, folder)
    write(folder / f"{stem}.request.json", body)
    try:
        text = run([binary, "average-models", folder / "study.events.json", folder / f"{stem}.request.json",
                    "--threads", threads])
        return json.loads(text), None
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        return None, str(error)[-300:]


def outputs_of(entry):
    return [{k: o[k] for k in ("mean", "median", "lower", "upper")} for o in entry["outputs"]]


def answers(report, reason, prefix):
    """The procedures one report holds, by name: outputs, or why there are none."""
    names = [prefix] if prefix == "bootstrap" else ["winner", "equal", "aic"]
    if report is None or report.get("combined") is None:
        why = reason or "; ".join(f"{c['id']}: {'; '.join(c.get('ineligible_because', []))}"
                                  for c in report["candidates"] if c.get("ineligible_because"))
        return {name: {"outputs": None, "failure": why or report["status"]} for name in names}
    combined = {"outputs": outputs_of(report["combined"]), "weights": report["combined"]["weights"],
                "status": report["status"],
                "decision": (report.get("decision") or {}).get("verdict")}
    if prefix == "bootstrap":
        return {"bootstrap": combined}
    # One usable model has no alternative weights: every rule is that model.
    rules = {"winner_only": report["combined"], "equal": report["combined"],
             **{s["rule"]: s for s in report.get("sensitivity", [])}}
    return {"aic": combined,
            **{name: {"outputs": outputs_of(rules[rule]), "weights": rules[rule]["weights"]}
               for name, rule in (("winner", "winner_only"), ("equal", "equal"))}}


def fit_all(binary, folder, candidates, settings):
    """Every candidate's fit; returns how each ended."""
    ends = {}
    for name in candidates:
        try:
            run([binary, "fit", folder / f"{name}.model.json", folder / "study.events.json",
                 "--uncertainty-draws", settings["draws"], "--threads", settings["threads"],
                 "--output", folder / f"{name}.fit.json",
                 "--held-request", folder / f"{name}.held.json"])
            ends[name] = None
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            ends[name] = str(error)[-300:]
    return ends


def one_study(binary, models, arm, truth, design, index, settings):
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="mantra-averaging-") as folder:
        folder = Path(folder)
        for source in models.iterdir():
            (folder / source.name).write_bytes(source.read_bytes())
        uncertainty = {"kind": "recorded", "allow_unqualified": True}
        if arm == "dose":
            candidates, decision = SHAPES, None
            write(folder / "study.events.json", dose_study(truth, design, index))
            target, strata, sets = dose_target(), ["ARM"], {"included": SHAPES,
                                                           "left_out": [s for s in SHAPES if s != truth]}
        else:
            candidates, decision = BE_CANDIDATES, None
            seed = [SEED, 2, list(BE_TRUTHS).index(truth), index]
            data = crossover.simulate(BE_PER_SEQUENCE, crossover.RICH, "low", BE_TRUTHS[truth], seed)
            write(folder / "study.events.json",
                  crossover.events(crossover.study_records(BE_PER_SEQUENCE, crossover.RICH, data)))
            target = {"kind": "mie_bioequivalence", "request": {"path": "mie.request.json"},
                      "template": {"path": "scenario.events.json"}}
            strata, sets = ["SEQ"], {"included": BE_CANDIDATES}
        fits = fit_all(binary, folder, candidates, settings)
        refits = {"replicates": settings["bootstrap"]}
        for name in candidates:
            refits[name] = {"held": json.loads((folder / f"{name}.held.json").read_text())}
        found = {}
        for label, members in sets.items():
            usable = [m for m in members if fits[m] is None]
            procedures = {}
            for prefix, weights in (("aic", "aic_relative"), ("bootstrap", "bootstrap_selection")):
                if prefix == "aic" and len(usable) < 2:
                    report, reason = None, "fewer than two fits"
                else:
                    chosen = usable if prefix == "aic" else members
                    body = request(chosen, weights, target,
                                   uncertainty if prefix == "aic" else {"kind": "none"}, refits, decision, strata)
                    report, reason = average(binary, folder, f"{label}.{prefix}", body, settings["threads"])
                procedures.update(answers(report, reason, prefix))
                if prefix == "aic" and report is not None:
                    procedures["candidates"] = {
                        c["id"]: {"outputs": outputs_of(c) if c.get("outputs") else None, "weight": c.get("weight"),
                                  "ineligible": c.get("ineligible_because")} for c in report["candidates"]}
            found[label] = procedures
    return {"arm": arm, "truth": truth, "design": design, "study": index, "fit_failures": fits,
            "sets": found, "seconds": time.time() - started}


# ---- Scoring.
PROCEDURES = ["truth_known", "winner", "equal", "aic", "bootstrap"]


def procedure(study, label, name):
    entry = study["sets"][label]
    if name != "truth_known":
        return entry[name]
    return entry.get("candidates", {}).get(
        study["truth"] if study["arm"] == "dose" else BE_CANDIDATES[0], {"outputs": None})


def proportion(k, n):
    """A share with its Wilson 95% interval."""
    if n == 0:
        return {"count": k, "of": n, "share": None}
    z, p = 1.959963984540054, k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return {"count": k, "of": n, "share": p, "low": (centre - half) / (1 + z * z / n),
            "high": (centre + half) / (1 + z * z / n)}


def score_dose(studies, truth, label, name):
    exact = [true_effect(truth, d) for d in SCENARIOS]
    best = smallest_dose(exact)
    planned, answered, right, errors, covered, low_doses = len(studies), 0, 0, [], 0, 0
    for study in studies:
        outputs = procedure(study, label, name)["outputs"]
        if outputs is None:
            continue
        answered += 1
        outputs = outputs[1:]  # the first scenario is placebo itself
        means = [o["mean"] for o in outputs]
        errors.append([m - e for m, e in zip(means, exact)])
        covered += sum(o["lower"] <= e <= o["upper"] for o, e in zip(outputs, exact))
        chosen = smallest_dose(means)
        right += chosen == best
        low_doses += chosen is not None and chosen < best
    errors = np.array(errors)
    return {"planned": planned, "answered": answered,
            "right_dose": proportion(right, planned), "too_low": proportion(low_doses, planned),
            "rmse": float(np.sqrt(np.mean(errors**2))) if answered else None,
            "bias": np.mean(errors, axis=0).tolist() if answered else None,
            "coverage": covered / (answered * len(SCENARIOS)) if answered else None}


def score_be(studies, name):
    accepted = answered = 0
    for study in studies:
        outputs = procedure(study, "included", name)["outputs"]
        if outputs is None:
            continue
        answered += 1
        accepted += all(o["lower"] > 0.8 and o["upper"] < 1.25 for o in outputs)
    return {"planned": len(studies), "answered": answered, "accepted": proportion(accepted, len(studies))}


def score(studies):
    out = {"dose": [], "bioequivalence": []}
    for truth in ("emax", "sigmoid"):
        for design in SCHEDULES:
            part = [s for s in studies if (s["arm"], s["truth"], s["design"]) == ("dose", truth, design)]
            for label in ("included", "left_out") if part else ():
                out["dose"].append({
                    "truth": truth, "design": design, "set": label,
                    "exact": [true_effect(truth, d) for d in SCENARIOS],
                    "smallest_dose": smallest_dose([true_effect(truth, d) for d in SCENARIOS]),
                    "procedures": {n: score_dose(part, truth, label, n) for n in PROCEDURES
                                   if not (label == "left_out" and n == "truth_known")}})
    for truth, ratio in BE_TRUTHS.items():
        part = [s for s in studies if s["arm"] == "bioequivalence" and s["truth"] == truth]
        if part:
            out["bioequivalence"].append({"truth": truth, "ratio": ratio,
                                          "procedures": {n: score_be(part, n) for n in PROCEDURES}})
    return out


# ---- Page and figure.
NAMES = {"truth_known": "true shape alone", "winner": "lowest AIC", "equal": "equal weights",
         "aic": "AIC weights", "bootstrap": "bootstrap selection"}


def share(p):
    return "–" if p["share"] is None else f"{100 * p['share']:.0f}% ({100 * p['low']:.0f}–{100 * p['high']:.0f})"


def render(report):
    s, smoke = report["settings"], report["mode"] == "smoke"
    figure = evidence_tier.asset_name("dose-and-equivalence", "png", report["mode"])
    lines = ["# Model averaging over repeated studies (issue #322)", ""]
    if smoke:
        lines += [evidence_tier.smoke_notice(RECIPE)]
    lines += [
        "<!-- Rendered by validation/scripts/model_averaging_study.py from its report. Do not edit by hand. -->", "",
        "`mantra average-models` ([docs/model-averaging.md](../../docs/model-averaging.md)) on data simulated in "
        "NumPy. Each study is fitted by every candidate. Its answers are the lowest-AIC fit alone, equal weights, "
        f"AIC weights ({s['draws']} parameter draws a model) and bootstrap selection by AIC ({s['bootstrap']} "
        "refitted samples). *True shape alone* is what the analyst would get who knew it. Shares are over every "
        "planned study, so one with no answer counts against its procedure; brackets are 95% Wilson intervals.", ""]
    if smoke:
        lines += ["**Smoke run.** It shows that every arm runs. Its numbers are not evidence.", ""]
    lines += [f"![Dose choice and bioequivalence decisions by procedure](assets/{figure})", "", "## Dose choice", "",
              f"{s['dose_studies']} studies a row, {len(DOSED)} arms. The rich design has "
              f"{SCHEDULES['rich'][0]} subjects an arm and {len(SCHEDULES['rich'][1])} samples each, the sparse one "
              f"{SCHEDULES['sparse'][0]} and {len(SCHEDULES['sparse'][1])}. The candidates are linear, Emax and "
              f"sigmoid (exponent {HILL:g}). The target is the smallest of {len(SCENARIOS)} doses whose effect above "
              f"placebo, averaged over {HORIZON:g} h, is {THRESHOLD:g} or more. RMSE and coverage (of the 90% "
              "intervals) are over those doses in the studies a procedure answered.", "",
              "| truth | design | true shape | procedure | answered | right dose | dose too low | RMSE | coverage |",
              "|---|---|---|---|---|---|---|---|---|"]
    for row in report["scores"]["dose"]:
        for name, p in row["procedures"].items():
            number = lambda x, f: "–" if x is None else format(x, f)
            lines.append(f"| {row['truth']} | {row['design']} | {'in the set' if row['set'] == 'included' else 'left out'} "
                         f"| {NAMES[name]} | {p['answered']}/{p['planned']} | {share(p['right_dose'])} | "
                         f"{share(p['too_low'])} | {number(p['rmse'], '.2f')} | {number(p['coverage'], '.0%')} |")
    lines += ["", "## Bioequivalence", "",
              f"{s['be_studies']} crossover studies a row of {2 * BE_PER_SEQUENCE} subjects. The candidates are the "
              "true structure, the same with a residual SD that is an estimated power of the prediction, and one "
              "without variability on absorption. All three metrics must lie inside 0.80–1.25 by the 90% interval of "
              "the geometric mean ratio. At a true ratio of 1.25 an acceptance is a type I error (nominal 5%).", "",
              "| true ratio | procedure | answered | accepted |", "|---|---|---|---|"]
    for row in report["scores"]["bioequivalence"]:
        for name, p in row["procedures"].items():
            lines.append(f"| {row['ratio']:g} | {NAMES[name].replace('shape', 'structure')} | "
                         f"{p['answered']}/{p['planned']} | {share(p['accepted'])} |")
    failures = report["failures"]
    lines += ["", "## Failures", "",
              f"Fits that ended in an error: {failures['fits']} of {failures['fits_planned']}. Fits that gave a result "
              f"the averaging would not use: {failures['ineligible']}. AIC averages renormalized over the survivors: "
              f"{failures['survivors']}.", "",
              "The procedures do not turn away the same fits. The first four need a converged fit with no variance at "
              "its boundary and no other finding; bootstrap selection chooses among the refits that converged. It "
              "therefore answers more of the sparse studies, and part of its lead there is that count.", "",
              "These are two simulated settings. They say nothing of a dose-response or a crossover unlike them, and "
              "no agreement with NONMEM or PsN is claimed.", "", f"Run it with `just {RECIPE}`.", ""]
    return "\n".join(lines)


def draw(report, path):
    import dashboard_style
    import matplotlib.pyplot as plt
    dashboard_style.use()
    rows = report["scores"]["dose"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]}, layout="constrained")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    def bar(axis, x, p, i, label):
        if p["share"] is not None:
            # At a share of 0 or 1 the interval's end is the share itself, up to rounding on either side.
            lengths = [[100 * max(p["share"] - p["low"], 0.0)], [100 * max(p["high"] - p["share"], 0.0)]]
            axis.errorbar(x, 100 * p["share"], yerr=lengths,
                          fmt="o", color=colors[i], ms=6, lw=1.6, label=label)

    for k, row in enumerate(rows):
        for i, name in enumerate(PROCEDURES):
            if name in row["procedures"]:
                bar(axes[0], k + 0.14 * (i - 2), row["procedures"][name]["right_dose"], i, NAMES[name] if k == 0 else None)
    axes[0].set_xticks(range(len(rows)), [f"{r['truth']}\n{r['design']}\n"
                                         f"{'in the set' if r['set'] == 'included' else 'left out'}" for r in rows],
                       fontsize=8)
    axes[0].set_ylabel("Studies choosing the right dose (%)")
    axes[0].set_ylim(-3, 103)
    be = report["scores"]["bioequivalence"]
    for k, row in enumerate(be):
        for i, name in enumerate(PROCEDURES):
            bar(axes[1], k + 0.14 * (i - 2), row["procedures"][name]["accepted"], i, None)
    axes[1].axhline(5.0, color="0.7", lw=1.0, ls="--")
    axes[1].annotate("5%", (1.45, 5.0), color="0.8", fontsize=8, va="bottom", ha="right")
    axes[1].set_xticks(range(len(be)), [f"true ratio {r['ratio']:g}" for r in be], fontsize=8)
    axes[1].set_ylabel("Studies declared bioequivalent (%)")
    axes[1].set_ylim(-3, 103)
    fig.legend(loc="outside lower center", ncols=5, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_page(report, folder, page, mode):
    draw(report, evidence_tier.asset_path(folder / "assets", "dose-and-equivalence", "png", mode))
    page.write_bytes(evidence_tier._stamped(render(report), mode).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=evidence_tier.MODES, default="full")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="the page is what the report renders")
    parser.add_argument("--render", action="store_true", help="draw the page and figure from the report there is")
    options = parser.parse_args()
    folder = (options.output or options.root / LAYER).resolve()
    mode = options.mode
    page, path = evidence_tier.readme_path(folder, mode), evidence_tier.report_path(folder / "reports", "studies", mode)
    if options.check:
        if page.read_text() != evidence_tier._stamped(render(json.loads(path.read_text())), mode):
            sys.exit(f"{page} is not what its report renders")
        return
    if options.render:
        write_page(json.loads(path.read_text()), folder, page, mode)
        return
    binary = (options.binary or options.root / "target/release/mantra").resolve()
    settings = SETTINGS[mode]
    with tempfile.TemporaryDirectory(prefix="mantra-averaging-models-") as models:
        dose, be = Path(models) / "dose", Path(models) / "be"
        dose.mkdir()
        be.mkdir()
        for kind in SHAPES:
            dose_model(binary, dose / f"{kind}.model.json", kind)
            write(dose / f"{kind}.held.json", held_cells(json.loads((dose / f"{kind}.model.json").read_text())))
        write(dose / "template.events.json", dose_events([
            {"subject": "typical", "time": 0.0, "order": 0, "source_row": 0, "kind": "covariate_value",
             "covariate": "ARM", "value": 0.0},
            {"subject": "typical", "time": 0.0, "order": 1, "source_row": 1, "kind": "dose",
             "administration": "iv", "amount": 1.0}]))
        for kind in BE_CANDIDATES:
            package = be_model(kind)
            write(be / f"{kind}.model.json", package)
            write(be / f"{kind}.held.json", held_cells(package))
        write(be / "mie.request.json", crossover.mie_request({"kind": "typical"}))
        write(be / "scenario.events.json", crossover.scenario())
        # Interleaved, so that an interrupted or a slow run shows every arm early.
        tasks = [(kind, truth, design, i)
                 for i in range(max(settings["dose_studies"], settings["be_studies"]))
                 for kind, truth, design, n in (
                     *(("dose", t, d, settings["dose_studies"]) for t in ("emax", "sigmoid") for d in SCHEDULES),
                     *(("bioequivalence", t, "crossover", settings["be_studies"]) for t in BE_TRUTHS)) if i < n]
        studies = []
        with ThreadPoolExecutor(settings["workers"]) as pool:
            for study in pool.map(lambda t: one_study(binary, dose if t[0] == "dose" else be, *t, settings), tasks):
                studies.append(study)
                print(f"{len(studies)}/{len(tasks)} {study['arm']} {study['truth']} {study['design']} "
                      f"{study['seconds']:.0f} s", flush=True)
    candidates = [c for s in studies for c in s["sets"]["included"].get("candidates", {}).values()]
    report = {
        "schema_version": "mantra.validation.model-averaging-studies/v1", "mode": mode, "settings": settings,
        "seed": SEED, "scenarios": SCENARIOS, "threshold": THRESHOLD, "scores": score(studies),
        "failures": {"fits": sum(f is not None for s in studies for f in s["fit_failures"].values()),
                     "fits_planned": sum(len(s["fit_failures"]) for s in studies),
                     "ineligible": sum(bool(c["ineligible"]) for c in candidates),
                     "survivors": sum(p["aic"].get("status") == "exploratory_survivors"
                                      for s in studies for p in s["sets"].values())},
        "studies": studies, **evidence_provenance.provenance(options.root)}
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, report)
    write_page(report, folder, page, mode)


if __name__ == "__main__":
    main()
