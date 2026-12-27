#!/usr/bin/env python3
"""Issue #227, the realistic example on published data: propofol (Eleveld et al.), as Wahlquist,
Sundell and Soltesz republished it with their symbolic regression networks (MIT licence,
`github.com/wahlquisty/learning-pharmacometric-covariate-structures` at a pinned commit). The
files are fetched, their sha256 recorded, and never committed.

One slot at a time: the clearance effect `EFF_i` of a three-compartment intravenous model,
`CL_i = CL * EFF_i * exp(ETA_CL)`, on body weight and age, in a keyed subset of the subjects. The
teacher is a restricted cubic spline of each covariate on the log chart, cross-fitted over subject
folds. The proposals are refitted beside the teacher, the null, an allometric form, and the
functional form the paper's Eq. 10 implies for clearance (`k10 V1`, its coefficients as starts,
the scale absorbed into `CL`), every entry under `LaplaceContinuous` with held-out scores over the
same folds.

This is not a reproduction of the paper: its model is deterministic (no random effect), maps
covariates to rate constants and the central volume, and is scored by the median absolute log
error; here one slot is learned, refitted with random effects on a subset, and scored by the held
out Laplace term. Nothing here gates the study's decision; the report says what was found.

    sindy_effect_propofol.py ROOT --mode smoke|full
"""
import argparse
import contextlib
import csv
import hashlib
import io
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402
from sindy_effect_common import (  # noqa: E402
    LAYER, REFIT_REQUEST_SCHEMA, ROOT, RULES, SAMPLE_REQUEST_SCHEMA, class_support, count_fit,
    count_refit, fit_counts, library_input,
    numeric_input, proposal_request, read_json, run, standard_terms, term, write_json)

REPOSITORY = "wahlquisty/learning-pharmacometric-covariate-structures"
COMMIT = "939d30699fa6157c14c601712882c51106b82a24"
DATA = "symbreg/data/dataframe.csv"
SHA256 = "66cbdbfede733c1115c44e3d31c491ce2f4b232991f9e3f10dc7061d821c320a"
CACHE = ROOT / "target" / "sindy_effect_propofol"
WT_REF, AGE_REF = 70.0, 35.0
SETTINGS = {
    "smoke": {"subjects": 60, "folds": 2, "resamples": 10, "threads": 8, "iterations": 150},
    "full": {"subjects": 1033, "folds": 3, "resamples": 30, "threads": 8, "iterations": 600},
}

AGE_TERMS = [term("log"), term("linear", chart="identity"), term("sqrt"),
             term("saturating", kappa=0.05), term("saturating", kappa=1.0)]
# Half-maturation at about 3 months, 1 year and 3 years of postnatal age (kappa is in units of
# the reference age). The data carry postnatal age alone.
MATURATION_KAPPAS = [0.007, 0.03, 0.09]
LIBRARIES = {
    "standard": [library_input("WT", WT_REF, 20.0, standard_terms([0.1, 1.0])),
                 library_input("AGE", AGE_REF, 20.0, AGE_TERMS)],
    "maturation": [library_input("WT", WT_REF, 20.0, standard_terms([0.1, 1.0])),
                   library_input("AGE", AGE_REF, 20.0, AGE_TERMS + [
                       term("log_saturating", kappa=k) for k in MATURATION_KAPPAS])],
}
# Each arm: its library and what the refit does with a saturating term's kappa. The comparators
# are refitted once, with the first arm.
ARMS = [("standard", "standard", "held"), ("maturation", "maturation", "held"),
        ("maturation_estimated", "maturation", "estimated")]
# Age bands (years, upper bound exclusive) over which the held-out terms are also averaged.
AGE_BANDS = [("under 2 y", 0.0, 2.0), ("2 to 11 y", 2.0, 12.0), ("12 to 17 y", 12.0, 18.0),
             ("18 to 64 y", 18.0, 65.0), ("65 y and over", 65.0, float("inf"))]
# Low quantiles first, so the teacher's curve is read where the children are.
DESIGN_QUANTILES = [0.005, 0.02] + list(np.linspace(0.05, 0.95, 9))

# Forms over the clearance slot: expression, starts (id, value, domain).
WT, AGE = "(covariate(WT) / 160)", "(covariate(AGE) / 88)"
_A1, _C = 0.00441 / 0.00342, [0.0596 / -0.0557, 18.7 / -0.0557, -13.7 / -0.0557, -3.5 / -0.0557]
_W, _A = WT_REF / 160.0, AGE_REF / 88.0
# The paper form's value at the reference weight and age with its published coefficients: the
# slot is written relative to it, so it starts at 1 there and `CL` keeps its meaning.
PAPER_AT_REFERENCE = (_A1 * _W + 1) * abs(_C[0] * _A + _C[1] * _W + _C[2] * _W * _W + _C[3] * _A * _W + 1)
FORMS = {
    "allometric": ("(covariate(WT) / 70) ^ B_WT", [("B_WT", 0.75, "real")]),
    # Eq. 10a times Eq. 10h, `CL = k10 V1`, each divided by its constant so the scale is `CL`'s.
    # The conventional paediatric form: an allometric power times a maturation in postnatal age
    # with its half-maturation age estimated, one at the reference age.
    "allometric_maturation": (
        "(covariate(WT) / 70) ^ B_WT * (covariate(AGE) / 35) * (K_MAT + 1) / (K_MAT + covariate(AGE) / 35)",
        [("B_WT", 0.75, "real"), ("K_MAT", 0.03, "positive")]),
    "paper_eq10_form": (
        f"(A1 * {WT} + 1) * abs(C1 * {AGE} + C2 * {WT} + C3 * {WT} * {WT} + C4 * {AGE} * {WT} + 1)"
        f" / {PAPER_AT_REFERENCE!r}",
        [("A1", 0.00441 / 0.00342, "real"), ("C1", 0.0596 / -0.0557, "real"),
         ("C2", 18.7 / -0.0557, "real"), ("C3", -13.7 / -0.0557, "real"),
         ("C4", -3.5 / -0.0557, "real")]),
}


def fetch():
    """The data file, from the pinned commit, its digest checked; cached under `target/`."""
    path = CACHE / "dataframe.csv"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{DATA}"
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    body = path.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    if digest != SHA256:
        sys.exit(f"sindy_effect_propofol.py: {DATA} has sha256 {digest}, not the pinned {SHA256}")
    return list(csv.DictReader(io.StringIO(body.decode())))


def events(rows, subjects):
    """The canonical events of the chosen subjects: infusions (amount over `amount / rate`
    minutes), boluses, observations, weight and age."""
    records, row = [], 0
    by_id = {}
    for r in rows:
        by_id.setdefault(r["ID"], []).append(r)
    for sid in subjects:
        first = by_id[sid][0]
        subject = f"p{int(sid):04d}"
        for name, key in (("WT", "WGT"), ("AGE", "AGE")):
            records.append({"subject": subject, "time": 0.0, "source_row": row, "kind": "covariate_value",
                            "covariate": name, "value": float(first[key])})
            row += 1
        # Records at one time keep the file's order: doses first in it, then the sample.
        order = {}
        for r in by_id[sid]:
            t = float(r["TIME"])
            if r["EVID"] == "1":
                amount, rate = float(r["AMT"]), float(r["RATE"])
                if amount <= 0:
                    continue
                order[t] = order.get(t, -1) + 1
                dose = {"subject": subject, "time": t, "order": order[t], "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": amount}
                if rate > 0:
                    dose.update(rate=rate, duration=amount / rate)
                records.append(dose)
            else:
                order[t] = order.get(t, -1) + 1
                records.append({"subject": subject, "time": t, "order": order[t], "source_row": row,
                                "kind": "observation", "value": float(r["CP"])})
            row += 1
    declared = lambda name, unit, hi: {"id": name, "value": {"type": "numeric", "unit": unit,  # noqa: E731
                                                               "lower": 0.0, "upper": hi},
                                        "missingness": {"policy": "forbidden"}}
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "min", "amount": "mg", "concentration": "mg/L"},
            "covariates": [declared("WT", "kg", 200.0), declared("AGE", "a", 100.0)],
            "records": records}


def parameter(name, value, unit, role="structural", domain="positive"):
    return {"id": name, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def individual(name, unit, expression):
    return {"id": name, "unit": {"symbol": unit}, "expression": expression}


def fixed(name):
    return {"op": "fixed", "id": name}


def times_eta(name, eta):
    return {"op": "multiply", "args": [fixed(name), {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]}


def sized(name, exponent, eta=None):
    """`name * (WT / 70) ^ exponent`, the fixed allometric size of every parameter but clearance:
    the file runs from neonates to adults, and an unscaled adult volume fits no infant."""
    args = [fixed(name), {"op": "pow", "base": {
        "op": "divide", "numerator": {"op": "covariate", "id": "WT"},
        "denominator": {"op": "constant", "value": WT_REF}},
        "exponent": {"op": "constant", "value": exponent}}]
    if eta:
        args.append({"op": "exp", "arg": {"op": "random_effect", "id": eta}})
    return {"op": "multiply", "args": args}


def base_model():
    """Three compartments, a random effect on clearance alone, a combined error. Starts near the
    Eleveld adult values (L/min, L). A second effect on the central volume was tried: two of
    sixty subjects' conditional Hessians went nearly singular against the prior and every fit's
    trust region collapsed short of a stationary point, so the example keeps one."""
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": {
        "id": "propofol-three-compartment",
        "parameters": [parameter("CL", 1.8, "L/min"), parameter("V1", 6.0, "L"),
                       parameter("Q2", 1.8, "L/min"), parameter("V2", 25.0, "L"),
                       parameter("Q3", 1.0, "L/min"), parameter("V3", 270.0, "L"),
                       parameter("SIGMA_ADD", 0.05, "mg/L", "residual"),
                       parameter("SIGMA_PROP", 0.2, "1", "residual")],
        "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.1]]}],
        "individual_parameters": [
            individual("EFF_i", "1", {"op": "constant", "value": 1.0}),
            individual("CL_i", "L/min", {"op": "multiply", "args": [
                fixed("CL"), {"op": "individual", "id": "EFF_i"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}),
            individual("V1_i", "L", sized("V1", 1.0)),
            individual("Q2_i", "L/min", sized("Q2", 0.75)), individual("V2_i", "L", sized("V2", 1.0)),
            individual("Q3_i", "L/min", sized("Q3", 0.75)), individual("V3_i", "L", sized("V3", 1.0))],
        "components": [{"kind": "mammillary_linear", "id": "PK",
                        "dosing": {"mode": "routes", "iv": {}},
                        "central_clearance": "CL_i", "central_volume": "V1_i",
                        "peripherals": [{"clearance": "Q2_i", "volume": "V2_i"},
                                        {"clearance": "Q3_i", "volume": "V3_i"}]}],
        "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                       "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD",
                                      "sigma_prop": "SIGMA_PROP"}}]},
        "data_bindings": [], "capability_requirements": [], "extensions": {}}


def spline_teacher(path, covariates):
    write_json(path, base_model())
    operations = []
    for name, reference in (("WT", WT_REF), ("AGE", AGE_REF)):
        knots = [float(k) for k in np.quantile(np.log(covariates[name]), [0.1, 0.5, 0.9])]
        operations.append({
            "kind": "add_covariate_term", "individual_parameter": "EFF_i", "covariate": name,
            "entry": "multiplicative",
            "term": {"kind": "restricted_cubic_spline", "chart": {"kind": "log"}, "knots": knots,
                     "reference": reference},
            "coefficients": [{"id": f"S_{name}_{k}", "value": 0.0, "unit": "1", "domain": "real"}
                             for k in (1, 2)]})
    write_json(str(path) + ".ops", operations)
    result, _ = run(["model", "apply", path, "--op", f"@{path}.ops"])
    if result.returncode != 0:
        sys.exit(f"the teacher model does not build: {result.stderr[-400:]}")


def fit(model, events_path, output, settings):
    result, seconds = run(["fit", model, events_path, "--output", output, "--max-iterations",
                           settings["iterations"], "--threads", settings["threads"]])
    if result.returncode != 0:
        return None, seconds, result.stderr.strip()[-300:]
    return read_json(output), seconds, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--work", type=Path, help="keep every document in this directory and write "
                        "the report there: another study's input, never this one's evidence")
    parser.add_argument("--arms", nargs="+", default=[a[0] for a in ARMS],
                        choices=[a[0] for a in ARMS])
    args = parser.parse_args()
    if args.work is None and len(args.arms) != len(ARMS):
        parser.error("--arms leaves arms out, so it needs --work")
    arms = [a for a in ARMS if a[0] in args.arms]
    settings = SETTINGS[args.mode]
    rows = fetch()
    ids = sorted({r["ID"] for r in rows}, key=int)
    rng = np.random.default_rng(2271)
    chosen = sorted(rng.choice(ids, size=min(settings["subjects"], len(ids)), replace=False).tolist(), key=int)
    report = {"schema_version": "mantra.effect-discovery-propofol/v2", "mode": args.mode,
              "source": {"repository": REPOSITORY, "commit": COMMIT, "file": DATA, "sha256": SHA256,
                         "licence": "MIT", "subjects_in_file": len(ids)},
              "settings": settings, "status": "completed", "failure": None, "seconds": {},
              "fits": fit_counts()}

    def count(fitted, stage):
        count_fit(report["fits"], stage, fitted is None,
                  fitted is not None and not fitted["converged"])

    np.seterr(all="ignore")
    keep = contextlib.nullcontext(args.work) if args.work else tempfile.TemporaryDirectory(
        prefix="sindy_effect_propofol_")
    with keep as scratch:
        work = Path(scratch)
        document = events(rows, chosen)
        write_json(work / "events.json", document)
        covariates = {name: np.array([r["value"] for r in document["records"]
                                      if r["kind"] == "covariate_value" and r["covariate"] == name])
                      for name in ("WT", "AGE")}
        report["data"] = {
            "subjects": len(chosen),
            "observations": sum(r["kind"] == "observation" for r in document["records"]),
            "doses": sum(r["kind"] == "dose" for r in document["records"]),
            "weight_range": [float(covariates["WT"].min()), float(covariates["WT"].max())],
            "age_range": [float(covariates["AGE"].min()), float(covariates["AGE"].max())]}
        model = work / "teacher.model.json"
        spline_teacher(model, covariates)
        started = time.perf_counter()
        teacher, _, error = fit(model, work / "events.json", work / "teacher.fit.json", settings)
        count(teacher, "teacher_full")
        if teacher is None:
            report.update(status="failed", failure=f"teacher fit: {error}")
            return finish(report, args.mode, args.work)
        folds = settings["folds"]
        run(["propose-effect", "folds", work / "events.json", "--folds", folds, "--seed", 2272,
             "--output-dir", work / "folds", "--output", work / "folds.json"])
        flags = []
        for k in range(folds):
            fitted, _, _ = fit(model, work / "folds" / f"fold_{k}.train.events.json",
                               work / "folds" / f"fit_{k}.json", settings)
            count(fitted, "teacher_fold")
            if fitted is not None:
                flags += ["--fold-fit", f"{k}={work / 'folds' / f'fit_{k}.json'}"]
        report["seconds"]["teacher_fits"] = round(time.perf_counter() - started, 1)
        report["teacher"] = {"converged": teacher["converged"], "objective": teacher["objective"]}

        # Each subject's age, and the bands the held-out terms are averaged over.
        age_of = {r["subject"]: r["value"] for r in document["records"]
                  if r["kind"] == "covariate_value" and r["covariate"] == "AGE"}
        weight_of = {r["subject"]: r["value"] for r in document["records"]
                     if r["kind"] == "covariate_value" and r["covariate"] == "WT"}
        band_of = {s: next(name for name, low, high in AGE_BANDS if low <= a < high)
                   for s, a in age_of.items()}

        def median_of(values, name):
            inside = [values[s] for s in band_of if band_of[s] == name]
            return float(np.median(inside)) if inside else None

        report["age_bands"] = [
            {"band": name, "subjects": sum(b == name for b in band_of.values()),
             "median_age": median_of(age_of, name), "median_weight": median_of(weight_of, name)}
            for name, _, _ in AGE_BANDS]

        # Design points along each covariate, the other at its reference, inside the data.
        m = len(DESIGN_QUANTILES)
        points = [[float(w), AGE_REF] for w in np.quantile(covariates["WT"], DESIGN_QUANTILES)]
        points += [[WT_REF, float(a)] for a in np.quantile(covariates["AGE"], DESIGN_QUANTILES)]
        # And one at each age band's median weight and age: where the subjects are, which a slice
        # at the other input's reference is not for a child.
        occupied = [b for b in report["age_bands"] if b["subjects"]]
        points += [[b["median_weight"], b["median_age"]] for b in occupied]
        write_json(work / "sample.request.json", {
            "schema_version": SAMPLE_REQUEST_SCHEMA,
            "target": {"individual_parameter": "EFF_i", "scope": "continuous", "chart": {"kind": "log"},
                       "unit": "1", "constant": "absorbed"},
            "inputs": [numeric_input("WT", "kg"), numeric_input("AGE", "a")],
            "contexts": [{"kind": "subject_baseline"}, {"kind": "design_points", "points": points}],
            "latent": "typical", "teacher_kind": "restricted_cubic_spline",
            "cross_fitting": {"folds": folds, "seed": 2272, "unconverged": "accept"}})
        result, _ = run(["propose-effect", "sample", model, work / "events.json",
                         work / "sample.request.json", "--fit", work / "teacher.fit.json", *flags,
                         "--threads", settings["threads"], "--output", work / "samples.json"])
        if result.returncode != 0:
            report.update(status="failed", failure=f"sample: {result.stderr.strip()[-300:]}")
            return finish(report, args.mode, args.work)
        samples = read_json(work / "samples.json")
        design = [r["output"].get("value") for r in samples["rows"] if r["context"]["kind"] == "design_point"]
        report["teacher"]["curves"] = {
            "WT": {"grid": [p[0] for p in points[:m]], "teacher": design[:m]},
            "AGE": {"grid": [p[1] for p in points[m:2 * m]], "teacher": design[m:2 * m]},
            "bands": {"band": [b["band"] for b in occupied], "points": points[2 * m:],
                      "teacher": design[2 * m:]}}

        def by_band(held):
            """Held-out nats per subject in each age band; none where a fold was not scored."""
            terms = [t for f in held["folds"] for t in (f.get("subject_terms") or [])]
            if held["score"] is None or len(terms) != len(band_of):
                return None
            return {name: (float(np.mean([t["nll"] for t in terms if band_of[t["subject"]] == name]))
                           if any(band_of[t["subject"]] == name for t in terms) else None)
                    for name, _, _ in AGE_BANDS}

        comparators = [{"kind": "teacher"}, {"kind": "null"}] + [
            {"kind": "form", "name": name, "expression": expression,
             "parameters": [{"id": i, "value": v, "domain": d} for i, v, d in starts]}
            for name, (expression, starts) in FORMS.items()]
        report["arms"], report["entries"] = {}, []
        report["seconds"]["refit"] = 0.0
        proposed = {}
        for position, (arm, library, shape) in enumerate(arms):
            if library not in proposed:
                found = {}
                for rule in RULES:
                    request = proposal_request(LIBRARIES[library], resamples=settings["resamples"],
                                               seed=2273, rule=rule)
                    write_json(work / f"proposal.{library}.{rule}.request.json", request)
                    result, _ = run(["propose-effect", "propose", work / "samples.json",
                                     work / f"proposal.{library}.{rule}.request.json",
                                     "--threads", settings["threads"],
                                     "--output", work / f"proposal.{library}.{rule}.json"])
                    if result.returncode != 0:
                        report.update(status="failed",
                                      failure=f"propose ({library}, {rule}): {result.stderr.strip()[-300:]}")
                        return finish(report, args.mode, args.work)
                    found[rule] = [
                        {"solver": s["solver"], "selected": s["selected"], "rule_met": s["rule_met"],
                         "selected_class_support_frequency": s["stability"]["selected_class_support_frequency"],
                         "class_support_jaccard_median": s["stability"]["class_support_jaccard_median"],
                         "supports": s["stability"]["supports"][:4]}
                        for s in read_json(work / f"proposal.{library}.{rule}.json")["solvers"]]
                proposed[library] = found
            proposal = read_json(work / f"proposal.{library}.{RULES[0]}.json")
            report["arms"][arm] = {
                "library": library, "shape": shape,
                "library_terms": [f"{e['input']}:{t['kind']}" + (f"({t['kappa']})" if "kappa" in t else "")
                                  for e in LIBRARIES[library] for t in e["terms"]],
                "proposals": proposed[library],
                "proposal_expressions": [
                    {"index": p["index"], "terms": p["terms"], "expression": p["expression_text"],
                     "error_vs_teacher": p["approximation"]["fitted"]["relative"]}
                    for p in proposal["proposals"]]}
            write_json(work / f"refit.{arm}.request.json", {
                "schema_version": REFIT_REQUEST_SCHEMA,
                "proposals": [p["index"] for p in proposal["proposals"]], "shape": shape,
                "max_iterations": settings["iterations"],
                "comparators": comparators if position == 0 else [],
                "held_out": {"folds": folds, "seed": 2272, "subject_terms": True}, "uncertainty": True})
            started = time.perf_counter()
            result, _ = run(["propose-effect", "refit", model, work / "events.json",
                             work / f"proposal.{library}.{RULES[0]}.json", work / f"refit.{arm}.request.json",
                             "--fit", work / "teacher.fit.json", *flags, "--threads", settings["threads"],
                             "--output", work / f"refits.{arm}.json"])
            report["seconds"]["refit"] = round(report["seconds"]["refit"] + time.perf_counter() - started, 1)
            if result.returncode != 0:
                report.update(status="failed", failure=f"refit ({arm}): {result.stderr.strip()[-300:]}")
                return finish(report, args.mode, args.work)
            for entry in read_json(work / f"refits.{arm}.json")["entries"]:
                held = entry["held_out"]
                if entry["kind"] != "teacher":
                    count_refit(report["fits"], entry)
                report["entries"].append({
                    "name": f"{arm}.{entry['name']}" if entry["kind"] == "proposal" else entry["name"],
                    "kind": entry["kind"],
                    "arm": arm if entry["kind"] == "proposal" else None, "terms": entry["terms"],
                    "expression": entry["expression_text"], "status": entry["status"],
                    "failure": entry["failure"], "objective": entry["objective"],
                    "held_out_score": held["score"], "held_out_unavailable": held["unavailable"],
                    "held_out_by_age_band": by_band(held),
                    "uncertainty_qualified": entry["uncertainty_qualified"],
                    "parameters": {p["id"]: p["value"] for p in entry["parameters"]
                                   if p["id"].startswith(("XI_", "B_", "A1", "C", "K_"))}})
    return finish(report, args.mode, args.work)


def finish(report, mode, work=None):
    evidence_provenance.stamp(report, ROOT)
    write_json(work / "report.json" if work else report_path(LAYER / "reports", "propofol", mode),
               report)
    print(f"propofol: {report['status']} {report['failure'] or ''}")


if __name__ == "__main__":
    main()
