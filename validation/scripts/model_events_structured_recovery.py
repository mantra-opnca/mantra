#!/usr/bin/env python3
"""Recovery of a generated event's time through every latent structure (issue #326, Stage 6).

The rescue model of `validation/model_events/fixtures/rescue.model.json` with a rule that gives a
5 mg IV rescue `TRES_i` after each supplied dose, `TRES_i = TRES exp(ETA_T + ...)`, where the dots
are the structure's own random effects:

- `occasion`: an occasion per dose (`KAPPA_O`), three doses;
- `period`: an occasion per two doses and a period per dose (`KAPPA_O + KAPPA_P`), four doses;
- `group`: a site above the subjects (`KAPPA_SITE`), two doses;
- `group_occasion`: a site and an occasion per dose, three doses;
- `group_chain`: a site within a study (`KAPPA_SITE + KAPPA_STUDY`), two doses.

Each population is simulated here from the closed form (`A = sum 10 exp(-k (t - d)) + sum 5
exp(-k (t - r))`, NumPy, no MANTRA code) and fitted by `mantra fit` (`rtr`, the structure's own
fitter) from a perturbed start. A rescue that moves across an observation time moves that
observation, so no observation falls between 1.5 h and 16 h after a dose, where the rescues are.

Every estimate is judged against its own reported standard error: `K` and `TRES` on the log
scale (`log(estimate / truth) / (SE / estimate)`), `SIGMA_PROP` on its natural scale. Since issue
#330 the structured fitters' reported standard error of a fixed effect that carries a random
effect includes that effect's variance (the linearized marginal law's fixed-effect information);
before it, the report left the variance out and this study judged `K` and `TRES` against the
design's own spread instead. A fit may take up to 300 iterations; one that stops when its trust
region collapses (at the objective's noise floor near the optimum) is counted and named on the
page, and its estimates are held to the same bound; any other stop fails the study.

Beside `rtr`, each line search the structure's fitter lists is fitted to the first replicate from
the same start (issue #331): `bfgs` and `lbfgs` on every structure, and `rbfgs` on group and
group-chain plans. (The occasion fitter's `natural-gradient` crept with events, 4.1 nats above
`rtr`'s objective after 600 iterations on the occasion plan, and is refused by name.) Each must converge to `rtr`'s objective within `AGREEMENT` nats; this is the evidence
`mantra_fit::model_events_support` lists them by.

`--mode smoke` (every commit) fits one replicate of each structure by `rtr` and `SMOKE_LINE_SEARCHES`;
`--mode full` (on demand, `just on-demand model-events-structured-recovery`) four replicates and
every line search. `--check` writes nothing.

Usage: model_events_structured_recovery.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    add_mode_argument,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from render_parallel_readmes import table  # noqa: E402

LAYER = Path("validation/model_events/structured")
RESCUE = Path("validation/model_events/fixtures/rescue.model.json")
STEM = "structured_recovery"
TITLE = "Model-triggered events: recovery through every latent structure"
FULL_RECIPE = "model-events-structured-recovery"

SEED = 3266
SUBJECTS = 40
REPLICATES = {"smoke": 1, "full": 4}
Z_BOUND = 3.0
DOSE, RESCUE_AMOUNT, INTERVAL = 10.0, 5.0, 24.0
RELATIVE_TIMES = [0.5, 1.0, 1.5, 16.0, 20.0, 23.0]

TRUTH = {"K": 0.3, "TRES": 5.0, "SIGMA_PROP": 0.1, "omega_ETA_K": 0.09, "omega_ETA_T": 0.005,
         "kappa": 0.02}
START = {"K": 0.25, "TRES": 4.2, "SIGMA_PROP": 0.15, "omega_ETA_K": 0.15, "omega_ETA_T": 0.015,
         "kappa": 0.05}

DOSE_OCCASION = {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                 "before_first_boundary": "own_occasion"}

# Each structure: its doses, its extra random-effect blocks (id, effect, level), and per subject
# the group labels it carries.
STRUCTURES = {
    "occasion": {"doses": 3, "blocks": [("IOV", "KAPPA_O", {"occasion": DOSE_OCCASION})]},
    "period": {"doses": 4, "blocks": [
        ("IOV", "KAPPA_O", {"occasion": dict(DOSE_OCCASION, trigger={"kind": "dose",
                                                                     "every_nth": 2})}),
        ("IOP", "KAPPA_P", {"period": DOSE_OCCASION})]},
    "group": {"doses": 2, "blocks": [("IOG_SITE", "KAPPA_SITE",
                                      {"group": {"covariate": "SITE"}})]},
    "group_occasion": {"doses": 3, "blocks": [
        ("IOG_SITE", "KAPPA_SITE", {"group": {"covariate": "SITE"}}),
        ("IOV", "KAPPA_O", {"occasion": DOSE_OCCASION})]},
    "group_chain": {"doses": 2, "blocks": [
        ("IOG_SITE", "KAPPA_SITE", {"group": {"covariate": "SITE", "parent": "STUDY"}}),
        ("IOG_STUDY", "KAPPA_STUDY", {"group": {"covariate": "STUDY"}})]},
}
SITES = ["T0S0", "T0S1", "T0S2", "T0S3", "T1S0", "T1S1", "T1S2", "T1S3"]

# The line searches each structure's fitter lists (`mantra-fit`'s `structure_refusal`) and the
# fit with events accepts: the occasion fitter's `natural-gradient` creeps with events (4.1 nats
# above `rtr`'s objective after 600 iterations here) and is refused by name.
OCCASION_LINE_SEARCHES = ["bfgs", "lbfgs"]
GROUP_LINE_SEARCHES = ["bfgs", "lbfgs", "rbfgs"]
LINE_SEARCHES = {"occasion": OCCASION_LINE_SEARCHES, "period": OCCASION_LINE_SEARCHES,
                 "group": GROUP_LINE_SEARCHES, "group_chain": GROUP_LINE_SEARCHES,
                 "group_occasion": ["bfgs", "lbfgs"]}
SMOKE_LINE_SEARCHES = {"group": ["bfgs"]}
# The objective difference from `rtr`'s fit a line search's fit is held to, in nats (as in
# `validation/structured_optimizers`).
AGREEMENT = 1e-4


def site_of(subject):
    return SITES[(subject - 1) % len(SITES)]


def model_for(root, structure, values):
    model = json.loads((root / RESCUE).read_text())
    science = model["scientific_model"]
    science["id"] = f"model-events-{structure}-recovery"
    for parameter in science["parameters"]:
        parameter["value"] = values[parameter["id"]]
    science["random_effects"][0]["covariance"] = [[values["omega_ETA_K"], 0.0],
                                                  [0.0, values["omega_ETA_T"]]]
    effects = [{"op": "random_effect", "id": "ETA_T"}]
    for block, effect, level in STRUCTURES[structure]["blocks"]:
        science["random_effects"].append({"id": block, "effects": [effect],
                                          "covariance": [[values["kappa"]]], "level": level})
        effects.append({"op": "random_effect", "id": effect})
    for individual in science["individual_parameters"]:
        if individual["id"] == "TRES_i":
            individual["expression"] = {"op": "multiply", "args": [
                {"op": "fixed", "id": "TRES"},
                {"op": "exp", "arg": {"op": "add", "args": effects}}]}
    science["model_events"] = [{
        "id": "rescue",
        "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                    "select": "each"},
        "events": [{"delay": {"source": "individual", "id": "TRES_i"}, "unit": {"symbol": "h"},
                    "action": {"kind": "dose", "administration": "iv",
                               "amount": {"source": "literal", "value": RESCUE_AMOUNT}}}]}]
    return model


def simulate(structure, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    spec = STRUCTURES[structure]
    doses = [INTERVAL * i for i in range(spec["doses"])]
    sd = math.sqrt(TRUTH["kappa"])
    sites = {site: rng.normal(0.0, sd) for site in SITES}
    studies = {study: rng.normal(0.0, sd) for study in ("T0", "T1")}
    records = []

    def push(record):
        record["source_row"] = len(records)
        records.append(record)

    for subject in range(1, SUBJECTS + 1):
        sid = str(subject)
        k = TRUTH["K"] * math.exp(rng.normal(0.0, math.sqrt(TRUTH["omega_ETA_K"])))
        eta_t = rng.normal(0.0, math.sqrt(TRUTH["omega_ETA_T"]))
        occasion = [rng.normal(0.0, sd) for _ in doses]
        period = [rng.normal(0.0, sd) for _ in doses]
        site = site_of(subject)
        rescues = []
        for index, dose in enumerate(doses):
            exponent = eta_t
            if structure in ("occasion", "group_occasion"):
                exponent += occasion[index]
            if structure == "period":
                exponent += occasion[index // 2] + period[index]
            if structure.startswith("group"):
                exponent += sites[site]
            if structure == "group_chain":
                exponent += studies[site[:2]]
            rescues.append(dose + TRUTH["TRES"] * math.exp(exponent))
        if structure.startswith("group"):
            push({"subject": sid, "time": 0.0, "order": None, "kind": "covariate_value",
                  "covariate": "SITE", "value": site})
            if structure == "group_chain":
                push({"subject": sid, "time": 0.0, "order": None, "kind": "covariate_value",
                      "covariate": "STUDY", "value": site[:2]})
        for dose in doses:
            push({"subject": sid, "time": dose, "order": 1, "kind": "dose",
                  "administration": "iv", "amount": DOSE})
            for offset in RELATIVE_TIMES:
                t = dose + offset
                amount = (sum(DOSE * math.exp(-k * (t - d)) for d in doses if d <= t)
                          + sum(RESCUE_AMOUNT * math.exp(-k * (t - r)) for r in rescues if r <= t))
                value = amount * (1.0 + TRUTH["SIGMA_PROP"] * rng.normal())
                push({"subject": sid, "time": t, "order": 2, "kind": "observation",
                      "value": round(value, 10)})
    document = {"schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                "records": records}
    if structure.startswith("group"):
        document["covariates"] = [{"id": "SITE", "value": {"type": "categorical",
                                                           "levels": SITES},
                                   "missingness": {"policy": "forbidden"}}]
        if structure == "group_chain":
            document["covariates"].append({"id": "STUDY", "value": {"type": "categorical",
                                                                    "levels": ["T0", "T1"]},
                                           "missingness": {"policy": "forbidden"}})
    return document


def fit(root, model_path, events_path, output, optimizer="rtr"):
    run = subprocess.run([str(root / "target" / "release" / "mantra"), "fit", str(model_path),
                          str(events_path), "--optimizer", optimizer, "--max-iterations", "300",
                          "--output", str(output)], cwd=root, capture_output=True, text=True)
    if run.returncode != 0:
        lines = [line for line in run.stderr.splitlines() if line.startswith("Error")]
        raise SystemExit(f"{model_path.name} ({optimizer}): "
                         f"{lines[-1] if lines else run.stderr[-400:]}")
    return json.loads(output.read_text())


def stop_of(result):
    last = result["iterations"][-1]
    return ("converged" if result["converged"]
            else last.get("rejection_reason") or "iteration_limit")


def estimates(result):
    """Each population parameter's estimate and reported standard error (`None` where the fit's
    uncertainty is unavailable, as for a period-level plan)."""
    out = {parameter["id"]: (parameter["value"], None)
           for parameter in result["model"]["parameters"]}
    if result.get("uncertainty") is None:
        return out
    for entry in result["uncertainty"]["parameter_summaries"]:
        natural = entry["natural"]
        out[entry["descriptor"]["parameter"]] = (natural["estimate"],
                                                 natural["standard_deviation"])
    return out


def run(root, mode):
    structures = {}
    line_searches = []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for structure in STRUCTURES:
            start = scratch / f"{structure}.model.json"
            start.write_bytes(json.dumps(model_for(root, structure, START)).encode())
            rows = []
            for index in range(REPLICATES[mode]):
                seed = SEED + index
                events = scratch / f"{structure}_{index}.json"
                events.write_bytes(json.dumps(simulate(structure, seed)).encode())
                result = fit(root, start, events, scratch / f"{structure}_{index}.fit.json")
                found = estimates(result)
                last = result["iterations"][-1]
                row = {"seed": seed, "latent_structure": result.get("latent_structure"),
                       "converged": bool(result["converged"]), "objective": result["objective"],
                       "iterations": len(result["iterations"]),
                       "stop": "converged" if result["converged"]
                       else last.get("rejection_reason") or "iteration_limit",
                       "final_gradient_norm": last["gradient_norm"],
                       "applied": result.get("model_events", {}).get("counts", {}).get("applied"),
                       "uncertainty_unavailable": result.get("uncertainty_unavailable")}
                for name in ("K", "TRES", "SIGMA_PROP"):
                    estimate, sd = found[name]
                    row[name] = {"estimate": estimate, "sd": sd,
                                 "z": None if sd is None else (estimate - TRUTH[name]) / sd}
                    if name in ("K", "TRES") and sd is not None:
                        row[name]["z"] = math.log(estimate / TRUTH[name]) / (sd / estimate)
                rows.append(row)
            structures[structure] = rows
            optimizers = (LINE_SEARCHES if mode == "full" else SMOKE_LINE_SEARCHES).get(
                structure, [])
            for optimizer in optimizers:
                events = scratch / f"{structure}_0.json"
                began = time.perf_counter()
                result = fit(root, start, events, scratch / f"{structure}_0.{optimizer}.fit.json",
                             optimizer)
                wall = time.perf_counter() - began
                line_searches.append({
                    "structure": structure, "seed": SEED, "optimizer": optimizer,
                    "converged": bool(result["converged"]), "stop": stop_of(result),
                    "iterations": len(result["iterations"]),
                    "objective_minus_rtr": result["objective"] - rows[0]["objective"],
                    "wall_seconds": wall})
    report = {"schema": "mantra.validation.model-events-structured-recovery/v1", "mode": mode,
              "subjects": SUBJECTS, "z_bound": Z_BOUND, "truth": TRUTH, "start": START,
              "agreement": AGREEMENT, "structures": structures, "line_searches": line_searches}
    verify(report)
    return report


def verify(report):
    problems = []
    for structure, rows in report["structures"].items():
        for row in rows:
            if not row["converged"] and row["stop"] != "trust-region-collapsed":
                problems.append(f"{structure} seed {row['seed']}: the fit stopped by "
                                f"{row['stop']}")
            for name in ("K", "TRES", "SIGMA_PROP"):
                if row[name]["z"] is None:
                    if row["uncertainty_unavailable"] is None:
                        problems.append(f"{structure} seed {row['seed']}: {name} has no z")
                    continue
                if abs(row[name]["z"]) > report["z_bound"]:
                    problems.append(f"{structure} seed {row['seed']}: {name} is "
                                    f"{row[name]['z']:.2f} standard errors from the truth")
            if not row["applied"]:
                problems.append(f"{structure} seed {row['seed']}: no generated event applied")
    for row in report.get("line_searches", []):
        name = f"{row['structure']} seed {row['seed']} `{row['optimizer']}`"
        if not row["converged"]:
            problems.append(f"{name}: the fit stopped by {row['stop']}")
        if abs(row["objective_minus_rtr"]) > report["agreement"]:
            problems.append(f"{name}: objective {row['objective_minus_rtr']:+.2e} from rtr's")
    if problems:
        raise SystemExit("; ".join(problems))


def blocks(report):
    rows = []
    for structure, replicates in report["structures"].items():
        for row in replicates:
            for name in ("K", "TRES", "SIGMA_PROP"):
                cell = row[name]
                rows.append([structure, str(row["seed"]), name, f"{report['truth'][name]:g}",
                             f"{cell['estimate']:.4g}",
                             "-" if cell["sd"] is None else f"{cell['sd']:.2g}",
                             "-" if cell["z"] is None else f"{cell['z']:+.2f}",
                             "yes" if row["converged"] else "no", str(row["applied"])])
    text = table(["structure", "seed", "parameter", "truth", "estimate", "reported SE", "z",
                  "converged", "rescues applied"],
                 ["---", "---:", "---", "---:", "---:", "---:", "---:", "---", "---:"],
                 rows)
    unavailable = sorted({row["uncertainty_unavailable"]
                          for replicates in report["structures"].values() for row in replicates
                          if row["uncertainty_unavailable"]})
    for reason in unavailable:
        text += f"\n\nUncertainty unavailable (the fit kept, issue #323): \"{reason}\""
    count = len(next(iter(report["structures"].values())))
    fits = [row for replicates in report["structures"].values() for row in replicates]
    stalled = [(structure, row) for structure, replicates in report["structures"].items()
               for row in replicates if not row["converged"]]
    text += (f"\n\n{report['subjects']} subjects per replicate, {count} replicate(s) per "
             f"structure, each fitted by its structure's own `rtr` fitter: "
             f"{len(fits) - len(stalled)} of {len(fits)} fits converged")
    if stalled:
        text += " (" + "; ".join(
            f"{structure} seed {row['seed']} stopped when its trust region collapsed after "
            f"{row['iterations']} iterations with the gradient norm at "
            f"{row['final_gradient_norm']:.2g}, its estimates within the bound"
            for structure, row in stalled) + ")"
    text += (f". Every |z| is at most {report['z_bound']:g}, each against the estimate's own "
             f"reported SE: `K`'s and `TRES`'s on the log scale, `SIGMA_PROP`'s on its natural "
             f"scale.")
    line_searches = report.get("line_searches", [])
    if line_searches:
        full = report["mode"] == "full"
        rows = [[row["structure"], str(row["seed"]), f"`{row['optimizer']}`",
                 "yes" if row["converged"] else f"no ({row['stop']})", str(row["iterations"]),
                 f"{row['objective_minus_rtr']:+.1e}"]
                + ([f"{row['wall_seconds']:.1f}"] if full else [])
                for row in line_searches]
        text += "\n\n" + table(
            ["structure", "seed", "optimizer", "converged", "iterations",
             "objective - rtr (nats)"] + (["wall time (s)"] if full else []),
            ["---", "---:", "---", "---", "---:", "---:"] + (["---:"] if full else []), rows)
        text += (f"\n\nEach line search the structure's fitter lists, fitted to the first "
                 f"replicate from the same start (issue #331): every fit converged to `rtr`'s "
                 f"objective within {report['agreement']:g} nats.")
    return {"model-events-structured-recovery": text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    path = report_path(root / LAYER / "reports", STEM, args.mode)
    if args.check:
        report = json.loads(path.read_text())
        verify(report)
        check_readme_blocks(root / LAYER, args.mode, blocks(report), TITLE, FULL_RECIPE,
                            "model_events_structured_recovery.py")
        return
    report = run(root, args.mode)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    splice_readme_blocks(root / LAYER, args.mode, blocks(report), TITLE, FULL_RECIPE)


if __name__ == "__main__":
    main()
