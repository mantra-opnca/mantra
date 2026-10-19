#!/usr/bin/env python3
"""Issue #271: what the conditional-Hessian audit measures, over fits that do and do not fail.

A fit's audit (`conditional_hessian_audit` on every fit result) flags a Laplace block when the
smallest eigenvalue of its prior-whitened conditional Hessian is below a threshold. This script
is the evidence that threshold is decided with. It fits a corpus through the `mantra` CLI with
the threshold raised so that every block is listed, and records, per fit:

  * every block's eigenvalue, and for single-level fits the two statistics it is compared with
    (the log-determinant against the population's, in median absolute deviations, and the
    prior-whitened log-determinant);
  * the same at every iteration cap, by refitting with `--max-iterations k` (a capped fit is the
    fit stopped there, so its objective and estimates are what an early stop would have
    reported); and
  * for the data sets with one or two random effects, each subject's Laplace term against an
    independent Simpson integral of its marginal likelihood (`laplace_curvature_corpus oracle`).

The corpus:

  stiff        the six-dose and four-dose screens of `execution_stiff_fixture.py` at 1x, 8x and
               64x binding speed, four simulated data sets each, and the three committed rungs
               from two starts; the issue's data set (64x, seed 11) also at 100 iterations and
               by adaptive Gauss-Hermite quadrature at 3 and 5 nodes
  ravine       issue #268's `q = 3` parent-metabolite fit, by `bfgs` and `rtr`, at 3 nodes and by
               the Laplace objective
  calibration  issue #252's simulation-estimation data sets, weak/sparse and near-Gaussian
  recipe       every `mantra fit*` line of `just validation`, and the invariance gate's extra
               fit cases
  structured   the checked-in occasion, group, group-occasion and mixture fixtures (two or three
               subjects each: they show the audit running on every fitter, not a rate)

Usage: laplace_curvature_study.py ROOT [--replicates N] [--only CORPUS[,CORPUS]] [--workers N]
Writes ROOT/validation/laplace_curvature/reports/study.json; rendered by
`laplace_curvature_evidence.py`. On demand (`just laplace-curvature-study`), not part of
`just validation`.
"""

import concurrent.futures
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import execution_invariance  # noqa: E402
import execution_stiff_fixture as stiff  # noqa: E402

ROOT = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), ".")).resolve()
BIN = ROOT / "target/release/mantra"
CORPUS_TOOL = ROOT / "target/release/examples/laplace_curvature_corpus"
SCRATCH = ROOT / "target/laplace-curvature-study"
REPORT = ROOT / "validation/laplace_curvature/reports/study.json"
FIXTURE = ROOT / "validation/laplace_curvature/fixtures/stiff_binding_64x_seed11.events.json"
# A threshold above every eigenvalue lists every block (JSON has no infinity).
LIST_ALL = "1e300"
FIT_COMMANDS = ("fit", "fit-occasion", "fit-group", "fit-group-occasion")
SEED_11 = "64x, seed 11"


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


REPLICATES = int(option("--replicates", "400"))
ONLY = option("--only", None)
WORKERS = int(option("--workers", "8"))
# Calibration data sets replayed at every cap and integrated by the oracle, per scenario.
CALIBRATION_DETAIL = min(REPLICATES, 100)


def rounded(value, digits=6):
    if value is None or isinstance(value, (str, bool)):
        return value
    return float(f"{value:.{digits}g}") if math.isfinite(value) else None


def determinant_log(matrix):
    """ln det of a small symmetric positive definite matrix, by Cholesky."""
    n, lower, total = len(matrix), [[0.0] * len(matrix) for _ in matrix], 0.0
    for i in range(n):
        for j in range(i + 1):
            s = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    return None
                lower[i][j] = math.sqrt(s)
                total += 2.0 * math.log(lower[i][j])
            else:
                lower[i][j] = s / lower[j][j]
    return total


def summarize(report, command):
    """What the study keeps of one fit report."""
    audit = report.get("conditional_hessian_audit") or {}
    blocks = [{"block": b["block"], "class": b.get("class"),
               "class_posterior": b.get("class_posterior_probability"),
               "eigenvalue": b["smallest_prior_whitened_eigenvalue"], "finding": b["finding"],
               "log_determinant": b.get("hessian_log_determinant")}
              for b in audit.get("flagged", [])]
    row = {
        "converged": report["converged"], "iterations": len(report["iterations"]),
        "objective": report["objective"],
        "gradient_norm": report["iterations"][-1]["gradient_norm"] if report["iterations"] else None,
        "objective_name": audit.get("objective"), "nodes": audit.get("nodes_per_dimension"),
        "block_kind": audit.get("block_kind"), "total_blocks": audit.get("total_blocks"),
        "audited_blocks": audit.get("audited_blocks"),
        "blocks_without_evaluation": audit.get("blocks_without_evaluation"),
        "not_audited": [{"block": b["block"], "reason": b["reason"]}
                        for b in audit.get("not_audited", [])],
        "not_positive_definite": sum(b["finding"] == "not_positive_definite" for b in blocks),
        "blocks": blocks,
        # The fit's other diagnostics: the audit's own line (every fit has one here, with every
        # block listed) is not one of them.
        "boundary_diagnostics": sum(line != audit.get("message")
                                    for line in report.get("boundary_diagnostics", [])),
        "trace": [[it["objective"], it["gradient_norm"]] for it in report["iterations"]],
        "parameters": {p["id"]: p["value"] for p in report["model"]["parameters"]},
        "covariances": {b["id"]: b["covariance"] for b in report["model"]["random_effects"]},
    }
    # The comparators need one subject-level block, one evaluation per subject and its Omega.
    evaluation = report.get("population_evaluation")
    single = (command == "fit" and evaluation and len(report["model"]["random_effects"]) == 1
              and not report["model"].get("population_mixture"))
    if single and len(evaluation["subjects"]) >= 3:
        omega = determinant_log(report["model"]["random_effects"][0]["covariance"])
        values = {s["subject"]: s["hessian_log_determinant"] for s in evaluation["subjects"]}
        median = statistics.median(values.values())
        mad = statistics.median(abs(v - median) for v in values.values())
        for block in blocks:
            reported = values.get(block["block"])
            if reported is None:
                continue
            block["whitened_log_determinant"] = None if omega is None else reported + omega
            block["log_determinant_mads_below_median"] = (median - reported) / mad if mad > 0 else None
        terms = {}
        for subject in evaluation["subjects"]:
            quadrature = subject.get("quadrature")
            terms[subject["subject"]] = {
                "objective_term": subject["laplace_nll"],
                "laplace_term": quadrature["laplace_nll"] if quadrature else subject["laplace_nll"]}
        row["terms"] = terms
    return row


def run_fit(case, cap=None, tag_suffix=""):
    """One CLI fit of `case` with every block listed; `cap` replaces its iteration budget."""
    arguments = list(case["arguments"])
    if cap is not None:
        if "--max-iterations" in arguments:
            arguments[arguments.index("--max-iterations") + 1] = str(cap)
        else:
            arguments += ["--max-iterations", str(cap)]
    if "--no-uncertainty" not in arguments:
        arguments.append("--no-uncertainty")
    out = SCRATCH / "fits" / f"{case['tag']}{tag_suffix}.fit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [str(BIN), case["command"], *arguments, "--conditional-hessian-flag-below", LIST_ALL,
               "--output", str(out)]
    if case.get("threads"):
        command += ["--threads", str(case["threads"])]
    began = time.time()
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    wall = time.time() - began
    if done.returncode:
        return {"finished": False, "error": done.stderr.strip().splitlines()[-1][:300],
                "wall_seconds": round(wall, 2)}, None
    report = json.loads(out.read_text())
    return {"finished": True, "wall_seconds": round(wall, 2),
            **summarize(report, case["command"])}, report


def caps_for(iterations):
    """Every cap up to twelve, every second one to forty, every tenth beyond."""
    caps = [k for k in range(1, iterations)
            if k <= 12 or (k <= 40 and k % 2 == 0) or k % 10 == 0]
    return caps


def smallest(row):
    blocks = row.get("blocks") or []
    return min(blocks, key=lambda b: b["eigenvalue"]) if blocks else None


def replay(case, full):
    """The fit at every cap: what stopping there would have reported. A capped fit must be a
    prefix of the full one, or it is not the same descent stopped early."""
    rows, prefix = [], True
    for cap in caps_for(full["iterations"]):
        row, _ = run_fit(case, cap, f".cap{cap}")
        if not row["finished"]:
            rows.append({"cap": cap, "finished": False, "error": row["error"]})
            continue
        prefix = prefix and row["trace"] == full["trace"][:len(row["trace"])]
        least = smallest(row)
        rows.append({"cap": cap, "finished": True, "iterations": row["iterations"],
                     "converged": row["converged"], "objective": row["objective"],
                     "gradient_norm": row["gradient_norm"],
                     "eigenvalue": least and least["eigenvalue"], "block": least and least["block"],
                     "not_positive_definite": row["not_positive_definite"],
                     "parameters": row["parameters"], "covariances": row["covariances"]})
    return {"caps": rows, "capped_fits_are_prefixes": prefix}


def tool(*arguments):
    done = subprocess.run([str(CORPUS_TOOL), *map(str, arguments)], capture_output=True, text=True,
                          cwd=ROOT)
    if done.returncode:
        raise SystemExit(f"laplace_curvature_corpus {arguments[0]} failed: {done.stderr.strip()}")


def fitted_package(start_model, report, tag):
    """The start model's package with the fitted scientific model in it."""
    package = json.loads((ROOT / start_model).read_text())
    package["scientific_model"] = report["model"]
    path = SCRATCH / "fitted" / f"{tag}.model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(package).encode())
    return path


def oracle(case, row, report, subjects=None):
    """Each subject's Laplace term at the fitted model against the Simpson integral of its
    marginal. `subjects` limits the integral to those names (two random effects are slow)."""
    model = fitted_package(case["arguments"][0], report, case["tag"])
    out = SCRATCH / "oracle" / f"{case['tag']}.json"
    extra = ["--subjects", ",".join(subjects)] if subjects else []
    tool("oracle", model, ROOT / case["arguments"][1], out, *extra)
    blocks = {b["block"]: b for b in row["blocks"]}
    rows = []
    for subject in json.loads(out.read_text())["subjects"]:
        if "error" in subject:
            rows.append({"subject": subject["subject"], "error": subject["error"]})
            continue
        block, terms = blocks.get(subject["subject"], {}), row["terms"][subject["subject"]]
        truth = subject["neg_log_marginal"]
        rows.append({
            "subject": subject["subject"], "eigenvalue": block.get("eigenvalue"),
            "whitened_log_determinant": block.get("whitened_log_determinant"),
            "log_determinant_mads_below_median": block.get("log_determinant_mads_below_median"),
            "oracle": truth,
            "oracle_error": abs(truth - subject["neg_log_marginal_coarse"]),
            "laplace_term_error": terms["laplace_term"] - truth,
            "objective_term_error": terms["objective_term"] - truth})
    return rows


def descent_oracle(case, full):
    """The fit's most nearly singular subject at every cap of its replay: its eigenvalue there and
    its Laplace term against the Simpson integral at that cap's model. One subject followed down
    the descent, through the eigenvalues no fit of the corpus ends at."""
    subject = smallest(full)["block"]

    def at(cap):
        suffix = f".cap{cap}" if cap is not None else ""
        report = json.loads((SCRATCH / "fits" / f"{case['tag']}{suffix}.fit.json").read_text())
        row = summarize(report, case["command"])
        tag = f"{case['tag']}{suffix}"
        model = fitted_package(case["arguments"][0], report, tag)
        out = SCRATCH / "oracle" / f"{tag}.descent.json"
        tool("oracle", model, ROOT / case["arguments"][1], out, "--subjects", subject)
        integral = json.loads(out.read_text())["subjects"][0]
        if "error" in integral:
            return None
        block = next(b for b in row["blocks"] if b["block"] == subject)
        return [cap if cap is not None else full["iterations"], rounded(block["eigenvalue"], 5),
                rounded(row["terms"][subject]["laplace_term"] - integral["neg_log_marginal"], 5),
                rounded(abs(integral["neg_log_marginal"] - integral["neg_log_marginal_coarse"]), 5)]

    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(at, [*caps_for(full["iterations"]), None]))
    return {"subject": subject,
            "columns": ["iteration", "eigenvalue", "laplace_term_error", "oracle_error"],
            "rows": [row for row in rows if row]}


def keep(row, detail):
    """A fit's row as committed: blocks in full for a detailed fit, eigenvalues only otherwise."""
    row = dict(row)
    row.pop("terms", None)
    row.pop("trace", None)
    if not row.get("finished"):
        return row
    if detail:
        row["blocks"] = [{k: rounded(v) for k, v in b.items()} for b in row["blocks"]]
    else:
        least = smallest(row)
        row["smallest"] = least and {k: rounded(v) for k, v in least.items()}
        row["eigenvalues"] = sorted(rounded(b["eigenvalue"], 4) for b in row["blocks"])
        del row["blocks"]
        row.pop("parameters", None)
        row.pop("covariances", None)
    return row


ORACLE_COLUMNS = ["subject", "eigenvalue", "whitened_log_determinant",
                  "log_determinant_mads_below_median", "laplace_term_error",
                  "objective_term_error", "oracle_error"]


def compact(fit):
    """A fit's row as committed: columnar oracle rows, numbers at the digits the tables read, and
    for the calibration data sets (hundreds of them) only what the tables read."""
    fit = dict(fit)
    calibration = fit["corpus"] == "calibration"
    if "oracle" in fit and isinstance(fit["oracle"], list):
        rows = [r for r in fit["oracle"] if "error" not in r]
        fit["oracle"] = {
            "columns": ORACLE_COLUMNS[1 if calibration else 0:],
            "rows": [[rounded(r[c], 5) for c in ORACLE_COLUMNS[1 if calibration else 0:]]
                     for r in rows],
            "failed": [r for r in fit["oracle"] if "error" in r]}
    if "replay" in fit:
        caps = []
        for cap in fit["replay"]["caps"]:
            cap = {k: rounded(v, 9) if isinstance(v, float) else v for k, v in cap.items()}
            if calibration:
                cap = {k: cap[k] for k in ("cap", "finished", "converged", "objective",
                                           "eigenvalue") if k in cap}
            else:
                for key in ("parameters", "covariances"):
                    if key in cap:
                        cap[key] = json.loads(json.dumps(cap[key]), parse_float=lambda x: rounded(float(x), 7))
            caps.append(cap)
        fit["replay"] = {**fit["replay"], "caps": caps}
    if calibration:
        fit.pop("arguments", None)
        fit.pop("label", None)
    if fit.get("smallest"):
        fit["smallest"] = {k: v for k, v in fit["smallest"].items() if v is not None}
    if "blocks" in fit:
        fit["blocks"] = [{k: v for k, v in b.items() if v is not None} for b in fit["blocks"]]
    return fit


# ---- corpus ------------------------------------------------------------------------------------

def stiff_cases():
    cases = []
    stiff.SCRATCH.mkdir(parents=True, exist_ok=True)
    for name, doses in [("four dose levels, 24 subjects", stiff.EARLIER_DOSES),
                        ("six dose levels, 36 subjects", stiff.DOSES)]:
        for speed in stiff.SPEEDS:
            model = stiff.fixture(speed, "model.json")
            for seed in stiff.SCREEN_SEEDS:
                tag = f"screen_{len(doses)}_{speed}_{seed}"
                events = stiff.SCRATCH / f"{tag}.events.json"
                events.write_bytes(json.dumps(
                    stiff.observed(model, stiff.design(speed, doses), seed, tag)).encode())
                cases.append({
                    "corpus": "stiff", "tag": f"stiff.{tag}",
                    "label": f"{name}, {speed}x, seed {seed}", "command": "fit",
                    "arguments": [str(model.relative_to(ROOT)), str(events.relative_to(ROOT))],
                    "replay": doses is stiff.DOSES, "detail": True,
                    "design": name, "speed": speed, "seed": seed})
    for speed in stiff.SPEEDS:
        for start in ("model.json", "start.model.json"):
            cases.append({
                "corpus": "stiff", "tag": f"stiff.rung_{speed}_{start.split('.')[0]}",
                "label": f"committed rung, {speed}x, from "
                         f"{'the true values' if start == 'model.json' else '20% to 50% away'}",
                "command": "fit",
                "arguments": [str(stiff.fixture(speed, start).relative_to(ROOT)),
                              str(stiff.fixture(speed, "events.json").relative_to(ROOT)),
                              "--max-iterations", "100"],
                "replay": False, "detail": True, "design": "committed rung", "speed": speed})
    issue = next(c for c in cases if c["tag"] == "stiff.screen_6_64_11")
    # The issue's data set is also a committed fixture: the heavy test of the fit that names its
    # subject (`crates/mantra-fit/tests/conditional_hessian_audit.rs`) reads it.
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_bytes((ROOT / issue["arguments"][1]).read_text().encode())
    issue["label"] = f"{SEED_11}, Laplace, 30 iterations (the issue's fit)"
    issue["oracle_subjects"] = "lowest"
    for suffix, label, flags, replayed in [
            ("i100", "Laplace, 100 iterations", ["--max-iterations", "100"], True),
            ("n3", "3 nodes per dimension, 100 iterations",
             ["--max-iterations", "100", "--agq-nodes", "3"], False),
            ("n5", "5 nodes per dimension", ["--agq-nodes", "5"], False)]:
        cases.append({**issue, "tag": f"{issue['tag']}.{suffix}", "label": f"{SEED_11}, {label}",
                      "arguments": issue["arguments"] + flags, "replay": replayed,
                      "oracle_descent": suffix == "i100",
                      "oracle_subjects": "lowest" if suffix != "n3" else None})
    # Two converged fits of the same design, as the oracle's controls.
    for tag in ("stiff.screen_6_64_22", "stiff.screen_6_1_11"):
        next(c for c in cases if c["tag"] == tag)["oracle_subjects"] = "lowest"
    return cases


def written_corpus():
    directory = SCRATCH / "corpus"
    tool("write", directory, "--replicates", REPLICATES)
    return directory, json.loads((directory / "corpus.json").read_text())


def ravine_cases(directory):
    model = str((directory / "ravine.start.model.json").relative_to(ROOT))
    events = str((directory / "ravine.events.json").relative_to(ROOT))
    cases = []
    for tag, label, flags in [
            ("bfgs_n3", "bfgs, 3 nodes per dimension, 32 iterations (issue #268's descent)",
             ["--optimizer", "bfgs", "--agq-nodes", "3", "--max-iterations", "32"]),
            ("rtr_n3", "rtr, 3 nodes per dimension",
             ["--agq-nodes", "3", "--max-iterations", "100"]),
            ("rtr_laplace", "rtr, Laplace", ["--max-iterations", "100"]),
            ("bfgs_laplace", "bfgs, Laplace", ["--optimizer", "bfgs", "--max-iterations", "100"])]:
        cases.append({"corpus": "ravine", "tag": f"ravine.{tag}", "label": label, "command": "fit",
                      "arguments": [model, events, *flags], "replay": True, "detail": True})
    return cases


def calibration_cases(directory, description):
    cases = []
    for scenario in description["calibration"]:
        model = str((directory / f"calibration/{scenario['name']}.start.model.json")
                    .relative_to(ROOT))
        for replicate in range(scenario["replicates"]):
            events = str((directory / f"calibration/{scenario['name']}.{replicate:04}.events.json")
                         .relative_to(ROOT))
            detail = replicate < CALIBRATION_DETAIL
            cases.append({
                "corpus": "calibration", "tag": f"calibration.{scenario['name']}.{replicate:04}",
                "label": f"{scenario['name']} {replicate}", "command": "fit",
                "arguments": [model, events, "--max-iterations", "200"], "threads": 1,
                "scenario": scenario["name"], "replay": detail, "detail": False,
                "oracle_subjects": "all" if detail else None})
    return cases


def recipe_cases():
    cases = []
    harvested = execution_invariance.harvest(ROOT)
    extra = {name: arguments for name, arguments in execution_invariance.EXTRA.items()}
    for name, arguments in {**harvested, **extra}.items():
        if arguments[0] not in FIT_COMMANDS:
            continue
        kept, skip = [], False
        for argument in arguments[1:]:
            if skip:
                skip = False
            elif argument in execution_invariance.OUTPUT_FLAGS:
                skip = True
            elif argument != "--overwrite":
                kept.append(argument)
        cases.append({"corpus": "recipe", "tag": "recipe." + name.replace("/", "_").replace("#", "_"),
                      "label": name, "command": arguments[0], "arguments": kept, "replay": True,
                      "detail": True})
    return cases


def structured_cases():
    oral = "fixtures/one_compartment_oral.events.json"
    mixture = "validation/population_mixture/fixtures"
    listed = [
        ("fit-occasion", "occasion (oral, formulation IOV)",
         ["fixtures/one_compartment_oral_iov_formulation.model.json",
          "fixtures/one_compartment_oral_iov.events.json", "--max-iterations", "100"]),
        ("fit-group-occasion", "group over occasions (IV bolus)",
         ["fixtures/one_compartment_iv_bolus_group_iov.model.json",
          "fixtures/one_compartment_iv_bolus_group_iov.events.json", "--max-iterations", "50"]),
        ("fit-group", "group only (IV bolus)",
         ["fixtures/one_compartment_iv_bolus_group_only.model.json",
          "fixtures/one_compartment_iv_bolus_group_iov.events.json", "--max-iterations", "50"]),
        ("fit", "mixture, two classes, fitted weights",
         [f"{mixture}/two_class_recovery_fit_weights.model.json", oral, "--max-iterations", "100",
          "--optimizer", "joint-simultaneous"]),
    ]
    return [{"corpus": "structured", "tag": f"structured.{index}", "label": label,
             "command": command, "arguments": arguments, "replay": True, "detail": True}
            for index, (command, label, arguments) in enumerate(listed)]


# ---- run ---------------------------------------------------------------------------------------

def lowest_subjects(row, count=3):
    """The `count` most nearly singular subjects and the `count` around the median."""
    ordered = sorted(row["blocks"], key=lambda b: b["eigenvalue"])
    middle = len(ordered) // 2
    chosen = ordered[:count] + ordered[middle - count // 2:middle - count // 2 + count]
    return list(dict.fromkeys(b["block"] for b in chosen))


def measure(case):
    row, report = run_fit(case)
    result = {key: case[key] for key in ("corpus", "tag", "label", "command", "scenario", "design",
                                         "speed", "seed") if key in case}
    result["arguments"] = [a for a in case["arguments"] if not a.startswith(str(SCRATCH))]
    if not row["finished"]:
        return {**result, **row}
    if case.get("replay"):
        result["replay"] = replay(case, row)
    if case.get("oracle_descent"):
        result["oracle_descent"] = descent_oracle(case, row)
    if case.get("oracle_subjects") and "terms" in row:
        subjects = None if case["oracle_subjects"] == "all" else lowest_subjects(row)
        result["oracle"] = oracle(case, row, report, subjects)
    return compact({**result, **keep(row, case.get("detail"))})


def audit_cost(cases):
    """The audit's own pass beside one population evaluation, at the start model, one thread."""
    rows = []
    for tag in ("stiff.rung_64_model", "recipe.recipe_fit_basic.simple_population_fit",
                "calibration.weak_sparse.0000"):
        case = next((c for c in cases if c["tag"] == tag), None)
        if case is None:
            continue
        out = SCRATCH / "cost" / f"{tag}.json"
        tool("cost", ROOT / case["arguments"][0], ROOT / case["arguments"][1], out)
        rows.append({"fit": case["label"], "tag": tag, **json.loads(out.read_text())})
    return rows


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    directory, description = written_corpus()
    builders = {"stiff": stiff_cases, "ravine": lambda: ravine_cases(directory),
                "calibration": lambda: calibration_cases(directory, description),
                "recipe": recipe_cases, "structured": structured_cases}
    wanted = ONLY.split(",") if ONLY else list(builders)
    cases = [case for name in wanted for case in builders[name]()]
    began = time.time()
    # Small fits run several at once on one thread each; the others take every core in turn.
    small = [c for c in cases if c.get("threads") == 1]
    large = [c for c in cases if c.get("threads") != 1]
    fits = []
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        fits += pool.map(measure, small)
    for case in large:
        fits.append(measure(case))
        print(f"{time.time() - began:7.0f}s  {case['tag']}", file=sys.stderr)
    order = {case["tag"]: index for index, case in enumerate(cases)}
    fits.sort(key=lambda fit: order[fit["tag"]])
    head = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                          cwd=ROOT).stdout.strip()
    report = {"issue": 271, "head": head, "list_all_threshold": float(LIST_ALL),
              "corpus": {**description, "replicates": REPLICATES,
                         "calibration_detail": CALIBRATION_DETAIL, "corpora": wanted,
                         # What the issue's data set was simulated from.
                         "stiff_truth_64x": {"parameters": {**stiff.true_values(64),
                                                            "SIG_PROP": stiff.RESIDUAL},
                                             "variance": stiff.OMEGA}},
              "fits": fits, "audit_cost": audit_cost(cases),
              "wall_seconds": round(time.time() - began)}
    if ONLY:
        # A partial run is a development aid; only the whole corpus is committed.
        (SCRATCH / f"study.{ONLY.replace(',', '_')}.json").write_bytes(json.dumps(report).encode())
        return
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_bytes((json.dumps(report, separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    main()
