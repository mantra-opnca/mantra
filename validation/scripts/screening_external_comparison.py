#!/usr/bin/env python3
"""The population screening campaign's external comparison at commensurate points (issue #50,
the protocol's sixth amendment): what an established tool says of the fits the screening read.

Two arms, each reported for what it is and never pooled with the campaign's own numbers:

- **FeRx, the same objective at the same point.** FeRx's exact one-node Laplace objective
  (`laplace_exact_hessian_n1`, the harness of `validation/ferx/`) is evaluated at every fitted
  candidate's own optimum, on the same subjects, and compared with the `LaplaceContinuous` value
  the candidate's fit reports, under the fixed-point gate's tolerance for a summed objective
  (`validation/ferx/tolerances.json`, `objective_total`). For every pair of fitted candidates the
  two tools' objective margins and whether each is ahead by the policy's margin (3.84) are
  compared. A candidate FeRx cannot express at this port (a structure or an expression outside
  the mapping) is `unsupported_by_name`, in the denominator.
- **nlmixr2, a different estimator.** Every fitted candidate is refitted by nlmixr2's FOCEI
  from the candidate's own starting values, and the likelihood-only rule (the lowest objective,
  preferred where ahead of every other by the margin, in units of the FOCEI -2 log-likelihood
  over two) is compared with the campaign's `objective_only/1` outcome on the same replicate:
  an agreement rate with every difference listed. FOCEI is not `LaplaceContinuous`; no parity
  is claimed.

The replicates are the campaign's own: the first two at the full tier's highest information
level of every scenario but the transit one (neither tool carries a transit-absorption kernel
at this port), the censored one (the port writes observed records only) and the two covariate
ones (the port writes no covariate record). A candidate the
port cannot express (a generic_ode, a covariate expression, occasion effects) is
`unsupported_by_name`, in the denominator. The draws are keyed by scenario, replicate, subject and the events' fingerprint,
so a scratch run of those cells reproduces the campaign's populations and fits byte for byte.

    python3 validation/scripts/screening_external_comparison.py [ROOT] [--replicates 2]
        [--scratch DIR] [--keep-scratch] [--skip-nlmixr2]

Writes `validation/population_screening/reports/external_comparison.json`, stamped. Nothing of
either tool's raw output is checked in.
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = Path("validation") / "population_screening"
SCHEMA = "mantra.population-screening-external/v1"
LOG2PI = math.log(2 * math.pi)
# A refit whose objective, with nlmixr2's dropped `0.5 n log(2 pi)` added back, is further than this
# from MANTRA's own optimum on the same candidate is not the same likelihood fitted. Chosen after the
# first full runs of this comparison, and stated as such: there FOCEI and the Laplace objective
# differed by at most 22 nats on every refit that fitted, and nlmixr2's proportional-only refits on
# concentrations near 1e-6 sat 1100 to 3800 nats below, two of them at their starting values.
COMMENSURATE_GAP_NATS = 100.0
EXCLUDED = {
    "absorption_truth_transit": "neither FeRx nor nlmixr2 carries a transit-absorption kernel at this port",
    # The port writes observed records only: a censored record would be dropped from the external
    # tools' data while MANTRA scores its tail, and the two objectives would be of different data.
    "blq_censored_1cmt": "the port writes observed records only, so a censored record would be dropped from the external data while MANTRA scores it through the likelihood's tail",
    "covariate_wt_on_cl": "the port writes no covariate record, so a weight effect cannot reach either tool",
    "covariate_weak_effect": "the port writes no covariate record, so a weight effect cannot reach either tool",
}
STRUCTURES = {
    # MANTRA component -> (FeRx pk call, nlmixr2 structure, parameter ids in the call's order)
    ("one_compartment_linear", "iv_bolus"): ("one_cpt_iv(cl=CL, v=V)", "one_cpt_iv", ["CL", "V"]),
    ("one_compartment_linear", "extravascular_first_order"): ("one_cpt_oral(cl=CL, v=V, ka=Ka)", "one_cpt_oral", ["CL", "V", "Ka"]),
    ("mammillary_linear", 1): ("two_cpt_iv(cl=CL, v1=V, q=Q, v2=VP)", "two_cpt_iv", ["CL", "V", "Q", "VP"]),
    ("mammillary_linear", 2): ("three_cpt_iv(cl=CL, v1=V, q2=Q, v2=VP, q3=Q2, v3=VP2)", "three_cpt_iv", ["CL", "V", "Q", "VP", "Q2", "VP2"]),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--scratch", default=None)
    parser.add_argument("--keep-scratch", action="store_true")
    parser.add_argument("--skip-nlmixr2", action="store_true")
    parser.add_argument("--scenarios", default=None, help="a comma-separated subset, for a trial; the report says so")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


class Unsupported(Exception):
    pass


def structure_of(package):
    model = package["scientific_model"]
    components = model["components"]
    if len(components) != 1:
        raise Unsupported(f"{len(components)} components")
    c = components[0]
    if c["kind"] == "one_compartment_linear":
        key = (c["kind"], c.get("administration"))
        ids = {"CL": c["clearance"], "V": c["volume"]}
        if c.get("administration") == "extravascular_first_order":
            ids["Ka"] = c["absorption_rate"]
    elif c["kind"] == "mammillary_linear":
        if c.get("dosing", {}).get("route") != "iv_bolus":
            raise Unsupported(f"mammillary dosing {c.get('dosing')}")
        peripherals = c.get("peripherals", [])
        key = (c["kind"], len(peripherals))
        ids = {"CL": c["central_clearance"], "V": c["central_volume"]}
        for k, p in enumerate(peripherals):
            ids["Q" if k == 0 else f"Q{k + 1}"] = p["clearance"]
            ids["VP" if k == 0 else f"VP{k + 1}"] = p["volume"]
    else:
        raise Unsupported(f"component {c['kind']}")
    if key not in STRUCTURES:
        raise Unsupported(f"structure {key}")
    return key, ids


def individual_binding(model, individual_id):
    """`(fixed id, effect id or None)` for an individual parameter `fixed * exp(eta)` or `fixed`."""
    ind = next(i for i in model["individual_parameters"] if i["id"] == individual_id)
    e = ind["expression"]
    if e.get("op") == "fixed":
        return e["id"], None
    if e.get("op") == "multiply" and len(e.get("args", [])) == 2:
        a, b = e["args"]
        if a.get("op") == "fixed" and b.get("op") == "exp" and b["arg"].get("op") == "random_effect":
            return a["id"], b["arg"]["id"]
    raise Unsupported(f"individual {individual_id} is not fixed * exp(eta)")


def residual_of(model):
    endpoints = model["endpoints"]
    if len(endpoints) != 1:
        raise Unsupported(f"{len(endpoints)} endpoints")
    lk = endpoints[0]["likelihood"]
    kind = lk["kind"]
    if kind not in ("additive_normal", "proportional_normal", "combined_normal"):
        raise Unsupported(f"likelihood {kind}")
    return kind, lk.get("sigma_add"), lk.get("sigma_prop")


def covariance_of(block):
    if block.get("covariance"):
        return block["covariance"]
    factor = block["covariance_cholesky"]
    n = len(factor)
    return [[sum(factor[i][k] * factor[j][k] for k in range(min(len(factor[i]), len(factor[j])))) for j in range(n)] for i in range(n)]


def port(package):
    """The candidate's package as both tools take it, or an `Unsupported` reason."""
    model = package["scientific_model"]
    key, ids = structure_of(package)
    values = {p["id"]: p["value"] for p in model["parameters"]}
    pk_call, structure, order = STRUCTURES[key]
    theta, etas = {}, {}
    for slot in order:
        fixed, effect = individual_binding(model, ids[slot])
        theta[slot] = values[fixed]
        if effect is not None:
            etas[slot] = effect
    blocks = model["random_effects"]
    if len(blocks) > 1:
        raise Unsupported(f"{len(blocks)} random-effect blocks")
    effects = blocks[0]["effects"] if blocks else []
    covariance = covariance_of(blocks[0]) if blocks else []
    if set(effects) != set(etas.values()):
        raise Unsupported("random effects outside the structural parameters")
    # Omega in the order of the structural slots that carry an effect.
    slots = [s for s in order if s in etas]
    index = {e: i for i, e in enumerate(effects)}
    omega = [[covariance[index[etas[a]]][index[etas[b]]] for b in slots] for a in slots]
    kind, add, prop = residual_of(model)
    return {
        "structure": structure, "pk_call": pk_call, "order": order, "theta": theta,
        "etas": [{"parameter": s, "effect": etas[s]} for s in slots], "omega": omega,
        "error": {"kind": kind, "add": values.get(add), "prop": values.get(prop)},
    }


def ferx_model(ported):
    lines = ["# generated by screening_external_comparison.py from a screened candidate's fitted package", "", "[parameters]"]
    for slot in ported["order"]:
        v = ported["theta"][slot]
        lines.append(f"  theta TV{slot}({v:.17g}, {v * 1e-3:.17g}, {v * 1e3:.17g})")
    etas = ported["etas"]
    omega = ported["omega"]
    n = len(etas)
    off = any(omega[i][j] != 0 for i in range(n) for j in range(i))
    if n and not off:
        for i, e in enumerate(etas):
            lines.append(f"  omega ETA_{e['parameter']} ~ {omega[i][i]:.17g}")
    elif n:
        names = ", ".join(f"ETA_{e['parameter']}" for e in etas)
        rows = [", ".join(f"{omega[i][j]:.17g}" for j in range(i + 1)) for i in range(n)]
        lines.append(f"  block_omega ({names}) = [")
        lines.extend(f"    {r}," if k < n - 1 else f"    {r}" for k, r in enumerate(rows))
        lines.append("  ]")
    err = ported["error"]
    sigmas = []
    if err["kind"] in ("proportional_normal", "combined_normal"):
        lines.append(f"  sigma PROP_ERR ~ {err['prop']:.17g} (sd)")
        sigmas.append(err["prop"])
    if err["kind"] in ("additive_normal", "combined_normal"):
        lines.append(f"  sigma ADD_ERR ~ {err['add']:.17g} (sd)")
        sigmas.append(err["add"])
    lines += ["", "[individual_parameters]"]
    with_eta = {e["parameter"] for e in etas}
    for slot in ported["order"]:
        lines.append(f"  {slot} = TV{slot} * exp(ETA_{slot})" if slot in with_eta else f"  {slot} = TV{slot}")
    lines += ["", "[structural_model]", f"  pk {ported['pk_call']}", "", "[error_model]"]
    error = {"additive_normal": "additive(ADD_ERR)", "proportional_normal": "proportional(PROP_ERR)",
             "combined_normal": "combined(PROP_ERR, ADD_ERR)"}[err["kind"]]
    lines += [f"  DV ~ {error}", "", "[fit_options]", "  method     = laplace", "  n_agq      = 1", "  maxiter    = 1", "  covariance = false", ""]
    point = {"theta": [ported["theta"][s] for s in ported["order"]], "omega": omega, "sigma": sigmas, "eta": "mode", "agq_nodes": []}
    return "\n".join(lines), point


def events_csv(events, path):
    """The replicate's events as the FeRx and nlmixr2 data file; returns the observation count."""
    n_obs = 0
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "TIME", "DV", "EVID", "AMT", "CMT", "RATE", "MDV"])
        for r in events["records"]:
            sid = r["subject"]
            if r["kind"] == "dose":
                writer.writerow([sid, r["time"], ".", 1, r["amount"], 1, 0, 1])
            elif r["kind"] == "observation":
                writer.writerow([sid, r["time"], r["value"], 0, ".", 1, 0, 0])
                n_obs += 1
            else:
                raise Unsupported(f"record kind {r['kind']}")
    return n_obs


def run_json(cmd, cwd):
    out = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-1500:])
    return json.loads(out.stdout)


def ferx_evaluate(root, ferx_bin, model_text, data_csv, point, scratch, tag, n_obs):
    model_path = scratch / f"{tag}.ferx"
    model_path.write_bytes((model_text).encode())
    point_path = scratch / f"{tag}.point.json"
    point_path.write_bytes((json.dumps(point)).encode())
    out = run_json([ferx_bin, model_path, data_csv, point_path], root)
    objective = next(o for o in out["objectives"] if o["objective_id"] == "laplace_exact_hessian_n1")
    value = objective["value_jitter_removed"] if objective.get("value_jitter_removed") is not None else objective["value"]
    subjects = out["subjects"]
    return {
        "objective": value + 0.5 * n_obs * LOG2PI,
        "normalization_offset": 0.5 * n_obs * LOG2PI,
        "jitter_removed": objective.get("value_jitter_removed") is not None,
        "subjects": len(subjects),
        "modes_converged": sum(1 for s in subjects if s["mode"].get("converged")),
    }


def unit_of(report):
    """Each candidate's decision unit as the policies form it: a declared equivalence class is one
    unit (`class:<id>`), any other candidate its own."""
    out = {}
    for cid, evidence in report["decisions"]["ledger"]["candidates"].items():
        cls = evidence.get("equivalence_class")
        out[cid] = f"class:{cls}" if cls else cid
    return out


def likelihood_only(objectives, margin, units):
    """The likelihood-only rule as `objective_only/1` decides it, on the campaign's units: a unit's
    objective is its best converged member's, in log-likelihood units; the leading unit is
    preferred where it is ahead of every other by the margin, else the units within the margin
    are plausible alternatives."""
    by_unit = {}
    for cid, value in objectives.items():
        u = units[cid]
        by_unit[u] = min(value, by_unit.get(u, float("inf")))
    ranked = sorted(by_unit.items(), key=lambda kv: (kv[1], kv[0]))
    leader, best = ranked[0]
    within = [u for u, v in ranked[1:] if v - best < margin]
    if within:
        return {"outcome": "plausible_alternatives", "leader": leader, "retained": sorted([leader] + within)}
    return {"outcome": "preferred", "leader": leader, "retained": [leader]}


def baseline_outcome(report, units):
    """`objective_only/1`'s outcome on the same report, in units."""
    baseline = next(b for b in report["decisions"]["baselines"] if b["policy"]["id"] == "objective_only")
    outcome = baseline["outcome"]
    to_units = lambda ids: sorted({units[i] for i in ids})  # noqa: E731
    if outcome["outcome"] == "preferred":
        return {"outcome": "preferred", "leader": units[outcome["candidates"][0]], "retained": to_units(outcome["candidates"])}
    if outcome["outcome"] == "plausible_alternatives":
        leader = outcome.get("leader")
        members = ([leader] if leader else []) + outcome["alternatives"]
        return {"outcome": "plausible_alternatives", "leader": units[leader] if leader else None, "retained": to_units(members)}
    return {"outcome": "geometrically_indeterminate", "leader": None, "retained": to_units(outcome.get("retained", []))}


def diagnose(root, ferx_bin, mantra_bin, model_text, point, fitted_path, events_path, data_csv, events, ported, scratch, tag):
    """Why FeRx's objective differs at a candidate: its own mode search, and the subjects whose
    conditional objective differs between the tools at the same point (MANTRA's modes), each
    with its smallest observation and the proxy `(sigma_prop y_min)^2 + sigma_add^2` of its
    smallest residual variance, beside FeRx's variance floor `1e-12`."""
    mantra = run_json([mantra_bin, fitted_path, events_path, "mode"], root)
    at = dict(point, eta={s["subject"]: s["mode"]["eta"] for s in mantra["subjects"]})
    model_path = scratch / f"{tag}.diag.ferx"
    model_path.write_bytes(model_text.encode())
    point_path = scratch / f"{tag}.diag.point.json"
    point_path.write_bytes(json.dumps(at).encode())
    ferx = run_json([ferx_bin, model_path, data_csv, point_path], root)
    by_id = {str(s["subject"]): s for s in ferx["subjects"]}
    smallest = {}
    for r in events["records"]:
        if r["kind"] == "observation":
            smallest[r["subject"]] = min(abs(r["value"]), smallest.get(r["subject"], float("inf")))
    err = ported["error"]
    differing = []
    for s in mantra["subjects"]:
        f = by_id[str(s["subject"])]
        offset = 0.5 * (f["n_obs"] + len(s["mode"]["eta"])) * LOG2PI
        difference = s["mode"]["q"] - (f["q"] + offset)
        if abs(difference) > 1e-6 * (1.0 + abs(s["mode"]["q"])):
            y = smallest.get(s["subject"])
            proxy = ((err["prop"] or 0.0) * y) ** 2 + (err["add"] or 0.0) ** 2 if y is not None else None
            differing.append({"subject": s["subject"], "q_difference": difference, "smallest_observation": y,
                              "proxy_smallest_variance": proxy})
    return {"subjects": len(mantra["subjects"]), "differing_at_the_same_point": differing,
            "below_ferx_variance_floor": sum(1 for d in differing if d["proxy_smallest_variance"] is not None and d["proxy_smallest_variance"] < 1e-12)}


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    protocol = json.loads((layer / "protocol.json").read_text())
    campaign = json.loads((layer / "reports" / "study.json").read_text())
    binary = root / "target" / "release" / "examples" / "population_screening_study"
    ferx_bin = root / "validation" / "ferx" / "harness" / "target" / "release" / "ferx-fixed-point"
    mantra_bin = root / "target" / "release" / "examples" / "ferx_fixed_point"
    for path in (binary, ferx_bin, mantra_bin):
        if not path.exists():
            sys.exit(f"{path} is not built")
    tolerance = json.loads((root / "validation" / "ferx" / "tolerances.json").read_text())["tolerances"]["objective_total"]
    ferx_commit = json.loads((root / "validation" / "ferx" / "manifest.json").read_text())["upstream"]["commit"]
    margin = protocol["request"]["objective_margin"]
    tier = protocol["tiers"]["full"]
    information = max(tier["information"], key=lambda i: (i["subjects"] * i["samples"], i["subjects"]))
    scenarios = [s for s in tier["scenarios"] if s not in EXCLUDED]
    if args.scenarios:
        scenarios = [s for s in scenarios if s in args.scenarios.split(",")]
    scratch = Path(args.scratch) if args.scratch else Path(tempfile.mkdtemp(prefix="screening-external-"))
    scratch.mkdir(parents=True, exist_ok=True)
    scratch_protocol = json.loads(json.dumps(protocol))
    scratch_protocol["tiers"]["full"] = {"replicates": args.replicates, "information": [information], "scenarios": scenarios}
    protocol_path = scratch / "protocol.json"
    protocol_path.write_bytes((json.dumps(scratch_protocol, indent=1) + "\n").encode())
    dump = scratch / "dump"
    started = time.time()
    subprocess.run([str(binary), "--mode", "full", "--protocol", str(protocol_path), "--output", str(scratch / "study.json")],
                   cwd=root, env=dict(os.environ, MANTRA_SCREENING_STUDY_DUMP=str(dump)), check=True)
    slice_seconds = time.time() - started
    records = []
    tool_versions = {"ferx_core_commit": ferx_commit, "nlmixr2": None, "rxode2": None, "r": None}
    for scenario in scenarios:
        for replicate in range(args.replicates):
            stem = f"{scenario}_{information['subjects']}x{information['samples']}_{replicate}"
            report = json.loads((dump / f"{stem}.json").read_text())
            events = json.loads((dump / f"{stem}.events.json").read_text())
            data_csv = scratch / f"{stem}.csv"
            n_obs = events_csv(events, data_csv)
            record = {"scenario": scenario, "replicate": replicate, "information": information, "n_obs": n_obs,
                      "request_hash": report["request_hash"], "candidates": [], "pairs": [], "nlmixr2": None}
            fitted = [r for r in report["ledger"] if r["stages"]["objective"].get("output")]
            ported_by_id = {}
            for r in fitted:
                cid = r["candidate_id"]
                output = r["stages"]["objective"]["output"]
                entry = {"candidate": cid, "tuple": r["axes"], "mantra_objective": output["fit"]["objective"],
                         "mantra_converged": output["fit"]["converged"], "ferx": None, "unsupported_by_name": None}
                try:
                    package = json.loads((dump / stem / "candidates" / f"{cid}.fitted.model.json").read_text())
                    ported = port(package)
                    ported_by_id[cid] = (ported, package)
                    text, point = ferx_model(ported)
                    ferx = ferx_evaluate(root, ferx_bin, text, data_csv, point, scratch, f"{stem}_{cid.replace(':', '_')}", n_obs)
                    difference = ferx["objective"] - entry["mantra_objective"]
                    ferx["difference"] = difference
                    ferx["within_tolerance"] = abs(difference) <= tolerance["atol"] + tolerance["rtol"] * abs(entry["mantra_objective"])
                    if not ferx["within_tolerance"]:
                        fitted_path = dump / stem / "candidates" / f"{cid}.fitted.model.json"
                        ferx["diagnosis"] = diagnose(root, ferx_bin, mantra_bin, text, point, fitted_path, dump / f"{stem}.events.json",
                                                     data_csv, events, ported, scratch, f"{stem}_{cid.replace(':', '_')}")
                        rates = [ported["theta"][k] / ported["theta"]["V"] for k in ported["theta"] if k.startswith("Q")]
                        ferx["diagnosis"]["largest_exchange_rate_per_h"] = max(rates) if rates else None
                    entry["ferx"] = ferx
                except Unsupported as e:
                    entry["unsupported_by_name"] = str(e)
                except RuntimeError as e:
                    entry["ferx"] = {"error": str(e)[-600:], "within_tolerance": False}
                record["candidates"].append(entry)
            evaluated = [c for c in record["candidates"] if c["ferx"] and "objective" in c["ferx"]]
            for i, a in enumerate(evaluated):
                for b in evaluated[i + 1:]:
                    m = b["mantra_objective"] - a["mantra_objective"]
                    f = b["ferx"]["objective"] - a["ferx"]["objective"]
                    record["pairs"].append({"a": a["candidate"], "b": b["candidate"], "mantra_margin": m, "ferx_margin": f,
                                            "mantra_ahead": m >= margin or m <= -margin, "ferx_ahead": f >= margin or f <= -margin,
                                            "same_verdict": (m >= margin) == (f >= margin) and (m <= -margin) == (f <= -margin)})
            if not args.skip_nlmixr2:
                refits = {}
                for cid, (ported, package) in ported_by_id.items():
                    initial = json.loads((dump / stem / "candidates" / f"{cid}.model.json").read_text())
                    spec = port(initial)
                    spec["id"] = cid
                    spec_path = scratch / f"{stem}_{cid.replace(':', '_')}.nlmixr2.json"
                    spec_path.write_bytes((json.dumps(spec)).encode())
                    out_path = scratch / f"{stem}_{cid.replace(':', '_')}.nlmixr2.out.json"
                    result = subprocess.run(["Rscript", str(root / "validation" / "scripts" / "screening_nlmixr2_refit.R"), str(spec_path), str(data_csv), str(out_path)],
                                            cwd=root, capture_output=True, text=True)
                    if result.returncode != 0 or not out_path.exists():
                        refits[cid] = {"error": result.stderr[-800:], "converged": False}
                        continue
                    refit = json.loads(out_path.read_text())
                    refit.pop("model_text", None)
                    # A fit that returns its starting values has not fitted, whatever its message
                    # says (nlmixr2's FOCEI on a proportional-only error with concentrations near
                    # 1e-6 exits "normally" from bobyqa without moving).
                    estimates = refit.get("estimates") or {}
                    unmoved = bool(spec["theta"]) and all(
                        abs(estimates.get(f"t{p.lower()}", float("nan")) - math.log(v)) < 1e-8 for p, v in spec["theta"].items())
                    if refit.get("converged") and unmoved:
                        refit["converged"] = False
                        refit["failure"] = "returned its starting values"
                    refit["objective_gap_to_mantra_after_constant"] = (
                        refit["objf"] / 2.0 + 0.5 * n_obs * LOG2PI - next(c["mantra_objective"] for c in record["candidates"] if c["candidate"] == cid)
                        if refit.get("objf") is not None else None)
                    gap = refit["objective_gap_to_mantra_after_constant"]
                    if refit.get("converged") and gap is not None and abs(gap) > COMMENSURATE_GAP_NATS:
                        refit["converged"] = False
                        refit["failure"] = f"objective {gap:+.0f} nats from MANTRA's optimum: not the same likelihood fitted"
                    refits[cid] = refit
                    for key, field in (("nlmixr2", "nlmixr2_version"), ("rxode2", "rxode2_version"), ("r", "r_version")):
                        if refit.get(field):
                            tool_versions[key] = refit[field]
                converged = {cid: r["objf"] / 2.0 for cid, r in refits.items() if r.get("converged") and r.get("objf") is not None}
                units = unit_of(report)
                campaign_outcome = baseline_outcome(report, units)
                external = likelihood_only(converged, margin, units) if converged else None
                # A replicate whose candidates did not all reach nlmixr2 (a candidate the port refuses by
                # name) is not comparable: the likelihood-only rule over the ported subset alone would
                # name a leader among fewer candidates than the campaign compared.
                unported = [c for c in record["candidates"] if c["unsupported_by_name"]]
                comparable = len(converged) == len(refits) and len(refits) > 0 and not unported
                record["nlmixr2"] = {
                    "refits": refits,
                    "fits_converged": len(converged), "fits_failed": len(refits) - len(converged),
                    "comparable": comparable,
                    "unsupported_by_name": [c["candidate"] for c in unported],
                    "likelihood_only": external if comparable else None,
                    "campaign_objective_only": campaign_outcome,
                    "agrees": comparable and external["outcome"] == campaign_outcome["outcome"]
                    and external["leader"] == campaign_outcome["leader"] and sorted(external["retained"]) == sorted(campaign_outcome["retained"]),
                    "same_leader": comparable and external["leader"] == campaign_outcome["leader"],
                }
            records.append(record)
    candidates = [c for r in records for c in r["candidates"]]
    pairs = [p for r in records for p in r["pairs"]]
    evaluated = [c for c in candidates if c["ferx"] and "objective" in c["ferx"]]
    summary = {
        "replicates": len(records),
        "ferx": {
            "candidates": len(candidates),
            "unsupported": sum(1 for c in candidates if c["unsupported_by_name"]),
            "errors": sum(1 for c in candidates if c["ferx"] and "error" in c["ferx"]),
            "within_tolerance": sum(1 for c in evaluated if c["ferx"]["within_tolerance"]),
            "max_abs_difference": max((abs(c["ferx"]["difference"]) for c in evaluated), default=None),
            "modes_converged": sum(c["ferx"]["modes_converged"] for c in evaluated),
            "subjects": sum(c["ferx"]["subjects"] for c in evaluated),
            "pairs": len(pairs),
            "same_margin_verdict": sum(1 for p in pairs if p["same_verdict"]),
            "max_abs_margin_difference": max((abs(p["ferx_margin"] - p["mantra_margin"]) for p in pairs), default=None),
        },
        "nlmixr2": None if args.skip_nlmixr2 else {
            "replicates": len(records),
            "comparable": sum(1 for r in records if r["nlmixr2"] and r["nlmixr2"]["comparable"]),
            "agreements": sum(1 for r in records if r["nlmixr2"] and r["nlmixr2"]["agrees"]),
            "differences": [{"scenario": r["scenario"], "replicate": r["replicate"], "campaign": r["nlmixr2"]["campaign_objective_only"],
                             "nlmixr2": r["nlmixr2"]["likelihood_only"]} for r in records if r["nlmixr2"] and r["nlmixr2"]["comparable"] and not r["nlmixr2"]["agrees"]],
            "not_comparable": [{"scenario": r["scenario"], "replicate": r["replicate"],
                                "failed": sorted(str(next(c["tuple"] for c in r["candidates"] if c["candidate"] == cid)) + ": " + (ref.get("failure") or ref.get("error") or "not converged")
                                                 for cid, ref in r["nlmixr2"]["refits"].items() if not ref.get("converged"))
                                + [str(c["tuple"]) + ": unsupported by name (" + c["unsupported_by_name"] + ")"
                                   for c in r["candidates"] if c["unsupported_by_name"]]}
                               for r in records if r["nlmixr2"] and not r["nlmixr2"]["comparable"]],
            "largest_objective_gap_after_constant_converged": max(
                (abs(ref["objective_gap_to_mantra_after_constant"]) for r in records if r["nlmixr2"]
                 for ref in r["nlmixr2"]["refits"].values() if ref.get("converged") and ref.get("objective_gap_to_mantra_after_constant") is not None), default=None),
            "same_leader": sum(1 for r in records if r["nlmixr2"] and r["nlmixr2"]["same_leader"]),
            "fits_converged": sum(r["nlmixr2"]["fits_converged"] for r in records if r["nlmixr2"]),
            "fits_failed": sum(r["nlmixr2"]["fits_failed"] for r in records if r["nlmixr2"]),
        },
    }
    report = {
        "schema_version": SCHEMA,
        "commensurate_gap_nats": COMMENSURATE_GAP_NATS,
        "campaign_head": campaign.get("head"),
        "campaign_protocol_amendments": len(campaign.get("protocol", {}).get("amendments", [])),
        "selection": {"information": information, "replicates": args.replicates, "scenarios": scenarios, "excluded": EXCLUDED,
                      "subset": args.scenarios is not None},
        "margin": margin,
        "tolerance": {"quantity": "objective_total", **{k: v for k, v in tolerance.items() if not k.startswith("_")}},
        "tools": tool_versions,
        "arms": {
            "ferx": "laplace_exact_hessian_n1 at MANTRA's fitted point, normalized by 0.5 * n_obs * log(2 pi): the same objective at the same point",
            "nlmixr2": "FOCEI refit from the candidate's starting values; the likelihood-only rule on objf / 2 over the campaign's units (a declared class is one unit, its best member's objective) against objective_only/1: a different estimator, labeled, never pooled",
        },
        "slice_seconds": slice_seconds,
        "summary": summary,
        "records": records,
    }
    evidence_provenance.stamp(report, root)
    output = Path(args.output) if args.output else layer / "reports" / "external_comparison.json"
    output.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {output}")
    if not args.keep_scratch and not args.scratch:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
