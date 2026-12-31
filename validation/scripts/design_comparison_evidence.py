#!/usr/bin/env python3
"""Certified comparisons of mantra's population design information with PopED and PFIM (issue #49).

`python3 validation/scripts/design_comparison_evidence.py .` (on demand: `just design-comparison`)
writes, for each case, a translation of the mantra model package and design for the R adapters
(`validation/design_comparison/adapters/*.R`), runs PopED 0.7.0 and PFIM 8.0.1 through them, runs the
real `mantra design-sampling` CLI with the first-order Fisher-Rao information, carries mantra's
information into each tool's parameterization by the exact Jacobian of the map between them, and
compares in order: the FIM at the baseline design, the D-criterion, its gradient in the sampling times
(PopED's `gradofv_xt`), and the optimized designs, each tool's optimum evaluated by mantra too, so a
disagreement is located in the information or in the search. One certificate
(`mantra.design-comparison-certificate/v1alpha1`) per case and tool, validated against its schema.

Cases: the oral one-compartment model with exponential IIV on CL, V and Ka, `N = 24`, a dose of 100
at 0 and four samples in `(0, 24)` h; combined (variance-additive) error with a diagonal Omega
(declared block-diagonal, so neither side estimates a covariance), additive error with a diagonal
Omega, and combined error with a CL-V covariance (PopED only: PFIM declares no IIV covariance for
this model, and the case is refused for it by name).
"""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_provenance  # noqa: E402
from request_targets import covariance, parameter

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/design_comparison"
FIX, REP, ASSETS, REQ = DIR / "fixtures", DIR / "reports", DIR / "assets", DIR / "requests"
TRANS, TOOLS, CERTS = DIR / "translations", DIR / "tool_outputs", DIR / "certificates"
for d in (FIX, REP, ASSETS, REQ, TRANS, TOOLS, CERTS):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
SCHEMA = json.loads((ROOT / "schemas/design-comparison-certificate.schema.json").read_text())
BASELINE = [0.5, 2.0, 6.0, 12.0]
N, DOSE, HORIZON = 24, 100.0, [0.0, 24.0]
# Agreement: a difference within twice the tool's own estimate of its numerical error (the same
# quantity with every finite-difference step ten times larger), never below these floors; an optimum
# within 1e-4 D-efficiency.
FLOOR = {"fim": 1e-7, "criterion": 1e-7, "gradient": 1e-6}
OPTIMUM_EFFICIENCY = 1e-4
STEPS = ["hm1", "hm2", "hlf", "hlg", "hle", "hgd"]
COARSE = {k: 1e-4 for k in STEPS}
HLF_STUDY = [1e-3, 1e-4, 1e-6, 1e-7]


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value, indent=1):
    Path(path).write_bytes((json.dumps(value, indent=indent) + "\n").encode())


# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------

SOURCE = json.loads((ROOT / "validation/design_information/fixtures/oral_combined.model.json").read_text())


def fixture(case):
    m = copy.deepcopy(SOURCE)
    m["scientific_model"]["id"] = f"design-comparison-{case.replace('_', '-')}"
    sm = m["scientific_model"]
    block = sm["random_effects"][0]
    if case in ("combined_diagonal", "additive_diagonal"):
        block["covariance"] = [[0.09, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.25]]
        block["structure"] = {"kind": "block_diagonal", "blocks": [["ETA_CL"], ["ETA_V"], ["ETA_KA"]]}
    if case == "additive_diagonal":
        sm["parameters"] = [p for p in sm["parameters"] if p["id"] != "SIGMA_PROP"]
        for p in sm["parameters"]:
            if p["id"] == "SIGMA_ADD":
                p["value"] = 0.3
        sm["endpoints"][0]["likelihood"] = {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}
    path = FIX / f"{case}.model.json"
    write_json(path, m, indent=2)
    return path, m


def events():
    records = [{"subject": "subject-1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
                "administration": "extravascular", "amount": DOSE}]
    records += [{"subject": "subject-1", "time": t, "order": None, "source_row": i + 1, "kind": "observation",
                 "value": 1.0} for i, t in enumerate(BASELINE)]
    path = FIX / "oral_four.events.json"
    write_json(path, {"schema_version": "mantra.events/v1alpha5",
                      "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}, indent=2)
    return path


# ---------------------------------------------------------------------------------------------
# Translation from the package (every construct checked; anything else refused by name)
# ---------------------------------------------------------------------------------------------

def translate(model):
    sm = model["scientific_model"]
    constructs = []
    (component,) = sm["components"]
    if component["kind"] != "one_compartment_linear" or component.get("administration") != "extravascular_first_order":
        raise SystemExit(f"untranslatable component {component['kind']}")
    constructs.append({"construct": "component one_compartment_linear, extravascular_first_order", "status": "transformed",
                       "detail": "the closed form D ka / (V (ka - CL/V)) (exp(-CL/V t) - exp(-ka t)), bioavailability one "
                                 "(PopED: the adapter's ff; PFIM: library model Linear1FirstOrderSingleDose_kaClV)"})
    values = {p["id"]: p["value"] for p in sm["parameters"]}
    names = {"CL_i": "CL", "V_i": "V", "Ka_i": "Ka"}
    for ip in sm["individual_parameters"]:
        e = ip["expression"]
        fixed, eta = e["args"][0]["id"], e["args"][1]["arg"]["id"]
        if e["op"] != "multiply" or e["args"][1]["op"] != "exp" or fixed != names[ip["id"]]:
            raise SystemExit(f"untranslatable individual parameter {ip['id']}")
        constructs.append({"construct": f"{ip['id']} = {fixed} exp({eta})", "status": "supported",
                           "detail": "exponential IIV (PopED: bpop exp(b) in fg; PFIM: LogNormal)"})
    (block,) = sm["random_effects"]
    omega = np.array(block["covariance"], dtype=float)
    structure = block.get("structure")
    constructs.append({"construct": "Omega " + ("block-diagonal by effect" if structure else "one dense block"),
                       "status": "supported" if structure else "transformed",
                       "detail": "variances d (PopED), omega^2 (PFIM)" if structure else
                       "every covariance estimated, the zero ones too (PopED: covd with notfixed_covd = 1)"})
    lik = sm["endpoints"][0]["likelihood"]
    if lik["kind"] == "combined_normal":
        residual = {"kind": "combined_normal", "sigma_add": values[lik["sigma_add"]], "sigma_prop": values[lik["sigma_prop"]]}
        constructs.append({"construct": "combined_normal error (Var = sigma_add^2 + sigma_prop^2 f^2)", "status": "transformed",
                           "detail": "PopED feps.add.prop on variances sig_prop, sig_add; PFIM Combined2 on SDs"})
    elif lik["kind"] == "additive_normal":
        residual = {"kind": "additive_normal", "sigma": values[lik["sigma_add"]]}
        constructs.append({"construct": "additive_normal error", "status": "transformed",
                           "detail": "PopED feps.add on the variance sig_add; PFIM Constant on the SD"})
    else:
        raise SystemExit(f"untranslatable likelihood {lik['kind']}")
    constructs.append({"construct": "dose 100 extravascular at 0, one group of 24", "status": "supported", "detail": "a = DOSE (PopED), Administration (PFIM)"})
    return {"parameters": {"CL": values["CL"], "V": values["V"], "KA": values["Ka"]}, "omega": omega.tolist(),
            "estimate_covariances": structure is None, "residual": residual, "dose": DOSE, "group_size": N,
            "horizon": HORIZON}, constructs


# ---------------------------------------------------------------------------------------------
# The map between parameterizations
# ---------------------------------------------------------------------------------------------

def mantra_coordinates(model):
    sm = model["scientific_model"]
    values = {p["id"]: p["value"] for p in sm["parameters"]}
    coords = [("log_CL", values["CL"]), ("log_V", values["V"]), ("log_Ka", values["Ka"]), ("log_SIGMA_ADD", values["SIGMA_ADD"])]
    if "SIGMA_PROP" in values:
        coords.append(("log_SIGMA_PROP", values["SIGMA_PROP"]))
    block = sm["random_effects"][0]
    omega = block["covariance"]
    cells = [(a, a) for a in range(3)] if block.get("structure") else [(a, b) for a in range(3) for b in range(a + 1)]
    coords += [(f"omega_log_cholesky_{a}_{b}", omega[a][b]) for a, b in cells]
    return coords, cells, np.array(omega, dtype=float)


def mantra_targets(model):
    """What each of `mantra_coordinates` is, in the same order."""
    sm = model["scientific_model"]
    block = sm["random_effects"][0]
    _, cells, _ = mantra_coordinates(model)
    ids = [i for i in ("CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP") if any(p["id"] == i for p in sm["parameters"])]
    return [parameter(i) for i in ids] + [covariance(block["effects"], a, b) for a, b in cells]


def omega_derivatives(omega, cells):
    """dOmega / d(log-Cholesky coordinate): L L^T with L_aa = exp(c_aa), L_ab = c_ab (a > b)."""
    L = np.linalg.cholesky(omega)
    out = []
    for a, b in cells:
        dL = np.zeros((3, 3))
        dL[a, b] = L[a, a] if a == b else 1.0
        out.append(dL @ L.T + L @ dL.T)
    return out


def tool_map(tool, model, labels):
    """(tool parameter names, their values, J = d tool / d mantra coordinate, the per-parameter map)."""
    coords, cells, omega = mantra_coordinates(model)
    index = {name: i for i, (name, _) in enumerate(coords)}
    assert [c for c, _ in coords] == labels, (labels, coords)
    value = dict(coords)
    dO = omega_derivatives(omega, cells)
    rows = []  # (name, value, gradient over mantra coordinates, map, mantra coordinate)

    def row(name, val, grad, how, coordinate):
        rows.append((name, val, grad, how, coordinate))

    effect = ["CL", "V", "Ka"]
    tool_effect = {"poped": ["CL", "V", "KA"], "pfim": ["Cl", "V", "ka"]}[tool]
    for k, e in enumerate(effect):
        g = np.zeros(len(coords))
        g[index[f"log_{e}"]] = value[f"log_{e}"]
        row(tool_effect[k] if tool == "poped" else f"μ_{tool_effect[k]}", value[f"log_{e}"], g, "exp(c)", f"log_{e}")
    omega_cells = [(a, a) for a in range(3)] + ([(1, 0), (2, 0), (2, 1)] if len(cells) == 6 else [])
    for a, b in omega_cells:
        g = np.array([0.0] * len(coords))
        for (ca, cb), d in zip(cells, dO):
            g[index[f"omega_log_cholesky_{ca}_{cb}"]] = d[a, b]
        if a == b:
            name = f"d_{tool_effect[a]}" if tool == "poped" else f"ω²_{tool_effect[a]}"
        else:
            name = f"D[{a + 1},{b + 1}]"
        coordinate = f"omega_log_cholesky_{a}_{b}"
        row(name, float(omega[a, b]), g, "Omega cell of L L^T (L_aa = exp(c_aa), L_ab = c_ab)", coordinate)
    sig = [("SIGMA_PROP", "sig_prop", "σ_slope_RespPK"), ("SIGMA_ADD", "sig_add", "σ_inter_RespPK")]
    for mantra_name, poped_name, pfim_name in sig:
        c = f"log_{mantra_name}"
        if c not in index:
            continue
        g = np.zeros(len(coords))
        s = value[c]
        if tool == "poped":
            g[index[c]] = 2 * s * s
            row(poped_name, s * s, g, "exp(2c) (a variance)", c)
        else:
            g[index[c]] = s
            row(pfim_name, s, g, "exp(c) (a standard deviation)", c)
    return rows


def ordered_rows(rows, tool_labels):
    by = {r[0]: r for r in rows}
    missing = [t for t in tool_labels if t not in by]
    if missing or len(rows) != len(tool_labels):
        raise SystemExit(f"parameter sets differ: tool {tool_labels}, mapped {[r[0] for r in rows]}")
    return [by[t] for t in tool_labels]


def carry(G, J):
    Ji = np.linalg.inv(J)
    return Ji.T @ G @ Ji


# ---------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------

def run_tool(tool, case, translation, tasks):
    t = dict(translation, tasks=tasks)
    path = TRANS / f"{case}.{tool}.translation.json"
    write_json(path, t)
    out = TOOLS / f"{case}.{tool}.json"
    adapter = DIR / "adapters" / f"{tool}_adapter.R"
    invocation = ["Rscript", rel(adapter), rel(path), rel(out)]
    subprocess.run(invocation, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text()), path, adapter, invocation


def run_mantra(name, model_path, events_path, coords, variant, references):
    targets = mantra_targets(json.loads(Path(model_path).read_text()))
    assert len(targets) == len(coords)
    req = {
        "schema_version": "mantra.experimental-design-request/v1alpha3",
        "information": {"operator": {"kind": "first_order_fisher_rao", "variant": variant},
                        "local_point": {"coordinates": [{"target": t, "natural_value": v} for t, (_, v) in zip(targets, coords)]}},
        "design": {"horizon": {"start": HORIZON[0], "end": HORIZON[1]},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": N,
                               "samples": [{"id": f"s{i + 1}", "time": t} for i, t in enumerate(BASELINE)]}]},
        "search": {"starts": 8, "seed": 20261023, "max_iterations": 300, "gradient_tolerance": 1e-10,
                   "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
        "references": references,
    }
    path = REQ / f"{name}.design-request.json"
    write_json(path, req)
    out = REP / f"{name}.design-report.json"
    subprocess.run([str(MANTRA), "design-sampling", str(model_path), str(events_path), str(path), "--output", str(out)],
                   check=True, cwd=ROOT)
    return json.loads(out.read_text())


def scaled_difference(A, B):
    """max |A_ij - B_ij| / sqrt(A_ii A_jj): scale-free across a matrix whose units differ by entry."""
    d = np.sqrt(np.outer(np.diag(A), np.diag(A)))
    E = np.abs(A - B) / d
    i, j = np.unravel_index(np.argmax(E), E.shape)
    return float(E[i, j]), (int(i), int(j))


def baseline_gradient(report):
    g = dict(report["baseline"]["gradient"])
    return [g[f"g:s{i + 1}"] for i in range(4)]


TOOLS_FOR = {"combined_diagonal": ["poped", "pfim"], "additive_diagonal": ["poped", "pfim"], "combined_correlated": ["poped", "pfim"]}
FIM_TYPES = {"poped": [(0, "first_order_fisher_rao_full", "PopED iFIMCalculationType = 0 (full FIM)",
                        "the FO linearization's Gaussian law N(f(theta, 0), J Omega J^T + R): the full Fisher information, "
                        "dV/dtheta kept in the fixed-effect block and the fixed-variance cross block"),
                       (1, "first_order_fisher_rao_block_diagonal", "PopED iFIMCalculationType = 1 (reduced FIM)",
                        "the same law with the fixed-variance cross block zeroed and dV/dtheta dropped from the "
                        "fixed-effect block (PopED's reduced FIM)")],
             "pfim": [("population", "first_order_fisher_rao_block_diagonal", "PFIM fimType = population",
                       "PFIM's population FIM is block-diagonal: fixed effects from dmu only, variance components from "
                       "dV only, the same convention as mantra's block_diagonal variant")]}
VARIANT = {"first_order_fisher_rao_full": "full", "first_order_fisher_rao_block_diagonal": "block_diagonal"}


def main():
    events_path = events()
    comparison = {}
    figure_rows = []
    for case in ["combined_diagonal", "additive_diagonal", "combined_correlated"]:
        model_path, model = fixture(case)
        translation, constructs = translate(model)
        coords, _, _ = mantra_coordinates(model)
        labels = [c for c, _ in coords]
        semantic = subprocess.run([str(MANTRA), "inspect-model", str(model_path)], check=True, cwd=ROOT,
                                  capture_output=True, text=True)
        source_hash = json.loads(semantic.stdout)["semantic_hash"]
        for tool in TOOLS_FOR[case]:
            cert = {"schema_version": "mantra.design-comparison-certificate/v1alpha1", "case": case,
                    "model": {"source": rel(model_path), "source_semantic_hash": source_hash,
                              "translation_sha256": "", "constructs": list(constructs)},
                    "point": [], "jacobian": {"tool_parameters": [], "mantra_coordinates": labels, "values": []},
                    "information": [], "design": {"group_size": N, "horizon": HORIZON, "dose": DOSE, "baseline_times": BASELINE},
                    "stages": []}
            adapter = DIR / "adapters" / f"{tool}_adapter.R"
            if tool == "pfim" and translation["estimate_covariances"]:
                cert["model"]["constructs"].append({"construct": "IIV covariance CL-V", "status": "rejected",
                    "detail": "PFIM 8.0.1's LogNormal model parameters declare no IIV covariance"})
                cert["refused"] = "PFIM declares no IIV covariance for this model; the case is not approximated"
                cert["tool"] = {"name": "PFIM", "version": "8.0.1", "r_version": "", "adapter": rel(adapter),
                                "adapter_sha256": sha256(adapter), "invocation": [], "settings": {}}
                write_json(CERTS / f"{case}.{tool}.certificate.json", cert)
                comparison[f"{case}.{tool}"] = {"refused": cert["refused"]}
                continue
            tasks = []
            for t, *_ in FIM_TYPES[tool]:
                tasks.append({"id": f"type_{t}", "fim_type": t, "times": BASELINE, "optimize": True, "seed": 20261023})
                if tool == "poped":
                    tasks.append(dict({"id": f"type_{t}_coarse", "fim_type": t, "times": BASELINE, "optimize": False,
                                       "seed": 0}, **COARSE))
            if tool == "poped":
                tasks += [{"id": f"type_0_hlf_{h:g}", "fim_type": 0, "times": BASELINE, "optimize": False, "seed": 0, "hlf": h}
                          for h in HLF_STUDY]
            out, tpath, adapter, invocation = run_tool(tool, case, translation, tasks)
            cert["model"]["translation_sha256"] = sha256(tpath)
            cert["tool"] = {"name": out["tool"], "version": out["version"], "r_version": out["r_version"],
                            "adapter": rel(adapter), "adapter_sha256": sha256(adapter), "invocation": invocation,
                            "settings": out["settings"]}
            first = out["results"][tasks[0]["id"]]
            rows = ordered_rows(tool_map(tool, model, labels), first["labels"])
            J = np.array([r[2] for r in rows])
            cert["point"] = [{"mantra_coordinate": r[4], "mantra_value": float(dict(coords)[r[4]]) if r[4] in dict(coords) else 0.0,
                              "tool_parameter": r[0], "tool_value": float(r[1]), "map": r[3]} for r in rows]
            cert["jacobian"] = {"tool_parameters": [r[0] for r in rows], "mantra_coordinates": labels, "values": J.tolist()}
            log_abs_det_J = float(np.linalg.slogdet(J)[1])
            for k, (fim_type, operator, tool_name, statement) in enumerate(FIM_TYPES[tool]):
                cert["information"].append({"mantra": operator, "tool": tool_name, "statement": statement})
                result = out["results"][f"type_{fim_type}"]
                coarse = out["results"].get(f"type_{fim_type}_coarse")
                F_tool = np.array(result["fim"])
                tool_value = result["ofv"] if tool == "poped" else float(np.log(result["determinant"]))
                optima = ({"poped_optim": (result["optimized_times"], result["optimized_ofv"])} if tool == "poped" else
                          {name: (o["times"], len(rows) * float(np.log(o["d_criterion"])))
                           for name, o in result["optimized"].items()})
                # Each optimum as a reference, its value in mantra's convention: ln det G = ln det F + 2 ln |det J|.
                references = [{"kind": tool, "source": f"{rel(adapter)} ({out['tool']} {out['version']}, {name})",
                               "design": {"id": f"{tool}_{name}", "groups": [{"group": "g", "times": {f"s{i + 1}": t for i, t in enumerate(times)}}]},
                               "criterion_value": value + 2 * log_abs_det_J} for name, (times, value) in optima.items()]
                name = f"{case}.{tool}.{VARIANT[operator]}"
                report = run_mantra(name, model_path, events_path, coords, VARIANT[operator], references)
                assert report["criterion"]["chart_labels"] == labels
                G = np.array(report["baseline"]["worlds"][0]["information"])
                F_mantra = carry(G, J)
                diff, (i, j) = scaled_difference(F_tool, F_mantra)
                # The tool's own error estimate: the same quantity at steps ten times larger.
                own = scaled_difference(F_tool, np.array(coarse["fim"]))[0] if coarse else 0.0
                tol = max(FLOOR["fim"], 2 * own)
                stages = [{"stage": "fim", "information": k, "quantity": f"{tool_name} vs J^-T G J^-1 ({operator}), every entry",
                           "times": BASELINE, "mantra": F_mantra.flatten().tolist(), "tool": F_tool.flatten().tolist(),
                           "difference": diff, "measure": "max_ij |F_tool - F_mantra| / sqrt(F_ii F_jj)",
                           "tolerance": tol, "agrees": diff <= tol,
                           "localization": f"largest at ({rows[i][0]}, {rows[j][0]}); the tool's own error estimate "
                                           f"(its steps x10) is {own:.1e}"}]
                mantra_ln_det = report["baseline"]["value"] - 2 * log_abs_det_J
                d = abs(tool_value - mantra_ln_det)
                own = abs(tool_value - coarse["ofv"]) if coarse else 0.0
                tol = max(FLOOR["criterion"], 2 * own)
                stages.append({"stage": "criterion", "information": k, "quantity": "ln det FIM in the tool's parameterization",
                               "times": BASELINE, "mantra": [mantra_ln_det], "tool": [tool_value],
                               "difference": d, "measure": "absolute", "tolerance": tol, "agrees": d <= tol,
                               "localization": f"the tool's own error estimate is {own:.1e}"})
                gradient = None
                if tool == "poped":
                    gm, gt = np.array(baseline_gradient(report)), np.array(result["gradient"])
                    d = float(np.max(np.abs(gm - gt)) / np.max(np.abs(gm)))
                    own = float(np.max(np.abs(gt - np.array(coarse["gradient"]))) / np.max(np.abs(gm)))
                    tol = max(FLOOR["gradient"], 2 * own)
                    gradient = {"difference": d, "own": own, "coarse_difference":
                                float(np.max(np.abs(gm - np.array(coarse["gradient"]))) / np.max(np.abs(gm)))}
                    stages.append({"stage": "gradient", "information": k,
                                   "quantity": "d ln det FIM / d t_k (chart-invariant: the charts' ln det differ by a constant)",
                                   "times": BASELINE, "mantra": gm.tolist(), "tool": gt.tolist(), "difference": d,
                                   "measure": "max_k |g_tool - g_mantra| / max_k |g_mantra|", "tolerance": tol,
                                   "agrees": d <= tol,
                                   "localization": f"mantra: the exact time derivative; PopED: finite differences (hgd) of a "
                                                   f"finite-difference FIM, own error estimate {own:.1e}; at its steps x10 "
                                                   f"it is {gradient['coarse_difference']:.1e} from mantra's"})
                selected = report["selected"]
                mantra_opt = [selected["design"]["groups"][0]["times"][f"s{i + 1}"] for i in range(4)]
                p = len(rows)
                optimum_rows = {}
                for (opt_name, (times, value)), rc in zip(optima.items(), report["references"]):
                    efficiency = float(np.exp(-rc["selected_minus_reference"] / p))
                    at_tool = rc["evaluation"]["value"] - 2 * log_abs_det_J
                    agrees = rc["selected_minus_reference"] >= -1e-9 and 1 - efficiency <= OPTIMUM_EFFICIENCY
                    gap = abs(at_tool - value)
                    where = (f"mantra's value of the {opt_name} design differs from {out['tool']}'s own by {gap:.1e}: "
                             + ("the information agrees there, so any difference is the search's"
                                if gap <= max(1e-6, 10 * own) else "the information differs there"))
                    stages.append({"stage": "optimum", "information": k,
                                   "quantity": f"D-optimal times: {out['tool']} {opt_name}'s design, its D-efficiency relative to mantra's optimum",
                                   "times": mantra_opt, "mantra": [selected["value"] - 2 * log_abs_det_J] + mantra_opt,
                                   "tool": [value] + list(times), "difference": 1 - efficiency,
                                   "measure": "1 - exp((Phi(tool design) - Phi(mantra design)) / p), on mantra's criterion",
                                   "tolerance": OPTIMUM_EFFICIENCY, "agrees": bool(agrees), "localization": where})
                    optimum_rows[opt_name] = {"times": list(times), "tool_value": value, "mantra_value_at": at_tool,
                                              "efficiency": efficiency, "agrees": bool(agrees),
                                              "max_abs_time_difference": max(abs(a - b) for a, b in zip(mantra_opt, times))}
                    figure_rows.append((f"{case}: {out['tool']} {VARIANT[operator]} ({opt_name})", mantra_opt, list(times)))
                cert["stages"] += stages
                entry = {"tool": out["tool"], "tool_fim": tool_name, "operator": operator, "parameters": p,
                         "fim": {"difference": stages[0]["difference"], "tolerance": stages[0]["tolerance"],
                                 "largest_at": f"({rows[i][0]}, {rows[j][0]})", "agrees": stages[0]["agrees"]},
                         "criterion": {"difference": stages[1]["difference"], "tolerance": stages[1]["tolerance"],
                                       "agrees": stages[1]["agrees"]},
                         "gradient": dict(gradient, tolerance=stages[2]["tolerance"], agrees=stages[2]["agrees"]) if gradient else None,
                         "mantra_optimum_times": mantra_opt, "mantra_optimum_value": selected["value"] - 2 * log_abs_det_J,
                         "optima": optimum_rows}
                if tool == "poped" and fim_type == 0:
                    entry["hlf_study"] = [{"hlf": 1e-5, "difference": diff}] + [
                        {"hlf": h, "difference": scaled_difference(np.array(out["results"][f"type_0_hlf_{h:g}"]["fim"]), F_mantra)[0]}
                        for h in HLF_STUDY]
                    entry["hlf_study"].sort(key=lambda r: -r["hlf"])
                comparison[f"{case}.{tool}.{VARIANT[operator]}"] = entry
            jsonschema.validate(cert, SCHEMA)
            write_json(CERTS / f"{case}.{tool}.certificate.json", cert)
    write_json(REP / "comparison.json", evidence_provenance.stamp(comparison, ROOT))

    style.use()
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(figure_rows) + 1.2))
    for row, (label, m, t) in enumerate(figure_rows):
        ax.scatter(m, [row] * 4, s=40, label="mantra" if row == 0 else None, zorder=3, color=style.TEAL)
        ax.scatter(t, [row] * 4, s=60, marker="x", label="tool" if row == 0 else None, zorder=4, color=style.ORANGE)
    ax.set_yticks(range(len(figure_rows)), [r[0] for r in figure_rows], fontsize=7)
    ax.set_xlabel("sampling time (h)")
    ax.set_xlim(0, 24)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_title("D-optimal designs: mantra vs PopED and PFIM (FO information)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / "optima.png", dpi=130)
    plt.close(fig)
    print("wrote", REP / "comparison.json")


if __name__ == "__main__":
    main()
