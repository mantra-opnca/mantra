#!/usr/bin/env python3
"""Structural identifiability against an independent symbolic oracle (issue #329, slice 5).

Every case writes a `generic_ode` model package from SymPy right-hand sides, runs
`mantra structural-identifiability` on it, and compares the report with an oracle written here:
the output's Lie derivatives along the vector field, taken symbolically by SymPy, the declared
start substituted, differentiated in the unknowns and evaluated at random rational points, and
the rank taken over the rationals. That is the textbook observability-identifiability matrix, not
MANTRA's power series over a prime field, and no oracle step reads MANTRA's code or output.

The cases, each with the answer the literature gives where it gives one (`EXPECTED`, stated before
the first run):

1. `oral`: one-compartment oral absorption, a bolus into the gut; KA, CL and V identifiable;
2. `oral_bioavailability`: the same with F; only KA (with CL/V and F/V) is determined;
3. `two_compartment`: bolus into the central compartment in micro-constants; all identifiable;
4. `bellman_astrom_bolus` and `bellman_astrom_infusion`: Bellman and Astrom's (1970) two
   compartments with elimination from both, the first observed; no rate identifiable;
5. `michaelis_menten`: saturable elimination after a known bolus; all identifiable;
6. `unknown_initial_state`: first-order decay from an unknown start, no input; both identifiable;
7. `tmdd`: target-mediated drug disposition with the free ligand observed; no answer is stated,
   the oracle decides.

The oracle takes Lie derivatives up to `ORACLE_ORDERS` (the case's states plus unknowns, plus
one), which the report's rank profile shows to be enough when it reaches MANTRA's final rank; that
it does is itself a check.

    structural_identifiability.py [ROOT]            run the study and write the report
    structural_identifiability.py [ROOT] --check    check the README against the report only
"""

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/structural_identifiability")
REPORT = LAYER / "reports" / "structural_identifiability.json"
SEED = 20261220
ORACLE_POINTS = 2

KA, CL, V, F = sp.symbols("KA CL V F", positive=True)
K10, K12, K21 = sp.symbols("K10 K12 K21", positive=True)
K01, K02 = sp.symbols("K01 K02", positive=True)
VM, KM, K = sp.symbols("VM KM K", positive=True)
KEL, KON, KOFF, KINT, KDEG, RBASE = sp.symbols("KEL KON KOFF KINT KDEG RBASE", positive=True)
GUT, CENTRAL, C1, C2, X1, X2, A, L, R, C = sp.symbols(
    "GUT CENTRAL C1 C2 X1 X2 A L R C", positive=True)

UNITS = {
    "KA": "1/h", "CL": "L/h", "V": "L", "F": "1", "K10": "1/h", "K12": "1/h", "K21": "1/h",
    "K01": "1/h", "K02": "1/h", "VM": "mg/h", "KM": "mg/L", "K": "1/h", "KEL": "1/h",
    "KON": "1/(mg.h)", "KOFF": "1/h", "KINT": "1/h", "KDEG": "1/h", "RBASE": "mg",
}
VALUES = {
    "KA": 1.2, "CL": 3.0, "V": 20.0, "F": 0.7, "K10": 0.3, "K12": 0.5, "K21": 0.2, "K01": 0.3,
    "K02": 0.1, "VM": 5.0, "KM": 2.0, "K": 0.4, "KEL": 0.2, "KON": 0.05, "KOFF": 0.3,
    "KINT": 0.1, "KDEG": 0.25, "RBASE": 10.0,
}


def case(name, states, derivatives, dose, output, output_unit, input_, unknowns,
         unknown_initial=(), known=()):
    return {"name": name, "states": states, "derivatives": derivatives, "dose": dose,
            "output": output, "output_unit": output_unit, "input": input_, "unknowns": unknowns,
            "unknown_initial": list(unknown_initial), "known": list(known)}


def cases():
    oral = [-KA * GUT, KA * GUT - CL / V * CENTRAL]
    oral_f = [-KA * GUT, F * KA * GUT - CL / V * CENTRAL]
    two = [-(K10 + K12) * C1 + K21 * C2, K12 * C1 - K21 * C2]
    ba = [-(K01 + K21) * X1 + K12 * X2, K21 * X1 - (K02 + K12) * X2]
    mm = [-VM * (A / V) / (KM + A / V)]
    tmdd = [-KEL * L - KON * L * R + KOFF * C,
            KDEG * (RBASE - R) - KON * L * R + KOFF * C,
            KON * L * R - (KOFF + KINT) * C]
    return [
        case("oral", [GUT, CENTRAL], oral, GUT, CENTRAL / V, "mg/L", "bolus", [KA, CL, V]),
        case("oral_bioavailability", [GUT, CENTRAL], oral_f, GUT, CENTRAL / V, "mg/L", "bolus",
             [KA, CL, V, F]),
        case("two_compartment", [C1, C2], two, C1, C1 / V, "mg/L", "bolus", [K10, K12, K21, V]),
        case("bellman_astrom_bolus", [X1, X2], ba, X1, X1, "mg", "bolus", [K01, K21, K12, K02]),
        case("bellman_astrom_infusion", [X1, X2], ba, X1, X1, "mg", "infusion",
             [K01, K21, K12, K02]),
        case("michaelis_menten", [A], mm, A, A / V, "mg/L", "bolus", [VM, KM, V]),
        case("unknown_initial_state", [A], [-K * A], A, A, "mg", "none", [K],
             unknown_initial=[A]),
        case("tmdd", [L, R, C], tmdd, L, L / V, "mg/L", "bolus",
             [KEL, KON, KOFF, KINT, KDEG, V], known=[RBASE]),
    ]


# The literature's answers, stated before the first run (`None`: the oracle decides).
EXPECTED = {
    "oral": {"KA": True, "CL": True, "V": True},
    "oral_bioavailability": {"KA": True, "CL": False, "V": False, "F": False},
    "two_compartment": {"K10": True, "K12": True, "K21": True, "V": True},
    "bellman_astrom_bolus": {"K01": False, "K21": False, "K12": False, "K02": False},
    "bellman_astrom_infusion": {"K01": False, "K21": False, "K12": False, "K02": False},
    "michaelis_menten": {"VM": True, "KM": True, "V": True},
    "unknown_initial_state": {"K": True, "A": True},
    "tmdd": None,
}


# ---------------------------------------------------------------------------------------------
# The model package, written from the SymPy expressions.

def to_json(expr, states):
    if expr.is_Symbol:
        return {"op": "state" if expr in states else "fixed", "id": str(expr)}
    if expr.is_Integer or expr.is_Rational:
        return {"op": "constant", "value": float(expr)}
    if expr.is_Add:
        return {"op": "add", "args": [to_json(a, states) for a in expr.args]}
    if expr.is_Mul:
        numerator = [a for a in expr.args if not (a.is_Pow and a.exp.is_negative)]
        denominator = [a.base ** -a.exp for a in expr.args if a.is_Pow and a.exp.is_negative]
        if not numerator:
            num = {"op": "constant", "value": 1.0}
        elif len(numerator) == 1:
            num = to_json(numerator[0], states)
        else:
            num = {"op": "multiply", "args": [to_json(a, states) for a in numerator]}
        if not denominator:
            return num
        den = to_json(sp.Mul(*denominator), states)
        return {"op": "divide", "numerator": num, "denominator": den}
    if expr.is_Pow and expr.exp.is_Integer:
        if expr.exp < 0:
            return {"op": "divide", "numerator": {"op": "constant", "value": 1.0},
                    "denominator": to_json(expr.base ** -expr.exp, states)}
        return {"op": "pow", "base": to_json(expr.base, states),
                "exponent": {"op": "constant", "value": float(expr.exp)}}
    raise SystemExit(f"cannot write {expr} as a model expression")


def package(c):
    states = set(c["states"])
    symbols = set().union(*(d.free_symbols for d in c["derivatives"])) | c["output"].free_symbols
    parameters = sorted(str(s) for s in symbols - states)
    params = [{"id": p, "role": "structural", "domain": "positive", "value": VALUES[p],
               "unit": {"symbol": UNITS[p]}} for p in parameters]
    params.append({"id": "PROP", "role": "residual", "domain": "nonnegative", "value": 0.1,
                   "unit": {"symbol": "1"}})
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": ["pk.generic_ode"],
        "data_bindings": [], "extensions": {},
        "scientific_model": {
            "id": c["name"], "parameters": params, "random_effects": [],
            "individual_parameters": [],
            "interface": {"outputs": [{"id": "Y", "expression": to_json(c["output"], states)}]},
            "components": [{
                "id": "PK", "kind": "generic_ode",
                "compartments": [str(s) for s in c["states"]],
                "derivatives": [to_json(d, states) for d in c["derivatives"]],
                "dosing": {"mode": "direct", "dose_compartment": str(c["dose"])},
                "state_units": {str(s): {"symbol": "mg"} for s in c["states"]},
            }],
            "endpoints": [{"id": "Y", "component": "PK", "prediction": {"output": {"id": "Y"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "PROP"},
                           "unit": {"symbol": c["output_unit"]}}],
        },
    }


def request(c):
    return {
        "schema_version": "mantra.structural-identifiability-request/v1alpha1",
        "input": c["input"],
        "parameters": [str(p) for p in c["unknowns"]],
        "unknown_initial_states": [str(s) for s in c["unknown_initial"]],
        "points": 3, "seed": SEED,
    }


# ---------------------------------------------------------------------------------------------
# The oracle: symbolic Lie derivatives and their Jacobian's rank over the rationals.

def oracle(c, orders, rng):
    states = c["states"]
    unknown_params = list(c["unknowns"])
    x0_symbols = [sp.Symbol(f"{s}_0", positive=True) for s in c["unknown_initial"]]
    unknowns = unknown_params + x0_symbols
    amount, rate = sp.symbols("AMOUNT RATE", positive=True)
    f = list(c["derivatives"])
    if c["input"] == "infusion":
        f[states.index(c["dose"])] += rate
    start = {s: sp.Integer(0) for s in states}
    if c["input"] == "bolus":
        start[c["dose"]] = amount
    for s, s0 in zip(c["unknown_initial"], x0_symbols):
        start[s] = s0
    # Lie derivatives of h along f, at the start, as functions of the unknowns.
    # Dynamics polynomial in the state are kept expanded; others as one fraction.
    polynomial = all(e.is_polynomial(*states) for e in f + [c["output"]])
    simplify = sp.expand if polynomial else sp.together
    lie = c["output"]
    coefficients = []
    for _ in range(orders):
        coefficients.append(simplify(lie.subs(start, simultaneous=True)))
        lie = simplify(sum(sp.diff(lie, s) * fi for s, fi in zip(states, f)))
    jacobian = [[sp.diff(y, u) for u in unknowns] for y in coefficients]
    known = {sp.Symbol(str(k), positive=True): sp.Rational(VALUES[str(k)]).limit_denominator(1000)
             for k in c["known"]}
    best_profile, best_rank, without = None, -1, [0] * len(unknowns)
    for _ in range(ORACLE_POINTS):
        point = {u: sp.Rational(rng.randint(1, 10**6), rng.randint(1, 10**6)) for u in unknowns}
        point[amount] = sp.Rational(rng.randint(1, 10**6), rng.randint(1, 10**3))
        point[rate] = sp.Rational(rng.randint(1, 10**6), rng.randint(1, 10**3))
        point.update(known)
        rows = [[entry.subs(point) for entry in row] for row in jacobian]
        profile = [sp.Matrix(rows[:k + 1]).rank() for k in range(orders)]
        if profile[-1] > best_rank:
            best_rank, best_profile = profile[-1], profile
        for j in range(len(unknowns)):
            reduced = sp.Matrix([[v for i, v in enumerate(row) if i != j] for row in rows])
            without[j] = max(without[j], reduced.rank())
    names = [str(u) for u in unknown_params] + [str(s) for s in c["unknown_initial"]]
    statuses = {n: without[j] < best_rank for j, n in enumerate(names)}
    return best_rank, best_profile, statuses


# ---------------------------------------------------------------------------------------------

def run_study(root_dir, mantra):
    rng = random.Random(SEED)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for c in cases():
            model_path, request_path = tmp / f"{c['name']}.model.json", tmp / f"{c['name']}.req.json"
            model_path.write_bytes(json.dumps(package(c)).encode())
            request_path.write_bytes(json.dumps(request(c)).encode())
            started = time.perf_counter()
            out = subprocess.run([mantra, "structural-identifiability", str(model_path),
                                  "--request", str(request_path)],
                                 check=True, capture_output=True, text=True)
            mantra_seconds = time.perf_counter() - started
            report = json.loads(out.stdout)
            orders = len(c["states"]) + len(c["unknowns"]) + len(c["unknown_initial"]) + 1
            started = time.perf_counter()
            rank, profile, statuses = oracle(c, orders, rng)
            oracle_seconds = time.perf_counter() - started
            mantra_statuses = {u["id"]: u["status"] == "locally_identifiable"
                               for u in report["unknowns"]}
            expected = EXPECTED[c["name"]]
            rows.append({
                "case": c["name"], "input": c["input"],
                "unknowns": [u["id"] for u in report["unknowns"]],
                "mantra_rank": report["rank"], "mantra_orders": report["orders"],
                "mantra_profile": report["rank_profile"],
                "mantra_identifiable": mantra_statuses,
                "error_probability_bound": report["error_probability_bound"],
                "oracle_orders": orders, "oracle_rank": rank, "oracle_profile": profile,
                "oracle_identifiable": statuses,
                "expected_identifiable": expected,
                "mantra_seconds": round(mantra_seconds, 3),
                "oracle_seconds": round(oracle_seconds, 3),
            })
    report = {
        "schema": "mantra.validation.structural-identifiability/v1",
        "seed": SEED,
        "oracle": "SymPy Lie derivatives of the output at the start, differentiated in the unknowns, "
                  f"rank over the rationals at {ORACLE_POINTS} random rational points",
        "cases": rows,
    }
    report["holds"] = verdicts(report)
    stamp(report, root_dir)
    (root_dir / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root_dir / REPORT).write_bytes((json.dumps(report, indent=1) + "\n").encode())


def verdicts(report):
    out = {}
    for row in report["cases"]:
        prefix = row["mantra_profile"][:row["oracle_orders"]]
        out[row["case"]] = {
            "oracle_reaches_final_rank": row["oracle_rank"] == row["mantra_rank"],
            "rank_profile_agrees": prefix == row["oracle_profile"],
            "statuses_agree": row["oracle_identifiable"] == row["mantra_identifiable"],
            "literature_agrees": row["expected_identifiable"] is None
            or row["expected_identifiable"] == row["mantra_identifiable"],
            "bound_below_1e-9": row["error_probability_bound"] < 1e-9,
        }
    return out


def block(report):
    rows = []
    for row in report["cases"]:
        v = report["holds"][row["case"]]
        identified = ", ".join(k for k, ok in row["mantra_identifiable"].items() if ok) or "none"
        rows.append([
            f"`{row['case']}`", row["input"], f"{row['mantra_rank']} of {len(row['unknowns'])}",
            identified,
            "yes" if v["statuses_agree"] and v["rank_profile_agrees"] and v["oracle_reaches_final_rank"] else "no",
            "n/a" if row["expected_identifiable"] is None else ("yes" if v["literature_agrees"] else "no"),
            f"{row['error_probability_bound']:.1e}",
            f"{row['mantra_seconds']:.2f}", f"{row['oracle_seconds']:.2f}",
        ])
    lines = [
        f"Recorded at {describe(report)}; the oracle: {report['oracle']}.",
        "",
        table(["case", "input", "rank", "locally identifiable", "oracle agrees",
               "literature agrees", "error bound", "MANTRA s", "oracle s"],
              ["---", "---", "---:", "---", "---", "---", "---:", "---:", "---:"], rows),
        "",
        "\"Oracle agrees\" means the oracle reached MANTRA's final rank, its rank after each order "
        "equals MANTRA's profile over the same orders, and every unknown's finding is the same. "
        "The error bound is MANTRA's, zero when full column rank makes the finding certain.",
    ]
    return "\n".join(lines)


def render(root_dir, check):
    report_path = root_dir / REPORT
    readme = root_dir / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "structural-identifiability:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand structural-identifiability`")
        return
    report = json.loads(report_path.read_text())
    assert report["holds"] == verdicts(report), "the verdicts are not the report's numbers"
    rendered = replace_block(text, "structural-identifiability", block(report), readme)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mantra", default="target/release/mantra", help="the binary to run")
    args = parser.parse_args()
    root_dir = Path(args.root).resolve()
    if not args.check:
        run_study(root_dir, str((root_dir / args.mantra).resolve()))
    render(root_dir, args.check)


if __name__ == "__main__":
    main()
