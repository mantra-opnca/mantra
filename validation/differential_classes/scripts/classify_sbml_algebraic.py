"""Classify the SBML Test Suite cases that carry an algebraic rule by their DAE structure (#22).

Argument: the extracted root of the pinned semantic suite (the directory holding the case
folders, or one level above it). With no argument the script fetches the pinned archive into a
temporary directory through `validation/scripts/sbml_test_suite.py`'s `fetch` (network access,
the sha256 checked; nothing is committed) and classifies from there. The case list is the committed study report
`validation/sbml_exchange/reports/test_suite.json`; each case is read at the level that report
names. Writes `validation/differential_classes/reports/dae_sbml_algebraic.json`.

Algebraic variables are the non-constant symbols an algebraic rule reads (after expanding
assignment rules, reaction-rate symbols and function definitions) that nothing else determines:
not a reacting non-boundary species, a rate-rule, assignment-rule or event-assignment target.
Classes, first match wins after the pre-filter to `other`:

- conservation_law: a perfect rule/variable matching and every rule affine in every non-constant
  symbol with constant coefficients (elimination in closed form, g_z constant).
- index1_semi_explicit: a perfect matching, some rule not affine (g_z may depend on the state).
- higher_index: a rule reads no algebraic variable, or the matching leaves a rule unmatched.
- other: the variable is a compartment or a stoichiometry, the model is assembled by `comp`,
  a rule cannot be read, or there are more algebraic variables than rules.
"""

import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SUITE_REPORT = ROOT / "validation/sbml_exchange/reports/test_suite.json"
OUT = ROOT / "validation/differential_classes/reports/dae_sbml_algebraic.json"
SCHEMA = "mantra.sbml-algebraic-classification/v1alpha1"
LEVELS = ["l3v2", "l3v1", "l2v4"]
BLOCKER_TAGS = {
    "EventWithDelay",
    "EventNoDelay",
    "StoichiometryMath",
    "CSymbolDelay",
    "CSymbolRateOf",
    "FastReaction",
    "ConversionFactors",
}
CLASSES = ["conservation_law", "index1_semi_explicit", "higher_index", "other"]
DEFINITIONS = {
    "algebraic_variable": "A non-constant species, parameter, compartment or species reference that an algebraic rule reads (after inlining assignment rules, reaction-rate symbols and function definitions) and that is not a reacting non-boundary species or a rate-rule, assignment-rule or event-assignment target.",
    "g_z_at_declared_values": "For a perfect matching with rules affine in their algebraic variables, the exact Jacobian of the rules in those variables at the declared constant values, and whether it has full rank.",
    "conservation_law": "Every algebraic rule is matched to a distinct algebraic variable (equal counts) and is affine in every non-constant symbol with constant coefficients, so the variables follow in closed form and g_z is constant.",
    "index1_semi_explicit": "Every algebraic rule is matched to a distinct algebraic variable (equal counts) but some rule is not affine, so g_z can depend on the state (the sub_reason says whether the rule is at least affine in its algebraic variables).",
    "higher_index": "Some algebraic rule reads no algebraic variable (a constraint on differentially determined symbols only), or the maximum matching leaves a rule without an algebraic variable.",
    "other": "An algebraic variable is a compartment or a species-reference stoichiometry, the model is assembled through the comp package, a rule cannot be read, or there are more algebraic variables than rules (SBML leaves the determined variable open).",
}
MATHML = "http://www.w3.org/1998/Math/MathML"
CSYMBOL = {"time": "time", "delay": "delay", "avogadro": "avogadro", "rateOf": "rateOf"}
CONSTANTS = {"pi", "exponentiale", "true", "false", "infinity", "notanumber"}


def local(tag):
    return tag.rsplit("}", 1)[-1]


def kids(element, name=None):
    return [c for c in element if name is None or local(c.tag) == name]


def find(element, name):
    for c in element.iter():
        if local(c.tag) == name:
            return c
    return None


# Math: ("num", v) ("sym", id) ("time",) ("const", name) ("apply", op, [args]) ("call", f, [args])
# ("piecewise", [(value, cond)], otherwise) ("csym", kind, [args])


class Unreadable(Exception):
    pass


def parse_math(node):
    tag = local(node.tag)
    if tag == "math":
        children = [c for c in node if local(c.tag) not in ("annotation", "annotation-xml")]
        if not children:
            raise Unreadable("empty math")
        return parse_math(children[0])
    if tag == "semantics":
        return parse_math(kids(node)[0])
    if tag == "cn":
        kind = node.get("type", "real")
        parts = "".join(node.itertext()).split()
        if kind in ("e-notation", "rational"):
            sep = [c for c in node if local(c.tag) == "sep"]
            first = (node.text or "").strip()
            second = (sep[0].tail or "").strip() if sep else "0"
            value = float(first) * 10 ** float(second) if kind == "e-notation" else float(first) / float(second)
            return ("num", value)
        if not parts:
            raise Unreadable("empty cn")
        return ("num", float(parts[0]))
    if tag == "ci":
        return ("sym", "".join(node.itertext()).strip())
    if tag == "csymbol":
        url = node.get("definitionURL", "")
        return ("csym", CSYMBOL.get(url.rsplit("/", 1)[-1], url), [])
    if tag in CONSTANTS:
        return ("const", tag)
    if tag == "piecewise":
        pieces = []
        otherwise = None
        for c in node:
            if local(c.tag) == "piece":
                value, cond = kids(c)
                pieces.append((parse_math(value), parse_math(cond)))
            elif local(c.tag) == "otherwise":
                otherwise = parse_math(kids(c)[0])
        return ("piecewise", pieces, otherwise)
    if tag == "apply":
        children = kids(node)
        head = children[0]
        args = []
        for c in children[1:]:
            name = local(c.tag)
            if name in ("degree", "logbase"):
                args.append(("qual", name, parse_math(kids(c)[0])))
            else:
                args.append(parse_math(c))
        htag = local(head.tag)
        if htag == "ci":
            return ("call", "".join(head.itertext()).strip(), args)
        if htag == "csymbol":
            url = head.get("definitionURL", "")
            return ("csym", CSYMBOL.get(url.rsplit("/", 1)[-1], url), args)
        return ("apply", htag, args)
    raise Unreadable(f"MathML element <{tag}>")


def parse_lambda(node):
    lam = find(node, "lambda")
    if lam is None:
        raise Unreadable("function definition without lambda")
    bvars = ["".join(find(b, "ci").itertext()).strip() for b in kids(lam, "bvar")]
    body = [c for c in lam if local(c.tag) != "bvar"][0]
    return bvars, parse_math(body)


def substitute(expr, mapping, functions, depth=0):
    """Inline symbols in `mapping` (transitively) and function calls."""
    if depth > 200:
        raise Unreadable("cyclic substitution")
    kind = expr[0]
    if kind == "sym":
        if expr[1] in mapping:
            return substitute(mapping[expr[1]], mapping, functions, depth + 1)
        return expr
    if kind == "apply":
        return ("apply", expr[1], [substitute(a, mapping, functions, depth) for a in expr[2]])
    if kind == "qual":
        return ("qual", expr[1], substitute(expr[2], mapping, functions, depth))
    if kind == "csym":
        return ("csym", expr[1], [substitute(a, mapping, functions, depth) for a in expr[2]])
    if kind == "call":
        args = [substitute(a, mapping, functions, depth) for a in expr[2]]
        if expr[1] not in functions:
            raise Unreadable(f"call to undefined function {expr[1]}")
        bvars, body = functions[expr[1]]
        bound = substitute(body, dict(zip(bvars, args)), {}, depth + 1)
        return substitute(bound, {}, functions, depth + 1)
    if kind == "piecewise":
        return (
            "piecewise",
            [(substitute(v, mapping, functions, depth), substitute(c, mapping, functions, depth)) for v, c in expr[1]],
            None if expr[2] is None else substitute(expr[2], mapping, functions, depth),
        )
    return expr


def symbols(expr, out=None):
    out = set() if out is None else out
    kind = expr[0]
    if kind == "sym":
        out.add(expr[1])
    elif kind in ("apply", "call", "csym"):
        for a in expr[2]:
            symbols(a, out)
    elif kind == "qual":
        symbols(expr[2], out)
    elif kind == "piecewise":
        for v, c in expr[1]:
            symbols(v, out)
            symbols(c, out)
        if expr[2] is not None:
            symbols(expr[2], out)
    return out


def csymbols(expr, out=None):
    out = set() if out is None else out
    kind = expr[0]
    if kind == "csym":
        out.add(expr[1])
        for a in expr[2]:
            csymbols(a, out)
    elif kind in ("apply", "call"):
        for a in expr[2]:
            csymbols(a, out)
    elif kind == "qual":
        csymbols(expr[2], out)
    elif kind == "piecewise":
        for v, c in expr[1]:
            csymbols(v, out)
            csymbols(c, out)
        if expr[2] is not None:
            csymbols(expr[2], out)
    return out


INFIX = {"plus": "+", "minus": "-", "times": "*", "divide": "/", "power": "^", "eq": "==", "neq": "!=",
         "gt": ">", "lt": "<", "geq": ">=", "leq": "<=", "and": "&&", "or": "||"}


def infix(expr):
    kind = expr[0]
    if kind == "num":
        v = expr[1]
        return str(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)
    if kind == "sym":
        return expr[1]
    if kind == "const":
        return expr[1]
    if kind == "qual":
        return f"{expr[1]}={infix(expr[2])}"
    if kind == "csym":
        return expr[1] if not expr[2] else f"{expr[1]}({', '.join(infix(a) for a in expr[2])})"
    if kind == "call":
        return f"{expr[1]}({', '.join(infix(a) for a in expr[2])})"
    if kind == "piecewise":
        parts = [f"{infix(v)} if {infix(c)}" for v, c in expr[1]]
        if expr[2] is not None:
            parts.append(f"{infix(expr[2])} otherwise")
        return "piecewise(" + "; ".join(parts) + ")"
    op, args = expr[1], expr[2]
    if op == "minus" and len(args) == 1:
        return f"-{infix(args[0])}"
    if op in INFIX and len(args) >= 2:
        return "(" + f" {INFIX[op]} ".join(infix(a) for a in args) + ")"
    return f"{op}({', '.join(infix(a) for a in args)})"


def strip_parens(text):
    if text.startswith("(") and text.endswith(")"):
        depth = 0
        for i, ch in enumerate(text):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(text) - 1:
                return text
        return text[1:-1]
    return text


# Affinity: "c" constant, "t" free of variables but time-dependent, "a" affine in the variables
# with constant coefficients, "n" anything else.
ORDER = {"c": 0, "t": 1, "a": 2, "n": 3}


def worst(kinds):
    return max(kinds, key=ORDER.get) if kinds else "c"


def affinity(expr, variables):
    kind = expr[0]
    if kind in ("num", "const"):
        return "c"
    if kind == "sym":
        return "a" if expr[1] in variables else "c"
    if kind == "csym":
        if expr[1] == "time":
            return "t"
        if expr[1] == "avogadro":
            return "c"
        inner = worst([affinity(a, variables) for a in expr[2]])
        return "n" if inner in ("a", "n") else "t"
    if kind == "qual":
        return affinity(expr[2], variables)
    if kind == "piecewise":
        parts = [affinity(v, variables) for v, _ in expr[1]] + [affinity(c, variables) for _, c in expr[1]]
        if expr[2] is not None:
            parts.append(affinity(expr[2], variables))
        inner = worst(parts)
        return "n" if inner in ("a", "n") else inner
    op, args = expr[1], expr[2]
    kinds = [affinity(a, variables) for a in args]
    if "n" in kinds:
        return "n"
    if op in ("plus", "minus"):
        return worst(kinds)
    if op == "times":
        affine = kinds.count("a")
        if affine == 0:
            return worst(kinds)
        if affine == 1 and all(k in ("a", "c") for k in kinds):
            return "a"
        return "n"
    if op == "divide":
        num, den = kinds
        if den == "c":
            return num
        if num in ("c", "t") and den == "t":
            return "t"
        return "n"
    if op == "power":
        base, exponent = kinds
        if base in ("c", "t") and exponent in ("c", "t"):
            return worst(kinds)
        if base == "a" and args[1] == ("num", 1.0):
            return "a"
        return "n"
    inner = worst(kinds)
    return "n" if inner == "a" else inner


class NoValue(Exception):
    pass


FUNCTIONS = {
    "abs": abs, "exp": math.exp, "ln": math.log, "floor": math.floor, "ceiling": math.ceil,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "arcsin": math.asin, "arccos": math.acos,
    "arctan": math.atan, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh, "factorial": math.factorial,
}
RELATIONS = {
    "eq": lambda a, b: a == b, "neq": lambda a, b: a != b, "gt": lambda a, b: a > b,
    "lt": lambda a, b: a < b, "geq": lambda a, b: a >= b, "leq": lambda a, b: a <= b,
}


def evaluate(expr, values):
    """A numeric value of expanded math; raises NoValue for a symbol without one."""
    kind = expr[0]
    if kind == "num":
        return expr[1]
    if kind == "const":
        return {"pi": math.pi, "exponentiale": math.e, "true": 1.0, "false": 0.0,
                "infinity": math.inf, "notanumber": math.nan}[expr[1]]
    if kind == "sym":
        if expr[1] not in values:
            raise NoValue(expr[1])
        return values[expr[1]]
    if kind == "csym":
        if expr[1] == "time":
            return values["__time__"]
        if expr[1] == "avogadro":
            return 6.02214076e23
        raise NoValue(expr[1])
    if kind == "piecewise":
        for value, cond in expr[1]:
            if evaluate(cond, values):
                return evaluate(value, values)
        if expr[2] is None:
            raise NoValue("piecewise without otherwise")
        return evaluate(expr[2], values)
    op, args = expr[1], expr[2]
    quals = {a[1]: evaluate(a[2], values) for a in args if a[0] == "qual"}
    xs = [evaluate(a, values) for a in args if a[0] != "qual"]
    if op == "plus":
        return sum(xs)
    if op == "minus":
        return -xs[0] if len(xs) == 1 else xs[0] - xs[1]
    if op == "times":
        return math.prod(xs)
    if op == "divide":
        return xs[0] / xs[1]
    if op == "power":
        return xs[0] ** xs[1]
    if op == "root":
        return xs[0] ** (1.0 / quals.get("degree", 2.0))
    if op == "log":
        return math.log(xs[0], quals.get("logbase", 10.0))
    if op in FUNCTIONS:
        return float(FUNCTIONS[op](xs[0]))
    if op in RELATIONS:
        return float(all(RELATIONS[op](a, b) for a, b in zip(xs, xs[1:])))
    if op == "and":
        return float(all(xs))
    if op == "or":
        return float(any(xs))
    if op == "xor":
        return float(sum(bool(x) for x in xs) % 2 == 1)
    if op == "not":
        return float(not xs[0])
    raise NoValue(op)


def rank(matrix, tolerance=1e-12):
    rows = [list(r) for r in matrix]
    found = 0
    cols = len(rows[0]) if rows else 0
    for c in range(cols):
        pivot = max(range(found, len(rows)), key=lambda i: abs(rows[i][c]), default=None)
        if pivot is None or abs(rows[pivot][c]) <= tolerance:
            continue
        rows[found], rows[pivot] = rows[pivot], rows[found]
        for i in range(found + 1, len(rows)):
            f = rows[i][c] / rows[found][c]
            rows[i] = [a - f * b for a, b in zip(rows[i], rows[found])]
        found += 1
    return found


def g_z_at_values(parsed, algebraic, constants, nonconstant):
    """g_z of affine-in-z rules by exact differences, at the declared constant values."""
    order = sorted(algebraic)
    base = dict(constants)
    for s in nonconstant:
        base.setdefault(s, 0.5)
    base["__time__"] = 0.5
    matrix = []
    for _, _, e in parsed:
        zero = evaluate(e, base | {v: 0.0 for v in order})
        row = []
        for v in order:
            row.append(evaluate(e, base | {w: (1.0 if w == v else 0.0) for w in order}) - zero)
        matrix.append(row)
    return order, matrix


def maximum_matching(rules, adjacency):
    match_var = {}

    def augment(r, seen):
        for v in sorted(adjacency[r]):
            if v in seen:
                continue
            seen.add(v)
            if v not in match_var or augment(match_var[v], seen):
                match_var[v] = r
                return True
        return False

    for r in rules:
        augment(r, set())
    return {r: v for v, r in match_var.items()}


def boolean(element, name, default):
    value = element.get(name)
    if value is None:
        return default
    return value == "true"


def read_model(sbml, model, level):
    l3 = level.startswith("l3")
    kinds = {}
    constant = {}
    boundary = {}
    values = {}
    for c in model.iter():
        name = local(c.tag)
        if name == "compartment":
            sid = c.get("id")
            kinds[sid] = "compartment"
            constant[sid] = boolean(c, "constant", True)
            if c.get("size") is not None:
                values[sid] = float(c.get("size"))
            elif not l3 and c.get("spatialDimensions", "3") != "0":
                values[sid] = 1.0
        elif name == "species":
            sid = c.get("id")
            kinds[sid] = "species"
            constant[sid] = boolean(c, "constant", False)
            boundary[sid] = boolean(c, "boundaryCondition", False)
            for attr in ("initialAmount", "initialConcentration"):
                if c.get(attr) is not None:
                    values[sid] = float(c.get(attr))
    # Global parameters only: a kinetic law's local parameters are read with its reaction.
    for lst in kids(model, "listOfParameters"):
        for p in kids(lst, "parameter"):
            kinds[p.get("id")] = "parameter"
            constant[p.get("id")] = boolean(p, "constant", True)
            if p.get("value") is not None:
                values[p.get("id")] = float(p.get("value"))
    functions = {}
    for lst in kids(model, "listOfFunctionDefinitions"):
        for f in kids(lst, "functionDefinition"):
            functions[f.get("id")] = parse_lambda(f)
    reacting = set()
    reaction_rate = {}
    fast = False
    for lst in kids(model, "listOfReactions"):
        for r in kids(lst, "reaction"):
            fast = fast or boolean(r, "fast", False)
            for part in ("listOfReactants", "listOfProducts"):
                for ref_list in kids(r, part):
                    for ref in kids(ref_list, "speciesReference"):
                        reacting.add(ref.get("species"))
                        if ref.get("id") and ref.get("stoichiometry") is not None:
                            values[ref.get("id")] = float(ref.get("stoichiometry"))
                        if ref.get("id"):
                            sid = ref.get("id")
                            kinds[sid] = "stoichiometry"
                            # Level 2 math cannot name a species reference; its stoichiometryMath determines it.
                            constant[sid] = boolean(ref, "constant", False) if l3 else True
            law = find(r, "kineticLaw")
            if law is not None and find(law, "math") is not None:
                locals_ = set()
                for tag in ("listOfLocalParameters", "listOfParameters"):
                    for ll in kids(law, tag):
                        for p in ll:
                            locals_.add(p.get("id"))
                            if p.get("value") is not None:
                                values[f"{r.get('id')}.{p.get('id')}"] = float(p.get("value"))
                expr = parse_math(find(law, "math"))
                reaction_rate[r.get("id")] = (expr, locals_)
                kinds.setdefault(r.get("id"), "reaction")
    rules = []
    assigned = {}
    rated = set()
    for lst in kids(model, "listOfRules"):
        for rule in lst:
            name = local(rule.tag)
            math = find(rule, "math")
            if name == "algebraicRule":
                rules.append((rule.get("metaid") or rule.get("id") or f"rule{len(rules) + 1}", math))
            elif name == "assignmentRule":
                assigned[rule.get("variable")] = parse_math(math) if math is not None else None
            elif name == "rateRule":
                rated.add(rule.get("variable"))
    initial = {}
    for ia in model.iter():
        if local(ia.tag) == "initialAssignment" and find(ia, "math") is not None:
            try:
                initial[ia.get("symbol")] = parse_math(find(ia, "math"))
            except Unreadable:
                pass
    event_targets = set()
    for ea in model.iter():
        if local(ea.tag) == "eventAssignment":
            event_targets.add(ea.get("variable"))
    comp = any(local(c.tag) == "listOfSubmodels" for c in model)
    return {
        "kinds": kinds,
        "constant": constant,
        "boundary": boundary,
        "functions": functions,
        "reacting": reacting,
        "reaction_rate": reaction_rate,
        "rules": rules,
        "assigned": assigned,
        "rated": rated,
        "event_targets": event_targets,
        "comp": comp,
        "fast": fast,
        "values": values,
        "initial": initial,
    }


def classify(path, level):
    sbml = ET.parse(path).getroot()
    cls, record = classify_model(sbml, find(sbml, "model"), level)
    if cls == "comp":
        # Classify each model definition that holds an algebraic rule on its own, as a hint.
        record["rules"] = []
        inside = {}
        for definition in sbml.iter():
            if local(definition.tag) != "modelDefinition" or find(definition, "algebraicRule") is None:
                continue
            sub_cls, sub = classify_model(sbml, definition, level)
            name = definition.get("id")
            record["rules"] += [f"{name}/{r}" for r in sub["rules"]]
            inside[name] = {
                "class": sub_cls,
                "sub_reason": sub.get("sub_reason", ""),
                "algebraic_variables": sub["algebraic_variables"],
                "matching": sub["matching"],
            }
        record["definition_alone"] = inside
        return "other", record
    return cls, record


def classify_model(sbml, model, level):
    m = read_model(sbml, model, level)
    kinds, constant = m["kinds"], m["constant"]
    record = {"rules": [], "algebraic_variables": [], "matching": {}, "variable_kinds": {}}
    if m["comp"]:
        record["sub_reason"] = (
            "comp package: the algebraic rule sits in a model definition and its variable is bound only "
            "after flattening (definition_alone classifies the definition by itself)"
        )
        return "comp", record
    determined = {}
    for sid, kind in kinds.items():
        if constant.get(sid, False):
            determined[sid] = "constant"
        elif kind == "species" and sid in m["reacting"] and not m["boundary"].get(sid, False):
            determined[sid] = "reactions"
        elif kind == "reaction":
            determined[sid] = "kinetic law"
    for sid in m["rated"]:
        determined[sid] = "rate rule"
    for sid in m["assigned"]:
        determined[sid] = "assignment rule"
    for sid in m["event_targets"]:
        determined.setdefault(sid, "event assignments")
    # Expansion: assignment rules and reaction rates are inlined (a kinetic law's local
    # parameters become private constants).
    mapping = {sid: e for sid, e in m["assigned"].items() if e is not None}
    for rid, (expr, locals_) in m["reaction_rate"].items():
        renamed = substitute(expr, {p: ("sym", f"{rid}.{p}") for p in locals_}, {})
        mapping[rid] = renamed
        for p in locals_:
            constant[f"{rid}.{p}"] = True
    parsed = []
    for rid, body in m["rules"]:
        if body is None:
            record["rules"].append(f"{rid}: no math")
            record["sub_reason"] = "an algebraic rule has no math"
            return "other", record
        try:
            raw = parse_math(body)
            expanded = substitute(raw, mapping, m["functions"])
        except Unreadable as error:
            record["rules"].append(f"{rid}: unreadable ({error})")
            record["sub_reason"] = f"a rule cannot be read: {error}"
            return "other", record
        parsed.append((rid, raw, expanded))
        text = f"{rid}: 0 = {strip_parens(infix(raw))}"
        if raw != expanded:
            text += f"  [expanded: 0 = {strip_parens(infix(expanded))}]"
        record["rules"].append(text)
    nonconstant = {s for s in set(kinds) | set(constant) if not constant.get(s, False)}
    adjacency = {}
    algebraic = set()
    for rid, _, expanded in parsed:
        read = symbols(expanded)
        unknown = read - set(kinds) - set(constant)
        if unknown:
            record["sub_reason"] = f"a rule reads undeclared symbols {sorted(unknown)}"
            return "other", record
        candidates = {s for s in read if s in nonconstant and s not in determined}
        adjacency[rid] = candidates
        algebraic |= candidates
    record["algebraic_variables"] = sorted(algebraic)
    record["variable_kinds"] = {v: kinds[v] for v in sorted(algebraic)}
    record["determined_elsewhere_read"] = {
        rid: sorted(s for s in symbols(e) if s in determined and determined[s] != "constant") for rid, _, e in parsed
    }
    matching = maximum_matching([rid for rid, _, _ in parsed], adjacency)
    record["matching"] = dict(sorted(matching.items()))
    used = {rid: csymbols(e) for rid, _, e in parsed}
    special = sorted({c for s in used.values() for c in s if c in ("delay", "rateOf")})
    n_rules, n_vars = len(parsed), len(algebraic)
    perfect = len(matching) == n_rules == n_vars
    if perfect:
        structural = "index1"
    elif any(not adjacency[rid] for rid, _, _ in parsed):
        structural = "rule_without_variable"
    elif len(matching) < n_rules:
        structural = "unmatched_rule"
    else:
        structural = "more_variables_than_rules"
    record["structural"] = structural
    in_state = {rid: affinity(e, nonconstant) for rid, _, e in parsed}
    in_algebraic = {rid: affinity(e, algebraic) for rid, _, e in parsed}
    record["affinity"] = {rid: {"all_nonconstant": in_state[rid], "algebraic_only": in_algebraic[rid]} for rid in in_state}
    if perfect and all(k != "n" for k in in_algebraic.values()) and not any(
        c in ("delay", "rateOf") for s in used.values() for c in s
    ):
        # Constants' values: declared, then a constant's initial assignment (a few passes).
        constants = {s: v for s, v in m["values"].items() if constant.get(s, False)}
        for _ in range(5):
            for s, e in m["initial"].items():
                if constant.get(s, False):
                    try:
                        constants[s] = evaluate(substitute(e, {}, m["functions"]), constants | {"__time__": 0.0})
                    except (NoValue, Unreadable, ArithmeticError, ValueError):
                        pass
        try:
            order, matrix = g_z_at_values(parsed, algebraic, constants, nonconstant)
            full = rank(matrix) == len(order)
            record["g_z_at_declared_values"] = {"variables": order, "matrix": matrix, "nonsingular": full}
        except (NoValue, ArithmeticError, ValueError) as error:
            record["g_z_at_declared_values"] = {"unavailable": f"no value for {error}"}
    odd = sorted(v for v in algebraic if kinds[v] in ("compartment", "stoichiometry"))
    if odd:
        record["sub_reason"] = (
            f"the algebraic variable is a {'/'.join(sorted({kinds[v] for v in odd}))} ({', '.join(odd)}); structurally {structural}"
            + ("; affine" if all(k != "n" for k in in_state.values()) else "")
        )
        return "other", record
    if special:
        record["sub_reason"] = f"a rule reads the {'/'.join(special)} csymbol; structurally {structural}"
        return "other", record
    if structural == "rule_without_variable":
        bare = [rid for rid, _, _ in parsed if not adjacency[rid]]
        record["sub_reason"] = f"rule(s) {', '.join(bare)} read no algebraic variable: a constraint on determined symbols only"
        return "higher_index", record
    if structural == "unmatched_rule":
        record["sub_reason"] = f"{n_rules} rules but the maximum matching covers {len(matching)} (algebraic variables too few)"
        return "higher_index", record
    if structural == "more_variables_than_rules":
        record["sub_reason"] = f"{n_vars} algebraic variables for {n_rules} rules: SBML leaves which variable a rule determines open"
        return "other", record
    if all(k in ("a", "c", "t") for k in in_state.values()):
        timed = [rid for rid, k in in_state.items() if k == "t" or "time" in csymbols(dict((r, e) for r, _, e in parsed)[rid])]
        linked = sorted({s for v in record["determined_elsewhere_read"].values() for s in v})
        if linked:
            detail = f"links the algebraic variables to determined symbols {', '.join(linked)}"
        else:
            detail = "fixes each algebraic variable to an expression of constants" + (" and time" if timed else "") + " (reads no determined symbol)"
        record["sub_reason"] = f"affine with constant coefficients; {detail}"
        return "conservation_law", record
    if all(k in ("a", "c", "t") for k in in_algebraic.values()):
        record["sub_reason"] = "affine in its algebraic variables with coefficients free of them (g_z free of z), nonlinear in determined symbols"
    else:
        bad = [rid for rid, k in in_algebraic.items() if k == "n"]
        record["sub_reason"] = f"rule(s) {', '.join(bad)} nonlinear in their algebraic variables"
    return "index1_semi_explicit", record


def case_dir(root, case):
    for candidate in (root / case, root / "semantic" / case, root / "cases" / "semantic" / case):
        if candidate.is_dir():
            return candidate
    raise SystemExit(f"case {case} not found under {root}")


def ranges(ids):
    out = []
    nums = sorted(int(i) for i in ids)
    start = prev = None
    for n in nums:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append((start, prev))
            start = prev = n
    if start is not None:
        out.append((start, prev))
    return [f"{a:05d}" if a == b else f"{a:05d}-{b:05d}" for a, b in out]


def main():
    if len(sys.argv) == 2:
        classify_suite(Path(sys.argv[1]))
        return
    if len(sys.argv) != 1:
        raise SystemExit("usage: classify_sbml_algebraic.py [extracted suite root]")
    sys.path.insert(0, str(ROOT / "validation/scripts"))
    from sbml_test_suite import fetch

    with tempfile.TemporaryDirectory() as directory:
        fetch(Path(directory))
        classify_suite(Path(directory))


def classify_suite(root):
    suite = json.loads(SUITE_REPORT.read_text())
    cases = []
    for entry in suite["cases"]:
        if "AlgebraicRule" not in entry.get("component_tags", []):
            continue
        folder = case_dir(root, entry["case"])
        order = [entry.get("level")] + [l for l in LEVELS if l != entry.get("level")]
        level = next(l for l in order if l and (folder / f"{entry['case']}-sbml-{l}.xml").exists())
        cls, record = classify(folder / f"{entry['case']}-sbml-{level}.xml", level)
        tags = set(entry.get("component_tags", [])) | set(entry.get("test_tags", []))
        blockers = sorted(t for t in tags if t in BLOCKER_TAGS or t.startswith("comp:"))
        cases.append(
            {
                "case": entry["case"],
                "level": level,
                "class": cls,
                "sub_reason": record.pop("sub_reason", ""),
                "algebraic_variables": record.pop("algebraic_variables"),
                "variable_kinds": record.pop("variable_kinds"),
                "rules": record.pop("rules"),
                "matching": record.pop("matching"),
                "other_blockers": blockers,
                "report_construct": entry.get("construct"),
                "report_outcome": entry.get("outcome"),
                **record,
            }
        )
    by_class = {c: [x["case"] for x in cases if x["class"] == c] for c in CLASSES}

    def count(selected):
        tally = Counter(x["class"] for x in selected)
        return {c: tally.get(c, 0) for c in CLASSES} | {"total": len(selected)}

    report = {
        "schema": SCHEMA,
        "issue": 22,
        "release": suite["release"],
        "source": suite["source"]["archive"],
        "sha256": suite["source"]["sha256"],
        "suite_report": str(SUITE_REPORT.relative_to(ROOT)),
        "definitions": DEFINITIONS,
        "affinity_codes": {
            "c": "free of non-constant symbols and time",
            "t": "free of the variables, reads time",
            "a": "affine in the variables with constant coefficients",
            "n": "anything else",
        },
        "counts": {
            "all_125": count(cases),
            "refused_for_the_rule": count([x for x in cases if x["report_construct"] == "algebraic rule"]),
            "algebraic_rule_alone": count([x for x in cases if not x["other_blockers"]]),
        },
        # The suite study's outcome of each case, by class and by whether another tag blocks it:
        # read from the committed report, so it moves with each run of that study.
        "suite_outcomes": {
            f"{c}{'' if alone else ' (another blocking tag)'}": {
                outcome: sum(
                    1
                    for x in cases
                    if x["class"] == c and (not x["other_blockers"]) == alone and x["report_outcome"] == outcome
                )
                for outcome in sorted({x["report_outcome"] for x in cases})
            }
            for c in sorted({x["class"] for x in cases})
            for alone in (True, False)
            if any(x["class"] == c and (not x["other_blockers"]) == alone for x in cases)
        },
        "cases": cases,
        "case_ids_by_class": by_class,
        "case_ranges_by_class": {c: ranges(v) for c, v in by_class.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps(report["counts"], indent=2))
    for c in CLASSES:
        print(c, " ".join(report["case_ranges_by_class"][c]))


if __name__ == "__main__":
    main()
