"""Bidirectional expression conversion between MANTRA AST and SymPy/PharmPy expressions.
"""

from __future__ import annotations

from typing import Any
import sympy


def mantra_ast_to_sympy(node: dict[str, Any]) -> sympy.Expr:
    """Convert a MANTRA JSON expression AST node into a SymPy expression."""
    op = node.get("op")
    if op == "constant":
        val = node["value"]
        return sympy.Float(val) if isinstance(val, float) else sympy.Integer(val)
    elif op in ("fixed", "random_effect", "individual", "state"):
        return sympy.Symbol(node["id"])
    elif op == "add":
        return sympy.Add(*[mantra_ast_to_sympy(a) for a in node.get("args", [])])
    elif op == "subtract":
        return mantra_ast_to_sympy(node["left"]) - mantra_ast_to_sympy(node["right"])
    elif op == "multiply":
        return sympy.Mul(*[mantra_ast_to_sympy(a) for a in node.get("args", [])])
    elif op == "divide":
        return mantra_ast_to_sympy(node["numerator"]) / mantra_ast_to_sympy(node["denominator"])
    elif op == "negate":
        return -mantra_ast_to_sympy(node["arg"])
    elif op == "exp":
        return sympy.exp(mantra_ast_to_sympy(node["arg"]))
    elif op == "log":
        return sympy.log(mantra_ast_to_sympy(node["arg"]))
    elif op == "pow":
        return sympy.Pow(mantra_ast_to_sympy(node["base"]), mantra_ast_to_sympy(node["exponent"]))
    elif op == "sqrt":
        return sympy.sqrt(mantra_ast_to_sympy(node["arg"]))
    elif op == "abs":
        return sympy.Abs(mantra_ast_to_sympy(node["arg"]))
    elif op == "sin":
        return sympy.sin(mantra_ast_to_sympy(node["arg"]))
    elif op == "cos":
        return sympy.cos(mantra_ast_to_sympy(node["arg"]))
    elif op == "tan":
        return sympy.tan(mantra_ast_to_sympy(node["arg"]))
    elif op == "sinh":
        return sympy.sinh(mantra_ast_to_sympy(node["arg"]))
    elif op == "cosh":
        return sympy.cosh(mantra_ast_to_sympy(node["arg"]))
    elif op == "tanh":
        return sympy.tanh(mantra_ast_to_sympy(node["arg"]))
    elif op == "asin":
        return sympy.asin(mantra_ast_to_sympy(node["arg"]))
    elif op == "acos":
        return sympy.acos(mantra_ast_to_sympy(node["arg"]))
    elif op == "atan":
        return sympy.atan(mantra_ast_to_sympy(node["arg"]))
    elif op == "asinh":
        return sympy.asinh(mantra_ast_to_sympy(node["arg"]))
    elif op == "acosh":
        return sympy.acosh(mantra_ast_to_sympy(node["arg"]))
    elif op == "atanh":
        return sympy.atanh(mantra_ast_to_sympy(node["arg"]))
    raise ValueError(f"unsupported MANTRA expression operator: {op}")


def sympy_to_mantra_ast(expr: Any, symbol_types: dict[str, str] | None = None) -> dict[str, Any]:
    """Convert a SymPy expression back into a MANTRA JSON expression AST node.

    symbol_types maps symbol name -> 'fixed' | 'random_effect' | 'individual' | 'state'.
    Defaults to 'fixed' if unspecified.
    """
    if symbol_types is None:
        symbol_types = {}

    # Check for PharmPy Expr wrapper if present
    if hasattr(expr, "_sympy_"):
        expr = expr._sympy_()

    if isinstance(expr, (int, float)):
        return {"op": "constant", "value": float(expr) if isinstance(expr, float) else int(expr)}
    elif expr.is_Number:
        val = float(expr)
        if val.is_integer() and not isinstance(expr, sympy.Float):
            return {"op": "constant", "value": int(val)}
        return {"op": "constant", "value": val}
    elif expr.is_Symbol:
        symb_name = expr.name
        kind = symbol_types.get(symb_name, "fixed")
        return {"op": kind, "id": symb_name}
    elif expr.is_Add:
        # Separate positive and negative terms if appropriate, or emit add
        args = list(expr.args)
        return {"op": "add", "args": [sympy_to_mantra_ast(arg, symbol_types) for arg in args]}
    elif expr.is_Mul:
        # Check if leading coefficient is -1
        args = list(expr.args)
        if args[0] == -1:
            rest = sympy.Mul(*args[1:])
            return {"op": "negate", "arg": sympy_to_mantra_ast(rest, symbol_types)}
        # Check for division: e.g. a * (b**-1)
        numerators = []
        denominators = []
        for a in args:
            if a.is_Pow and a.exp.is_Number and a.exp < 0:
                denominators.append(a.base ** (-a.exp))
            else:
                numerators.append(a)
        if denominators:
            num_expr = sympy.Mul(*numerators) if numerators else sympy.Integer(1)
            den_expr = sympy.Mul(*denominators)
            return {
                "op": "divide",
                "numerator": sympy_to_mantra_ast(num_expr, symbol_types),
                "denominator": sympy_to_mantra_ast(den_expr, symbol_types),
            }
        return {"op": "multiply", "args": [sympy_to_mantra_ast(arg, symbol_types) for arg in args]}
    elif expr.is_Pow:
        if expr.exp == -1:
            return {
                "op": "divide",
                "numerator": {"op": "constant", "value": 1.0},
                "denominator": sympy_to_mantra_ast(expr.base, symbol_types),
            }
        elif expr.exp == sympy.Rational(1, 2):
            return {"op": "sqrt", "arg": sympy_to_mantra_ast(expr.base, symbol_types)}
        return {
            "op": "pow",
            "base": sympy_to_mantra_ast(expr.base, symbol_types),
            "exponent": sympy_to_mantra_ast(expr.exp, symbol_types),
        }
    elif isinstance(expr, sympy.exp):
        return {"op": "exp", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.log):
        return {"op": "log", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.Abs):
        return {"op": "abs", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.sin):
        return {"op": "sin", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.cos):
        return {"op": "cos", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.tan):
        return {"op": "tan", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.sinh):
        return {"op": "sinh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.cosh):
        return {"op": "cosh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.tanh):
        return {"op": "tanh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.asin):
        return {"op": "asin", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.acos):
        return {"op": "acos", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.atan):
        return {"op": "atan", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.asinh):
        return {"op": "asinh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.acosh):
        return {"op": "acosh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.atanh):
        return {"op": "atanh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    raise ValueError(f"unsupported SymPy expression for MANTRA AST: {type(expr)} ({expr})")
