//! PEtab v2 math (issue #329, slice 3): every operator and function of the grammar read into each
//! of its three targets (a folded number, SBML MathML, a MANTRA noise expression), each value
//! against the same arithmetic written out by hand and each refusal by name.

use mantra_exchange::petab_math::{evaluate, expression, mathml, parse, Ast};
use mantra_types::math::{cos, exp, ln, log10, log2, powf, sin, tan};
use serde_json::{json, Value};

/// `x = 2`, `y = 0.5`; every other symbol has no value.
fn value_of(name: &str) -> Result<f64, String> {
    match name {
        "x" => Ok(2.0),
        "y" => Ok(0.5),
        other => Err(format!("`{other}` has no value")),
    }
}

fn folded(text: &str) -> f64 {
    evaluate(
        &parse(text).unwrap_or_else(|e| panic!("{text}: {e}")),
        &value_of,
    )
    .unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn written(text: &str) -> Result<String, String> {
    mathml(&parse(text).unwrap_or_else(|e| panic!("{text}: {e}")))
}

/// Symbols resolve to fixed parameters, except `bad`.
fn resolve(name: &str) -> Result<Value, String> {
    match name {
        "bad" => Err("`bad` is a model symbol".into()),
        other => Ok(json!({"op": "fixed", "id": other})),
    }
}

fn noise(text: &str) -> Result<Value, String> {
    expression(
        &parse(text).unwrap_or_else(|e| panic!("{text}: {e}")),
        &resolve,
    )
}

#[test]
fn every_operator_and_function_folds_to_the_hand_written_value() {
    let cases: [(&str, f64); 30] = [
        ("x + y", 2.5),
        ("x - y", 1.5),
        ("x * y", 1.0),
        ("x / y", 4.0),
        ("x ^ 3", 8.0),
        ("+x", 2.0),
        ("--x", 2.0),
        ("x ^ +2", 4.0),
        ("x ^ --1", 2.0),
        ("x < y", 0.0),
        ("x <= 2", 1.0),
        ("x > y", 1.0),
        ("x >= 3", 0.0),
        ("x == 2", 1.0),
        ("x != 2", 0.0),
        ("x && 0", 0.0),
        ("0 || y", 1.0),
        ("!0", 1.0),
        ("true + true", 2.0),
        ("exp(y)", exp(0.5)),
        ("sqrt(x)", std::f64::consts::SQRT_2),
        ("abs(-x)", 2.0),
        ("log(x)", ln(2.0)),
        ("log(8, x)", ln(8.0) / ln(2.0)),
        ("log10(1000)", log10(1000.0)),
        ("log2(x)", log2(2.0)),
        ("pow(x, y)", powf(2.0, 0.5)),
        ("min(x, y, 3)", 0.5),
        ("max(x, y, 3)", 3.0),
        ("sin(x) + cos(x) + tan(y)", sin(2.0) + cos(2.0) + tan(0.5)),
    ];
    for (text, expected) in cases {
        let got = folded(text);
        assert!(
            (got - expected).abs() <= 1e-15 * expected.abs().max(1.0),
            "{text}: {got} against {expected}"
        );
    }
    assert_eq!(folded("sign(x) + sign(-y) + sign(0)"), 0.0);
    assert_eq!(folded("sign(0)"), 0.0);
    assert_eq!(folded("sign(-x)"), -1.0);
    assert_eq!(folded("1e2 + .5"), 100.5);

    // A symbol with no value, an unknown function and a wrong arity are refused by name.
    let refused = |text: &str| evaluate(&parse(text).unwrap(), &value_of).unwrap_err();
    assert!(refused("x + z").contains("`z` has no value"));
    assert!(refused("cosh(x)").contains("`cosh` is not folded to a number"));
    assert!(refused("exp(x, y)").contains("`exp` takes 1 argument(s), not 2"));
    assert!(refused("pow(x)").contains("`pow` takes 2 argument(s), not 1"));
    assert!(refused("min(x)").contains("`min` is not folded"));
}

#[test]
fn mathml_writes_each_operator_and_function_by_its_element() {
    let cases = [
        ("!x", "<apply><not/><ci>x</ci></apply>"),
        ("-x", "<apply><minus/><ci>x</ci></apply>"),
        (
            "x <= y && x != y",
            "<apply><and/><apply><leq/><ci>x</ci><ci>y</ci></apply><apply><neq/><ci>x</ci><ci>y</ci></apply></apply>",
        ),
        (
            "x >= y || x == y",
            "<apply><or/><apply><geq/><ci>x</ci><ci>y</ci></apply><apply><eq/><ci>x</ci><ci>y</ci></apply></apply>",
        ),
        ("x - y", "<apply><minus/><ci>x</ci><ci>y</ci></apply>"),
        ("x / y", "<apply><divide/><ci>x</ci><ci>y</ci></apply>"),
        ("arctanh(x)", "<apply><arctanh/><ci>x</ci></apply>"),
        ("sqrt(x)", "<apply><root/><ci>x</ci></apply>"),
        (
            "log(x, 3)",
            "<apply><log/><logbase><cn>3.0</cn></logbase><ci>x</ci></apply>",
        ),
        (
            "log2(x)",
            "<apply><log/><logbase><cn>2.0</cn></logbase><ci>x</ci></apply>",
        ),
        ("pow(x, y)", "<apply><power/><ci>x</ci><ci>y</ci></apply>"),
        (
            "min(x, y, 1)",
            "<apply><min/><ci>x</ci><ci>y</ci><cn>1.0</cn></apply>",
        ),
        ("max(x, y)", "<apply><max/><ci>x</ci><ci>y</ci></apply>"),
        (
            "sign(x)",
            "<piecewise><piece><cn>1.0</cn><apply><gt/><ci>x</ci><cn>0.0</cn></apply></piece>\
             <piece><cn>-1.0</cn><apply><lt/><ci>x</ci><cn>0.0</cn></apply></piece>\
             <otherwise><cn>0.0</cn></otherwise></piecewise>",
        ),
        (
            "piecewise(1, x < y, 2, x > y, 3)",
            "<piecewise><piece><cn>1.0</cn><apply><lt/><ci>x</ci><ci>y</ci></apply></piece>\
             <piece><cn>2.0</cn><apply><gt/><ci>x</ci><ci>y</ci></apply></piece>\
             <otherwise><cn>3.0</cn></otherwise></piecewise>",
        ),
        (
            "csch(x)",
            "<apply><divide/><cn>1.0</cn><apply><sinh/><ci>x</ci></apply></apply>",
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(written(text).unwrap(), expected, "{text}");
    }
    for (text, needle) in [
        ("true", "a boolean literal is not read"),
        ("sin(x, y)", "`sin` takes 1 argument(s), not 2"),
        ("cot(x, y)", "`cot` takes 1 argument(s), not 2"),
        ("log(x, y, 2)", "`log` takes 2 argument(s), not 3"),
        ("log2(x, y)", "`log2` takes 1 argument(s), not 2"),
        ("pow(x)", "`pow` takes 2 argument(s), not 1"),
        ("min(x)", "`min` takes at least two arguments"),
        ("sign()", "`sign` takes 1 argument(s), not 0"),
    ] {
        let error = written(text).unwrap_err();
        assert!(error.contains(needle), "{text}: {error}");
    }
}

#[test]
fn a_noise_formula_is_written_as_the_expression_grammar() {
    let sd = || json!({"op": "fixed", "id": "sd"});
    let c = |v: f64| json!({"op": "constant", "value": v});
    assert_eq!(
        noise("sd - 1").unwrap(),
        json!({"op": "subtract", "left": sd(), "right": c(1.0)})
    );
    assert_eq!(
        noise("sd / 2").unwrap(),
        json!({"op": "divide", "numerator": sd(), "denominator": c(2.0)})
    );
    assert_eq!(noise("-sd").unwrap(), json!({"op": "negate", "arg": sd()}));
    assert_eq!(
        noise("pow(sd, 2)").unwrap(),
        json!({"op": "multiply", "args": [sd(), sd()]})
    );
    assert_eq!(noise("sd ^ 0.5").unwrap()["op"], "pow");
    assert_eq!(
        noise("log(sd, 2)").unwrap(),
        json!({"op": "divide", "numerator": {"op": "log", "arg": sd()},
               "denominator": {"op": "log", "arg": c(2.0)}})
    );
    assert_eq!(noise("log(sd)").unwrap(), json!({"op": "log", "arg": sd()}));
    assert_eq!(noise("abs(sd)").unwrap(), json!({"op": "abs", "arg": sd()}));
    // log10 and log2 divide by the base's logarithm.
    for (text, base) in [("log10(sd)", 10.0), ("log2(sd)", 2.0)] {
        assert_eq!(
            noise(text).unwrap(),
            json!({"op": "divide", "numerator": {"op": "log", "arg": sd()},
                   "denominator": {"op": "constant", "value": ln(base)}}),
            "{text}"
        );
    }
    assert_eq!(
        noise("min(sd, 1)").unwrap(),
        json!({"op": "min", "left": sd(), "right": c(1.0)})
    );
    for (text, needle) in [
        ("sd * inf", "an infinite number in a noise formula"),
        ("sd * true", "a boolean in a noise formula"),
        ("!sd", "a logical operator in a noise formula"),
        ("sd > 1", "the operator `gt` in a noise formula"),
        ("max(sd)", "`max` takes at least two arguments"),
        (
            "sin(sd)",
            "the function `sin` is not read in a noise formula",
        ),
        ("log(sd, 2, 3)", "`log` takes 2 argument(s), not 3"),
        ("log10(sd, 2)", "`log10` takes 1 argument(s), not 2"),
        ("log2()", "`log2` takes 1 argument(s), not 0"),
        ("pow(sd)", "`pow` takes 2 argument(s), not 1"),
        ("exp(sd, 1)", "`exp` takes 1 argument(s), not 2"),
        ("sd + bad", "`bad` is a model symbol"),
    ] {
        let error = noise(text).unwrap_err();
        assert!(error.contains(needle), "{text}: {error}");
    }
}

#[test]
fn malformed_text_is_refused_where_it_goes_wrong() {
    for (text, needle) in [
        ("1.2.3", "`1.2.3` is not a number"),
        ("x +", "the expression ends early"),
        (") + x", "unexpected `)`"),
        ("x , y", "unexpected `,` after a complete expression"),
        ("f(x y)", "the call `f(` is not closed"),
    ] {
        let error = parse(text).unwrap_err();
        assert!(error.contains(needle), "{text}: {error}");
    }
    // A call with no arguments parses, and its symbols are those of its arguments.
    assert_eq!(parse("f()").unwrap(), Ast::Call("f".into(), Vec::new()));
    let ast = parse("piecewise(a, b > c, -d) + g(e)").unwrap();
    assert_eq!(
        ast.symbol_set().into_iter().collect::<Vec<_>>(),
        ["a", "b", "c", "d", "e"]
    );
    // Substitution reaches every node kind and leaves literals alone.
    let substituted = parse("!(a < 2) + f(a, true) - -a")
        .unwrap()
        .substitute(&|s| (s == "a").then_some(Ast::Number(3.0)));
    assert_eq!(substituted, parse("!(3 < 2) + f(3, true) - -3").unwrap());
}
