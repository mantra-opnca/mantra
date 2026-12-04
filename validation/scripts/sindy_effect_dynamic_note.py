#!/usr/bin/env python3
"""Issue #227, the optional dynamic feasibility note: is weak-form or implicit identification of
a dynamical right-hand side relevant to noisy, sparsely sampled concentration profiles?

A small NumPy test, outside every production path and gating nothing. Subjects receive an
intravenous bolus into one compartment with Michaelis-Menten elimination,
`dC/dt = -Vmax C / (Km + C)`. The right-hand side is rational, so it is identified implicitly:
`Km C' + C C' + Vmax C = 0`. Two ways to form that regression from sampled concentrations:

- `derivative`: `C'` by centred finite differences of the samples (SINDy as first stated, in the
  implicit form of Mangan et al.);
- `weak`: against compactly supported test functions `phi`, integrating by parts so that no
  derivative of the data is taken (Messenger and Bortz): `int phi C' = -int phi' C` and
  `int phi C C' = -int phi' C^2 / 2`, by the trapezoid rule on the sampling times.

Both pool every subject into one regression for `(Km, Vmax)`, with and without between-subject
variability in `Vmax`, which a pooled regression has no term for. Writes
`reports/dynamic_note.json` and `dynamic_note.md`; `--check` fails where the page differs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from sindy_effect_common import LAYER, ROOT, write_json  # noqa: E402

VMAX, KM, C0, HORIZON = 2.0, 4.0, 20.0, 24.0
DESIGNS = {"25 samples": 25, "9 samples": 9, "5 samples": 5}
NOISE = [0.0, 0.05, 0.15]
SUBJECTS, STUDIES, SEED = 40, 100, 2270


def profile(vmax, times):
    """`C(t)` by the implicit closed form `Km ln(C/C0) + C - C0 = -Vmax t`, by Newton steps."""
    c = np.full_like(times, C0 / 2)
    for _ in range(80):
        f = KM * np.log(c / C0) + c - C0 + vmax * times
        c = np.maximum(c - f / (KM / c + 1.0), 1e-12)
    return c


def derivative_rows(times, c):
    """Rows of `[C', C]` and the response `-C C'` at interior samples."""
    slope = (c[2:] - c[:-2]) / (times[2:] - times[:-2])
    return np.column_stack([slope, c[1:-1]]), -c[1:-1] * slope


def weak_rows(times, c, width=4):
    """The same regression against test functions `(1 - s^2)^2` spanning `width` sampling
    intervals each: rows `[-int phi' C, int phi C]`, response `int phi' C^2 / 2`."""
    rows, response = [], []
    for k in range(len(times) - width):
        a, b = times[k], times[k + width]
        centre, radius = 0.5 * (a + b), 0.5 * (b - a)
        s = (times[k:k + width + 1] - centre) / radius
        phi, dphi = (1 - s ** 2) ** 2, -4 * s * (1 - s ** 2) / radius
        t, x = times[k:k + width + 1], c[k:k + width + 1]
        integral = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t)))  # noqa: E731
        rows.append([-integral(dphi * x), integral(phi * x)])
        response.append(integral(dphi * x ** 2 / 2))
    return np.array(rows), np.array(response)


def study(samples, noise, iiv, method, rng):
    times = np.linspace(0.0, HORIZON, samples)
    rows, response = [], []
    for _ in range(SUBJECTS):
        vmax = VMAX * np.exp(rng.normal(0.0, iiv))
        c = profile(vmax, times) * np.exp(rng.normal(0.0, noise, samples))
        a, b = (derivative_rows if method == "derivative" else weak_rows)(times, c)
        rows.append(a)
        response.append(b)
    km, vmax = np.linalg.lstsq(np.vstack(rows), np.concatenate(response), rcond=None)[0]
    return km, vmax


def run():
    rows = []
    for label, samples in DESIGNS.items():
        for noise in NOISE:
            for iiv in (0.0, 0.3):
                for method in ("derivative", "weak"):
                    rng = np.random.default_rng([SEED, samples, int(noise * 100), int(iiv * 10)])
                    estimates = np.array([study(samples, noise, iiv, method, rng)
                                          for _ in range(STUDIES)])
                    relative = np.abs(estimates / np.array([KM, VMAX]) - 1.0)
                    rows.append({"design": label, "samples": samples, "noise": noise, "iiv": iiv,
                                 "method": method, "studies": STUDIES,
                                 "km_median_relative_error": float(np.median(relative[:, 0])),
                                 "vmax_median_relative_error": float(np.median(relative[:, 1])),
                                 "km_not_positive": int(np.sum(estimates[:, 0] <= 0))})
    return {"schema_version": "mantra.effect-discovery-dynamic-note/v1",
            "truth": {"vmax": VMAX, "km": KM, "c0": C0, "horizon": HORIZON},
            "subjects": SUBJECTS, "studies": STUDIES, "rows": rows}


def page(report):
    def cell(design, noise, iiv, method):
        row = next(r for r in report["rows"] if (r["design"], r["noise"], r["iiv"], r["method"])
                   == (design, noise, iiv, method))
        return f"{row['km_median_relative_error']:.2f} / {row['vmax_median_relative_error']:.2f}"

    lines = ["| Sampling | Noise (log SD) | IIV in Vmax (log SD) | Finite differences: Km / Vmax | Weak form: Km / Vmax |",
             "|:---|---:|---:|---:|---:|"]
    for design in DESIGNS:
        for noise in NOISE:
            for iiv in (0.0, 0.3):
                lines.append(f"| {design} | {noise} | {iiv} | {cell(design, noise, iiv, 'derivative')} "
                             f"| {cell(design, noise, iiv, 'weak')} |")
    table = "\n".join(lines)
    dirty = " (working tree dirty)" if report.get("working_tree_dirty") else ""
    return f"""# Dynamic feasibility note (issue #227, optional; not production)

This note asks one narrow question and claims nothing for production: is weak-form or implicit
identification of a dynamical right-hand side relevant to noisy, sparsely sampled concentration
profiles? It is outside the issue's proposal engine, which regresses no state derivative.

`validation/scripts/sindy_effect_dynamic_note.py` simulates {report['subjects']} subjects after an
intravenous bolus with Michaelis-Menten elimination, `dC/dt = -Vmax C / (Km + C)`
(`Vmax = {VMAX}`, `Km = {KM}`, `C0 = {C0}` over {HORIZON:g} h), and pools them into the implicit
regression `Km C' + C C' + Vmax C = 0`, once with `C'` from centred finite differences and once
in the weak form, where test functions take the derivative instead of the data. Each cell is the
median relative error of `Km` and of `Vmax` over {report['studies']} simulated studies. Made at
`{str(report.get('head'))[:8]}`{dirty}.

{table}

What the numbers show (the script asserts each before it writes this page):

- On an exact, densely sampled profile finite differences recover both parameters. The weak form
  recovers `Km` and is about 30% off in `Vmax`: the trapezoid rule's error on its test functions
  enters a regression whose two columns are nearly collinear while elimination is saturated.
- Multiplicative noise of 5%, an assay's size, moves `Km` by a factor of about two or more in both
  forms at 25 samples. The noisy concentration is in every regressor, and the weak form, whose
  stated purpose is noise, is no better here.
- Between-subject variability in `Vmax` biases the pooled regression in both forms by more than
  100% in `Km` with no noise at all. A mixed-effects estimate of the right-hand side is a
  different method, not a setting of this one.
- At five samples per profile the weak form has too few points per test function and is worse
  than finite differences.

Neither form identified this right-hand side at the sampling density and noise of a
pharmacokinetic study, and the weak form's advantage did not appear.

So a follow-up on discovering dynamics from clinical profiles would not be a library swap in the
proposal engine. It would have to define, separately: which states are observed and how the
others are reconstructed; how the weak form (or any derivative) is built across doses, infusions
and other event discontinuities; where random effects enter the regression; and how a discovered
right-hand side is written in the model grammar. Discovery of unknown dynamics, for neural
components in particular, stays `gen:X`.

References: Mangan et al. 2016 (implicit SINDy for rational dynamics); Messenger and Bortz 2021
(weak SINDy).
"""


def claims(report):
    """The facts the page states, asserted of the report."""
    def error(design, noise, iiv, method, key="km"):
        row = next(r for r in report["rows"] if (r["design"], r["noise"], r["iiv"], r["method"])
                   == (design, noise, iiv, method))
        return row[f"{key}_median_relative_error"]

    dense = "25 samples"
    facts = [
        error(dense, 0.0, 0.0, "derivative") < 0.02 and error(dense, 0.0, 0.0, "derivative", "vmax") < 0.02,
        error(dense, 0.0, 0.0, "weak") < 0.05 and 0.2 < error(dense, 0.0, 0.0, "weak", "vmax") < 0.4,
        error(dense, 0.05, 0.0, "derivative") > 1.5 and error(dense, 0.05, 0.0, "weak") > 1.5,
        all(error(d, 0.0, 0.3, m) > 1.0 for d in DESIGNS for m in ("derivative", "weak")),
        all(error("5 samples", n, 0.0, "weak") > error("5 samples", n, 0.0, "derivative") for n in NOISE),
    ]
    if not all(facts):
        sys.exit(f"sindy_effect_dynamic_note.py: the report no longer supports the page's "
                 f"statements {[k for k, fact in enumerate(facts) if not fact]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report_path = LAYER / "reports" / "dynamic_note.json"
    if args.check:
        claims(json.loads(report_path.read_text()))
        text = page(json.loads(report_path.read_text()))
        if (LAYER / "dynamic_note.md").read_text() != text:
            sys.exit("sindy_effect_dynamic_note.py: dynamic_note.md differs from its report; rerun "
                     "`just sindy-effect-dynamic-note`")
        return
    np.seterr(all="ignore")
    report = run()
    claims(report)
    evidence_provenance.stamp(report, ROOT)
    write_json(report_path, report)
    (LAYER / "dynamic_note.md").write_bytes(page(report).encode())


if __name__ == "__main__":
    main()
