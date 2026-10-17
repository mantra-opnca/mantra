#!/usr/bin/env python3
"""Render the recovery tables, the tied-variance statement and the two uncertainty tables of
`validation/covariance_replication/README.md` from its committed reports and truth model (issue #174).
`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_covariance_replication.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

UNCERTAINTY_ORDER = [
    "omega_variance[ETA_CL]",
    "omega_variance[ETA_V]",
    "omega_covariance[ETA_V,ETA_CL]",
    "omega_variance[ETA_KA]",
    "omega_covariance[ETA_KA,ETA_CL]",
    "omega_covariance[ETA_KA,ETA_V]",
]


class Layer:
    def __init__(self, root):
        self.dir = Path(root) / "validation" / "covariance_replication"

    def report(self, name):
        return json.loads((self.dir / "reports" / f"{name}.json").read_text())

    def truth(self):
        model = json.loads((self.dir / "fixtures" / "truth.model.json").read_text())["scientific_model"]
        block = model["random_effects"][0]
        values = {p["id"]: p["value"] for p in model["parameters"]}
        for i, effect in enumerate(block["effects"]):
            values[f"omega[{effect}]"] = block["covariance"][i][i]
        return values


def parameter(fit, name):
    return next(p["value"] for p in fit["model"]["parameters"] if p["id"] == name)


def variance(fit, effect):
    block = fit["model"]["random_effects"][0]
    i = block["effects"].index(effect)
    return block["covariance"][i][i]


def recovery_table(fit, truth, digits_omega, bold_ka=False):
    rows = []
    for name, digits in (("CL", 3), ("V", 3), ("Ka", 3)):
        rows.append([name, f"{truth[name]:g}", f"{parameter(fit, name):.{digits}f}"])
    for effect, label in (("ETA_CL", "ω(CL)"), ("ETA_KA", "ω(Ka)")):
        cell = f"{variance(fit, effect):.{digits_omega}f}"
        rows.append([label, f"{truth[f'omega[{effect}]']:g}", f"**{cell}**" if bold_ka and effect == "ETA_KA" else cell])
    return table(["Parameter", "Truth", "Recovered"], ["---", "---:", "---:"], rows)


def untied_block(layer):
    return recovery_table(layer.report("fit_untied"), layer.truth(), 4)


def tied_block(layer):
    return recovery_table(layer.report("fit_tied"), layer.truth(), 6, bold_ka=True)


def tied_convergence_block(layer):
    fit = layer.report("fit_tied")
    verdict = "converged" if fit["converged"] else "did **not** converge"
    return (
        "`fit_tied.json` (`mantra fit initial.model.json population.events.json --optimizer rtr\n"
        f"--max-iterations 200`), {verdict} in {len(fit['iterations'])} iterations from the same perturbed starting point as the\n"
        "untied control:"
    )


def dimension_counts(fit, uncertainty):
    """Effects of the block, those not replicas of another effect, and the fitted metric's Omega coordinates."""
    block = fit["model"]["random_effects"][0]
    effects = len(block["effects"])
    replicas = sum(len(group) for same in block.get("same", []) for group in same["replicas"])
    coordinates = sum(1 for name in uncertainty["metric"]["parameters"] if name.startswith("omega_log_cholesky_"))
    return effects, effects - replicas, coordinates


def counts_block(layer):
    rows = []
    for label, fit, uncertainty in (
        ("tied (`truth.model.json`, `ETA_KA` same as `ETA_CL`)", "fit_tied", "uncertainty_tied_fit"),
        ("untied (`initial_untied.model.json`)", "fit_untied", "uncertainty_untied_fit"),
    ):
        effects, free, coordinates = dimension_counts(layer.report(fit), layer.report(uncertainty))
        rows.append([label, str(effects), str(free), str(coordinates)])
    return table(
        ["Model", "`eta_dimension()`", "`omega_free_dimension()`", "`omega_coordinate_dimension()`"],
        ["---", "---:", "---:", "---:"],
        rows,
    )


def tied_reading_block(layer):
    tied, untied = layer.report("fit_tied"), layer.report("fit_untied")
    cl, ka = variance(tied, "ETA_CL"), variance(tied, "ETA_KA")
    same = "the same floating-point value" if cl == ka else "**different values**"
    return (
        f"`ω(CL)` and `ω(Ka)` land on {same}, `{ka!r}` in both cells of the fitted `random_effects[0].covariance` matrix, "
        "because they are the same free coordinate, not two independently converged estimates that happen to agree. In the "
        f"untied control the two variances converge to different numbers ({variance(untied, 'ETA_CL'):.4f} vs. "
        f"{variance(untied, 'ETA_KA'):.4f}): that difference is what declaring `same` removes."
    )


def uncertainty_rows(report):
    by = {s["descriptor"]["parameter"]: s for s in report["parameter_summaries"]}
    rows = []
    for name in UNCERTAINTY_ORDER:
        s = by[name]
        derivation = s["descriptor"]["derivation"]
        label = derivation["kind"]
        if label == "tied_to":
            label = f"tied_to({derivation['source_parameter']})"
        estimate, sd = s["natural"]["estimate"], s["natural"]["standard_deviation"]
        if label.startswith("tied_to"):
            rows.append([f"`{name}`", f"**{estimate:.6f}**", f"**{sd:.6f}**", f"**{label}**"])
        else:
            rows.append([f"`{name}`", f"{estimate:.6f}", f"{sd:.6f}", label])
    return table(["Natural parameter", "Value", "Std. error", "Derivation"], ["---", "---:", "---:", "---"], rows)


def fitted_uncertainty_block(layer):
    return uncertainty_rows(layer.report("uncertainty_tied_fit"))


def truth_uncertainty_block(layer):
    return uncertainty_rows(layer.report("uncertainty_tied_at_truth"))


def truth_reading_block(layer):
    untied = layer.report("uncertainty_untied_fit")
    by = {s["descriptor"]["parameter"]: s["natural"] for s in untied["parameter_summaries"]}
    cl, ka = by["omega_variance[ETA_CL]"], by["omega_variance[ETA_KA]"]
    tied = {s["descriptor"]["parameter"]: s["natural"] for s in layer.report("uncertainty_tied_at_truth")["parameter_summaries"]}
    cross = tied["omega_covariance[ETA_V,ETA_CL]"]
    return (
        "`ETA_KA`'s variance is reported bit-identical in value and standard error to `ETA_CL`'s, never independently "
        "(mis-)computed; its forced-zero cross terms report exactly "
        f"`{tied['omega_covariance[ETA_KA,ETA_CL]']['standard_deviation']:.1f}` standard error (a structural constant has no uncertainty); "
        f"and `ETA_V`'s independent covariance with `ETA_CL` ({cross['estimate']:.1f} at truth, but a free parameter, unlike the "
        f"forced-zero cells) keeps its own nonzero standard error ({cross['standard_deviation']:.4f}). In the untied fit, "
        "`ETA_CL`'s and `ETA_KA`'s variances are separately estimated, with different standard errors "
        f"({cl['estimate']:.4f} ± {cl['standard_deviation']:.4f} vs. {ka['estimate']:.4f} ± {ka['standard_deviation']:.4f}): "
        "what declaring `same` changes."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Layer(args.root)
    render(
        layer.dir / "README.md",
        {
            "counts": counts_block(layer),
            "untied": untied_block(layer),
            "tied-convergence": tied_convergence_block(layer),
            "tied": tied_block(layer),
            "tied-reading": tied_reading_block(layer),
            "fitted-uncertainty": fitted_uncertainty_block(layer),
            "truth-uncertainty": truth_uncertainty_block(layer),
            "truth-reading": truth_reading_block(layer),
        },
        args.check,
        "python3 validation/scripts/render_covariance_replication.py .",
    )


if __name__ == "__main__":
    main()
