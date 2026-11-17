"""Asserts what `validation/causal_er/README.md` states (issue #281), from its reports.

    uv run python3 validation/scripts/verify_causal_er.py . --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_tier  # noqa: E402

COMPARATORS = [
    "Logistic (Early)", "Logistic (SS)", "Logistic (TAE)",
    "Survival (Early)", "Survival (SS)", "Survival (TAE)",
    "TV Survival", "Adj. TV Survival",
]


def check(condition, message):
    if not condition:
        raise SystemExit(f"verify_causal_er: {message}")


def row(rows, method):
    return next(r for r in rows if r["method"] == method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation/causal_er"
    summary = json.loads(evidence_tier.report_path(layer / "reports", "summary", args.mode).read_text())
    full = args.mode == "full"

    for scenario, d in summary["denominators"].items():
        check(d["succeeded"] + len(d["failed"]) == d["requested"], f"{scenario}: a replicate left its denominator")
        check(d["oracle_failed"] == 0, f"{scenario}: the independent g-formula failed on {d['oracle_failed']} replicates")
        check(d["exposure_rms_error"] < 0.03, f"{scenario}: imputed exposure RMS error {d['exposure_rms_error']:.3f}")

    # The independent analyses ran wherever MANTRA did, in every fixture.
    ex = summary["extras"]
    for name in ("no_confounding", "sparse_pk", "missing_and_censored"):
        check(ex[name]["oracle_failed"] == 0, f"{name}: the independent analyses failed on {ex[name]['oracle_failed']} replicates")
    for step in ex["positivity_ladder"]:
        check(step["oracle_failed"] == 0, f"ladder gamma_B={step['gamma_b']}: the independent analyses failed")

    # MANTRA and the independent g-formula agree on the same imputed exposures to Monte Carlo error.
    for scenario, levels in summary["agreement"].items():
        for level, a in levels.items():
            check(abs(a["mean_difference_pp"]) < (1.0 if full else 3.0),
                  f"{scenario} e={level}: mean MANTRA - oracle {a['mean_difference_pp']:.2f} pp")
            check(a["rms_z"] < (2.0 if full else 4.0), f"{scenario} e={level}: RMS z {a['rms_z']:.2f}")

    # The plausible wrong implementation is caught: holding the mediator at its first value. The
    # dose-mediated scenario's biomarker carries most of the effect; the PK-mediated one's mutant is
    # reported, not asserted.
    for scenario, threshold in (("dose", 10.0),):
        frozen = row(summary["accuracy"][scenario], "Frozen-mediator mutant")
        mantra = row(summary["accuracy"][scenario], "MANTRA g-formula")
        check(abs(frozen["R(e=2)"]["bias"]) > threshold, f"{scenario}: the frozen-mediator mutant's bias {frozen['R(e=2)']['bias']:.2f} is not detectable")
        check(abs(frozen["R(e=2)"]["bias"]) > 2 * abs(mantra["R(e=2)"]["bias"]), f"{scenario}: the mutant is no worse than MANTRA")

    if full:
        for scenario in ("dose", "pk"):
            rows = summary["accuracy"][scenario]
            mantra = row(rows, "MANTRA g-formula")
            for q in ("ATE", "R(e=1)", "R(e=2)"):
                check(abs(mantra[q]["bias"]) < 2.5, f"{scenario} {q}: MANTRA bias {mantra[q]['bias']:.2f} pp")
            worst = min(row(rows, m)["ATE"]["rmse"] for m in COMPARATORS)
            check(mantra["ATE"]["rmse"] < worst,
                  f"{scenario}: MANTRA ATE RMSE {mantra['ATE']['rmse']:.2f} is not below every comparator's ({worst:.2f})")
        # Direction of each comparator's error, as the README states it: in the dose-mediated scenario
        # the early metrics overstate the risk at both levels and every other metric shrinks the ATE;
        # in the PK-mediated one every comparator overstates the size of the (negative) ATE.
        dose, pk = summary["accuracy"]["dose"], summary["accuracy"]["pk"]
        for m in ("Logistic (Early)", "Survival (Early)"):
            check(row(dose, m)["R(e=1)"]["bias"] > 0 and row(dose, m)["R(e=2)"]["bias"] > 0, f"dose: {m} does not overstate the risk")
        for m in COMPARATORS:
            if "Early" not in m:
                check(row(dose, m)["ATE"]["bias"] < -2.0, f"dose: {m} does not shrink the ATE")
            check(row(pk, m)["ATE"]["bias"] < -2.0, f"pk: {m} does not overstate the size of the ATE")
        # Both wrong implementations are detectable in the dose-mediated scenario.
        for m, threshold in (("Frozen-mediator mutant", 10.0), ("Current-exposure mutant", 4.0)):
            r = row(dose, m)["R(e=2)"]
            check(abs(r["bias"]) > threshold * r["bias_se"], f"dose: the {m} is within {threshold} SE of the truth")
        # Positivity: support at the high levels falls along the ladder, while MANTRA's correctly
        # specified models keep the bias small (support loss means reliance on extrapolation).
        for step in summary["extras"]["positivity_ladder"]:
            for level, bias in step["bias_pp"].items():
                check(abs(bias) < 3.0, f"ladder gamma_B={step['gamma_b']} e={level}: MANTRA bias {bias:.2f} pp")
        ladder = summary["extras"]["positivity_ladder"]
        check(ladder[-1]["supported_fraction"]["2.0"] < 0.25 < ladder[0]["supported_fraction"]["2.0"],
              "support at e = 2 does not collapse along the ladder")
        for name in ("sparse_pk", "missing_and_censored"):
            mantra = row(summary["extras"][name]["accuracy"], "MANTRA g-formula")
            check(abs(mantra["ATE"]["bias"]) < 3.0, f"{name}: MANTRA ATE bias {mantra['ATE']['bias']:.2f} pp")
        nc = summary["extras"]["no_confounding"]["accuracy"]
        for method in ("MANTRA g-formula", "TV Survival"):
            check(abs(row(nc, method)["ATE"]["bias"]) < 3.0,  # both agree with the truth
                  f"no confounding: {method} ATE bias {row(nc, method)['ATE']['bias']:.2f} pp")

    # The forced failure stays in its denominator, named by stage and reason.
    failures = summary["extras"]["failed_replicate"]["failures"]
    check(len(failures) == 1 and failures[0]["stage"] == "causal_er" and "hold 0 events" in failures[0]["reason"],
          f"the forced failure is not recorded as expected: {failures}")
    # Censoring and missing biomarker values are counted, not dropped.
    mc = summary["extras"]["missing_and_censored"]
    check(mc["censored_subjects"] > 0, "no administratively censored subject was counted")
    check(any("missing_B" in reasons for e in mc["excluded_rows"] for reasons in e.values()),
          "rows with a missing biomarker were not counted by reason")
    # Positivity degrades along the stress ladder at the highest level.
    ladder = summary["extras"]["positivity_ladder"]
    top = str(max(float(k) for k in ladder[0]["supported_fraction"]))
    check(ladder[-1]["supported_fraction"][top] <= ladder[0]["supported_fraction"][top],
          "support at the highest level does not fall along the ladder")
    if full:
        coverage(layer / "reports")
    print(f"verify_causal_er ({args.mode}): ok")


def coverage(reports):
    """The coverage section's claims, from the on-demand arms that exist."""
    arms = {a: json.loads((reports / f"coverage_{a}.json").read_text())
            for a in ("pilot", "standard", "extended") if (reports / f"coverage_{a}.json").exists()}
    quantities = [(q, t) for q in ("1.0", "2.0", "rd") for t in ("coverage", "population_coverage")]
    for arm, r in arms.items():
        if arm == "pilot":
            continue
        for name, f in r["fixtures"].items():
            s = f["summary"]
            for method in ("refit", "fixed_imputation"):
                check(s[method]["succeeded"] == s[method]["trials"], f"{arm} {name}: a {method} trial failed")
            gap = max(abs(s["refit"][q][t] - s["fixed_imputation"][q][t]) for q, t in quantities)
            check(gap <= 0.01 + 1e-9, f"{arm} {name}: refit and fixed imputation differ by {gap:.3f}")
        for target in ("coverage", "population_coverage"):
            check(all(v != "nominal" and v != "validated_alternative" for v in r["verdict"][target].values()),
                  f"{arm}: a method passes the pre-declared band against {target}, which the README denies")
    if "standard" not in arms or "extended" not in arms:
        return
    standard, extended = arms["standard"], arms["extended"]
    dose_s, dose_e = standard["fixtures"]["dose"]["summary"], extended["fixtures"]["dose"]["summary"]

    def implied(s):
        return s["refit"]["rd"]["mean_width"] / 3.92 / s["empirical_sd_rd"]

    check(round(dose_s["refit"]["rd"]["coverage"], 2) == 0.87 and round(dose_s["refit"]["rd"]["population_coverage"], 2) == 0.88,
          "the standard arm's dose RD coverage is not the README's 0.87 / 0.88")
    check(round(dose_e["refit"]["rd"]["coverage"], 2) == 0.91 and round(dose_e["refit"]["rd"]["population_coverage"], 2) == 0.94,
          "the extended arm's dose RD coverage is not the README's 0.91 / 0.94")
    check(round(1 - implied(dose_s), 2) == 0.15 and round(1 - implied(dose_e), 2) == 0.05,
          f"implied SE shortfall {1 - implied(dose_s):.3f} / {1 - implied(dose_e):.3f}, README says 15% / 5%")
    lowest = min(extended["fixtures"][n]["summary"]["refit"][q][t] for n in extended["fixtures"] for q, t in quantities)
    check(round(lowest, 3) == 0.908, f"the extended arm's lowest refit coverage is {lowest:.3f}, README says 0.908")
    check(extended["tolerance"]["points"] == 0.02, "the tolerance is not the README's 2 points")
    for target in ("coverage", "population_coverage"):
        v = extended["verdict_tolerant"][target]
        check(v == {"refit": "nominal", "fixed_imputation": "validated_alternative", "delta": "not_validated"},
              f"extended tolerant verdict against {target} is {v}")
        check(standard["verdict_tolerant"][target]["refit"] == "not_nominal",
              f"the standard arm passes the tolerance against {target}, which the README denies")
    delta = extended["fixtures"]["pk"]["summary"]["delta"]["1.0"]
    check(round(delta["coverage"], 2) == 0.90 and round(delta["population_coverage"], 2) == 0.89,
          "the delta interval's PK psi(1) coverage is not the README's 0.90 / 0.89")


if __name__ == "__main__":
    main()
