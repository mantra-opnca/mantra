#!/usr/bin/env python3
"""Render the numbers of `validation/sir/README.md` from its reports (issue #108, issue #174).

The arm tables are `reports/sir_tables.md` (written by `plot_sir.py --mode full`) spliced in as they
are; the study design, the df paragraph, the observations and the simulation-parity table are
formatted from `reports/sir_study.json`, `reports/sir_study_smoke.json`,
`reports/external_oracle.json` and `reports/sir_simulation_parity_check.json`. `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_sir.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

FIXTURE_LABEL = {
    "positive_only_well_characterized_oral": "positive-only",
    "mixed_real_bounded_well_characterized_oral": "mixed real/bounded",
}


def pct(x):
    return f"{x:.0%}"


def span(values, digits=2):
    lo, hi = min(values), max(values)
    a, b = f"{lo:.{digits}f}", f"{hi:.{digits}f}"
    return a if a == b else f"{a}-{b}"


def pct_span(values):
    a, b = pct(min(values)), pct(max(values))
    return a if a == b else f"{a}-{b}"


def per_fixture(values, fmt):
    """`a` when every fixture agrees, else `a (positive-only), b (mixed real/bounded)`."""
    texts = [fmt(v) for _, v in values]
    if len(set(texts)) == 1:
        return texts[0]
    return ", ".join(f"{t} ({FIXTURE_LABEL.get(f, f)})" for (f, _), t in zip(values, texts))


class Oracle:
    def __init__(self, oracle):
        self.iterations = {(e["fixture"], e["arm"]): e["iterations"] for e in oracle["per_iteration_df"]}
        self.study = {(r["fixture"], r["arm"]): r for r in oracle["study"]}
        self.fixtures = list(dict.fromkeys(e["fixture"] for e in oracle["per_iteration_df"]))

    def its(self, arm, key, which=None):
        out = []
        for fixture in self.fixtures:
            for k, it in enumerate(self.iterations[(fixture, arm)]):
                if which is None or k in which:
                    out.append(it[key])
        return out

    def first(self, arm, key):
        return [(f, self.iterations[(f, arm)][0][key]) for f in self.fixtures]

    def final(self, arm, key):
        return [(f, self.study[(f, arm)][key]) for f in self.fixtures]


def design_block(study, smoke):
    fixtures = study["fixtures"]
    arms = {a["arm"] if isinstance(a, dict) else a for f in fixtures for a in f["arms"]}
    subjects = sorted({f["subjects"] for f in fixtures})
    dims = sorted({f["dimension"] for f in fixtures})
    schedule = "/".join(f"({s['candidates']},{s['resamples']})" for s in study["schedule"])
    smoke_schedule = "/".join(f"({s['candidates']},{s['resamples']})" for s in smoke["schedule"])
    return (
        f"Fixtures are the qualified #39 populations ({'/'.join(map(str, subjects))} subjects, block CL/V IIV, "
        f"D = {'/'.join(map(str, dims))}, converged fit, all\n"
        "subjects evaluated, no boundary diagnostics, eta-SD shrinkage below 20%); the harness refuses to run\n"
        f"otherwise. Full study: {study['seeds']} seeds x {len(arms)} arms x {len(fixtures)} charts on a {schedule} schedule\n"
        f"(`just sir-full`); `just validation` runs a {smoke['seeds']}-seed {len(smoke['schedule'])}-iteration smoke slice "
        f"on {smoke_schedule}. Every arm shares the fitted\n"
        "point, normal streams, candidate counts, measure and failure handling; an arm differs only in what its\n"
        "name says."
    )


def df_intro_block(o):
    conv = per_fixture(o.first("block_covariance_weighted_adaptation", "proposal_df_ratio"), lambda v: f"{v:.2f}")
    control = span(o.its("under_dispersed_proposal_control", "proposal_df_ratio"))
    return (
        "**Per-iteration apparent df (PsN-style).** The empirical df of a sample is `mean(dOFV)`, reported as a\n"
        "ratio to `D`. Table cells are `proposal df -> resample df (share of seeds with resample below proposal)`.\n"
        "For every proposal at least as wide as the target the SIR resample has lower apparent df than the proposal\n"
        "at every iteration (the oracle gates this at >= 90% of seeds per iteration), and the relation reverses for\n"
        "the under-dispersed control, where the weights pull the resample outward and the proposal never reaches\n"
        f"chi-square (proposal df {control}). The conventional block-covariance proposal is *not* under-dispersed on these fixtures\n"
        f"(df ratio {conv} at iteration 1)."
    )


def expected_product_sentence(o, ep, candidates):
    """The expected-product arm: under-dispersed and flagged while its fixed block was conditional on
    the random effects (`J^T R^-1 J` at eta = 0), not since issue #330 made it the linearized marginal
    law's. Which one the report shows is read from it, never assumed."""
    flagged = [v for _, v in o.final(ep, "final_proposal_under_dispersed_fraction")]
    numbers = (
        f"df {span([v for _, v in o.first(ep, 'proposal_df_ratio')])} at iteration 1, final mean ESS "
        f"{span([v for _, v in o.final(ep, 'final_mean_ess')], 0)} of\n  {candidates}, final proposal "
        f"flagged in {pct_span(flagged)} of seeds"
    )
    if max(flagged) > 0.0:
        return (
            f"* The expected-product proposal is under-dispersed on both charts ({numbers}) and is "
            "correctly flagged; it is not a better initializer here."
        )
    return (
        f"* The expected-product proposal is not under-dispersed on either chart ({numbers}): its fixed "
        "block is the linearized marginal law's information (issue #330). While that block was "
        "`J^T R^-1 J` at eta = 0, conditional on the random effects, it was under-dispersed and flagged in "
        "every seed."
    )


def observations_block(o, schedule):
    wa = "block_covariance_weighted_adaptation"
    na = "block_covariance_no_adaptation"
    fo = "full_observed_geometry_weighted_adaptation"
    ep = "expected_product_geometry_weighted_adaptation"
    psn = "block_covariance_psn_compat"
    ctl = "under_dispersed_proposal_control"
    scr = "under_dispersed_first_proposal_screened"
    inf = "under_dispersed_proposal_inflated"
    om = "omega_sd_inflated_1_5"
    later = set(range(1, len(schedule)))
    candidates = schedule[0]["candidates"]
    return "\n".join(
        [
            "* Weighted second-moment adaptation raises the *next proposal's* df to "
            f"{span(o.its(wa, 'proposal_df_ratio', later))} after iteration 1 (it absorbs the heavy tail of",
            f"  the weights) while the resample stays at {span(o.its(wa, 'resample_df_ratio'))}; unadapted reuse of the conventional proposal is",
            f"  steadier (proposal {span(o.its(na, 'proposal_df_ratio'))}, resample {span(o.its(na, 'resample_df_ratio'))}).",
            expected_product_sentence(o, ep, candidates),
            "  Full-observed geometry matches the",
            f"  conventional block covariance (resample df {span(o.its(fo, 'resample_df_ratio'))}, final mean ESS "
            f"{span([v for _, v in o.final(fo, 'final_mean_ess')], 0)} against {span([v for _, v in o.final(wa, 'final_mean_ess')], 0)} under the same adaptation). Judged on the",
            "  resampled-dOFV and summary criteria, no geometry proposal is *better* than the conventional one.",
            "* The PsN-compatibility arm (capped no-replacement + Box-Cox + correlation cap 0.8) produces a resample",
            f"  systematically narrower than chi-square (final df {span([v for _, v in o.final(psn, 'final_mean_df_ratio')])}) "
            f"and flags its own proposal as under-dispersed in {per_fixture(o.final(psn, 'final_proposal_under_dispersed_fraction'), pct)}",
            "  of seeds. That is a property of the named policy as implemented here, and is not compared with PsN",
            "  itself (no versioned direct comparison has been run).",
            "* The under-dispersed control passes the forward at-or-below rule in "
            f"{pct_span([v for _, v in o.final(ctl, 'resample_adequate_fraction_all_iterations')])} of seed-iterations "
            f"(resample df {span(o.its(ctl, 'resample_df_ratio'))}) while being",
            "  wrong; only the df ratio, the reverse statistic and the proposal flag expose it. `first_proposal =",
            "  screen_and_inflate` widens the 5% start until the first proposal is not significantly below chi-square",
            f"  (df {per_fixture(o.first(scr, 'proposal_df_ratio'), lambda v: f'{v:.2f}')} at iteration 1), and the "
            f"`InflateWhenUnderDispersed` width policy recovers by iteration 2 (proposal df {span(o.its(inf, 'proposal_df_ratio', {1}))}).",
            "  Screening redraws candidates, and all screened candidates stay in the denominators. After screening, "
            f"{per_fixture(o.final(scr, 'final_proposal_under_dispersed_fraction'), pct)}",
            "  of seeds still flag the final proposal, consistent with the DKW test's own false-positive rate at",
            "  alpha = 0.01 across three iterations plus a marginal width.",
            "* Per-type inflation (Omega SD x1.5) puts the first proposal at df "
            f"{span([v for _, v in o.first(om, 'proposal_df_ratio')])} (well above chi-square) and the",
            f"  final resample returns to {span([v for _, v in o.final(om, 'final_mean_df_ratio')])}; "
            f"{pct_span([v for _, v in o.final(om, 'final_resample_adequate_fraction')])} of seeds pass the final-iteration adequacy test.",
            "* Not established: agreement with PsN's SIR; behaviour on sparse or dense-Omega problems; coverage of the",
            "  resample as a confidence region (it is a dOFV-calibrated sample, not a coverage claim).",
        ]
    )


def parity_block(parity):
    rows = []
    for key, label in (("geometry", "geometry"), ("sir", "SIR")):
        p = parity["providers"][key]
        rows.append(
            [
                label,
                f"`{p['draw_construction']}`",
                str(p["replicates"]),
                str(p["records"]),
                f"{p['median_prediction_cv_across_replicates']:.3f}",
            ]
        )
    return table(
        ["provider", "draw construction", "replicates", "records", "median prediction CV across replicates"],
        ["---"] * 5,
        rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "sir"
    reports = layer / "reports"
    study = json.loads((reports / "sir_study.json").read_text())
    smoke = json.loads((reports / "sir_study_smoke.json").read_text())
    oracle = Oracle(json.loads((reports / "external_oracle.json").read_text()))
    parity = json.loads((reports / "sir_simulation_parity_check.json").read_text())
    render(
        layer / "README.md",
        {
            "study-design": design_block(study, smoke),
            "df-intro": df_intro_block(oracle),
            "arm-tables": (reports / "sir_tables.md").read_text(),
            "observations": observations_block(oracle, study["schedule"]),
            "parity": parity_block(parity),
        },
        args.check,
        "python3 validation/scripts/render_sir.py .",
    )


if __name__ == "__main__":
    main()
