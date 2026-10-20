"""Renders the MBMA biomarker meta-analysis figure and README block (issue #206).

Reads `validation/mbma/fixtures/biomarker_meta_analysis.truth.json` (written by
`validation/scripts/generate_mbma_biomarker_trials.py`) and the two fit reports produced by
`just mbma-biomarker-meta-analysis-full` (moved off `just validation`'s inline path by issue #224
— the real 100-iteration fit pair cost ~108s inline; `crates/mantra-fit/tests/mbma_recovery.rs`
remains the primary, every-commit MBMA recovery coverage via `just check`), and writes:

  validation/mbma/assets/mbma-biomarker-meta-analysis.{png,svg}

splicing the generated example block into `validation/mbma/README.md`. Nothing in that block is
typed by hand.

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""

import json
import pathlib
import re
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/mbma"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

TRUTH = json.loads((DIR / "fixtures/biomarker_meta_analysis.truth.json").read_text())
EVENTS = json.loads((DIR / "fixtures/biomarker_meta_analysis.events.json").read_text())
FIT = json.loads((DIR / "reports/biomarker_fit.json").read_text())
NAIVE = json.loads((DIR / "reports/biomarker_naive_fit.json").read_text())

# The composite must recover every estimated parameter; the control — the same structural model
# scored the way standard practice scores it — must be visibly wrong about the between-patient SD,
# which is the quantity censoring and the order-statistic structure both bear on.
RECOVERY_TOL = {"R0": 0.10, "KOUT": 0.10, "IC50": 0.15, "SIGMA_ADD": 0.10}
OMEGA_TOL = 0.30
CONTROL_MIN_BIAS = 0.30


def pct(value):
    return f"{100.0 * value:+.1f}%"


def estimates(report):
    values = {
        parameter["id"]: parameter["value"] for parameter in report["model"]["parameters"]
    }
    values["OMEGA_R0"] = report["model"]["random_effects"][0]["covariance"][0][0] ** 0.5
    return values


truth = dict(TRUTH["truth"])
truth["OMEGA_R0"] = TRUTH["omega_r0"]
start = dict(TRUTH["start"])
fitted = estimates(FIT)
naive = estimates(NAIVE)
summaries = [
    record for record in EVENTS["records"] if record["kind"] == "aggregate_observation"
]


def reports_quartiles(record):
    return isinstance(record["statistics"]["q1"], (int, float))


# ---- checks ------------------------------------------------------------------------------------

quartile_records = [record for record in summaries if reports_quartiles(record)]
mean_records = [record for record in summaries if not reports_quartiles(record)]
assert quartile_records and mean_records, (
    "the example exists to show one endpoint scoring both reporting styles, so the dataset must "
    "contain both"
)
for group, label in ((mean_records, "mean"), (quartile_records, "quartile")):
    censored = max(
        record["statistics"]["n_blq"] / record["statistics"]["n"] for record in group
    )
    assert censored > 0.05, (
        f"the {label}-reporting trials must actually censor, or the composite's correction is "
        f"untested here; worst fraction {censored}"
    )

for report, label in ((FIT, "composite"), (NAIVE, "naive control")):
    assert report["converged"], f"the {label} fit must converge"

for name, tolerance in RECOVERY_TOL.items():
    error = (fitted[name] - truth[name]) / truth[name]
    assert abs(error) < tolerance, (
        f"the composite must recover {name}: got {fitted[name]}, truth {truth[name]} ({pct(error)})"
    )
omega_error = (fitted["OMEGA_R0"] - truth["OMEGA_R0"]) / truth["OMEGA_R0"]
assert abs(omega_error) < OMEGA_TOL, f"between-arm SD recovered to {pct(omega_error)}"

control_error = (naive["SIGMA_ADD"] - truth["SIGMA_ADD"]) / truth["SIGMA_ADD"]
assert control_error > CONTROL_MIN_BIAS, (
    "the control must be visibly biased on the between-patient SD, otherwise the composite's "
    f"corrections earn nothing here; it recovered {naive['SIGMA_ADD']} against {truth['SIGMA_ADD']}"
)

# ---- the figure --------------------------------------------------------------------------------

fig, (left, right) = plt.subplots(
    1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]}
)

doses = TRUTH["doses"]
colours = plt.get_cmap("viridis")([0.1 + 0.8 * index / (len(doses) - 1) for index in range(len(doses))])
dose_colour = {dose: colours[index] for index, dose in enumerate(doses)}
arm_dose = {arm["arm"]: arm["dose"] for arm in TRUTH["arms"]}
arm_reports = {arm["arm"]: arm["reports"] for arm in TRUTH["arms"]}

for subject in FIT["population_evaluation"]["subjects"]:
    arm = subject["subject"]
    colour = dose_colour[arm_dose[arm]]
    times = [record["time"] for record in subject["predictions"]]
    left.plot(
        times,
        [record["prediction"] for record in subject["predictions"]],
        "-",
        color=colour,
        lw=1.1,
        alpha=0.55,
        zorder=2,
    )
    left.plot(
        times,
        [record["observation"] for record in subject["predictions"]],
        "o" if arm_reports[arm] == "mean" else "s",
        ms=4.5,
        color=colour,
        alpha=0.9,
        markeredgecolor="none",
        zorder=3,
    )
for limit, label in (
    (TRUTH["mean_lloq"], "assay limit, mean-reporting trials"),
    (TRUTH["quantile_lloq"], "assay limit, quartile-reporting trials"),
):
    left.axhline(limit, color=ds.PINK, lw=1.0, ls="--", alpha=0.8)
    left.annotate(
        label,
        (min(TRUTH["times"]), limit),
        textcoords="offset points",
        xytext=(4, 4),
        ha="left",
        fontsize=7.5,
        color=ds.PINK,
    )
left.set_xlabel("time (days)")
left.set_ylabel("biomarker (ng/mL)")
left.set_title(
    "What 30 published arms reported, and what the fitted model predicts\n"
    "(circles: a trial that reported a mean; squares: one that reported a median)",
    fontsize=10,
)
handles = [
    plt.Line2D([], [], color=dose_colour[dose], lw=2.4, label=f"{dose:g} mg") for dose in doses
]
left.legend(handles=handles, fontsize=7.5, ncol=5, loc="upper center", title="dose", title_fontsize=7.5)
left.grid(True, alpha=0.3)

names = ["R0", "KOUT", "IC50", "SIGMA_ADD", "OMEGA_R0"]
positions = range(len(names))
height = 0.34
for offset, values, colour, label in (
    (-height / 2, fitted, ds.TEAL, "one aggregate_likelihood, two guarded terms"),
    (height / 2, naive, ds.PINK, "control: every value read as a plain mean"),
):
    errors = [100.0 * (values[name] - truth[name]) / truth[name] for name in names]
    bars = right.barh(
        [position + offset for position in positions],
        errors,
        height=height,
        color=colour,
        alpha=0.85,
        label=label,
    )
    for bar, error in zip(bars, errors):
        right.annotate(
            f"{error:+.0f}%",
            (error, bar.get_y() + bar.get_height() / 2),
            textcoords="offset points",
            xytext=(6 if error >= 0 else -6, 0),
            ha="left" if error >= 0 else "right",
            va="center",
            fontsize=7.5,
            color=colour,
        )
right.axvline(0.0, color=ds.TEXT_MUTED, lw=1.0)
right.set_yticks(list(positions))
right.set_yticklabels(names, fontsize=9)
right.invert_yaxis()
right.set_xlabel("relative error of the estimate (%)")
right.set_xlim(-40.0, 105.0)
right.set_title(
    "Recovery from the published summaries alone\n"
    "(same data, same structural model, different scoring)",
    fontsize=10,
)
right.legend(fontsize=7.5, loc="lower right")
right.grid(True, axis="x", alpha=0.3)

fig.tight_layout()
for extension in ("png", "svg"):
    fig.savefig(ASSETS / f"mbma-biomarker-meta-analysis.{extension}", dpi=140)
plt.close(fig)

# ---- the README block --------------------------------------------------------------------------

worst_mean_censoring = max(
    record["statistics"]["n_blq"] / record["statistics"]["n"] for record in mean_records
)
worst_quartile_censoring = max(
    record["statistics"]["n_blq"] / record["statistics"]["n"] for record in quartile_records
)

lines = [
    "### A biomarker meta-analysis whose trials reported different summaries",
    "",
    f"{len(TRUTH['arms'])} published arms across {len(TRUTH['arms']) // len(doses)} trials of a "
    f"drug that suppresses production of a biomarker: an indirect-response model "
    f"`dR/dt = KOUT*(R0*IC50/(IC50 + Drug) - R)` on a drug with known PK. "
    f"{len(mean_records)} of the {len(summaries)} published summaries are a **mean and SD**, "
    f"{len(quartile_records)} are a **median and interquartile range**, and every one of them "
    f"reports how many patients fell below that trial's own assay limit — up to "
    f"{worst_mean_censoring:.0%} of an arm in the trials reporting means and "
    f"{worst_quartile_censoring:.0%} in those reporting quartiles. The two styles describe the "
    f"same biomarker with the same between-patient SD, so they cannot be split across two "
    f"endpoints (issue #46); one `aggregate_likelihood` scores both, each term guarded on the "
    f"reporting style it describes:",
    "",
    "| term | guard | what it scores |",
    "|---|---|---|",
    "| `reported_mean` | `has_summary(\"sd\")` | `mbma_truncated_summary`: the reported mean "
    "against the truncated moments, jointly with the count below the limit |",
    "| `reported_quartiles` | `has_summary(\"q1\")` | `mbma_order_statistic_summary`: the exact "
    "joint density of the reported median and quartiles |",
    "| `quartile_trial_blq_count` | `has_summary(\"q1\")` | a hand-written `custom` term: the "
    "count below the limit **conditional on the reported first quartile**, exactly "
    "`Binomial(0.25(n+1) - 1, F(c)/F(q1))` |",
    "",
    "The first two are the named composites used as *terms* — they lower into the outer list "
    "rather than nesting. The third is the general mechanism doing what no named kind covers: "
    "the unconditional `Binomial(n, F(c))` would double-count what the quartiles already say, "
    "and conditioning on `q1` is what makes the factorization exact.",
    "",
    f"The patient-level data are drawn and summarised by "
    f"[`generate_mbma_biomarker_trials.py`](../scripts/generate_mbma_biomarker_trials.py) with "
    f"scipy, never by MANTRA's own simulation, then fitted through the default `Rtr` from a start "
    f"{start['KOUT'] / truth['KOUT']:.1f}x off on $K_{{out}}$ and "
    f"{start['IC50'] / truth['IC50']:.2f}x off on $IC_{{50}}$.",
    "",
    "| parameter | truth | start | fitted | rel. err | control | rel. err |",
    "|---|--:|--:|--:|--:|--:|--:|",
]
for name in names:
    started = start[name]
    lines.append(
        "| `{}` | {:g} | {:g} | {:.4g} | {} | {:.4g} | {} |".format(
            name,
            truth[name],
            started,
            fitted[name],
            pct((fitted[name] - truth[name]) / truth[name]),
            naive[name],
            pct((naive[name] - truth[name]) / truth[name]),
        )
    )
lines += [
    "",
    f"The control is the same structural model and the same data scored the way standard practice "
    f"scores them: every published value read as a plain mean of `n` patients — the medians "
    f"included, as the Wan/Luo conversion would — with no correction for the patients below each "
    f"assay's limit. It recovers the structural parameters passably and the between-patient SD at "
    f"{pct(control_error)}, because that is the parameter both corrections bear on.",
    "",
    "![Biomarker meta-analysis](assets/mbma-biomarker-meta-analysis.png)",
]

block = "<!-- example:start -->\n" + "\n".join(lines) + "\n<!-- example:end -->"
readme = DIR / "README.md"
text = readme.read_text()
if "<!-- example:start -->" in text:
    text = re.sub(
        r"<!-- example:start -->.*<!-- example:end -->", lambda _m: block, text, flags=re.S
    )
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())

print(
    f"wrote the biomarker meta-analysis figure and README block "
    f"({len(mean_records)} mean / {len(quartile_records)} quartile summaries, "
    f"sigma {fitted['SIGMA_ADD']:.3g} ({pct((fitted['SIGMA_ADD'] - truth['SIGMA_ADD']) / truth['SIGMA_ADD'])}) "
    f"vs control {naive['SIGMA_ADD']:.3g} ({pct(control_error)}))"
)
