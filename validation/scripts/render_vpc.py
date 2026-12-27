"""Renders validation/vpc/README.md's tables from reports/vpc.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_vpc.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Visual predictive checks (issue #87)"


def summary_block(report):
    p, f = report["population"], report["fit"]
    checks = report["checks"]
    compared = sum(c["compared"] for c in checks)
    mismatches = sum(len(c["mismatches"]) for c in checks)
    estimates = ", ".join(f"{k} {v:.4g}" for k, v in f["estimates"].items())
    rows = [
        ["Population", f"{p['subjects']} subjects, {p['observations']} observations, {p['censored']} below {p['lloq']} mg/L"],
        ["Fit", f"`{f['model']}`: {estimates} (objective {f['objective']:.4f}, {'converged' if f['converged'] else 'not converged'})"],
        ["Simulations", f"{report['simulation']['replicates']} replicates (seed {report['simulation']['seed']}; reference seed {report['simulation']['reference_seed']}), {report['simulation']['failures']} failed"],
        ["Repeated-dose population (selection checks)", repeated_summary(report["repeated"])],
        ["Statistics compared with the oracle", f"{compared:,} across {len(checks)} checks"],
        ["Disagreements beyond a relative 1e-9", str(mismatches)],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def repeated_summary(r):
    estimates = ", ".join(f"{k} {v:.4g}" for k, v in r["estimates"].items())
    return (f"{r['subjects']} subjects in studies {', '.join(r['studies'])}, {r['dose']:g} mg at "
            f"{', '.join(f'{t:g}' for t in r['dose_times'])} h, {len(r['times_after_dose'])} samples after each dose; "
            f"{r['observations']} observations, {r['censored']} censored; fit {estimates} "
            f"({'converged' if r['converged'] else 'not converged'}); simulated with seed {r['seed']}, {r['failures']} failed")


REASONS = {"covariate": "covariate", "dose_number": "dose number", "time_window": "time window",
           "before_first_dose": "before the first dose"}


def bounds(lo, hi, unit=""):
    if lo is None:
        return f"to {hi:g}{unit}"
    if hi is None:
        return f"from {lo:g}{unit}"
    return f"{lo:g} to {hi:g}{unit}"


def describe_selection(req):
    sel = req["select"]
    parts = []
    for c in sel.get("covariates", []):
        if c["kind"] == "levels":
            parts.append(f"{c['covariate']} in {', '.join(c['levels'])}")
        else:
            parts.append(f"{c['covariate']} {bounds(c.get('from'), c.get('to'))}")
    d = sel.get("doses")
    if d:
        parts.append("last dose" if d["kind"] == "last" else
                     f"dose {d['from']}" + ("" if d.get("to") == d["from"] else
                                            f" to {d['to']}" if d.get("to") is not None else " on"))
    w = sel.get("time")
    if w:
        axis = "time" if w["on"]["kind"] == "time" else "time after dose"
        parts.append(f"{axis} {bounds(w.get('from'), w.get('to'), ' h')}")
    return "; ".join(parts)


def selection_block(root, report):
    discrete_path = root / "validation" / "vpc" / "reports" / "discrete.json"
    discrete = json.loads(discrete_path.read_text())["checks"] if discrete_path.exists() else []
    rows = []
    for c, kind in [(c, "continuous") for c in report["checks"]] + \
            [(c, "Kaplan-Meier" if c["kind"] == "survival" else c["kind"]) for c in discrete]:
        s = c.get("selection")
        if not s:
            continue
        req = json.loads((root / "validation" / "vpc" / "fixtures" / "requests" / f"{c['name']}.json").read_text())
        left = ", ".join(f"{n} by {REASONS[k]}" for k, n in sorted(s["left_out"].items()))
        rows.append([f"`{c['name']}`", kind, describe_selection(req), f"{s['kept']} of {s['records']}",
                     f"{s['kept_subjects']} of {s['subjects']}", left])
    return table(["Check", "Kind", "Selection", "Records kept", "Subjects kept", "Left out"],
                 ["---", "---", "---", "---:", "---:", "---"], rows)


def checks_block(report):
    rows = []
    for c in report["checks"]:
        if c.get("smoothing"):
            continue
        rows.append([
            f"`{c['name']}`",
            f"`{c['kind']}`",
            ", ".join(c["strata"]),
            str(c["bins"]),
            str(c["records"]),
            str(c["censored"]),
            str(c["undefined_observed"]),
            str(c["compared"]),
            str(len(c["mismatches"])),
            f"{100 * c['pooled_control_largest_gap']:.1f}%",
        ])
    return table(
        ["Check", "Kind", "Strata", "Bins", "Records", "Censored", "Undefined observed percentiles",
         "Statistics compared", "Disagreements", "Pooled control, largest gap"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def binless_block(report):
    rows = []
    for c in report["checks"]:
        if not c.get("smoothing"):
            continue
        parts = []
        for sm in c["smoothing"]:
            if sm.get("bandwidth") is not None:
                parts.append(f"bandwidth {sm['bandwidth']:.3g} h")
            else:
                parts.append("lambda " + ", ".join(f"{q['lambda']:g}" for q in sm["lambdas"]))
        gap = c.get("largest_curve_gap")
        rows.append([
            f"`{c['name']}`",
            f"`{c['smoothing'][0]['method']}`",
            "; ".join(parts),
            str(c["bins"]),
            str(c["compared"]),
            str(len(c["mismatches"])),
            f"{c['tolerance']:g}",
            "—" if gap is None else f"{100 * gap:.2f}% ({c['curve_definition_differences']} defined-or-not)",
        ])
    return table(
        ["Check", "Method", "Smoothing", "Grid points", "Compared", "Disagreements", "Tolerance",
         "Curves: largest gap from the oracle's minimizer"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


def r_block(root):
    path = root / "validation" / "vpc" / "reports" / "r_comparison.json"
    if not path.exists():
        return "The R comparison has not been run (`just vpc-r-comparison`).\n"
    r = json.loads(path.read_text())
    rows = []
    for c in r["binned"]:
        rows.append([f"`{c['check']}` against `vpc` {r['versions']['vpc']}", f"{c['bins_compared']} of {c['bins']}",
                     str(c["statistics"]), f"{c['largest_relative_gap']:.1e}", str(len(c["mismatches"]))])
    first = table(["Comparison", "Bins compared", "Statistics", "Largest relative gap", "Disagreements"],
                  ["---", "---:", "---:", "---:", "---:"], rows)
    choices = ", ".join(f"{100 * c['tau']:g}th: {c['mantra']:g} / {c['rqss']:g}" for c in r["lambda_choices"])
    rows = [
        ["Fits (3 percentiles x 7 smoothing parameters)", str(r["fits"])],
        ["`rqss` above the exact minimum (HiGHS), largest relative", f"{r['rqss_above_highs_relative']:.1e}"],
        ["MANTRA's minimum against `rqss`'s, largest relative gap", f"{r['minimum_gap']:.1e}"],
        ["AIC equal (within 1e-6)", f"{r['aic_agreements']} of {r['fits']}"],
        ["Smoothing parameter AIC chooses (MANTRA / `rqss`)", choices],
        ["quantreg", r["versions"]["quantreg"]],
        ["Run at", describe(r)],
    ]
    return first.rstrip("\n") + "\n\n" + table(["`quantreg::rqss`", ""], ["---", "---"], rows)


def structures_block(report):
    """What a check of another latent structure refuses, by name (issue #393)."""
    rows = [[r["request"], "yes" if r["names"] else "no", (r["message"] or "").replace("|", "\\|")]
            for r in report["refusals"]]
    return table(["Request", "Refused by name", "Message"], ["---", "---", "---"], rows)


def gallery_block(report):
    lines = []
    for f in report["figures"]:
        flags = " ".join(f["flags"])
        lines.append(f"**{f['title']}** (`{f['name']}`: `mantra plot vpc` of `{f['source']}` {flags})")
        lines.append("")
        lines.append(f"![{f['title']}](assets/{f['name']}.png)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def discrete_blocks(root):
    """The categorical and Kaplan-Meier checks (`vpc_discrete_evidence.py`)."""
    path = root / "validation" / "vpc" / "reports" / "discrete.json"
    r = json.loads(path.read_text())
    rows = [
        ["Counts", f"`{r['counts']['model']}`: {r['counts']['subjects']} subjects, {r['counts']['records']} records"],
        ["Event times", f"`{r['events']['model']}`: {r['events']['subjects']} subjects followed for "
                        f"{r['events']['follow_up']:g} h, {r['events']['censored']} right-censored"],
        ["Counts at scattered times", f"the same model, {r['scattered']['subjects']} subjects, "
                                      f"{r['scattered']['records']} records at times drawn from 0.25 to 24 h"],
        ["Simulations", f"{r['simulation']['replicates']} replicates (seed {r['simulation']['seed']}) per check"],
        ["Values compared with the oracle", f"{sum(c['compared'] for c in r['checks']):,} across {len(r['checks'])} checks"],
        [f"Disagreements beyond a relative {r['tolerance']:.0e} ({r['fit_tolerance']:.0e} for a logit fit)",
         str(sum(c["mismatch_count"] for c in r["checks"]))],
        ["Requests refused by name", f"{sum(x['refused'] and x['phrase_found'] for x in r['refusals'])} of {len(r['refusals'])}"],
        ["MANTRA revision", describe(r)],
    ]
    summary = table(["", ""], ["---", "---"], rows)
    rows = [[f"`{c['name']}`", "Kaplan-Meier" if c["kind"] == "survival" else "categorical", c["description"],
             ", ".join(c["strata"]), f"{c['compared']:,}", str(c["mismatch_count"]),
             f"{c['outside_interval']} of {c['statistics']}"] for c in r["checks"]]
    checks = table(["Check", "Kind", "What", "Strata", "Values compared", "Disagreements",
                    "Observed outside the 90% interval"],
                   ["---", "---", "---", "---", "---:", "---:", "---:"], rows)
    rows = []
    for c in r["checks"]:
        for sm in c.get("smoothing", []):
            if sm["method"] == "kernel_proportion":
                setting, criterion = f"bandwidth {sm['bandwidth']:.4g} h (Silverman)", ""
            else:
                setting = f"{sm['coefficients']} coefficients, lambda {sm['lambda']:g}"
                criterion = "; ".join(f"{x['lambda']:g}: {x['aic']:.2f} ({x['edf']:.1f})" if x["aic"] is not None
                                      else f"{x['lambda']:g}: failed" for x in sm["criterion"])
            rows.append([f"`{c['name']}`", sm["stratum"], sm["method"].replace("_", " "), str(sm["records"]),
                         setting, criterion, str(sm["failed_fits"])])
    smoothing = table(["Check", "Stratum", "Method", "Records", "Setting", "AIC (edf) per candidate lambda",
                       "Failed replicate fits"],
                      ["---", "---", "---", "---:", "---", "---", "---:"], rows)
    rows = [[x["case"], "yes" if x["refused"] and x["phrase_found"] else "**no**", x["message"].replace("|", "\\|")]
            for x in r["refusals"]]
    refusals = table(["Request", "Refused by name", "Message"], ["---", "---", "---"], rows)
    lines = []
    for c in r["checks"]:
        lines.append(f"**{c['description']}** (`{c['name']}`)")
        lines.append("")
        lines.append(f"![{c['description']}]({c['figure']})")
        lines.append("")
    return {"discrete_summary": summary, "discrete_checks": checks, "discrete_smoothing": smoothing,
            "discrete_refusals": refusals,
            "discrete_gallery": "\n".join(lines).rstrip() + "\n"}


def latent_blocks(root):
    """The checks of latent structure (`vpc_latent_evidence.py`, issue #405)."""
    path = root / "validation" / "vpc" / "reports" / "latent.json"
    if not path.exists():
        return {}
    r = json.loads(path.read_text())
    d = r["designs"]
    rows = [
        ["Hidden-Markov design", f"`{d['hmm']['model']}`: {d['hmm']['subjects']} subjects, simulated with seed "
                                 f"{d['hmm']['seed']}, {d['hmm']['failures']} failed"],
        ["Mixture design", f"`{d['mixture']['model']}`: simulated with seed {d['mixture']['seed']}, "
                           f"{d['mixture']['failures']} failed"],
        ["Discrete-emission chain", f"`{d['seizures']['model']}`: {d['seizures']['subjects']} subjects, simulated "
                                    f"with seed {d['seizures']['seed']}"],
        ["Replicates", str(r["replicates"])],
        ["Subject decodings held to the oracle's recursion", f"{r['decoder']['subjects_decoded']:,} "
                                                              f"({r['decoder']['mismatch_count']} disagreements)"],
        ["Values compared with the oracle", f"{sum(c['compared'] for c in r['checks']):,} across "
                                            f"{len(r['checks'])} checks"],
        [f"Disagreements beyond a relative {r['tolerance']:.0e}",
         str(sum(len(c["mismatches"]) for c in r["checks"]))],
        ["Requests refused by name", f"{sum(x['names'] for x in r['refusals'])} of {len(r['refusals'])}"],
        ["MANTRA revision", describe(r)],
    ]
    summary = table(["", ""], ["---", "---"], rows)

    def what(c):
        if c["kind"] == "categorical":
            return "categorical: counts 0 to 9 and 10 or more"
        if c["kind"] == "state occupancy":
            return f"state occupancy: `{c['comparison']}`, `{c['decoding']}`"
        ref = c["reference"]
        extra = f" `{ref['class']}`" if "class" in ref else f" `{ref['state']}`" if "state" in ref else ""
        return f"prediction-corrected: `{ref['kind']}`{extra}"

    rows = [[f"`{c['name']}`", c["design"], what(c), str(c["bins"]), f"{c['records']:,}", f"{c['compared']:,}",
             str(len(c["mismatches"]))] for c in r["checks"]]
    checks = table(["Check", "Design", "What", "Bins", "Visits or records", "Values compared", "Disagreements"],
                   ["---", "---", "---", "---:", "---:", "---:", "---:"], rows)
    rows = [[x["request"], "yes" if x["names"] else "**no**", (x["message"] or "").replace("|", "\\|")]
            for x in r["refusals"]]
    refusals = table(["Request", "Refused by name", "Message"], ["---", "---", "---"], rows)
    lines = []
    for f in r["figures"]:
        flags = " ".join(f["flags"])
        lines.append(f"**{f['title']}** (`{f['name']}`: `mantra plot vpc` of `{f['source']}` {flags})".replace(" )", ")"))
        lines.append("")
        lines.append(f"![{f['title']}](assets/{f['name']}.png)")
        lines.append("")
    return {"latent_summary": summary, "latent_checks": checks, "latent_refusals": refusals,
            "latent_gallery": "\n".join(lines).rstrip() + "\n"}


def derived_blocks(root):
    """The derived-metric and responder checks (`vpc_derived_evidence.py`)."""
    path = root / "validation" / "vpc" / "reports" / "derived.json"
    if not path.exists():
        return {}
    r = json.loads(path.read_text())
    d, k = r["design"], r["calibration"]
    rows = [
        ["Design", f"`{d['model']}`: {d['subjects']} subjects, {', '.join(f'{x:g}' for x in d['doses'])} mg; "
                   f"CP and GRADE at {len(d['visits'])} visits, BIO before the dose and at {len(d['bio_visits']) - 1}; "
                   f"{d['dropouts']} dropouts before {d['follow_up']:g} h; {d['censored_cp']} CP values below "
                   f"{d['lloq']:g} mg/L"],
        ["Simulations", f"{r['simulation']['replicates']} replicates (seed {r['simulation']['seed']}) per check"],
        ["Values compared with the oracle", f"{sum(c['compared'] for c in r['checks']):,} across {len(r['checks'])} checks"],
        [f"Disagreements beyond a relative {r['tolerance']:.0e}", str(sum(c["mismatch_count"] for c in r["checks"]))],
        ["Cmax by the comparison view and by `mantra nca-check` on the same records",
         f"{r['nca_agreement']['compared']} values over {r['nca_agreement']['subjects']} subjects, "
         f"{r['nca_agreement']['mismatch_count']} not equal bit for bit"],
        ["Cmax 90th percentile: median of the replicates' own, and of the replicates pooled",
         f"{r['nca_agreement']['p90_of_each_replicate_then_median']:.4g} and "
         f"{r['nca_agreement']['p90_of_the_pooled_values']:.4g} mg/L"],
        [f"Comparison statistics outside their 90% interval, over {k['datasets']} data sets of the true model",
         f"{k['mean_share_outside']['truth']:.1%} against the true model, "
         f"{k['mean_share_outside']['control']:.1%} against the misspecified one"],
        ["Of those data sets, with a share outside at least the observed data set's",
         f"{k['datasets_at_or_above_the_observed']} of {k['datasets']}"],
        ["Requests refused by name", f"{sum(x['refused'] and x['phrase_found'] for x in r['refusals'])} of {len(r['refusals'])}"],
        ["MANTRA revision", describe(r)],
    ]
    summary = table(["", ""], ["---", "---"], rows)
    rows = []
    for c in r["checks"]:
        kind = "derived metrics" if c["kind"] == "derived" else "categorical, at or above"
        views = ", ".join(f"{v['name']} ({v['kind']})" for v in c["views"]) or "grade by visit"
        rows.append([f"`{c['name']}`", kind, c["description"], views, f"{c['compared']:,}", str(c["mismatch_count"]),
                     f"{c['outside_interval']} of {c['statistics']}"])
    checks = table(["Check", "Kind", "What", "Views", "Values compared", "Disagreements",
                    "Observed outside the 90% interval"],
                   ["---", "---", "---", "---", "---:", "---:", "---:"], rows)
    main = next(c for c in r["checks"] if c["name"] == "derived")
    rows = []
    for m in main["metrics"]:
        st = m["statuses"]
        fmt = lambda counts: ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
        rows.append([f"`{m['metric']}`", m["endpoint"], fmt(st["observed"]), fmt(st["simulated"]),
                     (st.get("first_failure") or "").replace("|", "\\|")])
    statuses = table(["Metric", "Endpoint", "Observed subjects", "Simulated subject-replicates", "First failure"],
                     ["---", "---", "---", "---", "---"], rows)
    rows = [[x["case"], "yes" if x["refused"] and x["phrase_found"] else "**no**", x["message"].replace("|", "\\|")]
            for x in r["refusals"]]
    refusals = table(["Request", "Refused by name", "Message"], ["---", "---", "---"], rows)
    lines = []
    for c in r["checks"]:
        for f in c["figures"]:
            title = c["description"] if f["view"] is None else f"{c['description']}: `{f['view']}`"
            lines.append(f"**{title}** (`{c['name']}`)")
            lines.append("")
            lines.append(f"![{title}]({f['figure']})")
            lines.append("")
    return {"derived_summary": summary, "derived_checks": checks, "derived_statuses": statuses,
            "derived_refusals": refusals, "derived_gallery": "\n".join(lines).rstrip() + "\n"}


def mgcv_blocks(root):
    """The penalized logit against mgcv (`vpc_mgcv_comparison.py`, on demand)."""
    path = root / "validation" / "vpc" / "reports" / "mgcv_comparison.json"
    if not path.exists():
        return {}
    r = json.loads(path.read_text())
    rows = [[f"{x['lambda']:g}", f"{x['sp']:g}", f"{x['mantra_objective']:.10f}", f"{x['objective_difference']:.1e}",
             f"{x['mantra_edf']:.6f}", f"{x['edf_difference']:.1e}", f"{x['largest_probability_difference']:.1e}",
             f"{x['largest_replicate_objective_difference']:.1e}"] for x in r["rows"]]
    body = table(["lambda", "mgcv sp", "Objective (MANTRA)", "Objective difference", "edf (MANTRA)",
                  "edf difference", "Largest probability difference", "Largest replicate objective difference"],
                 ["---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    note = (f"mgcv {r['mgcv_version']}; {r['records']} records, {r['coefficients']} coefficients, "
            f"{r['grid_points']} grid points, {r['replicates']} replicates (seed {r['seed']}); "
            f"MANTRA revision {describe(r)}.\n")
    return {"mgcv_comparison": body + "\n" + note}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "vpc"
    report = json.loads((layer / "reports" / "vpc.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "checks": checks_block(report),
        "gallery": gallery_block(report),
        "binless": binless_block(report),
        "selection": selection_block(root, report),
        "structures": structures_block(report),
        "r_comparison": r_block(root),
        **discrete_blocks(root),
        **derived_blocks(root),
        **latent_blocks(root),
        **mgcv_blocks(root),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "vpc-evidence", "render_vpc.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "vpc-evidence")


if __name__ == "__main__":
    main()
