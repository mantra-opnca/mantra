"""Write the tables and figures the slides read, from the outputs `run.sh` left under run/.

Every number on a slide comes from here: nothing is typed into the deck by hand.

    uv run python3 talks/mantra-walkthrough/tools/summarize.py
"""
import json
import math
import shutil
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUN, OUT, FIG = HERE / "run", HERE / "outputs", HERE / "figures"
P1, P2 = RUN / "p1", RUN / "p2"


def read(path):
    return json.loads(Path(path).read_text())


def write(name, text):
    (OUT / name).write_text(text.rstrip() + "\n")


def fenced(name, text):
    """A text block the deck includes on its own line (an include inside a fence is not expanded)."""
    write(name, "```text\n" + text.rstrip() + "\n```")


def table(header, rows, align=None):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    rule = ["---:" if a == "r" else ":---" if a == "l" else ":---:" for a in align]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(rule) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def g(x, digits=3):
    return f"{x:.{digits}g}"


def figure(source, name):
    shutil.copyfile(source, FIG / name)


def part1():
    bind = read(P1 / "bind.report.json")
    counts = bind["state_counts"]
    write("p1-bind.md", table(
        ["record state", "count"],
        [[k.replace("_", " "), v] for k, v in counts.items()]
        + [["source rows → canonical records", f"{bind['source_record_count']} → {bind['canonical_record_count']}"]]))

    model = (P1 / "model.txt").read_text().splitlines()
    keep = [l for l in model if l.strip() and not l.startswith(("semantic hash", "compiles"))]
    fenced("p1-model.md", "\n".join(keep))

    review = read(P1 / "review.json")
    endpoint = review["endpoints"][0]
    ev = review["data"]["evaluation"]
    law = endpoint["law"]
    lines = [f"{endpoint['id']}: " + "; ".join(law["lines"])]
    for r in law["parameters"]:
        lines.append(f"  {r['parameter']} = {r['value']} {r['unit']}  (read as {r['meaning'].replace('_', ' ')})")
    for block in review["random_effects"]:
        for e in block["effects"]:
            enters = [r["consumer"].removeprefix("individual ") for r in e["readers"]["readers"]
                      if r["section"] == "individual_parameters"]
            lines.append(f"{e['id']}: variance {e['variance']}, SD {e['sd']:.3f}, enters {', '.join(enters)}")
    states = ", ".join(f"{k} {v}" for k, v in ev["records_by_state"].items() if v)
    lines.append(f"evaluated at eta = 0 on {ev['records']} records: {states}")
    lines.append("unit boundary: " + review["data"]["unit_boundary"]["state"] + "; "
                 + "; ".join(review["data"]["unit_boundary"]["verified"]))
    fenced("p1-review.md", "\n".join(lines))

    start = read(P1 / "eval.json")
    fit = read(P1 / "fit" / "estimates.json")
    unc = read(P1 / "fit" / "parameter-uncertainty.json")
    rows = []
    for s in unc["parameter_summaries"]:
        name = s["descriptor"]["parameter"]
        if "covariance" in name:
            continue
        nat = s["natural"]
        rse = s.get("relative_standard_error_percent")
        rows.append([f"`{name}`", g(nat["estimate"], 4), g(nat["standard_deviation"], 2),
                     f"{rse:.1f}" if rse is not None else "–"])
    write("p1-estimates.md", table(["parameter", "estimate", "SE", "RSE %"], rows))
    last = fit["iterations"][-1]
    fenced("p1-fit.md", "\n".join([
        f"objective        {fit['objective']:.3f}   (LaplaceContinuous; start {start['objective']:.3f})",
        f"converged        {fit['converged']} after {len(fit['iterations'])} iterations, |grad| {last['gradient_norm']:.1e}",
        f"optimizer        {fit['optimizer']}",
        f"boundary flags   {len(fit['boundary_diagnostics'])}",
        f"uncertainty      {unc['request']['metric_operator']}, metric {unc['qualification']['metric']}, "
        f"qualified {unc['qualification']['qualified']}",
    ]))
    shrink = fit["diagnostics"]["eta_shrinkage"]
    write("p1-shrinkage.md", "η shrinkage (SD): " + ", ".join(f"{e['name']} {e['sd_shrinkage_percent']:.1f}%" for e in shrink))

    verify = read(P1 / "verify.json")
    fenced("p1-verify.md", f"valid: {verify['valid']}   files verified: {verify['verified_files']}   errors: {len(verify['errors'])}")
    files = sorted(p.name for p in (P1 / "fit").iterdir())
    fenced("p1-bundle.md", "\n".join(files))

    for name in ["obs", "forest", "cwres_time", "cwres_pred", "qq", "vpc"]:
        figure(P1 / "plots" / f"{name}.png", f"p1-{name}.png")


TRUTH = {"CL WT": 0.75, "V WT": 1.0, "CL SEX": math.log(1.3), "V SEX": 0.0}


def part2():
    screen = read(P2 / "screen.json")
    rows = []
    for c in screen["candidates"]:
        s = c["score"]
        rows.append([f"`{c['id'].split(':')[0]}`", f"{s['statistic']:.2f}", f"{s['p_value']:.2g}",
                     "pass" if c["gate"]["decision"] == "passed" else "–",
                     "yes" if c["id"].split(":")[0] != "V_i~SEX" else "**no**"])
    write("p2-screen.md", table(["candidate", "score χ²", "p", "gate α 0.05", "in the truth"], rows,
                                ["l", "r", "r", "c", "c"]))

    search = read(P2 / "search" / "covariate-search.json")
    rows, quiet = [], []
    for st in search["steps"]:
        tests = st.get("tests") or []
        chosen = next((c for c in st.get("candidates", []) if c["change"] == st.get("chosen")), None)
        queued = [t["group"] for t in tests if t.get("queued")]
        if st["phase"] == "backward" and not chosen and not queued:
            quiet.append(str(st["iteration"]))
            continue
        rows.append([st["iteration"], st["phase"], f"`{st['from']}`".replace(":linear", "").replace(":contrasts", ""),
                     ", ".join(queued) or "–",
                     f"`{chosen['change'].split(':')[0]}` (−{chosen['delta_ofv']:.1f})" if chosen else "–"])
    write("p2-search.md", table(["step", "pass", "from", "queued by the sample test", "refitted and accepted (drop in −2 log L)"],
                                rows, ["r", "l", "l", "l", "l"]))
    fenced("p2-search-stop.md", "\n".join([
        f"backward passes {', '.join(quiet)}: nothing to remove",
        f"{search['fits']} structures fitted (base included), {search['failed_fits']} failed",
        f"stop: {search['stop']}"]))

    pipeline(read(P2 / "pipeline" / "pipeline-result.json"), read(P2 / "base" / "estimates.json"))

    base = read(P2 / "base" / "estimates.json")
    final = read(P2 / "final" / "estimates.json")
    est = {p["id"]: p["value"] for p in final["model"]["parameters"]}
    postre = read(P2 / "full-model" / "postre-full-model.json")
    pc = {grp["group"]: grp["coefficients"][0] for grp in postre["groups"]}
    frem = read(P2 / "frem-report" / "frem-report.json")
    marginal = next(s for s in frem["subsets"] if s["kind"] == "marginal")
    fr = {e["effect"]: {c["value"]: c["ratio"]["estimate"] for c in e["contrasts"]} for e in marginal["effects"]}
    sex = {}
    for cv in frem["categorical"]["covariates"]:
        for ct in cv["contrasts"]:
            for e in ct["effects"]:
                sex[e["effect"]] = math.exp(e["adjusted"][0]["shift"]["estimate"])
    r = 90.0 / 70.0
    rows = [
        ["CL, 90 vs 70 kg", r ** TRUTH["CL WT"], r ** est["THETA_CL_WT"], r ** pc["CL_i~WT"]["estimate"], fr["ETA_CL"][90.0]],
        ["V, 90 vs 70 kg", r ** TRUTH["V WT"], r ** est["THETA_V_WT"], r ** pc["V_i~WT"]["estimate"], fr["ETA_V"][90.0]],
        ["CL, male vs female", math.exp(TRUTH["CL SEX"]), math.exp(est["THETA_CL_SEX_M"]),
         math.exp(pc["CL_i~SEX"]["estimate"]), sex["ETA_CL"]],
        ["V, male vs female", 1.0, None, math.exp(pc["V_i~SEX"]["estimate"]), sex["ETA_V"]],
    ]
    fmt = lambda x: "not in model" if x is None else f"{x:.3f}"  # noqa: E731
    write("p2-effects.md", table(
        ["ratio", "truth", "COSSAC → refit", "PostRe full model", "FREM (sex adjusted for WT)"],
        [[row[0]] + [fmt(x) for x in row[1:]] for row in rows]))

    cmp = read(P2 / "compare.json")
    checks = ", ".join(c["rule"].replace("_", " ") for c in cmp["checks"] if c["holds"])
    failed = [c["rule"] for c in cmp["checks"] if not c["holds"]]
    objs = {res["attempt_id"]: res["objective"] for res in cmp["results"]}
    decide = read(P2 / "decide.json")
    fenced("p2-compare.md", "\n".join([
        f"checks that hold ({len(cmp['checks']) - len(failed)} of {len(cmp['checks'])}): {checks}",
        f"ranking: {cmp['ranking']['verdict']}; uncertainty: {cmp['uncertainty']['verdict']}",
        f"objective: base {base['objective']:.2f} → final {final['objective']:.2f}",
        f"decision: {decide['outcome']['kind']} final ({decide['decision_id'][:16]}…)",
    ]))
    lineage = read(P2 / "lineage.json")
    fenced("p2-lineage.md", "\n".join(
        f"{a['revision'][:14]}…  {a['relation'].replace('_', ' ')}  {a['source'][:22]}…" for a in lineage["ancestors"]))

    shown = {"covariates-search": ["effects-forest", "vpc-matched"],
             "covariates-frem": ["effects-forest"]}
    for plotset, plots in shown.items():
        for plot in plots:
            figure(P2 / "figs" / plotset / f"{plot}.png", f"p2-{plotset.split('-')[1]}-{plot}.png")

    dosing(read(P2 / "dosing.json"), read(P2 / "dosing-uncertain.json"))


def pipeline(result, direct):
    """One row per stage: its law, how it stopped, its value under its own name, its cost, and its point."""
    rows = []
    for st in result["stages"]:
        out = st["outcome"]
        if out["kind"] != "ran":
            rows.append([f"`{st['stage_id']}`", out["kind"], "–", "–", "–", "–", "–", "–"])
            continue
        h, body = out["result"]["header"], out["result"]["payload"]["result"]
        value = f"{h['standing']['objective']:.2f}"
        if "objective_standard_error" in body:
            value += f" ± {body['objective_standard_error']:.2f} (MC SE)"
        if body.get("evaluator") and body["evaluator"] != h["objective_name"]:
            value += f", read as {body['evaluator']}"
        par = {q["id"]: q["value"] for q in h["model"]["parameters"]}
        rows.append([f"`{st['stage_id']}`", f"`{h['objective_name']}`", h["terminal_reason"].replace("_", " "),
                     value, h["cost"]["iterations"], f"{h['cost']['wall_seconds']:.1f} s",
                     f"{par['CL']:.3f} / {par['V']:.2f} / {par['Ka']:.3f}",
                     "yes" if result.get("authoritative_stage") == st["stage_id"] else "no"])
    par = {q["id"]: q["value"] for q in direct["model"]["parameters"]}
    rows.append(["direct `fit`", "`LaplaceContinuous`", "converged" if direct["converged"] else "not converged",
                 f"{direct['objective']:.2f}", len(direct["iterations"]), "–",
                 f"{par['CL']:.3f} / {par['V']:.2f} / {par['Ka']:.3f}", "–"])
    write("p2-pipeline.md", table(
        ["stage", "law", "stop", "objective under the stage law", "iterations", "wall", "CL / V / Ka", "authoritative"],
        rows, ["l", "l", "l", "l", "r", "r", "r", "c"]))


def dosing(point, uncertain):
    """One row per weight band: the dose at the estimates, over parameter draws, and per draw."""
    decision = point["request"]["decisions"][0]
    cuts = decision["bands"]["cutpoints"]
    labels = [f"< {cuts[0]:g} kg"] + [f"{a:g}–{b:g} kg" for a, b in zip(cuts, cuts[1:])] + [f"≥ {cuts[-1]:g} kg"]
    events = read(HERE / "inputs" / "p2" / "virtual-population.events.json")
    weights = [r["value"] for r in events["records"] if r.get("covariate") == "WT"]
    sizes = Counter(sum(w >= c for c in cuts) for w in weights)

    def chosen(report):
        c = report["candidates"][report["selection"]["selected"]]
        return c["assignment"]["dose"], c["criteria"][0]

    at_point, crit_point = chosen(point)
    over_draws, crit_draws = chosen(uncertain)
    re = uncertain["reoptimization"]
    worlds = [w for w in re["worlds"] if w["status"] == "selected"]
    rows = []
    for band, label in enumerate(labels):
        per = Counter(w["selected"]["dose"][band] for w in worlds)
        spread = ", ".join(f"{d:g} mg {100 * n / len(worlds):.0f}%" for d, n in sorted(per.items()))
        rows.append([label, sizes[band], f"**{at_point[band]:g} mg**", f"**{over_draws[band]:g} mg**", spread])
    write("p2-dosing.md", table(
        ["weight band", "virtual individuals", "at the estimates", "expected over draws",
         f"best dose by draw ({len(worlds)} draws)"], rows, ["l", "r", "r", "r", "l"]))
    same = sum(1 for w in worlds if w["selected"]["dose"] == over_draws)
    write("p2-dosing-notes.md", "\n".join([
        f"RMSE of log(AUC/target): {crit_point['value']:.3f} at the estimates; "
        f"{crit_draws['value']:.3f} averaged over {re['evaluated_worlds']} parameter draws "
        f"({re['failed_worlds']} failed).",
        "",
        f"The chosen table is also the best table in {same} of {len(worlds)} draws. Mean regret of the chosen table "
        f"against the best table in each draw: {re['regret']['mean']:.4f} (worst {re['regret']['maximum']:.4f}).",
    ]))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    part1()
    part2()
