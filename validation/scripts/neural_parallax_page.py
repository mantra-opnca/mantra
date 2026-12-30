"""The encoder-input section of `validation/neural_inference/`'s pages (issue #488): the plan's rules
applied to `reports/parallax.json`, its tables and its figure, by `render_neural_inference.py`, which
is the script to run."""

import json
import math
from pathlib import Path

import numpy as np
from evidence_provenance import describe
from evidence_tier import asset_name, asset_path, report_path
from readme_blocks import table

PLAN = Path(__file__).resolve().parents[1] / "neural_inference/predeclared_parallax.json"
STEM = "parallax"
CELLS = {"one_cpt_rich": "One compartment, 8 samples", "one_cpt_sparse": "One compartment, 3 samples",
         "two_cpt_rich": "Two compartments, 8 samples"}
COHORTS = {"same_design": "training design", "simulated_study_shift": "simulated shift"}
ARMS = {"typical_difference": "Typical difference", "typical_standardized": "Typical, standardized",
        "population_whitened": "Population-whitened", "typical_ratio": "Typical ratio", "raw": "Raw",
        "no_dose_tokens": "Standardized, no dose tokens", "no_warmup": "Standardized, no warm-up"}
LEVELS = {0.5: 0.6744897501960817, 0.8: 1.2815515655446004, 0.9: 1.6448536269514722, 0.95: 1.959963984540054}
LEFT, RIGHT = "---", "---:"


def load(layer, mode):
    path = report_path(layer / "reports", STEM, mode)
    return json.loads(path.read_text()) if path.exists() else None


def n(value, digits=3):
    if value is None or not math.isfinite(value):
        return "none"
    return f"{value:.{digits}g}"


def pct(value):
    return "none" if value is None else f"{100 * value:.0f}%"


def subjects_of(report, cell, arm, cohort):
    """`{(data set, subject): row}` of the reads an exact posterior is there for."""
    out = {}
    for row in report["cells"]:
        if row["cell"] == cell and row["arms"].get(arm, {}).get("status") == "ok":
            for s in row["arms"][arm]["cohorts"][cohort].get("subjects", []):
                out[row["number"], s["subject"]] = s
    return out


def measured(rows):
    """What one arm's frozen reads of one cohort came to."""
    read = [s for s in rows.values() if "from_exact" in s]
    usable = [s for s in read if s["usable"]]
    out = {"subjects": len(rows), "read": len(read), "usable": len(usable)}
    if not usable:
        return out
    stack = lambda key, rows=usable: np.array([s[key] for s in rows])
    z = np.abs(np.array([s["z"] for s in read]))
    out |= {"mean_error": float(np.median(np.abs(stack("from_exact")))), "sd_ratio": float(np.median(stack("sd_ratio"))),
            "narrow": float((stack("sd_ratio") < 0.667).mean()),
            "coverage": {k: float((z <= q).mean()) for k, q in LEVELS.items()},
            "exact_coverage": float((np.abs(stack("exact_z")) <= LEVELS[0.9]).mean()),
            "rmse": {k: float(np.sqrt(np.mean(stack(f"{k}_error") ** 2))) for k in ("read", "exact", "mode")},
            "bad": sum(s["bad"] for s in usable), "escalated": sum(s["escalated"] for s in usable),
            "caught": sum(s["bad"] and s["escalated"] for s in usable)}
    past = [s for s in usable if s.get("predictive_loss") is not None]
    if past:
        out |= {"forecast_loss": float(np.median([s["predictive_loss"] for s in past])),
                "bad_forecasts": sum(s["bad_forecast"] for s in past), "forecasts": len(past)}
    return out


def verdict(report, rule, cell, arm, cohort="same_design"):
    """The plan's `better` rule against `typical_difference`: the paired difference of the median
    posterior-mean error, over a bootstrap of the subjects."""
    own, base = (subjects_of(report, cell, a, cohort) for a in (arm, "typical_difference"))
    keys = [k for k in own if k in base and all("from_exact" in s and s["usable"] for s in (own[k], base[k]))]
    if len(keys) < 2:
        return None
    a, b = (np.abs(np.array([rows[k]["from_exact"] for k in keys])) for rows in (own, base))
    pick = np.random.default_rng(488).integers(0, len(keys), (rule["bootstrap"], len(keys)))
    moved = np.median(a[pick].reshape(len(pick), -1), 1) - np.median(b[pick].reshape(len(pick), -1), 1)
    low, high = np.quantile(moved, [0.05, 0.95])
    found = float(np.median(a) - np.median(b))
    word = "better" if found <= -rule["recovery_margin"] and high < 0 else (
        "worse" if found >= rule["recovery_margin"] and low > 0 else "no clear difference")
    return {"difference": found, "low": float(low), "high": float(high), "verdict": word}


def trusted(report, rule, cell, arm):
    """`(share qualified, overconfident)` of the training design's importance evaluations."""
    qualified = total = over = 0
    limit = report["plan"].get("read", json.loads(PLAN.read_text())["read"])["verification"]["maximum_posterior_sd_ratio"]
    for row in report["cells"]:
        if row["cell"] != cell or row["arms"].get(arm, {}).get("status") != "ok":
            continue
        for s in row["arms"][arm]["cohorts"]["same_design"].get("subjects", []):
            if "check_qualified" in s:
                total += 1
                qualified += s["check_qualified"]
                over += s["check_sd_ratio"] > limit
    share = qualified / total if total else None
    return {"qualified": share, "overconfident": over,
            "trusted": share is not None and share >= rule["qualified_share"] and over == 0}


def judged(report):
    """Every rule of the plan, by cell and input, and the decision."""
    rule = json.loads(PLAN.read_text())["rule"]
    cells = [c for c in CELLS if any(r["cell"] == c for r in report["cells"])]
    out = {}
    for arm in ARMS:
        for cell in cells:
            found = measured(subjects_of(report, cell, arm, "same_design"))
            if "coverage" not in found:
                continue
            out.setdefault(arm, {})[cell] = {
                "against_difference": None if arm == "typical_difference" else verdict(report, rule, cell, arm),
                "calibrated": abs(found["coverage"][0.9] - 0.9) <= rule["calibration_band"],
                **trusted(report, rule, cell, arm)}
    recommended = []
    for arm in ("typical_standardized", "population_whitened", "typical_ratio", "raw"):
        words = [(out.get(arm, {}).get(c, {}).get("against_difference") or {}).get("verdict") for c in cells]
        if None not in words and "worse" not in words and "better" in words:
            recommended.append(arm)
    return {"arms": out, "recommended": recommended}


# ------------------------------------------------------------------------------------------------


def rule_table(report):
    found, rows = judged(report)["arms"], []
    for arm, cells in found.items():
        for cell, v in cells.items():
            d = v["against_difference"]
            rows.append([CELLS[cell], ARMS[arm], "reference" if d is None else d["verdict"],
                         "" if d is None else f"{d['difference']:+.2f} ({d['low']:+.2f} to {d['high']:+.2f})",
                         "yes" if v["calibrated"] else "no", pct(v["qualified"]), str(v["overconfident"]),
                         "yes" if v["trusted"] else "no"])
    rows.sort(key=lambda r: list(CELLS.values()).index(r[0]))
    return table(["Cell", "Input", "Against the typical difference", "Median error, difference (90%)", "Calibrated",
                  "Checks qualified", "Checks overconfident", "Trusted"],
                 [LEFT, LEFT, LEFT, RIGHT, LEFT, RIGHT, RIGHT, LEFT], rows)


def read_table(report):
    rows = []
    for cell, title in CELLS.items():
        for cohort, where in COHORTS.items():
            for arm, label in ARMS.items():
                f = measured(subjects_of(report, cell, arm, cohort))
                if "mean_error" not in f:
                    continue
                rows.append([title, where, label, f"{f['usable']} of {f['subjects']}", n(f["mean_error"], 2),
                             n(f["sd_ratio"], 2), pct(f["coverage"][0.9]), pct(f["exact_coverage"]),
                             *(n(f["rmse"][k], 2) for k in ("read", "exact", "mode")),
                             n(f.get("forecast_loss"), 2)])
    return table(["Cell", "New subjects", "Input", "Read and usable", "Error of the mean", "SD ratio", "90% interval holds",
                  "The exact one's", "RMSE read", "RMSE exact", "RMSE mode", "Forecast loss"],
                 [LEFT, LEFT, LEFT] + [RIGHT] * 9, rows)


def check_table(report):
    rows = []
    for cell, title in CELLS.items():
        for cohort, where in COHORTS.items():
            for arm in ("typical_difference", "typical_standardized", "population_whitened"):
                f = measured(subjects_of(report, cell, arm, cohort))
                if "bad" not in f:
                    continue
                rows.append([title, where, ARMS[arm], f"{f['bad']} of {f['usable']}", str(f["escalated"]),
                             str(f["caught"]), f"{f.get('bad_forecasts', 0)} of {f.get('forecasts', 0)}"])
    return table(["Cell", "New subjects", "Input", "Bad reads", "Escalated", "Bad and escalated", "Bad forecasts"],
                 [LEFT, LEFT, LEFT, RIGHT, RIGHT, RIGHT, RIGHT], rows)


def population_table(report):
    rows = []
    for cell, title in CELLS.items():
        for arm, label in ({"laplace": "Laplace (no encoder)"} | ARMS).items():
            own = [r["arms"][arm] for r in report["cells"] if r["cell"] == cell and arm in r["arms"]]
            ok = [a for a in own if a["status"] == "ok"]
            if not ok:
                continue
            log = [abs(v) for a in ok for v in a["population"]["log_ratio"].values() if v is not None]
            variance = [v for a in ok for v in a["population"]["variance_ratio"]]
            scores = [a["cohorts"]["same_design"]["score"] for a in ok]
            scores = [s["objective"] for s in scores if s["status"] == "ok"]
            rows.append([title, label, f"{len(ok)} of {len(own)}", pct(float(np.expm1(np.median(log)))),
                         n(float(np.median(variance)), 2), f"{np.mean(scores):.1f}" if scores else "none",
                         n(float(np.median([a["cost"]["cpu_seconds"] for a in ok])), 3)])
    return table(["Cell", "Arm", "Fitted", "Median error of a fixed effect", "Median variance over truth",
                  "New subjects' -ln L", "CPU s"], [LEFT, LEFT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT], rows)


def costs(report):
    out = []
    for row in report["cells"]:
        for arm, a in row["arms"].items():
            if a.get("latency") and "read_cohort" in a["latency"]:
                out.append((row["cell"], arm, a["latency"], a["cost"].get("cpu_seconds")))
    return out


def cost_table(report):
    rows = []
    for cell, arm, t, training in costs(report):
        gain = None
        if None not in (t["modes_cohort"], t["read_cohort"], training) and t["modes_cohort"] > t["read_cohort"]:
            gain = training / ((t["modes_cohort"] - t["read_cohort"]) / t["subjects"])
        rows.append([CELLS[cell], ARMS[arm], str(t["subjects"]), *(n(t[k], 3) for k in (
            "modes_cohort", "read_cohort", "verified_cohort")), n(training), "never" if gain is None else f"{gain:,.0f}"])
    return table(["Cell", "Input", "Subjects", "Modes, CPU s", "Read, CPU s", "Verified read, CPU s", "Training, CPU s",
                  "Subjects before training pays"], [LEFT, LEFT] + [RIGHT] * 6, rows)


def theophylline_table(report):
    rows = []
    for arm in ("laplace", "typical_difference", "typical_standardized", "population_whitened"):
        own = [r["arms"][arm] for r in report["theophylline"] if arm in r["arms"]]
        ok = [a for a in own if a["status"] == "ok"]
        for how, label in (("mode", "mode"), ("read", "frozen read")):
            found = [a["forecast"][how] for a in ok if isinstance(a["forecast"].get(how), list)]
            points = [p for f in found for p in f]
            if not points:
                continue
            miss = np.array([p[3] - p[2] for p in points])
            inside = None if how == "mode" else float(np.mean([p[4] <= p[2] <= p[5] for p in points]))
            rows.append(["Laplace" if arm == "laplace" else ARMS[arm], label, f"{len(found)} of {len(own)}", str(len(points)),
                         n(float(np.sqrt(np.mean(miss ** 2))), 3), f"{miss.mean():+.2f}", pct(inside)])
    return table(["Fit", "Individual forecast by", "Splits", "Hidden observations", "RMSE, mg/L", "Bias, mg/L",
                  "90% band holds"], [LEFT, LEFT] + [RIGHT] * 5, rows)


def failures(report):
    rows = [(CELLS[r["cell"]], r["number"], a, v["reason"]) for r in report["cells"] for a, v in r["arms"].items()
            if v["status"] != "ok"]
    rows += [(CELLS[r["cell"]], r["number"], f"{a}, {COHORTS[c]}", v["reason"]) for r in report["cells"]
             for a, arm in r["arms"].items() for c, v in arm.get("cohorts", {}).items() if v["status"] != "ok"]
    rows += [("Theophylline", r["number"], a, v["reason"]) for r in report["theophylline"]
             for a, v in r["arms"].items() if v["status"] != "ok"]
    rows += [("Theophylline", r["number"], f"{a}, {h}", v["forecast"][h]["reason"]) for r in report["theophylline"]
             for a, v in r["arms"].items() for h in v.get("forecast", {}) if isinstance(v["forecast"][h], dict)]
    if not rows:
        return "No arm failed."
    return "Failed, and counted in the tables:\n\n" + "\n".join(
        f"- {where}, {number}, {what}: {reason.replace(chr(10), ' ')[:200]}" for where, number, what, reason in rows)


def section(report, mode):
    if report is None:
        return "Not recorded yet: `just on-demand neural-parallax` writes it."
    chosen = judged(report)["recommended"]
    batch = report["batch_dependence"]
    return "\n\n".join([
        f"Computed at {describe(report)}.",
        "The plan's rules, for new subjects of the training design. Errors are in standard deviations of the exact "
        "posterior.", rule_table(report),
        "**Recommended for a frozen read by the plan's rule: " + (
            ", ".join(f"`{a}`" for a in chosen) if chosen else "none; `typical_difference` stays the documented choice") + ".**",
        "The reads against the exact posteriors. RMSE is of the log individual parameters, in prior standard deviations; "
        "the forecast loss is the median log predictive density of a subject's later records, exact less read.",
        read_table(report), "What the checks caught:", check_table(report),
        "The fitted populations:", population_table(report), "The cost of a read:", cost_table(report),
        "Theophylline, a split within one study's twelve subjects, never an external validation:",
        theophylline_table(report),
        f"A feature normalized over the supplied batch is no function of one subject: the same eight residuals move by up "
        f"to {batch['largest_move']:.1f} as the rest of the batch changes, and one observation read alone is "
        f"{batch['one_observation']['feature']:.0f} whatever it was.",
        failures(report),
        "![Error of the posterior mean and width against the exact posterior, coverage, and the forecast loss, by "
        f"input](assets/{asset_name(STEM, 'png', mode)})"])


def figure(report, assets, mode):
    import dashboard_style as style
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.use()
    colours = dict(zip(ARMS, (style.TEAL, style.ORANGE, style.PURPLE, style.BLUE, style.PINK, "#facc15", "#cbd5e1")))
    cells = [c for c in CELLS if any(r["cell"] == c for r in report["cells"])]
    drawn, axes = plt.subplots(3, len(cells), figsize=(5.2 * len(cells), 10.5), squeeze=False)
    for k, cell in enumerate(cells):
        top, middle, bottom = axes[:, k]
        shown = [a for a in ARMS if any(a in r["arms"] for r in report["cells"] if r["cell"] == cell)]
        for j, arm in enumerate(shown):
            for cohort, filled in (("same_design", True), ("simulated_study_shift", False)):
                rows = subjects_of(report, cell, arm, cohort)
                found = measured(rows)
                if "mean_error" not in found:
                    continue
                usable = [s for s in rows.values() if "from_exact" in s and s["usable"]]
                at = j + (-0.16 if filled else 0.16)
                fill = colours[arm] if filled else "none"
                for axis, values in ((top, np.abs([s["from_exact"] for s in usable]).ravel()),
                                     (middle, np.array([s["sd_ratio"] for s in usable]).ravel())):
                    low, mid, high = np.quantile(values, [0.1, 0.5, 0.9])
                    axis.plot([at, at], [low, high], color=colours[arm], lw=2)
                    axis.plot(at, mid, "o", ms=9, mew=2, color=colours[arm], mfc=fill)
                bottom.plot(at, 100 * found["coverage"][0.9], "o", ms=9, mew=2, color=colours[arm], mfc=fill)
                bottom.plot(at, 100 * found["exact_coverage"], "_", ms=16, mew=2.5, color=style.TEXT_LIGHT)
        top.set_title(CELLS[cell])
        top.set_yscale("log")
        middle.set_yscale("log")
        middle.axhspan(0.667, 1.5, color=style.GRID_COLOR, zorder=0)
        middle.axhline(1, color=style.TEXT_MUTED, lw=1)
        bottom.axhspan(85, 95, color=style.GRID_COLOR, zorder=0)
        bottom.set_ylim(0, 103)
        for axis in (top, middle, bottom):
            labels = [ARMS[a] for a in shown] if axis is bottom else []
            axis.set_xticks(range(len(shown)), labels or [""] * len(shown), rotation=35, ha="right")
            axis.grid(True, axis="y")
            axis.set_xlim(-0.6, len(shown) - 0.4)
    axes[0, 0].set_ylabel("Error of the posterior mean, exact SDs")
    axes[1, 0].set_ylabel("Posterior SD over the exact one's")
    axes[2, 0].set_ylabel("True parameters inside the 90% interval, %")
    drawn.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=9, color=style.TEXT_LIGHT, label="Training design"),
        Line2D([], [], ls="", marker="o", ms=9, mew=2, mfc="none", color=style.TEXT_LIGHT, label="Simulated shift"),
        Line2D([], [], color=style.TEXT_LIGHT, lw=2, label="10th to 90th percentile (top two rows)"),
        Line2D([], [], ls="", marker="_", ms=16, mew=2.5, color=style.TEXT_LIGHT, label="The exact posterior's (bottom row)"),
        plt.Rectangle((0, 0), 1, 1, color=style.GRID_COLOR, label="The plan's band")],
        loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5)
    if mode == "smoke":
        drawn.text(0.5, 1.0, "SMOKE RUN: encoders of a few steps, not a result", ha="center", va="bottom", fontsize=13,
                   color=style.ORANGE)
    drawn.tight_layout()
    assets.mkdir(parents=True, exist_ok=True)
    drawn.savefig(asset_path(assets, STEM, "png", mode), dpi=130, bbox_inches="tight")
    plt.close(drawn)
