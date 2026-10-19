#!/usr/bin/env python3
"""Independent reference for the `observed_outcome` trajectory and `linear_up_log_down` (issue #64).

`python3 validation/scripts/derived_metrics_observed.py .` (after run_derived_metrics_cases.py).

MANTRA's keyed ChaCha stream cannot be reproduced from Python, so the noisy metrics are compared
*distributionally*: this script draws its own residual noise with numpy from the closed-form oral
trajectory and the model's declared combined error (`sd^2 = sigma_add^2 + sigma_prop^2 * pred^2`),
reduces with its own numpy reducers, and compares the mean and five quantiles of each metric (and
the probability mass of the Tmax schedule point) with MANTRA's per-draw results, in bootstrap
standard errors of a MANTRA-sized sample. Also writes controls and one figure.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import derived_metrics_oracle as oracle  # noqa: E402

PROBABILITIES = (0.05, 0.25, 0.5, 0.75, 0.95)
ORACLE_DRAWS = 100_000


def load_case(root, case):
    request = json.loads((root / case["request_path"]).read_text())
    report = json.loads((root / case["report_path"]).read_text())
    p = oracle.params(root / case["model"])
    return request, report, p


def bateman(t, cl, v, ka, dose):
    k = cl / v
    return dose * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))


def dose_of(root, case, subject):
    records = oracle.subject_records(root / case["events"])[subject]
    (dose,) = [r["amount"] for r in records if r["kind"] == "dose"]
    return dose


def latent(p, times, dose, eta=None):
    eta = np.zeros((1, 3)) if eta is None else eta
    ka = p.get("KA", p.get("Ka"))
    cl, v, ka = p["CL"] * np.exp(eta[:, 0]), p["V"] * np.exp(eta[:, 1]), ka * np.exp(eta[:, 2])
    return bateman(times[None, :], cl[:, None], v[:, None], ka[:, None], dose)


def noisy(p, pred, rng):
    sd = np.sqrt(p["SIGMA_ADD"] ** 2 + (p["SIGMA_PROP"] * pred) ** 2)
    return pred + sd * rng.standard_normal(pred.shape)


def trapezoid(t, y):
    return 0.5 * ((y[..., 1:] + y[..., :-1]) * np.diff(t)).sum(axis=-1)


def reduce(times, y, censoring):
    """The oracle's own reducers; returns per-draw dict of arrays (NaN = not summarised)."""
    keep = np.ones_like(y, dtype=bool)
    censored = np.zeros(len(y), dtype=bool)
    if censoring:
        outside = (y < censoring["lloq"]) if censoring.get("lloq") is not None else np.zeros_like(keep)
        censored = outside.any(axis=1)
        if censoring["policy"] == "drop_flagged":
            keep = ~outside
    auc = np.full(len(y), np.nan)
    twa = np.full(len(y), np.nan)
    cmax = np.full(len(y), np.nan)
    tmax = np.full(len(y), np.nan)
    for i in range(len(y)):
        if censoring and censoring["policy"] == "fail_realisation" and censored[i]:
            continue
        mask = keep[i]
        if mask.sum() < 2:
            continue
        t, v = times[mask], y[i, mask]
        auc[i] = trapezoid(t, v)
        twa[i] = auc[i] / (t[-1] - t[0])
        cmax[i] = v.max()
        tmax[i] = t[int(np.argmax(v))]
    return {"auc_obs": auc, "twa_obs": twa, "cmax_obs": cmax, "tmax_obs": tmax}, censored


def stats(values):
    return {"mean": float(np.mean(values)),
            **{f"q{int(q * 100):02d}": float(np.quantile(values, q)) for q in PROBABILITIES}}


def bootstrap_se(sample, size, replicates=300, seed=7, cluster=1):
    """SE of each statistic for a MANTRA-sized sample. With `cluster > 1` the sample is
    `size // cluster` latent draws each carrying `cluster` noise draws, so whole clusters are
    resampled: the latent-draw variability, not the noise count, limits the precision."""
    rng = np.random.default_rng(seed)
    if cluster > 1:
        groups = sample.reshape(-1, cluster)
        out = [stats(groups[rng.integers(0, len(groups), size // cluster)].ravel())
               for _ in range(replicates)]
    else:
        out = [stats(rng.choice(sample, size=size)) for _ in range(replicates)]
    return {key: float(np.std([o[key] for o in out], ddof=1)) for key in out[0]}


def oracle_draws(root, case, request, p, subject, rng):
    times = np.array(request["trajectory"]["times"])
    dose = dose_of(root, case, subject)
    if request["population"]["kind"] == "population":
        model = json.loads((root / case["model"]).read_text())["scientific_model"]
        omega = np.array(model["random_effects"][0]["covariance"])
        nd = request["trajectory"]["noise_draws"]
        eta = np.repeat(rng.multivariate_normal(np.zeros(len(omega)), omega,
                                                size=ORACLE_DRAWS // nd), nd, axis=0)
    else:
        eta = np.zeros((ORACLE_DRAWS, 3))
    pred = latent(p, times, dose, eta)
    return times, pred, noisy(p, pred, rng)


def rows_for_case(root, case):
    request, report, p = load_case(root, case)
    censoring = request["trajectory"].get("censoring")
    rng = np.random.default_rng(20260930)
    rows, status = [], []
    for subject in sorted({r["subject"] for r in report["results"]}):
        times, _pred, y = oracle_draws(root, case, request, p, subject, rng)
        reference, censored = reduce(times, y, censoring)
        mine = [r for r in report["results"] if r["subject"] == subject]
        n = len(mine)
        for spec in request["metrics"]:
            metric_id = spec["id"]
            values = np.array([
                next(m for m in r["metrics"] if m["id"] == metric_id).get(
                    "time" if spec["kind"] == "time_of_maximum" else "value", np.nan)
                for r in mine], dtype=float)
            ok = np.array([next(m for m in r["metrics"] if m["id"] == metric_id)["status"] == "ok"
                           for r in mine])
            ref = reference[metric_id]
            ref_ok = ref[~np.isnan(ref)]
            got = values[ok]
            # the fraction of realisations that summarised must agree (censoring policies change it)
            frac_ref, frac_got = len(ref_ok) / len(ref), ok.mean()
            se_frac = np.sqrt(max(frac_ref * (1 - frac_ref), 1e-12) / n)
            rows.append({"case": case["id"], "subject": subject, "metric": metric_id,
                         "statistic": "P(summarised)", "mantra": float(frac_got),
                         "oracle": float(frac_ref), "standard_error": float(se_frac),
                         "z": float((frac_got - frac_ref) / se_frac),
                         "passed": bool(abs(frac_got - frac_ref) <= case["tolerance"] * se_frac + 1e-12)})
            if len(got) < 2 or len(ref_ok) < 2:
                continue
            if spec["kind"] == "time_of_maximum":
                for t in times:
                    p_ref, p_got = float((ref_ok == t).mean()), float((got == t).mean())
                    se = float(np.sqrt(max(p_ref * (1 - p_ref), 1e-12) / len(got)))
                    rows.append({"case": case["id"], "subject": subject, "metric": metric_id,
                                 "statistic": f"P(t={t:g})", "mantra": p_got, "oracle": p_ref,
                                 "standard_error": se, "z": (p_got - p_ref) / se,
                                 "passed": bool(abs(p_got - p_ref) <= case["tolerance"] * se)})
                continue
            clustered = request["population"]["kind"] == "population" and len(ref_ok) == len(ref)
            se = bootstrap_se(ref_ok, len(got),
                              cluster=request["trajectory"]["noise_draws"] if clustered else 1)
            want, have = stats(ref_ok), stats(got)
            for key in have:
                z = (have[key] - want[key]) / se[key] if se[key] > 0 else 0.0
                rows.append({"case": case["id"], "subject": subject, "metric": metric_id,
                             "statistic": key, "mantra": have[key], "oracle": want[key],
                             "standard_error": se[key], "z": z,
                             "passed": bool(abs(z) <= case["tolerance"])})
        counts = {}
        for r in mine:
            for m in r["metrics"][:1]:
                counts[m["status"]] = counts.get(m["status"], 0) + 1
        status.append({"case": case["id"], "subject": subject, "realisations": n,
                       "status_counts": counts,
                       "oracle_censored_fraction": float(censored.mean()) if censoring else 0.0})
    return rows, status


def log_down_rows(root, case):
    request, report, p = load_case(root, case)
    times = np.array(request["trajectory"]["times"])
    rows = []
    for result in report["results"]:
        dose = dose_of(root, case, result["subject"])
        y = latent(p, times, dose)[0]
        auc = 0.0
        for (t1, t2), (y1, y2) in zip(zip(times[:-1], times[1:]), zip(y[:-1], y[1:])):
            auc += (y1 - y2) * (t2 - t1) / np.log(y1 / y2) if y1 > y2 else 0.5 * (y1 + y2) * (t2 - t1)
        linear = float(trapezoid(times, y))
        got = {m["id"]: m for m in result["metrics"]}
        for metric_id, want in (("auc_log_down", auc), ("twa_log_down", auc / (times[-1] - times[0]))):
            value = got[metric_id]["value"]
            rows.append({"case": case["id"], "subject": result["subject"], "metric": metric_id,
                         "mantra": value, "oracle": float(want), "linear_trapezoid": linear,
                         "passed": bool(abs(value - want) <= case["tolerance"] * max(1.0, abs(want)))})
    return rows


def controls(root, case):
    """Noisy-sample Cmax vs the latent Cmax vs the Cmax of the averaged noisy curve (subject-1)."""
    request, report, p = load_case(root, case)
    rng = np.random.default_rng(5)
    times, pred, y = oracle_draws(root, case, request, p, "subject-1", rng)
    mine = np.array([next(m for m in r["metrics"] if m["id"] == "cmax_obs")["value"]
                     for r in report["results"] if r["subject"] == "subject-1"])
    return {"case": case["id"], "cmax_observed_mantra_mean": float(mine.mean()),
            "cmax_observed_oracle_mean": float(y.max(axis=1).mean()),
            "cmax_latent_sample": float(pred[0].max()),
            "cmax_of_mean_noisy_curve": float(y.mean(axis=0).max()),
            "_times": times.tolist(), "_latent": pred[0].tolist(), "_mean_curve": y.mean(axis=0).tolist(),
            "_mantra_cmax": mine.tolist(), "_oracle_cmax": y.max(axis=1)[:20000].tolist(),
            "_paths": y[:6].tolist()}


def figure(root, control, rows, status_rows, path):
    style.use()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    times = np.array(control["_times"])
    ax = axes[0, 0]
    for i, path_ in enumerate(control["_paths"]):
        ax.plot(times, path_, "o-", color=style.SERIES[i % 5], alpha=0.6, lw=1, ms=3)
    ax.plot(times, control["_latent"], color=style.TEXT_LIGHT, lw=2, label="latent (residual-free)")
    ax.axhline(0.06, color=style.PINK, ls=":", lw=1.2, label="LLOQ 0.06 (censoring cases)")
    ax.set_title("A. Six noisy realisations at the schedule (combined error)")
    ax.set_xlabel("time (h)"); ax.set_ylabel("concentration (mg/L)"); ax.legend(fontsize=8); ax.grid(True)

    ax = axes[0, 1]
    bins = np.linspace(min(control["_oracle_cmax"]), max(control["_oracle_cmax"]), 60)
    ax.hist(control["_oracle_cmax"], bins=bins, density=True, color=style.ORANGE, alpha=0.4,
            label="independent numpy noise")
    ax.hist(control["_mantra_cmax"], bins=bins, density=True, histtype="step", color=style.TEAL, lw=2,
            label="MANTRA observed_outcome")
    ax.axvline(control["cmax_latent_sample"], color=style.TEXT_LIGHT, lw=1.5,
               label=f"latent Cmax {control['cmax_latent_sample']:.3f}")
    ax.axvline(control["cmax_of_mean_noisy_curve"], color=style.PURPLE, ls="--", lw=1.5,
               label=f"Cmax of averaged noisy curve {control['cmax_of_mean_noisy_curve']:.3f}")
    ax.set_title(f"B. Observed Cmax is a different estimand (mean {control['cmax_observed_mantra_mean']:.3f})")
    ax.set_xlabel("Cmax (mg/L)"); ax.set_ylabel("density"); ax.legend(fontsize=8); ax.grid(True)

    ax = axes[1, 0]
    labels, means = [], []
    for cid in ("oral_observed", "oral_observed_keep_value", "oral_observed_fail_realisation",
                "oral_observed_drop_flagged"):
        sel = [r for r in rows if r["case"] == cid and r["metric"] == "auc_obs" and r["statistic"] == "mean"
               and r["subject"] == "subject-1"]
        if sel:
            labels.append(cid.replace("oral_observed_", "").replace("oral_observed", "no limits"))
            means.append((sel[0]["mantra"], sel[0]["oracle"]))
    x = np.arange(len(labels))
    ax.bar(x - 0.18, [m[0] for m in means], 0.36, color=style.TEAL, label="MANTRA")
    ax.bar(x + 0.18, [m[1] for m in means], 0.36, color=style.ORANGE, label="independent")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("C. Mean observed AUC by censoring policy (fail: conditional on none censored)")
    ax.set_ylabel("AUC (mg h / L)"); ax.legend(fontsize=8); ax.grid(True, axis="y")

    ax = axes[1, 1]
    z = [r["z"] for r in rows]
    ax.hist(z, bins=30, color=style.BLUE, alpha=0.8)
    ax.axvline(-4.5, color=style.PINK, ls="--"); ax.axvline(4.5, color=style.PINK, ls="--")
    ax.set_title(f"D. Standardised differences, {len(z)} statistics (limit 4.5)")
    ax.set_xlabel("(MANTRA - independent) / bootstrap SE"); ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(root):
    root = Path(root)
    manifest = json.loads((root / "validation/derived_metrics/fixtures/cases.json").read_text())
    rows, status_rows, log_rows, control = [], [], [], None
    for case in manifest["cases"]:
        if case.get("layer") == "observed_outcome":
            r, s = rows_for_case(root, case)
            rows += r
            status_rows += s
            if case["id"] == "oral_observed":
                control = controls(root, case)
        elif case.get("layer") == "log_down":
            log_rows += log_down_rows(root, case)
    out = root / "validation/derived_metrics/reports"
    public = {k: v for k, v in control.items() if not k.startswith("_")}
    (out / "observed_comparison.json").write_bytes((json.dumps(
        {"rows": rows, "status": status_rows, "controls": public, "log_down": log_rows},
        indent=1, default=float) + "\n").encode())
    assets = root / "validation/derived_metrics/assets"
    assets.mkdir(parents=True, exist_ok=True)
    figure(root, control, rows, status_rows, assets / "observed_outcome.png")
    bad = [r for r in rows + log_rows if not r["passed"]]
    total = len(rows) + len(log_rows)
    print(f"observed_outcome: {total - len(bad)}/{total} statistics agree")
    if bad:
        for r in bad[:20]:
            print("FAILED", r)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
