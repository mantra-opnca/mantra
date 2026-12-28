"""Asserts what `validation/causal_er/followups/README.md` states (issue #338), from its reports.

    uv run python3 validation/scripts/verify_causal_er_followups.py . --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_tier  # noqa: E402


FAILURES = []


def check(condition, message):
    if not condition:
        FAILURES.append(message)


def bias(s):
    return None if s is None or not s.get("n") else s["bias"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation/causal_er/followups"
    summary = json.loads(evidence_tier.report_path(layer / "reports", "summary", args.mode).read_text())
    full = args.mode == "full"
    arms = summary["arms"]
    tolerance = 3.0 if full else 10.0  # pp, on a mean over the tier's replicates

    def within(s):
        # The mean bias over the replicates against the tolerance plus two Monte Carlo standard
        # errors of that mean (the trials' own sampling error: 200 subjects' nuisance fits, a
        # positivity-hungry regime that scatters widely across trials, a joint fit's hazard scale).
        allowance = tolerance + 200.0 * (s.get("bias_se") or 0.0)
        return abs(bias(s)) < allowance, allowance

    for name, d in summary["denominators"].items():
        check(d["oracle_failed"] == 0, f"{name}: the independent estimator failed on {d['oracle_failed']} replicates")
        check(d["with_failed_stage"] == 0, f"{name}: {d['with_failed_stage']} replicates had a failed stage: {d['failures'][:2]}")

    if "dynamic" in arms:
        dyn = arms["dynamic"]
        for regime in ("e2_hold", "e2_step", "dose_hold", "dose_half"):
            ok, allowance = within(dyn[regime]["mantra"])
            check(ok, f"dynamic {regime}: MANTRA bias {bias(dyn[regime]['mantra']):.2f} pp (allowance {allowance:.2f})")
            check(dyn[regime]["fired_mean"] > 0.02, f"dynamic {regime}: the rule never fires")
        for regime in ("e2_hold", "e2_step"):
            check(abs(bias(dyn[regime]["mantra_minus_oracle"])) < (1.0 if full else 3.0),
                  f"dynamic {regime}: MANTRA − oracle {bias(dyn[regime]['mantra_minus_oracle']):.2f} pp")
        # The rule read before the draw misses the first interval's hold and lags every later one.
        # Read against the oracle on the same trials, so the trials' own error cancels.
        mutant = bias(dyn["e2_hold"]["mutant_rule_before_draw"]) - bias(dyn["e2_hold"]["oracle"])
        check(abs(mutant) > 1.0, f"dynamic: the rule-before-draw mutant ({mutant:.2f} pp from the oracle) is not detectable")

    if "competing" in arms:
        comp = arms["competing"]
        for level in ("1.0", "2.0"):
            r = comp[level]
            for q in ("total_effect", "competing", "cde"):
                ok, allowance = within(r[q])
                check(ok, f"competing e={level} {q}: bias {bias(r[q]):.2f} pp (allowance {allowance:.2f})")
            check(abs(bias(r["mantra_minus_oracle"])) < (1.0 if full else 3.0), f"competing e={level}: MANTRA − oracle {bias(r['mantra_minus_oracle']):.2f} pp")
            # A hazard blind to the competing event, read as the total effect, is wrong by the
            # competing incidence. Read as the CDE it is short too, by less: the row of the interval
            # the competing event ends reads "at risk, no primary event" though the primary hazard
            # was never applied there (the competing event is decided first), so the blind hazard
            # is too low. The evidence states both; neither reading is an estimate of either estimand.
            check(bias(r["blind_as_total"]) > 5.0, f"competing e={level}: the blind hazard read as the total effect is only {bias(r['blind_as_total']):.2f} pp off")
            short = bias(r["blind_as_cde"])
            check(not full or (short < 0.0 and abs(short) < bias(r["blind_as_total"]) / 2.0),
                  f"competing e={level}: the blind hazard as the CDE: {short:.2f} pp (expected short, by less than half the total-effect error)")
            check(bias(r["mutant_blind_as_total"]) > 5.0, "competing: the oracle's blind mutant is not detectable")

    if "censoring" in arms:
        cens = arms["censoring"]
        for level in ("1.0", "2.0"):
            mar = cens["mar"][level]
            ok, allowance = within(mar["weighted"])
            check(ok, f"censoring MAR e={level}: weighted bias {bias(mar['weighted']):.2f} pp (allowance {allowance:.2f})")
            check(abs(bias(mar["mantra_minus_oracle"])) < (1.0 if full else 3.0), f"censoring MAR e={level}: MANTRA − oracle {bias(mar['mantra_minus_oracle']):.2f} pp")
        mnar = cens["mnar"]["2.0"]
        shifts = sorted(mnar["tipping"], key=float)
        values = [bias(mnar["tipping"][s]) for s in shifts]
        # The range moves with the declared shift (every tier); over the full tier's trials it
        # brackets the truth (a 100-subject smoke trial with heavy dropout can sit outside it).
        check(all(a < b for a, b in zip(values, values[1:])),
              f"censoring MNAR: the tipping range {[round(v, 2) for v in values]} is not monotone in the shift")
        if full:
            check(min(values) < 0 < max(values) or mnar["range_brackets_truth"] > 0.5,
                  f"censoring MNAR: the tipping range {[round(v, 2) for v in values]} does not bracket the truth")
        if full:
            # Where the range crosses zero (interpolated between the declared shifts) is near the
            # process's own shift: the declared range is read, never a point claim.
            crossing = None
            for (s0, v0), (s1, v1) in zip(zip(shifts, values), zip(shifts[1:], values[1:])):
                if v0 <= 0.0 <= v1:
                    crossing = float(s0) + (float(s1) - float(s0)) * (-v0) / (v1 - v0)
                    break
            own = summary.get("parameters", {}).get("mnar_shift", 1.5)
            check(crossing is not None and abs(crossing - own) < 0.5,
                  f"censoring MNAR: the range crosses the truth at shift {crossing}, the process's own is {own}")

    if "doubly_robust" in arms:
        dr = arms["doubly_robust"]
        m = dr["mantra"]


        for method in ("aipw_bin", "tmle_bin"):
            for arm in ("1.0", "1.5"):
                ok, allowance = within(m[method][arm])
                check(ok, f"{method} e={arm}: bias {bias(m[method][arm]):.2f} pp (allowance {allowance:.2f})")
        for method in ("aipw_shift", "tmle_shift", "tmle_shift_crossfit"):
            for arm in ("up", "down"):
                ok, allowance = within(m[method][arm])
                check(ok, f"{method} {arm}: bias {bias(m[method][arm]):.2f} pp (allowance {allowance:.2f})")
        for arm in ("1.0", "1.5"):
            ok, allowance = within(m["tmle_bin_misspecified"][arm])
            check(ok, f"tmle misspecified e={arm}: bias {bias(m['tmle_bin_misspecified'][arm]):.2f} pp (allowance {allowance:.2f})")
        o = dr["oracle"]
        if full:
            # The plug-in under the misspecified regression is biased where the targeted estimator,
            # with the exposure density right, is not: over the shift regimes (the binned regimes'
            # regression reads no exposure, so the plug-in's misspecification there is the same
            # biomarker omission the targeting corrects less sharply), its worst bias exceeds
            # TMLE's by two points.
            worst_plugin = max(abs(bias(o["plugin_misspecified"][a])) for a in ("up", "down"))
            worst_tmle = max(abs(bias(o["tmle_misspecified"][a])) for a in ("up", "down"))
            check(worst_plugin > worst_tmle + 2.0 and worst_plugin > 3.0,
                  f"doubly robust: the misspecified plug-in ({worst_plugin:.2f} pp) is not worse than TMLE ({worst_tmle:.2f} pp)")
        for method, rows in dr["mantra_minus_oracle"].items():
            for arm, s in rows.items():
                check(abs(bias(s)) < (1.0 if full else 3.0), f"{method} {arm}: MANTRA − oracle {bias(s):.2f} pp")

    if "joint" in arms:
        j = arms["joint"]
        weak, rich = j["weak"], j["rich"]
        check(weak["joint_fit_converged"] == weak["replicates"], "joint: a joint fit did not converge")
        for level in ("1.0", "2.0"):
            check(abs(bias(weak[level]["mantra_minus_oracle"])) < (1.0 if full else 3.0),
                  f"joint e={level}: MANTRA − oracle {bias(weak[level]['mantra_minus_oracle']):.2f} pp")
            # The joint route's estimate carries the joint fit's own sampling error (the hazard's
            # scale from a few dozen events): the mean bias over the trials is read against the
            # tolerance plus two Monte Carlo standard errors of that mean; the one smoke trial
            # only has to be in range.
            s = weak[level]["joint"]
            allowance = tolerance + 200.0 * (s.get("bias_se") or 0.0) if full else 25.0
            check(abs(bias(s)) < allowance, f"joint e={level}: bias {bias(s):.2f} pp (allowance {allowance:.2f})")
        if full:
            # Weak PK: the joint route is at least as close to the truth as the two-step plug-in
            # (the comparison the README reports; the direction beyond that is read from the table).
            check(abs(bias(weak["2.0"]["joint"])) < abs(bias(weak["2.0"]["two_step"])) + 1.0,
                  f"joint: the joint route ({bias(weak['2.0']['joint']):.2f} pp) is worse than the two-step plug-in ({bias(weak['2.0']['two_step']):.2f} pp)")
            check(abs(bias(weak["2.0"]["mutant_typical_subject"]) - bias(weak["2.0"]["joint"])) > 1.0,
                  "joint: the typical-subject mutant is not detectable")
            # Rich PK: on the same trial, the discrete estimate at the finest grid agrees with the
            # joint route's continuous-time estimate; the trend over the widths is in the table.
            for level in ("1.0", "2.0"):
                w = [abs(bias(rich[level][f"two_step_w{k}_minus_joint"])) for k in ("1", "0.5", "0.25")]
                check(w[2] < 3.0, f"joint rich e={level}: the quarter grid is {w[2]:.2f} pp from the joint route")
    if FAILURES:
        for message in FAILURES:
            print(f"verify_causal_er_followups: {message}")
        raise SystemExit(1)
    print(f"verify_causal_er_followups ({args.mode}): ok")


if __name__ == "__main__":
    main()
