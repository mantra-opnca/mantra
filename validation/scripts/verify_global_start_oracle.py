#!/usr/bin/env python3
"""Independent NumPy oracle for issue #306's population searches.

Reads the step records the `global_start_oracle` example writes (each update's state in, the draws
it consumed, the candidates and their values, its state out, and each search's archive) and
re-derives every update without sharing any production algorithm:

* CMA-ES from Hansen's tutorial (arXiv:1604.00772, positive weights): the constants, the ranking,
  the weighted recombination of the mean, cumulative step-size adaptation, the rank-one and
  rank-mu covariance update with the `h_sigma` stall, Hansen's (2011) clipping of an injected or
  repaired step to Mahalanobis length `sqrt(n) + 2n/(n+2)`, the sampling identity
  `y' C^-1 y = z'z`, a refused update leaving the state unchanged, and IPOP's doubling.
* gage, operator by operator: the elite set, both fitness-diversity rules (the prototype's product
  and fitness sharing) as log-weights, the draws without replacement, the uniform culling, the
  duplicate count and hypermutation rate, the spread-adaptive rate, every offspring's parents,
  crossover and random-reset mutation, the immigrants, both reinsertion triggers and what they
  reinsert, the seeds, the fitness-weighted centroids over the finite history, the best-ever
  archive, the uniform and pilot-run initial populations, and the reflect box policy.

* eSS (issue #418, experimental), its whole state machine replayed from the archive's values: the
  reference set sorted before it recombines, the too-close members pruned (a box-normalized
  distance), the biased hyper-rectangle of Egea et al. (2009) for every ordered pair and the child
  drawn in it, each member's best child, every go-beyond walk (its parent, child and the factor
  doubling after every second draw, Egea et al. 2009, algorithm 1), the update that replaces a
  member by a lower child, the stagnation count and its random replacement, and a failed
  candidate never becoming a member. Each surface value is computed again here.

What is not re-derived: the keyed ChaCha streams themselves (the oracle reads the draws the
production code recorded) and the scrambled Sobol' points (checked only to lie in the box).

Usage: verify_global_start_oracle.py ROOT --mode smoke|full --steps PATH
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402

FAILURES = []
COUNTS = {}
DEVIATION = {}


def check(condition, message, kind):
    COUNTS[kind] = COUNTS.get(kind, 0) + 1
    if not condition:
        FAILURES.append(message)
    return bool(condition)


def deviation(kind, value):
    DEVIATION[kind] = max(DEVIATION.get(kind, 0.0), float(value))


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scale = max(1.0, float(np.max(np.abs(b))) if b.size else 1.0)
    return float(np.max(np.abs(a - b))) / scale if a.size else 0.0


def log_ndtr(x):
    return math.log(0.5 * math.erfc(-x / math.sqrt(2.0)))


def reflect(x, low, high):
    if low <= x <= high:
        return x
    width = high - low
    period = 2.0 * width
    offset = math.fmod(x - low, period)
    if offset < 0:
        offset += period
    value = low + offset if offset <= width else high - (offset - width)
    return min(max(value, low), high)


def rank(candidates):
    finite = sorted((c for c in candidates if c["value"] is not None), key=lambda c: (c["value"], c["id"]))
    failed = sorted((c for c in candidates if c["value"] is None), key=lambda c: c["id"])
    return finite + failed


# --- CMA-ES -------------------------------------------------------------------------------------


def cma_constants(n, lam, mu):
    raw = np.array([math.log((lam + 1) / 2) - math.log(i) for i in range(1, mu + 1)])
    w = raw / raw.sum()
    mu_eff = 1.0 / np.sum(w**2)
    c_sigma = (mu_eff + 2) / (n + mu_eff + 5)
    d_sigma = 1 + 2 * max(0.0, math.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sigma
    c_c = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
    c_1 = 2 / ((n + 1.3) ** 2 + mu_eff)
    c_mu = min(1 - c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
    chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    return dict(weights=w, mu_eff=mu_eff, c_sigma=c_sigma, d_sigma=d_sigma, c_c=c_c, c_1=c_1,
                c_mu=c_mu, chi_n=chi_n, c_y=math.sqrt(n) + 2 * n / (n + 2))


def verify_cma(case):
    name = case["name"]
    spec = case["request"]["algorithm"]
    previous_lambda = None
    previous_restart = None
    previous_out = None
    for index, step in enumerate(case["steps"]):
        where = f"{name} step {index}"
        unit = np.array(step["unit"])
        n = len(unit)
        recorded = step["constants"]
        lam, mu = recorded["lambda"], recorded["mu"]
        if step["restart"] != previous_restart:
            if previous_restart is not None:
                check(lam == 2 * previous_lambda, f"{where}: IPOP lambda {lam} is not twice {previous_lambda}", "cma_ipop")
                s_in = step["state_in"]
                check(s_in["g"] == 0 and s_in["sigma"] == spec["initial_step"]
                      and np.allclose(s_in["c"], np.eye(n)) and not np.any(s_in["p_c"]) and not np.any(s_in["p_sigma"]),
                      f"{where}: a restart does not start from a fresh distribution", "cma_ipop")
            else:
                default = 4 + int(math.floor(3 * math.log(n)))
                check(lam == (spec.get("population") or default), f"{where}: first lambda {lam}", "cma_constants")
            previous_restart, previous_lambda = step["restart"], lam
        elif previous_out is not None:
            check(rel(step["state_in"]["mean"], previous_out["mean"]) == 0.0
                  and step["state_in"]["sigma"] == previous_out["sigma"],
                  f"{where}: the state carried between generations moved", "cma_carry")
        constants = cma_constants(n, lam, mu)
        check(mu == lam // 2, f"{where}: mu {mu} is not lambda/2", "cma_constants")
        for key in ("mu_eff", "c_sigma", "d_sigma", "c_c", "c_1", "c_mu", "chi_n", "c_y"):
            d = abs(recorded[key] - constants[key]) / max(1.0, abs(constants[key]))
            deviation("cma_constants", d)
            check(d < 1e-13, f"{where}: constant {key} {recorded[key]} vs {constants[key]}", "cma_constants")
        check(rel(recorded["weights"], constants["weights"]) < 1e-13, f"{where}: weights", "cma_constants")

        s_in = step["state_in"]
        m = np.array(s_in["mean"])
        sigma = s_in["sigma"]
        C = np.array(s_in["c"])
        values, vectors = np.linalg.eigh(C)
        c_inv_half = vectors @ np.diag(1 / np.sqrt(values)) @ vectors.T
        c_inv = vectors @ np.diag(1 / values) @ vectors.T
        candidates = step["candidates"]
        order = rank(candidates)
        check([candidates.index(c) for c in order] == step["rank"], f"{where}: ranking", "cma_rank")
        # The sampling identity, for every sample the box policy did not move. `y` is recovered
        # from the stored point, `x = m + sigma y` rounded: the step `x - m` is of size
        # sigma sqrt(lambda(C)), so `z = C^-1/2 y` carries a relative error of about
        # eps |x| / (sigma sqrt(lambda_min(C))) per coordinate, which the tolerance carries.
        condition = float(np.max(values) / np.min(values))
        for c in candidates:
            if c["z"] is None or c["injected"] or c["reflected"]:
                continue
            x = np.array(c["point"]) / unit
            y = (x - m) / sigma
            z = np.array(c["z"])
            rounding = np.finfo(float).eps * max(float(np.max(np.abs(x))), float(np.max(np.abs(m))), 1.0) / (
                sigma * math.sqrt(float(np.min(values))))
            tolerance = condition * (1e-12 + 16 * rounding * (1.0 + float(np.linalg.norm(z))))
            d = abs(float(y @ c_inv @ y) - float(z @ z)) / max(1.0, float(z @ z))
            deviation("cma_sampling_over_tolerance", d / tolerance)
            check(d < tolerance, f"{where}: sample {c['id']} Mahalanobis {y @ c_inv @ y} vs {z @ z}", "cma_sampling")
        finite = [c for c in order if c["value"] is not None]
        if len(finite) < mu:
            check(step["refused"], f"{where}: {len(finite)} finite of mu {mu} not refused", "cma_refusal")
            check(step["state_out"] == step["state_in"], f"{where}: a refused update moved the state", "cma_refusal")
            previous_out = step["state_out"]
            continue
        check(not step["refused"], f"{where}: refused with {len(finite)} finite", "cma_refusal")
        w = constants["weights"]
        steps = []
        for c in finite[:mu]:
            y = (np.array(c["point"]) / unit - m) / sigma
            if c["injected"] or c["reflected"]:
                length = float(np.linalg.norm(c_inv_half @ y))
                if length > constants["c_y"]:
                    y = y * constants["c_y"] / length
                    COUNTS["cma_clipped"] = COUNTS.get("cma_clipped", 0) + 1
            steps.append(y)
        steps = np.array(steps)
        y_w = w @ steps
        mean = m + sigma * y_w
        cs, ds, cc, c1, cmu, chi_n = (constants[k] for k in ("c_sigma", "d_sigma", "c_c", "c_1", "c_mu", "chi_n"))
        p_sigma = (1 - cs) * np.array(s_in["p_sigma"]) + math.sqrt(cs * (2 - cs) * constants["mu_eff"]) * (c_inv_half @ y_w)
        g = s_in["g"] + 1
        h = float(np.linalg.norm(p_sigma) / math.sqrt(1 - (1 - cs) ** (2 * g)) < (1.4 + 2 / (n + 1)) * chi_n)
        p_c = (1 - cc) * np.array(s_in["p_c"]) + h * math.sqrt(cc * (2 - cc) * constants["mu_eff"]) * y_w
        delta = (1 - h) * cc * (2 - cc)
        rank_mu = sum(w[k] * np.outer(steps[k], steps[k]) for k in range(mu))
        C_out = (1 + c1 * delta - c1 - cmu) * C + c1 * np.outer(p_c, p_c) + cmu * rank_mu
        sigma_out = sigma * math.exp((cs / ds) * (np.linalg.norm(p_sigma) / chi_n - 1))
        out = step["state_out"]
        condition = float(np.max(values) / np.min(values))
        tolerance = 1e-11 * max(1.0, condition)
        for label, mine, theirs in (("mean", mean, out["mean"]), ("p_sigma", p_sigma, out["p_sigma"]),
                                    ("p_c", p_c, out["p_c"]), ("C", C_out, out["c"]), ("sigma", [sigma_out], [out["sigma"]])):
            d = rel(theirs, mine)
            deviation(f"cma_{label}", d)
            check(d < tolerance, f"{where}: {label} deviates by {d:.3e} (tolerance {tolerance:.1e})", "cma_update")
        check(out["g"] == g, f"{where}: generation counter", "cma_update")
        previous_out = out


# --- gage ---------------------------------------------------------------------------------------


def sample_sd(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def diversity_log_weights(rule, remainder, unit):
    f = np.array([c["value"] for c in remainder])
    centre, spread = f.mean(), sample_sd(f)
    temperature = rule["temperature"]
    fitness = -(f - centre) / (temperature * spread) if spread > 0 else np.zeros_like(f)
    points = np.array([c["point"] for c in remainder])
    if rule["kind"] == "prototype_product":
        mean = points.mean(axis=0)
        sd = np.array([sample_sd(points[:, j]) for j in range(points.shape[1])])
        # The mean over the coordinates with a spread (R's rowMeans(..., na.rm = TRUE)).
        spread = sd > 0
        if not spread.any():
            distance = np.zeros(len(remainder))
        else:
            distance = (np.abs(points[:, spread] - mean[spread]) / sd[spread]).mean(axis=1)
        return fitness + np.array([log_ndtr(v) for v in distance])
    radius, alpha = rule["niche_radius"], rule["alpha"]
    scaled = points / np.asarray(unit)
    niche = []
    for i in range(len(remainder)):
        d = np.sqrt(np.sum((scaled - scaled[i]) ** 2, axis=1))
        niche.append(np.sum(np.where(d < radius, 1 - (d / radius) ** alpha, 0.0)))
    return fitness - np.log(np.array(niche))


def pick(log_weights, taken, u):
    available = [i for i in range(len(log_weights)) if not taken[i]]
    top = max(log_weights[i] for i in available)
    weights = [math.exp(log_weights[i] - top) for i in available]
    target, cumulative = u * sum(weights), 0.0
    for k, i in enumerate(available):
        cumulative += weights[k]
        if target < cumulative:
            return i
    return available[-1]


def same(a, b):
    return len(a) == len(b) and all(x == y for x, y in zip(a, b))


def type7(values, p):
    return float(np.quantile(np.asarray(values, dtype=float), p, method="linear"))


def verify_gage(case):
    name = case["name"]
    request = case["request"]
    main_spec = request["algorithm"]
    main_engineering = main_spec.get("engineering", {})
    archive_rows = case["archive"]
    by_run = {}
    archives = {}
    for step in case["steps"]:
        by_run.setdefault(step["pilot"], []).append(step)
    p_m = main_spec["mutation"]["per_gene_probability"]
    split = main_spec["crossover"]["split"]
    fixed_fraction = main_spec["crossover"]["kind"] == "fixed_fraction"

    def seed_point(seed):
        # Each value names its coordinate by target, on the chart; the point is in the box's order.
        chart = {json.dumps(v["target"], sort_keys=True): v["value"]["chart"] for v in seed["values"]}
        return [chart[json.dumps(c["target"], sort_keys=True)] for c in request["coordinates"]]

    seeds = {s["seed"]["provenance"]["label"]: (s, seed_point(s["seed"]))
             for s in main_engineering.get("seeded_injection", [])}
    pilot_winners = []
    for run, steps in by_run.items():
        # A pilot run is a core GA at its own size (the prototype's bootboost).
        if run is None:
            spec, engineering = main_spec, main_engineering
        else:
            pilot = main_engineering["pilot_runs"]
            spec = dict(main_spec, population=pilot["population"], max_parents=pilot["population"])
            engineering = {}
        lam = spec["population"]
        boosted = {}
        archive = []
        for index, step in enumerate(steps):
            where = f"{name} run {run} step {index}"
            low, high, unit = np.array(step["low"]), np.array(step["high"]), np.array(step["unit"])
            width = high - low
            n = len(low)
            candidates = step["candidates"]
            g = step["generation"]
            # The archive the step started from is what the oracle kept.
            check([a["id"] for a in step["archive_in"]] == [a[1] for a in archive], f"{where}: archive in", "gage_archive")
            for c in candidates:
                if c["value"] is None or any(same(a[2], c["point"]) for a in archive):
                    continue
                archive.append((c["value"], c["id"], c["point"]))
            archive.sort(key=lambda a: (a[0], a[1]))
            del archive[spec["archive_size"]:]
            # Generation 0's population.
            if "initial_draws" in step:
                draws = step["initial_draws"]
                start = 1 if spec["include_package_start"] and run is None else 0
                if draws["kind"] == "uniform" and spec["initial_population"] == "uniform":
                    initial = [c for c in candidates if c["origin"]["kind"] == "initial"]
                    for c, u in zip(initial, draws["uniforms"]):
                        check(same(c["point"], list(low + np.array(u) * width)), f"{where}: initial point", "gage_initial")
                    check(len(initial) == len(draws["uniforms"]), f"{where}: initial count", "gage_initial")
                elif draws["kind"] == "pilot":
                    winners = np.array(pilot_winners)
                    centre = winners.mean(axis=0)
                    spread = np.array([sample_sd(winners[:, j]) for j in range(n)])
                    check(rel(draws["centre"], centre) < 1e-14 and rel(draws["spread"], spread) < 1e-14,
                          f"{where}: pilot distribution", "gage_pilot")
                    drawn = [c for c in candidates if c["origin"]["kind"] == "pilot_initial"][len(pilot_winners):]
                    for c, d in zip(drawn, draws["draws"]):
                        z = np.array(d["normals"][0])
                        point = [reflect(x, lo, hi) for x, lo, hi in zip(centre + spread * z, low, high)]
                        if request["box_policy"]["kind"] == "reflect":
                            check(rel(c["point"], point) < 1e-14, f"{where}: pilot initial point", "gage_pilot")
                    for c, winner in zip(candidates[start:], pilot_winners):
                        check(same(c["point"], winner), f"{where}: pilot winner", "gage_pilot")
                elif spec["initial_population"] == "sobol":
                    for c in candidates:
                        check(all(lo <= x <= hi for x, lo, hi in zip(c["point"], low, high)), f"{where}: sobol point in box", "gage_sobol")
                if start and run is None:
                    check(candidates[0]["origin"]["kind"] == "package_start", f"{where}: package start first", "gage_initial")
            finite = [c for c in rank(candidates) if c["value"] is not None]
            elite_count = min(max(1, math.ceil(spec["elite_fraction"] * lam)), len(finite))
            elite = finite[:elite_count]
            pool = [c["id"] for c in elite]
            pool_points = [c["point"] for c in elite]
            selection = engineering.get("diversity_selection")
            remainder = finite[elite_count:]
            if selection and remainder:
                check([c["id"] for c in remainder] == step["remainder"], f"{where}: remainder", "gage_diversity")
                weights = diversity_log_weights(selection["rule"], remainder, unit)
                d = rel(step["diversity_log_weights"], weights)
                deviation("gage_diversity_weights", d)
                check(d < 1e-12, f"{where}: diversity log-weights deviate by {d:.2e}", "gage_diversity")
                taken = [False] * len(remainder)
                picks = []
                for u in step["diversity_uniforms"]:
                    i = pick(list(step["diversity_log_weights"]), taken, u)
                    taken[i] = True
                    picks.append(i)
                check(picks == step["diversity_picks"], f"{where}: diversity picks", "gage_diversity")
                check(len(set(picks)) == len(picks), f"{where}: drawn with replacement", "gage_diversity")
                check(len(picks) == min(selection["sample"], len(remainder)), f"{where}: sample size", "gage_diversity")
                pool += [remainder[i]["id"] for i in picks]
                pool_points += [remainder[i]["point"] for i in picks]
            if len(pool) > spec["max_parents"]:
                u = step["cull_uniforms"]
                order = sorted(range(len(pool)), key=lambda i: (u[i], i))
                keep = sorted(order[: spec["max_parents"]])
                pool = [pool[i] for i in keep]
                pool_points = [pool_points[i] for i in keep]
            check(pool == step["pool"], f"{where}: parent pool {pool} vs {step['pool']}", "gage_pool")
            distinct = sum(1 for i, p in enumerate(pool_points) if not any(same(q, p) for q in pool_points[:i]))
            check(step["refused"] == (distinct < 2), f"{where}: refusal with {distinct} distinct parents", "gage_refusal")
            best_ever = archive[0][0] if archive else None
            gen_best = finite[0]["value"] if finite else None
            # The injections into the next generation, in their order.
            expected_injections = []
            immigrants = engineering.get("random_immigrants")
            if immigrants:
                for u in step["immigrant_uniforms"]:
                    expected_injections.append(("immigrant", list(low + np.array(u) * width)))
                if immigrants["source"] == "sobol":
                    expected_injections += [("immigrant", None)] * immigrants["per_generation"]
            for label, (injection, point) in seeds.items():
                if g + 1 in injection["generations"] and run is None:
                    expected_injections += [("seed", point)] * injection["copies"]
            reinsertion = engineering.get("archive_reinsertion")
            if reinsertion:
                periodic = reinsertion["every_generations"] > 0 and (g + 1) % reinsertion["every_generations"] == 0
                regression = reinsertion["on_regression"] and best_ever is not None and (gen_best is None or gen_best > best_ever)
                check(step["reinsertion_triggers"] == {"periodic": periodic, "regression": regression},
                      f"{where}: reinsertion triggers", "gage_reinsertion")
                if periodic or regression:
                    if reinsertion["source"] == "best_ever":
                        points = [archive[0][2]] * reinsertion["copies"] if archive else []
                    else:
                        points = [a[2] for a in archive[: reinsertion["copies"]]]
                    expected_injections += [("archive_reinsertion", p) for p in points]
            centroids = engineering.get("centroid_injection")
            last_id = max(c["id"] for c in candidates)
            history, seen = [], set()
            for c in archive_rows:
                if c["id"] <= last_id and c["outcome"]["kind"] == "finite" and c.get("pilot") == run:
                    key = (c["restart"], c["generation"], tuple(c["point"]))
                    if key not in seen:
                        seen.add(key)
                        history.append(c)
            if centroids and history:
                f = np.array([c["outcome"]["value"] for c in history])
                x = np.array([c["point"] for c in history])
                lo_t, hi_t = centroids["temperature_range"]
                for u in step["centroid_uniforms"]:
                    T = math.exp(math.log(lo_t) + u * (math.log(hi_t) - math.log(lo_t)))
                    w = np.exp(-(f - f.min()) / T)
                    expected_injections.append(("centroid", list((w @ x) / w.sum()), T))
            nxt = step["next"]
            injected = [e for e in nxt if e["origin"]["kind"] != "offspring" and e["origin"]["kind"] != "initial"]
            check(len(injected) == len(expected_injections), f"{where}: {len(injected)} injections vs {len(expected_injections)}", "gage_injection")
            for got, want in zip(injected, expected_injections):
                check(got["origin"]["kind"] == want[0], f"{where}: injection kind {got['origin']['kind']} vs {want[0]}", "gage_injection")
                if want[1] is None:
                    check(all(lo <= v <= hi for v, lo, hi in zip(got["point"], low, high)), f"{where}: sobol immigrant in box", "gage_sobol")
                    continue
                d = rel(got["point"], want[1])
                deviation(f"gage_{want[0]}", d)
                check(d < 1e-12, f"{where}: {want[0]} point deviates by {d:.2e}", "gage_injection")
                if want[0] == "centroid":
                    check(abs(got["origin"]["temperature"] - want[2]) <= 1e-12 * want[2], f"{where}: centroid temperature", "gage_injection")
            check(len(nxt) == lam, f"{where}: next generation has {len(nxt)} of {lam}", "gage_size")
            if "breeding" not in step:
                # A fresh population: the reinitial uniforms.
                draws = step["reinitial_draws"]["uniforms"]
                fresh = [e for e in nxt if e["origin"]["kind"] == "initial"]
                for e, u in zip(fresh, draws):
                    check(same(e["point"], list(low + np.array(u) * width)), f"{where}: reinitial point", "gage_reinitial")
                continue
            parents = step["parents"]
            duplicates = sum(1 for i, p in enumerate(parents) if any(same(q, p) for q in parents[:i]))
            check(duplicates == step["duplicates"], f"{where}: duplicates", "gage_hypermutation")
            rate = p_m
            if engineering.get("hypermutation_on_duplicates") and duplicates > 0:
                rate = 1 - (1 - p_m) ** (1 + duplicates)
            rates = [rate] * n
            d = rel(step["rates"], rates)
            deviation("gage_rates", d)
            check(d < 1e-15, f"{where}: mutation rates {step['rates']} vs {rates}", "gage_hypermutation")
            # The prototype's stadj: variances over the run's distinct finite candidates after its
            # first generation, z-scored across coordinates; Prob = 1 - Phi(z) < 1/2 selects.
            spread_rule = engineering.get("spread_adaptive_mutation")
            if spread_rule and step["spent"] >= spread_rule["after_budget_fraction"] * step["total_budget"]:
                pts, seen_pts = [], set()
                for c in archive_rows:
                    if (c["id"] <= last_id and c["outcome"]["kind"] == "finite" and c.get("pilot") == run
                            and c["generation"] >= 1 and tuple(c["point"]) not in seen_pts):
                        seen_pts.add(tuple(c["point"]))
                        pts.append(np.array(c["point"]) / unit)
                if len(pts) >= 2 and n >= 2:
                    variances = np.var(np.array(pts), axis=0, ddof=1)
                    if np.std(variances, ddof=1) > 0:
                        z = (variances - variances.mean()) / np.std(variances, ddof=1)
                        probs = 0.5 * np.array([math.erfc(v / math.sqrt(2.0)) for v in z])
                        check(rel(step["spread_variances"], variances) < 1e-12, f"{where}: stadj variances", "gage_spread")
                        for j in range(n):
                            if probs[j] < 0.5:
                                boosted[j] = spread_rule["multiplier"] / probs[j]
            expected_boost = [1 - (1 - rate) ** boosted[j] if j in boosted else None for j in range(n)]
            got_boost = step.get("boost", [None] * n)
            check(all((a is None) == (b is None) and (a is None or abs(a - b) <= 1e-12) for a, b in zip(got_boost, expected_boost)),
                  f"{where}: stadj boost {got_boost} vs {expected_boost}", "gage_spread")
            offspring = [e for e in nxt if e["origin"]["kind"] == "offspring"]
            count = len(parents)
            for e, b in zip(offspring, step["breeding"]):
                u = b["parent_uniforms"]
                a = min(int(u[0] * count), count - 1)
                second = min(int(u[1] * (count - 1)), count - 2)
                if second >= a:
                    second += 1
                check(b["parents"] == [a, second], f"{where}: parents {b['parents']} vs {[a, second]}", "gage_breeding")
                # Crossover then mutation: BreedVects's fixed share (genes at or below the split
                # quantile of the child's uniforms), or an independent draw per gene.
                if fixed_fraction:
                    q = type7(b["crossover"], split)
                    first = [u <= q for u in b["crossover"]]
                else:
                    first = [u < split for u in b["crossover"]]
                child = [low[j] + b["reset"][j] * width[j] if b["mutation"][j] < rates[j]
                         else (parents[a][j] if first[j] else parents[second][j]) for j in range(n)]
                if b.get("boost"):
                    mutate, draw = b["boost"]
                    for j in range(n):
                        if expected_boost[j] is not None and mutate[j] < expected_boost[j]:
                            child[j] = low[j] + draw[j] * width[j]
                check(same(e["point"], child), f"{where}: child {e['point']} vs {child}", "gage_breeding")
            check(len(offspring) == lam - len(injected), f"{where}: offspring fill the generation", "gage_size")
        # The run's winner, for the main run's pilot initialization.
        if run is not None:
            rows = [c for c in archive_rows if c.get("pilot") == run and c["outcome"]["kind"] == "finite"]
            if rows:
                pilot_winners.append(min(rows, key=lambda c: (c["outcome"]["value"], c["id"]))["point"])
        archives[run] = archive


# --- eSS ----------------------------------------------------------------------------------------


def surface_value(name, x):
    """The analytic surfaces of `global_start_surfaces.rs`, computed independently."""
    if name == "himmelblau_half_failing" and x[0] > 1.0:
        return None
    if name.startswith("rotated_rastrigin_"):
        n = int(name.rsplit("_", 1)[1])
        y = np.asarray(x, dtype=float) - (0.7 - 0.25 * np.arange(n))
        c, s_ = math.cos(0.5), math.sin(0.5)
        for j in range(n - 1):
            a, b = y[j], y[j + 1]
            y[j], y[j + 1] = c * a - s_ * b, s_ * a + c * b
        return float(10.0 * n + np.sum(y * y - 10.0 * np.cos(2.0 * math.pi * y)))
    return (x[0] ** 2 + x[1] - 11.0) ** 2 + (x[0] + x[1] ** 2 - 7.0) ** 2


def verify_ess(case):
    """One eSS: the replay of its archive, with no exchange to stop at."""
    for _ in replay_ess(case["name"], case, case["request"]["algorithm"], case["archive"], case["steps"], None):
        raise AssertionError("a single search has no synchronization point")


def replay_ess(name, case, spec, archive, steps, worker):
    """Replays one eSS. `worker` is None, or a cooperative search's worker (issue #453): then the
    replay yields each time it has completed `worker["pause_at"]` iterations, with its reference
    set in `worker`, and goes on from what the exchange made of it."""
    b, proximity, stagnation = spec["refset_size"], spec["proximity"], spec["stagnation"]
    low = np.array([c["range"]["chart"][0] for c in case["request"]["coordinates"]], dtype=float)
    high = np.array([c["range"]["chart"][1] for c in case["request"]["coordinates"]], dtype=float)
    rows = sorted(archive, key=lambda r: r["id"])
    for row in rows:
        row["value"] = row["outcome"]["value"] if row["outcome"]["kind"] == "finite" else None
        expected = surface_value(case["surface"], row["point"])
        if check((expected is None) == (row["value"] is None), f"{name}: candidate {row['id']} fails where the surface does not, or the reverse", "ess_value"):
            if expected is not None:
                deviation("ess_value", rel(row["value"], expected))
                check(rel(row["value"], expected) <= 1e-12, f"{name}: candidate {row['id']}'s value", "ess_value")
        check(np.all(np.asarray(row["point"]) >= low) and np.all(np.asarray(row["point"]) <= high), f"{name}: candidate {row['id']} outside the box", "ess_box")
    generations = {}
    for row in rows:
        generations.setdefault(row["generation"], []).append(row)
    order = sorted(generations)
    steps = list(steps)
    combines = [s_ for s_ in steps if s_["phase"] == "combine"]
    if not check(combines, f"{name}: no combination recorded", "ess_progress"):
        return
    # Generation 0: the package start and the diverse points; the reference set is their best half
    # and members drawn from the rest (the draws are not recorded; the members are checked to be
    # finite points of generation 0, none of them a failed one).
    first = generations[order[0]]
    check(len(first) == spec["diverse_points"] + int(spec["include_package_start"]), f"{name}: generation 0's size", "ess_initial")
    finite0 = sorted((r for r in first if r["value"] is not None), key=lambda r: (r["value"], r["id"]))
    refset_initial = combines[0]["refset"]
    if order[1:] and all(r["origin"]["kind"] == "combination" for r in generations[order[1]]):
        initial_points = [m["point"] for m in refset_initial]
        for r in finite0[: b // 2]:
            check(r["point"] in initial_points, f"{name}: a best-half diverse point is not a member", "ess_initial")
        for m in refset_initial:
            check(any(m["point"] == r["point"] and m["value"] == r["value"] for r in finite0), f"{name}: a member is not a finite point of generation 0", "ess_initial")
    # Replay from the first combination's reference set.
    refset = [dict(point=list(m["point"]), value=m["value"], stuck=m["stuck"]) for m in refset_initial]
    position = order.index(generations[order[0]][0]["generation"])
    # The generation of the first combination.
    combine_generations = [g for g in order if generations[g][0]["origin"]["kind"] == "combination"]
    g_index = order.index(combine_generations[0])
    step_index = steps.index(combines[0])
    phase = "combine"
    walks, best, iteration = [None] * b, [None] * b, combines[0]["iteration"]
    replayed_iterations = 0

    def stable_sort(members):
        return sorted(members, key=lambda m: m["value"])  # Python's sort is stable

    def replacement(generation_rows, slots, label):
        check(len(generation_rows) == len(slots), f"{name}: {label} generation's size", "ess_replacement")
        for row, member in zip(generation_rows, slots):
            check(row["origin"]["kind"] == "replacement", f"{name}: a {label} candidate's origin", "ess_replacement")
            if row["value"] is not None:
                refset[member] = dict(refset[member], point=list(row["point"]), value=row["value"], stuck=0)
            else:
                refset[member]["stuck"] = 0

    while worker is not None or g_index < len(order):
        rows_g = generations[order[g_index]] if g_index < len(order) else []
        if phase == "prune" and worker is not None and iteration >= worker["pause_at"]:
            scored = [row for g in order[:g_index] for row in generations[g]]
            worker.update(
                refset=refset, iteration=iteration, evaluations=len(scored),
                best=min((row for row in scored if row["value"] is not None), key=lambda row: (row["value"], row["id"])),
                last_generation=order[g_index - 1], next_generation=order[g_index] if g_index < len(order) else None,
            )
            yield
            refset, b = worker["refset"], worker["refset_size"]
            phase = "fill"
            continue
        if phase == "fill":
            # A worker that took a larger reference set scores random points until it is full.
            missing = b - len(refset)
            if missing == 0:
                phase = "prune"
                continue
            if len(rows_g) < missing:
                break
            check(len(rows_g) == missing and all(row["origin"]["kind"] == "replacement" for row in rows_g), f"{name}: a fill generation's size", "coop_adapt")
            refset += [dict(point=list(row["point"]), value=row["value"], stuck=0) for row in rows_g if row["value"] is not None]
            COUNTS["coop_fill_generations"] = COUNTS.get("coop_fill_generations", 0) + 1
            g_index += 1
            continue
        if phase == "prune":
            refset[:] = stable_sort(refset)
            flagged = [j for j in range(1, b) if any(
                np.all(np.abs((np.asarray(refset[i]["point"]) - np.asarray(refset[j]["point"])) / (high - low)) <= proximity)
                for i in range(j))]
            phase = "combine"
            if flagged:
                if len(rows_g) < len(flagged):
                    break  # the budget cut this generation: it was never observed
                replacement(rows_g, flagged, "prune")
                COUNTS["ess_prune_generations"] = COUNTS.get("ess_prune_generations", 0) + 1
                g_index += 1
            continue
        if phase == "combine":
            refset[:] = stable_sort(refset)
            if len(rows_g) < b * (b - 1) or step_index >= len(steps):
                break
            record = steps[step_index]
            step_index += 1
            if not check(record["phase"] == "combine" and record["iteration"] == iteration, f"{name}: iteration {iteration}'s combination record", "ess_sequence"):
                break
            if not check(len(refset) == len(record["refset"]) == b, f"{name}: iteration {iteration}: the reference set's size", "ess_refset"):
                break
            for mine, theirs in zip(refset, record["refset"]):
                check(mine["point"] == theirs["point"] and mine["value"] == theirs["value"] and mine["stuck"] == theirs["stuck"],
                      f"{name}: iteration {iteration}: the replayed reference set differs from the recorded one", "ess_refset")
            values = [m["value"] for m in refset]
            check(all(values[k] <= values[k + 1] for k in range(b - 1)), f"{name}: iteration {iteration}'s reference set is not sorted", "ess_refset")
            best = [None] * b
            k = 0
            for i in range(b):
                for j in range(b):
                    if j == i:
                        continue
                    child = record["children"][k]
                    row = rows_g[k]
                    k += 1
                    check(child["i"] == i and child["j"] == j, f"{name}: the pair order", "ess_pairs")
                    xi, xj = np.asarray(refset[i]["point"]), np.asarray(refset[j]["point"])
                    alpha = 1.0 if i < j else -1.0
                    beta = (abs(j - i) - 1) / (b - 2)
                    d = (xj - xi) / 2.0
                    c1 = np.clip(xi - d * (1.0 + alpha * beta), low, high)
                    c2 = np.clip(xi + d * (1.0 - alpha * beta), low, high)
                    point = c1 + (c2 - c1) * np.asarray(child["u"])
                    deviation("ess_child", rel(point, child["point"]))
                    check(rel(point, child["point"]) <= 1e-14 and child["point"] == row["point"], f"{name}: iteration {iteration}: child ({i}, {j}) is not in its hyper-rectangle", "ess_child")
                    check(row["origin"]["kind"] == "combination", f"{name}: a child's origin", "ess_child")
                    if row["value"] is not None and (best[i] is None or row["value"] < best[i]["value"]):
                        best[i] = dict(point=list(row["point"]), value=row["value"])
            walks = [None] * b
            if spec["go_beyond"]:
                for i in range(b):
                    if best[i] is not None and best[i]["value"] < refset[i]["value"]:
                        walks[i] = dict(parent=list(refset[i]["point"]), child=list(best[i]["point"]), child_value=best[i]["value"], factor=1.0, improvement=1)
            phase = "go_beyond"
            g_index += 1
            continue
        if phase == "go_beyond":
            active = [i for i in range(b) if walks[i] is not None]
            if not active:
                phase = "update"
                continue
            if len(rows_g) < len(active):
                break
            for i, row in zip(active, rows_g):
                record = steps[step_index] if step_index < len(steps) else {"phase": "none"}
                step_index += 1
                walk = walks[i]
                if not check(record["phase"] == "go_beyond" and record["member"] == i, f"{name}: iteration {iteration}: walk order", "ess_walk"):
                    return
                check(record["parent"] == walk["parent"] and record["child"] == walk["child"] and record["factor"] == walk["factor"],
                      f"{name}: iteration {iteration}: member {i}'s walk state", "ess_walk")
                child, parent = np.asarray(walk["child"]), np.asarray(walk["parent"])
                lo = np.clip(child - (parent - child) * walk["factor"], low, high)
                hi = np.clip(child, low, high)
                point = lo + (hi - lo) * np.asarray(record["u"])
                deviation("ess_go_beyond", rel(point, record["point"]))
                check(rel(point, record["point"]) <= 1e-14 and record["point"] == row["point"], f"{name}: iteration {iteration}: member {i}'s go-beyond point", "ess_walk")
                check(row["origin"]["kind"] == "go_beyond", f"{name}: a go-beyond candidate's origin", "ess_walk")
                walk["improvement"] += 1
                if walk["improvement"] == 2:
                    walk["factor"] *= 2.0
                    walk["improvement"] = 0
                if row["value"] is not None and row["value"] < walk["child_value"]:
                    walk["parent"], walk["child"], walk["child_value"] = walk["child"], list(row["point"]), row["value"]
                    best[i] = dict(point=list(row["point"]), value=row["value"])
                    COUNTS["ess_walk_improvements"] = COUNTS.get("ess_walk_improvements", 0) + 1
                else:
                    walks[i] = None
            g_index += 1
            continue
        if phase == "update":
            stalled = []
            for i in range(b):
                if best[i] is not None and best[i]["value"] < refset[i]["value"]:
                    refset[i] = dict(refset[i], point=list(best[i]["point"]), value=best[i]["value"], stuck=0)
                else:
                    refset[i]["stuck"] += 1
                    if refset[i]["stuck"] > (worker["stagnation"] if refset[i].get("cooperative") else stagnation):
                        stalled.append(i)
            iteration += 1
            replayed_iterations += 1
            phase = "prune"
            if stalled:
                if len(rows_g) < len(stalled):
                    break
                replacement(rows_g, stalled, "stagnation")
                COUNTS["ess_stagnation_generations"] = COUNTS.get("ess_stagnation_generations", 0) + 1
                g_index += 1
            continue
    check(replayed_iterations >= 3, f"{name}: only {replayed_iterations} iterations replayed", "ess_progress")
    # Every observed generation was replayed: what is left is at most the one the budget cut.
    check(len(order) - g_index <= 1, f"{name}: {len(order) - g_index} generations not replayed", "ess_progress")
    COUNTS["ess_iterations"] = COUNTS.get("ess_iterations", 0) + replayed_iterations


def verify_cooperative_ess(case):
    """A cooperative search (issue #453): every worker's own replay, stopped at each
    synchronization point, and the exchange and adaptation rules re-derived there."""
    name, base = case["name"], case["request"]["algorithm"]
    cooperation = base["cooperation"]
    strategies = [dict(refset_size=base["refset_size"], diverse_points=base["diverse_points"], start=base["include_package_start"])]
    strategies += [dict(refset_size=w["refset_size"], diverse_points=w["diverse_points"], start=False) for w in cooperation["other_workers"]]
    count = len(strategies)
    rows = sorted(case["archive"], key=lambda r: r["id"])
    last = max(row["generation"] for row in rows)
    for g in range(last + 1):
        workers = [row["worker"] for row in rows if row["generation"] == g]
        check(workers and workers == sorted(workers), f"{name}: generation {g} is not in worker order", "coop_order")
    # The budget may have cut the last generation, which is then never observed.
    rows = [row for row in rows if row["generation"] < last]
    points = [{tuple(row["point"]) for row in rows if row["worker"] == w} for w in range(count)]
    for w in range(count):
        for v in range(w):
            check(not points[w] & points[v], f"{name}: workers {v} and {w} scored the same point", "coop_streams")
    every = cooperation["exchange_every"]
    states, replays = [], []
    for w, strategy in enumerate(strategies):
        spec = dict(base, refset_size=strategy["refset_size"], diverse_points=strategy["diverse_points"], include_package_start=strategy["start"])
        states.append(dict(pause_at=every, stagnation=cooperation["cooperative_stagnation"], refset_size=strategy["refset_size"],
                           accepted=0, last_accepted=0, evaluations_at_accept=0, received=0))
        replays.append(replay_ess(f"{name}: worker {w}", case, spec, [row for row in rows if row["worker"] == w],
                                  [step for step in case["steps"] if step["worker"] == w], states[w]))
    known, threshold, exchange = None, cooperation["threshold"], 0
    recorded = case["exchanges"]
    while True:
        # Every replay runs to its synchronization point or its archive's end.
        waiting = [next(replay, "ended") is None for replay in replays]
        if not all(waiting):
            for replay, waits in zip(replays, waiting):
                if waits:
                    # Its archive must end here: it waited for the workers that did not arrive.
                    state = states[replays.index(replay)]
                    check(state["next_generation"] is None, f"{name}: a waiting worker went on without an exchange", "coop_sync")
                    replay.close()
            break
        exchange += 1
        if not check(exchange <= len(recorded), f"{name}: exchange {exchange} was not recorded", "coop_exchange"):
            break
        record = recorded[exchange - 1]
        following = [s["next_generation"] for s in states if s["next_generation"] is not None]
        check(not following or max(s["last_generation"] for s in states) < min(following),
              f"{name}: exchange {exchange}: a worker went on before the last one arrived", "coop_sync")
        check(record["exchange"] == exchange and record["iteration"] == exchange * every and all(s["iteration"] == exchange * every for s in states),
              f"{name}: exchange {exchange} is not at its iteration", "coop_sync")
        check(record["threshold"] == threshold, f"{name}: exchange {exchange}'s threshold", "coop_exchange")
        # The offers, in worker order.
        spread, short = None, False
        check(len(record["offers"]) == count, f"{name}: exchange {exchange}'s offers", "coop_exchange")
        for w, (state, offer) in enumerate(zip(states, record["offers"])):
            value, point = state["best"]["value"], state["best"]["point"]
            if known is None or known - value > threshold:
                outcome, known, spread = "accepted", value, w
                state.update(accepted=state["accepted"] + 1, last_accepted=exchange, evaluations_at_accept=state["evaluations"], received=0)
            elif value < known:
                outcome, short = "below_threshold", True
            else:
                outcome = "no_improvement"
            check(offer == dict(worker=w, point=point, value=value, outcome=outcome), f"{name}: exchange {exchange}: worker {w}'s offer", "coop_exchange")
        if short and spread is None:
            threshold /= 2
            COUNTS["coop_threshold_halvings"] = COUNTS.get("coop_threshold_halvings", 0) + 1
        # Each worker without a lower point receives the solution in its one cooperative member.
        received_by = []
        for w, state in enumerate(states):
            if spread is None or w == spread or state["best"]["value"] <= known:
                continue
            refset = sorted(state["refset"], key=lambda m: m["value"])
            labelled = [k for k, member in enumerate(refset) if member.get("cooperative")]
            check(len(labelled) <= 1, f"{name}: worker {w} has {len(labelled)} cooperative members", "coop_exchange")
            refset[labelled[0] if labelled else -1] = dict(point=list(states[spread]["best"]["point"]), value=known, stuck=0, cooperative=True)
            state["refset"] = refset
            state["received"] += 1
            received_by.append(w)
        check(record["received_by"] == received_by, f"{name}: exchange {exchange}: who received", "coop_exchange")
        COUNTS["coop_received"] = COUNTS.get("coop_received", 0) + len(received_by)
        # The adaptation: from the highest score, ties to the lower index.
        limit, changes = cooperation.get("adapt_after_evaluations"), []
        if limit is not None:
            scores = [s["accepted"] * s["last_accepted"] for s in states]
            top = scores.index(max(scores))
            size = states[top]["refset_size"]
            for w, state in enumerate(states):
                if w == top or state["received"] == 0 or state["evaluations"] - state["evaluations_at_accept"] <= limit or state["refset_size"] == size:
                    continue
                state["refset"] = sorted(state["refset"], key=lambda m: m["value"])[:size]
                state.update(refset_size=size, evaluations_at_accept=state["evaluations"], received=0)
                changes.append({"worker": w, "from": top, "refset_size": size})
        check(record.get("reconfigured", []) == changes, f"{name}: exchange {exchange}: the adaptation", "coop_adapt")
        COUNTS["coop_reconfigured"] = COUNTS.get("coop_reconfigured", 0) + len(changes)
        for state in states:
            state["pause_at"] += every
    check(exchange == len(recorded), f"{name}: {len(recorded)} exchanges recorded, {exchange} replayed", "coop_exchange")
    COUNTS["coop_exchanges"] = COUNTS.get("coop_exchanges", 0) + exchange


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--steps", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    steps = json.loads(Path(args.steps).read_text())
    check(steps["mode"] == args.mode, f"the step records are of mode {steps['mode']}", "mode")
    cases = []
    for case in steps["cases"]:
        before = len(FAILURES)
        if "error" in case:
            FAILURES.append(f"{case['name']}: {case['error']}")
        elif case["request"]["algorithm"]["kind"] == "cma_es":
            verify_cma(case)
        elif case["request"]["algorithm"].get("cooperation"):
            verify_cooperative_ess(case)
        elif case["request"]["algorithm"]["kind"] == "ess":
            verify_ess(case)
        else:
            verify_gage(case)
        # The archive: every candidate's value or failure, never a sentinel.
        for row in case.get("archive", []):
            if row["outcome"]["kind"] == "finite":
                check(math.isfinite(row["outcome"]["value"]), f"{case['name']}: a finite candidate's value is not finite", "archive")
        cases.append({
            "name": case["name"],
            "steps": len(case.get("steps", [])),
            "candidates": len(case.get("archive", [])),
            "stop": case.get("stop"),
            "failures": len(FAILURES) - before,
        })
    report = {
        "mode": args.mode,
        "passed": not FAILURES,
        "cases": cases,
        "checks": dict(sorted(COUNTS.items())),
        "largest_deviation": {k: v for k, v in sorted(DEVIATION.items())},
        "failures": FAILURES[:50],
        "not_rederived": [
            "the keyed ChaCha streams (the oracle reads the recorded draws)",
            "the scrambled Sobol' points (checked to lie in the box)",
        ],
    }
    stamp(report, root)
    output = report_path(root / "validation/global_start/reports", "oracle", args.mode)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"global start oracle: {sum(COUNTS.values())} checks, {len(FAILURES)} failed")
    for failure in FAILURES[:20]:
        print(f"  {failure}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
