"""M6 - Stability of the latent geometries under retraining.

Tests the claim of Syrota, Moreno-Munoz & Hauberg (2024, "Decoder ensembling for learned latent
geometries", GRaM workshop, PMLR 251): geodesic distances computed with an ensemble of decoders are
more stable under retraining than those of the RBF variance of Arvanitidis et al. (2018).

Their protocol: the VAEs are retrained with 30 seeds; geodesic distances between 100 fixed pairs of
test images are computed for every seed; per pair, CV = std / mean over the seeds; one-sided paired
Student's t-test over the pairs.

Here the pairs are fixed by ``stability_pairs`` (``stability.n_pairs``, half intra-class, half
inter-class, identical for every seed and for configurations that share the splits); M2 saves for
every seed the graph geodesic distance of every pair under every metric
(``results/m2_pair_distances.npz``). This script reads every seed found for one or several
configurations (e.g. A and A_ens) and reports, per geometry ("config:metric" when several
configurations are given):

* CV per pair (std with ddof = 1 / mean), raw and after dividing the distances of each seed by
  their median over the pairs (removes a global change of scale);
* the Spearman correlation of the pair distances between seeds, the ARI between the k-means
  partitions that different seeds give on the same subsets, per-seed diagnostics;
* paired tests over the pairs (Student's t in both directions, as in the paper, and Wilcoxon) and
  a seed bootstrap of the difference of the mean CVs. All per-pair CVs are computed from the same
  models, so the tests over pairs ignore the main source of randomness (the seeds); the bootstrap
  resamples the seeds instead (jointly for two metrics of the same models);
* planned comparisons (``PLANNED``) with Holm-adjusted p-values;
* for ensembles, the length estimator of the public code of Syrota et al. (an independent decoder at
  each of 256 / 4096 points, see ``common.ensemble_mc_lengths``): ratio to the length under G and
  growth with the number of points.

Outputs (``<runs>/<dataset>/<first config>/stability_d<d>/`` unless ``--out``)
-------
m6_per_pair.csv        per pair and geometry: pair type, mean distance, CV raw / normalised
m6_summary.csv         per geometry: seeds, CV (mean, median, intra, inter), Spearman, partition ARI
m6_per_seed.csv        per geometry and seed: median distance, mean Spearman with the other seeds, mean
                       CV without this seed (spots a seed that drives the CVs)
m6_tests.csv           every pair of geometries: t-tests, Wilcoxon, seed bootstrap
m6_planned.csv         planned comparisons, Holm-adjusted
m6_ensemble_diagnostics.csv  ensembles: length under G / under the mean decoder (what the
                       disagreement of the decoders adds), code estimator / length under G, and its growth
                       with the number of points
m6_info.json           configurations, seeds, number of pairs
figures: m6_cv_boxes, m6_cv_boxes_normalised, m6_cv_scatter_*
"""
from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_rel, wilcoxon
from sklearn.metrics import adjusted_rand_score

from ..utils import experiment_dir, get_logger, load_config, load_json, save_json
from ..viz import plots

SKIP = ("euclidean_graph",)   # control of the discretisation (M2), not a geometry

# (a, b, question): H1 "b is more stable than a" (lower CV). Roles: std = configuration with a single
# decoder, ens = configuration with an ensemble of decoders (the same one if only one is given).
PLANNED = [
    (("std", "rbf"), ("ens", "ensemble"), "claim of Syrota et al.: RBF (standard VAE) vs ensemble"),
    (("ens", "rbf"), ("ens", "ensemble"), "same ensemble VAEs: RBF vs ensemble metric (metric only)"),
    (("std", "pullback"), ("ens", "ensemble"), "pullback (standard VAE) vs ensemble"),
    (("ens", "pullback"), ("ens", "ensemble"), "same VAEs: mean decoder vs ensemble (disagreement term)"),
    (("std", "rbf"), ("std", "pullback"), "standard VAE: RBF vs pullback (effect of the RBF variance)"),
    (("std", "euclidean"), ("std", "pullback"), "standard VAE: latent Euclidean vs pullback"),
    (("std", "rbf"), ("ens", "ensemble_mc4096"), "claim with the length estimator of the public code"),
]


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------


def load_seed_results(config_paths: Sequence[str], overrides: Optional[Sequence[str]] = None):
    """Returns ({key: {"D": (S, P), "labels": (S, n_subsets, n) or None, "seeds", "config", "metric"}},
    pairs (P, 2), same_class (P,), configuration names). Raises if the pairs (or the images behind
    them, or the clustering subsets) differ between runs."""
    out: Dict[str, dict] = {}
    ref = {}
    multi = len(config_paths) > 1
    configs = []
    for path in config_paths:
        cfg = load_config(path, overrides)
        configs.append(cfg.name)
        files = sorted(experiment_dir(cfg).glob(f"d{cfg.model.latent_dim}_seed*/results/m2_pair_distances.npz"),
                       key=lambda f: int(f.parent.parent.name.split("seed")[-1]))
        for f in files:
            seed = int(f.parent.parent.name.split("seed")[-1])
            z = np.load(f)
            for name in ("pairs", "same_class", "image_ids", "subsets"):
                if name not in z.files:
                    continue
                if name not in ref:
                    ref[name] = z[name]
                elif not np.array_equal(ref[name], z[name]):
                    raise ValueError(f"{f}: '{name}' differs from the other runs (different splits or pair_seed); "
                                     "only configurations that share their splits can be compared")
            for k in z.files:
                if not k.startswith("dist_") or k[5:] in SKIP:
                    continue
                m = k[5:]
                key = f"{cfg.name}:{m}" if multi else m
                e = out.setdefault(key, {"D": [], "labels": [], "seeds": [], "config": cfg.name, "metric": m})
                e["D"].append(z[k])
                e["labels"].append(z[f"labels_{m}"] if f"labels_{m}" in z.files else None)
                e["seeds"].append(seed)
    for e in out.values():
        e["D"] = np.stack(e["D"]).astype(np.float64)
        e["labels"] = None if any(x is None for x in e["labels"]) else np.stack(e["labels"])
    return out, ref.get("pairs"), ref.get("same_class"), configs


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------


def coefficient_of_variation(D: np.ndarray, normalise: bool = False) -> np.ndarray:
    """D (S, P) distances of P pairs for S seeds -> CV per pair (P,), std with ddof = 1. With
    ``normalise`` the distances of each seed are first divided by their median over the pairs."""
    D = np.asarray(D, dtype=np.float64)
    if normalise:
        D = D / np.median(D, axis=1, keepdims=True)
    return D.std(axis=0, ddof=1) / np.maximum(D.mean(axis=0), 1e-12)


def spearman_matrix(D: np.ndarray) -> np.ndarray:
    """(S, S) Spearman correlations between the rows of D (S, P)."""
    R = rankdata(D, axis=1)
    return np.corrcoef(R)


def seed_bootstrap(Da: np.ndarray, Db: np.ndarray, paired: bool, normalise: bool = False, n_boot: int = 2000,
                   seed: int = 0) -> np.ndarray:
    """Bootstrap over the seeds of mean CV(b) - mean CV(a). ``paired``: a and b are two metrics of the
    same models (the same seeds are drawn for both); otherwise the seeds are drawn independently."""
    rng = np.random.default_rng(seed)
    Sa, Sb = len(Da), len(Db)
    diffs = np.empty(n_boot)
    for r in range(n_boot):
        ia = rng.integers(Sa, size=Sa)
        ib = ia if paired else rng.integers(Sb, size=Sb)
        diffs[r] = (coefficient_of_variation(Db[ib], normalise).mean()
                    - coefficient_of_variation(Da[ia], normalise).mean())
    return diffs


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaN entries are left out and stay NaN)."""
    p = np.asarray(p, dtype=np.float64)
    adj = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    running, m = 0.0, len(ok)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def compare(ka: str, kb: str, res: dict, cv: dict, n_boot: int) -> dict:
    """Paired comparison of the per-pair CVs of geometries a and b (H1: b more stable than a)."""
    row = {"a": ka, "b": kb}
    paired_seeds = res[ka]["config"] == res[kb]["config"] and res[ka]["seeds"] == res[kb]["seeds"]
    for kind, idx, norm in (("raw", 0, False), ("normalised", 1, True)):
        x, y = cv[ka][idx], cv[kb][idx]
        t = ttest_rel(y, x)
        boot = seed_bootstrap(res[ka]["D"], res[kb]["D"], paired_seeds, norm, n_boot)
        row.update({
            f"{kind}_mean_cv_a": float(x.mean()), f"{kind}_mean_cv_b": float(y.mean()),
            f"{kind}_mean_diff_b_minus_a": float((y - x).mean()),
            f"{kind}_fraction_pairs_b_lower": float((y < x).mean()),
            f"{kind}_t": float(t.statistic), f"{kind}_p_two_sided": float(t.pvalue),
            f"{kind}_p_b_more_stable": float(ttest_rel(y, x, alternative="less").pvalue),
            f"{kind}_p_b_less_stable": float(ttest_rel(y, x, alternative="greater").pvalue),
            f"{kind}_wilcoxon_p": float(wilcoxon(y, x).pvalue) if np.any(x != y) else float("nan"),
            f"{kind}_boot_ci_low": float(np.percentile(boot, 2.5)),
            f"{kind}_boot_ci_high": float(np.percentile(boot, 97.5)),
            f"{kind}_boot_fraction_b_not_lower": float(np.mean(boot >= 0)),
        })
    row["seeds_paired"] = bool(paired_seeds)
    return row


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------


def run_m6(config_paths: Sequence[str], overrides: Optional[Sequence[str]] = None, out_dir: Optional[Path] = None,
           n_boot: int = 2000) -> pd.DataFrame:
    first = load_config(config_paths[0], overrides)
    out_dir = Path(out_dir) if out_dir else experiment_dir(first) / f"stability_d{first.model.latent_dim}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("lso.m6", out_dir / "m6_stability.log")
    res, pairs, same, configs = load_seed_results(config_paths, overrides)
    if not res:
        raise SystemExit("no results/m2_pair_distances.npz found: run M2 (m2_m3_clustering.py) for several seeds first")
    same = same.astype(bool)
    keys = sorted(res, key=lambda k: (configs.index(res[k]["config"]), res[k]["metric"]))
    few = [k for k in keys if len(res[k]["seeds"]) < 2]
    if few:
        logger.info(f"[M6] skipped (fewer than 2 seeds): {few}")
    keys = [k for k in keys if k not in few]
    if not keys:
        raise SystemExit("M6 needs at least 2 seeds per geometry")
    n_seeds = {k: len(res[k]["seeds"]) for k in keys}
    logger.info(f"[M6] {len(pairs)} fixed pairs ({int(same.sum())} intra-class); seeds per geometry: {n_seeds}")
    if min(n_seeds.values()) < 3:
        logger.info("[M6] WARNING: fewer than 3 seeds for some geometry: the CVs are not meaningful")

    # ---------------- per geometry
    per_pair, summary, per_seed, cv = [], [], [], {}
    for k in keys:
        D = res[k]["D"]
        S = len(D)
        cv_raw, cv_norm = coefficient_of_variation(D), coefficient_of_variation(D, normalise=True)
        cv[k] = (cv_raw, cv_norm)
        for p in range(len(pairs)):
            per_pair.append({"geometry": k, "config": res[k]["config"], "metric": res[k]["metric"], "pair": p,
                             "i": int(pairs[p, 0]), "j": int(pairs[p, 1]), "pair_type": "intra" if same[p] else "inter",
                             "mean_distance": float(D[:, p].mean()), "cv_raw": float(cv_raw[p]),
                             "cv_normalised": float(cv_norm[p])})
        R = spearman_matrix(D)
        off = R[~np.eye(S, dtype=bool)]
        ari = float("nan")
        if res[k]["labels"] is not None:
            L = res[k]["labels"]
            ari = float(np.mean([adjusted_rand_score(L[a, s], L[b, s]) for a, b in combinations(range(S), 2)
                                 for s in range(L.shape[1])]))
        summary.append({"geometry": k, "config": res[k]["config"], "metric": res[k]["metric"], "n_seeds": S,
                        "cv_raw_mean": float(cv_raw.mean()), "cv_raw_median": float(np.median(cv_raw)),
                        "cv_raw_median_intra": float(np.median(cv_raw[same])),
                        "cv_raw_median_inter": float(np.median(cv_raw[~same])),
                        "cv_normalised_mean": float(cv_norm.mean()), "cv_normalised_median": float(np.median(cv_norm)),
                        "spearman_between_seeds": float(off.mean()), "partition_ari_between_seeds": ari,
                        "median_distance": float(np.median(D))})
        for s in range(S):
            others = np.delete(np.arange(S), s)
            per_seed.append({"geometry": k, "seed": res[k]["seeds"][s], "median_distance": float(np.median(D[s])),
                             "mean_spearman_with_others": float(R[s, others].mean()),
                             "mean_cv_raw_without_seed": float(coefficient_of_variation(D[others]).mean())
                             if S > 2 else float("nan")})
        r = summary[-1]
        logger.info(f"[M6] {k:24s} seeds={S:2d} | CV mean {r['cv_raw_mean']:.3f} median {r['cv_raw_median']:.3f} "
                    f"(intra {r['cv_raw_median_intra']:.3f}, inter {r['cv_raw_median_inter']:.3f}) | normalised "
                    f"{r['cv_normalised_mean']:.3f} | Spearman {r['spearman_between_seeds']:.3f} | ARI {ari:.3f}")
    per_pair = pd.DataFrame(per_pair)
    per_pair.to_csv(out_dir / "m6_per_pair.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(out_dir / "m6_summary.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out_dir / "m6_per_seed.csv", index=False)

    # ---------------- every pair of geometries
    tests = [compare(a, b, res, cv, n_boot) for a, b in combinations(keys, 2)]
    pd.DataFrame(tests).to_csv(out_dir / "m6_tests.csv", index=False)

    # ---------------- planned comparisons
    has_ens = {c: any(res[k]["metric"] == "ensemble" for k in keys if res[k]["config"] == c) for c in configs}
    ens = next((c for c in configs if has_ens[c]), None)
    std = next((c for c in configs if not has_ens[c]), ens)
    role = {"std": std, "ens": ens}
    key_of = (lambda c, m: f"{c}:{m}") if len(config_paths) > 1 else (lambda c, m: m)
    planned, seen = [], set()
    for (ra, ma), (rb, mb), question in PLANNED:
        if role[ra] is None or role[rb] is None:
            continue
        ka, kb = key_of(role[ra], ma), key_of(role[rb], mb)
        if ka not in res or kb not in res or (ka, kb) in seen:
            continue
        seen.add((ka, kb))
        planned.append({"question": question, **compare(ka, kb, res, cv, n_boot)})
    if planned:
        pl = pd.DataFrame(planned)
        for kind in ("raw", "normalised"):
            pl[f"{kind}_p_two_sided_holm"] = holm(pl[f"{kind}_p_two_sided"].values)
        pl.to_csv(out_dir / "m6_planned.csv", index=False)
        for _, r in pl.iterrows():
            logger.info(f"[M6] {r.question}: mean CV {r.raw_mean_cv_a:.3f} ({r.a}) -> {r.raw_mean_cv_b:.3f} ({r.b}), "
                        f"pairs lower {100 * r.raw_fraction_pairs_b_lower:.0f}%, t = {r.raw_t:.2f}, "
                        f"p(b more stable) = {r.raw_p_b_more_stable:.2g}, Holm two-sided = {r.raw_p_two_sided_holm:.2g}, "
                        f"seed bootstrap 95% CI of the difference [{r.raw_boot_ci_low:.3f}, {r.raw_boot_ci_high:.3f}]")

    # ---------------- ensembles: what the disagreement of the decoders adds, and the code estimator
    diag = []

    def ratio_row(c, quantity, num, den):
        r = res[num]["D"] / res[den]["D"]
        diag.append({"config": c, "quantity": quantity, "median": float(np.median(r)),
                     "p10": float(np.percentile(r, 10)), "p90": float(np.percentile(r, 90)),
                     "mean_cv_numerator": float(cv[num][0].mean()), "mean_cv_denominator": float(cv[den][0].mean())})
        return diag[-1]["median"]

    for c in configs:
        kg, kp = key_of(c, "ensemble"), key_of(c, "pullback")
        if kg not in res:
            continue
        msg = []
        if kp in res:
            msg.append(f"length under G = {ratio_row(c, 'length under G / length under the mean decoder', kg, kp):.3f}"
                       " x the length under the mean decoder")
        mc = sorted((int(m.group(1)), k) for k in keys if res[k]["config"] == c
                    for m in [re.fullmatch(r"ensemble_mc(\d+)", res[k]["metric"])] if m)
        for n, k in mc:
            r = ratio_row(c, f"code estimator, {n} points / length under G", k, kg)
            msg.append(f"code estimator with {n} points = {r:.2f} x the length under G")
        if len(mc) > 1:
            (n1, k1), (n2, k2) = mc[0], mc[-1]
            g = ratio_row(c, f"code estimator, {n2} points / {n1} points", k2, k1)
            msg.append(f"{n2} vs {n1} points: x{g:.2f} (x1 for a length, x{n2 / n1:.0f} if only the disagreement counted)")
        logger.info(f"[M6] {c}: " + "; ".join(msg))
    if diag:
        pd.DataFrame(diag).to_csv(out_dir / "m6_ensemble_diagnostics.csv", index=False)
    # ---------------- are the models comparable? reconstruction error of every configuration
    quality = {}
    for path in config_paths:
        cfg = load_config(path, overrides)
        mse = [load_json(f).get("test_mse_deterministic") for f in
               sorted(experiment_dir(cfg).glob(f"d{cfg.model.latent_dim}_seed*/results/vae_eval.json"))]
        mse = [m for m in mse if m is not None]
        if mse:
            quality[cfg.name] = {"n": len(mse), "test_mse_mean": float(np.mean(mse)), "test_mse_std": float(np.std(mse))}
            logger.info(f"[M6] {cfg.name}: test MSE of the decoder (ensemble: of the mean decoder) "
                        f"{np.mean(mse):.5f} +- {np.std(mse):.5f} over {len(mse)} seeds")
    save_json({"configs": list(config_paths), "n_pairs": int(len(pairs)), "n_intra": int(same.sum()),
               "seeds": {k: res[k]["seeds"] for k in keys}, "n_boot": n_boot, "reconstruction": quality},
              out_dir / "m6_info.json")

    # ---------------- figures
    main = [k for k in keys if not res[k]["metric"].startswith("ensemble_mc")]
    plots.plot_cv_boxes(per_pair, "cv_raw", out_dir / "m6_cv_boxes", main)
    plots.plot_cv_boxes(per_pair, "cv_normalised", out_dir / "m6_cv_boxes_normalised", main,
                        ylabel="CV over seeds (distances / median of the seed)")
    for r in planned[:2]:
        name = re.sub(r"[^A-Za-z0-9]+", "_", f"{r['a']}_vs_{r['b']}")
        plots.plot_cv_scatter(cv[r["a"]][0], cv[r["b"]][0], same, plots.geometry_label(r["a"]),
                              plots.geometry_label(r["b"]), out_dir / f"m6_cv_scatter_{name}")
    return summ
