"""Convergence of the geodesic distances with respect to the discretisation (validation).

For subset 0 of the evaluation split and each Riemannian metric, compares
  * graph distances: grid resolution 128 vs 256, edge sub-segments n_sub 2 vs 8,
  * optimised geodesics on random pairs: 20 vs 40 curve points, energy sub-points 4 vs 16,
and checks whether the Riemannian k-means partition changes. Writes
results/discretisation_check.json in the run directory.

Usage: python scripts/check_discretisation.py --config configs/mednist/C.yaml \
           [n_pairs=40] ["check_metrics=[pullback,rbf]"] [fine_points=40] [fine_upsample=16]
The fine geodesics dominate the cost (about 10 min per metric on 2 CPU cores with the defaults).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from lso.experiments.common import (cluster_once, embeddings, load_models, manifolds_for, setup,  # noqa: E402
                                    solve_geodesics)
from lso.geometry import build_graph  # noqa: E402
from lso.utils import Timer, parse_cli, save_json  # noqa: E402


def rel(a, b):
    r = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
    return {"median": float(np.median(r)), "p90": float(np.percentile(r, 90)), "max": float(r.max())}


def main():
    cfg = parse_cli("Discretisation check")
    n_pairs = int(cfg.get("n_pairs", 40))
    fine_points, fine_up = int(cfg.get("fine_points", 40)), int(cfg.get("fine_upsample", 16))
    names = list(cfg.get("check_metrics", ["pullback", "vae_mlp", "rbf"]))
    ctx = setup(cfg, "check_discretisation")
    vae, variances = load_models(ctx)
    Z = embeddings(ctx, vae)
    split = cfg.clustering.eval_split
    y = ctx.data.split(split)[1]
    idx = ctx.data.subsets(split, cfg.clustering.n_subsets, cfg.clustering.per_class, seed=cfg.data.split_seed)[0]
    Zs, ys = Z[split][idx], y[idx]
    Z_ref = np.concatenate([Z["train"], Z["val"], Z["test"]])
    mans = manifolds_for(ctx, vae, variances, names)
    iu = np.triu_indices(len(Zs), 1)
    rng = np.random.default_rng(0)
    pi, pj = rng.integers(len(Zs), size=n_pairs), rng.integers(len(Zs), size=n_pairs)
    keep = pi != pj
    pi, pj = pi[keep], pj[keep]
    out = {}
    for name, man in mans.items():
        res = {}
        D, labels = {}, {}
        for key, (r, s) in {"res128_sub2": (128, 2), "res256_sub2": (256, 2), "res128_sub8": (128, 8)}.items():
            gcfg = OmegaConf.merge(cfg.geometry.graph, {"resolution": r, "n_sub": s})
            with Timer() as t:
                g = build_graph(man, Z_ref, gcfg, ctx.device)
                lab, Dm, _ = cluster_once(name, Zs, len(np.unique(ys)), cfg.clustering, int(cfg.seed), g)
            D[key], labels[key] = Dm, lab
            res[f"time_{key}_s"] = t.elapsed
        for key in ("res256_sub2", "res128_sub8"):
            res[f"graph_{key}_vs_res128_sub2"] = {
                **rel(D["res128_sub2"][iu], D[key][iu]),
                "spearman": float(spearmanr(D["res128_sub2"][iu], D[key][iu]).correlation),
                "ari_between_partitions": float(adjusted_rand_score(labels["res128_sub2"], labels[key]))}
        # optimised geodesics with a coarse and a fine discretisation of the curve
        g = build_graph(man, Z_ref, cfg.geometry.graph, ctx.device)
        lengths = {}
        fine = f"pts{fine_points}_up{fine_up}"
        for key, (n_points, up) in {"pts20_up4": (20, 4), fine: (fine_points, fine_up)}.items():
            gc = OmegaConf.merge(cfg.geometry.geodesic, {"n_points": n_points, "upsample": up, "eval_upsample": 16})
            init, _ = g.initial_curves(Zs[pi], Zs[pj], n_points)
            r = solve_geodesics(man, init, gc, ctx.device)
            lengths[key] = r.lengths.cpu().numpy()
            res[f"converged_{key}"] = float(r.converged.float().mean())
        res["fine_geodesic_setting"] = fine
        res["geodesic_fine_vs_pts20_up4"] = rel(lengths["pts20_up4"], lengths[fine])
        res["graph_vs_fine_geodesic"] = rel(D["res128_sub2"][pi, pj], lengths[fine])
        out[name] = res
        ctx.logger.info(f"[discretisation] {name}: graph 256 vs 128 median rel. diff "
                        f"{res['graph_res256_sub2_vs_res128_sub2']['median']:.4f}, n_sub 8 vs 2 "
                        f"{res['graph_res128_sub8_vs_res128_sub2']['median']:.4f}, partitions ARI "
                        f"{res['graph_res256_sub2_vs_res128_sub2']['ari_between_partitions']:.3f} / "
                        f"{res['graph_res128_sub8_vs_res128_sub2']['ari_between_partitions']:.3f}, "
                        f"fine vs coarse geodesics {res['geodesic_fine_vs_pts20_up4']['median']:.4f}, "
                        f"graph vs fine geodesics {res['graph_vs_fine_geodesic']['median']:.4f}")
    save_json(out, ctx.res("discretisation_check.json"))


if __name__ == "__main__":
    main()
