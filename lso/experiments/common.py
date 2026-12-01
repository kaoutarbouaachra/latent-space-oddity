"""Shared plumbing of the experiment drivers: run directories, checkpoints, embeddings, graphs."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics.cluster import contingency_matrix

from ..clustering import euclidean_kmeans, graph_kmeans, kmedoids
from ..data import DataBundle, build_data
from ..evaluation import clustering_scores, separation_stats
from ..geometry import GeodesicGraph, LatentManifold, build_graph, build_manifolds, resample_polyline
from ..models import VAE, build_vae, variance_from_state, variance_state
from ..training import encode
from ..utils import Timer, atomic_path, experiment_dir, get_device, get_logger, run_dir, seed_everything, to_dict

RIEMANNIAN = ("pullback", "vae_mlp", "rbf")
SCORES = ["f_measure", "pairwise_f", "ari", "nmi", "accuracy"]


@dataclass
class Context:
    cfg: DictConfig
    exp_dir: Path
    run_dir: Path
    device: torch.device
    logger: object
    data: DataBundle

    def ckpt(self, name: str) -> Path:
        return self.run_dir / "checkpoints" / f"{name}.pt"

    def fig(self, name: str) -> Path:
        return self.run_dir / "figures" / name

    def res(self, name: str) -> Path:
        p = self.run_dir / "results" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def setup(cfg: DictConfig, script: str) -> Context:
    seed_everything(int(cfg.seed))
    exp, run = experiment_dir(cfg), run_dir(cfg)
    run.mkdir(parents=True, exist_ok=True)
    logger = get_logger("lso", run / "logs" / f"{script}.log")
    OmegaConf.save(cfg, run / f"config_{script}.yaml")
    device = get_device(cfg.device)
    logger.info(f"[{script}] run dir: {run} | device: {device}")
    data = build_data(cfg, exp)
    logger.info(f"data: classes={data.class_names} train={len(data.y_train)} val={len(data.y_val)} "
                f"test={len(data.y_test)} D={data.D}")
    return Context(cfg, exp, run, device, logger, data)


# --------------------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------------------


def save_vae(ctx: Context, vae: VAE) -> None:
    p = ctx.ckpt("vae")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = atomic_path(p)
    torch.save({"state_dict": vae.state_dict(), "model_cfg": to_dict(ctx.cfg.model),
                "vae_cfg": to_dict(ctx.cfg.vae), "image_shape": list(ctx.data.image_shape)}, tmp)
    os.replace(tmp, p)


def load_vae(ctx: Context) -> VAE:
    ck = torch.load(ctx.ckpt("vae"), map_location="cpu", weights_only=False)
    vae = build_vae(OmegaConf.create(ck["model_cfg"]), OmegaConf.create(ck["vae_cfg"]), tuple(ck["image_shape"]))
    vae.load_state_dict(ck["state_dict"])
    vae.to(ctx.device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def save_variance(ctx: Context, net, name: str) -> None:
    p = ctx.ckpt(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = atomic_path(p)
    torch.save(variance_state(net), tmp)
    os.replace(tmp, p)


def load_variance(ctx: Context, name: str):
    net = variance_from_state(torch.load(ctx.ckpt(name), map_location="cpu", weights_only=False),
                              ctx.cfg.variance.mlp.get("activation", "tanh"))
    net.to(ctx.device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def load_models(ctx: Context):
    vae = load_vae(ctx)
    variances = {"mlp": load_variance(ctx, "variance_mlp"), "rbf": load_variance(ctx, "variance_rbf")}
    return vae, variances


def manifolds_for(ctx: Context, vae, variances, names: Optional[Sequence[str]] = None) -> Dict[str, LatentManifold]:
    return build_manifolds(vae, variances, int(ctx.cfg.model.latent_dim), float(ctx.cfg.geometry.eps), names)


# --------------------------------------------------------------------------------------
# embeddings and graphs
# --------------------------------------------------------------------------------------


def embeddings(ctx: Context, vae) -> Dict[str, np.ndarray]:
    return {s: encode(vae, ctx.data.split(s)[0], ctx.device).numpy() for s in ("train", "val", "test")}


def build_graphs(ctx: Context, manifolds: Dict[str, LatentManifold], Z_ref: np.ndarray,
                 names: Sequence[str]) -> Dict[str, GeodesicGraph]:
    graphs = {}
    for n in names:
        with Timer() as t:
            graphs[n] = build_graph(manifolds[n], Z_ref, ctx.cfg.geometry.graph, ctx.device)
        graphs[n].build_time = t.elapsed
        ctx.logger.info(f"graph[{n}]: {graphs[n].kind}, {len(graphs[n].nodes)} nodes, "
                        f"{len(graphs[n].edges)} edges, built in {t.elapsed:.1f}s")
    return graphs


# --------------------------------------------------------------------------------------
# clustering of one subset under one metric (shared by M2/M3 and M5)
# --------------------------------------------------------------------------------------


def cluster_once(name: str, Z: np.ndarray, K: int, ccfg, seed: int, graph: Optional[GeodesicGraph] = None):
    """Returns (labels, distance matrix, info). ``graph=None`` means exact Euclidean geometry."""
    with Timer() as t:
        if graph is None:
            D = cdist(Z, Z)
            if ccfg.algorithm == "kmeans":
                res = euclidean_kmeans(Z, K, ccfg.n_init, seed)
                algo = "kmeans"
            else:
                res = kmedoids(D, K, ccfg.n_init, ccfg.max_iter, seed)
                algo = "kmedoids"
        else:
            D, D_pn = graph.point_distances(Z, return_node_distances=True)
            if ccfg.algorithm == "kmeans" and graph.kind == "grid":
                res = graph_kmeans(D_pn, D, graph.nearest_node(Z), graph.nodes, K, ccfg.n_init, ccfg.max_iter, seed)
                algo = "riemannian_kmeans_grid"
            else:
                res = kmedoids(D, K, ccfg.n_init, ccfg.max_iter, seed)
                algo = "kmedoids"
    return res.labels, D, {"algorithm": algo, "time_s": t.elapsed, "inertia": res.inertia, "n_iter": res.n_iter}


def evaluate_subsets(metric_names: Sequence[str], graphs: Dict[str, Optional[GeodesicGraph]], Z: np.ndarray,
                     y: np.ndarray, subsets: List[np.ndarray], ccfg, seed: int, keep_first: bool = True,
                     labels_out: Optional[dict] = None):
    """Cluster every subset under every metric. Returns (rows, details of subset 0); the labels of
    every subset are stored in ``labels_out[metric][subset]`` when a dict is given."""
    K = len(np.unique(y))
    rows, first = [], {}
    for s, idx in enumerate(subsets):
        Zs, ys = Z[idx], y[idx]
        for m in metric_names:
            labels, D, info = cluster_once(m, Zs, K, ccfg, seed + s, graphs.get(m))
            scores = clustering_scores(ys, labels)
            sep = separation_stats(D, ys)
            rows.append({"subset": s, "metric": m, **info, **scores, **sep,
                         "contingency": contingency_matrix(ys, labels).tolist()})
            if s == 0 and keep_first:
                first[m] = {"labels": labels, "D": D, "scores": scores}
            if labels_out is not None:
                labels_out.setdefault(m, {})[s] = labels
    return rows, first


def solve_geodesics(manifold: LatentManifold, init: torch.Tensor, gcfg, device):
    from ..geometry import optimize_geodesics

    return optimize_geodesics(manifold, init.to(device), max_iter=gcfg.max_iter, lr=gcfg.lr, tol=gcfg.tol,
                              patience=gcfg.patience, batch_size=gcfg.batch_size, optimizer=gcfg.optimizer,
                              upsample=gcfg.get("upsample", 4), eval_upsample=gcfg.get("eval_upsample", 8))


def stability_pairs(y: np.ndarray, n_pairs: int, seed: int = 0) -> np.ndarray:
    """Fixed pairs (i < j) of evaluation images for M6, half intra-class and half inter-class.
    They depend only on the labels of the split and on ``seed``, hence are identical for every
    seed of a configuration and for configurations sharing the same splits."""
    rng = np.random.default_rng(seed + 777)
    n = len(y)
    if len(np.unique(y)) < 2:
        raise ValueError("stability_pairs needs at least two classes")
    out = {True: set(), False: set()}
    target = {True: n_pairs // 2, False: n_pairs - n_pairs // 2}
    for _ in range(1000 * max(n_pairs, 1)):
        if all(len(out[k]) >= target[k] for k in out):
            break
        i, j = sorted(rng.choice(n, size=2, replace=False))
        same = bool(y[i] == y[j])
        if len(out[same]) < target[same]:
            out[same].add((int(i), int(j)))
    else:
        raise ValueError(f"could not draw {n_pairs} distinct pairs from {n} points")
    return np.array(sorted(out[True]) + sorted(out[False]), dtype=np.int64)


@torch.no_grad()
def ensemble_mc_lengths(decoder, polylines: Sequence[np.ndarray], n_points: int, seed: int, device,
                        max_points: int = 16384) -> np.ndarray:
    """Curve length as computed by the public code of Syrota et al. (2024) (``ensertainty``,
    ``Geodesics.calculate_length`` with ``metric_mode="ensemble"``): each of the ``n_points``
    points of the curve is decoded by an independently drawn member of the ensemble,

        L = sum_t || f_{s_{t+1}}(z_{t+1}) - f_{s_t}(z_t) ||,   s_t ~ U{1..S} i.i.d.

    Consecutive points use different decoders with probability 1 - 1/S, so every such segment
    contributes the disagreement of two decoders at (almost) the same point, which does not shrink
    with the step: L grows with ``n_points``. Evaluated here along the given latent polylines
    (resampled to ``n_points`` points), one Monte-Carlo draw per curve as in the public code."""
    rng = np.random.default_rng(seed)
    S = decoder.size
    out = np.zeros(len(polylines))
    per = max(1, max_points // n_points)
    for c0 in range(0, len(polylines), per):
        Z = np.stack([resample_polyline(p, n_points) for p in polylines[c0:c0 + per]])   # (B, n, d)
        B = len(Z)
        s = rng.integers(S, size=B * n_points)
        z = torch.as_tensor(Z.reshape(B * n_points, -1), dtype=torch.float32, device=device)
        X = None
        for k in range(S):
            sel = torch.as_tensor(np.flatnonzero(s == k), device=device)
            if len(sel) == 0:
                continue
            xk = decoder.members[k](z[sel])
            if X is None:
                X = torch.empty(B * n_points, xk.shape[-1], device=device)
            X[sel] = xk
        X = X.view(B, n_points, -1)
        out[c0:c0 + B] = (X[:, 1:] - X[:, :-1]).norm(dim=-1).sum(-1).double().cpu().numpy()
    return out


def reference_features(data: DataBundle, split: str, pca_dims=(50, 2)) -> Dict[str, np.ndarray]:
    """Features that do not use the VAE: raw pixels and PCA projections fitted on the train set.
    k-means on pixels is the reference for any metric built on L2 distances between images."""
    X = data.split(split)[0].numpy()
    Xtr = data.x_train.numpy()
    feats = {"ref_pixels": X}
    for k in pca_dims:
        p = PCA(min(k, Xtr.shape[1], len(Xtr)), random_state=0).fit(Xtr)
        feats[f"ref_pca{k}"] = p.transform(X)
    return feats


def evaluate_references(data: DataBundle, split: str, subsets: List[np.ndarray], ccfg, seed: int,
                        pca_dims=(50, 2)):
    """Same clustering protocol as the latent metrics, applied to pixels / PCA (Euclidean)."""
    y = data.split(split)[1]
    K = len(np.unique(y))
    rows = []
    for name, F in reference_features(data, split, pca_dims).items():
        for s, idx in enumerate(subsets):
            labels, D, info = cluster_once(name, F[idx], K, ccfg, seed + s, None)
            rows.append({"subset": s, "metric": name, **info, **clustering_scores(y[idx], labels),
                         **separation_stats(D, y[idx]), "contingency": contingency_matrix(y[idx], labels).tolist()})
    return rows


def pixel_diagnostic(data: DataBundle, ccfg, seed: int = 0) -> dict:
    """Difficulty of a configuration measured on the *train* set only (no VAE, no test images):
    k-means on raw pixels over disjoint train subsets, and L2 distances between classes."""
    per_class = int(ccfg.per_class)
    n_sub = max(1, min(int(ccfg.n_subsets), int(np.bincount(data.y_train).min()) // per_class))
    subsets = data.subsets("train", n_sub, per_class, seed=seed)
    rows = evaluate_references(data, "train", subsets, ccfg, seed, pca_dims=())
    df = pd.DataFrame(rows)
    X, y = data.x_train.numpy(), data.y_train
    idx = subsets[0]
    D = cdist(X[idx], X[idx])
    med = np.median(D[np.triu_indices(len(idx), 1)])
    ys = y[idx]
    K = data.n_classes
    M = np.zeros((K, K))
    for a in range(K):
        for b in range(K):
            block = D[np.ix_(ys == a, ys == b)]
            M[a, b] = np.median(block[np.triu_indices(len(block), 1)] if a == b else block) / med
    return {"classes": data.class_names, "n_subsets": n_sub, "per_class": per_class,
            "pixel_kmeans_ari_mean": float(df.ari.mean()), "pixel_kmeans_ari_std": float(df.ari.std(ddof=1)) if n_sub > 1 else 0.0,
            "pixel_kmeans_f_mean": float(df.f_measure.mean()),
            "auc_inter_gt_intra_mean": float(df.auc_inter_gt_intra.mean()),
            "contingency_subset0": rows[0]["contingency"],
            "median_l2_between_classes_over_global_median": M.round(3).tolist()}


def write_csv(rows, path: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


@torch.no_grad()
def batched(fn, z: torch.Tensor, device, batch_size: int = 2048) -> torch.Tensor:
    return torch.cat([fn(z[i:i + batch_size].to(device)).cpu() for i in range(0, len(z), batch_size)])


def latent_grid(lo, hi, res: int):
    xs = np.linspace(lo[0], hi[0], res)
    ys = np.linspace(lo[1], hi[1], res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    G = np.stack([X.ravel(), Y.ravel()], 1).astype(np.float32)
    return G, (lo[0], hi[0], lo[1], hi[1])
