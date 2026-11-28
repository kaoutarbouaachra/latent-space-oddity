"""Shared plumbing of the experiment drivers: run directories, checkpoints, embeddings, graphs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from scipy.spatial.distance import cdist

from ..clustering import euclidean_kmeans, graph_kmeans, kmedoids
from ..data import DataBundle, build_data
from ..evaluation import clustering_scores, separation_stats
from ..geometry import GeodesicGraph, LatentManifold, build_graph, build_manifolds
from ..models import VAE, build_vae, variance_from_state, variance_state
from ..training import encode
from ..utils import Timer, experiment_dir, get_device, get_logger, run_dir, seed_everything, to_dict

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
    torch.save({"state_dict": vae.state_dict(), "model_cfg": to_dict(ctx.cfg.model),
                "vae_cfg": to_dict(ctx.cfg.vae), "image_shape": list(ctx.data.image_shape)}, p)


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
    torch.save(variance_state(net), p)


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
                     y: np.ndarray, subsets: List[np.ndarray], ccfg, seed: int, keep_first: bool = True):
    """Cluster every subset under every metric. Returns (rows, details of subset 0)."""
    K = len(np.unique(y))
    rows, first = [], {}
    for s, idx in enumerate(subsets):
        Zs, ys = Z[idx], y[idx]
        for m in metric_names:
            labels, D, info = cluster_once(m, Zs, K, ccfg, seed + s, graphs.get(m))
            scores = clustering_scores(ys, labels)
            sep = separation_stats(D, ys)
            rows.append({"subset": s, "metric": m, **info, **scores, **sep})
            if s == 0 and keep_first:
                first[m] = {"labels": labels, "D": D, "scores": scores}
    return rows, first


def solve_geodesics(manifold: LatentManifold, init: torch.Tensor, gcfg, device):
    from ..geometry import optimize_geodesics

    return optimize_geodesics(manifold, init.to(device), max_iter=gcfg.max_iter, lr=gcfg.lr, tol=gcfg.tol,
                              patience=gcfg.patience, batch_size=gcfg.batch_size, optimizer=gcfg.optimizer,
                              upsample=gcfg.get("upsample", 4), eval_upsample=gcfg.get("eval_upsample", 8))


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
