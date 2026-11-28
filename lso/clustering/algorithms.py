"""Euclidean k-means, Riemannian k-means (Fréchet means) and k-medoids.

Riemannian k-means minimises sum_i min_k d_M(z_i, c_k)^2 where the centres c_k are Fréchet
means. In d = 2 the centres are searched over the nodes of the fine latent grid graph: with
the point-to-node geodesic distances from Dijkstra, both the assignment and the Fréchet-mean
steps are exact on the grid (resolution-limited). An optional continuous refinement of the
final centres is available in ``lso.geometry.refine_frechet_mean``.

k-medoids works on any distance matrix and is the fallback for d > 2 (protocol: report it as
an adaptation, not an exact reproduction of k-means).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.cluster import KMeans


@dataclass
class ClusteringResult:
    labels: np.ndarray
    inertia: float
    n_iter: int
    centers: Optional[np.ndarray] = None        # latent coordinates (k-means)
    center_nodes: Optional[np.ndarray] = None   # graph node indices (Riemannian k-means)
    medoids: Optional[np.ndarray] = None        # point indices (k-medoids)


def euclidean_kmeans(Z: np.ndarray, K: int, n_init: int = 10, seed: int = 0, max_iter: int = 300) -> ClusteringResult:
    km = KMeans(n_clusters=K, n_init=n_init, random_state=seed, max_iter=max_iter).fit(Z)
    return ClusteringResult(km.labels_, float(km.inertia_), int(km.n_iter_), centers=km.cluster_centers_)


def _kmeanspp(D: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding on a point-to-point distance matrix; returns point indices."""
    n = len(D)
    first = rng.integers(n)
    chosen = [first]
    d2 = D[first] ** 2
    for _ in range(1, K):
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        nxt = rng.choice(n, p=p)
        chosen.append(nxt)
        d2 = np.minimum(d2, D[nxt] ** 2)
    return np.asarray(chosen)


def graph_kmeans(D_pn: np.ndarray, D_pp: np.ndarray, point_nodes: np.ndarray, node_coords: np.ndarray, K: int,
                 n_init: int = 10, max_iter: int = 100, seed: int = 0) -> ClusteringResult:
    """Riemannian k-means with Fréchet means restricted to graph nodes.

    D_pn: (n, N) geodesic distances point -> node; D_pp: (n, n) point -> point (seeding);
    point_nodes: (n,) node attached to each point; node_coords: (N, d)."""
    rng = np.random.default_rng(seed)
    best: Optional[ClusteringResult] = None
    D2 = D_pn ** 2
    for _ in range(n_init):
        centers = point_nodes[_kmeanspp(D_pp, K, rng)].copy()
        labels = None
        for it in range(1, max_iter + 1):
            dist = D_pn[:, centers]                                   # (n, K)
            new_labels = dist.argmin(1)
            for k in range(K):                                        # re-seed empty clusters
                if not np.any(new_labels == k):
                    far = dist.min(1).argmax()
                    centers[k] = point_nodes[far]
                    new_labels[far] = k
            new_centers = centers.copy()
            for k in range(K):
                new_centers[k] = D2[new_labels == k].sum(0).argmin()  # Fréchet mean on the grid
            if labels is not None and np.array_equal(new_labels, labels) and np.array_equal(new_centers, centers):
                break
            labels, centers = new_labels, new_centers
        dist = D_pn[:, centers]
        labels = dist.argmin(1)
        inertia = float((dist.min(1) ** 2).sum())
        if best is None or inertia < best.inertia:
            best = ClusteringResult(labels, inertia, it, centers=node_coords[centers], center_nodes=centers.copy())
    return best


def kmedoids(D: np.ndarray, K: int, n_init: int = 10, max_iter: int = 100, seed: int = 0,
             squared: bool = True) -> ClusteringResult:
    """Alternating k-medoids (Voronoi iteration) on a precomputed distance matrix.
    ``squared=True`` minimises sum of squared distances, mirroring the k-means objective."""
    rng = np.random.default_rng(seed)
    C = D ** 2 if squared else D
    best: Optional[ClusteringResult] = None
    for _ in range(n_init):
        med = _kmeanspp(D, K, rng)
        for it in range(1, max_iter + 1):
            labels = C[:, med].argmin(1)
            new = med.copy()
            for k in range(K):
                members = np.flatnonzero(labels == k)
                if len(members) == 0:
                    new[k] = C[:, med].min(1).argmax()
                    continue
                new[k] = members[C[np.ix_(members, members)].sum(0).argmin()]
            if np.array_equal(np.sort(new), np.sort(med)):
                med = new
                break
            med = new
        labels = C[:, med].argmin(1)
        inertia = float(C[np.arange(len(D)), med[labels]].sum())
        if best is None or inertia < best.inertia:
            best = ClusteringResult(labels, inertia, it, medoids=med.copy())
    return best
