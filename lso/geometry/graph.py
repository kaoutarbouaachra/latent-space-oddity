"""Graph-based geodesic distances (fast, robust initialisation and approximation).

A graph is laid over the latent space; each edge is weighted by the Riemannian length of the
straight segment joining its end points (computed with the same discrete length as the curve
solver). Dijkstra shortest paths then give

* approximate geodesic distances between all points (used for clustering and M3), and
* initial curves for :func:`optimize_geodesics` (avoids poor local minima, as the graph
  solver of Arvanitidis et al., AISTATS 2019).

Two graphs are available:
``grid`` (d = 2): regular grid with 8- or 16-connectivity (16 reduces the metrication error
of an Euclidean grid from about 8 % to below 3 %); ``knn`` (any d): k-nearest-neighbour graph
on latent points, made connected with Euclidean minimum-spanning-tree edges if needed.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .geodesics import resample_polyline, straight_line
from .manifold import LatentManifold


class GeodesicGraph:
    def __init__(self, manifold: LatentManifold, nodes: np.ndarray, edges: np.ndarray, n_sub: int = 2,
                 device="cpu", kind: str = "custom", memory_budget: float = 2e7, k_attach: int = 4):
        self.manifold = manifold
        self.nodes = np.asarray(nodes, dtype=np.float32)
        self.edges = np.asarray(edges, dtype=np.int64)
        self.n_sub = int(n_sub)
        self.device = torch.device(device)
        self.kind = kind
        self.memory_budget = memory_budget
        self.k_attach = int(k_attach)
        e_len = np.linalg.norm(self.nodes[self.edges[:, 0]] - self.nodes[self.edges[:, 1]], axis=1)
        # latent length of one sub-segment: the shortest edges are cut into n_sub pieces and longer
        # edges (diagonals, knight moves, long k-NN / MST edges) proportionally more, so that no
        # edge can jump over a region of high cost (e.g. an RBF barrier) between two sub-points
        self.max_step = float(np.percentile(e_len, 10)) / self.n_sub
        self.weights = self.segment_lengths(self.nodes[self.edges[:, 0]], self.nodes[self.edges[:, 1]])
        N = len(self.nodes)
        self.csr = csr_matrix((self.weights, (self.edges[:, 0], self.edges[:, 1])), shape=(N, N))
        self.tree = cKDTree(self.nodes)
        self.local_radius = 3.0 * float(np.median(e_len))

    # ------------------------------------------------------------------ constructors
    @classmethod
    def grid(cls, manifold: LatentManifold, lo, hi, resolution: int = 128, connectivity: int = 16, **kw):
        if manifold.latent_dim != 2:
            raise ValueError("grid graphs are only available for d = 2 (use knn)")
        r = int(resolution)
        xs = np.linspace(lo[0], hi[0], r)
        ys = np.linspace(lo[1], hi[1], r)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        nodes = np.stack([X.ravel(), Y.ravel()], axis=1)
        offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
        if connectivity == 16:
            offsets += [(1, 2), (2, 1), (1, -2), (2, -1)]
        elif connectivity != 8:
            raise ValueError("connectivity must be 8 or 16")
        I, J = np.meshgrid(np.arange(r), np.arange(r), indexing="ij")
        edges = []
        for di, dj in offsets:
            i2, j2 = I + di, J + dj
            ok = (i2 >= 0) & (i2 < r) & (j2 >= 0) & (j2 < r)
            edges.append(np.stack([(I * r + J)[ok], (i2 * r + j2)[ok]], axis=1))
        g = cls(manifold, nodes, np.concatenate(edges), kind="grid", **kw)
        g.resolution, g.lo, g.hi = r, np.asarray(lo), np.asarray(hi)
        return g

    @classmethod
    def knn(cls, manifold: LatentManifold, points: np.ndarray, k: int = 10, **kw):
        points = np.asarray(points, dtype=np.float32)
        tree = cKDTree(points)
        _, idx = tree.query(points, k=k + 1)
        src = np.repeat(np.arange(len(points)), k)
        dst = idx[:, 1:].ravel()
        e = np.sort(np.stack([src, dst], 1), axis=1)
        e = np.unique(e[e[:, 0] != e[:, 1]], axis=0)
        # guarantee connectivity with Euclidean MST edges
        n = len(points)
        A = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        n_comp, _ = connected_components(A, directed=False)
        if n_comp > 1:
            mst = minimum_spanning_tree(cdist(points, points)).tocoo()
            e = np.unique(np.concatenate([e, np.sort(np.stack([mst.row, mst.col], 1), 1)]), axis=0)
        return cls(manifold, points, e, kind="knn", **kw)

    # ------------------------------------------------------------------ lengths
    @torch.no_grad()
    def segment_lengths(self, a: np.ndarray, b: np.ndarray, n_sub: Optional[int] = None) -> np.ndarray:
        """Riemannian lengths of the straight segments [a_i, b_i].

        Segment i is cut into max(n_sub, ceil(|b_i - a_i| / max_step)) pieces (at most 1024), i.e.
        sub-points are never further apart than ``max_step``."""
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        n_sub = int(n_sub or self.n_sub)
        if len(a) == 0:
            return np.zeros(0)
        if self.manifold.is_euclidean:
            return np.linalg.norm(a.astype(np.float64) - b.astype(np.float64), axis=1)
        L = np.linalg.norm(a - b, axis=1)
        step = getattr(self, "max_step", None)
        n = np.full(len(a), n_sub) if not step else np.maximum(n_sub, np.ceil(L / step)).astype(int)
        n = np.minimum(n, 1024)
        probe = self.manifold.embed(torch.as_tensor(a[:1], device=self.device))
        P = probe.shape[-1]
        out = np.empty(len(a))
        for m in np.unique(n):
            sel = np.flatnonzero(n == m)
            bs = int(max(1, self.memory_budget // ((m + 1) * P)))
            for i in range(0, len(sel), bs):
                s = sel[i:i + bs]
                za = torch.as_tensor(a[s], device=self.device)
                zb = torch.as_tensor(b[s], device=self.device)
                out[s] = self.manifold.curve_length(straight_line(za, zb, int(m) + 1)).double().cpu().numpy()
        return out

    def attach(self, Z: np.ndarray, k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """The k nearest graph nodes of each point (n, k) and the Riemannian costs of the
        connecting segments (n, k). Paths may enter the graph through any of them."""
        Z = np.asarray(Z, dtype=np.float32)
        k = min(k or self.k_attach, len(self.nodes))
        _, idx = self.tree.query(Z, k=k)
        idx = np.asarray(idx, dtype=np.int64).reshape(len(Z), k)
        cost = self.segment_lengths(np.repeat(Z, k, axis=0), self.nodes[idx.ravel()]).reshape(len(Z), k)
        return idx, cost

    def nearest_node(self, Z: np.ndarray) -> np.ndarray:
        return self.attach(Z, k=1)[0][:, 0]

    def shortest_from(self, sources: np.ndarray, return_predecessors: bool = False):
        return dijkstra(self.csr, directed=False, indices=np.asarray(sources), return_predecessors=return_predecessors)

    # ------------------------------------------------------------------ distances
    def point_distances(self, Z: np.ndarray, return_node_distances: bool = False):
        """Approximate geodesic distances between the points Z (n, d).

        Returns D (n, n) and optionally the point-to-node distances (n, N) used by the
        Riemannian k-means (Fréchet means restricted to graph nodes)."""
        Z = np.asarray(Z, dtype=np.float32)
        idx, cost = self.attach(Z)
        n, k = idx.shape
        uniq, inv = np.unique(idx.ravel(), return_inverse=True)
        inv = inv.reshape(n, k)
        dist = _finite(self.shortest_from(uniq))                      # (U, N)
        D_pn = np.full((n, len(self.nodes)), np.inf)
        for a in range(k):
            np.minimum(D_pn, cost[:, [a]] + dist[inv[:, a]], out=D_pn)
        D = np.full((n, n), np.inf)
        for b in range(k):
            np.minimum(D, D_pn[:, idx[:, b]] + cost[:, b][None, :], out=D)
        # nearby pairs: the direct segment may be shorter than any graph path
        E = np.linalg.norm(Z[:, None] - Z[None], axis=-1)
        near = np.argwhere(np.triu(E < self.local_radius, 1))
        if len(near):
            direct = self.segment_lengths(Z[near[:, 0]], Z[near[:, 1]])
            D[near[:, 0], near[:, 1]] = np.minimum(D[near[:, 0], near[:, 1]], direct)
        D = np.minimum(D, D.T)
        np.fill_diagonal(D, 0.0)
        return (D, D_pn) if return_node_distances else D

    def initial_curves(self, Z0: np.ndarray, Z1: np.ndarray, n_points: int) -> Tuple[torch.Tensor, np.ndarray]:
        """Graph shortest paths between paired points, resampled to ``n_points`` latent points.
        Returns the curves (B, n_points, d) and the graph lengths (B,)."""
        polys, glen = self.paths(Z0, Z1, n_sub_direct=max(64, 4 * n_points))
        curves = np.stack([resample_polyline(p, n_points) for p in polys])
        return torch.as_tensor(curves, dtype=torch.float32), glen

    def paths(self, Z0: np.ndarray, Z1: np.ndarray, n_sub_direct: int = 80):
        """Graph shortest paths between paired points as latent polylines (list of (m_b, d) arrays,
        from Z0[b] to Z1[b]) and their graph lengths (B,). The direct segment is used instead when it
        is shorter (its length computed with ``n_sub_direct`` sub-segments)."""
        Z0 = np.asarray(Z0, dtype=np.float32)
        Z1 = np.asarray(Z1, dtype=np.float32)
        i0, c0 = self.attach(Z0)
        i1, c1 = self.attach(Z1)
        B, k = i0.shape
        uniq, inv = np.unique(i0.ravel(), return_inverse=True)
        inv = inv.reshape(B, k)
        dist, pred = self.shortest_from(uniq, return_predecessors=True)
        dist = _finite(dist)
        direct = self.segment_lengths(Z0, Z1, n_sub=n_sub_direct)   # fine: must not jump barriers
        polys, glen = [], np.zeros(B)
        for b in range(B):
            tot = c0[b][:, None] + dist[inv[b]][:, i1[b]] + c1[b][None, :]     # (k, k)
            a, e = np.unravel_index(np.argmin(tot), tot.shape)
            glen[b] = tot[a, e]
            row, src, target = inv[b, a], i0[b, a], i1[b, e]
            path = [target]
            while path[-1] != src and path[-1] >= 0:
                path.append(pred[row, path[-1]])
            if direct[b] <= glen[b] or path[-1] < 0:
                glen[b] = min(glen[b], direct[b])
                poly = np.stack([Z0[b], Z1[b]])
            else:
                poly = np.concatenate([Z0[b][None], self.nodes[path[::-1]], Z1[b][None]])
            polys.append(poly)
        return polys, glen


def _finite(dist: np.ndarray) -> np.ndarray:
    if np.isinf(dist).any():
        big = 10.0 * np.nanmax(dist[np.isfinite(dist)])
        print("WARNING: disconnected graph, unreachable distances replaced by", big)
        dist = np.where(np.isfinite(dist), dist, big)
    return dist


def latent_bounds(Z: np.ndarray, margin: float = 0.25):
    lo, hi = Z.min(0), Z.max(0)
    span = np.maximum(hi - lo, 1e-6)
    return lo - margin * span, hi + margin * span


def build_graph(manifold: LatentManifold, Z_ref: np.ndarray, graph_cfg, device="cpu") -> GeodesicGraph:
    """Grid graph for d = 2, k-NN graph otherwise (``graph_cfg.type = auto | grid | knn``)."""
    kind = graph_cfg.type
    if kind == "auto":
        kind = "grid" if manifold.latent_dim == 2 else "knn"
    if kind == "grid":
        lo, hi = latent_bounds(Z_ref, graph_cfg.margin)
        return GeodesicGraph.grid(manifold, lo, hi, graph_cfg.resolution, graph_cfg.connectivity,
                                  n_sub=graph_cfg.n_sub, device=device)
    return GeodesicGraph.knn(manifold, Z_ref, graph_cfg.knn_k, n_sub=graph_cfg.n_sub, device=device)
