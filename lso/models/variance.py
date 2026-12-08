"""MLP and RBF networks for estimating decoder variance."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from .vae import make_mlp


class MLPVariance(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        out_dim: int,
        hidden: Sequence[int] = (32, 64),
        act: str = "tanh",
        min_var: float = 1e-6,
    ):
        super().__init__()
        self.net = make_mlp(latent_dim, hidden, out_dim, act, "identity")
        self.min_var = min_var

    def variance(self, z):
        return F.softplus(self.net(z)) + self.min_var

    def std(self, z):
        return self.variance(z).sqrt()

    def forward(self, z):
        return self.variance(z)

    def project_(self):
        pass

    def init_from_residuals(self, z, r2):
        with torch.no_grad():
            v = r2.mean(0).clamp_min(1e-6)
            last = self.net[-2]
            last.weight.mul_(0.01)
            last.bias.copy_(torch.log(torch.expm1(v)))


def rbf_centers_and_bandwidths(
    z: np.ndarray,
    n_centers: int,
    a: float,
    seed: int = 0,
    rule: str = "paper",
    n_init: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    km = KMeans(
        n_clusters=n_centers,
        n_init=n_init,
        random_state=seed,
    ).fit(z)

    centers, assign = km.cluster_centers_, km.labels_
    spread = np.zeros(n_centers)

    for k in range(n_centers):
        pts = z[assign == k]

        if rule == "paper":
            spread[k] = (
                np.linalg.norm(pts - centers[k], axis=1).mean()
                if len(pts) else 0.0
            )
        elif rule in ("code", "mva"):
            spread[k] = (
                np.sqrt(((pts - centers[k]) ** 2).mean(0).min())
                if len(pts) else 0.0
            )
        else:
            raise ValueError(rule)

    floor = (
        0.1 * np.median(spread[spread > 0])
        if np.any(spread > 0) else 1e-2
    )

    spread = np.maximum(spread, floor)
    lambdas = 0.5 * (a * spread) ** -2

    return centers.astype(np.float32), lambdas.astype(np.float32), assign


class RBFVariance(nn.Module):
    def __init__(
        self,
        centers,
        lambdas,
        out_dim: int,
        zeta: float = 1e-6,
        min_var: float = 0.0,
        parametrization: str = "exp",
    ):
        super().__init__()

        centers = torch.as_tensor(centers, dtype=torch.float32)
        lambdas = torch.as_tensor(
            lambdas, dtype=torch.float32
        ).flatten()

        K = centers.shape[0]

        self.register_buffer("centers", centers)
        self.register_buffer("lambdas", lambdas)
        self.register_buffer("zeta", torch.full((out_dim,), float(zeta)))

        self.min_var = min_var
        self.parametrization = parametrization

        if parametrization == "exp":
            self.omega = nn.Parameter(torch.full((out_dim, K), -2.0))
        elif parametrization == "projected":
            self.w = nn.Parameter(torch.full((out_dim, K), 0.1))
        else:
            raise ValueError(parametrization)

    @property
    def W(self) -> torch.Tensor:
        return self.omega.exp() if self.parametrization == "exp" else self.w

    @property
    def n_centers(self) -> int:
        return self.centers.shape[0]

    def kernels(self, z):
        d2 = ((z[:, None, :] - self.centers[None]) ** 2).sum(-1)
        return torch.exp(-self.lambdas[None] * d2)

    def precision(self, z):
        return self.kernels(z) @ self.W.T + self.zeta

    def variance(self, z):
        return 1.0 / self.precision(z) + self.min_var

    def std(self, z):
        return self.variance(z).sqrt()

    def forward(self, z):
        return self.variance(z)

    @torch.no_grad()
    def project_(self):
        if self.parametrization == "projected":
            self.w.clamp_(min=0.0)

    @torch.no_grad()
    def init_from_residuals(self, z, r2):
        p = 1.0 / r2.mean(0).clamp_min(1e-6)
        s = self.kernels(z).sum(1).mean().clamp_min(1e-6)
        w0 = (p / s)[:, None].expand(-1, self.n_centers).clone()

        if self.parametrization == "exp":
            self.omega.copy_(torch.log(w0))
        else:
            self.w.copy_(w0)

    @classmethod
    def from_embeddings(
        cls,
        z_train: np.ndarray,
        out_dim: int,
        n_centers: int = 64,
        a: float = 2.0,
        zeta: float = 1e-6,
        min_var: float = 0.0,
        parametrization: str = "exp",
        rule: str = "paper",
        seed: int = 0,
        n_init: int = 10,
    ) -> "RBFVariance":

        c, lam, _ = rbf_centers_and_bandwidths(
            z_train, n_centers, a, seed, rule, n_init
        )

        return cls(c, lam, out_dim, zeta, min_var, parametrization)


def build_variance(
    kind: str,
    latent_dim: int,
    out_dim: int,
    var_cfg,
    z_train: Optional[np.ndarray] = None,
    seed: int = 0,
) -> nn.Module:

    if kind == "mlp":
        c = var_cfg.mlp

        return MLPVariance(
            latent_dim,
            out_dim,
            c.hidden,
            c.get("activation", "tanh"),
            var_cfg.min_var,
        )

    if kind == "rbf":
        c = var_cfg.rbf

        assert z_train is not None, "RBF centres need the training embeddings"

        return RBFVariance.from_embeddings(
            z_train,
            out_dim,
            c.n_centers,
            c.a,
            c.zeta,
            var_cfg.min_var,
            c.parametrization,
            c.bandwidth_rule,
            seed,
            c.kmeans_n_init,
        )

    raise ValueError(kind)


def variance_state(net: nn.Module) -> dict:
    if isinstance(net, RBFVariance):
        return {
            "kind": "rbf",
            "state_dict": net.state_dict(),
            "n_centers": net.n_centers,
            "latent_dim": net.centers.shape[1],
            "out_dim": net.zeta.shape[0],
            "min_var": net.min_var,
            "parametrization": net.parametrization,
        }

    if isinstance(net, MLPVariance):
        lin = [m for m in net.net if isinstance(m, nn.Linear)]

        return {
            "kind": "mlp",
            "state_dict": net.state_dict(),
            "latent_dim": lin[0].in_features,
            "out_dim": lin[-1].out_features,
            "hidden": [m.out_features for m in lin[:-1]],
            "min_var": net.min_var,
        }

    raise TypeError(type(net))


def variance_from_state(
    state: dict, activation: str = "tanh"
) -> nn.Module:

    if state["kind"] == "rbf":
        K, d, D = (
            state["n_centers"],
            state["latent_dim"],
            state["out_dim"],
        )

        net = RBFVariance(
            np.zeros((K, d), np.float32),
            np.ones(K, np.float32),
            D,
            1.0,
            state["min_var"],
            state["parametrization"],
        )
    else:
        net = MLPVariance(
            state["latent_dim"],
            state["out_dim"],
            state["hidden"],
            activation,
            state["min_var"],
        )

    net.load_state_dict(state["state_dict"])

    return net