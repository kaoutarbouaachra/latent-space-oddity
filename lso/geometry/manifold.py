"""Pullback metrics and discrete curve energies in latent space."""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch

TensorFn = Callable[[torch.Tensor], torch.Tensor]


def jacobian(fn: TensorFn, z: torch.Tensor) -> torch.Tensor:
    d = z.shape[-1]
    cols = []

    for k in range(d):
        v = torch.zeros_like(z)
        v[:, k] = 1.0
        _, jv = torch.func.jvp(fn, (z,), (v,))
        cols.append(jv)

    return torch.stack(cols, dim=-1)


class LatentManifold:
    def __init__(
        self,
        name: str,
        latent_dim: int,
        mean_fn: Optional[TensorFn] = None,
        std_fn: Optional[TensorFn] = None,
        eps: float = 0.0,
    ):
        self.name = name
        self.latent_dim = latent_dim
        self.mean_fn = mean_fn
        self.std_fn = std_fn
        self.eps = float(eps)

    @property
    def is_euclidean(self) -> bool:
        return self.mean_fn is None and self.std_fn is None

    def embed(self, z: torch.Tensor) -> torch.Tensor:
        lead = z.shape[:-1]
        zf = z.reshape(-1, self.latent_dim)

        if self.is_euclidean:
            out = zf
        else:
            parts = []

            if self.mean_fn is not None:
                parts.append(self.mean_fn(zf))

            if self.std_fn is not None:
                parts.append(self.std_fn(zf))

            if self.eps > 0:
                parts.append(math.sqrt(self.eps) * zf)

            out = torch.cat(parts, dim=-1)

        return out.reshape(*lead, out.shape[-1])

    def metric_tensor(
        self, z: torch.Tensor, chunk: int = 1024
    ) -> torch.Tensor:

        out = []

        for i in range(0, len(z), chunk):
            zb = z[i:i + chunk]

            if self.is_euclidean:
                out.append(
                    torch.eye(self.latent_dim, device=z.device)
                    .expand(len(zb), -1, -1)
                )
                continue

            J = jacobian(self.embed, zb).detach()
            out.append(torch.einsum("bpi,bpj->bij", J, J))

        return torch.cat(out)

    def jacobian_norms(
        self, z: torch.Tensor, chunk: int = 1024
    ) -> dict:

        res = {"jmu2": [], "jsigma2": []}

        for i in range(0, len(z), chunk):
            zb = z[i:i + chunk]

            if self.mean_fn is not None:
                res["jmu2"].append(
                    jacobian(self.mean_fn, zb)
                    .detach().pow(2).sum((1, 2))
                )

            if self.std_fn is not None:
                res["jsigma2"].append(
                    jacobian(self.std_fn, zb)
                    .detach().pow(2).sum((1, 2))
                )

        return {k: torch.cat(v) for k, v in res.items() if v}

    def log_volume(
        self, z: torch.Tensor, chunk: int = 1024
    ) -> torch.Tensor:

        M = self.metric_tensor(z, chunk).double()
        _, logdet = torch.linalg.slogdet(M)

        return (0.5 * logdet).float()

    def segment_lengths(self, curves: torch.Tensor) -> torch.Tensor:
        phi = self.embed(curves)
        return (phi[:, 1:] - phi[:, :-1]).norm(dim=-1)

    def curve_energy(self, curves: torch.Tensor) -> torch.Tensor:
        phi = self.embed(curves)
        T = curves.shape[1] - 1

        return (
            0.5 * T
            * (phi[:, 1:] - phi[:, :-1]).pow(2).sum(dim=(-1, -2))
        )

    def curve_length(self, curves: torch.Tensor) -> torch.Tensor:
        return self.segment_lengths(curves).sum(-1)

    def __repr__(self):
        return f"LatentManifold({self.name}, d={self.latent_dim}, eps={self.eps})"


def build_manifolds(
    vae,
    variances: dict,
    latent_dim: int,
    eps: float = 0.0,
    names=None,
) -> dict:

    names = names or ["euclidean", "pullback", "vae_mlp", "rbf"]
    out = {}

    for n in names:
        if n == "euclidean":
            out[n] = LatentManifold(n, latent_dim)

        elif n == "pullback":
            out[n] = LatentManifold(
                n, latent_dim, vae.decode, None, eps
            )

        elif n == "vae_mlp":
            out[n] = LatentManifold(
                n, latent_dim, vae.decode, variances["mlp"].std, eps
            )

        elif n == "rbf":
            out[n] = LatentManifold(
                n, latent_dim, vae.decode, variances["rbf"].std, eps
            )

        else:
            raise ValueError(f"unknown metric {n}")

    return out