"""Latent spaces equipped with the (expected) pullback metric of a stochastic generator.

For a generator f(z) = mu(z) + sigma(z) * eps, eps ~ N(0, I_D), the paper's expected metric is

    M(z) = J_mu(z)^T J_mu(z) + J_sigma(z)^T J_sigma(z)        (Eq. 9, Theorem 1)

This is exactly the pullback metric of the *deterministic* map

    phi(z) = [ mu(z) ; sigma(z) ; sqrt(eps) z ]  in R^{2D + d},

(the last block adds the optional eps * I regularisation). Every quantity of the code (metric
tensors, discrete curve energies / lengths, graph edge weights) is computed from ``phi``, so
the four metrics of the ablation (M3) share a single implementation:

    euclidean  phi(z) = z
    pullback   phi(z) = [mu(z)]                 (deterministic decoder)
    vae_mlp    phi(z) = [mu(z); sigma_MLP(z)]   (standard VAE variance)
    rbf        phi(z) = [mu(z); sigma_RBF(z)]   (authors' RBF variance)

Discrete energy of a curve z_0..z_T (T segments, dt = 1/T):

    E = (T / 2) sum_t ||phi(z_{t+1}) - phi(z_t)||^2,   L = sum_t ||phi(z_{t+1}) - phi(z_t)||.

With a shared noise eps along the curve, E[||f(z_{t+1}) - f(z_t)||^2] = ||d mu||^2 + ||d sigma||^2,
which is why the stochastic generator reduces to phi. By Cauchy-Schwarz L^2 <= 2E, with equality
for constant-speed curves, so minimising E yields constant-speed geodesics.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch

TensorFn = Callable[[torch.Tensor], torch.Tensor]


def jacobian(fn: TensorFn, z: torch.Tensor) -> torch.Tensor:
    """Batched Jacobian of a batched map fn: (B, d) -> (B, P), returned as (B, P, d).

    Uses d forward-mode JVPs (cheap for the small latent dimensions used here)."""
    d = z.shape[-1]
    cols = []
    for k in range(d):
        v = torch.zeros_like(z)
        v[:, k] = 1.0
        _, jv = torch.func.jvp(fn, (z,), (v,))
        cols.append(jv)
    return torch.stack(cols, dim=-1)


class LatentManifold:
    def __init__(self, name: str, latent_dim: int, mean_fn: Optional[TensorFn] = None,
                 std_fn: Optional[TensorFn] = None, eps: float = 0.0):
        self.name = name
        self.latent_dim = latent_dim
        self.mean_fn = mean_fn
        self.std_fn = std_fn
        self.eps = float(eps)

    @property
    def is_euclidean(self) -> bool:
        return self.mean_fn is None and self.std_fn is None

    # ------------------------------------------------------------------ embedding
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

    # ------------------------------------------------------------------ metric tensor
    def metric_tensor(self, z: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """M(z) = J_phi(z)^T J_phi(z), shape (B, d, d)."""
        out = []
        for i in range(0, len(z), chunk):
            zb = z[i:i + chunk]
            if self.is_euclidean:
                out.append(torch.eye(self.latent_dim, device=z.device).expand(len(zb), -1, -1))
                continue
            J = jacobian(self.embed, zb).detach()
            out.append(torch.einsum("bpi,bpj->bij", J, J))
        return torch.cat(out)

    def jacobian_norms(self, z: torch.Tensor, chunk: int = 1024) -> dict:
        """Squared Frobenius norms ||J_mu||_F^2 and ||J_sigma||_F^2 (M1 maps)."""
        res = {"jmu2": [], "jsigma2": []}
        for i in range(0, len(z), chunk):
            zb = z[i:i + chunk]
            if self.mean_fn is not None:
                res["jmu2"].append(jacobian(self.mean_fn, zb).detach().pow(2).sum((1, 2)))
            if self.std_fn is not None:
                res["jsigma2"].append(jacobian(self.std_fn, zb).detach().pow(2).sum((1, 2)))
        return {k: torch.cat(v) for k, v in res.items() if v}

    def log_volume(self, z: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """log sqrt(det M(z)): local volume distortion (the background of the paper's figures)."""
        M = self.metric_tensor(z, chunk).double()
        sign, logdet = torch.linalg.slogdet(M)
        return (0.5 * logdet).float()

    # ------------------------------------------------------------------ curves
    def segment_lengths(self, curves: torch.Tensor) -> torch.Tensor:
        """curves (B, N, d) -> (B, N-1) lengths ||phi(z_{t+1}) - phi(z_t)||."""
        phi = self.embed(curves)
        return (phi[:, 1:] - phi[:, :-1]).norm(dim=-1)

    def curve_energy(self, curves: torch.Tensor) -> torch.Tensor:
        phi = self.embed(curves)
        T = curves.shape[1] - 1
        return 0.5 * T * (phi[:, 1:] - phi[:, :-1]).pow(2).sum(dim=(-1, -2))

    def curve_length(self, curves: torch.Tensor) -> torch.Tensor:
        return self.segment_lengths(curves).sum(-1)

    def __repr__(self):
        return f"LatentManifold({self.name}, d={self.latent_dim}, eps={self.eps})"


def build_manifolds(vae, variances: dict, latent_dim: int, eps: float = 0.0, names=None) -> dict:
    """The latent geometries compared in M3 (encoder and decoder mean are shared); "ensemble" is
    available for VAEs with several decoders (``model.n_decoders > 1``)."""
    names = names or ["euclidean", "pullback", "vae_mlp", "rbf"]
    out = {}
    for n in names:
        if n == "euclidean":
            out[n] = LatentManifold(n, latent_dim)
        elif n == "pullback":
            out[n] = LatentManifold(n, latent_dim, vae.decode, None, eps)
        elif n == "vae_mlp":
            out[n] = LatentManifold(n, latent_dim, vae.decode, variances["mlp"].std, eps)
        elif n == "rbf":
            out[n] = LatentManifold(n, latent_dim, vae.decode, variances["rbf"].std, eps)
        elif n == "ensemble":   # expected metric of an ensemble of decoders, E_s[J_s^T J_s]
            if not hasattr(vae.decoder_mean, "stacked"):
                raise ValueError("metric 'ensemble' needs model.n_decoders > 1")
            out[n] = LatentManifold(n, latent_dim, vae.decoder_mean.stacked, None, eps)
        else:
            raise ValueError(f"unknown metric {n}")
    return out
