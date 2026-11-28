"""M1: quality of the decoder-variance estimates.

* mean per-pixel conditional NLL on held-out images,
* calibration of sigma^2(z) against the reconstruction residuals r = x - mu(z):
  - E[r^2 / sigma^2] (1 if calibrated), coverage of central Gaussian intervals,
  - reliability curve: residual variance vs predicted variance by quantile bins,
  - Spearman correlation between predicted variance and squared residual.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from scipy.stats import norm, spearmanr

from ..models.vae import gaussian_nll


@torch.no_grad()
def predict(vae, var_net, x: torch.Tensor, device, batch_size: int = 1024):
    """Return z = m_phi(x), mu(z), sigma^2(z) and squared residuals (CPU tensors)."""
    zs, mus, vs = [], [], []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].to(device)
        z, _ = vae.encode(xb)
        zs.append(z.cpu())
        mus.append(vae.decode(z).cpu())
        vs.append(var_net.variance(z).cpu() if var_net is not None else None)
    z, mu = torch.cat(zs), torch.cat(mus)
    var = torch.cat(vs) if var_net is not None else None
    return z, mu, var, (x - mu) ** 2


def variance_report(x: torch.Tensor, mu: torch.Tensor, var: torch.Tensor, n_bins: int = 10,
                    max_pixels: int = 2_000_000, seed: int = 0) -> Dict:
    r2 = (x - mu) ** 2
    nll = gaussian_nll(x, mu, var).mean().item()
    u2 = (r2 / var)
    absu = u2.sqrt()
    coverage = {}
    for level in (0.5, 0.9, 0.95):
        q = norm.ppf(0.5 + level / 2)
        coverage[f"coverage_{int(level * 100)}"] = (absu <= q).float().mean().item()
    v, r = var.flatten().numpy(), r2.flatten().numpy()
    if len(v) > max_pixels:
        idx = np.random.default_rng(seed).choice(len(v), max_pixels, replace=False)
        v, r = v[idx], r[idx]
    edges = np.quantile(v, np.linspace(0, 1, n_bins + 1))
    bins = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, n_bins - 1)
    rel_pred = [float(v[bins == b].mean()) if np.any(bins == b) else np.nan for b in range(n_bins)]
    rel_emp = [float(r[bins == b].mean()) if np.any(bins == b) else np.nan for b in range(n_bins)]
    rho = spearmanr(v, r).correlation if np.std(v) > 0 else float("nan")
    return {"nll_per_pixel": nll, "mean_standardized_sq_residual": u2.mean().item(), **coverage,
            "spearman_var_vs_r2": float(rho), "mean_variance": var.mean().item(),
            "mean_residual_sq": r2.mean().item(),
            "reliability": {"predicted_variance": rel_pred, "residual_variance": rel_emp}}


def constant_variance_report(x: torch.Tensor, mu: torch.Tensor, value: float) -> Dict:
    var = torch.full_like(mu, value)
    return {"variance": value, "nll_per_pixel": gaussian_nll(x, mu, var).mean().item()}
