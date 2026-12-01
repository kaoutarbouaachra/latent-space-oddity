"""Geodesics by direct minimisation of the discrete curve energy.

The paper solves the geodesic ODE (Eq. 7) as a boundary value problem ("our implementation uses
bvp5c from Matlab"). We follow later practice instead: a graph shortest path as initialisation
(as in Arvanitidis et al., AISTATS 2019, ``graph.py``), then direct minimisation of the discrete
energy of a piecewise-linear curve with fixed end points (as in Shao et al., 2018 and the
StochMan library). No Christoffel symbols or second derivatives are needed, and many curves are
solved in parallel.

Each curve's energy is divided by its initial energy, so curves whose energies differ by orders
of magnitude (e.g. curves crossing an RBF barrier) are optimised at the same pace.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .manifold import LatentManifold


def straight_line(z0: torch.Tensor, z1: torch.Tensor, n_points: int) -> torch.Tensor:
    """(B, d), (B, d) -> (B, n_points, d)."""
    t = torch.linspace(0, 1, n_points, device=z0.device, dtype=z0.dtype)[None, :, None]
    return (1 - t) * z0[:, None] + t * z1[:, None]


def upsample_curves(curves: torch.Tensor, factor: int) -> torch.Tensor:
    """Insert ``factor - 1`` equally spaced points in every segment of a batch of polylines.

    The energy of a discrete curve only sees its vertices: two consecutive vertices on both
    sides of a thin high-cost region would "tunnel" through it. Integrating along the
    piecewise-linear curve with sub-points prevents this at scales above segment/factor."""
    if factor <= 1:
        return curves
    B, N, d = curves.shape
    t = torch.arange(factor, device=curves.device, dtype=curves.dtype) / factor
    a, b = curves[:, :-1, None, :], curves[:, 1:, None, :]
    pts = (a + (b - a) * t[None, None, :, None]).reshape(B, (N - 1) * factor, d)
    return torch.cat([pts, curves[:, -1:]], dim=1)


def resample_polyline(points: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a latent polyline (N, d) at ``n_points`` positions uniform in Euclidean arc length."""
    points = np.asarray(points, dtype=np.float64)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 1e-12:
        return np.repeat(points[:1], n_points, axis=0)
    target = np.linspace(0, s[-1], n_points)
    return np.stack([np.interp(target, s, points[:, k]) for k in range(points.shape[1])], axis=1)


def resample_by_lengths(curve: np.ndarray, seg_lengths: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a curve (N, d) uniformly with respect to arbitrary segment lengths (N-1,),
    e.g. Riemannian lengths, giving a constant-speed parametrisation in that metric."""
    s = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    if s[-1] <= 1e-12:
        return np.repeat(curve[:1], n_points, axis=0)
    target = np.linspace(0, s[-1], n_points)
    return np.stack([np.interp(target, s, curve[:, k]) for k in range(curve.shape[1])], axis=1)


@dataclass
class GeodesicResult:
    curves: torch.Tensor          # (B, N, d)
    lengths: torch.Tensor         # (B,)
    energies: torch.Tensor        # (B,)
    init_lengths: torch.Tensor    # (B,)
    converged: torch.Tensor       # (B,) bool
    n_iter: int

    @property
    def relative_improvement(self) -> torch.Tensor:
        return 1.0 - self.lengths / self.init_lengths.clamp_min(1e-12)


def _optimize_chunk(manifold: LatentManifold, init: torch.Tensor, max_iter: int, lr: float, tol: float,
                    patience: int, optimizer: str, upsample: int = 1):
    curves = init.detach().clone()
    start, end = curves[:, :1], curves[:, -1:]
    inner = curves[:, 1:-1].clone().requires_grad_(True)

    def full(x):
        return torch.cat([start, x, end], dim=1)

    def energy(c):
        return manifold.curve_energy(upsample_curves(c, upsample))

    with torch.no_grad():
        e0 = energy(curves).clamp_min(1e-12)
    B = len(curves)
    best_e = e0.clone()
    best_inner = inner.detach().clone()
    it = 0
    if inner.shape[1] == 0 or max_iter == 0:
        return curves, torch.ones(B, dtype=torch.bool, device=curves.device), 0

    def grad_norm(x0):
        x = x0.detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad((energy(full(x)) / e0).sum(), x)
        return g.flatten(1).norm(dim=1)

    if optimizer == "lbfgs":
        g_init = grad_norm(inner)
        opt = torch.optim.LBFGS([inner], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-9, tolerance_change=1e-12, history_size=20)

        def closure():
            opt.zero_grad()
            loss = (energy(full(inner)) / e0).sum()
            loss.backward()
            return loss

        opt.step(closure)
        it = opt.state[inner].get("n_iter", max_iter)
        with torch.no_grad():
            e = energy(full(inner))
            better = e < best_e
            best_inner[better] = inner.detach()[better]
        # converged: the gradient was reduced by three orders of magnitude (float32 floor ~1e-5)
        converged = grad_norm(best_inner) <= 1e-3 * g_init + 1e-7
        return full(best_inner).detach(), converged, it

    opt = torch.optim.Adam([inner], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_iter, eta_min=lr * 0.01)
    history = []                       # best energy after each iteration
    converged = torch.zeros(B, dtype=torch.bool, device=curves.device)
    for it in range(1, max_iter + 1):
        opt.zero_grad(set_to_none=True)
        e = energy(full(inner))
        (e / e0).sum().backward()
        snapshot = inner.detach().clone()
        opt.step()
        sched.step()
        with torch.no_grad():
            better = e.detach() < best_e
            best_inner[better] = snapshot[better]
            best_e = torch.where(better, e.detach(), best_e)
            history.append(best_e.clone())
            if it > patience:
                # converged: relative improvement of the best energy over the last `patience` steps < tol
                converged = best_e > history[-patience - 1] * (1 - tol)
                if bool(converged.all()):
                    break
    with torch.no_grad():               # the final iterate may be better than every snapshot
        e = energy(full(inner))
        better = e < best_e
        best_inner[better] = inner.detach()[better]
    return full(best_inner).detach(), converged, it


def optimize_geodesics(manifold: LatentManifold, init_curves: torch.Tensor, max_iter: int = 300,
                       lr: float = 1e-2, tol: float = 1e-4, patience: int = 20, batch_size: int = 128,
                       optimizer: str = "adam", upsample: int = 4, eval_upsample: int = 8) -> GeodesicResult:
    """Minimise the discrete energy of ``init_curves`` (B, N, d) with fixed end points.

    The energy is integrated along the piecewise-linear curve with ``upsample`` sub-points per
    segment; reported lengths / energies use ``eval_upsample`` sub-points."""
    if manifold.is_euclidean:
        z0, z1 = init_curves[:, 0], init_curves[:, -1]
        curves = straight_line(z0, z1, init_curves.shape[1])
        L = (z1 - z0).norm(dim=-1)
        return GeodesicResult(curves, L, 0.5 * L ** 2, L, torch.ones(len(L), dtype=torch.bool), 0)
    out_c, out_conv, n_iter = [], [], 0
    for i in range(0, len(init_curves), batch_size):
        c, conv, it = _optimize_chunk(manifold, init_curves[i:i + batch_size], max_iter, lr, tol, patience, optimizer,
                                      upsample)
        out_c.append(c)
        out_conv.append(conv)
        n_iter = max(n_iter, it)
    curves = torch.cat(out_c)
    up = lambda c: upsample_curves(c, eval_upsample)  # noqa: E731
    with torch.no_grad():
        lengths = torch.cat([manifold.curve_length(up(curves[i:i + batch_size]))
                             for i in range(0, len(curves), batch_size)])
        energies = torch.cat([manifold.curve_energy(up(curves[i:i + batch_size]))
                              for i in range(0, len(curves), batch_size)])
        init_lengths = torch.cat([manifold.curve_length(up(init_curves[i:i + batch_size]))
                                  for i in range(0, len(init_curves), batch_size)])
    return GeodesicResult(curves, lengths, energies, init_lengths, torch.cat(out_conv), n_iter)


def refine_frechet_mean(manifold: LatentManifold, center: torch.Tensor, members: torch.Tensor,
                        n_points: int = 20, n_steps: int = 10, lr: float = 0.05, geodesic_kwargs: Optional[dict] = None,
                        init_curves: Optional[torch.Tensor] = None):
    """Continuous refinement of a Fréchet mean argmin_c sum_i d(c, z_i)^2.

    For a constant-speed geodesic d^2 = 2 E, and by the envelope theorem the gradient of the
    optimal energy with respect to the free end point is the partial derivative of E at the
    optimal interior points. We therefore alternate (i) geodesic solves from c to every member
    and (ii) an Adam step on c."""
    geodesic_kwargs = dict(geodesic_kwargs or {})
    up = int(geodesic_kwargs.get("upsample", 4))
    c = center.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([c], lr=lr)
    curves = init_curves
    for _ in range(n_steps):
        if curves is None:
            curves = straight_line(c.detach().expand_as(members), members, n_points)
        else:
            curves = curves.clone()
            curves[:, 0] = c.detach()
        res = optimize_geodesics(manifold, curves, **geodesic_kwargs)
        curves = res.curves
        opt.zero_grad()
        full = torch.cat([c.view(1, 1, -1).expand(len(members), 1, -1), curves[:, 1:]], dim=1)
        (2 * manifold.curve_energy(upsample_curves(full, up))).sum().backward()
        opt.step()
    return c.detach(), curves
