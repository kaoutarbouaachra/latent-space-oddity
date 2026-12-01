"""Phase 1 (VAE) and phase 2 (decoder variance) training loops.

Both loops use early stopping on the validation objective and restore the best weights.
Histories are returned as lists of dicts (written to CSV by the experiment drivers).
"""
from __future__ import annotations

import copy
import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..data import make_loader
from ..models.vae import VAE, gaussian_nll

# --------------------------------------------------------------------------------------
# Phase 1: encoder + decoder mean, homoscedastic (fixed) decoder variance
# --------------------------------------------------------------------------------------


@torch.no_grad()
def evaluate_vae(vae: VAE, x: torch.Tensor, device, batch_size: int = 1024, recon_reduction: str = "sum",
                 n_samples: int = 1) -> Dict[str, float]:
    vae.eval()
    tot = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "mse": 0.0}
    n = 0
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].to(device)
        out = vae.loss(xb, recon_reduction=recon_reduction, n_samples=n_samples)
        for k in tot:
            tot[k] += out[k].item() * len(xb)
        n += len(xb)
    return {k: v / n for k, v in tot.items()}


def train_vae(vae: VAE, x_train: torch.Tensor, x_val: torch.Tensor, cfg, device,
              logger: Optional[logging.Logger] = None, seed: int = 0) -> List[Dict]:
    vae.to(device)
    params = [p for p in vae.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)  # L2 = 1e-5 (App. D)
    loader = make_loader(x_train, cfg.batch_size, shuffle=True, seed=seed)
    best, best_state, wait = float("inf"), None, 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        vae.train()
        beta = min(1.0, epoch / cfg.kl_warmup_epochs) if cfg.kl_warmup_epochs > 0 else 1.0
        acc = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "mse": 0.0}
        n = 0
        for (xb,) in loader:
            xb = xb.to(device)
            out = vae.loss(xb, beta_kl=beta, recon_reduction=cfg.recon_reduction)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            opt.step()
            for k in acc:
                acc[k] += out[k].item() * len(xb)
            n += len(xb)
        tr = {f"train_{k}": v / n for k, v in acc.items()}
        va = {f"val_{k}": v for k, v in evaluate_vae(vae, x_val, device, recon_reduction=cfg.recon_reduction).items()}
        row = {"epoch": epoch, "beta_kl": beta, **tr, **va, "decoder_var": vae.decoder_var.item()}
        history.append(row)
        if va["val_loss"] < best - 1e-6:
            best, best_state, wait = va["val_loss"], copy.deepcopy(vae.state_dict()), 0
        else:
            wait += 1
        if logger and (epoch == 1 or epoch % max(1, cfg.epochs // 20) == 0):
            logger.info(f"[VAE] epoch {epoch:4d} | train {tr['train_loss']:.2f} | val {va['val_loss']:.2f} "
                        f"| val mse {va['val_mse']:.5f} | kl {va['val_kl']:.2f}")
        if cfg.early_stopping_patience and wait >= cfg.early_stopping_patience and beta >= 1.0:
            if logger:
                logger.info(f"[VAE] early stopping at epoch {epoch} (best val {best:.2f})")
            break
    if best_state is not None:
        vae.load_state_dict(best_state)
    return history


@torch.no_grad()
def encode(vae: VAE, x: torch.Tensor, device, batch_size: int = 2048, return_std: bool = False):
    vae.eval()
    ms, ss = [], []
    for i in range(0, len(x), batch_size):
        m, s = vae.encode(x[i:i + batch_size].to(device))
        ms.append(m.cpu())
        ss.append(s.cpu())
    m, s = torch.cat(ms), torch.cat(ss)
    return (m, s) if return_std else m


@torch.no_grad()
def decode(vae: VAE, z: torch.Tensor, device, batch_size: int = 2048) -> torch.Tensor:
    vae.eval()
    return torch.cat([vae.decode(z[i:i + batch_size].to(device)).cpu() for i in range(0, len(z), batch_size)])


# --------------------------------------------------------------------------------------
# Phase 2: decoder variance with encoder and decoder mean frozen
# --------------------------------------------------------------------------------------


@torch.no_grad()
def variance_nll(net: nn.Module, z: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, device,
                 batch_size: int = 1024) -> float:
    """Mean per-pixel Gaussian NLL of x given (mu(z), sigma^2(z))."""
    tot, n = 0.0, 0
    for i in range(0, len(z), batch_size):
        zb, xb, mb = z[i:i + batch_size].to(device), x[i:i + batch_size].to(device), mu[i:i + batch_size].to(device)
        tot += gaussian_nll(xb, mb, net.variance(zb)).sum().item()
        n += xb.numel()
    return tot / n


def fit_variance(net: nn.Module, vae: VAE, x_train: torch.Tensor, x_val: torch.Tensor, cfg, var_cfg, device,
                 logger: Optional[logging.Logger] = None, reference: Optional[nn.Module] = None,
                 name: str = "variance", seed: int = 0) -> List[Dict]:
    """Fit sigma^2(z) with the decoder mean fixed.

    var_cfg.loss = "nll"               : minimise 0.5 sum_ij [log sigma^2_j(z_i) + r_ij^2 / sigma^2_j(z_i)]
                                         (same loss for the MLP and the RBF -> fair ablation)
    var_cfg.loss = "mse_to_mlp_logvar" : regress log sigma^2(z) onto ``reference`` (the MLP variance),
                                         as in the first author's public code (geometric_ml,
                                         example2.py), reused by the MVA reproduction
    var_cfg.latent = "mean" (z = m_phi(x)) or "sample" (z ~ q_phi(z|x), resampled every batch).
    For the RBF only W is trained (centres and bandwidths are fixed), as in the paper.
    """
    torch.manual_seed(seed)
    vae.eval().to(device)
    for p in vae.parameters():
        p.requires_grad_(False)
    net.to(device)
    m_tr, s_tr = encode(vae, x_train, device, return_std=True)
    m_va = encode(vae, x_val, device)
    mu_tr = decode(vae, m_tr, device)
    mu_va = decode(vae, m_va, device)
    r2_tr = (x_train - mu_tr) ** 2
    if hasattr(net, "init_from_residuals"):
        net.init_from_residuals(m_tr.to(device), r2_tr.to(device))

    params = [p for p in net.parameters() if p.requires_grad]
    lr = cfg.lr
    if getattr(net, "parametrization", None) == "projected":
        # Adam steps have the size of lr in parameter units: make them relative to the scale of W
        # (the exp parametrisation is scale-free by construction)
        lr = cfg.lr * float(net.W.detach().mean())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=cfg.get("weight_decay", 0.0))
    n = len(x_train)
    g = torch.Generator().manual_seed(seed)
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        perm = torch.randperm(n, generator=g)
        acc, cnt = 0.0, 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            xb = x_train[idx].to(device)
            if var_cfg.latent == "sample":
                zb = (m_tr[idx] + s_tr[idx] * torch.randn_like(s_tr[idx])).to(device)
                with torch.no_grad():
                    mb = vae.decode(zb)
            else:
                zb, mb = m_tr[idx].to(device), mu_tr[idx].to(device)
            var = net.variance(zb)
            if var_cfg.loss == "nll":
                loss = gaussian_nll(xb, mb, var).mean()
            elif var_cfg.loss == "mse_to_mlp_logvar":
                assert reference is not None, "mse_to_mlp_logvar needs the trained MLP variance"
                with torch.no_grad():
                    target = torch.log(reference.variance(zb))
                loss = ((torch.log(var) - target) ** 2).mean()
            else:
                raise ValueError(var_cfg.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            net.project_()
            acc += loss.item() * len(idx)
            cnt += len(idx)
        net.eval()
        val_nll = variance_nll(net, m_va, x_val, mu_va, device)
        history.append({"epoch": epoch, "train_loss": acc / cnt, "val_nll_per_pixel": val_nll})
        if val_nll < best - 1e-7:
            best, best_state, wait = val_nll, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
        if logger and (epoch == 1 or epoch % max(1, cfg.epochs // 10) == 0):
            logger.info(f"[{name}] epoch {epoch:4d} | train loss {acc / cnt:.4f} | val NLL/pixel {val_nll:.4f}")
        if cfg.patience and wait >= cfg.patience:
            if logger:
                logger.info(f"[{name}] early stopping at epoch {epoch} (best val NLL/pixel {best:.4f})")
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return history
