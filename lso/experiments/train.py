"""Step 2 (VAE, phase 1) and phase 2 (decoder variances) of the protocol."""
from __future__ import annotations

import numpy as np
import torch
from omegaconf import OmegaConf

from ..geometry import latent_bounds
from ..models import build_vae, build_variance
from ..training import decode, encode, evaluate_vae, fit_variance, train_vae
from ..utils import save_json
from ..viz import plots
from .common import load_vae, save_variance, save_vae, setup, write_csv


def run_train_vae(cfg) -> None:
    ctx = setup(cfg, "train_vae")
    d = ctx.data
    vae = build_vae(cfg.model, cfg.vae, d.image_shape)
    ctx.logger.info(f"VAE ({cfg.model.arch}, d={cfg.model.latent_dim}): "
                    f"{sum(p.numel() for p in vae.parameters() if p.requires_grad):,} trainable parameters")
    hist = train_vae(vae, d.x_train, d.x_val, cfg.vae, ctx.device, ctx.logger, seed=int(cfg.seed))
    save_vae(ctx, vae)
    write_csv(hist, ctx.run_dir / "logs" / "vae_history.csv")

    # ---- checks before going further (protocol 2.3)
    vae.eval()
    evals = {s: evaluate_vae(vae, d.split(s)[0], ctx.device, recon_reduction=cfg.vae.recon_reduction,
                             n_samples=cfg.vae.n_eval_samples) for s in ("train", "val", "test")}
    Z = {s: encode(vae, d.split(s)[0], ctx.device).numpy() for s in ("train", "val", "test")}
    mu_test = decode(vae, torch.as_tensor(Z["test"]), ctx.device)
    mu_train = decode(vae, torch.as_tensor(Z["train"]), ctx.device)
    resid_var_train = ((d.x_train - mu_train) ** 2).mean().item()
    report = {
        "elbo": evals,
        "test_mse_deterministic": ((d.x_test - mu_test) ** 2).mean().item(),
        "train_residual_variance": resid_var_train,
        "phase1_decoder_variance": vae.decoder_var.item(),
        "epochs_run": len(hist),
        "best_epoch": int(np.argmin([h["val_loss"] for h in hist]) + 1),
    }
    save_json(report, ctx.res("vae_eval.json"))
    ctx.logger.info(f"VAE test MSE {report['test_mse_deterministic']:.5f} | train residual variance "
                    f"{resid_var_train:.5f} (phase-1 sigma^2 = {vae.decoder_var.item():.5f})")

    plots.plot_training_curves(hist, ["train_loss", "val_loss"], ctx.fig("vae_loss"), "negative ELBO")
    plots.plot_training_curves(hist, ["train_mse", "val_mse"], ctx.fig("vae_mse"), "reconstruction MSE", logy=True)
    idx = np.concatenate([np.flatnonzero(d.y_test == k)[:4] for k in range(d.n_classes)])
    plots.plot_reconstructions(d.x_test[idx].numpy(), mu_test[idx].numpy(), d.image_shape, ctx.fig("reconstructions"),
                               n=len(idx))
    if cfg.model.latent_dim == 2:
        plots.plot_latent_scatter(Z["train"], d.y_train, d.class_names, ctx.fig("latent_train"), "train embeddings")
        plots.plot_latent_scatter(Z["test"], d.y_test, d.class_names, ctx.fig("latent_test"), "test embeddings")
        lo, hi = latent_bounds(np.concatenate(list(Z.values())), 0.05)
        plots.plot_decoder_manifold(vae.decode, lo, hi, d.image_shape, ctx.fig("decoder_manifold"), n=15,
                                    device=ctx.device)


def run_train_variance(cfg) -> None:
    ctx = setup(cfg, "train_variance")
    d = ctx.data
    vae = load_vae(ctx)
    Z_tr = encode(vae, d.x_train, ctx.device).numpy()
    vcfg = cfg.variance

    # standard VAE variance (MLP); always fitted by Gaussian NLL
    mlp = build_variance("mlp", cfg.model.latent_dim, d.D, vcfg, seed=int(cfg.seed))
    hist_mlp = fit_variance(mlp, vae, d.x_train, d.x_val, vcfg.mlp, OmegaConf.merge(vcfg, {"loss": "nll"}),
                            ctx.device, ctx.logger, name="MLP variance", seed=int(cfg.seed))
    save_variance(ctx, mlp, "variance_mlp")
    write_csv(hist_mlp, ctx.run_dir / "logs" / "variance_mlp_history.csv")

    # authors' RBF variance
    rbf = build_variance("rbf", cfg.model.latent_dim, d.D, vcfg, z_train=Z_tr, seed=int(cfg.seed))
    hist_rbf = fit_variance(rbf, vae, d.x_train, d.x_val, vcfg.rbf, vcfg, ctx.device, ctx.logger,
                            reference=mlp if vcfg.loss == "mse_to_mlp_logvar" else None,
                            name="RBF variance", seed=int(cfg.seed))
    save_variance(ctx, rbf, "variance_rbf")
    write_csv(hist_rbf, ctx.run_dir / "logs" / "variance_rbf_history.csv")
    save_json({"mlp_best_val_nll": min(h["val_nll_per_pixel"] for h in hist_mlp),
               "rbf_best_val_nll": min(h["val_nll_per_pixel"] for h in hist_rbf),
               "rbf_n_centers": rbf.n_centers, "rbf_lambdas": rbf.lambdas.cpu().numpy(),
               "rbf_centers": rbf.centers.cpu().numpy(), "loss": vcfg.loss, "latent": vcfg.latent},
              ctx.res("variance_fit.json"))
    plots.plot_training_curves(hist_mlp, ["val_nll_per_pixel"], ctx.fig("variance_mlp_val_nll"), "MLP variance")
    plots.plot_training_curves(hist_rbf, ["val_nll_per_pixel"], ctx.fig("variance_rbf_val_nll"), "RBF variance")
