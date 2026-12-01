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
from .common import batched, load_vae, save_variance, save_vae, setup, write_csv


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
    from scipy.spatial.distance import pdist
    spread = {name: float(np.median(pdist(Z["test"][d.y_test == k]))) for k, name in enumerate(d.class_names)}
    report["latent_spread_median_intra_class_distance"] = spread
    report["latent_spread_max_over_min"] = max(spread.values()) / max(min(spread.values()), 1e-12)
    if hasattr(vae.decoder_mean, "members"):   # ensemble: quality of each decoder and their disagreement
        zt = torch.as_tensor(Z["test"])
        with torch.no_grad():
            per = [((d.x_test - batched(m, zt, ctx.device)) ** 2).mean().item() for m in vae.decoder_mean.members]
            dis = batched(vae.decoder_mean.disagreement, zt, ctx.device).mean().item()
        report["ensemble"] = {"n_decoders": len(per), "test_mse_per_decoder": per,
                              "test_mse_mean_over_decoders": float(np.mean(per)),
                              "test_disagreement_per_pixel": dis}
        ctx.logger.info(f"ensemble of {len(per)} decoders: test MSE of the mean decoder "
                        f"{report['test_mse_deterministic']:.5f}, of the decoders {np.mean(per):.5f} "
                        f"[{min(per):.5f}, {max(per):.5f}], disagreement per pixel {dis:.2e}")
    save_json(report, ctx.res("vae_eval.json"))
    ctx.logger.info(f"VAE test MSE {report['test_mse_deterministic']:.5f} | train residual variance "
                    f"{resid_var_train:.5f} (phase-1 sigma^2 = {vae.decoder_var.item():.5f}) | latent spread "
                    f"max/min across classes {report['latent_spread_max_over_min']:.1f}")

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
    if vcfg.rbf.get("zeta_rule", "fixed") == "code":
        # authors' public code: zeta = 1 / alpha^2 with alpha = 1000 x the mean decoder std on the data
        with torch.no_grad():
            mean_std = mlp.std(torch.as_tensor(Z_tr, device=ctx.device)).mean().item()
        vcfg = OmegaConf.merge(vcfg, {"rbf": {"zeta": float(1.0 / (1000.0 * mean_std) ** 2)}})
        ctx.logger.info(f"zeta_rule=code: zeta = {vcfg.rbf.zeta:.3e} (mean MLP std {mean_std:.4f})")
    rbf = build_variance("rbf", cfg.model.latent_dim, d.D, vcfg, z_train=Z_tr, seed=int(cfg.seed))
    hist_rbf = fit_variance(rbf, vae, d.x_train, d.x_val, vcfg.rbf, vcfg, ctx.device, ctx.logger,
                            reference=mlp if vcfg.loss == "mse_to_mlp_logvar" else None,
                            name="RBF variance", seed=int(cfg.seed))
    save_variance(ctx, rbf, "variance_rbf")
    write_csv(hist_rbf, ctx.run_dir / "logs" / "variance_rbf_history.csv")
    save_json({"mlp_best_val_nll": min(h["val_nll_per_pixel"] for h in hist_mlp),
               "rbf_best_val_nll": min(h["val_nll_per_pixel"] for h in hist_rbf),
               "rbf_n_centers": rbf.n_centers, "rbf_lambdas": rbf.lambdas.cpu().numpy(),
               "rbf_kernel_widths": (1.0 / np.sqrt(2.0 * rbf.lambdas.cpu().numpy())),
               "rbf_zeta": float(rbf.zeta[0].item()), "rbf_bandwidth_rule": vcfg.rbf.bandwidth_rule,
               "rbf_centers": rbf.centers.cpu().numpy(), "loss": vcfg.loss, "latent": vcfg.latent},
              ctx.res("variance_fit.json"))
    plots.plot_training_curves(hist_mlp, ["val_nll_per_pixel"], ctx.fig("variance_mlp_val_nll"), "MLP variance")
    plots.plot_training_curves(hist_rbf, ["val_nll_per_pixel"], ctx.fig("variance_rbf_val_nll"), "RBF variance")
