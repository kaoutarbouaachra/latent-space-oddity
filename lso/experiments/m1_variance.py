"""M1 - Does the RBF network give a more meaningful decoder variance than a standard MLP?

Outputs
-------
figures/m1_variance_maps     mean per-pixel variance (1/D) sum_j sigma_j^2(z), MLP vs RBF (log10)
figures/m1_jacobian_maps     ||J_mu||_F^2, ||J_sigma||_F^2 (MLP, RBF)  (log10)
figures/m1_volume_maps       log sqrt(det M(z)) for pullback / standard VAE / RBF metrics
figures/m1_reliability       calibration of sigma^2 against squared residuals (test)
results/m1_variance.json     NLL per pixel, calibration, OOD classes
results/m1_maps.npz          the raw grids (for custom figures)
"""
from __future__ import annotations

import numpy as np
import torch

from ..data import load_raw, sample_out_of_distribution
from ..evaluation import constant_variance_report, variance_report
from ..geometry import latent_bounds
from ..utils import save_json
from ..viz import plots
from .common import batched, embeddings, latent_grid, load_models, manifolds_for, setup


def run_m1(cfg) -> None:
    ctx = setup(cfg, "m1_variance")
    d = ctx.data
    vae, variances = load_models(ctx)
    Z = embeddings(ctx, vae)
    results = {"splits": {}, "ood": {}}

    # ---------------- quantitative: NLL and calibration on held-out images
    resid_train = None
    for split in ("train", "val", "test"):
        x, _ = d.split(split)
        z = torch.as_tensor(Z[split])
        mu = batched(vae.decode, z, ctx.device)
        if split == "train":
            resid_train = ((x - mu) ** 2).mean().item()
        rep = {name: variance_report(x, mu, batched(net.variance, z, ctx.device)) for name, net in variances.items()}
        rep["constant_phase1"] = constant_variance_report(x, mu, vae.decoder_var.item())
        rep["constant_ml_train"] = constant_variance_report(x, mu, resid_train)
        results["splits"][split] = rep
        ctx.logger.info(f"[M1] {split}: NLL/pixel MLP {rep['mlp']['nll_per_pixel']:.4f} | RBF "
                        f"{rep['rbf']['nll_per_pixel']:.4f} | const {rep['constant_ml_train']['nll_per_pixel']:.4f}")
    plots.plot_reliability({"MLP": results["splits"]["test"]["mlp"], "RBF": results["splits"]["test"]["rbf"]},
                           ctx.fig("m1_reliability"))

    # ---------------- out-of-distribution classes (images never seen by the VAE)
    if cfg.m1.ood_per_class > 0:
        extra = dict(cfg.dataset.get("synthetic", {})) if cfg.dataset.name == "synthetic" else {}
        raw = load_raw(cfg.dataset.name, cfg.dataset.root, cfg.dataset.get("download", True), **extra)
        pool = "test" if "test" in set(np.unique(raw.pool)) else None
        ood = sample_out_of_distribution(raw, d.class_names, cfg.m1.ood_per_class, cfg.data.split_seed, pool)
        rbf = variances["rbf"]
        for cname, x in ood.items():
            z = batched(lambda t: vae.encode(t)[0], x, ctx.device)
            mu = batched(vae.decode, z, ctx.device)
            dist_c = torch.cdist(z, rbf.centers.cpu()).min(1).values
            entry = {}
            for name, net in variances.items():
                var = batched(net.variance, z, ctx.device)
                rep = variance_report(x, mu, var)
                entry[name] = {k: rep[k] for k in ("nll_per_pixel", "mean_variance", "mean_standardized_sq_residual",
                                                   "spearman_var_vs_r2")}
            entry["mse"] = ((x - mu) ** 2).mean().item()
            entry["mean_dist_to_nearest_rbf_center"] = dist_c.mean().item()
            results["ood"][cname] = entry
        z_in = torch.as_tensor(Z["test"])
        results["in_distribution_mean_dist_to_nearest_rbf_center"] = torch.cdist(z_in, rbf.centers.cpu()).min(1).values.mean().item()

    # ---------------- latent maps (d = 2 only)
    if cfg.model.latent_dim == 2:
        lo, hi = latent_bounds(np.concatenate(list(Z.values())), cfg.m1.margin)
        G, extent = latent_grid(lo, hi, cfg.m1.grid_resolution)
        res = cfg.m1.grid_resolution
        g = torch.as_tensor(G, device=ctx.device)
        mans = manifolds_for(ctx, vae, variances)
        maps = {}
        with torch.no_grad():
            for name, net in variances.items():
                maps[f"var_{name}"] = batched(net.variance, g, ctx.device).mean(1).numpy()
        jn_mlp = mans["vae_mlp"].jacobian_norms(g)
        jn_rbf = mans["rbf"].jacobian_norms(g)
        maps["jmu2"] = jn_mlp["jmu2"].cpu().numpy()
        maps["jsigma2_mlp"] = jn_mlp["jsigma2"].cpu().numpy()
        maps["jsigma2_rbf"] = jn_rbf["jsigma2"].cpu().numpy()
        for name in ("pullback", "vae_mlp", "rbf"):
            maps[f"logvol_{name}"] = mans[name].log_volume(g).cpu().numpy()
        maps = {k: v.reshape(res, res) for k, v in maps.items()}
        np.savez_compressed(ctx.res("m1_maps.npz"), extent=np.asarray(extent), **maps)

        L = lambda a: np.log10(np.maximum(a, 1e-30))  # noqa: E731
        zall, yall = Z["train"], d.y_train
        plots.plot_latent_maps({"log10 mean $\\sigma^2$ - MLP": L(maps["var_mlp"]),
                                "log10 mean $\\sigma^2$ - RBF": L(maps["var_rbf"])},
                               extent, zall, yall, d.class_names, ctx.fig("m1_variance_maps"), ncols=2,
                               shared=[["log10 mean $\\sigma^2$ - MLP", "log10 mean $\\sigma^2$ - RBF"]])
        plots.plot_latent_maps({"log10 $\\|J_\\mu\\|_F^2$": L(maps["jmu2"]),
                                "log10 $\\|J_\\sigma\\|_F^2$ - MLP": L(maps["jsigma2_mlp"]),
                                "log10 $\\|J_\\sigma\\|_F^2$ - RBF": L(maps["jsigma2_rbf"])},
                               extent, zall, yall, d.class_names, ctx.fig("m1_jacobian_maps"), ncols=3)
        plots.plot_latent_maps({"log $\\sqrt{\\det M}$ - pullback": maps["logvol_pullback"],
                                "log $\\sqrt{\\det M}$ - standard VAE": maps["logvol_vae_mlp"],
                                "log $\\sqrt{\\det M}$ - RBF": maps["logvol_rbf"]},
                               extent, zall, yall, d.class_names, ctx.fig("m1_volume_maps"), ncols=3)
    save_json(results, ctx.res("m1_variance.json"))
