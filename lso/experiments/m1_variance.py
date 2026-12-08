"""Evaluate and compare MLP and RBF decoder variance estimates."""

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

    resid_train = None

    for split in ("train", "val", "test"):
        x, _ = d.split(split)
        z = torch.as_tensor(Z[split])
        mu = batched(vae.decode, z, ctx.device)

        if split == "train":
            resid_train = ((x - mu) ** 2).mean().item()

        rep = {
            name: variance_report(
                x, mu, batched(net.variance, z, ctx.device)
            )
            for name, net in variances.items()
        }

        rep["constant_phase1"] = constant_variance_report(
            x, mu, vae.decoder_var.item()
        )
        rep["constant_ml_train"] = constant_variance_report(
            x, mu, resid_train
        )

        results["splits"][split] = rep

        ctx.logger.info(
            f"[M1] {split}: "
            f"NLL/pixel MLP {rep['mlp']['nll_per_pixel']:.4f} | "
            f"RBF {rep['rbf']['nll_per_pixel']:.4f} | "
            f"const {rep['constant_ml_train']['nll_per_pixel']:.4f}"
        )

    plots.plot_reliability(
        {
            "MLP": results["splits"]["test"]["mlp"],
            "RBF": results["splits"]["test"]["rbf"],
        },
        ctx.fig("m1_reliability"),
    )

    if cfg.m1.ood_per_class > 0:
        raw = load_raw(
            cfg.dataset.name,
            cfg.dataset.root,
            cfg.dataset.get("download", True),
        )

        ood = sample_out_of_distribution(
            raw,
            d.class_names,
            cfg.m1.ood_per_class,
            cfg.data.split_seed,
        )

        rbf = variances["rbf"]
        widths = 1.0 / torch.sqrt(2.0 * rbf.lambdas.cpu())

        def per_image(z):
            dist = torch.cdist(z, rbf.centers.cpu())
            nn = dist.argmin(1)
            ratio = dist.gather(1, nn[:, None])[:, 0] / widths[nn]

            v = {
                n: batched(net.variance, z, ctx.device).mean(1)
                for n, net in variances.items()
            }

            return v, ratio, dist.min(1).values

        z_in = torch.as_tensor(Z["test"])
        v_in, ratio_in, dist_in = per_image(z_in)

        thresholds = {
            n: 10.0 * v.median().item()
            for n, v in v_in.items()
        }

        results["in_distribution"] = {
            "median_image_variance": {
                n: v.median().item() for n, v in v_in.items()
            },
            "median_dist_to_nearest_rbf_center": dist_in.median().item(),
            "median_dist_in_kernel_widths": ratio_in.median().item(),
            "rbf_kernel_width": {
                "median": widths.median().item(),
                "min": widths.min().item(),
                "max": widths.max().item(),
            },
        }

        for cname, x in ood.items():
            z = batched(lambda t: vae.encode(t)[0], x, ctx.device)
            mu = batched(vae.decode, z, ctx.device)
            v_img, ratio, dist = per_image(z)

            entry = {
                "mse": ((x - mu) ** 2).mean().item(),
                "median_dist_to_nearest_rbf_center": dist.median().item(),
                "median_dist_in_kernel_widths": ratio.median().item(),
            }

            for name, net in variances.items():
                rep = variance_report(
                    x, mu, batched(net.variance, z, ctx.device)
                )

                entry[name] = {
                    k: rep[k]
                    for k in (
                        "nll_per_pixel",
                        "mean_variance",
                        "mean_standardized_sq_residual",
                        "spearman_var_vs_r2",
                    )
                }

                entry[name]["median_image_variance"] = (
                    v_img[name].median().item()
                )

                entry[name]["fraction_flagged"] = (
                    (v_img[name] > thresholds[name]).float().mean().item()
                )

            results["ood"][cname] = entry

            ctx.logger.info(
                f"[M1] OOD {cname}: "
                f"flagged by RBF {entry['rbf']['fraction_flagged']:.2f}, "
                f"by MLP {entry['mlp']['fraction_flagged']:.2f} | "
                f"distance to nearest centre "
                f"{entry['median_dist_in_kernel_widths']:.2f} kernel widths "
                f"(in-distribution "
                f"{results['in_distribution']['median_dist_in_kernel_widths']:.2f})"
            )

    if cfg.model.latent_dim == 2:
        lo, hi = latent_bounds(
            np.concatenate(list(Z.values())), cfg.m1.margin
        )

        G, extent = latent_grid(lo, hi, cfg.m1.grid_resolution)
        res = cfg.m1.grid_resolution
        g = torch.as_tensor(G, device=ctx.device)
        mans = manifolds_for(ctx, vae, variances)

        maps = {}

        with torch.no_grad():
            for name, net in variances.items():
                maps[f"var_{name}"] = (
                    batched(net.variance, g, ctx.device).mean(1).numpy()
                )

        jn_mlp = mans["vae_mlp"].jacobian_norms(g)
        jn_rbf = mans["rbf"].jacobian_norms(g)

        maps["jmu2"] = jn_mlp["jmu2"].cpu().numpy()
        maps["jsigma2_mlp"] = jn_mlp["jsigma2"].cpu().numpy()
        maps["jsigma2_rbf"] = jn_rbf["jsigma2"].cpu().numpy()

        for name in ("pullback", "vae_mlp", "rbf"):
            maps[f"logvol_{name}"] = (
                mans[name].log_volume(g).cpu().numpy()
            )

        maps = {k: v.reshape(res, res) for k, v in maps.items()}

        np.savez_compressed(
            ctx.res("m1_maps.npz"),
            extent=np.asarray(extent),
            **maps,
        )

        def L(a):
            return np.log10(np.maximum(a, 1e-30))

        zall, yall = Z["train"], d.y_train

        plots.plot_latent_maps(
            {
                "log10 mean $\\sigma^2$ - MLP": L(maps["var_mlp"]),
                "log10 mean $\\sigma^2$ - RBF": L(maps["var_rbf"]),
            },
            extent,
            zall,
            yall,
            d.class_names,
            ctx.fig("m1_variance_maps"),
            ncols=2,
            shared=[[
                "log10 mean $\\sigma^2$ - MLP",
                "log10 mean $\\sigma^2$ - RBF",
            ]],
        )

        plots.plot_latent_maps(
            {
                "log10 $\\|J_\\mu\\|_F^2$": L(maps["jmu2"]),
                "log10 $\\|J_\\sigma\\|_F^2$ - MLP": L(maps["jsigma2_mlp"]),
                "log10 $\\|J_\\sigma\\|_F^2$ - RBF": L(maps["jsigma2_rbf"]),
            },
            extent,
            zall,
            yall,
            d.class_names,
            ctx.fig("m1_jacobian_maps"),
            ncols=3,
        )

        plots.plot_latent_maps(
            {
                "log $\\sqrt{\\det M}$ - pullback": maps["logvol_pullback"],
                "log $\\sqrt{\\det M}$ - standard VAE": maps["logvol_vae_mlp"],
                "log $\\sqrt{\\det M}$ - RBF": maps["logvol_rbf"],
            },
            extent,
            zall,
            yall,
            d.class_names,
            ctx.fig("m1_volume_maps"),
            ncols=3,
        )

    save_json(results, ctx.res("m1_variance.json"))