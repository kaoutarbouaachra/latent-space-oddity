"""Evaluate the sensitivity of the RBF geometry to its hyperparameters."""

from __future__ import annotations

import numpy as np

from ..geometry import build_graph
from ..models import RBFVariance
from ..training import decode, encode, fit_variance, variance_nll
from ..utils import save_json
from ..viz import plots
from .common import (
    SCORES, embeddings, evaluate_subsets,
    load_vae, manifolds_for, setup, write_csv,
)


def run_m5(cfg) -> None:
    ctx = setup(cfg, "m5_sensitivity")
    d, scfg, vcfg = ctx.data, cfg.sensitivity, cfg.variance

    vae = load_vae(ctx)
    Z = embeddings(ctx, vae)
    Z_ref = np.concatenate([Z["train"], Z["val"], Z["test"]])

    m_va = encode(vae, d.x_val, ctx.device)
    m_te = encode(vae, d.x_test, ctx.device)

    mu_va = decode(vae, m_va, ctx.device)
    mu_te = decode(vae, m_te, ctx.device)

    per_val = d.y_val.tolist().count(0) // scfg.eval_val_subsets

    val_subsets = d.subsets(
        "val", scfg.eval_val_subsets, per_val,
        seed=cfg.data.split_seed,
    )

    test_subsets = d.subsets(
        "test", scfg.eval_test_subsets, cfg.clustering.per_class,
        seed=cfg.data.split_seed,
    )

    base = {
        "n_centers": int(vcfg.rbf.n_centers),
        "a": float(vcfg.rbf.a),
        "zeta": float(vcfg.rbf.zeta),
    }

    settings = [
        ("n_centers", {**base, "n_centers": int(k)})
        for k in scfg.n_centers
    ]

    settings += [
        ("a", {**base, "a": float(a)})
        for a in scfg.a
    ]

    settings += [
        ("zeta", {**base, "zeta": float(z)})
        for z in scfg.get("zeta", [])
    ]

    rows = []

    for param, s in settings:
        ctx.logger.info(
            f"[M5] {param}: K={s['n_centers']} "
            f"a={s['a']} zeta={s['zeta']:.1e}"
        )

        rbf = RBFVariance.from_embeddings(
            Z["train"],
            d.D,
            s["n_centers"],
            s["a"],
            s["zeta"],
            vcfg.min_var,
            vcfg.rbf.parametrization,
            vcfg.rbf.bandwidth_rule,
            int(cfg.seed),
            vcfg.rbf.kmeans_n_init,
        )

        fit_variance(
            rbf, vae, d.x_train, d.x_val,
            vcfg.rbf, vcfg, ctx.device, None,
            name="RBF", seed=int(cfg.seed),
        )

        rbf.eval()

        for p in rbf.parameters():
            p.requires_grad_(False)

        man = manifolds_for(
            ctx, vae, {"rbf": rbf, "mlp": rbf}, ["rbf"]
        )["rbf"]

        graph = build_graph(
            man, Z_ref, cfg.geometry.graph, ctx.device
        )

        row = {
            "param": param,
            **s,
            "val_nll_per_pixel": variance_nll(
                rbf, m_va, d.x_val, mu_va, ctx.device
            ),
            "test_nll_per_pixel": variance_nll(
                rbf, m_te, d.x_test, mu_te, ctx.device
            ),
        }

        for split, subsets in (
            ("val", val_subsets),
            ("test", test_subsets),
        ):
            r, _ = evaluate_subsets(
                ["rbf"],
                {"rbf": graph},
                Z[split],
                d.split(split)[1],
                subsets,
                cfg.clustering,
                int(cfg.seed),
                keep_first=False,
            )

            for sc in SCORES + ["ratio_inter_intra"]:
                vals = np.array([x[sc] for x in r])

                row[f"{split}_{sc}_mean"] = float(vals.mean())
                row[f"{split}_{sc}_std"] = (
                    float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                )

        rows.append(row)

        ctx.logger.info(
            f"[M5] val NLL {row['val_nll_per_pixel']:.4f} | "
            f"val ARI {row['val_ari_mean']:.3f} | "
            f"test ARI {row['test_ari_mean']:.3f}"
        )

    df = write_csv(rows, ctx.res("m5_sensitivity.csv"))

    selection = {}

    for param in df.param.unique():
        sub = df[df.param == param]

        selection[param] = {
            "by_val_nll": sub.loc[
                sub.val_nll_per_pixel.idxmin(), param
            ].item(),
            "by_val_ari": sub.loc[
                sub.val_ari_mean.idxmax(), param
            ].item(),
        }

        view = sub.rename(
            columns={
                f"test_{s}_mean": f"{s}_mean"
                for s in ("ari", "f_measure")
            } | {
                f"test_{s}_std": f"{s}_std"
                for s in ("ari", "f_measure")
            }
        )

        log_base = 10 if param == "zeta" else 2

        plots.plot_sensitivity(
            view, param, ["ari", "f_measure"],
            ctx.fig(f"m5_{param}_clustering"),
            base=log_base,
        )

        plots.plot_sensitivity(
            sub, param, ["val_nll_per_pixel"],
            ctx.fig(f"m5_{param}_nll"),
            base=log_base,
        )

    save_json(selection, ctx.res("m5_selection.json"))