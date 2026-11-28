"""M2 (Euclidean vs Riemannian clustering) and M3 (ablation of the metric).

One VAE per configuration; encoder and decoder mean are shared by the four metrics
(euclidean, pullback, vae_mlp, rbf); same subsets, same seeds, same clustering protocol.
Optional control ``euclidean_graph``: Euclidean metric clustered with the *same* graph-based
Fréchet-mean k-means as the Riemannian metrics (isolates the effect of the discretisation).

Outputs
-------
results/m2_per_subset.csv     scores, separation statistics and timings per subset and metric
results/m2_summary.csv        mean +- std over the subsets
results/m3_ablation.csv       paired differences (Delta_geometry, Delta_RBF, ...) with Wilcoxon tests
results/m2_table.tex          Table-1-like LaTeX row (Euclidean vs RBF)
results/m2_geodesic_check.json  graph vs optimised geodesic lengths (solver sanity check)
figures/m2_partitions*, m3_distance_distributions, m2_scores_*
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..evaluation import mean_std, normalized_pair_distances, paired_comparison
from ..geometry import GeodesicGraph, LatentManifold, latent_bounds
from ..utils import Timer, save_json
from ..viz import plots
from .common import (SCORES, build_graphs, embeddings, evaluate_subsets, latent_grid, load_models, manifolds_for,
                     setup, solve_geodesics, write_csv)

ABLATIONS = [  # (name, reference metric, compared metric)
    ("geometry (pullback - euclidean)", "euclidean", "pullback"),
    ("MLP variance (vae_mlp - pullback)", "pullback", "vae_mlp"),
    ("RBF variance (rbf - pullback)", "pullback", "rbf"),
    ("RBF vs MLP (rbf - vae_mlp)", "vae_mlp", "rbf"),
    ("total (rbf - euclidean)", "euclidean", "rbf"),
    ("graph discretisation (euclidean_graph - euclidean)", "euclidean", "euclidean_graph"),
]


def geodesic_check(manifold: LatentManifold, graph: GeodesicGraph, Z: np.ndarray, n_pairs: int, gcfg, seed: int,
                   device) -> dict:
    """Compare graph distances with continuously optimised geodesics on random pairs."""
    rng = np.random.default_rng(seed)
    i = rng.integers(len(Z), size=n_pairs)
    j = rng.integers(len(Z), size=n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    init, glen = graph.initial_curves(Z[i], Z[j], gcfg.n_points)
    with Timer() as t:
        res = solve_geodesics(manifold, init, gcfg, device)
    straight = torch.as_tensor(np.stack([np.linspace(a, b, 200) for a, b in zip(Z[i], Z[j])]),
                               dtype=torch.float32, device=device)
    with torch.no_grad():
        s_len = manifold.curve_length(straight).cpu().numpy()
    opt = res.lengths.cpu().numpy()
    rel_gap = (glen - opt) / np.maximum(opt, 1e-12)
    return {"n_pairs": int(len(i)), "graph_over_optimised_median": float(np.median(glen / opt)),
            "graph_over_optimised_p90": float(np.percentile(glen / opt, 90)),
            "relative_gap_mean": float(rel_gap.mean()),
            "straight_over_optimised_median": float(np.median(s_len / opt)),
            "fraction_converged": float(res.converged.float().mean().item()),
            "max_iter_used": int(res.n_iter), "time_s": t.elapsed,
            "spearman_graph_vs_optimised": float(pd.Series(glen).corr(pd.Series(opt), method="spearman"))}


def run_m2_m3(cfg) -> None:
    ctx = setup(cfg, "m2_m3_clustering")
    d, ccfg = ctx.data, cfg.clustering
    vae, variances = load_models(ctx)
    Z = embeddings(ctx, vae)
    split = ccfg.eval_split
    Zs, ys = Z[split], d.split(split)[1]
    subsets = d.subsets(split, ccfg.n_subsets, ccfg.per_class, seed=cfg.data.split_seed)
    metric_names = list(cfg.geometry.metrics)
    mans = manifolds_for(ctx, vae, variances, [m for m in metric_names])
    Z_ref = np.concatenate([Z["train"], Z["val"], Z["test"]])
    graph_names = [m for m in metric_names if m != "euclidean"]
    if ccfg.euclidean_graph_control:
        mans["euclidean_graph"] = LatentManifold("euclidean_graph", int(cfg.model.latent_dim))
        graph_names.append("euclidean_graph")
    graphs = build_graphs(ctx, mans, Z_ref, graph_names)
    all_metrics = metric_names + (["euclidean_graph"] if ccfg.euclidean_graph_control else [])

    rows, first = evaluate_subsets(all_metrics, graphs, Zs, ys, subsets, ccfg, int(cfg.seed))
    for r in rows:
        r["config"], r["split"], r["latent_dim"], r["seed"] = cfg.name, split, int(cfg.model.latent_dim), int(cfg.seed)
    df = write_csv(rows, ctx.res("m2_per_subset.csv"))
    cols = SCORES + ["ratio_inter_intra", "auc_inter_gt_intra", "time_s"]
    summary = mean_std(df, ["metric"], cols)
    summary["config"], summary["latent_dim"], summary["seed"] = cfg.name, int(cfg.model.latent_dim), int(cfg.seed)
    summary.to_csv(ctx.res("m2_summary.csv"), index=False)
    for _, r in summary.iterrows():
        ctx.logger.info(f"[M2] {r.metric:15s} F={100 * r.f_measure_mean:5.2f}±{100 * r.f_measure_std:4.2f} "
                        f"ARI={r.ari_mean:.3f}±{r.ari_std:.3f} NMI={r.nmi_mean:.3f} R={r.ratio_inter_intra_mean:.2f}")

    # ---------------- M3: paired ablation over the same subsets
    abl = []
    for name, ref, cmp in ABLATIONS:
        if ref not in all_metrics or cmp not in all_metrics:
            continue
        a = df[df.metric == ref].sort_values("subset")
        b = df[df.metric == cmp].sort_values("subset")
        for s in SCORES + ["ratio_inter_intra"]:
            abl.append({"comparison": name, "reference": ref, "compared": cmp, "score": s,
                        **paired_comparison(a[s].values, b[s].values)})
    write_csv(abl, ctx.res("m3_ablation.csv"))

    # ---------------- Table-1-like LaTeX row (Euclidean vs RBF, F-measure in %, ARI)
    def ms(metric, score, scale=100.0, digits=2):
        r = summary[summary.metric == metric].iloc[0]
        return f"{scale * r[score + '_mean']:.{digits}f} $\\pm$ {scale * r[score + '_std']:.{digits}f}"

    if "rbf" in all_metrics and "euclidean" in all_metrics:
        gain = 100 * (summary[summary.metric == "rbf"].f_measure_mean.iloc[0]
                      - summary[summary.metric == "euclidean"].f_measure_mean.iloc[0])
        line = (f"{cfg.name} & {ms('euclidean', 'f_measure')} & {ms('rbf', 'f_measure')} & {gain:+.2f} & "
                f"{ms('euclidean', 'ari', 1, 3)} & {ms('rbf', 'ari', 1, 3)} \\\\")
        ctx.res("m2_table.tex").write_text(line + "\n")

    # ---------------- geodesic solver sanity check
    if ccfg.check_geodesics.n_pairs > 0:
        Z0 = Zs[subsets[0]]
        checks = {}
        for m in graph_names:
            if m == "euclidean_graph":
                continue
            checks[m] = geodesic_check(mans[m], graphs[m], Z0, ccfg.check_geodesics.n_pairs, cfg.geometry.geodesic,
                                       int(cfg.seed), ctx.device)
            ctx.logger.info(f"[geodesics] {m}: graph/optimised median {checks[m]['graph_over_optimised_median']:.3f}, "
                            f"straight/optimised {checks[m]['straight_over_optimised_median']:.3f}, "
                            f"converged {checks[m]['fraction_converged']:.2f}")
        checks["graph_build_time_s"] = {m: g.build_time for m, g in graphs.items()}
        save_json(checks, ctx.res("m2_geodesic_check.json"))

    # ---------------- figures (subset 0)
    Z0, y0 = Zs[subsets[0]], ys[subsets[0]]
    if cfg.model.latent_dim == 2:
        background = None
        if "rbf" in mans:
            lo, hi = latent_bounds(Z0, 0.05)
            G, extent = latent_grid(lo, hi, 120)
            background = (mans["rbf"].log_volume(torch.as_tensor(G, device=ctx.device)).cpu().numpy().reshape(120, 120),
                          extent)
        main = {m: first[m]["labels"] for m in ("euclidean", "rbf") if m in first}
        plots.plot_partitions(Z0, y0, main, d.class_names, ctx.fig("m2_partitions"),
                              {m: first[m]["scores"] for m in first}, background)
        plots.plot_partitions(Z0, y0, {m: first[m]["labels"] for m in metric_names if m in first}, d.class_names,
                              ctx.fig("m2_partitions_all_metrics"), {m: first[m]["scores"] for m in first})
    plots.plot_distance_distributions({m: normalized_pair_distances(first[m]["D"], y0) for m in metric_names},
                                      ctx.fig("m3_distance_distributions"))
    for s in ("ari", "f_measure"):
        plots.plot_metric_bars(summary, s, ctx.fig(f"m2_scores_{s}"), all_metrics)
