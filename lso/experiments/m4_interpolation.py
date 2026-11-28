"""M4 - Euclidean vs Riemannian interpolations (paper Sec. 5.2, Fig. 7).

Pairs of test embeddings are drawn in four cases (25 pairs each by default):
intra-class close / far and inter-class close / far, where close / far means below the 25 % /
above the 75 % quantile of the latent Euclidean distance within that case.

Each path is decoded with the decoder mean x_t = mu(gamma(t)) at ``n_points`` points
(no sampling noise). Scores:

* ``cv_native``         CV of delta_t = ||x_{t+1} - x_t|| in the curve's own parametrisation
                        (constant-speed in its metric for geodesics, uniform for the line)
* ``cv_latent_uniform`` same after resampling both curves uniformly in latent arc length,
                        so that the comparison does not reward the time parametrisation
* ``path_length_image`` length of the decoded trajectory on a fine resampling
                        (parametrisation-invariant)
* ``length_rbf``        Riemannian length of the curve under the RBF metric
* ``min_consecutive_corr`` smallest correlation between consecutive decoded images
"""
from __future__ import annotations

import numpy as np
import torch

from ..evaluation import (autocorrelation_matrix, decoded_path_length, image_steps, interpolation_scores,
                          paired_comparison)
from ..geometry import latent_bounds, resample_polyline
from ..utils import save_json
from ..viz import plots
from .common import build_graphs, embeddings, latent_grid, load_models, manifolds_for, setup, solve_geodesics, write_csv

CASES = ["intra_close", "intra_far", "inter_close", "inter_far"]


def select_pairs(Z: np.ndarray, y: np.ndarray, n_per_case: int, q_close: float, q_far: float, seed: int,
                 n_candidates: int = 200_000) -> dict:
    rng = np.random.default_rng(seed)
    i = rng.integers(len(Z), size=n_candidates)
    j = rng.integers(len(Z), size=n_candidates)
    keep = i < j
    i, j = i[keep], j[keep]
    pairs = np.unique(np.stack([i, j], 1), axis=0)
    i, j = pairs[:, 0], pairs[:, 1]
    dist = np.linalg.norm(Z[i] - Z[j], axis=1)
    same = y[i] == y[j]
    out = {}
    for kind, mask in (("intra", same), ("inter", ~same)):
        dk = dist[mask]
        lo, hi = np.quantile(dk, q_close), np.quantile(dk, q_far)
        for case, sel in (("close", dk <= lo), ("far", dk >= hi)):
            cand = np.flatnonzero(mask)[sel]
            pick = rng.choice(cand, size=min(n_per_case, len(cand)), replace=False)
            out[f"{kind}_{case}"] = np.stack([i[pick], j[pick]], 1)
    return out


def run_m4(cfg) -> None:
    ctx = setup(cfg, "m4_interpolation")
    d, icfg, gcfg = ctx.data, cfg.interpolation, cfg.geometry.geodesic
    vae, variances = load_models(ctx)
    Z = embeddings(ctx, vae)
    Zt, yt = Z["test"], d.y_test
    pairs = select_pairs(Zt, yt, icfg.pairs_per_case, icfg.close_quantile, icfg.far_quantile, int(cfg.data.split_seed))
    methods = ["euclidean"] + list(icfg.metrics)
    mans = manifolds_for(ctx, vae, variances, ["euclidean", *icfg.metrics] if "rbf" in icfg.metrics
                         else ["euclidean", *icfg.metrics, "rbf"])
    Z_ref = np.concatenate([Z["train"], Z["val"], Z["test"]])
    graphs = build_graphs(ctx, mans, Z_ref, list(icfg.metrics))
    all_pairs = np.concatenate([pairs[c] for c in CASES])
    case_of = np.concatenate([[c] * len(pairs[c]) for c in CASES])
    A, B = Zt[all_pairs[:, 0]], Zt[all_pairs[:, 1]]
    N = int(icfg.n_points)

    curves = {"euclidean": np.stack([np.linspace(a, b, N) for a, b in zip(A, B)])}
    solver_info = {}
    for m in icfg.metrics:
        init, glen = graphs[m].initial_curves(A, B, N)
        res = solve_geodesics(mans[m], init, gcfg, ctx.device)
        curves[m] = res.curves.cpu().numpy()
        solver_info[m] = {"fraction_converged": float(res.converged.float().mean()),
                          "graph_over_optimised_median": float(np.median(glen / res.lengths.cpu().numpy()))}
        ctx.logger.info(f"[M4] {m}: {len(A)} geodesics, converged {solver_info[m]['fraction_converged']:.2f}")

    dec = lambda z: vae.decode(torch.as_tensor(z, dtype=torch.float32, device=ctx.device)).cpu().numpy()  # noqa: E731
    rows, examples = [], {}
    rbf = mans["rbf"]
    for b in range(len(A)):
        case = case_of[b]
        for m in methods:
            c = curves[m][b]
            x_native = dec(c)
            x_uniform = dec(resample_polyline(c, N))
            s_nat = interpolation_scores(x_native)
            s_uni = interpolation_scores(x_uniform)
            fine = torch.as_tensor(resample_polyline(c, icfg.n_fine), dtype=torch.float32, device=ctx.device)[None]
            with torch.no_grad():
                l_rbf = rbf.curve_length(fine).item()
            rows.append({"pair": b, "case": case, "method": m, "class_a": d.class_names[yt[all_pairs[b, 0]]],
                         "class_b": d.class_names[yt[all_pairs[b, 1]]],
                         "latent_distance": float(np.linalg.norm(A[b] - B[b])),
                         "cv_native": s_nat["cv"], "max_step_ratio_native": s_nat["max_step_ratio"],
                         "min_consecutive_corr": s_nat["min_consecutive_corr"],
                         "cv_latent_uniform": s_uni["cv"],
                         "path_length_image": decoded_path_length(vae.decode, c, icfg.n_fine, ctx.device),
                         "length_rbf": l_rbf})
            if case not in examples:
                examples[case] = b
    df = write_csv(rows, ctx.res("m4_interpolation.csv"))

    # summary and paired tests (each geodesic vs the straight line, same pairs)
    summ = df.groupby(["case", "method"])[["cv_native", "cv_latent_uniform", "path_length_image", "length_rbf",
                                           "min_consecutive_corr"]].median().reset_index()
    summ.to_csv(ctx.res("m4_summary_median.csv"), index=False)
    tests = []
    for case in CASES:
        e = df[(df.case == case) & (df.method == "euclidean")].sort_values("pair")
        for m in icfg.metrics:
            g = df[(df.case == case) & (df.method == m)].sort_values("pair")
            for s in ("cv_native", "cv_latent_uniform", "path_length_image", "length_rbf"):
                tests.append({"case": case, "method": m, "score": s, **paired_comparison(e[s].values, g[s].values)})
    write_csv(tests, ctx.res("m4_paired_tests.csv"))
    save_json({"solver": solver_info, "pairs": {c: pairs[c] for c in CASES}}, ctx.res("m4_info.json"))

    # ---------------- figures
    plots.plot_grouped_box(df, "cv_native", "case", "method", ctx.fig("m4_cv_native"), methods, CASES)
    plots.plot_grouped_box(df, "cv_latent_uniform", "case", "method", ctx.fig("m4_cv_latent_uniform"), methods, CASES)
    rel = df.copy()
    base = rel[rel.method == "euclidean"].set_index("pair")["path_length_image"]
    rel["path_length_ratio_to_euclidean"] = rel.path_length_image / rel.pair.map(base)
    plots.plot_grouped_box(rel, "path_length_ratio_to_euclidean", "case", "method",
                           ctx.fig("m4_path_length_ratio"), methods, CASES)
    background, extent = None, None
    if cfg.model.latent_dim == 2:
        lo, hi = latent_bounds(Zt, 0.15)
        G, extent = latent_grid(lo, hi, 120)
        background = rbf.log_volume(torch.as_tensor(G, device=ctx.device)).cpu().numpy().reshape(120, 120)
    for case, b in examples.items():
        strips = {m: dec(curves[m][b]) for m in methods}
        title = f"{case}: {d.class_names[yt[all_pairs[b, 0]]]} -> {d.class_names[yt[all_pairs[b, 1]]]}"
        plots.plot_interpolation_strips(strips, d.image_shape, ctx.fig(f"m4_strip_{case}"), title)
        plots.plot_autocorrelations({m: autocorrelation_matrix(strips[m]) for m in methods},
                                    ctx.fig(f"m4_autocorr_{case}"))
        plots.plot_step_profiles({m: image_steps(strips[m]) for m in methods}, ctx.fig(f"m4_steps_{case}"), title)
        if background is not None:
            idx = np.flatnonzero(case_of == case)[:8]
            plots.plot_curves_on_map(background, extent, {m: curves[m][idx] for m in ("euclidean", "rbf")},
                                     Zt, yt, ctx.fig(f"m4_curves_{case}"), case)
