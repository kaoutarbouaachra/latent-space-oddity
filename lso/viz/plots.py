"""Figures (sober style, saved as PDF + PNG)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "image.cmap": "viridis",
})
CLASS_COLORS = plt.get_cmap("tab10").colors
METRIC_LABELS = {"euclidean": "Euclidean", "pullback": "Pullback $J_\\mu^\\top J_\\mu$",
                 "vae_mlp": "Standard VAE (MLP $\\sigma$)", "rbf": "RBF $\\sigma$ (authors)",
                 "euclidean_graph": "Euclidean (graph control)", "ref_pixels": "Pixels (reference)",
                 "ref_pca50": "PCA-50 (reference)", "ref_pca2": "PCA-2 (reference)",
                 "ensemble": "Ensemble $\\mathbb{E}_s[J_s^\\top J_s]$",
                 "ensemble_mc256": "Ensemble, code estimator (256 pts)",
                 "ensemble_mc4096": "Ensemble, code estimator (4096 pts)"}


def geometry_label(key: str) -> str:
    """Label of a metric name or of a "config:metric" key (M6)."""
    if ":" in key:
        cfg, m = key.split(":", 1)
        return f"{cfg}: {METRIC_LABELS.get(m, m)}"
    return METRIC_LABELS.get(key, key)


def save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kw in ((".pdf", {}), (".png", {"dpi": 150})):
        target = path.with_suffix(suffix)
        tmp = target.with_name(f".{target.stem}.{os.getpid()}.tmp{suffix}")
        fig.savefig(tmp, **kw)
        os.replace(tmp, target)
    plt.close(fig)


def to_image(x: np.ndarray, image_shape) -> np.ndarray:
    C, H, W = image_shape
    img = np.asarray(x).reshape(C, H, W)
    return img[0] if C == 1 else np.clip(img.transpose(1, 2, 0), 0, 1)


def _imshow(ax, x, image_shape):
    img = to_image(x, image_shape)
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# --------------------------------------------------------------------------------------
# VAE checks
# --------------------------------------------------------------------------------------


def plot_training_curves(history: Sequence[dict], keys: Sequence[str], path: Path, title: str = "", logy=False):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ep = [h["epoch"] for h in history]
    for k in keys:
        ax.plot(ep, [h[k] for h in history], label=k.replace("_", " "), lw=1.2)
    ax.set_xlabel("epoch")
    ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    ax.legend(frameon=False)
    save(fig, path)


def plot_reconstructions(x: np.ndarray, x_rec: np.ndarray, image_shape, path: Path, n: int = 12):
    n = min(n, len(x))
    fig, axes = plt.subplots(2, n, figsize=(n * 0.8, 1.8))
    for i in range(n):
        _imshow(axes[0, i], x[i], image_shape)
        _imshow(axes[1, i], x_rec[i], image_shape)
    axes[0, 0].set_ylabel("data", rotation=0, ha="right", va="center")
    axes[1, 0].set_ylabel("recon.", rotation=0, ha="right", va="center")
    save(fig, path)


def scatter_classes(ax, Z, y, class_names, s=4, alpha=0.7, legend=True):
    for k, name in enumerate(class_names):
        m = y == k
        ax.scatter(Z[m, 0], Z[m, 1], s=s, alpha=alpha, color=CLASS_COLORS[k % 10], label=name, lw=0)
    if legend:
        ax.legend(frameon=False, markerscale=3, loc="best")
    ax.set_aspect("equal", adjustable="box")


def plot_latent_scatter(Z: np.ndarray, y: np.ndarray, class_names, path: Path, title: str = ""):
    fig, ax = plt.subplots(figsize=(4, 4))
    scatter_classes(ax, Z, y, class_names)
    ax.set_title(title)
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    save(fig, path)


@torch.no_grad()
def plot_decoder_manifold(decode_fn: Callable, lo, hi, image_shape, path: Path, n: int = 15, device="cpu"):
    xs = np.linspace(lo[0], hi[0], n)
    ys = np.linspace(hi[1], lo[1], n)
    grid = np.array([[x, y] for y in ys for x in xs], dtype=np.float32)
    imgs = decode_fn(torch.as_tensor(grid, device=device)).cpu().numpy()
    fig, axes = plt.subplots(n, n, figsize=(n * 0.45, n * 0.45))
    for i, ax in enumerate(axes.ravel()):
        _imshow(ax, imgs[i], image_shape)
    fig.subplots_adjust(wspace=0.02, hspace=0.02)
    save(fig, path)


# --------------------------------------------------------------------------------------
# M1 maps
# --------------------------------------------------------------------------------------


def plot_latent_maps(maps: Dict[str, np.ndarray], extent, Z: np.ndarray, y: np.ndarray, class_names,
                     path: Path, ncols: int = 3, log: Optional[Dict[str, bool]] = None, shared: Sequence[Sequence[str]] = ()):
    """Heat maps on a latent grid (array (res, res) indexed [i_x, i_y]) with embeddings overlaid.
    ``shared`` lists groups of map names that must share the same colour scale."""
    names = list(maps)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.0 * nrows), squeeze=False, layout="constrained")
    vlims = {}
    for group in shared:
        vals = np.concatenate([np.ravel(maps[g]) for g in group if g in maps])
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        for g in group:
            vlims[g] = (np.percentile(vals, 1), np.percentile(vals, 99))
    for ax, name in zip(axes.ravel(), names):
        A = np.where(np.isfinite(maps[name]), maps[name], np.nan)
        vmin, vmax = vlims.get(name, (np.nanpercentile(A, 1), np.nanpercentile(A, 99)))
        im = ax.imshow(A.T, origin="lower", extent=extent, aspect="auto", vmin=vmin, vmax=vmax)
        ax.scatter(Z[:, 0], Z[:, 1], s=1.0, c=[CLASS_COLORS[k % 10] for k in y], alpha=0.35, lw=0)
        ax.set_title(name)
        fig.colorbar(im, ax=ax, shrink=0.85)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    save(fig, path)


def plot_reliability(reports: Dict[str, dict], path: Path):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    lo, hi = np.inf, -np.inf
    for name, rep in reports.items():
        p = np.asarray(rep["reliability"]["predicted_variance"])
        e = np.asarray(rep["reliability"]["residual_variance"])
        ax.loglog(p, e, marker="o", ms=3, lw=1.2, label=name)
        lo, hi = min(lo, np.nanmin(p), np.nanmin(e)), max(hi, np.nanmax(p), np.nanmax(e))
    ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, ls="--", label="calibrated")
    ax.set_xlabel("predicted variance $\\sigma^2(z)$ (bin mean)")
    ax.set_ylabel("residual variance $r^2$ (bin mean)")
    ax.legend(frameon=False)
    save(fig, path)


# --------------------------------------------------------------------------------------
# M2 / M3
# --------------------------------------------------------------------------------------


def _decision_regions(ax, Z, labels, lo, hi, k=7, res=200):
    xs, ys = np.linspace(lo[0], hi[0], res), np.linspace(lo[1], hi[1], res)
    X, Y = np.meshgrid(xs, ys)
    clf = KNeighborsClassifier(n_neighbors=min(k, len(Z))).fit(Z, labels)
    P = clf.predict(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
    cmap = matplotlib.colors.ListedColormap([CLASS_COLORS[i % 10] for i in range(int(labels.max()) + 1)])
    ax.contourf(X, Y, P, levels=np.arange(-0.5, labels.max() + 1), cmap=cmap, alpha=0.15)


def _align(y_true, y_pred):
    """Permute cluster ids to best match the classes (colours comparable across panels)."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics.cluster import contingency_matrix

    C = contingency_matrix(y_true, y_pred)
    r, c = linear_sum_assignment(-C)
    mapping = {cl: cls for cls, cl in zip(r, c)}
    nxt = C.shape[0]
    out = np.empty_like(y_pred)
    for cl in np.unique(y_pred):
        if cl not in mapping:
            mapping[cl] = nxt
            nxt += 1
        out[y_pred == cl] = mapping[cl]
    return out


def plot_partitions(Z: np.ndarray, y_true: np.ndarray, partitions: Dict[str, np.ndarray], class_names, path: Path,
                    scores: Optional[Dict[str, dict]] = None, background: Optional[tuple] = None):
    """Equivalent of the paper's Fig. 6: same coordinates in every panel, only the partition changes.
    Decision regions: 7-NN classifier on the partition (as in the paper)."""
    panels = {"True labels": y_true, **{METRIC_LABELS.get(k, k): _align(y_true, v) for k, v in partitions.items()}}
    lo, hi = Z.min(0) - 0.05 * np.ptp(Z, 0), Z.max(0) + 0.05 * np.ptp(Z, 0)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.0), squeeze=False)
    for ax, (title, lab) in zip(axes[0], panels.items()):
        if background is not None:
            A, extent = background
            ax.imshow(A.T, origin="lower", extent=extent, aspect="auto", cmap="Greys", alpha=0.35)
        _decision_regions(ax, Z, lab, lo, hi)
        names = class_names if title == "True labels" else [f"cluster {i}" for i in range(int(lab.max()) + 1)]
        scatter_classes(ax, Z, lab, names, s=6, alpha=0.9, legend=False)
        key = [k for k in partitions if METRIC_LABELS.get(k, k) == title]
        if scores and key and key[0] in scores:
            s = scores[key[0]]
            title += f"\nF={100 * s['f_measure']:.1f}  ARI={s['ari']:.2f}"
        ax.set_title(title)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xticks([])
        ax.set_yticks([])
    save(fig, path)


def plot_distance_distributions(dists: Dict[str, tuple], path: Path):
    fig, axes = plt.subplots(1, len(dists), figsize=(2.8 * len(dists), 2.4), squeeze=False, sharey=False)
    for ax, (name, (intra, inter)) in zip(axes[0], dists.items()):
        bins = np.linspace(0, np.percentile(np.concatenate([intra, inter]), 99.5), 50)
        ax.hist(intra, bins=bins, density=True, alpha=0.6, label="intra-class", color="#4C72B0")
        ax.hist(inter, bins=bins, density=True, alpha=0.6, label="inter-class", color="#C44E52")
        ax.set_title(METRIC_LABELS.get(name, name))
        ax.set_xlabel("distance / median")
    axes[0, 0].legend(frameon=False)
    save(fig, path)


def plot_metric_bars(summary, score: str, path: Path, order: Sequence[str]):
    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    rows = [summary[summary.metric == m].iloc[0] for m in order if (summary.metric == m).any()]
    xs = np.arange(len(rows))
    ax.bar(xs, [r[f"{score}_mean"] for r in rows], yerr=[r[f"{score}_std"] for r in rows],
           color="0.65", edgecolor="0.2", capsize=3, width=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([METRIC_LABELS.get(r.metric, r.metric) for r in rows], rotation=20, ha="right")
    ax.set_ylabel(score)
    save(fig, path)


# --------------------------------------------------------------------------------------
# M4
# --------------------------------------------------------------------------------------


def plot_interpolation_strips(strips: Dict[str, np.ndarray], image_shape, path: Path, title: str = ""):
    """strips: name -> decoded sequence (T, D); one row per method."""
    T = max(len(s) for s in strips.values())
    fig, axes = plt.subplots(len(strips), T, figsize=(T * 0.55, len(strips) * 0.65), squeeze=False)
    for r, (name, seq) in enumerate(strips.items()):
        for t in range(T):
            ax = axes[r, t]
            if t < len(seq):
                _imshow(ax, seq[t], image_shape)
            else:
                ax.axis("off")
        axes[r, 0].set_ylabel(METRIC_LABELS.get(name, name), rotation=0, ha="right", va="center", fontsize=7)
    if title:
        fig.suptitle(title, fontsize=8)
    fig.subplots_adjust(wspace=0.03, hspace=0.05)
    save(fig, path)


def plot_curves_on_map(background: np.ndarray, extent, curves: Dict[str, np.ndarray], Z, y, path: Path, title=""):
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.imshow(background.T, origin="lower", extent=extent, aspect="auto", cmap="Greys", alpha=0.6)
    ax.scatter(Z[:, 0], Z[:, 1], s=1.5, c=[CLASS_COLORS[k % 10] for k in y], alpha=0.4, lw=0)
    styles = {"euclidean": ("k", "--"), "pullback": ("#55A868", "-"), "vae_mlp": ("#8172B2", "-"), "rbf": ("#C44E52", "-"),
              "ensemble": ("#DD8452", "-")}
    for name, cs in curves.items():
        col, ls = styles.get(name, ("C0", "-"))
        for i, c in enumerate(cs):
            ax.plot(c[:, 0], c[:, 1], color=col, ls=ls, lw=1.0, alpha=0.9,
                    label=METRIC_LABELS.get(name, name) if i == 0 else None)
    ax.set_title(title)
    ax.legend(frameon=False, loc="best")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    save(fig, path)


def plot_autocorrelations(mats: Dict[str, np.ndarray], path: Path):
    fig, axes = plt.subplots(1, len(mats), figsize=(2.6 * len(mats), 2.4), squeeze=False)
    for ax, (name, A) in zip(axes[0], mats.items()):
        im = ax.imshow(A, vmin=np.nanmin([m.min() for m in mats.values()]), vmax=1, cmap="magma")
        ax.set_title(METRIC_LABELS.get(name, name))
        ax.set_xlabel("t")
        ax.set_ylabel("t'")
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03)
    save(fig, path)


def plot_step_profiles(profiles: Dict[str, np.ndarray], path: Path, title=""):
    fig, ax = plt.subplots(figsize=(4.0, 2.6))
    for name, d in profiles.items():
        ax.plot(np.arange(1, len(d) + 1), d / d.mean(), marker="o", ms=2.5, lw=1.1, label=METRIC_LABELS.get(name, name))
    ax.set_xlabel("step t")
    ax.set_ylabel("$\\delta_t$ / mean")
    ax.set_title(title)
    ax.legend(frameon=False)
    save(fig, path)


def plot_grouped_box(df, value: str, group: str, hue: str, path: Path, hue_order=None, group_order=None):
    groups = group_order or list(df[group].unique())
    hues = hue_order or list(df[hue].unique())
    fig, ax = plt.subplots(figsize=(1.3 * len(groups) * max(1, len(hues) / 2) + 1.5, 2.8))
    width = 0.8 / len(hues)
    for j, h in enumerate(hues):
        data = [df[(df[group] == g) & (df[hue] == h)][value].values for g in groups]
        pos = np.arange(len(groups)) + (j - (len(hues) - 1) / 2) * width
        bp = ax.boxplot(data, positions=pos, widths=width * 0.9, patch_artist=True, showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(plt.get_cmap("Set2")(j))
        ax.plot([], [], color=plt.get_cmap("Set2")(j), lw=6, label=METRIC_LABELS.get(h, h))
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel(value)
    ax.legend(frameon=False, fontsize=7)
    save(fig, path)


# --------------------------------------------------------------------------------------
# M6
# --------------------------------------------------------------------------------------


def plot_cv_boxes(df, value: str, path: Path, order: Sequence[str], ylabel: str = "CV over seeds"):
    """Per-pair coefficients of variation across seeds: one box per geometry and pair type (log scale)."""
    fig, ax = plt.subplots(figsize=(max(4.0, 0.95 * len(order) + 1.5), 3.0))
    width = 0.38
    for j, (ptype, col) in enumerate((("intra", "#4C72B0"), ("inter", "#C44E52"))):
        data = [np.maximum(df[(df.geometry == g) & (df.pair_type == ptype)][value].values, 1e-6) for g in order]
        pos = np.arange(len(order)) + (j - 0.5) * width
        keep = [i for i, x in enumerate(data) if len(x)]
        bp = ax.boxplot([data[i] for i in keep], positions=pos[keep], widths=width * 0.9, patch_artist=True,
                        showfliers=False)
        for patch in bp["boxes"]:
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
        ax.plot([], [], color=col, lw=6, alpha=0.55, label=f"{ptype}-class pairs")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([geometry_label(g) for g in order], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=7)
    save(fig, path)


def plot_cv_scatter(cv_a: np.ndarray, cv_b: np.ndarray, same: np.ndarray, label_a: str, label_b: str, path: Path):
    """CV of every pair under geometry a (x) and b (y); below the diagonal: b more stable."""
    a, b = np.maximum(cv_a, 1e-6), np.maximum(cv_b, 1e-6)
    lo, hi = 0.8 * min(a.min(), b.min()), 1.25 * max(a.max(), b.max())
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, ls="--")
    ax.scatter(a[same], b[same], s=6, alpha=0.6, color="#4C72B0", lw=0, label="intra-class")
    ax.scatter(a[~same], b[~same], s=6, alpha=0.6, color="#C44E52", lw=0, label="inter-class")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"CV - {label_a}", fontsize=7)
    ax.set_ylabel(f"CV - {label_b}", fontsize=7)
    ax.set_title(f"pairs below the diagonal: {100 * np.mean(cv_b < cv_a):.0f}%")
    ax.legend(frameon=False, fontsize=7)
    save(fig, path)


# --------------------------------------------------------------------------------------
# M5
# --------------------------------------------------------------------------------------


def plot_sensitivity(df, param: str, scores: Sequence[str], path: Path, logx: bool = True, base: int = 2):
    fig, axes = plt.subplots(1, len(scores), figsize=(3.0 * len(scores), 2.5), squeeze=False)
    for ax, s in zip(axes[0], scores):
        sub = df.sort_values(param)
        if f"{s}_std" in sub:
            ax.errorbar(sub[param], sub[f"{s}_mean"], yerr=sub[f"{s}_std"], marker="o", ms=3, capsize=2, lw=1.2)
        else:
            ax.plot(sub[param], sub[s], marker="o", ms=3, lw=1.2)
        if logx:
            ax.set_xscale("log", base=base)
        ax.set_xlabel(param)
        ax.set_ylabel(s)
    save(fig, path)
