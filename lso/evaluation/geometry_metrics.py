"""Class separation metrics and interpolation quality measures."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from scipy.stats import mannwhitneyu


def separation_stats(D: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    iu = np.triu_indices(len(y), 1)
    d = D[iu]
    same = (y[:, None] == y[None, :])[iu]
    scale = np.median(d)
    intra, inter = d[same] / scale, d[~same] / scale

    auc = (
        float(mannwhitneyu(inter, intra).statistic / (len(inter) * len(intra)))
        if len(intra) else float("nan")
    )

    return {
        "ratio_inter_intra": float(inter.mean() / intra.mean()),
        "intra_mean": float(intra.mean()),
        "inter_mean": float(inter.mean()),
        "intra_median": float(np.median(intra)),
        "inter_median": float(np.median(inter)),
        "auc_inter_gt_intra": auc,
        "scale": float(scale),
    }


def normalized_pair_distances(D: np.ndarray, y: np.ndarray):
    iu = np.triu_indices(len(y), 1)
    d = D[iu]
    same = (y[:, None] == y[None, :])[iu]
    d = d / np.median(d)
    return d[same], d[~same]


def image_steps(x_seq: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(x_seq, axis=0), axis=1)


def coefficient_of_variation(deltas: np.ndarray) -> float:
    m = deltas.mean()
    return float(deltas.std() / m) if m > 0 else 0.0


def consecutive_correlations(x_seq: np.ndarray) -> np.ndarray:
    a, b = x_seq[:-1], x_seq[1:]
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (a * b).sum(1) / np.maximum(den, 1e-12)


def autocorrelation_matrix(x_seq: np.ndarray) -> np.ndarray:
    return np.corrcoef(x_seq)


@torch.no_grad()
def decoded_path_length(
    decode_fn, curve: np.ndarray, n_fine: int = 200, device="cpu"
) -> float:
    from ..geometry.geodesics import resample_polyline

    fine = torch.as_tensor(
        resample_polyline(curve, n_fine),
        dtype=torch.float32,
        device=device,
    )
    x = decode_fn(fine).cpu().numpy()
    return float(image_steps(x).sum())


def interpolation_scores(x_seq: np.ndarray) -> Dict[str, float]:
    deltas = image_steps(x_seq)
    corr = consecutive_correlations(x_seq)

    return {
        "cv": coefficient_of_variation(deltas),
        "max_step_ratio": float(deltas.max() / max(deltas.mean(), 1e-12)),
        "sum_steps": float(deltas.sum()),
        "min_consecutive_corr": float(corr.min()),
        "mean_consecutive_corr": float(corr.mean()),
    }