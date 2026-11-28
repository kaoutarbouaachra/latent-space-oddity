"""Clustering scores.

F-measure (the score of Table 1 in the paper). Several conventions exist; we report two:

* ``f_measure`` (default, class-based, Larsen & Aone 1999):
      F = sum_c (n_c / n) max_k F(c, k),  F(c, k) = 2 P R / (P + R),
      P = n_ck / n_k (precision of cluster k for class c), R = n_ck / n_c (recall).
* ``pairwise_f_measure``: precision / recall over the n(n-1)/2 point pairs
  ("same cluster" vs "same class").

Plus ARI, NMI and the clustering accuracy after optimal (Hungarian) label matching.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix, pair_confusion_matrix


def f_measure(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    C = contingency_matrix(y_true, y_pred).astype(float)     # (classes, clusters)
    n_c = C.sum(1, keepdims=True)
    n_k = C.sum(0, keepdims=True)
    P = C / np.maximum(n_k, 1)
    R = C / np.maximum(n_c, 1)
    F = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0.0)
    return float((n_c.ravel() / C.sum() * F.max(1)).sum())


def pairwise_f_measure(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    (tn, fp), (fn, tp) = pair_confusion_matrix(y_true, y_pred)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return float(2 * precision * recall / max(precision + recall, 1e-12))


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    C = contingency_matrix(y_true, y_pred)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / C.sum())


def clustering_scores(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "f_measure": f_measure(y_true, y_pred),
        "pairwise_f": pairwise_f_measure(y_true, y_pred),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "accuracy": clustering_accuracy(y_true, y_pred),
    }
