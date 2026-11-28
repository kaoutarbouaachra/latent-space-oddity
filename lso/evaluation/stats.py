"""Summaries and paired comparisons across evaluation subsets / seeds."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def mean_std(df: pd.DataFrame, by: Sequence[str], cols: Sequence[str]) -> pd.DataFrame:
    g = df.groupby(list(by))[list(cols)]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).join(g.size().rename("n"))
    return out.reset_index()


def paired_comparison(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Paired difference b - a over matched units (e.g. the same 10 test subsets)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = b - a
    res = {"mean_diff": float(diff.mean()), "std_diff": float(diff.std(ddof=1)) if len(diff) > 1 else float("nan"),
           "n": int(len(diff)), "n_positive": int((diff > 0).sum())}
    if len(diff) >= 6 and np.any(diff != 0):
        res["wilcoxon_p"] = float(wilcoxon(a, b).pvalue)
    else:
        res["wilcoxon_p"] = float("nan")
    return res


def fmt_mean_std(m: float, s: float, scale: float = 100.0, digits: int = 2) -> str:
    return f"{m * scale:.{digits}f} ± {s * scale:.{digits}f}"
