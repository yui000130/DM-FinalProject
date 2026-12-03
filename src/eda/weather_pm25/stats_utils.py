"""共用統計工具：BH-FDR、強度／效果量標籤。

FDR 校正為手寫 Benjamini–Hochberg，不依賴 statsmodels
（結果與 statsmodels.stats.multitest.multipletests(method="fdr_bh") 相同）。
"""
from __future__ import annotations

import numpy as np


def bh_fdr(pvals) -> np.ndarray:
    """Benjamini–Hochberg 校正；NaN 保持 NaN，不計入檢定數。"""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    mask = ~np.isnan(p)
    m = int(mask.sum())
    if m == 0:
        return out
    pv = p[mask]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0, 1)
    out[mask] = adj
    return out


def label_by_bins(value: float, bins) -> str:
    if value is None or np.isnan(value):
        return "NA"
    v = abs(value)
    for upper, label in bins:
        if v < upper:
            return label
    return bins[-1][1]
