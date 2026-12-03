"""步驟 6（選做）：前一天雨量、風速與 PM2.5 的關係。

落後變數以「完整版資料」（含 NaN）建立：各測站依日期排序，只有在前一列日期確實為
date − 1 天時才取值，否則設為 NaN；建立完成後才篩掉核心變數缺值的列。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .stats_utils import bh_fdr


def add_lag1(full: pd.DataFrame, variables=None, station_col="aq_station_id",
             date_col="date") -> pd.DataFrame:
    variables = variables or C.LAG_VARS
    out = full.sort_values([station_col, date_col]).copy()
    g = out.groupby(station_col, sort=False)
    prev_date = g[date_col].shift(1)
    consecutive = (out[date_col] - prev_date) == pd.Timedelta(days=1)
    for v in variables:
        out[f"{v}_lag1"] = g[v].shift(1).where(consecutive)
    return out


def build_lag_dataset(full: pd.DataFrame, variables=None) -> pd.DataFrame:
    """先建立落後變數，再篩出核心變數皆有值的列。"""
    lagged = add_lag1(full, variables)
    return lagged.dropna(subset=C.CORE_VARS).reset_index(drop=True)


def lag_correlation_table(lag_df: pd.DataFrame, variables=None) -> pd.DataFrame:
    """同日 vs 前一日 Spearman ρ；兩者使用相同的列（落後值非 NaN 的列）以便比較。"""
    variables = variables or C.LAG_VARS
    scopes = [("全體", lag_df)] + [(C.SEASON_LABELS_ZH[s], lag_df[lag_df["season"] == s])
                                   for s in C.SEASON_ORDER]
    rows = []
    for scope, sub in scopes:
        for v in variables:
            lv = f"{v}_lag1"
            s = sub.dropna(subset=[lv])
            r0 = stats.spearmanr(s[v], s[C.TARGET])
            r1 = stats.spearmanr(s[lv], s[C.TARGET])
            rows.append(dict(scope=scope, variable=v, lag_variable=lv, n=len(s),
                             rho_same_day=float(r0[0]), p_same_day=float(r0[1]),
                             rho_lag1=float(r1[0]), p_lag1=float(r1[1])))
    out = pd.DataFrame(rows)
    fdr = bh_fdr(np.concatenate([out["p_same_day"], out["p_lag1"]]))
    out["p_same_day_fdr"] = fdr[:len(out)]
    out["p_lag1_fdr"] = fdr[len(out):]
    out["abs_rho_diff_lag_minus_same"] = out["rho_lag1"].abs() - out["rho_same_day"].abs()
    return out[["scope", "variable", "lag_variable", "n", "rho_same_day", "p_same_day",
                "p_same_day_fdr", "rho_lag1", "p_lag1", "p_lag1_fdr", "abs_rho_diff_lag_minus_same"]]
