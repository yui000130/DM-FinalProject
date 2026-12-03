"""步驟 1：描述統計、雨量為 0 的比例、缺值摘要。"""
from __future__ import annotations

import pandas as pd

from . import config as C


def descriptive_table(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """5 個變數的 count、mean、std、min、Q1、median、Q3、max、偏態（樣本偏態，pandas skew）。"""
    cols = cols or C.CORE_VARS
    rows = []
    for c in cols:
        s = df[c].dropna()
        rows.append({
            "variable": c,
            "label": C.VAR_LABELS_ZH[c],
            "count": int(s.count()),
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "q1": s.quantile(0.25),
            "median": s.median(),
            "q3": s.quantile(0.75),
            "max": s.max(),
            "skewness": s.skew(),
        })
    return pd.DataFrame(rows)


def zero_rain_table(df: pd.DataFrame) -> pd.DataFrame:
    """雨量 = 0 的天數（測站日）比例：全體與各季節。微量雨（T）已記為 0.0 mm。"""
    rows = [{"scope": "全體", "season": "All", "n": len(df),
             "n_zero_rain": int((df["rainfall"] == 0).sum())}]
    for s in C.SEASON_ORDER:
        sub = df[df["season"] == s]
        rows.append({"scope": C.SEASON_LABELS_ZH[s], "season": s, "n": len(sub),
                     "n_zero_rain": int((sub["rainfall"] == 0).sum())})
    out = pd.DataFrame(rows)
    out["zero_rain_ratio"] = out["n_zero_rain"] / out["n"]
    return out


def missing_table(full: pd.DataFrame) -> pd.DataFrame:
    """完整版資料（含 NaN）各欄位缺值數與缺值率。"""
    n = len(full)
    miss = full.isna().sum()
    out = pd.DataFrame({
        "column": miss.index,
        "n_total": n,
        "n_missing": miss.values.astype(int),
    })
    out["missing_rate"] = out["n_missing"] / n
    out["is_core_variable"] = out["column"].isin(C.CORE_VARS)
    # 至少一個核心變數缺值的列（即被排除在完整資料之外的列）
    any_core = int(full[C.CORE_VARS].isna().any(axis=1).sum())
    out = pd.concat([out, pd.DataFrame([{
        "column": "any_core_variable", "n_total": n, "n_missing": any_core,
        "missing_rate": any_core / n, "is_core_variable": True}])], ignore_index=True)
    return out
