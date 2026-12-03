"""步驟 2（三層相關分析）與步驟 3（測站層級一致性）。

注意：部分空品站共用同一個氣象站、同一天各站天氣高度相似，資料列不是獨立樣本，
p 值會偏小。Spearman ρ 的 95% CI 以「日期」為單位做 block bootstrap
（重抽日期，同一天所有測站一起抽），以部分處理同日空間相關。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .stats_utils import bh_fdr, label_by_bins


def _spearman_matrix_rho(arr: np.ndarray) -> np.ndarray:
    """arr: (n, k)；回傳 k×k Spearman 相關矩陣（含 ties 平均排名）。"""
    ranks = np.apply_along_axis(stats.rankdata, 0, arr)
    return np.corrcoef(ranks, rowvar=False)


def block_bootstrap_spearman_ci(df: pd.DataFrame, xvars, y=C.TARGET, block_col="date",
                                n_boot=C.N_BOOTSTRAP, ci=C.CI_LEVEL,
                                random_state=C.RANDOM_STATE) -> dict:
    """以日期為區塊的 bootstrap：每次重抽「日期」（放回），該日所有列一起進入樣本。

    回傳 {var: (ci_low, ci_high)}，為百分位數信賴區間。
    """
    cols = list(xvars) + [y]
    values = df[cols].to_numpy(dtype=float)
    codes, _ = pd.factorize(df[block_col])
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    blocks = [order[s:s + c] for s, c in zip(starts, counts)]
    n_blocks = len(blocks)
    if n_blocks < 2:  # 空子集或只有一天：無法估計 CI
        return {v: (np.nan, np.nan) for v in xvars}
    rng = np.random.default_rng(random_state)
    boot = np.full((n_boot, len(xvars)), np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, n_blocks, n_blocks)
        idx = np.concatenate([blocks[i] for i in pick])
        sample = values[idx]
        if len(sample) < 3:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            m = _spearman_matrix_rho(sample)
        boot[b] = m[:-1, -1]
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    out = {}
    for j, v in enumerate(xvars):
        col = boot[:, j][~np.isnan(boot[:, j])]
        out[v] = (np.percentile(col, lo_q), np.percentile(col, hi_q)) if len(col) else (np.nan, np.nan)
    return out


def _pair_corr(x: pd.Series, y: pd.Series) -> dict:
    n = len(x)
    if n < 3 or x.nunique() < 2 or y.nunique() < 2:
        return dict(n=n, pearson_r=np.nan, pearson_p=np.nan, spearman_rho=np.nan, spearman_p=np.nan)
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)
    return dict(n=n, pearson_r=float(pr[0]), pearson_p=float(pr[1]),
                spearman_rho=float(sr[0]), spearman_p=float(sr[1]))


def layer_groups(df: pd.DataFrame):
    """產生 (layer, group, 子資料) 三層：全體、季節、地區。"""
    yield "全體", "全體", df
    for s in C.SEASON_ORDER:
        yield "季節", C.SEASON_LABELS_ZH[s], df[df["season"] == s]
    for r in C.REGION_ORDER:
        yield "地區", C.REGION_LABELS_ZH[r], df[df["geographic_region"] == r]


def correlation_table(df: pd.DataFrame, n_boot=C.N_BOOTSTRAP,
                      random_state=C.RANDOM_STATE) -> pd.DataFrame:
    """table_2：9 組（全體 + 4 季 + 4 區）× 4 氣象變數 = 36 列。FDR 在同一層內校正。"""
    rows = []
    for layer, group, sub in layer_groups(df):
        cis = block_bootstrap_spearman_ci(sub, C.WEATHER_VARS, n_boot=n_boot,
                                          random_state=random_state)
        for v in C.WEATHER_VARS:
            r = _pair_corr(sub[v], sub[C.TARGET])
            rows.append(dict(layer=layer, group=group, variable=v, **r,
                             rho_ci_low=cis[v][0], rho_ci_high=cis[v][1]))
    out = pd.DataFrame(rows)
    out["pearson_p_fdr"] = np.nan
    out["spearman_p_fdr"] = np.nan
    for layer, idx in out.groupby("layer", sort=False).groups.items():
        out.loc[idx, "pearson_p_fdr"] = bh_fdr(out.loc[idx, "pearson_p"])
        out.loc[idx, "spearman_p_fdr"] = bh_fdr(out.loc[idx, "spearman_p"])
    out["strength"] = out["spearman_rho"].apply(lambda r: label_by_bins(r, C.CORR_STRENGTH_BINS))
    cols = ["layer", "group", "variable", "n", "pearson_r", "pearson_p", "pearson_p_fdr",
            "spearman_rho", "spearman_p", "spearman_p_fdr", "rho_ci_low", "rho_ci_high", "strength"]
    return out[cols]


def spearman_matrix(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    cols = cols or C.CORE_VARS
    return df[cols].corr(method="spearman")


def station_correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    """table_3：每個空品站各自計算 4 個氣象變數與 PM2.5 的 Spearman ρ（17 站 × 4 = 68 列）。

    FDR 以全部 68 個檢定一起校正。列依地區（北、西、南、東）再依測站 ID 排序。
    """
    meta = (df[["aq_station_id", "aq_station_name", "geographic_region", "region", "weather_station_id"]]
            .drop_duplicates("aq_station_id"))
    rows = []
    for sid, sub in df.groupby("aq_station_id", sort=False):
        for v in C.WEATHER_VARS:
            r = _pair_corr(sub[v], sub[C.TARGET])
            rows.append(dict(aq_station_id=sid, variable=v, n=r["n"],
                             spearman_rho=r["spearman_rho"], spearman_p=r["spearman_p"]))
    out = pd.DataFrame(rows).merge(meta, on="aq_station_id", how="left")
    out["spearman_p_fdr"] = bh_fdr(out["spearman_p"])
    out["strength"] = out["spearman_rho"].apply(lambda r: label_by_bins(r, C.CORR_STRENGTH_BINS))
    out["direction"] = np.where(out["spearman_rho"] > 0, "正", np.where(out["spearman_rho"] < 0, "負", "零"))
    out["_r"] = out["geographic_region"].map({r: i for i, r in enumerate(C.REGION_ORDER)})
    out["_sid"] = pd.to_numeric(out["aq_station_id"], errors="coerce")
    out["_v"] = out["variable"].map({v: i for i, v in enumerate(C.WEATHER_VARS)})
    out = out.sort_values(["_v", "_r", "_sid"]).drop(columns=["_r", "_sid", "_v"]).reset_index(drop=True)
    cols = ["variable", "geographic_region", "region", "aq_station_id", "aq_station_name",
            "weather_station_id", "n", "spearman_rho", "spearman_p", "spearman_p_fdr", "strength", "direction"]
    return out[cols]


def station_consistency_summary(station_tbl: pd.DataFrame, alpha=C.ALPHA) -> pd.DataFrame:
    """每個氣象變數：ρ 為正／負的站數、ρ 中位數、FDR 顯著站數。"""
    rows = []
    for v in C.WEATHER_VARS:
        s = station_tbl[station_tbl["variable"] == v]
        rows.append(dict(
            variable=v, label=C.VAR_LABELS_ZH[v], n_stations=len(s),
            n_positive=int((s["spearman_rho"] > 0).sum()),
            n_negative=int((s["spearman_rho"] < 0).sum()),
            rho_median=s["spearman_rho"].median(),
            rho_min=s["spearman_rho"].min(), rho_max=s["spearman_rho"].max(),
            n_sig_positive_fdr=int(((s["spearman_rho"] > 0) & (s["spearman_p_fdr"] < alpha)).sum()),
            n_sig_negative_fdr=int(((s["spearman_rho"] < 0) & (s["spearman_p_fdr"] < alpha)).sum()),
        ))
    return pd.DataFrame(rows)
