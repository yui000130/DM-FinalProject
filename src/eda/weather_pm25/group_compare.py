"""步驟 4：依天氣條件分組比較 PM2.5。

門檻定義在 config.GROUPING_RULES，以「全體資料」計算一次後，全體與各季節共用同一組門檻
（季節內分析是為了排除季節本身的影響，因此不重算季節內分位數）。
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .stats_utils import bh_fdr, label_by_bins

LEVELS_TWO = ["no_rain", "rain"]
LEVELS_THREE = ["low", "mid", "high"]


def compute_thresholds(df: pd.DataFrame, rules=None) -> pd.DataFrame:
    """回傳門檻表：variable、rule、quantile、threshold、group 定義。"""
    rules = rules or C.GROUPING_RULES
    rows = []
    for v, (kind, params) in rules.items():
        if kind == "zero":
            rows.append(dict(variable=v, rule="zero", cut_index=1, quantile=np.nan, threshold=0.0,
                             definition="無雨：rainfall == 0；有雨：rainfall > 0"))
        elif kind in ("quantile", "fixed"):
            if len(params) != 2:
                raise ValueError(f"{v} 需要 2 個切點")
            for i, p in enumerate(params, start=1):
                thr = float(df[v].quantile(p)) if kind == "quantile" else float(p)
                rows.append(dict(variable=v, rule=kind, cut_index=i,
                                 quantile=p if kind == "quantile" else np.nan, threshold=thr,
                                 definition="低：x ≤ 切點1；中：切點1 < x ≤ 切點2；高：x > 切點2"))
        else:
            raise ValueError(f"未知的分組規則：{kind}")
    return pd.DataFrame(rows)


def assign_groups(df: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    """新增 grp_<variable> 欄位（有序類別）。"""
    out = df.copy()
    for v, t in thresholds.groupby("variable", sort=False):
        rule = t["rule"].iloc[0]
        if rule == "zero":
            out[f"grp_{v}"] = pd.Categorical(np.where(out[v] > 0, "rain", "no_rain"),
                                             categories=LEVELS_TWO, ordered=True)
        else:
            c1, c2 = t.sort_values("cut_index")["threshold"].tolist()
            out[f"grp_{v}"] = pd.cut(out[v], bins=[-np.inf, c1, c2, np.inf],
                                     labels=LEVELS_THREE, right=True)
    return out


def _scopes(df):
    yield "全體", df
    for s in C.SEASON_ORDER:
        yield C.SEASON_LABELS_ZH[s], df[df["season"] == s]


def group_summary(df_g: pd.DataFrame, variables=None) -> pd.DataFrame:
    variables = variables or C.WEATHER_VARS
    rows = []
    for scope, sub in _scopes(df_g):
        for v in variables:
            g = sub[f"grp_{v}"]
            for lv in g.cat.categories:
                y = sub.loc[g == lv, C.TARGET]
                rows.append(dict(scope=scope, variable=v, group=lv,
                                 group_label=C.GROUP_LEVEL_LABELS_ZH[lv], n=len(y),
                                 mean=y.mean(), median=y.median(),
                                 q1=y.quantile(0.25), q3=y.quantile(0.75)))
    return pd.DataFrame(rows)


def mann_whitney_rb(a, b):
    """Mann–Whitney U（雙尾）與 rank-biserial r。

    r = 2·U_a / (n_a·n_b) − 1；r > 0 代表 a 組（有雨）的 PM2.5 傾向較高。
    """
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    u_a = float(res.statistic)
    r = 2 * u_a / (len(a) * len(b)) - 1
    return u_a, float(res.pvalue), r


def kruskal_eps2(groups):
    """Kruskal–Wallis H 與 ε² = H / (n − 1)（Tomczak & Tomczak, 2014）。"""
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return float(h), float(p), float(h / (n - 1))


def _posthoc(sub, v, levels, alpha):
    """Dunn（若有 scikit-posthocs）否則兩兩 Mann–Whitney，皆 Bonferroni 校正。"""
    data = {lv: sub.loc[sub[f"grp_{v}"] == lv, C.TARGET].to_numpy() for lv in levels}
    pairs = list(combinations(levels, 2))
    rows = []
    try:
        import scikit_posthocs as sp  # 選用套件
        tbl = sp.posthoc_dunn(sub[sub[f"grp_{v}"].isin(levels)], val_col=C.TARGET,
                              group_col=f"grp_{v}", p_adjust="bonferroni")
        for a, b in pairs:
            rows.append(dict(group_a=a, group_b=b, method="Dunn",
                             statistic=np.nan, p=np.nan, p_bonferroni=float(tbl.loc[a, b]),
                             effect_size=mann_whitney_rb(data[a], data[b])[2]))
    except ImportError:
        k = len(pairs)
        for a, b in pairs:
            u, p, r = mann_whitney_rb(data[a], data[b])
            rows.append(dict(group_a=a, group_b=b, method="Mann–Whitney（兩兩）",
                             statistic=u, p=p, p_bonferroni=min(p * k, 1.0), effect_size=r))
    for r in rows:
        r["median_a"] = float(np.median(data[r["group_a"]]))
        r["median_b"] = float(np.median(data[r["group_b"]]))
        r["significant"] = r["p_bonferroni"] < alpha
    return rows


def group_tests(df_g: pd.DataFrame, variables=None, alpha=C.ALPHA):
    """回傳 (table_4c 檢定表, 事後檢定表)。p_fdr 以整張表所有檢定一起做 BH 校正。"""
    variables = variables or C.WEATHER_VARS
    rows, post = [], []
    for scope, sub in _scopes(df_g):
        for v in variables:
            g = sub[f"grp_{v}"]
            levels = [lv for lv in g.cat.categories if (g == lv).sum() > 0]
            empty = [lv for lv in g.cat.categories if (g == lv).sum() == 0]
            note = f"空組：{','.join(C.GROUP_LEVEL_LABELS_ZH[e] for e in empty)}" if empty else ""
            row = dict(scope=scope, variable=v, n=len(sub), groups_used="/".join(
                C.GROUP_LEVEL_LABELS_ZH[lv] for lv in levels), note=note)
            if len(levels) < 2:
                row.update(test="NA", statistic=np.nan, p=np.nan, effect_size=np.nan,
                           effect_label="NA")
            elif len(g.cat.categories) == 2:
                a = sub.loc[g == "rain", C.TARGET]
                b = sub.loc[g == "no_rain", C.TARGET]
                u, p, r = mann_whitney_rb(a, b)
                row.update(test="Mann–Whitney U", statistic=u, p=p, effect_size=r,
                           effect_label=f"rank-biserial r：{label_by_bins(r, C.RB_EFFECT_BINS)}")
            else:
                groups = [sub.loc[g == lv, C.TARGET] for lv in levels]
                if len(levels) == 2:
                    u, p, r = mann_whitney_rb(groups[1], groups[0])
                    row.update(test="Mann–Whitney U（僅 2 組有資料）", statistic=u, p=p,
                               effect_size=r,
                               effect_label=f"rank-biserial r：{label_by_bins(r, C.RB_EFFECT_BINS)}")
                else:
                    h, p, e2 = kruskal_eps2(groups)
                    row.update(test="Kruskal–Wallis H", statistic=h, p=p, effect_size=e2,
                               effect_label=f"ε²：{label_by_bins(e2, C.EPS2_EFFECT_BINS)}")
            rows.append(row)
    tbl = pd.DataFrame(rows)
    tbl["p_fdr"] = bh_fdr(tbl["p"])
    # 顯著（FDR 校正後）的三組檢定做事後比較
    for _, r in tbl.iterrows():
        if r["test"] == "Kruskal–Wallis H" and r["p_fdr"] < alpha:
            sub = df_g if r["scope"] == "全體" else df_g[
                df_g["season"].map(C.SEASON_LABELS_ZH) == r["scope"]]
            levels = [lv for lv in LEVELS_THREE if (sub[f"grp_{r['variable']}"] == lv).sum() > 0]
            for pr in _posthoc(sub, r["variable"], levels, alpha):
                post.append(dict(scope=r["scope"], variable=r["variable"], **pr))
    cols = ["scope", "variable", "test", "statistic", "p", "p_fdr", "effect_size", "effect_label",
            "n", "groups_used", "note"]
    return tbl[cols], pd.DataFrame(post)
