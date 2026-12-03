"""所有繪圖函式。中文字型找不到時自動退回英文標籤，不會報錯。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import config as C  # noqa: E402

USE_ZH = False

_EN_SEASON = {"Spring": "Spring", "Summer": "Summer", "Autumn": "Autumn", "Winter": "Winter"}
_EN_REGION = {"North": "North", "West": "West", "South": "South", "East": "East"}
_EN_LEVEL = {"no_rain": "No rain", "rain": "Rain", "low": "Low", "mid": "Mid", "high": "High"}


def setup_font() -> bool:
    """設定中文字型；找不到時退回英文標籤。回傳是否使用中文。"""
    global USE_ZH
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in C.CJK_FONT_CANDIDATES:
        if name in available:
            # 以字型清單設定，缺字（如 ≤）時自動退回 DejaVu Sans
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            USE_ZH = True
            break
    else:
        USE_ZH = False
    plt.rcParams["axes.unicode_minus"] = False
    return USE_ZH


# ---------------------------------------------------------------- 標籤工具
def t(zh: str, en: str) -> str:
    return zh if USE_ZH else en


def var_label(v):
    return (C.VAR_LABELS_ZH if USE_ZH else C.VAR_LABELS_EN)[v]


def var_short(v):
    return C.VAR_SHORT_ZH[v] if USE_ZH else C.VAR_LABELS_EN[v].split(" (")[0]


def season_label(s):
    return C.SEASON_LABELS_ZH[s] if USE_ZH else _EN_SEASON[s]


def region_label(r):
    return C.REGION_LABELS_ZH[r] if USE_ZH else _EN_REGION[r]


def level_label(lv):
    return C.GROUP_LEVEL_LABELS_ZH[lv] if USE_ZH else _EN_LEVEL[lv]


def _scope_note():
    return C.DATA_SCOPE_NOTE_ZH if USE_ZH else C.DATA_SCOPE_NOTE_EN


def _finish(fig, path, title_zh, title_en, extra_note=""):
    fig.suptitle(t(title_zh, title_en), fontsize=14, fontweight="bold")
    note = _scope_note() + (("；" if USE_ZH else "; ") + extra_note if extra_note else "")
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=C.FIG_DPI)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- 步驟 1
def plot_distributions(df, path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.ravel()
    for ax, v in zip(axes, C.CORE_VARS):
        x = df[v].dropna()
        if v == "rainfall":
            zero = (x == 0).mean()
            pos = x[x > 0]
            ax.hist(np.log1p(pos), bins=40, color="#4c72b0", edgecolor="white")
            ax.set_xlabel(t("log(1 + 雨量)，僅雨量 > 0（原單位 mm）", "log(1 + rainfall), rainfall > 0 only (mm)"))
            ticks = np.array([0, 1, 5, 10, 25, 50, 100, 200])
            ticks = ticks[ticks <= pos.max() * 1.05] if len(pos) else ticks[:1]
            ax.set_xticks(np.log1p(ticks))
            ax.set_xticklabels([str(k) for k in ticks])
            ax.text(0.97, 0.95, t(f"雨量 = 0 的比例：{zero:.1%}\n（未畫入直方圖）",
                                  f"Share of rainfall = 0: {zero:.1%}\n(not shown)"),
                    transform=ax.transAxes, ha="right", va="top", fontsize=10,
                    bbox=dict(boxstyle="round", fc="#fff6d5", ec="#c9a227"))
        else:
            ax.hist(x, bins=40, color="#4c72b0", edgecolor="white")
            ax.set_xlabel(var_label(v))
            ax.axvline(x.median(), color="#c44e52", ls="--", lw=1.2,
                       label=t(f"中位數 {x.median():.1f}", f"median {x.median():.1f}"))
            ax.legend(loc="upper right", fontsize=9)
        ax.set_ylabel(t("測站日數", "Station-days"))
        ax.set_title(var_short(v))
    axes[-1].axis("off")
    axes[-1].text(0.02, 0.9, t(
        "說明：\n・單位為「空品站 × 日」，n = 6,090\n・微量雨（T）已記為 0.0 mm\n"
        "・共用氣象站的空品站，天氣值會重複出現",
        "Notes:\n- Unit: AQ station × day, n = 6,090\n- Trace rain (T) recorded as 0.0 mm\n"
        "- Stations sharing a weather station repeat its values"),
        va="top", fontsize=11, transform=axes[-1].transAxes)
    return _finish(fig, path, "步驟 1：氣象變數與 PM2.5 分布", "Step 1: Distributions of weather variables and PM2.5")


# ---------------------------------------------------------------- 步驟 2
def _annot_heatmap(ax, mat, row_labels, col_labels, cmap="RdBu_r"):
    im = ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=0)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                continue
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=11,
                    color="white" if abs(val) > 0.6 else "black")
    return im


def plot_corr_heatmap_overall(corr: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8.5, 7))
    labels = [var_label(v) for v in corr.columns]
    im = _annot_heatmap(ax, corr.to_numpy(), labels, labels)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    fig.colorbar(im, ax=ax, label="Spearman ρ")
    return _finish(fig, path, "步驟 2：全體資料 Spearman 相關矩陣",
                   "Step 2: Spearman correlation matrix (all data)")


def plot_corr_by_group(tbl: pd.DataFrame, layer: str, path):
    sub = tbl[tbl["layer"] == layer]
    if layer == "季節":
        keys = C.SEASON_ORDER
        groups = [C.SEASON_LABELS_ZH[k] for k in keys]
        row_labels = [season_label(k) for k in keys]
        title = ("步驟 2：各季節氣象變數與 PM2.5 的 Spearman ρ", "Step 2: Spearman ρ with PM2.5 by season")
        ylab = t("季節", "Season")
    else:
        keys = C.REGION_ORDER
        groups = [C.REGION_LABELS_ZH[k] for k in keys]
        row_labels = [region_label(k) for k in keys]
        title = ("步驟 2：各地區氣象變數與 PM2.5 的 Spearman ρ", "Step 2: Spearman ρ with PM2.5 by region")
        ylab = t("地區", "Region")
    mat = (sub.pivot(index="group", columns="variable", values="spearman_rho")
           .reindex(index=groups, columns=C.WEATHER_VARS).to_numpy())
    fig, ax = plt.subplots(figsize=(9, 5))
    im = _annot_heatmap(ax, mat, row_labels, [var_label(v) for v in C.WEATHER_VARS])
    ax.set_ylabel(ylab)
    ax.set_xlabel(t("氣象變數", "Weather variable"))
    fig.colorbar(im, ax=ax, label=t("與 PM2.5 的 Spearman ρ", "Spearman ρ with PM2.5"))
    extra = t("東區僅 1 站，僅供參考", "East has only 1 station") if layer == "地區" else ""
    return _finish(fig, path, *title, extra_note=extra)


# ---------------------------------------------------------------- 步驟 3
def plot_station_correlation(station_tbl: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 4, figsize=(17, 7), sharey=True)
    first = station_tbl[station_tbl["variable"] == C.WEATHER_VARS[0]]
    order = first["aq_station_id"].tolist()  # 已依地區排序
    names = first.set_index("aq_station_id")["aq_station_name"]
    ypos = {sid: i for i, sid in enumerate(order[::-1])}
    for ax, v in zip(axes, C.WEATHER_VARS):
        s = station_tbl[station_tbl["variable"] == v]
        for _, r in s.iterrows():
            ax.scatter(r["spearman_rho"], ypos[r["aq_station_id"]], s=55,
                       color=C.REGION_COLORS[r["geographic_region"]], edgecolor="black", lw=0.5, zorder=3)
        ax.axvline(0, color="black", lw=1)
        med = s["spearman_rho"].median()
        ax.axvline(med, color="grey", ls="--", lw=1)
        ax.set_xlim(-1, 1)
        ax.grid(axis="x", alpha=0.3)
        ax.set_title(var_short(v) + t(f"\n正 {int((s['spearman_rho']>0).sum())} 站／負 {int((s['spearman_rho']<0).sum())} 站",
                                      f"\n+ {int((s['spearman_rho']>0).sum())} / − {int((s['spearman_rho']<0).sum())} stations"),
                     fontsize=11)
        ax.set_xlabel(t("Spearman ρ（與 PM2.5）", "Spearman ρ (with PM2.5)"))
    ylabels = [f"{names[sid]}（{sid}）" if USE_ZH else f"ID {sid}" for sid in order[::-1]]
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(ylabels)
    axes[0].set_ylabel(t("空品測站（依地區排序）", "AQ station (sorted by region)"))
    handles = [Patch(color=C.REGION_COLORS[r], label=region_label(r)) for r in C.REGION_ORDER]
    handles.append(plt.Line2D([], [], color="grey", ls="--", label=t("中位數", "Median")))
    fig.legend(handles=handles, loc="upper right", ncol=5, fontsize=9, bbox_to_anchor=(0.99, 0.95))
    return _finish(fig, path, "步驟 3：各測站氣象變數與 PM2.5 的 Spearman ρ",
                   "Step 3: Station-level Spearman ρ with PM2.5")


# ---------------------------------------------------------------- 步驟 4
def _box(ax, data, labels, colors=None, positions=None, widths=0.6):
    bp = ax.boxplot(data, positions=positions, widths=widths, patch_artist=True,
                    showfliers=True, flierprops=dict(marker=".", ms=2, alpha=0.3),
                    medianprops=dict(color="black", lw=1.5))
    ax.set_xticks(positions if positions is not None else range(1, len(data) + 1))
    ax.set_xticklabels(labels)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(colors[i] if colors else "#8fb3d9")
        patch.set_alpha(0.85)
    return bp


def plot_group_boxplots(df_g: pd.DataFrame, thresholds: pd.DataFrame, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, v in zip(axes.ravel(), C.WEATHER_VARS):
        g = df_g[f"grp_{v}"]
        levels = list(g.cat.categories)
        data = [df_g.loc[g == lv, C.TARGET].to_numpy() for lv in levels]
        palette = ["#a6cee3", "#1f78b4"] if len(levels) == 2 else ["#c6dbef", "#6baed6", "#08519c"]
        _box(ax, data, [f"{level_label(lv)}\n(n={len(d)})" for lv, d in zip(levels, data)], palette)
        for i, d in enumerate(data, start=1):
            if len(d):
                m = np.median(d)
                ax.text(i + 0.32, m, t(f"中位數 {m:.1f}", f"median {m:.1f}"), va="center", fontsize=9)
        thr = thresholds[thresholds["variable"] == v].sort_values("cut_index")["threshold"].tolist()
        unit = var_label(v).split("（")[-1].rstrip("）") if USE_ZH else var_label(v).split("(")[-1].rstrip(")")
        if len(thr) == 1:
            sub = t(f"無雨：= 0 {unit}；有雨：> 0 {unit}", f"no rain: = 0 {unit}; rain: > 0 {unit}")
        else:
            sub = t(f"低 ≤ {thr[0]:.1f} < 中 ≤ {thr[1]:.1f} < 高（{unit}）",
                    f"low ≤ {thr[0]:.1f} < mid ≤ {thr[1]:.1f} < high ({unit})")
        ax.set_title(f"{var_short(v)}\n{sub}", fontsize=11)
        ax.set_ylabel(var_label(C.TARGET))
        ax.set_xlim(0.4, len(levels) + 0.9)
        ax.grid(axis="y", alpha=0.3)
    return _finish(fig, path, "步驟 4：依天氣條件分組的 PM2.5 分布",
                   "Step 4: PM2.5 by weather-condition group",
                   extra_note=t("門檻依全體資料三分位數", "thresholds = overall tertiles"))


def plot_rain_by_season(df_g: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    data, pos, cols, labels, ticks = [], [], [], [], []
    for i, s in enumerate(C.SEASON_ORDER):
        sub = df_g[df_g["season"] == s]
        for j, lv in enumerate(["no_rain", "rain"]):
            d = sub.loc[sub["grp_rainfall"] == lv, C.TARGET].to_numpy()
            data.append(d)
            pos.append(i * 3 + j + 1)
            cols.append(C.SEASON_COLORS[s])
            labels.append(f"{level_label(lv)}\n(n={len(d)})")
        ticks.append(i * 3 + 1.5)
    bp = _box(ax, data, labels, cols, positions=pos, widths=0.75)
    for k, patch in enumerate(bp["boxes"]):
        if k % 2 == 1:
            patch.set_hatch("//")
        else:
            patch.set_alpha(0.45)
    for p, d in zip(pos, data):
        if len(d):
            ax.text(p, np.median(d), f"{np.median(d):.1f}", ha="center", va="bottom", fontsize=8,
                    fontweight="bold")
    for i, s in enumerate(C.SEASON_ORDER):
        ax.text(ticks[i], 1.01, season_label(s), transform=ax.get_xaxis_transform(), ha="center",
                fontsize=12, fontweight="bold", color=C.SEASON_COLORS[s])
    ax.set_ylabel(var_label(C.TARGET))
    ax.grid(axis="y", alpha=0.3)
    handles = [Patch(facecolor="white", edgecolor="black", label=t("無雨（淺色）", "No rain (light)")),
               Patch(facecolor="white", edgecolor="black", hatch="//", label=t("有雨（斜線）", "Rain (hatched)"))]
    ax.legend(handles=handles, loc="upper right")
    return _finish(fig, path, "步驟 4：各季節有雨／無雨的 PM2.5 分布",
                   "Step 4: PM2.5 on rain vs. no-rain days by season",
                   extra_note=t("箱內數字為中位數", "numbers = medians"))


# ---------------------------------------------------------------- 步驟 5
def binned_median(x: pd.Series, y: pd.Series, n_bins=20):
    """依 x 分位數分箱，回傳各箱 x 中位數與 y 中位數（ties 很多時自動合併箱）。"""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return np.array([]), np.array([])
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    frame = pd.DataFrame({"x": np.asarray(x), "y": np.asarray(y), "b": idx})
    agg = frame.groupby("b").agg(x=("x", "median"), y=("y", "median"), n=("y", "size"))
    agg = agg[agg["n"] >= 20]
    return agg["x"].to_numpy(), agg["y"].to_numpy()


def plot_scatter(df: pd.DataFrame, var: str, rho: float, path):
    fig, ax = plt.subplots(figsize=(10, 7))
    for s in C.SEASON_ORDER:
        sub = df[df["season"] == s]
        ax.scatter(sub[var], sub[C.TARGET], s=8, alpha=0.2, color=C.SEASON_COLORS[s],
                   label=season_label(s), edgecolors="none")
        bx, by = binned_median(sub[var], sub[C.TARGET], n_bins=10)
        ax.plot(bx, by, color=C.SEASON_COLORS[s], lw=1.8, alpha=0.9)
    bx, by = binned_median(df[var], df[C.TARGET], n_bins=20)
    ax.plot(bx, by, color="black", lw=2.5, marker="o", ms=4,
            label=t("全體分箱中位數", "Overall binned median"))
    if var == "rainfall":
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(left=-0.1)
    ax.set_xlabel(var_label(var) + (t("（symlog 刻度）", " (symlog)") if var == "rainfall" else ""))
    ax.set_ylabel(var_label(C.TARGET))
    ax.grid(alpha=0.3)
    leg = ax.legend(title=t("季節（細線＝該季分箱中位數）", "Season (thin line = seasonal binned median)"),
                    loc="upper right", markerscale=3)
    for h in leg.legend_handles:
        h.set_alpha(1)
    return _finish(fig, path, f"步驟 5：{var_short(var)} 與 PM2.5 散佈圖（全體 Spearman ρ = {rho:.2f}）",
                   f"Step 5: {var_short(var)} vs PM2.5 (overall Spearman ρ = {rho:.2f})")
