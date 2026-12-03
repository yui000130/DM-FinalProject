"""RQ3 一鍵執行入口。

在 repo 根目錄執行：
    python -m src.eda.weather_pm25.run_rq3

依賴：pandas、numpy、scipy、matplotlib（不需要 statsmodels；FDR 為手寫 Benjamini–Hochberg，
見 stats_utils.bh_fdr）。scikit-posthocs 為選用：有安裝時事後檢定用 Dunn，否則用兩兩
Mann–Whitney，皆以 Bonferroni 校正。

資料注意事項：
- 期間 2025-01-01 ～ 2025-12-31；冬季 = 同一年的 1、2、12 月，不是跨年連續冬季。
- 微量雨（T）已記為 0.0 mm。
- 部分空品站共用同一個氣象站，同一天各站天氣也高度相似 → 資料列不是獨立樣本，
  p 值會偏小，解讀以相關係數大小與測站層級一致性為主。
- 花蓮（東區）只有 1 個測站，該區結果僅供參考。
"""
from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from . import correlation, describe, group_compare, lag_effect, load_data, plots

_outputs: list[tuple[str, str]] = []


def _save_table(df: pd.DataFrame, name: str, step: str):
    path = C.TABLE_DIR / name
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.6g")
    _outputs.append((step, f"tables/rq3/{name}"))
    print(f"  [表] {path.relative_to(C.REPO_ROOT)}")


def _save_fig(func, name: str, step: str, *args):
    path = C.FIG_DIR / name
    func(*args, path)
    _outputs.append((step, f"figures/rq3/{name}"))
    print(f"  [圖] {path.relative_to(C.REPO_ROOT)}")


def _fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "NA"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_summary(corr_tbl, station_sum, tests_tbl, posthoc_tbl, missing_tbl, zero_rain,
                  lag_tbl, n_rows, use_zh):
    overall = corr_tbl[corr_tbl["layer"] == "全體"].copy()
    t1 = pd.DataFrame({
        "變數": overall["variable"].map(C.VAR_LABELS_ZH),
        "n": overall["n"],
        "Spearman ρ": overall["spearman_rho"].map(lambda x: f"{x:.3f}"),
        "95% CI（日期 block bootstrap）": [f"[{a:.3f}, {b:.3f}]" for a, b in
                                         zip(overall["rho_ci_low"], overall["rho_ci_high"])],
        "p（FDR）": overall["spearman_p_fdr"].map(_fmt_p),
        "Pearson r": overall["pearson_r"].map(lambda x: f"{x:.3f}"),
        "強度": overall["strength"],
    })
    t_season = corr_tbl[corr_tbl["layer"] != "全體"].pivot_table(
        index=["layer", "group"], columns="variable", values="spearman_rho", sort=False)
    t_season = t_season[C.WEATHER_VARS].round(3).reset_index()
    t_season.columns = ["層", "組別"] + [C.VAR_SHORT_ZH[v] for v in C.WEATHER_VARS]

    t2 = pd.DataFrame({
        "變數": station_sum["label"],
        "ρ > 0 站數": station_sum["n_positive"],
        "ρ < 0 站數": station_sum["n_negative"],
        "ρ 中位數": station_sum["rho_median"].map(lambda x: f"{x:.3f}"),
        "ρ 範圍": [f"{a:.3f} ～ {b:.3f}" for a, b in zip(station_sum["rho_min"], station_sum["rho_max"])],
        "FDR 顯著（正／負）": [f"{a}／{b}" for a, b in
                            zip(station_sum["n_sig_positive_fdr"], station_sum["n_sig_negative_fdr"])],
    })
    t3 = pd.DataFrame({
        "範圍": tests_tbl["scope"],
        "變數": tests_tbl["variable"].map(C.VAR_SHORT_ZH),
        "檢定": tests_tbl["test"],
        "統計量": tests_tbl["statistic"].map(lambda x: "NA" if pd.isna(x) else f"{x:.1f}"),
        "p（FDR）": tests_tbl["p_fdr"].map(_fmt_p),
        "顯著（α=0.05）": tests_tbl["p_fdr"].map(lambda p: "NA" if pd.isna(p) else ("是" if p < C.ALPHA else "否")),
        "效果量": tests_tbl["effect_size"].map(lambda x: "NA" if pd.isna(x) else f"{x:.3f}"),
        "效果量判讀": tests_tbl["effect_label"],
        "備註": tests_tbl["note"].replace("", "—"),
    })
    any_core = missing_tbl.loc[missing_tbl["column"] == "any_core_variable"].iloc[0]
    core_miss = missing_tbl[missing_tbl["column"].isin(C.CORE_VARS)]
    miss_txt = "、".join(f"{C.VAR_SHORT_ZH[c]} {int(n)} 筆（{r:.2%}）" for c, n, r in
                        zip(core_miss["column"], core_miss["n_missing"], core_miss["missing_rate"]))
    zr = "、".join(f"{s} {r:.1%}" for s, r in zip(zero_rain["scope"], zero_rain["zero_rain_ratio"]))

    lines = [
        "# RQ3 結果摘要：氣象與 PM2.5 的關聯",
        "",
        f"- 產生時間：{datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- 分析資料：`data/processed/integrated_dataset_complete.csv`，{n_rows:,} 列（17 個空品站 × 2025 年）",
        f"- 雨量 = 0 的測站日比例：{zr}",
        f"- 圖表字型：{'中文（Microsoft JhengHei 等）' if use_zh else '找不到中文字型，圖表改用英文標籤'}",
        "- 本摘要只陳述統計數字，不做因果推論。",
        "",
        "## 1. 全體 Spearman ρ（4 個氣象變數 vs PM2.5）",
        "",
        _md_table(t1),
        "",
        "強度分級（|ρ|）：< 0.1 微弱、0.1–0.3 弱、0.3–0.5 中、≥ 0.5 強。p 值以 Benjamini–Hochberg 在同一層內校正。",
        "",
        "### 各季節／各地區 Spearman ρ",
        "",
        _md_table(t_season),
        "",
        "東區（花蓮）僅 1 個測站，該列僅供參考。完整數字（含 Pearson、CI、FDR）見 `table_2_correlation.csv`。",
        "",
        "## 2. 測站層級一致性（17 站）",
        "",
        _md_table(t2),
        "",
        "FDR 顯著：各站 Spearman 檢定共 68 個，以 Benjamini–Hochberg 一起校正，α = 0.05。",
        "",
        "## 3. 依天氣條件分組檢定（PM2.5）",
        "",
        "分組門檻見 `table_4a_thresholds.csv`（以全體資料計算，全體與各季節共用）。"
        "雨量為兩組（Mann–Whitney U，效果量 rank-biserial r；r > 0 表示有雨組 PM2.5 較高、r < 0 表示較低）；"
        "其餘為低／中／高三組（Kruskal–Wallis H，效果量 ε²）。p_fdr 為整張表 20 個檢定一起做 BH 校正。",
        "",
        _md_table(t3),
        "",
    ]
    if posthoc_tbl is not None and len(posthoc_tbl):
        n_sig = int(posthoc_tbl["significant"].sum())
        lines += [f"三組檢定 FDR 顯著者已做事後兩兩比較（{posthoc_tbl['method'].iloc[0]}，Bonferroni 校正），"
                  f"共 {len(posthoc_tbl)} 組配對，其中 {n_sig} 組顯著；詳見 `table_4d_posthoc.csv`。", ""]
    if lag_tbl is not None:
        tl = pd.DataFrame({
            "範圍": lag_tbl["scope"], "變數": lag_tbl["variable"].map(C.VAR_SHORT_ZH), "n": lag_tbl["n"],
            "同日 ρ": lag_tbl["rho_same_day"].map(lambda x: f"{x:.3f}"),
            "前一日 ρ": lag_tbl["rho_lag1"].map(lambda x: f"{x:.3f}"),
            "絕對值差（前一日 − 同日）": lag_tbl["abs_rho_diff_lag_minus_same"].map(lambda x: f"{x:+.3f}"),
        })
        lines += ["## 4. 落後效應（選做）：前一日雨量、風速", "",
                  "同日與前一日 ρ 使用同一批列（前一日值存在者）。落後變數以完整版資料建立，"
                  "只有前一列日期確實為 date − 1 天才取值。", "", _md_table(tl), ""]
    lines += [
        "## 限制說明",
        "",
        "1. **相關不代表因果**：本分析僅描述氣象變數與 PM2.5 的共同變動，未控制其他因素（如排放源、大氣穩定度、境外傳輸）。",
        "2. **資料列非獨立**：部分空品站共用同一氣象站，且同一天各站天氣與污染具空間相關；"
        "樣本數被高估，p 值偏小，僅供參考。解讀以相關係數大小、日期 block bootstrap 信賴區間與測站層級一致性為主。",
        "3. **只有 2025 一年資料**：冬季為同年 1、2、12 月，並非跨年連續的同一個冬季。",
        "4. **東區（花蓮）只有 1 個測站**，該區結果僅供參考。",
        "5. **微量雨記為 0 mm**：雨量 = 0 包含微量降雨日，「無雨」組並非完全無降雨。",
        f"6. **僅使用完整資料列，可能有選樣偏誤**：完整版 {int(any_core['n_total']):,} 列中有 "
        f"{int(any_core['n_missing'])} 列（{any_core['missing_rate']:.2%}）至少一個核心變數缺值而被排除；"
        f"各變數缺值：{miss_txt}。",
        "",
    ]
    path = C.TABLE_DIR / "rq3_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    _outputs.append(("摘要", "tables/rq3/rq3_summary.md"))
    print(f"  [摘要] {path.relative_to(C.REPO_ROOT)}")


def main():
    t0 = time.time()
    started = datetime.now()
    _outputs.clear()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    use_zh = plots.setup_font()
    print(f"中文字型：{'可用' if use_zh else '找不到，圖表改用英文標籤'}")

    print("讀檔與檢查 …")
    df = load_data.load_complete()
    full = load_data.load_full()
    print(f"  完整資料 {len(df):,} 列、完整版（含缺值）{len(full):,} 列，(aq_station_id, date) 無重複")

    print("步驟 1：描述統計")
    desc = describe.descriptive_table(df)
    zero_rain = describe.zero_rain_table(df)
    missing = describe.missing_table(full)
    _save_table(desc, "table_1_descriptive.csv", "步驟 1")
    _save_table(zero_rain, "table_1c_zero_rain.csv", "步驟 1")
    _save_table(missing, "table_1b_missing.csv", "步驟 1")
    _save_fig(plots.plot_distributions, "fig_1_distributions.png", "步驟 1", df)

    print(f"步驟 2：三層相關分析（block bootstrap {C.N_BOOTSTRAP} 次）")
    corr_tbl = correlation.correlation_table(df)
    _save_table(corr_tbl, "table_2_correlation.csv", "步驟 2")
    _save_fig(plots.plot_corr_heatmap_overall, "fig_2a_corr_heatmap_overall.png", "步驟 2",
              correlation.spearman_matrix(df))
    _save_fig(lambda p: plots.plot_corr_by_group(corr_tbl, "季節", p), "fig_2b_corr_by_season.png", "步驟 2")
    _save_fig(lambda p: plots.plot_corr_by_group(corr_tbl, "地區", p), "fig_2c_corr_by_region.png", "步驟 2")

    print("步驟 3：測站層級一致性")
    station_tbl = correlation.station_correlation_table(df)
    station_sum = correlation.station_consistency_summary(station_tbl)
    _save_table(station_tbl, "table_3_station_correlation.csv", "步驟 3")
    _save_table(station_sum, "table_3b_station_consistency.csv", "步驟 3")
    _save_fig(plots.plot_station_correlation, "fig_3_station_correlation.png", "步驟 3", station_tbl)

    print("步驟 4：依天氣條件分組比較")
    thresholds = group_compare.compute_thresholds(df)
    df_g = group_compare.assign_groups(df, thresholds)
    summ = group_compare.group_summary(df_g)
    tests_tbl, posthoc_tbl = group_compare.group_tests(df_g)
    _save_table(thresholds, "table_4a_thresholds.csv", "步驟 4")
    _save_table(summ, "table_4b_group_summary.csv", "步驟 4")
    _save_table(tests_tbl, "table_4c_group_tests.csv", "步驟 4")
    if len(posthoc_tbl):
        _save_table(posthoc_tbl, "table_4d_posthoc.csv", "步驟 4")
    _save_fig(plots.plot_group_boxplots, "fig_4_boxplots.png", "步驟 4", df_g, thresholds)
    _save_fig(plots.plot_rain_by_season, "fig_4b_boxplots_by_season.png", "步驟 4", df_g)

    print("步驟 5：散佈圖（全體 |Spearman ρ| 最大的 2 個變數）")
    overall = corr_tbl[corr_tbl["layer"] == "全體"].copy()
    overall["abs_rho"] = overall["spearman_rho"].abs()
    top2 = overall.nlargest(2, "abs_rho")
    for _, r in top2.iterrows():
        _save_fig(plots.plot_scatter, f"fig_5_scatter_{r['variable']}.png", "步驟 5",
                  df, r["variable"], r["spearman_rho"])

    lag_tbl = None
    if C.RUN_LAG:
        print("步驟 6：落後效應")
        lag_df = lag_effect.build_lag_dataset(full)
        if len(lag_df) != len(df):
            raise load_data.DataValidationError(
                f"落後資料篩選後 {len(lag_df)} 列 ≠ 完整資料 {len(df)} 列")
        lag_tbl = lag_effect.lag_correlation_table(lag_df)
        _save_table(lag_tbl, "table_6_lag_correlation.csv", "步驟 6")
    else:
        print("步驟 6：RUN_LAG = False，略過")

    print("產生摘要與執行紀錄")
    write_summary(corr_tbl, station_sum, tests_tbl, posthoc_tbl, missing, zero_rain, lag_tbl,
                  len(df), use_zh)

    log = [
        "RQ3 執行紀錄",
        f"開始時間：{started:%Y-%m-%d %H:%M:%S}",
        f"結束時間：{datetime.now():%Y-%m-%d %H:%M:%S}",
        f"耗時：{time.time() - t0:.1f} 秒",
        f"主要分析資料：{C.DATA_COMPLETE.relative_to(C.REPO_ROOT).as_posix()}（{len(df):,} 列）",
        f"缺值摘要資料：{C.DATA_FULL.relative_to(C.REPO_ROOT).as_posix()}（{len(full):,} 列）",
        f"空品站數：{df['aq_station_id'].nunique()}；氣象站數：{df['weather_station_id'].nunique()}",
        f"(aq_station_id, date) 重複數：{int(df.duplicated(C.KEY_COLS).sum())}",
        f"bootstrap 次數：{C.N_BOOTSTRAP}；random_state：{C.RANDOM_STATE}",
        f"RUN_LAG：{C.RUN_LAG}",
        f"中文字型：{'可用' if use_zh else '不可用（英文標籤）'}",
        f"套件版本：pandas {pd.__version__}、numpy {np.__version__}、"
        f"scipy {__import__('scipy').__version__}、matplotlib {__import__('matplotlib').__version__}",
        "",
        "輸出檔案（相對於 outputs/）：",
        *[f"  [{step}] {name}" for step, name in _outputs],
        "  [紀錄] tables/rq3/rq3_run_log.txt",
    ]
    (C.TABLE_DIR / "rq3_run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"完成，耗時 {time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
