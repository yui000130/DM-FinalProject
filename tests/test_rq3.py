"""RQ3（氣象 × PM2.5）核心函式測試。全部使用合成資料，不需要正式資料檔。

執行：python -m pytest tests/test_rq3.py  或  python -m unittest tests.test_rq3
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eda.weather_pm25 import config as C  # noqa: E402
from src.eda.weather_pm25 import correlation, group_compare, lag_effect  # noqa: E402
from src.eda.weather_pm25.stats_utils import bh_fdr  # noqa: E402

SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
REGION_OF_STATION = {"1": "North", "2": "North", "3": "West", "4": "South", "5": "East"}


def synthetic(n_days=365, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    for sid, reg in REGION_OF_STATION.items():
        for d in dates:
            wind = rng.gamma(2, 1)
            rain = 0.0 if rng.random() < 0.6 else rng.exponential(10)
            rows.append(dict(date=d, month=d.month, season=SEASON_OF_MONTH[d.month],
                             aq_station_id=sid, aq_station_name=f"站{sid}", geographic_region=reg,
                             region="Urban", weather_station_id=f"W{sid}",
                             temperature=rng.normal(24, 5), humidity=rng.normal(75, 10),
                             rainfall=rain, wind_speed=wind,
                             pm25=max(0.0, 20 - 3 * wind - 0.1 * rain + rng.normal(0, 3))))
    return pd.DataFrame(rows)


class TestThresholds(unittest.TestCase):
    def test_grouping_thresholds_and_assignment(self):
        df = pd.DataFrame({"rainfall": [0, 0, 0.5, 3, 0, 10],
                           "wind_speed": [1, 2, 3, 4, 5, 6],
                           "humidity": [10, 20, 30, 40, 50, 60],
                           "temperature": [6, 5, 4, 3, 2, 1]})
        thr = group_compare.compute_thresholds(df)
        ws = thr[thr["variable"] == "wind_speed"].sort_values("cut_index")["threshold"].tolist()
        self.assertAlmostEqual(ws[0], df["wind_speed"].quantile(1 / 3))
        self.assertAlmostEqual(ws[1], df["wind_speed"].quantile(2 / 3))
        g = group_compare.assign_groups(df, thr)
        self.assertEqual(g["grp_rainfall"].tolist(),
                         ["no_rain", "no_rain", "rain", "rain", "no_rain", "rain"])
        # 低 ≤ 切點1 < 中 ≤ 切點2 < 高
        self.assertEqual(g["grp_wind_speed"].tolist(), ["low", "low", "mid", "mid", "high", "high"])
        for v in ["wind_speed", "humidity", "temperature"]:
            self.assertEqual(g[f"grp_{v}"].isna().sum(), 0)


class TestLag(unittest.TestCase):
    def test_lag_does_not_cross_date_gap(self):
        full = pd.DataFrame({
            "aq_station_id": ["A"] * 5 + ["B"] * 2,
            "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-04", "2025-01-05",
                                    "2025-01-06", "2025-01-01", "2025-01-02"]),
            "rainfall": [1.0, 2.0, 3.0, np.nan, 5.0, 10.0, 20.0],
            "wind_speed": [0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0],
        })
        out = lag_effect.add_lag1(full).set_index(["aq_station_id", "date"])
        a = out.loc["A"]
        self.assertTrue(np.isnan(a.loc["2025-01-01", "rainfall_lag1"]))     # 第一天
        self.assertEqual(a.loc["2025-01-02", "rainfall_lag1"], 1.0)
        self.assertTrue(np.isnan(a.loc["2025-01-04", "rainfall_lag1"]))     # 1/3 缺口
        self.assertTrue(np.isnan(a.loc["2025-01-04", "wind_speed_lag1"]))
        self.assertEqual(a.loc["2025-01-05", "rainfall_lag1"], 3.0)
        self.assertTrue(np.isnan(a.loc["2025-01-06", "rainfall_lag1"]))     # 前一天缺值
        self.assertEqual(a.loc["2025-01-06", "wind_speed_lag1"], 0.4)
        # 不跨測站
        self.assertTrue(np.isnan(out.loc[("B", pd.Timestamp("2025-01-01")), "rainfall_lag1"]))
        self.assertEqual(out.loc[("B", pd.Timestamp("2025-01-02")), "rainfall_lag1"], 10.0)


class TestCorrelation(unittest.TestCase):
    def test_correlation_table_shape(self):
        df = synthetic(n_days=120)
        tbl = correlation.correlation_table(df, n_boot=50)
        n_groups = 1 + len(C.SEASON_ORDER) + len(C.REGION_ORDER)
        self.assertEqual(len(tbl), n_groups * len(C.WEATHER_VARS))  # 9 × 4 = 36
        self.assertEqual(list(tbl.columns), [
            "layer", "group", "variable", "n", "pearson_r", "pearson_p", "pearson_p_fdr",
            "spearman_rho", "spearman_p", "spearman_p_fdr", "rho_ci_low", "rho_ci_high", "strength"])
        ws = tbl[(tbl["layer"] == "全體") & (tbl["variable"] == "wind_speed")].iloc[0]
        self.assertLess(ws["spearman_rho"], -0.3)
        self.assertLessEqual(ws["rho_ci_low"], ws["spearman_rho"])
        self.assertGreaterEqual(ws["rho_ci_high"], ws["spearman_rho"])

    def test_station_table_has_all_stations(self):
        df = synthetic(n_days=60)
        tbl = correlation.station_correlation_table(df)
        self.assertEqual(tbl["aq_station_id"].nunique(), len(REGION_OF_STATION))
        self.assertEqual(len(tbl), len(REGION_OF_STATION) * len(C.WEATHER_VARS))
        self.assertTrue(tbl["spearman_p_fdr"].notna().all())

    def test_bootstrap_is_reproducible(self):
        df = synthetic(n_days=60)
        a = correlation.block_bootstrap_spearman_ci(df, C.WEATHER_VARS, n_boot=30)
        b = correlation.block_bootstrap_spearman_ci(df, C.WEATHER_VARS, n_boot=30)
        self.assertEqual(a, b)


class TestFDR(unittest.TestCase):
    def test_bh_matches_reference(self):
        p = [0.01, 0.04, 0.03, 0.005, np.nan]
        # 參考值（statsmodels multipletests fdr_bh）：[0.02, 0.04, 0.04, 0.02]
        np.testing.assert_allclose(bh_fdr(p)[:4], [0.02, 0.04, 0.04, 0.02])
        self.assertTrue(np.isnan(bh_fdr(p)[4]))


if __name__ == "__main__":
    unittest.main()
