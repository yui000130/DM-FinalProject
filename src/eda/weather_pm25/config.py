"""RQ3 分析設定：路徑、分級門檻、變數名稱、中文標籤、顏色。

資料注意事項（亦寫入輸出摘要）：
- 期間 2025-01-01 ～ 2025-12-31；冬季 = 同一年的 1、2、12 月，不是跨年連續冬季。
- 微量雨（T）在前處理已記為 0.0 mm。
- 部分空品站共用同一個氣象站，同一天各站天氣也高度相似 → 資料列不是獨立樣本，
  p 值會偏小，解讀以相關係數大小與測站層級一致性為主。
- 花蓮（東區）只有 1 個測站，該區結果僅供參考。
"""
from pathlib import Path

# ---------------------------------------------------------------- 路徑
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_COMPLETE = REPO_ROOT / "data" / "processed" / "integrated_dataset_complete.csv"
DATA_FULL = REPO_ROOT / "data" / "processed" / "integrated_dataset.csv"
FIG_DIR = REPO_ROOT / "outputs" / "figures" / "rq3"
TABLE_DIR = REPO_ROOT / "outputs" / "tables" / "rq3"

# ---------------------------------------------------------------- 預期資料規格
EXPECTED_ROWS_COMPLETE = 6090
EXPECTED_ROWS_FULL = 6205
EXPECTED_N_STATIONS = 17
DATE_FORMAT = "%Y-%m-%d"
ID_COLS = ["aq_station_id", "weather_station_id"]
KEY_COLS = ["aq_station_id", "date"]

# ---------------------------------------------------------------- 變數
WEATHER_VARS = ["temperature", "humidity", "rainfall", "wind_speed"]
TARGET = "pm25"
CORE_VARS = WEATHER_VARS + [TARGET]
GROUP_COLS = ["season", "month", "geographic_region", "region",
              "aq_station_id", "aq_station_name", "weather_station_id", "date"]
REQUIRED_COLS = CORE_VARS + GROUP_COLS

# ---------------------------------------------------------------- 類別順序與標籤
SEASON_ORDER = ["Spring", "Summer", "Autumn", "Winter"]
REGION_ORDER = ["North", "West", "South", "East"]

# 中文標籤（字型可用時）與英文退回標籤（找不到中文字型時）
VAR_LABELS_ZH = {
    "temperature": "溫度（°C）",
    "humidity": "相對濕度（%）",
    "rainfall": "雨量（mm）",
    "wind_speed": "風速（m/s）",
    "pm25": "PM2.5（μg/m³）",
}
VAR_LABELS_EN = {
    "temperature": "Temperature (°C)",
    "humidity": "Relative humidity (%)",
    "rainfall": "Rainfall (mm)",
    "wind_speed": "Wind speed (m/s)",
    "pm25": "PM2.5 (μg/m³)",
}
VAR_SHORT_ZH = {"temperature": "溫度", "humidity": "相對濕度", "rainfall": "雨量",
                "wind_speed": "風速", "pm25": "PM2.5"}
SEASON_LABELS_ZH = {"Spring": "春", "Summer": "夏", "Autumn": "秋", "Winter": "冬"}
REGION_LABELS_ZH = {"North": "北區（新北）", "West": "西區（臺中）",
                    "South": "南區（屏東）", "East": "東區（花蓮）"}
GROUP_LEVEL_LABELS_ZH = {"no_rain": "無雨", "rain": "有雨", "low": "低", "mid": "中", "high": "高"}

# 地區、季節顏色：所有圖一致
SEASON_COLORS = {"Spring": "#4daf4a", "Summer": "#e41a1c", "Autumn": "#ff7f00", "Winter": "#377eb8"}
REGION_COLORS = {"North": "#1b9e77", "West": "#d95f02", "South": "#7570b3", "East": "#e7298a"}

DATA_SCOPE_NOTE_ZH = "資料範圍：2025 年，17 個空品站"
DATA_SCOPE_NOTE_EN = "Data: 2025, 17 air-quality stations"

# ---------------------------------------------------------------- 步驟 4 分組門檻
# 之後要和關聯規則組（RQ5）統一，修改這裡即可。
# "zero"：rainfall == 0 為無雨，> 0 為有雨
# ("quantile", [q1, q2])：以全體資料分位數切成低／中／高（低 ≤ q1 門檻 < 中 ≤ q2 門檻 < 高）
# ("fixed", [c1, c2])：直接指定數值門檻
GROUPING_RULES = {
    "rainfall": ("zero", None),
    "wind_speed": ("quantile", [1 / 3, 2 / 3]),
    "humidity": ("quantile", [1 / 3, 2 / 3]),
    "temperature": ("quantile", [1 / 3, 2 / 3]),
}

# ---------------------------------------------------------------- 統計設定
RANDOM_STATE = 42
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
ALPHA = 0.05

# 相關強度（以 |Spearman ρ| 判斷）：< 0.1 微弱、0.1–0.3 弱、0.3–0.5 中、≥ 0.5 強
CORR_STRENGTH_BINS = [(0.1, "微弱"), (0.3, "弱"), (0.5, "中"), (float("inf"), "強")]
# rank-biserial r（|r|）：Cohen 慣例 0.1 / 0.3 / 0.5
RB_EFFECT_BINS = [(0.1, "可忽略"), (0.3, "小"), (0.5, "中"), (float("inf"), "大")]
# ε²：0.01 / 0.06 / 0.14
EPS2_EFFECT_BINS = [(0.01, "可忽略"), (0.06, "小"), (0.14, "中"), (float("inf"), "大")]

# ---------------------------------------------------------------- 步驟 6（選做）
RUN_LAG = True
LAG_VARS = ["rainfall", "wind_speed"]

# ---------------------------------------------------------------- 圖
FIG_DPI = 200
CJK_FONT_CANDIDATES = ["Microsoft JhengHei", "Microsoft JhengHei UI", "Noto Sans CJK TC",
                       "Noto Sans TC", "PingFang TC", "Heiti TC", "SimHei"]
