# 資料探勘期末專題 — RQ3：氣象條件與 PM2.5 的關聯分析

國立中興大學 資料探勘期末專題「結合氣象與空氣品質歷史資料之時空關聯分析與污染型態探勘」中，研究問題 **RQ3** 的分析程式與結果。

📄 **分析報告：[reports/RQ3_氣象與PM2.5關聯分析報告.md](reports/RQ3_氣象與PM2.5關聯分析報告.md)**

## 內容

```
data/processed/            前處理完成的資料（來源：組員的前處理 repo jerry762/NCHU-CS-DM）
  integrated_dataset_complete.csv   主要分析資料（6,090 列）
  integrated_dataset.csv            完整版（6,205 列，含缺值）
src/eda/weather_pm25/      RQ3 分析程式
  config.py                路徑、分組門檻、變數標籤、顏色、統計設定
  load_data.py             讀檔與資料檢查
  describe.py              步驟 1：描述統計、缺值
  correlation.py           步驟 2、3：三層相關、block bootstrap CI、測站一致性
  group_compare.py         步驟 4：分組比較（Mann–Whitney、Kruskal–Wallis、事後檢定）
  lag_effect.py            步驟 6：落後效應
  plots.py                 所有繪圖
  stats_utils.py           BH-FDR 校正、強度標籤
  run_rq3.py               一鍵執行入口
tests/test_rq3.py          單元測試（合成資料）
outputs/                   圖（figures/rq3）與表（tables/rq3）
reports/                   分析報告
```

## 執行

需要 Python 3.12。

```bash
pip install -r requirements.txt
python -m src.eda.weather_pm25.run_rq3                  # 約 1 分鐘，輸出到 outputs/
python -m unittest discover -s tests -p "test_rq3.py"   # 單元測試
```

- 分組門檻在 `src/eda/weather_pm25/config.py` 的 `GROUPING_RULES` 修改。
- 落後效應分析由同一個檔案裡的 `RUN_LAG` 開關控制。
- 所有隨機步驟都固定 `random_state = 42`。

## 資料來源

中央氣象署歷史氣象觀測資料、環境部空氣品質監測 PM2.5 日均值。
