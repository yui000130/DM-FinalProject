"""讀檔與資料檢查。不符規格就丟出例外停止。"""
from __future__ import annotations

import pandas as pd

from . import config as C


class DataValidationError(RuntimeError):
    """資料與預期規格不符。"""


def read_dataset(path) -> pd.DataFrame:
    """以規定格式讀入：ID 欄為字串，date 明確以 %Y-%m-%d 解析。"""
    df = pd.read_csv(path, dtype={c: str for c in C.ID_COLS}, encoding="utf-8")
    df["date"] = pd.to_datetime(df["date"], format=C.DATE_FORMAT)
    return df


def validate(df: pd.DataFrame, expected_rows: int | None, require_complete: bool) -> None:
    missing_cols = [c for c in C.REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"缺少欄位：{missing_cols}")
    if expected_rows is not None and len(df) != expected_rows:
        raise DataValidationError(f"列數 {len(df)} ≠ 預期 {expected_rows}")
    n_dup = int(df.duplicated(C.KEY_COLS).sum())
    if n_dup:
        raise DataValidationError(f"(aq_station_id, date) 有 {n_dup} 筆重複")
    n_st = df["aq_station_id"].nunique()
    if n_st != C.EXPECTED_N_STATIONS:
        raise DataValidationError(f"空品站數 {n_st} ≠ 預期 {C.EXPECTED_N_STATIONS}")
    if require_complete:
        n_na = int(df[C.CORE_VARS].isna().any(axis=1).sum())
        if n_na:
            raise DataValidationError(f"完整資料中仍有 {n_na} 列核心變數缺值")
    bad_season = set(df["season"].dropna().unique()) - set(C.SEASON_ORDER)
    bad_region = set(df["geographic_region"].dropna().unique()) - set(C.REGION_ORDER)
    if bad_season or bad_region:
        raise DataValidationError(f"未知的季節／地區值：{bad_season | bad_region}")


def load_complete() -> pd.DataFrame:
    """主要分析資料（6,090 列，五個核心變數皆有值）。"""
    df = read_dataset(C.DATA_COMPLETE)
    validate(df, C.EXPECTED_ROWS_COMPLETE, require_complete=True)
    return df


def load_full() -> pd.DataFrame:
    """完整版資料（6,205 列，含 NaN）；只用於缺值摘要與建立落後變數。"""
    df = read_dataset(C.DATA_FULL)
    validate(df, C.EXPECTED_ROWS_FULL, require_complete=False)
    return df
