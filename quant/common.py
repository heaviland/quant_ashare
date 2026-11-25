# -*- coding: utf-8 -*-
"""日期、股票代码和表格读写的小工具。不包含行情计算。"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger("quant.common")


def normalize_code(value: object) -> str:
    """把 1、'1'、'000001.SZ'、'000001.0' 统一成 6 位字符串。"""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "nat"}:
        return ""
    if text.endswith(".0"):
        text = text[:-2]
    text = text.split(".")[0]
    if not text.isdigit():
        return ""
    return text.zfill(6)


def to_ts_code(code: str) -> str:
    """tushare 股票代码。6/9 开头上交所，0/3 深交所，4/8 北交所。"""
    code = normalize_code(code)
    if code.startswith(("6", "9")):
        return f"{code}.SH"
    if code.startswith(("0", "3")):
        return f"{code}.SZ"
    if code.startswith(("4", "8")):
        return f"{code}.BJ"
    return f"{code}.SZ"


def to_ts_index(code: str) -> str:
    """沪深 300、中证 500 在 tushare 里都是 .SH。"""
    return f"{normalize_code(code)}.SH"


def normalize_timestamp(series: pd.Series) -> pd.Series:
    """统一到无时区的日期（当天 00:00）。"""
    out = pd.to_datetime(series, errors="coerce")
    if isinstance(out.dtype, pd.DatetimeTZDtype):
        out = out.dt.tz_convert(None)
    return out.dt.normalize()


def find_column(df: pd.DataFrame, keywords: list[str]) -> str:
    """
    按列名找列。先精确匹配，再做包含匹配。
    包含匹配会跳过 pre_close、前收盘，避免把“前收盘价”当成收盘价。
    """
    columns = [str(col).strip() for col in df.columns]
    lowered = [col.lower() for col in columns]
    for key in keywords:
        key_l = key.lower()
        for col, low in zip(columns, lowered):
            if low == key_l:
                return col
    for key in keywords:
        key_l = key.lower()
        for col, low in zip(columns, lowered):
            if "pre_" in low or "前收" in col:
                continue
            if key_l in low:
                return col
    raise KeyError(f"找不到列 {keywords}，实际列名: {list(df.columns)}")


def save_table(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("已写入 %s，行数 %s", path, len(df))
    return path


def load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"找不到缓存文件: {path}")
    return pd.read_parquet(path)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
