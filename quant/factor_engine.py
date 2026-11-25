# -*- coding: utf-8 -*-
"""
模块 2：因子计算与截面预处理。

时间序列部分只使用 shift(正数) 和以“当前行”结尾的 rolling。
这两种操作读到的都是今天和更早的行情。

截面标准化、去极值、行业中性化按日期分组。
每一个交易日的处理只看当天的股票，不看前后交易日。

未来收益率不在这里计算，避免标签列和特征列放在一起后被误加进模型。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config import Config
from quant.common import save_table

logger = logging.getLogger("quant.factor")

# 正态分布下，MAD 乘这个常数后和标准差同一量纲。1 / Φ^{-1}(0.75) ≈ 1.4826。
MAD_SCALE = 1.4826


def _assert_time_order(df: pd.DataFrame) -> None:
    delta = df.groupby("code", sort=False)["date"].diff()
    if (delta.dropna() <= pd.Timedelta(0)).any():
        raise RuntimeError("因子计算要求同一股票的日期严格递增，否则 shift 会取错日子。")


def _rolling(df: pd.DataFrame, col: str, window: int, how: str) -> pd.Series:
    """窗口以当前行为右端点，只包含当前行和更早的 window-1 行。"""
    roller = df.groupby("code", sort=False)[col].rolling(window, min_periods=window)
    if how == "mean":
        stat = roller.mean()
    elif how == "std":
        stat = roller.std(ddof=0)
    else:
        raise ValueError(how)
    stat = stat.reset_index(level=0, drop=True)
    return stat.reindex(df.index)


def compute_raw_factors(bars: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    在完整交易日历上计算原始因子。
    面板是平衡的，所以 shift(20) 就是 20 个交易日之前，不是“往前数 20 根存在的 K 线”。
    上市之前的价格是空的，这些位置的因子保持为空，不会拿上市后的价格去填。
    """
    df = bars.sort_values(["code", "date"]).reset_index(drop=True)
    _assert_time_order(df)
    names = cfg.feature_cols()
    raw_names = cfg.raw_feature_cols()
    name_of = dict(zip(names, raw_names))

    close_past_mom = df.groupby("code", sort=False)["close"].shift(cfg.MOM_WINDOW)
    close_past_rev = df.groupby("code", sort=False)["close"].shift(cfg.REVERSAL_WINDOW)
    close_past_1 = df.groupby("code", sort=False)["close"].shift(1)

    # 动量：今天收盘相对 N 个交易日前收盘的涨幅。分子分母都已经发生。
    df[name_of[f"mom_{cfg.MOM_WINDOW}"]] = df["close"] / close_past_mom - 1.0
    # 短期反转：同样的过去涨幅取负号。涨得多的股票因子更低。
    df[name_of[f"reversal_{cfg.REVERSAL_WINDOW}"]] = -(df["close"] / close_past_rev - 1.0)

    df[name_of[f"turnover_mean_{cfg.TURNOVER_WINDOW}"]] = _rolling(
        df, "turnover", cfg.TURNOVER_WINDOW, "mean"
    )

    middle = _rolling(df, "close", cfg.BOLL_WINDOW, "mean")
    width = _rolling(df, "close", cfg.BOLL_WINDOW, "std")
    # 布林带偏离度 = (收盘 - 中轨) / (k * 标准差)。
    # 0 在中轨上，1 在上轨上（上轨 = 中轨 + k * 标准差），-1 在下轨上。
    df[name_of[f"boll_bias_{cfg.BOLL_WINDOW}"]] = (df["close"] - middle) / (cfg.BOLL_K * width)

    daily_ret = df["close"] / close_past_1 - 1.0
    df["_daily_ret"] = daily_ret
    df[name_of[f"volatility_{cfg.VOL_WINDOW}"]] = _rolling(df, "_daily_ret", cfg.VOL_WINDOW, "std")

    amount_mean = _rolling(df, "amount", cfg.AMOUNT_WINDOW, "mean")
    df[name_of[f"amount_ratio_{cfg.AMOUNT_WINDOW}"]] = df["amount"] / amount_mean

    df = df.drop(columns=["_daily_ret"])
    df[list(raw_names)] = df[list(raw_names)].replace([np.inf, -np.inf], np.nan)
    logger.info("原始因子已计算，行数 %s", len(df))
    return df


def mad_winsorize_series(values: pd.Series, n_mad: float) -> pd.Series:
    """
    当天截面去极值。中位数和 MAD 只由这一列里的非空值计算。
    超过一半的值相等时 MAD 为 0，这一天不再截断。
    """
    valid = values.dropna()
    if len(valid) < 3:
        return values
    center = float(valid.median())
    mad = float((valid - center).abs().median())
    scale = MAD_SCALE * mad
    if not np.isfinite(scale) or scale == 0:
        return values
    lower = center - n_mad * scale
    upper = center + n_mad * scale
    return values.clip(lower=lower, upper=upper)


def zscore_series(values: pd.Series) -> pd.Series:
    """当天截面 Z-Score。标准差用总体标准差（除以 N）。常数列记为 0。"""
    valid = values.dropna()
    out = values.copy()
    if len(valid) < 2:
        return pd.Series(np.nan, index=values.index)
    center = float(valid.mean())
    scale = float(valid.std(ddof=0))
    if not np.isfinite(scale) or scale == 0:
        out.loc[valid.index] = 0.0
        return out
    return (values - center) / scale


def neutralize_cross_section(values: pd.Series, industry: pd.Series) -> pd.Series:
    """
    当天截面回归：因子 = 截距 + 行业哑变量 + 残差。
    返回残差。哑变量丢掉一列，避免和截距完全共线。
    行业少于 2 个，或样本太少时，原样返回，残差没有定义。
    缺失行业记为 UNKNOWN，仍然参加当天的回归。
    """
    out = values.copy()
    frame = pd.DataFrame({"y": values, "industry": industry.fillna("UNKNOWN")}).dropna(subset=["y"])
    if frame.empty or frame["industry"].nunique() < 2 or len(frame) < 8:
        return out
    dummies = pd.get_dummies(frame["industry"], drop_first=True, dtype=float)
    if dummies.shape[1] == 0:
        return out
    design = np.column_stack([np.ones(len(frame)), dummies.to_numpy(dtype=float)])
    target = frame["y"].to_numpy(dtype=float)
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    out.loc[frame.index] = target - design @ beta
    return out


def _apply_by_date(df: pd.DataFrame, col: str, func) -> pd.Series:
    """按交易日处理截面。显式循环，避免不同 pandas 版本对 transform 返回值拼接不一致。"""
    parts: list[pd.Series] = []
    for _, group in df.groupby("date", sort=False):
        piece = func(group[col])
        if not isinstance(piece, pd.Series):
            piece = pd.Series(piece, index=group.index)
        parts.append(piece.reindex(group.index))
    return pd.concat(parts).sort_index()


def _neutralize_by_date(df: pd.DataFrame, col: str) -> pd.Series:
    parts: list[pd.Series] = []
    for _, group in df.groupby("date", sort=False):
        parts.append(neutralize_cross_section(group[col], group["industry"]))
    return pd.concat(parts).sort_index()


def preprocess_cross_section(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    只在“已上市、当天可交易、属于当日股票池”的行上做截面处理。
    停牌股不进入中位数、标准差和行业回归。

    顺序是：MAD 去极值，行业中性化，再做 Z-Score。
    去极值放在回归前面，极端值对行业系数的拉动更小。
    标准化放在最后，各个因子进入模型时量纲接近。
    """
    out = df.copy()
    raw_cols = list(cfg.raw_feature_cols())
    final_cols = list(cfg.feature_cols())
    for col in final_cols:
        out[col] = np.nan

    mask = out["listed"].astype(bool) & out["tradable"].astype(bool) & out["in_universe"].astype(bool)
    if int(mask.sum()) == 0:
        raise RuntimeError("没有可交易样本，无法做截面标准化")
    work = out.loc[mask].copy()

    for raw_col, final_col in zip(raw_cols, final_cols):
        work[final_col] = _apply_by_date(work, raw_col, lambda s: mad_winsorize_series(s, cfg.MAD_N))

    industry = work["industry"] if "industry" in work.columns else pd.Series(pd.NA, index=work.index)
    work["industry"] = industry
    has_industry = work["industry"].dropna()
    has_industry = has_industry[has_industry.astype(str).str.len() > 0]
    do_neutral = has_industry.nunique() >= 2
    if do_neutral:
        logger.info("按日期做行业中性化，行业数 %s", int(has_industry.nunique()))
        for final_col in final_cols:
            work[final_col] = _neutralize_by_date(work, final_col)
    else:
        logger.info("没有可用的行业分类，行业中性化接口已跳过。因子保留去极值后的数值，再做 Z-Score。")

    for final_col in final_cols:
        work[final_col] = _apply_by_date(work, final_col, zscore_series)

    work[final_cols] = work[final_cols].replace([np.inf, -np.inf], np.nan)
    out.loc[work.index, final_cols] = work[final_cols]
    for col in final_cols:
        missing = float(out.loc[mask, col].isna().mean())
        logger.info("因子 %s 在可交易样本上的缺失比例 %.2f%%", col, missing * 100)
    return out


def build_factor_panel(bars: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if not {"listed", "tradable", "in_universe"}.issubset(bars.columns):
        raise RuntimeError("行情缺少 listed / tradable / in_universe，请先走数据清洗。")
    panel = compute_raw_factors(bars, cfg)
    if "industry" not in panel.columns:
        panel["industry"] = pd.NA
    panel = preprocess_cross_section(panel, cfg)
    keep = [
        "date",
        "code",
        "industry",
        "listed",
        "tradable",
        "in_universe",
        *cfg.raw_feature_cols(),
        *cfg.feature_cols(),
    ]
    return panel[keep].sort_values(["date", "code"]).reset_index(drop=True)


def save_factors(panel: pd.DataFrame, path) -> None:
    save_table(panel, path)
