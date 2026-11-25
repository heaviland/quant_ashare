# -*- coding: utf-8 -*-
"""
因果性自检。

这些检查使用合成数据，不访问网络。
它们确认：过去的因子不随未来价格改变，标签只会在未来窗口内改变，
训练折和测试折之间留出了标签窗口，持仓权重从下一个交易日才生效。
"""

from __future__ import annotations

import logging
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from quant.backtest import build_weights, compute_atr_wide, run_backtest, simulate_atr_book
from quant.data_pipeline import apply_price_adjust, clean_bars
from quant.factor_engine import build_factor_panel, compute_raw_factors
from quant.ml_model import make_label_frame, purge_train_positions, train_and_score
from quant.param_search import split_search_dates

logger = logging.getLogger("quant.checks")


def _assert_close(actual, expected, what: str) -> None:
    if not np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), equal_nan=True, rtol=1e-8, atol=1e-8):
        raise AssertionError(f"{what} 与预期不一致")


def check_negative_shift_scope() -> None:
    """负向 shift 只允许出现在标签模块。价格填充也不使用 bfill。"""
    root = Path(__file__).resolve().parent
    shift_offenders = []
    bfill_offenders = []
    for path in root.glob("*.py"):
        if path.name == "checks.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "shift(-" in text and path.name != "ml_model.py":
            shift_offenders.append(path.name)
        if ".bfill(" in text:
            bfill_offenders.append(path.name)
    if shift_offenders:
        raise AssertionError(f"这些文件读取了未来位移: {shift_offenders}")
    if bfill_offenders:
        raise AssertionError(f"这些文件使用了 bfill: {bfill_offenders}")
    label_src = (root / "ml_model.py").read_text(encoding="utf-8")
    if "shift(-" not in label_src:
        raise AssertionError("标签模块里没有未来位移，标签可能已丢失")


def check_adjust_formula() -> None:
    raw = pd.Series([10.0, 10.0, 11.0])
    factor = pd.Series([1.0, 2.0, 2.0])
    qfq = apply_price_adjust(raw, factor, "qfq")
    hfq = apply_price_adjust(raw, factor, "hfq")
    _assert_close(qfq, [5.0, 10.0, 11.0], "前复权价格")
    _assert_close(hfq, [10.0, 20.0, 22.0], "后复权价格")
    _assert_close(qfq.pct_change(), hfq.pct_change(), "前复权与后复权收益率")
    prefixed = apply_price_adjust(raw, pd.Series([np.nan, 2.0, 2.0]), "hfq")
    if not np.isnan(prefixed.iloc[0]):
        raise AssertionError("复权因子开头的空缺被回填了")


def check_purge() -> None:
    train = np.arange(0, 100)
    kept = purge_train_positions(train, test_start=100, horizon=5)
    if kept.max() != 94 or 95 in set(kept) or 94 not in set(kept):
        raise AssertionError("标签净化边界不正确，位置 94 应保留，位置 95 应丢掉")


def check_ffill_not_bfill(cfg: Config) -> None:
    dates = pd.bdate_range("2022-01-03", periods=4)
    raw = pd.DataFrame(
        {
            "date": dates,
            "code": "000001",
            "open": [10.0, np.nan, 13.0, 14.0],
            "high": [10.5, np.nan, 13.2, 14.2],
            "low": [9.5, np.nan, 12.8, 13.8],
            "close": [10.0, np.nan, 13.0, 14.0],
            "volume": [100.0, np.nan, 120.0, 0.0],
            "amount": [1000.0, np.nan, 1500.0, 0.0],
            "turnover": [0.01, np.nan, 0.02, 0.0],
        }
    )
    bars = clean_bars(raw, pd.Series(dates), cfg)
    hole = bars.loc[bars["date"] == dates[1]].iloc[0]
    resume = bars.loc[bars["date"] == dates[2]].iloc[0]
    quiet = bars.loc[bars["date"] == dates[3]].iloc[0]
    if hole["close"] != 10.0:
        raise AssertionError("停牌日价格没有沿用前收，可能使用了未来价格")
    if bool(hole["tradable"]) or bool(quiet["tradable"]):
        raise AssertionError("没有成交的日期仍被标记为可交易")
    if not bool(resume["tradable"]) or resume["close"] != 13.0:
        raise AssertionError("恢复交易当日的价格或交易标记不正确")


def _synthetic_bars(cfg: Config, n_days: int, n_stocks: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    codes = [f"{i:06d}" for i in range(1, n_stocks + 1)]
    frames = []
    for code in codes:
        shock = rng.normal(0.0, 0.01, size=n_days)
        close = 20.0 * np.exp(np.cumsum(shock))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": code,
                    "open": close,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "volume": np.full(n_days, 1000.0),
                    "amount": close * 1000.0,
                    "turnover": np.full(n_days, 0.02),
                }
            )
        )
    bars = clean_bars(pd.concat(frames, ignore_index=True), pd.Series(dates), cfg)
    bars["in_universe"] = True
    mapping = {code: f"行业{i % 3 + 1}" for i, code in enumerate(codes)}
    bars["industry"] = bars["code"].map(mapping)
    return bars


def check_factor_formula_and_lookahead(cfg: Config) -> None:
    lookback = max(
        cfg.MOM_WINDOW,
        cfg.REVERSAL_WINDOW,
        cfg.TURNOVER_WINDOW,
        cfg.BOLL_WINDOW,
        cfg.VOL_WINDOW,
        cfg.AMOUNT_WINDOW,
    )
    bars = _synthetic_bars(cfg, n_days=lookback + 30, n_stocks=4, seed=7)
    raw = compute_raw_factors(bars, cfg)
    code = raw["code"].iloc[0]
    one = raw[raw["code"] == code].sort_values("date")
    manual = one["close"] / one["close"].shift(cfg.MOM_WINDOW) - 1.0
    _assert_close(one[f"raw_mom_{cfg.MOM_WINDOW}"], manual, "动量因子")

    original = build_factor_panel(bars, cfg)
    mutated = bars.copy()
    dates = list(pd.DatetimeIndex(sorted(mutated["date"].unique())))
    cut = dates[-8]
    future = mutated["date"] >= cut
    for col in ("open", "high", "low", "close", "amount", "turnover"):
        mutated.loc[future, col] = mutated.loc[future, col] * 3.0
    changed = build_factor_panel(mutated, cfg)
    cols = list(cfg.raw_feature_cols()) + list(cfg.feature_cols())
    left = original.loc[original["date"] < cut, ["date", "code", *cols]].sort_values(["date", "code"])
    right = changed.loc[changed["date"] < cut, ["date", "code", *cols]].sort_values(["date", "code"])
    for col in cols:
        _assert_close(left[col], right[col], f"未来价格改写后，过去的 {col} 应保持不变")


def check_label_window(cfg: Config) -> None:
    bars = _synthetic_bars(cfg, n_days=40, n_stocks=2, seed=9)
    label_col = cfg.label_col()
    first = make_label_frame(bars, cfg)
    dates = list(pd.DatetimeIndex(sorted(bars["date"].unique())))
    cut = dates[-6]
    mutated = bars.copy()
    mutated.loc[mutated["date"] >= cut, "close"] = mutated.loc[mutated["date"] >= cut, "close"] * 2.0
    second = make_label_frame(mutated, cfg)
    horizon = cfg.LABEL_HORIZON
    cut_pos = dates.index(cut)
    safe = dates[cut_pos - horizon - 1]
    touched = dates[cut_pos - horizon]
    a = first.loc[first["date"] <= safe, label_col]
    b = second.loc[second["date"] <= safe, label_col]
    _assert_close(a, b, "标签在未来窗口之外应不受影响")
    c = first.loc[first["date"] == touched, label_col].to_numpy()
    d = second.loc[second["date"] == touched, label_col].to_numpy()
    if np.allclose(c, d, equal_nan=True):
        raise AssertionError("位于未来窗口内的标签没有随未来价格变化，标签可能没有使用未来收盘价")


def check_weights_use_past_signals_only() -> None:
    dates = pd.bdate_range("2022-01-03", periods=8)
    always = pd.DataFrame(True, index=dates, columns=["000001", "000002", "000003"])
    weights = build_weights(always, hold_days=5)
    if abs(float(weights.iloc[0].sum())) > 1e-12:
        raise AssertionError("信号产生当天就持有了仓位")
    # 第 0 天的信号从第 1 天开始计收益，持有 5 天，所以第 5 行才凑满 5 笔。
    if abs(float(weights.iloc[5].sum()) - 1.0) > 1e-9:
        raise AssertionError("重叠持有满 5 笔之后，权重之和应为 1")

    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        rng.random((12, 5)) > 0.6,
        index=pd.bdate_range("2022-02-01", periods=12),
        columns=[f"{i:06d}" for i in range(1, 6)],
    )
    base = build_weights(frame, hold_days=3)
    edited = frame.copy()
    edited.iloc[-2] = ~edited.iloc[-2].astype(bool)
    moved = build_weights(edited, hold_days=3)
    _assert_close(base.iloc[-2], moved.iloc[-2], "修改当天选择不应改变当天权重")
    if np.allclose(base.iloc[-1].to_numpy(), moved.iloc[-1].to_numpy()):
        raise AssertionError("修改前一天的选择没有反映到下一天的权重")


def check_walk_forward_embargo(cfg: Config) -> None:
    lookback = max(cfg.MOM_WINDOW, cfg.BOLL_WINDOW, cfg.VOL_WINDOW, cfg.AMOUNT_WINDOW, cfg.TURNOVER_WINDOW)
    bars = _synthetic_bars(cfg, n_days=lookback + cfg.LABEL_HORIZON + 140, n_stocks=8, seed=11)
    factors = build_factor_panel(bars, cfg)
    small = replace(
        cfg,
        N_ESTIMATORS=15,
        MIN_TRAIN_ROWS=20,
        N_SPLITS=3,
        NUM_LEAVES=7,
        MAX_DEPTH=3,
        MIN_CHILD_SAMPLES=5,
    )
    with tempfile.TemporaryDirectory() as tmp:
        result = train_and_score(bars, factors, small, Path(tmp))
    if not result.folds:
        raise AssertionError("时间序列交叉验证没有产出任何折")
    dates = list(pd.DatetimeIndex(sorted(bars["date"].unique())))
    pos = {pd.Timestamp(day): i for i, day in enumerate(dates)}
    scored = set(pd.Timestamp(day) for day in result.oof["date"])
    for fold in result.folds:
        gap = pos[pd.Timestamp(fold.test_start)] - pos[pd.Timestamp(fold.train_end)]
        if gap <= small.LABEL_HORIZON:
            raise AssertionError(
                f"第 {fold.fold} 折训练结束日与测试开始日只相隔 {gap} 个位置，标签窗口是 {small.LABEL_HORIZON}"
            )
        if pd.Timestamp(fold.train_end) in scored and pd.Timestamp(fold.train_end) >= pd.Timestamp(fold.test_start):
            raise AssertionError("训练结束日不早于测试开始日")
    earliest_score = min(pd.Timestamp(day) for day in result.oof["date"])
    earliest_test = min(pd.Timestamp(fold.test_start) for fold in result.folds)
    if earliest_score < earliest_test:
        raise AssertionError("样本外分数出现在第一段测试日之前")


def _flat_book(n_days: int = 12, n_codes: int = 3):
    dates = pd.bdate_range("2022-03-01", periods=n_days)
    codes = [f"{i:06d}" for i in range(1, n_codes + 1)]
    rows = []
    for code in codes:
        for day in dates:
            rows.append(
                {
                    "date": day,
                    "code": code,
                    "open": 10.0,
                    "high": 10.0,
                    "low": 10.0,
                    "close": 10.0,
                    "volume": 1000.0,
                    "amount": 10000.0,
                    "turnover": 0.01,
                    "tradable": True,
                    "in_universe": True,
                }
            )
    bars = pd.DataFrame(rows)
    close = pd.DataFrame(10.0, index=dates, columns=codes)
    high = close.copy()
    low = close.copy()
    open_px = close.copy()
    tradable = pd.DataFrame(True, index=dates, columns=codes)
    atr = pd.DataFrame(0.0, index=dates, columns=codes)
    return bars, dates, codes, open_px, high, low, close, atr, tradable


def check_atr_idle_matches_vectorized_weights() -> None:
    """止损线从未形成时，逐日模拟的开盘权重必须和原来的向量化权重相同。"""
    _, dates, codes, open_px, high, low, close, atr, tradable = _flat_book()
    selected = pd.DataFrame(False, index=dates, columns=codes)
    selected.iloc[::2, 0] = True
    selected.iloc[1::2, 1] = True
    simulated, _, exits = simulate_atr_book(
        selected, open_px, high, low, close, atr, tradable, hold_days=3, stop_mult=2.0, tp_mult=4.0
    )
    vectorized = build_weights(selected, hold_days=3)
    _assert_close(simulated.to_numpy(), vectorized.to_numpy(), "止损未触发时的权重")
    if exits["stop"] or exits["take_profit"]:
        raise AssertionError("价格不变且 ATR 为 0 时不应触发止盈止损")


def check_atr_stop_fires_and_is_causal() -> None:
    """
    止损价在信号日收盘就定下来，下一根 K 线才允许成交。
    改最后一天的最高价，不能改变更早日期的 ATR，也不能改变更早日期的权重。
    """
    dates = pd.bdate_range("2022-04-01", periods=8)
    codes = ["000001"]
    rows = []
    for i, day in enumerate(dates):
        close = 100.0
        high = 101.0
        low = 99.0
        open_px = 100.0
        if i == 1:
            open_px, high, low, close = 90.0, 91.0, 89.0, 90.0
        rows.append(
            {
                "date": day,
                "code": "000001",
                "open": open_px,
                "high": high,
                "low": low,
                "close": close,
            }
        )
    bars = pd.DataFrame(rows)
    # 前几天人为给出 ATR，避免窗口还没攒够时止损线是空的。
    atr = pd.DataFrame(1.0, index=dates, columns=codes)
    close = pd.DataFrame(100.0, index=dates, columns=codes)
    close.iloc[1, 0] = 90.0
    open_px = close.copy()
    open_px.iloc[1, 0] = 90.0
    high = pd.DataFrame(101.0, index=dates, columns=codes)
    high.iloc[1, 0] = 91.0
    low = pd.DataFrame(99.0, index=dates, columns=codes)
    low.iloc[1, 0] = 89.0
    tradable = pd.DataFrame(True, index=dates, columns=codes)
    selected = pd.DataFrame(False, index=dates, columns=codes)
    selected.iloc[0, 0] = True
    weights, _, exits = simulate_atr_book(
        selected, open_px, high, low, close, atr, tradable, hold_days=5, stop_mult=2.0, tp_mult=4.0
    )
    if exits["stop"] != 1:
        raise AssertionError("开盘跳空跌破止损价时应该止损一次")
    if float(weights.iloc[0].sum()) != 0.0:
        raise AssertionError("信号当天不应持仓")
    if float(weights.iloc[1].sum()) <= 0:
        raise AssertionError("止损当天开盘时应仍有仓位")
    if float(weights.iloc[2].sum()) != 0.0:
        raise AssertionError("止损之后下一天不应再持有这笔仓位")

    # 入场止损是 80，止盈是 140。次日最低价 85 仍高于 80，最高价 130 仍低于 140。
    # 如果先用当天最高价把止损抬到 110，再回头看最低价 85，就会错误地止损。
    spike_dates = dates[:4]
    spike_atr = pd.DataFrame(10.0, index=spike_dates, columns=codes)
    spike_close = pd.DataFrame(100.0, index=spike_dates, columns=codes)
    spike_open = pd.DataFrame(100.0, index=spike_dates, columns=codes)
    spike_high = pd.DataFrame(101.0, index=spike_dates, columns=codes)
    spike_low = pd.DataFrame(120.0, index=spike_dates, columns=codes)
    spike_high.iloc[1, 0] = 130.0
    spike_low.iloc[1, 0] = 85.0
    spike_low.iloc[2, 0] = 115.0
    spike_high.iloc[2, 0] = 125.0
    spike_open.iloc[2, 0] = 120.0
    spike_close.iloc[2, 0] = 120.0
    spike_selected = pd.DataFrame(False, index=spike_dates, columns=codes)
    spike_selected.iloc[0, 0] = True
    spike_tradable = pd.DataFrame(True, index=spike_dates, columns=codes)
    held, _, held_exits = simulate_atr_book(
        spike_selected,
        spike_open,
        spike_high,
        spike_low,
        spike_close,
        spike_atr,
        spike_tradable,
        hold_days=5,
        stop_mult=2.0,
        tp_mult=4.0,
    )
    if held_exits["stop"] or held_exits["take_profit"]:
        raise AssertionError("最低价没有碰到昨天的止损价，不应因为今天的最高价而止损")
    if float(held.iloc[2].sum()) <= 0:
        raise AssertionError("未触发止损时，下一天仍应持有")

    base_atr = compute_atr_wide(bars, window=3)
    edited = bars.copy()
    edited.loc[edited["date"] == dates[-1], "high"] = 500.0
    edited_atr = compute_atr_wide(edited, window=3)
    _assert_close(base_atr.iloc[:-1].to_numpy(), edited_atr.iloc[:-1].to_numpy(), "过去的 ATR")


def check_search_split_embargo() -> None:
    """拟合段的最后一天必须离验证段第一天超过标签窗口，验证标签才读不到拟合段之外的价格。"""
    dates = list(pd.bdate_range("2022-01-03", periods=80))
    date_pos = {pd.Timestamp(day): i for i, day in enumerate(dates)}
    split = split_search_dates(dates, date_pos, horizon=5, valid_days=10)
    if split is None:
        raise AssertionError("足够长的训练段不应跳过内部切分")
    fitting, valid = split
    gap = date_pos[pd.Timestamp(valid[0])] - date_pos[pd.Timestamp(fitting[-1])]
    if gap <= 5:
        raise AssertionError(f"拟合段和验证段只隔了 {gap} 个位置，标签窗口是 5")
    if set(fitting) & set(valid):
        raise AssertionError("拟合日期和验证日期重叠")
    too_short = split_search_dates(dates[:12], {pd.Timestamp(day): i for i, day in enumerate(dates[:12])}, 5, 10)
    if too_short is not None:
        raise AssertionError("训练段短于验证窗口加隔离带时应该放弃搜索")


def check_backtest_runs(cfg: Config) -> None:
    bars = _synthetic_bars(cfg, n_days=30, n_stocks=6, seed=5)
    dates = pd.DatetimeIndex(sorted(bars["date"].unique()))
    codes = sorted(bars["code"].unique())
    rng = np.random.default_rng(5)
    scores = pd.DataFrame(rng.normal(size=(len(dates), len(codes))), index=dates, columns=codes)
    benchmark = bars.groupby("date", sort=True)["close"].mean().rename("close").reset_index()
    result = run_backtest(bars, scores, benchmark, cfg, rank_ic=0.0)
    if not np.isfinite(result.nav.iloc[-1]):
        raise AssertionError("回测净值不是有限数")
    if result.signals.empty:
        raise AssertionError("回测没有产生调仓信号")
    if result.metrics["交易日数"] <= 0:
        raise AssertionError("回测交易日数为 0")


def run_all_checks(cfg: Config) -> None:
    logger.info("开始因果性自检")
    check_negative_shift_scope()
    check_adjust_formula()
    check_purge()
    check_ffill_not_bfill(cfg)
    check_factor_formula_and_lookahead(cfg)
    check_label_window(cfg)
    check_weights_use_past_signals_only()
    check_atr_idle_matches_vectorized_weights()
    check_atr_stop_fires_and_is_causal()
    check_search_split_embargo()
    check_walk_forward_embargo(cfg)
    check_backtest_runs(cfg)
    logger.info("因果性自检通过")


if __name__ == "__main__":
    from config import CFG
    from quant.logging_setup import setup_logging

    log_dir = CFG.OUTPUT_DIR / "checks"
    log_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_dir / "checks.log")
    run_all_checks(CFG)
