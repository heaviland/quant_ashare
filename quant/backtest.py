# -*- coding: utf-8 -*-
"""
模块 4：向量化回测。

交易假设：
- 信号在 t 日收盘形成，使用的分数只依赖 t 日及更早的数据。
- 这笔仓位从 t+1 日的日收益开始计盈亏，持有 HOLD_DAYS 个交易日。
- 每个交易日都新建一笔 Top N，资金等分成 HOLD_DAYS 份，各笔重叠。
- 同一笔内部等权。某只股票若连续多日入选，权重相加。
- 权重每天回到目标权重。换手按权重变化的绝对值计提，买入和卖出都付单边成本。
- 打开 ATR 止损后，止损价和止盈价在当天收盘才更新，下一根 K 线才允许触发。

分数表会先对齐到完整交易日历，再做 shift。
如果缺了一整天就直接在分数表里下移，中间的空隙会被当成一个交易日，持有期会变短。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import Config
from quant.common import normalize_code, normalize_timestamp

logger = logging.getLogger("quant.backtest")


@dataclass
class BacktestResult:
    nav: pd.Series
    benchmark_nav: pd.Series
    net_returns: pd.Series
    benchmark_returns: pd.Series
    drawdown: pd.Series
    metrics: dict
    signals: pd.DataFrame
    weights: pd.DataFrame


def select_top(
    scores: pd.DataFrame,
    tradable: pd.DataFrame,
    in_universe: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    """分数高的排前面。并列时按代码排序，结果可以复现。"""
    columns = sorted(scores.columns)
    scores = scores.reindex(columns=columns)
    allowed = tradable.reindex(index=scores.index, columns=columns).fillna(False).astype(bool)
    universe = in_universe.reindex(index=scores.index, columns=columns).fillna(False).astype(bool)
    masked = scores.where(allowed & universe)
    rank = masked.rank(axis=1, ascending=False, method="first")
    return rank.le(top_n) & rank.notna()


def build_weights(selected: pd.DataFrame, hold_days: int) -> pd.DataFrame:
    """
    当前交易日的持仓，来自过去 hold_days 个收盘时做出的选择。
    shift(k) 把 k 天前的选择移到今天这一行。循环从 1 开始，不包含 0：
    今天收盘才选出的股票，要到下一个交易日才贡献收益。
    """
    if hold_days < 1:
        raise ValueError("持有天数必须 >= 1")
    selected = selected.where(selected.notna(), False).astype(bool)
    weights = pd.DataFrame(0.0, index=selected.index, columns=selected.columns)
    for lag in range(1, hold_days + 1):
        # 空出来的行是“还没有那么早的信号”，按没有持仓处理。不能把缺失当成 True。
        sleeve = selected.shift(lag)
        sleeve = sleeve.where(sleeve.notna(), False).astype(bool)
        count = sleeve.sum(axis=1).astype(float)
        part = sleeve.astype(float).div(count.replace(0.0, np.nan), axis=0)
        part = part.fillna(0.0) / hold_days
        weights = weights.add(part, fill_value=0.0)
    return weights


def _pivot(bars: pd.DataFrame, col: str) -> pd.DataFrame:
    wide = bars.pivot(index="date", columns="code", values=col).sort_index()
    wide.columns = [normalize_code(code) for code in wide.columns]
    return wide.reindex(columns=sorted(set(wide.columns)))


def _signals(
    selected: pd.DataFrame,
    scores: pd.DataFrame,
    cfg: Config,
    names: pd.Series | None,
    atr: pd.DataFrame | None = None,
    close_px: pd.DataFrame | None = None,
) -> pd.DataFrame:
    dates = list(selected.index)
    pos = {day: i for i, day in enumerate(dates)}
    rows: list[dict] = []
    sleeve_capital = 1.0 / cfg.HOLD_DAYS
    for day in dates:
        chosen = selected.loc[day]
        chosen = chosen[chosen.astype(bool)]
        if chosen.empty:
            continue
        day_scores = scores.loc[day, chosen.index].sort_values(ascending=False)
        hold_until = ""
        end_pos = pos[day] + cfg.HOLD_DAYS
        if end_pos < len(dates):
            hold_until = pd.Timestamp(dates[end_pos]).strftime("%Y-%m-%d")
        weight = sleeve_capital / len(day_scores)
        for rank, code in enumerate(day_scores.index, start=1):
            row = {
                "日期": pd.Timestamp(day).strftime("%Y-%m-%d"),
                "代码": code,
                "名称": "" if names is None or code not in names.index else names.loc[code],
                "预测分数": float(day_scores.loc[code]),
                "排名": rank,
                "分仓权重": weight,
                "持有交易日": cfg.HOLD_DAYS,
                "计划持有至": hold_until,
            }
            # 初始止损价只用信号日收盘时已经算好的 ATR，给信号表一个当时可见的价位。
            if atr is not None and close_px is not None and code in close_px.columns:
                band = atr.reindex(index=close_px.index, columns=close_px.columns).loc[day, code]
                price = close_px.loc[day, code]
                row["初始ATR"] = float(band) if pd.notna(band) else np.nan
                if pd.notna(band) and pd.notna(price):
                    row["初始止损价"] = float(price) - cfg.ATR_STOP_MULT * float(band)
                    row["初始止盈价"] = float(price) + cfg.ATR_TP_MULT * float(band)
                else:
                    row["初始止损价"] = np.nan
                    row["初始止盈价"] = np.nan
            rows.append(row)
    if not rows:
        return pd.DataFrame(
            columns=["日期", "代码", "名称", "预测分数", "排名", "分仓权重", "持有交易日", "计划持有至"]
        )
    return pd.DataFrame(rows)


def cohort_win_rate(selected: pd.DataFrame, stock_ret: pd.DataFrame, hold_days: int) -> float:
    """
    每一笔新建组合的胜率。这是事后统计：用信号日之后的行情计算这笔组合赚没赚钱。
    统计结果不写回分数，也不改变仓位。
    手续费记在组合日收益里，这里看的是选股本身的毛收益。
    """
    selected = selected.fillna(False).astype(bool)
    ret = stock_ret.reindex(index=selected.index, columns=selected.columns)
    values = ret.to_numpy(dtype=float)
    picks = selected.to_numpy(dtype=bool)
    wins: list[bool] = []
    n_dates = len(selected.index)
    for i in range(n_dates):
        if i + hold_days >= n_dates:
            break
        chosen = picks[i]
        if not chosen.any():
            continue
        wealth = 1.0
        for lag in range(1, hold_days + 1):
            day_ret = values[i + lag, chosen]
            day_ret = np.nan_to_num(day_ret, nan=0.0)
            wealth *= 1.0 + float(day_ret.mean())
        wins.append(wealth - 1.0 > 0)
    if not wins:
        return float("nan")
    return float(np.mean(wins))


def performance_metrics(net_returns: pd.Series, benchmark_returns: pd.Series, cfg: Config, extra: dict) -> dict:
    wealth = float((1.0 + net_returns).prod())
    periods = len(net_returns)
    if periods == 0 or wealth <= 0:
        annual = float("nan")
    else:
        annual = float(wealth ** (cfg.TRADING_DAYS / periods) - 1.0)
    nav = (1.0 + net_returns).cumprod()
    drawdown = nav / nav.cummax() - 1.0
    max_dd = float(drawdown.min()) if len(drawdown) else float("nan")
    daily_rf = (1.0 + cfg.RISK_FREE_RATE) ** (1.0 / cfg.TRADING_DAYS) - 1.0
    excess = net_returns - daily_rf
    scale = float(excess.std(ddof=1))
    sharpe = float(excess.mean() / scale * np.sqrt(cfg.TRADING_DAYS)) if scale > 0 else float("nan")
    win_rate = float((net_returns > 0).mean()) if periods else float("nan")
    bench_wealth = float((1.0 + benchmark_returns).prod())
    bench_annual = float(bench_wealth ** (cfg.TRADING_DAYS / periods) - 1.0) if periods else float("nan")
    volatility = float(net_returns.std(ddof=1) * np.sqrt(cfg.TRADING_DAYS)) if periods > 1 else float("nan")
    metrics = {
        "年化收益率": annual,
        "最大回撤": max_dd,
        "夏普比率": sharpe,
        "日胜率": win_rate,
        "调仓胜率": extra.get("调仓胜率", float("nan")),
        "基准年化收益率": bench_annual,
        "年化波动率": volatility,
        "日均双边换手": extra.get("日均双边换手", float("nan")),
        "样本外RankIC": extra.get("样本外RankIC", float("nan")),
        "超参数": extra.get("超参数", "默认参数"),
        "止损次数": extra.get("止损次数", "未启用"),
        "止盈次数": extra.get("止盈次数", "未启用"),
        "到期平仓次数": extra.get("到期平仓次数", "未启用"),
        "交易日数": periods,
        "起始日期": str(pd.Timestamp(net_returns.index[0]).date()) if periods else "",
        "结束日期": str(pd.Timestamp(net_returns.index[-1]).date()) if periods else "",
    }
    return metrics


def metrics_frame(metrics: dict) -> pd.DataFrame:
    notes = {
        "年化收益率": "复利，按 252 个交易日年化。区间从第一天有持仓开始。",
        "最大回撤": "净值相对历史高点的最大跌幅，用负数表示。",
        "夏普比率": "日超额收益的均值除以样本标准差，再乘 sqrt(252)。",
        "日胜率": "有持仓的交易日里，扣费后收益大于 0 的比例。",
        "调仓胜率": "单笔 TopN 持有满 HOLD_DAYS 的毛收益大于 0 的比例，不含手续费。",
        "基准年化收益率": "基准买入持有，不扣手续费。",
        "年化波动率": "日收益样本标准差乘 sqrt(252)。",
        "日均双边换手": "每日权重变化绝对值之和的平均。1 表示把全部资金卖出再买入。",
        "样本外RankIC": "测试集上，预测分数与未来收益的每日 Spearman 相关的平均。",
        "交易日数": "计入净值的交易日数量。",
        "起始日期": "净值开始计收益的日期。",
        "结束日期": "净值最后一天。",
        "止损次数": "持仓期间最低价触及跟踪止损线的次数。",
        "止盈次数": "持仓期间最高价触及止盈线的次数。同一根 K 线同时碰到止损和止盈时记为止损。",
        "到期平仓次数": "没有触发止盈止损、持有满 HOLD_DAYS 后卖出的次数。",
        "超参数": "默认参数，或这一次训练是否做了时间序列内部搜索。",
    }
    rows = [{"指标": key, "数值": value, "说明": notes.get(key, "")} for key, value in metrics.items()]
    return pd.DataFrame(rows)


def compute_atr_wide(bars: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    平均真实波幅。真实波幅用今天的高低价和昨天的收盘价。
    昨天的收盘价用 shift(1) 取，窗口右端点是今天，所以 ATR 不含明天的行情。
    """
    df = bars.sort_values(["code", "date"]).reset_index(drop=True)
    prev_close = df.groupby("code", sort=False)["close"].shift(1)
    true_range = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()),
    )
    df["tr"] = true_range
    rolled = df.groupby("code", sort=False)["tr"].rolling(window, min_periods=window).mean()
    df["atr"] = rolled.reset_index(level=0, drop=True).reindex(df.index)
    wide = df.pivot(index="date", columns="code", values="atr").sort_index()
    wide.columns = [normalize_code(code) for code in wide.columns]
    return wide


def _exit_fill(open_px: float, high_px: float, low_px: float, stop: float, take: float) -> tuple[float, str] | None:
    """
    用今天这根已经走完的 K 线判断出场。止损价和止盈价来自昨天收盘，不使用今天的最高价去抬高止损线后再判断。
    同一根 K 线两边都碰到时，按止损出场。
    """
    hit_stop = np.isfinite(stop) and low_px <= stop
    hit_tp = np.isfinite(take) and high_px >= take
    if hit_stop and hit_tp:
        if open_px <= stop:
            return open_px, "stop"
        if open_px >= take:
            return open_px, "take_profit"
        return stop, "stop"
    if hit_stop:
        return (open_px if open_px < stop else stop), "stop"
    if hit_tp:
        return (open_px if open_px > take else take), "take_profit"
    return None


def simulate_atr_book(
    selected: pd.DataFrame,
    open_px: pd.DataFrame,
    high_px: pd.DataFrame,
    low_px: pd.DataFrame,
    close_px: pd.DataFrame,
    atr: pd.DataFrame,
    tradable: pd.DataFrame,
    hold_days: int,
    stop_mult: float,
    tp_mult: float,
) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """
    按交易日逐日模拟重叠持仓。返回：
    - 当天开盘时已经持有的权重
    - 这些权重当天的组合毛收益（止损/止盈当天用成交价，而不是收盘价）
    - 止损、止盈、到期次数

    今天收盘新选出的股票，要到明天才进入权重。
    今天触发止损后，明天的权重里不再有这笔仓位。
    """
    columns = list(close_px.columns)
    index = close_px.index
    selected = selected.reindex(index=index, columns=columns).fillna(False).astype(bool)
    open_v = open_px.reindex(index=index, columns=columns).to_numpy(dtype=float)
    high_v = high_px.reindex(index=index, columns=columns).to_numpy(dtype=float)
    low_v = low_px.reindex(index=index, columns=columns).to_numpy(dtype=float)
    close_v = close_px.reindex(index=index, columns=columns).to_numpy(dtype=float)
    atr_v = atr.reindex(index=index, columns=columns).to_numpy(dtype=float)
    trad_v = tradable.reindex(index=index, columns=columns).fillna(False).to_numpy(dtype=bool)
    pick_v = selected.to_numpy(dtype=bool)
    n_dates, n_codes = close_v.shape
    prev_close = np.vstack([np.full((1, n_codes), np.nan), close_v[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        cc_ret = close_v / prev_close - 1.0
    cc_ret[~np.isfinite(cc_ret)] = 0.0

    weights = np.zeros((n_dates, n_codes), dtype=float)
    gross = np.zeros(n_dates, dtype=float)
    exits = {"stop": 0, "take_profit": 0, "expire": 0}
    sleeves: list[dict] = []

    for t in range(n_dates):
        if t > 0 and pick_v[t - 1].any():
            chosen = np.flatnonzero(pick_v[t - 1] & trad_v[t] & np.isfinite(close_v[t - 1]))
            if len(chosen):
                weight_each = (1.0 / hold_days) / len(chosen)
                alive = np.zeros(n_codes, dtype=bool)
                peak = np.full(n_codes, np.nan)
                stop = np.full(n_codes, np.nan)
                take = np.full(n_codes, np.nan)
                for j in chosen:
                    alive[j] = True
                    entry = float(close_v[t - 1, j])
                    band = float(atr_v[t - 1, j]) if np.isfinite(atr_v[t - 1, j]) else np.nan
                    peak[j] = entry
                    if np.isfinite(band) and band > 0:
                        stop[j] = entry - stop_mult * band
                        take[j] = entry + tp_mult * band
                sleeves.append(
                    {
                        "weight_each": weight_each,
                        "alive": alive,
                        "peak": peak,
                        "stop": stop,
                        "take": take,
                        "days_held": 0,
                    }
                )

        day_gross = 0.0
        for sleeve in sleeves:
            alive_at_open = sleeve["alive"].copy()
            if not alive_at_open.any():
                continue
            for j in np.flatnonzero(alive_at_open):
                weights[t, j] += sleeve["weight_each"]
                ret = float(cc_ret[t, j])
                if trad_v[t, j]:
                    bar_open = open_v[t, j]
                    bar_high = high_v[t, j]
                    bar_low = low_v[t, j]
                    if np.isfinite(bar_open) and np.isfinite(bar_high) and np.isfinite(bar_low):
                        filled = _exit_fill(
                            float(bar_open),
                            float(bar_high),
                            float(bar_low),
                            float(sleeve["stop"][j]) if np.isfinite(sleeve["stop"][j]) else np.nan,
                            float(sleeve["take"][j]) if np.isfinite(sleeve["take"][j]) else np.nan,
                        )
                        if filled is not None:
                            fill_px, reason = filled
                            base = prev_close[t, j]
                            if np.isfinite(base) and base > 0 and np.isfinite(fill_px):
                                ret = float(fill_px) / float(base) - 1.0
                            sleeve["alive"][j] = False
                            exits[reason] += 1
                if np.isfinite(ret):
                    day_gross += sleeve["weight_each"] * ret
            sleeve["days_held"] += 1
            if sleeve["days_held"] >= hold_days:
                still_open = np.flatnonzero(sleeve["alive"])
                exits["expire"] += int(len(still_open))
                sleeve["alive"][:] = False
            else:
                for j in np.flatnonzero(sleeve["alive"]):
                    if np.isfinite(high_v[t, j]):
                        current_peak = sleeve["peak"][j]
                        sleeve["peak"][j] = high_v[t, j] if not np.isfinite(current_peak) else max(current_peak, high_v[t, j])
                    band = atr_v[t, j]
                    if np.isfinite(band) and band > 0 and np.isfinite(sleeve["peak"][j]):
                        sleeve["stop"][j] = sleeve["peak"][j] - stop_mult * band
        gross[t] = day_gross
        sleeves = [sleeve for sleeve in sleeves if sleeve["alive"].any()]

    weight_frame = pd.DataFrame(weights, index=index, columns=columns)
    gross_series = pd.Series(gross, index=index, name="gross")
    return weight_frame, gross_series, exits


def run_backtest(
    bars: pd.DataFrame,
    scores: pd.DataFrame,
    benchmark: pd.DataFrame,
    cfg: Config,
    constituents: pd.DataFrame | None = None,
    rank_ic: float | None = None,
    search_note: str | None = None,
) -> BacktestResult:
    close = _pivot(bars, "close")
    tradable = _pivot(bars, "tradable")
    universe = _pivot(bars, "in_universe")
    returns = close.pct_change()

    scores = scores.copy()
    scores.index = pd.DatetimeIndex(normalize_timestamp(pd.Series(scores.index)))
    scores.columns = [normalize_code(code) for code in scores.columns]
    # 对齐到完整交易日之后再 shift。缺行不再被当成“下一交易日”。
    scores = scores.reindex(index=close.index, columns=close.columns)

    selected = select_top(scores, tradable, universe, cfg.TOP_N)
    exit_stats = {"stop": 0, "take_profit": 0, "expire": 0}
    atr_wide = None
    if cfg.ENABLE_ATR_STOP:
        atr_wide = compute_atr_wide(bars, cfg.ATR_WINDOW).reindex(index=close.index, columns=close.columns)
        if not np.isfinite(atr_wide.to_numpy(dtype=float)).any():
            logger.warning("ATR 全部为空，止损线不会触发，持仓只按持有天数到期卖出。")
        weights, gross, exit_stats = simulate_atr_book(
            selected,
            _pivot(bars, "open"),
            _pivot(bars, "high"),
            _pivot(bars, "low"),
            close,
            atr_wide,
            tradable,
            cfg.HOLD_DAYS,
            cfg.ATR_STOP_MULT,
            cfg.ATR_TP_MULT,
        )
        logger.info(
            "ATR 跟踪止损已启用：窗口 %s，止损倍数 %s，止盈倍数 %s。止损 %s 次，止盈 %s 次，到期 %s 次。",
            cfg.ATR_WINDOW,
            cfg.ATR_STOP_MULT,
            cfg.ATR_TP_MULT,
            exit_stats["stop"],
            exit_stats["take_profit"],
            exit_stats["expire"],
        )
    else:
        weights = build_weights(selected, cfg.HOLD_DAYS)
        aligned_returns = returns.reindex(index=weights.index, columns=weights.columns)
        missing_price = int(((weights > 0) & aligned_returns.isna()).sum().sum())
        if missing_price:
            logger.warning("有 %s 个持仓格子缺少收益率，这些格子按 0 收益计入", missing_price)
        gross = (weights * aligned_returns.fillna(0.0)).sum(axis=1)

    returns = returns.reindex(index=weights.index, columns=weights.columns)
    change = weights.diff()
    change.iloc[0] = weights.iloc[0]
    traded = change.abs().sum(axis=1)
    # 权重变化的绝对值 = 买入金额 + 卖出金额。每一边都支付一次单边成本。
    # 止损造成的减仓会体现在下一日的权重下降里，和原来的目标权重差额用同一套成本。
    cost = traded * cfg.cost_per_side()
    net_full = gross - cost

    exposure = weights.sum(axis=1)
    live = exposure[exposure > 1e-8]
    if live.empty:
        raise RuntimeError("回测期间没有形成持仓。样本外分数可能为空，或股票都不可交易。")
    start = live.index[0]
    net = net_full.loc[start:]
    traded_live = traded.loc[start:]
    weights_live = weights.loc[start:]

    bench_close = benchmark.copy()
    bench_close["date"] = normalize_timestamp(bench_close["date"])
    bench_level = bench_close.drop_duplicates("date").set_index("date")["close"].sort_index()
    bench_level = bench_level.reindex(weights.index).ffill()
    bench_ret_full = bench_level.pct_change()
    bench_ret = bench_ret_full.reindex(net.index).fillna(0.0)

    nav = cfg.INITIAL_NAV * (1.0 + net).cumprod()
    benchmark_nav = cfg.INITIAL_NAV * (1.0 + bench_ret).cumprod()
    drawdown = nav / nav.cummax() - 1.0

    names = None
    if constituents is not None and "name" in constituents.columns:
        temp = constituents.copy()
        temp["code"] = temp["code"].map(normalize_code)
        names = temp.drop_duplicates("code").set_index("code")["name"]

    signal_frame = _signals(selected, scores, cfg, names, atr=atr_wide, close_px=close)
    short_days = int((selected.sum(axis=1).loc[lambda s: s > 0] < cfg.TOP_N).sum())
    if short_days:
        logger.info("有 %s 个信号日可买股票少于 Top %s，当天按实际数量等权", short_days, cfg.TOP_N)

    extra = {
        "调仓胜率": cohort_win_rate(selected, returns, cfg.HOLD_DAYS),
        "日均双边换手": float(traded_live.mean()),
        "样本外RankIC": float("nan") if rank_ic is None else float(rank_ic),
        "超参数": search_note or "默认参数",
    }
    if cfg.ENABLE_ATR_STOP:
        extra["止损次数"] = exit_stats["stop"]
        extra["止盈次数"] = exit_stats["take_profit"]
        extra["到期平仓次数"] = exit_stats["expire"]
    else:
        extra["止损次数"] = "未启用"
        extra["止盈次数"] = "未启用"
        extra["到期平仓次数"] = "未启用"
    metrics = performance_metrics(net, bench_ret, cfg, extra)
    logger.info(
        "回测完成 %s ~ %s | 年化 %.2f%% | 最大回撤 %.2f%% | 夏普 %.3f | 日胜率 %.2f%% | 调仓胜率 %.2f%%",
        metrics["起始日期"],
        metrics["结束日期"],
        metrics["年化收益率"] * 100,
        metrics["最大回撤"] * 100,
        metrics["夏普比率"],
        metrics["日胜率"] * 100,
        metrics["调仓胜率"] * 100,
    )
    logger.info(
        "单边成本 %.4f（手续费 %.4f + 滑点 %.4f），日均双边换手 %.3f",
        cfg.cost_per_side(),
        cfg.COMMISSION_RATE,
        cfg.SLIPPAGE_RATE,
        metrics["日均双边换手"],
    )
    return BacktestResult(
        nav=nav,
        benchmark_nav=benchmark_nav,
        net_returns=net,
        benchmark_returns=bench_ret,
        drawdown=drawdown,
        metrics=metrics,
        signals=signal_frame,
        weights=weights_live,
    )
