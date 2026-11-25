# -*- coding: utf-8 -*-
"""模块 5：净值图和每日调仓信号表。"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

from quant.backtest import BacktestResult, metrics_frame

logger = logging.getLogger("quant.viz")


def _use_chinese_font() -> None:
    candidates = ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            logger.info("图表字体: %s", name)
            return
    plt.rcParams["axes.unicode_minus"] = False
    logger.warning("没有找到中文字体，图上的中文可能显示为方框。")


def save_outputs(
    result: BacktestResult,
    output_dir: Path,
    benchmark_name: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_dir / "nav_curve.png"
    signal_path = output_dir / "daily_signals.csv"
    nav_path = output_dir / "nav.csv"
    metric_path = output_dir / "metrics.csv"

    result.signals.to_csv(signal_path, index=False, encoding="utf-8-sig")
    logger.info("调仓信号已写入 %s，共 %s 行", signal_path, len(result.signals))

    nav_frame = pd_frame(result)
    nav_frame.to_csv(nav_path, index=False, encoding="utf-8-sig")
    metrics_frame(result.metrics).to_csv(metric_path, index=False, encoding="utf-8-sig")
    logger.info("净值与指标已写入 %s , %s", nav_path, metric_path)

    _plot_nav(result, fig_path, benchmark_name)
    return {
        "figure": fig_path,
        "signals": signal_path,
        "nav": nav_path,
        "metrics": metric_path,
    }


def pd_frame(result: BacktestResult):
    index = pd.DatetimeIndex(result.nav.index)
    frame = pd.DataFrame(
        {
            "日期": index.strftime("%Y-%m-%d"),
            "策略净值": result.nav.to_numpy(),
            "基准净值": result.benchmark_nav.reindex(result.nav.index).to_numpy(),
            "策略日收益": result.net_returns.reindex(result.nav.index).to_numpy(),
            "基准日收益": result.benchmark_returns.reindex(result.nav.index).to_numpy(),
            "回撤": result.drawdown.reindex(result.nav.index).to_numpy(),
        }
    )
    return frame


def _plot_nav(result: BacktestResult, path: Path, benchmark_name: str) -> None:
    _use_chinese_font()
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(result.nav.index, result.nav.to_numpy(), label="策略", color="#9b2c2c", linewidth=1.6)
    axes[0].plot(
        result.benchmark_nav.index,
        result.benchmark_nav.to_numpy(),
        label=benchmark_name,
        color="#4a5568",
        linewidth=1.2,
    )
    axes[0].set_ylabel("净值")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=False)
    metrics = result.metrics
    axes[0].set_title(
        "策略净值与基准    年化 {ann:.2%}    最大回撤 {dd:.2%}    夏普 {sharpe:.2f}    日胜率 {win:.2%}".format(
            ann=metrics["年化收益率"],
            dd=metrics["最大回撤"],
            sharpe=metrics["夏普比率"],
            win=metrics["日胜率"],
        )
    )
    axes[1].fill_between(result.drawdown.index, result.drawdown.to_numpy(), 0, color="#9b2c2c", alpha=0.35)
    axes[1].set_ylabel("回撤")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    logger.info("净值图已写入 %s", path)
