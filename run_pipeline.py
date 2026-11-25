# -*- coding: utf-8 -*-
"""
把下载、因子、训练、回测、画图串成一次运行。

命令行示例（在本目录）：

    py -3.13 run_pipeline.py --demo
    py -3.13 run_pipeline.py --search --method grid
    py -3.13 run_pipeline.py --no-atr --skip-fetch

网页入口是 app.py，它调用同一个 run_pipeline。
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CFG, Config, ensure_dirs, validate_config
from quant.backtest import run_backtest
from quant.checks import run_all_checks
from quant.data_pipeline import load_custom_universe, load_market_data, parse_codes
from quant.factor_engine import build_factor_panel, save_factors
from quant.logging_setup import setup_logging
from quant.ml_model import describe_search, train_and_score
from quant.visualization import save_outputs

logger = logging.getLogger("quant.pipeline")


def _log_versions() -> None:
    import numpy
    import pandas
    import sklearn

    logger.info("Python %s", sys.version.split()[0])
    logger.info("pandas %s | numpy %s | scikit-learn %s", pandas.__version__, numpy.__version__, sklearn.__version__)
    if CFG.MODEL_TYPE == "lightgbm":
        try:
            import lightgbm

            logger.info("lightgbm %s，device_type=cpu", lightgbm.__version__)
        except ImportError:
            logger.info("lightgbm 尚未导入，将在训练阶段检查")
    if sys.version_info >= (3, 14):
        logger.warning("当前 Python 版本高于 3.13。若 LightGBM 无法安装，请改用 Python 3.10 到 3.13。")


def prepare_config(cfg: Config, codes: list[str] | None) -> Config:
    """
    自选股票通常只有十几只。截面样本变少时，放宽最小训练行数和叶子样本数，
    否则每一折都会因为样本不足被跳过。这些改动只作用于这一次运行，不写回 config.py。
    """
    if not codes:
        return cfg
    top_n = min(cfg.TOP_N, max(1, len(codes) // 2))
    updates = {
        "TOP_N": top_n,
        "MIN_TRAIN_ROWS": min(cfg.MIN_TRAIN_ROWS, 80),
        "N_SPLITS": min(cfg.N_SPLITS, 3),
        "MIN_CHILD_SAMPLES": min(cfg.MIN_CHILD_SAMPLES, 20),
    }
    if cfg.ENABLE_PARAM_SEARCH and cfg.N_ESTIMATORS > 80:
        updates["N_ESTIMATORS"] = 80
    return replace(cfg, **updates)


def run_pipeline(
    cfg: Config | None = None,
    *,
    demo: bool = False,
    refresh: bool = False,
    skip_fetch: bool = False,
    run_checks: bool = True,
    codes: list[str] | None = None,
    output_dir: Path | None = None,
) -> dict:
    """
    下载数据 -> 计算因子 -> 训练模型 -> 回测 -> 画图。
    返回回测结果、输出路径和市场数据，供命令行和网页共用。
    """
    cfg = cfg or CFG
    if codes:
        codes = [code for code in dict.fromkeys(codes) if code]
        demo = False
    raw_cfg = cfg
    cfg = prepare_config(cfg, codes)
    validate_config(cfg)

    if output_dir is None:
        if codes:
            output_dir = cfg.OUTPUT_DIR / "web"
        else:
            output_dir = cfg.output_dir(demo)
    output_dir = Path(output_dir)
    data_dir = cfg.DATA_DIR / "custom" if codes else cfg.data_dir(demo)
    ensure_dirs(output_dir, data_dir, cfg.DATA_DIR, cfg.OUTPUT_DIR)
    setup_logging(output_dir / "run.log")
    _log_versions()
    if codes and cfg is not raw_cfg:
        logger.info(
            "自选股票 %s 只：Top %s，训练行下限 %s，折数 %s，叶子样本 %s",
            len(codes),
            cfg.TOP_N,
            cfg.MIN_TRAIN_ROWS,
            cfg.N_SPLITS,
            cfg.MIN_CHILD_SAMPLES,
        )
    logger.info(
        "股票池 %s，区间 %s ~ %s，复权 %s，ATR止损 %s，超参数搜索 %s",
        "自选" if codes else ("演示数据" if demo else cfg.INDEX_NAME),
        cfg.START_DATE,
        cfg.end_date(),
        cfg.ADJUST,
        "开" if cfg.ENABLE_ATR_STOP else "关",
        cfg.SEARCH_METHOD if cfg.ENABLE_PARAM_SEARCH else "关",
    )
    logger.info(
        "每日买入前 %s 名，重叠持有 %s 个交易日，标签窗口 %s 个交易日，模型 %s，n_jobs=%s",
        cfg.TOP_N,
        cfg.HOLD_DAYS,
        cfg.LABEL_HORIZON,
        cfg.MODEL_TYPE,
        cfg.N_JOBS,
    )
    if cfg.LABEL_HORIZON != cfg.HOLD_DAYS:
        logger.warning(
            "标签窗口是 %s 个交易日，持有期是 %s 个交易日。模型优化的收益长度和组合持有长度不同。",
            cfg.LABEL_HORIZON,
            cfg.HOLD_DAYS,
        )

    if run_checks:
        run_all_checks(cfg)

    if codes:
        market = load_custom_universe(cfg, codes, refresh=refresh, skip_fetch=skip_fetch)
    else:
        market = load_market_data(cfg, demo=demo, refresh=refresh, skip_fetch=skip_fetch)

    factors = build_factor_panel(market.bars, cfg)
    save_factors(factors, data_dir / "factors.parquet")
    model = train_and_score(market.bars, factors, cfg, output_dir)
    result = run_backtest(
        market.bars,
        model.scores,
        market.benchmark,
        cfg,
        constituents=market.constituents,
        rank_ic=model.rank_ic,
        search_note=describe_search(model),
    )
    paths = save_outputs(result, output_dir, market.benchmark_name)
    logger.info("因子表: %s", data_dir / "factors.parquet")
    logger.info("净值图: %s", paths["figure"])
    logger.info("调仓信号: %s", paths["signals"])
    logger.info("指标: %s", paths["metrics"])
    logger.info("运行结束")
    return {"result": result, "paths": paths, "market": market, "model": model, "config": cfg}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载、因子、训练、回测、画图一次完成")
    parser.add_argument("--demo", action="store_true", help="使用合成数据，不访问网络")
    parser.add_argument("--refresh", action="store_true", help="忽略已有行情缓存并重新下载")
    parser.add_argument("--skip-fetch", action="store_true", help="只读取本地缓存，不访问网络")
    parser.add_argument("--search", action="store_true", help="在每一折训练段内部搜索超参数")
    parser.add_argument("--method", choices=["grid", "ga"], default=None, help="grid 网格或 ga 遗传算法")
    parser.add_argument("--no-atr", action="store_true", help="关闭 ATR 跟踪止损，只按持有天数卖出")
    parser.add_argument("--codes", default="", help="逗号分隔的股票代码。给出后不再使用指数成分。")
    parser.add_argument("--no-checks", action="store_true", help="跳过启动时的因果性自检")
    return parser.parse_args()


def _config_from_args(args: argparse.Namespace) -> Config:
    cfg = CFG
    updates = {}
    if args.search:
        updates["ENABLE_PARAM_SEARCH"] = True
    if args.method:
        updates["SEARCH_METHOD"] = args.method
    if args.no_atr:
        updates["ENABLE_ATR_STOP"] = False
    if updates:
        cfg = replace(cfg, **updates)
    return cfg


def _inside_streamlit() -> bool:
    """streamlit run 会把脚本当成主程序执行。这个文件没有页面，不能在网页里直接跑。"""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _inside_streamlit():
        import streamlit as st

        st.set_page_config(page_title="请改用 app.py")
        st.error("当前打开的是命令行脚本 run_pipeline.py，这里没有回测页面。")
        st.code("py -3.13 -m streamlit run app.py", language="powershell")
        st.stop()
    args = parse_args()
    try:
        run_pipeline(
            _config_from_args(args),
            demo=args.demo,
            refresh=args.refresh,
            skip_fetch=args.skip_fetch,
            run_checks=not args.no_checks,
            codes=parse_codes(args.codes) if args.codes else None,
        )
    except Exception:
        logging.getLogger("quant.pipeline").exception("管线失败")
        raise
