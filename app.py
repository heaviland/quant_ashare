# -*- coding: utf-8 -*-
"""
网页回测。在本目录执行：

    py -3.13 -m streamlit run app.py

演示模式使用合成行情，不访问网络。填写股票代码时会下载这批股票，
结果写到 output/web，不会覆盖 data/daily_bars.parquet。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from config import CFG
from quant.data_pipeline import parse_codes
from run_pipeline import run_pipeline


st.set_page_config(page_title="A股多因子回测", layout="wide")
st.title("A股多因子选股回测")
st.caption("CPU 上的 LightGBM 或随机森林。信号在收盘形成，下一交易日才计入收益。")

demo = st.checkbox("使用演示数据（不访问网络）", value=True)
codes_text = st.text_area(
    "股票代码",
    placeholder="000001, 000002, 600000 … 至少 8 只。演示模式下忽略这里的代码。",
    height=90,
)
col_a, col_b, col_c, col_d = st.columns(4)
start_date = col_a.text_input("开始日期", value=CFG.START_DATE)
# config 里结束日期留空表示“运行当天”。网页上直接填上今天，避免输入框看起来是没填。
default_end = CFG.END_DATE.strip() or datetime.now().strftime("%Y%m%d")
end_date = col_b.text_input("结束日期（空表示今天）", value=default_end, key="end_date_input")
top_n = col_c.number_input("每日买入只数", min_value=1, max_value=50, value=int(CFG.TOP_N))
hold_days = col_d.number_input("持有交易日", min_value=1, max_value=20, value=int(CFG.HOLD_DAYS))

use_atr = st.checkbox("ATR 跟踪止损", value=True)
use_search = st.checkbox("搜索 LightGBM 超参数（CPU 多核）", value=False)
method = st.radio("搜索方法", options=["grid", "ga"], horizontal=True, index=0, disabled=not use_search)


def _show_percent(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if number != number:
        return "-"
    return f"{number * 100:.2f}%"


def _show_number(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return "-"
    return f"{number:.3f}"


if st.button("开始回测", type="primary"):
    codes = None if demo else parse_codes(codes_text)
    if not demo and (not codes or len(codes) < 8):
        st.error("请至少填写 8 只股票代码，或勾选演示数据。")
    else:
        cfg = replace(
            CFG,
            START_DATE=start_date.strip() or CFG.START_DATE,
            END_DATE=end_date.strip(),
            TOP_N=int(top_n),
            HOLD_DAYS=int(hold_days),
            ENABLE_ATR_STOP=bool(use_atr),
            ENABLE_PARAM_SEARCH=bool(use_search),
            SEARCH_METHOD=method,
        )
        if use_search and cfg.N_ESTIMATORS > 80:
            cfg = replace(cfg, N_ESTIMATORS=80)
        out_dir = CFG.OUTPUT_DIR / ("web_demo" if demo else "web")
        with st.spinner("正在计算因子、训练模型并回测，请稍候。"):
            try:
                outcome = run_pipeline(
                    cfg,
                    demo=demo,
                    refresh=False,
                    skip_fetch=False,
                    run_checks=False,
                    codes=codes,
                    output_dir=out_dir,
                )
            except Exception as exc:
                st.exception(exc)
                outcome = None
        if outcome is not None:
            metrics = outcome["result"].metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("年化收益率", _show_percent(metrics.get("年化收益率")))
            m2.metric("最大回撤", _show_percent(metrics.get("最大回撤")))
            m3.metric("夏普比率", _show_number(metrics.get("夏普比率")))
            m4.metric("日胜率", _show_percent(metrics.get("日胜率")))
            st.write(
                f"区间 {metrics.get('起始日期', '')} ~ {metrics.get('结束日期', '')}，"
                f"止损 {metrics.get('止损次数')} 次，止盈 {metrics.get('止盈次数')} 次，"
                f"到期 {metrics.get('到期平仓次数')} 次。超参数：{metrics.get('超参数')}"
            )
            figure = outcome["paths"]["figure"]
            st.image(str(figure), caption="策略净值与基准")
            st.subheader("调仓信号")
            st.dataframe(outcome["result"].signals, use_container_width=True)
            st.caption(f"完整结果在 {out_dir}")
