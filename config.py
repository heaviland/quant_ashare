# -*- coding: utf-8 -*-
"""
全流程唯一的参数入口。

路径都相对本文件所在目录，不依赖你从哪个文件夹启动。
改窗口、手续费、持仓数量、数据源时，只改这个文件。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    # ------------------------------------------------------------------
    # 数据源
    # "akshare"：免费，不需要 Token。
    # "tushare"：需要在 https://tushare.pro 申请 Token，并安装 tushare。
    # ------------------------------------------------------------------
    DATA_SOURCE: str = "akshare"

    # 仅 DATA_SOURCE="tushare" 时会读取。把占位符换成你自己的 Token。
    # 程序日志不会打印这串字符。
    TUSHARE_TOKEN: str = "YOUR_TUSHARE_TOKEN"

    # 000300 沪深300，000905 中证500。两者都是中证指数公司的指数。
    INDEX_CODE: str = "000300"
    INDEX_NAME: str = "沪深300"
    # 净值图上的买入持有基准，默认和股票池用同一个指数。
    BENCHMARK_CODE: str = "000300"
    BENCHMARK_NAME: str = "沪深300"

    # 空字符串表示“运行当天”。日期格式 YYYYMMDD。
    START_DATE: str = "20220101"
    END_DATE: str = ""

    # 复权方式：hfq 后复权，qfq 前复权，none 不复权。
    # 后复权和前复权的日收益率相同（差一个常数倍，算收益率时会约掉）。
    # 后复权的历史价格不会因为样本末端新来一天行情而被整体改写，缓存更稳定。
    ADJUST: str = "hfq"

    # 每次请求之间的停顿，减轻数据源限流。单位：秒。
    REQUEST_SLEEP_SEC: float = 0.4
    REQUEST_RETRIES: int = 3

    # 成分股快照超过这么多天就重新下载。None 表示一直用本地缓存。
    CONSTITUENTS_MAX_AGE_DAYS: int | None = 7

    # 只取成分股列表里排序后的前 N 只，便于先跑通。None 表示全取。
    MAX_STOCKS: int | None = None

    # True 时从东方财富拉行业板块并缓存到 data/industry.csv。
    # 行业请求较多。没有这个文件、这个开关又是 False 时，行业中性化会自动跳过。
    FETCH_INDUSTRY: bool = False

    # 连续多少个交易日没有成交，就在日志里提示（可能已经退市或长期停牌）。
    MAX_SUSPEND_DAYS: int = 30

    # ------------------------------------------------------------------
    # 因子窗口。列名会跟着窗口变，例如 MOM_WINDOW=60 时列名是 mom_60。
    # ------------------------------------------------------------------
    MOM_WINDOW: int = 20          # 过去 N 日涨幅
    REVERSAL_WINDOW: int = 5      # 过去 N 日涨幅取负，做短期反转
    TURNOVER_WINDOW: int = 20     # 过去 N 日平均换手率
    BOLL_WINDOW: int = 20         # 布林带中轨和波动的窗口
    BOLL_K: float = 2.0           # 布林带宽度倍数
    VOL_WINDOW: int = 20          # 过去 N 日收益波动
    AMOUNT_WINDOW: int = 20       # 今日成交额 / 过去 N 日均额

    # MAD 去极值：当日截面中位数 ± MAD_N * 1.4826 * MAD。
    MAD_N: float = 3.0

    # ------------------------------------------------------------------
    # 标签、交叉验证、模型
    # ------------------------------------------------------------------
    # 标签是未来 N 个交易日的收益率：close[t+N] / close[t] - 1。
    # 这个 N 只用在标签上。特征计算不会读取 t 之后的行情。
    LABEL_HORIZON: int = 5

    # 时间序列切分的折数。测试段在训练段之后，并且会再丢掉标签窗口，避免标签读到测试段价格。
    N_SPLITS: int = 5
    # 某一折在清洗后训练样本少于这个数就跳过，避免小样本把树拟合歪。
    MIN_TRAIN_ROWS: int = 200

    # "lightgbm" 或 "random_forest"。两者都只使用 CPU。
    MODEL_TYPE: str = "lightgbm"
    N_ESTIMATORS: int = 200
    LEARNING_RATE: float = 0.05
    NUM_LEAVES: int = 31
    MAX_DEPTH: int = 6
    MIN_CHILD_SAMPLES: int = 50
    SUBSAMPLE: float = 0.8
    COLSAMPLE_BYTREE: float = 0.8
    REG_LAMBDA: float = 1.0
    RANDOM_STATE: int = 42
    # -1 表示用全部 CPU 核心。这里没有 GPU 参数。
    N_JOBS: int = -1

    # 是否在每一折的训练段内部搜索超参数。搜索只用训练段尾部做验证，不看测试段。
    # 网格会并行，默认关闭，避免一次回测把所有组合都训一遍。
    ENABLE_PARAM_SEARCH: bool = False
    SEARCH_METHOD: str = "grid"  # grid 或 ga
    # 训练段最后这么多个交易日只用来给候选参数打分，并且和更早的训练日再隔一个标签窗口。
    INNER_VALID_DAYS: int = 40
    GA_POPULATION: int = 6
    GA_GENERATIONS: int = 3
    GA_MUTATION_RATE: float = 0.3
    GRID_NUM_LEAVES: tuple = (15, 31)
    GRID_LEARNING_RATE: tuple = (0.05, 0.1)
    GRID_MIN_CHILD_SAMPLES: tuple = (20, 50)
    GRID_MAX_DEPTH: tuple = (4, 6)

    # ------------------------------------------------------------------
    # 组合与交易成本
    # ------------------------------------------------------------------
    TOP_N: int = 10
    # 每天收盘新建一笔 Top N，资金分成 HOLD_DAYS 份，重叠持有。
    HOLD_DAYS: int = 5
    # 单边手续费。双边千分之二 = 买入收 0.002，卖出再收 0.002。
    COMMISSION_RATE: float = 0.002
    # 单边滑点千分之一。买入和卖出各计一次。
    SLIPPAGE_RATE: float = 0.001
    INITIAL_NAV: float = 1.0

    # ATR 跟踪止损和固定止盈。止损线用到当天收盘才更新，下一根 K 线才用来判断是否出场。
    ENABLE_ATR_STOP: bool = True
    ATR_WINDOW: int = 14
    ATR_STOP_MULT: float = 2.0
    ATR_TP_MULT: float = 4.0

    TRADING_DAYS: int = 252
    # 年化无风险利率。0 表示夏普比率的超额收益就是策略日收益本身。
    RISK_FREE_RATE: float = 0.0

    # ------------------------------------------------------------------
    # 演示数据（--demo，不访问网络）
    # ------------------------------------------------------------------
    DEMO_N_STOCKS: int = 40
    DEMO_N_DAYS: int = 280
    DEMO_N_INDUSTRIES: int = 5

    # ------------------------------------------------------------------
    # 路径
    # ------------------------------------------------------------------
    DATA_DIR: Path = PROJECT_ROOT / "data"
    OUTPUT_DIR: Path = PROJECT_ROOT / "output"

    def end_date(self) -> str:
        if not self.END_DATE:
            return datetime.now().strftime("%Y%m%d")
        return self.END_DATE

    def feature_cols(self) -> tuple[str, ...]:
        """模型允许使用的列。标签列不在这里，避免被拼进特征矩阵。"""
        return (
            f"mom_{self.MOM_WINDOW}",
            f"reversal_{self.REVERSAL_WINDOW}",
            f"turnover_mean_{self.TURNOVER_WINDOW}",
            f"boll_bias_{self.BOLL_WINDOW}",
            f"volatility_{self.VOL_WINDOW}",
            f"amount_ratio_{self.AMOUNT_WINDOW}",
        )

    def raw_feature_cols(self) -> tuple[str, ...]:
        return tuple(f"raw_{name}" for name in self.feature_cols())

    def label_col(self) -> str:
        return f"label_{self.LABEL_HORIZON}d"

    def data_dir(self, demo: bool) -> Path:
        return self.DATA_DIR / "demo" if demo else self.DATA_DIR

    def output_dir(self, demo: bool) -> Path:
        return self.OUTPUT_DIR / "demo" if demo else self.OUTPUT_DIR

    def cost_per_side(self) -> float:
        """买或卖每一单位权重支付的手续费加滑点。"""
        return self.COMMISSION_RATE + self.SLIPPAGE_RATE


CFG = Config()


def validate_config(cfg: Config) -> None:
    if cfg.DATA_SOURCE not in {"akshare", "tushare"}:
        raise ValueError("DATA_SOURCE 只能是 akshare 或 tushare")
    if cfg.ADJUST not in {"qfq", "hfq", "none"}:
        raise ValueError("ADJUST 只能是 qfq、hfq 或 none")
    if cfg.MODEL_TYPE not in {"lightgbm", "random_forest"}:
        raise ValueError("MODEL_TYPE 只能是 lightgbm 或 random_forest")
    if cfg.SEARCH_METHOD not in {"grid", "ga"}:
        raise ValueError("SEARCH_METHOD 只能是 grid 或 ga")
    if cfg.ATR_WINDOW < 2 or cfg.ATR_STOP_MULT <= 0 or cfg.ATR_TP_MULT <= 0:
        raise ValueError("ATR 窗口至少为 2，止损和止盈倍数必须大于 0")
    if cfg.INNER_VALID_DAYS < cfg.LABEL_HORIZON + 5:
        raise ValueError("INNER_VALID_DAYS 需要比标签窗口再多出几天，否则内部验证没有独立样本")
    if cfg.GA_POPULATION < 2 or cfg.GA_GENERATIONS < 1:
        raise ValueError("遗传算法至少需要 2 个个体、1 代")
    if not 0 < cfg.GA_MUTATION_RATE < 1:
        raise ValueError("GA_MUTATION_RATE 需要在 0 和 1 之间")
    if cfg.TOP_N < 1 or cfg.HOLD_DAYS < 1 or cfg.LABEL_HORIZON < 1:
        raise ValueError("TOP_N、HOLD_DAYS、LABEL_HORIZON 都必须 >= 1")
    if cfg.N_SPLITS < 2:
        raise ValueError("N_SPLITS 至少为 2，否则无法做时间序列交叉验证")
    if cfg.COMMISSION_RATE < 0 or cfg.SLIPPAGE_RATE < 0:
        raise ValueError("手续费和滑点不能为负")
    if cfg.MAD_N <= 0:
        raise ValueError("MAD_N 必须大于 0")
    for name in ("START_DATE",):
        text = getattr(cfg, name)
        if len(text) != 8 or not text.isdigit():
            raise ValueError(f"{name} 需要是 YYYYMMDD")
    end = cfg.end_date()
    if len(end) != 8 or not end.isdigit():
        raise ValueError("END_DATE 需要是 YYYYMMDD，或留空表示今天")
    if end < cfg.START_DATE:
        raise ValueError("END_DATE 早于 START_DATE")
    windows = [
        cfg.MOM_WINDOW,
        cfg.REVERSAL_WINDOW,
        cfg.TURNOVER_WINDOW,
        cfg.BOLL_WINDOW,
        cfg.VOL_WINDOW,
        cfg.AMOUNT_WINDOW,
    ]
    if any(w < 2 for w in windows):
        raise ValueError("因子窗口至少为 2")


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
