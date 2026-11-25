# -*- coding: utf-8 -*-
"""
模块 1：数据获取与清洗。

产出一张平衡面板：每个股票在基准交易日历的每一天都有一行。
价格只向前填充（用已经发生的成交补今天的空档）。
复权因子同样只向前填充。标签不在这个模块里计算。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config
from quant.common import (
    find_column,
    load_table,
    normalize_code,
    normalize_timestamp,
    read_json,
    save_table,
    to_ts_code,
    to_ts_index,
    write_json,
)

logger = logging.getLogger("quant.data")

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume", "amount", "turnover"]
HIST_ALIASES = {
    "date": ["日期", "date", "trade_date", "day"],
    "open": ["开盘", "open"],
    "high": ["最高", "high"],
    "low": ["最低", "low"],
    "close": ["收盘", "close"],
    "volume": ["成交量", "volume", "vol"],
    "amount": ["成交额", "成交金额", "amount"],
    "turnover": ["换手率", "turnover"],
}


@dataclass
class MarketData:
    bars: pd.DataFrame
    benchmark: pd.DataFrame
    industry: pd.Series
    constituents: pd.DataFrame
    benchmark_name: str


def apply_price_adjust(raw: pd.Series, adj_factor: pd.Series, mode: str) -> pd.Series:
    """
    用复权因子把不复权价格换成前复权或后复权。

    记 f_t 为 t 日复权因子：
        后复权_t = 不复权_t * f_t / f_首个有效日
        前复权_t = 不复权_t * f_t / f_最后有效日

    两个序列只差一个常数倍，日收益率完全相同。
    前复权的价格水平会用到样本最后一天的因子做分母；这个分母对所有日期是同一个数，
    收益率里会约掉，所以不会把“未来涨跌”写进历史收益率。
    因子序列本身只向前填充：两次除权之间因子是常数，空档用上一次的因子。
    序列开头还没有因子的日期保持为空，不用后来的因子回填。
    """
    price = pd.to_numeric(raw, errors="coerce").astype(float)
    if mode == "none":
        return price.copy()
    if mode not in {"qfq", "hfq"}:
        raise ValueError(f"未知复权方式: {mode}")

    factor = pd.to_numeric(adj_factor, errors="coerce").astype(float).replace(0, np.nan)
    factor = factor.ffill()
    valid = factor.dropna()
    if valid.empty:
        raise ValueError("复权因子全为空，无法复权")
    base = float(valid.iloc[-1] if mode == "qfq" else valid.iloc[0])
    if not np.isfinite(base) or base == 0:
        raise ValueError("复权因子基准无效")
    return price * factor / base


def _retry(action, retries: int, sleep_sec: float, what: str):
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return action()
        except Exception as exc:  # 网络接口的异常类型不稳定，统一重试
            last_error = exc
            logger.warning("%s 失败（%s/%s）: %s", what, attempt, retries, exc)
            if attempt < retries:
                time.sleep(sleep_sec * attempt)
    assert last_error is not None
    raise last_error


def _import_akshare():
    try:
        import akshare as ak
    except ImportError as exc:
        raise ImportError("请先安装 akshare：py -3.13 -m pip install akshare") from exc
    return ak


def _import_tushare(cfg: Config):
    token = cfg.TUSHARE_TOKEN.strip()
    if token in {"", "YOUR_TUSHARE_TOKEN"}:
        raise RuntimeError(
            "DATA_SOURCE 为 tushare，但 config.py 里的 TUSHARE_TOKEN 还是占位符。"
            "请打开 config.py，把 TUSHARE_TOKEN 换成你在 tushare.pro 申请到的 Token。"
        )
    try:
        import tushare as ts
    except ImportError as exc:
        raise ImportError("请先安装 tushare：py -3.13 -m pip install tushare") from exc
    ts.set_token(token)
    return ts.pro_api()


def _normalize_hist_frame(raw: pd.DataFrame, code: str, turnover_is_percent: bool) -> pd.DataFrame:
    frame = pd.DataFrame()
    frame["date"] = normalize_timestamp(raw[find_column(raw, HIST_ALIASES["date"])])
    for col, keys in HIST_ALIASES.items():
        if col == "date":
            continue
        try:
            source = find_column(raw, keys)
            frame[col] = pd.to_numeric(raw[source], errors="coerce")
        except KeyError:
            frame[col] = np.nan
    frame["code"] = normalize_code(code)
    # akshare / tushare 的换手率字段是百分数，2.5 表示 2.5%。入库统一成小数 0.025。
    if turnover_is_percent:
        frame["turnover"] = frame["turnover"] / 100.0
    frame = frame.dropna(subset=["date"])
    frame = frame[frame["code"] != ""]
    return frame[["date", "code", *OHLCV_COLUMNS]]


def _normalize_constituents(raw: pd.DataFrame) -> pd.DataFrame:
    code_col = find_column(raw, ["成分券代码", "品种代码", "股票代码", "证券代码", "con_code", "code"])
    try:
        name_col = find_column(raw, ["成分券名称", "品种名称", "股票名称", "证券名称", "name"])
        names = raw[name_col].astype(str)
    except KeyError:
        names = pd.Series([""] * len(raw), index=raw.index)
    out = pd.DataFrame(
        {
            "code": raw[code_col].map(normalize_code),
            "name": names.to_numpy(),
        }
    )
    out = out[out["code"] != ""].drop_duplicates("code").sort_values("code").reset_index(drop=True)
    return out


def _limit_constituents(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = df.sort_values("code").reset_index(drop=True)
    if cfg.MAX_STOCKS is not None:
        out = out.head(int(cfg.MAX_STOCKS)).copy()
        logger.info("MAX_STOCKS=%s，实际使用 %s 只股票", cfg.MAX_STOCKS, len(out))
    return out


def fetch_constituents(cfg: Config) -> pd.DataFrame:
    if cfg.DATA_SOURCE == "akshare":
        frame = _fetch_constituents_akshare(cfg)
    elif cfg.DATA_SOURCE == "tushare":
        frame = _fetch_constituents_tushare(cfg)
    else:
        raise ValueError(cfg.DATA_SOURCE)
    frame = _limit_constituents(frame, cfg)
    if frame.empty:
        raise RuntimeError(f"指数 {cfg.INDEX_CODE} 没有取到成分股")
    logger.info("成分股数量: %s（指数 %s）", len(frame), cfg.INDEX_CODE)
    return frame


def _fetch_constituents_akshare(cfg: Config) -> pd.DataFrame:
    ak = _import_akshare()
    errors: list[str] = []
    callers = [
        ("csindex", lambda: ak.index_stock_cons_csindex(symbol=cfg.INDEX_CODE)),
        ("sina", lambda: ak.index_stock_cons(symbol=cfg.INDEX_CODE)),
        ("csindex_weight", lambda: ak.index_stock_cons_weight_csindex(symbol=cfg.INDEX_CODE)),
    ]
    for name, fn in callers:
        try:
            raw = _retry(fn, cfg.REQUEST_RETRIES, cfg.REQUEST_SLEEP_SEC, f"成分股接口 {name}")
            frame = _normalize_constituents(raw)
            if frame.empty:
                raise ValueError("返回空表")
            logger.info("成分股接口使用 %s", name)
            return frame
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            logger.warning("成分股接口 %s 不可用: %s", name, exc)
    raise RuntimeError("成分股接口都失败了。" + " | ".join(errors))


def _fetch_constituents_tushare(cfg: Config) -> pd.DataFrame:
    """
    用 index_weight 的历史月度成分做股票池。
    这个接口需要 tushare 积分。失败时请改 DATA_SOURCE 为 akshare，
    或自己准备 data/index_members_pit.csv。
    """
    pro = _import_tushare(cfg)
    index_code = to_ts_index(cfg.INDEX_CODE)
    start = cfg.START_DATE
    end = cfg.end_date()
    frames: list[pd.DataFrame] = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        chunk_start = max(start, f"{year}0101")
        chunk_end = min(end, f"{year}1231")

        def _pull(s=chunk_start, e=chunk_end):
            return pro.index_weight(index_code=index_code, start_date=s, end_date=e)

        part = _retry(_pull, cfg.REQUEST_RETRIES, cfg.REQUEST_SLEEP_SEC, f"index_weight {year}")
        if part is not None and len(part):
            frames.append(part)
        time.sleep(cfg.REQUEST_SLEEP_SEC)
    if not frames:
        raise RuntimeError("tushare index_weight 没有返回成分股")
    raw = pd.concat(frames, ignore_index=True)
    # 原始月度成分留在本地。行情拼好之后按交易日展开，不在这里访问网络。
    save_table(raw, cfg.DATA_DIR / "index_weight.parquet")
    return _normalize_constituents(raw)


def fetch_benchmark(cfg: Config) -> pd.DataFrame:
    if cfg.DATA_SOURCE == "akshare":
        frame = _fetch_benchmark_akshare(cfg)
    else:
        frame = _fetch_benchmark_tushare(cfg)
    frame = frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if len(frame) < 30:
        raise RuntimeError("基准行情短于 30 个交易日，无法回测")
    logger.info(
        "基准 %s 行情 %s ~ %s，共 %s 天",
        cfg.BENCHMARK_CODE,
        frame["date"].iloc[0].date(),
        frame["date"].iloc[-1].date(),
        len(frame),
    )
    return frame


def _fetch_benchmark_akshare(cfg: Config) -> pd.DataFrame:
    """
    按这个顺序尝试基准行情：中证指数官网、东方财富、新浪。
    中证接口只依赖指数代码，不先拉全市场代码表，被东方财富限流时仍然可用。
    """
    ak = _import_akshare()
    start, end = cfg.START_DATE, cfg.end_date()
    prefixed = f"sh{normalize_code(cfg.BENCHMARK_CODE)}"
    attempts: list[tuple[str, object]] = []
    if hasattr(ak, "index_hist_csindex"):
        attempts.append(
            ("index_hist_csindex", lambda: ak.index_hist_csindex(symbol=cfg.BENCHMARK_CODE, start_date=start, end_date=end))
        )
    if hasattr(ak, "index_zh_hist_em"):
        attempts.append(
            ("index_zh_hist_em", lambda: ak.index_zh_hist_em(symbol=cfg.BENCHMARK_CODE, period="daily", start_date=start, end_date=end))
        )
    if hasattr(ak, "index_zh_a_hist"):
        attempts.append(
            ("index_zh_a_hist", lambda: ak.index_zh_a_hist(symbol=cfg.BENCHMARK_CODE, period="daily", start_date=start, end_date=end))
        )
    if hasattr(ak, "index_zh_daily_sina"):
        attempts.append(("index_zh_daily_sina", lambda: ak.index_zh_daily_sina(symbol=prefixed)))
    if hasattr(ak, "stock_zh_index_daily"):
        attempts.append(("stock_zh_index_daily", lambda: ak.stock_zh_index_daily(symbol=prefixed)))

    errors: list[str] = []
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    for name, fn in attempts:
        try:
            raw = _retry(fn, cfg.REQUEST_RETRIES, cfg.REQUEST_SLEEP_SEC, f"基准 {name}")
            frame = _normalize_hist_frame(raw, cfg.BENCHMARK_CODE, turnover_is_percent=False)
            frame = frame[(frame["date"] >= start_ts) & (frame["date"] <= end_ts)]
            frame = frame[["date", "close"]].dropna()
            if frame.empty:
                raise RuntimeError("过滤后没有收盘价")
            logger.info("基准行情使用 %s", name)
            return frame
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            logger.warning("基准接口 %s 失败: %s", name, exc)
    raise RuntimeError("基准行情接口都失败了。" + " | ".join(errors))


def _fetch_benchmark_tushare(cfg: Config) -> pd.DataFrame:
    pro = _import_tushare(cfg)
    ts_code = to_ts_index(cfg.BENCHMARK_CODE)

    def _pull():
        return pro.index_daily(ts_code=ts_code, start_date=cfg.START_DATE, end_date=cfg.end_date())

    raw = _retry(_pull, cfg.REQUEST_RETRIES, cfg.REQUEST_SLEEP_SEC, "tushare index_daily")
    frame = _normalize_hist_frame(raw, cfg.BENCHMARK_CODE, turnover_is_percent=False)
    return frame[["date", "close"]].dropna()


def fetch_one_stock(code: str, cfg: Config) -> pd.DataFrame:
    if cfg.DATA_SOURCE == "akshare":
        return _fetch_one_akshare(code, cfg)
    return _fetch_one_tushare(code, cfg)


def _market_prefix(code: str) -> str:
    """腾讯、新浪日线需要带交易所前缀。"""
    code = normalize_code(code)
    if code.startswith(("6", "9")):
        return f"sh{code}"
    if code.startswith(("4", "8", "92")):
        return f"bj{code}"
    return f"sz{code}"


def _fetch_one_akshare(code: str, cfg: Config) -> pd.DataFrame:
    """
    akshare 的 adjust 参数在服务端完成复权："" 不复权，qfq 前复权，hfq 后复权。
    这里直接请求 config.ADJUST 对应的价格，不再对返回结果乘第二次因子。

    1.20.46 起 stock_zh_a_hist 改名为 stock_zh_a_hist_em。
    东方财富被限流时，再试腾讯行情 stock_zh_a_hist_tx。
    """
    ak = _import_akshare()
    adjust = {"qfq": "qfq", "hfq": "hfq", "none": ""}[cfg.ADJUST]
    start, end = cfg.START_DATE, cfg.end_date()
    errors: list[str] = []

    def _accept(raw: pd.DataFrame) -> pd.DataFrame:
        if raw is None or len(raw) == 0:
            raise RuntimeError("返回空表")
        return _normalize_hist_frame(raw, code, turnover_is_percent=True)

    if hasattr(ak, "stock_zh_a_hist_em"):
        try:
            raw = _retry(
                lambda: ak.stock_zh_a_hist_em(
                    symbol=code, period="daily", start_date=start, end_date=end, adjust=adjust
                ),
                cfg.REQUEST_RETRIES,
                cfg.REQUEST_SLEEP_SEC,
                f"日线 stock_zh_a_hist_em {code}",
            )
            return _accept(raw)
        except Exception as exc:
            errors.append(f"stock_zh_a_hist_em: {exc}")
            logger.warning("%s 的东方财富日线失败: %s", code, exc)
    if hasattr(ak, "stock_zh_a_hist"):
        try:
            raw = _retry(
                lambda: ak.stock_zh_a_hist(
                    symbol=code, period="daily", start_date=start, end_date=end, adjust=adjust
                ),
                cfg.REQUEST_RETRIES,
                cfg.REQUEST_SLEEP_SEC,
                f"日线 stock_zh_a_hist {code}",
            )
            return _accept(raw)
        except Exception as exc:
            errors.append(f"stock_zh_a_hist: {exc}")
            logger.warning("%s 的旧版日线接口失败: %s", code, exc)
    if hasattr(ak, "stock_zh_a_hist_tx"):
        symbol = _market_prefix(code)
        try:
            raw = _retry(
                lambda: ak.stock_zh_a_hist_tx(symbol=symbol, start_date=start, end_date=end, adjust=adjust),
                cfg.REQUEST_RETRIES,
                cfg.REQUEST_SLEEP_SEC,
                f"日线 stock_zh_a_hist_tx {code}",
            )
            return _accept(raw)
        except Exception as exc:
            errors.append(f"stock_zh_a_hist_tx: {exc}")
            logger.warning("%s 的腾讯日线失败: %s", code, exc)
    raise RuntimeError(f"{code} 日线接口都失败了。" + " | ".join(errors))


def _fetch_one_tushare(code: str, cfg: Config) -> pd.DataFrame:
    """
    tushare daily 是不复权行情。复权因子来自 adj_factor。
    换手率来自 daily_basic 的 turnover_rate（百分数）。
    成交量单位是“手”，这里乘 100 换成股；成交额单位是“千元”，这里乘 1000 换成元。
    """
    pro = _import_tushare(cfg)
    ts_code = to_ts_code(code)
    start, end = cfg.START_DATE, cfg.end_date()

    def _daily():
        return pro.daily(ts_code=ts_code, start_date=start, end_date=end)

    daily = _retry(_daily, cfg.REQUEST_RETRIES, cfg.REQUEST_SLEEP_SEC, f"tushare daily {code}")
    if daily is None or len(daily) == 0:
        raise RuntimeError(f"{code} 没有 daily 数据")
    daily = daily.copy()
    daily["vol"] = pd.to_numeric(daily["vol"], errors="coerce") * 100.0
    daily["amount"] = pd.to_numeric(daily["amount"], errors="coerce") * 1000.0
    frame = _normalize_hist_frame(daily, code, turnover_is_percent=False)

    def _factor():
        return pro.adj_factor(ts_code=ts_code, start_date=start, end_date=end)

    try:
        factor = _retry(_factor, cfg.REQUEST_RETRIES, cfg.REQUEST_SLEEP_SEC, f"adj_factor {code}")
        factor = factor.copy()
        factor["date"] = normalize_timestamp(factor[find_column(factor, ["trade_date", "日期", "date"])])
        factor["adj_factor"] = pd.to_numeric(factor[find_column(factor, ["adj_factor", "复权因子"])], errors="coerce")
        factor = factor.sort_values("date").drop_duplicates("date")
        merged = frame.merge(factor[["date", "adj_factor"]], on="date", how="left")
        for col in ("open", "high", "low", "close"):
            merged[col] = apply_price_adjust(merged[col], merged["adj_factor"], cfg.ADJUST).to_numpy()
        frame = merged[["date", "code", *OHLCV_COLUMNS]]
    except Exception as exc:
        logger.warning("%s 复权失败，这只股票改用不复权价格: %s", code, exc)

    def _basic():
        return pro.daily_basic(
            ts_code=ts_code,
            start_date=start,
            end_date=end,
            fields="ts_code,trade_date,turnover_rate",
        )

    try:
        basic = _retry(_basic, cfg.REQUEST_RETRIES, cfg.REQUEST_SLEEP_SEC, f"daily_basic {code}")
        basic = basic.copy()
        basic["date"] = normalize_timestamp(basic["trade_date"])
        basic["turnover"] = pd.to_numeric(basic["turnover_rate"], errors="coerce") / 100.0
        frame = frame.drop(columns=["turnover"]).merge(basic[["date", "turnover"]], on="date", how="left")
    except Exception as exc:
        logger.warning("%s 换手率获取失败，换手率因子会缺失: %s", code, exc)
    return frame


def _raw_bar_path(cfg: Config, code: str) -> Path:
    return cfg.DATA_DIR / "bars" / f"{code}.parquet"


def _cache_covers(df: pd.DataFrame, cfg: Config) -> bool:
    if df.empty or "adjust_mode" not in df.columns or "source" not in df.columns:
        return False
    if str(df["adjust_mode"].iloc[0]) != cfg.ADJUST or str(df["source"].iloc[0]) != cfg.DATA_SOURCE:
        return False
    start = pd.Timestamp(cfg.START_DATE)
    end = pd.Timestamp(cfg.end_date())
    # 缓存覆盖到请求区间即可。末端允许差 7 天，避开刚收盘尚未入库的交易日。
    return df["date"].min() <= start and df["date"].max() >= end - pd.Timedelta(days=7)


def load_or_fetch_stock(code: str, cfg: Config, refresh: bool, skip_fetch: bool) -> pd.DataFrame:
    path = _raw_bar_path(cfg, code)
    if path.exists() and not refresh:
        cached = load_table(path)
        cached["date"] = normalize_timestamp(cached["date"])
        if _cache_covers(cached, cfg):
            logger.info("使用缓存 %s", code)
            return cached
        logger.info("%s 缓存区间或复权方式不匹配，重新下载", code)
    if skip_fetch:
        raise FileNotFoundError(f"--skip-fetch 模式下缺少 {code} 的可用缓存: {path}")
    frame = fetch_one_stock(code, cfg)
    frame["adjust_mode"] = cfg.ADJUST
    frame["source"] = cfg.DATA_SOURCE
    save_table(frame, path)
    time.sleep(cfg.REQUEST_SLEEP_SEC)
    return frame


def fetch_all_stocks(codes: list[str], cfg: Config, refresh: bool, skip_fetch: bool) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    for i, code in enumerate(codes, start=1):
        logger.info("行情进度 %s/%s %s", i, len(codes), code)
        try:
            frames.append(load_or_fetch_stock(code, cfg, refresh=refresh, skip_fetch=skip_fetch))
        except Exception as exc:
            failed.append(code)
            logger.warning("跳过 %s: %s", code, exc)
    if not frames:
        raise RuntimeError("一只股票的行情都没有拿到")
    if len(failed) / len(codes) > 0.3:
        raise RuntimeError(f"失败股票超过 30%: {failed[:20]}")
    if failed:
        logger.warning("以下股票被跳过: %s", ",".join(failed))
    out = pd.concat(frames, ignore_index=True)
    return out


def load_industry(codes: list[str], cfg: Config, refresh: bool, skip_fetch: bool) -> pd.Series:
    """
    行业数据接口。

    优先读 data/industry.csv，列名 code, industry。
    文件不存在且 FETCH_INDUSTRY 为 True 时，才去东方财富下载并写成这个文件。
    两种来源都没有时返回空 Series，因子模块会跳过行业中性化。
    """
    path = cfg.DATA_DIR / "industry.csv"
    if path.exists() and not refresh:
        frame = pd.read_csv(path, dtype=str, encoding="utf-8")
        return _industry_series(frame, codes)

    if not cfg.FETCH_INDUSTRY:
        logger.info("未提供行业文件，且 FETCH_INDUSTRY=False。行业中性化保持关闭。")
        return pd.Series(dtype=object)

    if skip_fetch:
        logger.info("skip-fetch 模式下不下载行业，行业中性化保持关闭。")
        return pd.Series(dtype=object)

    series = _fetch_industry_akshare(set(codes), cfg)
    if series.empty:
        logger.warning("行业下载结果为空，行业中性化保持关闭。")
        return series
    out = series.rename("industry").rename_axis("code").reset_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("行业映射已写入 %s，覆盖 %s 只股票", path, len(series))
    return series


def _industry_series(frame: pd.DataFrame, codes: list[str]) -> pd.Series:
    code_col = find_column(frame, ["code", "代码", "股票代码"])
    ind_col = find_column(frame, ["industry", "行业", "板块"])
    out = pd.DataFrame(
        {
            "code": frame[code_col].map(normalize_code),
            "industry": frame[ind_col].astype(str),
        }
    )
    out = out[(out["code"] != "") & (out["industry"].str.lower() != "nan")]
    out = out.drop_duplicates("code")
    series = out.set_index("code")["industry"]
    matched = series.reindex(codes).dropna()
    logger.info("行业文件匹配到 %s / %s 只股票", len(matched), len(codes))
    return series


def _fetch_industry_akshare(codes: set[str], cfg: Config) -> pd.Series:
    ak = _import_akshare()
    boards = _retry(
        ak.stock_board_industry_name_em,
        cfg.REQUEST_RETRIES,
        cfg.REQUEST_SLEEP_SEC,
        "行业板块列表",
    )
    name_col = find_column(boards, ["板块名称", "name"])
    mapping: dict[str, str] = {}
    names = boards[name_col].dropna().astype(str).unique().tolist()
    for i, name in enumerate(names, start=1):
        logger.info("行业板块 %s/%s %s", i, len(names), name)

        def _pull(board=name):
            return ak.stock_board_industry_cons_em(symbol=board)

        try:
            cons = _retry(_pull, cfg.REQUEST_RETRIES, cfg.REQUEST_SLEEP_SEC, f"行业成分 {name}")
            code_col = find_column(cons, ["代码", "code"])
        except Exception as exc:
            logger.warning("行业 %s 跳过: %s", name, exc)
            continue
        for raw_code in cons[code_col]:
            code = normalize_code(raw_code)
            if code in codes and code not in mapping:
                mapping[code] = name
        time.sleep(cfg.REQUEST_SLEEP_SEC)
        if codes.issubset(mapping):
            break
    return pd.Series(mapping, name="industry")


def load_pit(cfg: Config) -> pd.DataFrame | None:
    """
    点-时成分文件 data/index_members_pit.csv，列：date, code。
    有这个文件时，某只股票只在它出现的交易日进入可交易股票池。
    没有这个文件时，整个回测都使用当前成分股快照，存在幸存者偏差。
    """
    path = cfg.DATA_DIR / "index_members_pit.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path, dtype=str, encoding="utf-8")
    date_col = find_column(frame, ["date", "日期", "trade_date"])
    code_col = find_column(frame, ["code", "代码", "con_code"])
    out = pd.DataFrame(
        {
            "date": normalize_timestamp(frame[date_col]),
            "code": frame[code_col].map(normalize_code),
        }
    )
    out = out.dropna(subset=["date"])
    out = out[out["code"] != ""].drop_duplicates().reset_index(drop=True)
    if out.empty:
        raise RuntimeError(f"{path} 没有有效的 date, code 行")
    logger.info("读取点-时成分 %s 行，股票 %s 只", len(out), out["code"].nunique())
    return out


def membership_from_snapshots(snapshots: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """
    把月度成分快照铺到每个交易日。
    交易日 D 使用“日期 <= D 的最近一张快照”。第一张快照之前没有成分。
    这是月度成分能做到的精度：两次快照之间视为成分不变。
    """
    snaps = snapshots.copy()
    date_col = find_column(snaps, ["trade_date", "日期", "date"])
    code_col = find_column(snaps, ["con_code", "成分券代码", "code"])
    snaps["date"] = normalize_timestamp(snaps[date_col])
    snaps["code"] = snaps[code_col].map(normalize_code)
    snaps = snaps.dropna(subset=["date"])
    snaps = snaps[snaps["code"] != ""].drop_duplicates(["date", "code"])
    snap_dates = np.array(sorted(snaps["date"].unique()))
    grouped = {d: g["code"].tolist() for d, g in snaps.groupby("date")}
    calendar = pd.DatetimeIndex(sorted(pd.unique(calendar)))
    pos = np.searchsorted(snap_dates, calendar.values, side="right") - 1
    rows: list[tuple[pd.Timestamp, str]] = []
    for day, j in zip(calendar, pos):
        if j < 0:
            continue
        snap_day = pd.Timestamp(snap_dates[j])
        for code in grouped[snap_day]:
            rows.append((pd.Timestamp(day), code))
    return pd.DataFrame(rows, columns=["date", "code"])


def assign_universe(bars: pd.DataFrame, pit: pd.DataFrame | None) -> pd.DataFrame:
    out = bars.copy()
    if pit is None:
        out["in_universe"] = True
        logger.warning(
            "使用当前成分股快照覆盖全部历史。回测含有幸存者偏差："
            "后来被调出指数的股票不会出现，新纳入的股票会在纳入前就进入股票池。"
            "若要按历史成分交易，请提供 data/index_members_pit.csv（列 date, code），"
            "或把 DATA_SOURCE 改成 tushare 以使用 index_weight。"
        )
        return out
    key = pit[["date", "code"]].drop_duplicates().assign(in_universe=True)
    out = out.drop(columns=["in_universe"], errors="ignore")
    out = out.merge(key, on=["date", "code"], how="left")
    out["in_universe"] = out["in_universe"].fillna(False).astype(bool)
    # 尚未上市的日期即使出现在成分表里也不能交易，后面的 tradable 仍会挡住。
    covered = float(out["in_universe"].mean()) if len(out) else 0.0
    logger.info("点-时成分覆盖了全部行情行的 %.2f%%", covered * 100)
    return out


def clean_bars(raw: pd.DataFrame, calendar: pd.Series, cfg: Config) -> pd.DataFrame:
    """
    清洗规则：

    1. 价格、成交量转成数字，丢掉收盘价小于等于 0 的脏行，同一天同一代码只留最后一条。
    2. 重新索引到基准交易日历。日历上没有行情的格子视为“这一天没有成交”。
    3. 先根据原始成交量打上 tradable / suspended，再填充价格。
       停牌日保留“不可交易”标记，避免填充后的价格被当成当天可以买卖。
    4. 开高低收只做 ffill：用该股票更早的价格补今天。
       这只用到已经发生的成交。不用 bfill，也不会用 shift 取明天的价格。
    5. 成交量和成交额的空缺填 0，表示没有成交。换手率在停牌和上市前记 0。
    """
    df = raw.copy()
    df["date"] = normalize_timestamp(df["date"])
    df["code"] = df["code"].map(normalize_code)
    for col in OHLCV_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df[df["code"] != ""]
    bad_price = df["close"].notna() & (df["close"] <= 0)
    logger.info("剔除收盘价<=0 的记录 %s 行", int(bad_price.sum()))
    df = df.loc[~bad_price]
    before = len(df)
    df = df.drop_duplicates(["date", "code"], keep="last")
    logger.info("剔除重复的日期-代码 %s 行", before - len(df))

    calendar_index = pd.DatetimeIndex(normalize_timestamp(pd.Series(calendar)).dropna().unique()).sort_values()
    codes = sorted(df["code"].unique())
    if len(calendar_index) == 0 or len(codes) == 0:
        raise RuntimeError("清洗时没有交易日或没有股票")
    full_index = pd.MultiIndex.from_product([calendar_index, codes], names=["date", "code"])
    df = df.set_index(["date", "code"])[OHLCV_COLUMNS].reindex(full_index).reset_index()
    # 同一只股票内部按日期升序。ffill 和 cumsum 都沿着这个顺序只看更早的行。
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    has_price = df["close"].notna()
    has_bar = has_price & df["volume"].fillna(0).gt(0)
    # cumsum 沿时间向前累加。某一天的结果只包含这一天和更早的“有价格”标记。
    seen = has_price.groupby(df["code"], sort=False).cumsum().gt(0)
    df["listed"] = seen.reindex(df.index).fillna(False).astype(bool)
    df["tradable"] = has_bar.reindex(df.index).fillna(False).astype(bool)
    df["suspended"] = (df["listed"] & ~df["tradable"]).astype(bool)

    # groupby.ffill 按代码分组，只用该组里更早的观测。
    df[OHLCV_COLUMNS[:4]] = df.groupby("code", sort=False)[OHLCV_COLUMNS[:4]].ffill()
    df["volume"] = df["volume"].fillna(0.0)
    df["amount"] = df["amount"].fillna(0.0)
    quiet = df["suspended"] | ~df["listed"]
    df.loc[quiet, "turnover"] = 0.0

    counts = df.groupby("code")["date"].nunique()
    if counts.nunique() != 1:
        raise RuntimeError("清洗后的面板不完整，后续按行数计算的持有期会错位")
    _warn_long_suspension(df, cfg.MAX_SUSPEND_DAYS)
    logger.info(
        "清洗完成：股票 %s，交易日 %s，可交易行占比 %.2f%%",
        df["code"].nunique(),
        df["date"].nunique(),
        100 * float(df["tradable"].mean()),
    )
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def _warn_long_suspension(df: pd.DataFrame, limit: int) -> None:
    stuck: list[str] = []
    for code, group in df.groupby("code", sort=False):
        flags = group.sort_values("date")["suspended"].to_numpy()
        tail = 0
        for flag in flags[::-1]:
            if not flag:
                break
            tail += 1
        if tail >= limit:
            stuck.append(f"{code}({tail}日)")
    if stuck:
        logger.warning(
            "这些股票在样本末端连续停牌或没有成交，持仓市值会停在最后一次成交价: %s",
            ",".join(stuck[:30]),
        )


def build_demo_market(cfg: Config) -> MarketData:
    """合成一段可复现的行情，用来检查管线本身，不代表真实收益。"""
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    dates = pd.bdate_range("2022-01-03", periods=cfg.DEMO_N_DAYS)
    codes = [f"{i:06d}" for i in range(1, cfg.DEMO_N_STOCKS + 1)]
    shock = rng.normal(0.0003, 0.02, size=(len(dates), len(codes)))
    close = 10.0 * np.exp(np.cumsum(shock, axis=0))
    noise = rng.normal(0.0, 0.004, size=close.shape)
    open_ = close * (1.0 + noise)
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=close.shape)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=close.shape)))
    volume = rng.integers(10_000, 2_000_000, size=close.shape).astype(float)
    amount = close * volume
    turnover = rng.uniform(0.005, 0.08, size=close.shape)

    rows = []
    for j, code in enumerate(codes):
        part = pd.DataFrame(
            {
                "date": dates,
                "code": code,
                "open": open_[:, j],
                "high": high[:, j],
                "low": low[:, j],
                "close": close[:, j],
                "volume": volume[:, j],
                "amount": amount[:, j],
                "turnover": turnover[:, j],
            }
        )
        rows.append(part)
    raw = pd.concat(rows, ignore_index=True)
    # 故意挖掉一只股票中间一天，确认清洗会向前填充而不是拿后一天的价格。
    hole = (raw["code"] == codes[0]) & (raw["date"] == dates[10])
    raw.loc[hole, ["open", "high", "low", "close", "volume", "amount", "turnover"]] = np.nan

    stock_ret = pd.DataFrame(close, index=dates).pct_change().mean(axis=1).fillna(0.0)
    benchmark = pd.DataFrame({"date": dates, "close": 1000.0 * (1.0 + stock_ret).cumprod()})
    industries = [f"行业{i + 1}" for i in range(cfg.DEMO_N_INDUSTRIES)]
    industry = pd.Series({code: industries[i % len(industries)] for i, code in enumerate(codes)}, name="industry")
    constituents = pd.DataFrame({"code": codes, "name": [f"演示{code}" for code in codes]})
    bars = clean_bars(raw, benchmark["date"], cfg)
    bars["in_universe"] = True
    bars["industry"] = bars["code"].map(industry)
    logger.info("演示数据已生成：%s 只股票，%s 个交易日", len(codes), len(dates))
    return MarketData(
        bars=bars,
        benchmark=benchmark,
        industry=industry,
        constituents=constituents,
        benchmark_name="演示等权基准",
    )


def _dataset_paths(cfg: Config) -> dict[str, Path]:
    root = cfg.DATA_DIR
    return {
        "bars": root / "daily_bars.parquet",
        "benchmark": root / "benchmark.parquet",
        "constituents": root / "constituents.parquet",
        "meta": root / "dataset_meta.json",
    }


def _constituents_cache_ok(path: Path, cfg: Config) -> bool:
    if not path.exists():
        return False
    frame = load_table(path)
    if "index_code" not in frame.columns or str(frame["index_code"].iloc[0]) != cfg.INDEX_CODE:
        return False
    if cfg.CONSTITUENTS_MAX_AGE_DAYS is None:
        return True
    age_days = (time.time() - path.stat().st_mtime) / 86400
    return age_days <= cfg.CONSTITUENTS_MAX_AGE_DAYS


def load_market_data(cfg: Config, *, demo: bool, refresh: bool, skip_fetch: bool) -> MarketData:
    if demo:
        data = build_demo_market(cfg)
        _persist_market(data, cfg, demo=True)
        return data
    if refresh and skip_fetch:
        raise ValueError("--refresh 和 --skip-fetch 不能同时使用")

    paths = _dataset_paths(cfg)
    if paths["bars"].exists() and paths["benchmark"].exists() and _combined_cache_valid(cfg) and not refresh:
        logger.info("读取本地清洗后的行情缓存")
        return _load_persisted(cfg, demo=False)

    if skip_fetch and not (paths["bars"].exists() and paths["benchmark"].exists()):
        raise FileNotFoundError("没有可用的本地缓存。请先去掉 --skip-fetch 下载数据。")

    constituents = _load_or_fetch_constituents(cfg, refresh=refresh, skip_fetch=skip_fetch)
    if skip_fetch:
        if not paths["benchmark"].exists():
            raise FileNotFoundError("skip-fetch 模式下没有基准行情缓存")
        benchmark = _load_benchmark(paths["benchmark"])
    else:
        benchmark = fetch_benchmark(cfg)
    codes = constituents["code"].tolist()
    raw = fetch_all_stocks(codes, cfg, refresh=refresh, skip_fetch=skip_fetch)
    bars = clean_bars(raw, benchmark["date"], cfg)
    industry = load_industry(codes, cfg, refresh=refresh, skip_fetch=skip_fetch)
    pit = load_pit(cfg)
    if pit is None:
        pit = _pit_from_saved_weights(cfg, benchmark["date"], codes)
    bars = assign_universe(bars, pit)
    bars["industry"] = bars["code"].map(industry) if len(industry) else pd.NA
    data = MarketData(
        bars=bars,
        benchmark=benchmark[["date", "close"]].copy(),
        industry=industry,
        constituents=constituents,
        benchmark_name=cfg.BENCHMARK_NAME,
    )
    _persist_market(data, cfg, demo=False)
    return data


def parse_codes(text: str) -> list[str]:
    """把网页或命令行里的代码串拆开。支持逗号、空格、换行和中文逗号。"""
    cleaned = text.replace("，", ",").replace(";", ",").replace("；", ",").replace("\n", ",").replace("\t", ",")
    codes: list[str] = []
    for part in cleaned.replace(" ", ",").split(","):
        code = normalize_code(part.strip())
        if code and code not in codes:
            codes.append(code)
    return codes


def load_custom_universe(
    cfg: Config,
    codes: list[str],
    *,
    refresh: bool,
    skip_fetch: bool,
) -> MarketData:
    """
    按用户给出的股票代码拉行情。
    单只缓存仍写到 data/bars，方便下次复用。
    合并后的面板只写到 data/custom，不会覆盖 data/daily_bars.parquet。
    """
    codes = [normalize_code(code) for code in codes]
    codes = [code for code in dict.fromkeys(codes) if code]
    if len(codes) < 8:
        raise ValueError("截面选股至少需要 8 只股票。少于 8 只时，截面标准化和前 N 名都没有比较对象。")
    raw = fetch_all_stocks(codes, cfg, refresh=refresh, skip_fetch=skip_fetch)
    try:
        benchmark = fetch_benchmark(cfg)
        benchmark_name = cfg.BENCHMARK_NAME
    except Exception:
        logger.warning("基准指数下载失败，改用这批股票收盘价的截面均值作为基准。", exc_info=True)
        benchmark = raw.groupby("date", sort=True)["close"].mean().rename("close").reset_index()
        benchmark["date"] = normalize_timestamp(benchmark["date"])
        benchmark_name = "等权均价"
    bars = clean_bars(raw, benchmark["date"], cfg)
    bars["in_universe"] = True
    bars["industry"] = pd.NA
    constituents = pd.DataFrame({"code": codes, "name": ""})
    data = MarketData(
        bars=bars,
        benchmark=benchmark[["date", "close"]].copy(),
        industry=pd.Series(dtype=object),
        constituents=constituents,
        benchmark_name=benchmark_name,
    )
    custom_dir = cfg.DATA_DIR / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    save_table(data.bars, custom_dir / "daily_bars.parquet")
    save_table(data.benchmark, custom_dir / "benchmark.parquet")
    logger.info("自选股票行情已写入 %s，没有改动 data/daily_bars.parquet", custom_dir)
    return data


def _load_or_fetch_constituents(cfg: Config, refresh: bool, skip_fetch: bool) -> pd.DataFrame:
    path = _dataset_paths(cfg)["constituents"]
    if not refresh and _constituents_cache_ok(path, cfg):
        frame = load_table(path)
        frame["code"] = frame["code"].map(normalize_code)
        logger.info("使用成分股缓存 %s 只", frame["code"].nunique())
        return _limit_constituents(frame, cfg)
    if skip_fetch:
        if not path.exists():
            raise FileNotFoundError("skip-fetch 模式下没有成分股缓存")
        frame = load_table(path)
        frame["code"] = frame["code"].map(normalize_code)
        return _limit_constituents(frame, cfg)
    frame = fetch_constituents(cfg)
    saved = frame.copy()
    saved["index_code"] = cfg.INDEX_CODE
    save_table(saved, path)
    return frame


def _pit_from_saved_weights(cfg: Config, calendar: pd.Series, codes: list[str]) -> pd.DataFrame | None:
    """读取 tushare 已经落地的月度成分，展开到交易日。文件不存在就保持快照股票池。"""
    path = cfg.DATA_DIR / "index_weight.parquet"
    if not path.exists():
        return None
    raw = load_table(path)
    pit = membership_from_snapshots(raw, pd.DatetimeIndex(normalize_timestamp(pd.Series(calendar))))
    pit = pit[pit["code"].isin(codes)].reset_index(drop=True)
    if pit.empty:
        logger.warning("index_weight.parquet 没有匹配到本次股票池，仍使用成分股快照。")
        return None
    logger.info("使用 tushare 月度成分展开的点-时股票池，行数 %s", len(pit))
    return pit


def _load_benchmark(path: Path) -> pd.DataFrame:
    frame = load_table(path)
    frame["date"] = normalize_timestamp(frame["date"])
    return frame.sort_values("date")


def _meta_payload(cfg: Config) -> dict:
    """结束日期不写进相等条件。END_DATE 留空时每天都会变，不能因此整天重下。"""
    pit = cfg.DATA_DIR / "index_members_pit.csv"
    industry = cfg.DATA_DIR / "industry.csv"
    return {
        "data_source": cfg.DATA_SOURCE,
        "adjust": cfg.ADJUST,
        "start_date": cfg.START_DATE,
        "index_code": cfg.INDEX_CODE,
        "benchmark_code": cfg.BENCHMARK_CODE,
        "max_stocks": cfg.MAX_STOCKS,
        "pit_mtime": pit.stat().st_mtime if pit.exists() else None,
        "industry_mtime": industry.stat().st_mtime if industry.exists() else None,
    }


def _cache_range_ok(bars: pd.DataFrame, cfg: Config) -> bool:
    start = pd.Timestamp(cfg.START_DATE)
    end = pd.Timestamp(cfg.end_date())
    dates = normalize_timestamp(bars["date"])
    return bool(dates.min() <= start and dates.max() >= end - pd.Timedelta(days=7))


def _meta_matches(path: Path, cfg: Config) -> bool:
    try:
        old = read_json(path)
    except Exception:
        return False
    return old == _meta_payload(cfg)


def _combined_cache_valid(cfg: Config) -> bool:
    paths = _dataset_paths(cfg)
    if not paths["meta"].exists() or not _meta_matches(paths["meta"], cfg):
        return False
    dates = pd.read_parquet(paths["bars"], columns=["date"])
    return _cache_range_ok(dates, cfg)


def _persist_market(data: MarketData, cfg: Config, demo: bool) -> None:
    root = cfg.data_dir(demo)
    root.mkdir(parents=True, exist_ok=True)
    save_table(data.bars, root / "daily_bars.parquet")
    save_table(data.benchmark, root / "benchmark.parquet")
    save_table(data.constituents.assign(index_code=cfg.INDEX_CODE), root / "constituents.parquet")
    if not demo:
        write_json(cfg.DATA_DIR / "dataset_meta.json", _meta_payload(cfg))


def _load_persisted(cfg: Config, demo: bool) -> MarketData:
    root = cfg.data_dir(demo)
    bars = load_table(root / "daily_bars.parquet")
    bars["date"] = normalize_timestamp(bars["date"])
    bars["code"] = bars["code"].map(normalize_code)
    benchmark = _load_benchmark(root / "benchmark.parquet")
    constituents = load_table(root / "constituents.parquet")
    constituents["code"] = constituents["code"].map(normalize_code)
    if "industry" in bars.columns:
        industry = bars.groupby("code")["industry"].first().dropna()
        industry = industry.astype(str)
    else:
        industry = pd.Series(dtype=object)
    name = "演示等权基准" if demo else cfg.BENCHMARK_NAME
    return MarketData(
        bars=bars,
        benchmark=benchmark,
        industry=industry,
        constituents=constituents,
        benchmark_name=name,
    )
