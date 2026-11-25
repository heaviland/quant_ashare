# -*- coding: utf-8 -*-
"""
模块 3：截面收益率模型。

特征来自因子模块，全部由当天及更早的行情算出。
标签是未来 LABEL_HORIZON 个交易日的收益率，全项目只有这里会对价格做负向 shift。
标签只作为 y。训练矩阵的列来自 config.feature_cols()，其中没有标签。

验证按交易日切分，测试日全部晚于训练日。
此外还会丢掉训练段末尾的一个标签窗口：这些样本的 y 要用到测试段里的收盘价。
回测使用的分数是各折测试集上的预测，不使用模型在训练集上的拟合值。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config import Config
from quant.common import save_table

logger = logging.getLogger("quant.model")


@dataclass
class FoldInfo:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_rows: int
    test_rows: int
    best_params: dict | None = None
    valid_rank_ic: float = float("nan")


@dataclass
class ModelResult:
    scores: pd.DataFrame
    importance: pd.DataFrame
    oof: pd.DataFrame
    folds: list[FoldInfo]
    rank_ic: float
    best_params: pd.DataFrame | None = None


def purge_train_positions(train_pos: np.ndarray, test_start: int, horizon: int) -> np.ndarray:
    """
    train_pos: 训练交易日在日期序列中的位置，从 0 开始。
    test_start: 测试段第一个交易日的位置。
    horizon: 标签向前看的交易日数。

    位置 p 的标签使用 p+horizon 的收盘价。
    p + horizon >= test_start 时，这枚标签已经读到测试段中的价格。
    保留的位置满足 p <= test_start - horizon - 1。

    例子：测试从位置 100 开始，horizon=5。
    位置 95 的标签要用到位置 100 的收盘价，必须丢掉。
    位置 94 的标签只用到位置 99，仍然属于训练段，可以保留。
    """
    if horizon < 1:
        raise ValueError("标签窗口必须 >= 1")
    cutoff = test_start - horizon - 1
    return np.asarray(train_pos)[np.asarray(train_pos) <= cutoff]


def make_label_frame(bars: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    ====================================================================
    全项目唯一读取未来价格的地方。

        label_t = close[t + LABEL_HORIZON] / close[t] - 1

    shift(-LABEL_HORIZON) 取的是后面第 N 个交易日的收盘价。
    返回值只能当作监督学习的 y，不能并进特征，也不能参与当天的打分排序。

    这里的位移在“每个股票一行不缺的交易日历”上计算。
    因此向后 5 行就是向后 5 个交易日，和回测里持有 5 个交易日是同一段收益。
    样本最后 horizon 天没有完整的未来收盘价，标签为空。
    这些行不参加训练；特征如果已经齐了，仍然可以输出预测分数。
    ====================================================================
    """
    df = bars.sort_values(["code", "date"]).reset_index(drop=True)
    delta = df.groupby("code", sort=False)["date"].diff()
    if (delta.dropna() <= pd.Timedelta(0)).any():
        raise RuntimeError("标签计算前发现重复或倒序日期，未来位移会错位。")
    counts = df.groupby("code", sort=False)["date"].nunique()
    if not (counts == df["date"].nunique()).all():
        raise RuntimeError("标签面板不是平衡日历，按行 shift 不等于按交易日 shift。")

    future_close = df.groupby("code", sort=False)["close"].shift(-cfg.LABEL_HORIZON)
    label = future_close / df["close"] - 1.0
    out = df[["date", "code"]].copy()
    out[cfg.label_col()] = label.to_numpy()
    out[cfg.label_col()] = out[cfg.label_col()].replace([np.inf, -np.inf], np.nan)
    return out


def cross_section_median_fill(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    用当天其他股票的中位数填补个别因子的空缺。
    中位数按日期分组，不使用前后交易日，也不使用全样本的均值。
    这种填补可以在切分训练/测试之前做。
    如果改成“用训练集拟合一个全局均值，再填到测试集”，就必须挪到每一折内部。
    """
    out = df.copy()
    for col in cols:
        median = out.groupby("date", sort=False)[col].transform("median")
        out[col] = out[col].fillna(median)
    return out


def make_model(cfg: Config, overrides: dict | None = None, n_jobs: int | None = None):
    """
    只创建 CPU 模型。LightGBM 显式指定 device_type='cpu'。
    overrides 用来放搜索得到的一组参数。n_jobs 单独传入时，覆盖 config 里的核心数。
    并行搜索时每一组模型用 1 个线程，最终那一次拟合再用全部核心。
    """
    chosen = dict(overrides or {})
    jobs = cfg.N_JOBS if n_jobs is None else n_jobs
    if cfg.MODEL_TYPE == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError(
                "没有安装 LightGBM。请执行 py -3.13 -m pip install lightgbm，"
                "或在 config.py 里把 MODEL_TYPE 改成 random_forest。"
            ) from exc
        return LGBMRegressor(
            objective="regression",
            n_estimators=int(chosen.get("n_estimators", cfg.N_ESTIMATORS)),
            learning_rate=float(chosen.get("learning_rate", cfg.LEARNING_RATE)),
            num_leaves=int(chosen.get("num_leaves", cfg.NUM_LEAVES)),
            max_depth=int(chosen.get("max_depth", cfg.MAX_DEPTH)),
            min_child_samples=int(chosen.get("min_child_samples", cfg.MIN_CHILD_SAMPLES)),
            subsample=cfg.SUBSAMPLE,
            # subsample 只有在 subsample_freq>0 时才会按树抽样。
            subsample_freq=1,
            colsample_bytree=cfg.COLSAMPLE_BYTREE,
            reg_lambda=cfg.REG_LAMBDA,
            random_state=cfg.RANDOM_STATE,
            n_jobs=jobs,
            importance_type="gain",
            verbosity=-1,
            device_type="cpu",
        )
    if cfg.MODEL_TYPE == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=int(chosen.get("n_estimators", cfg.N_ESTIMATORS)),
            max_depth=int(chosen.get("max_depth", cfg.MAX_DEPTH)),
            min_samples_leaf=int(chosen.get("min_child_samples", cfg.MIN_CHILD_SAMPLES)),
            max_features="sqrt",
            n_jobs=jobs,
            random_state=cfg.RANDOM_STATE,
        )
    raise ValueError(f"未知模型: {cfg.MODEL_TYPE}")


def _importance(model, columns: list[str]) -> np.ndarray:
    values = getattr(model, "feature_importances_", None)
    if values is None:
        raise RuntimeError("模型没有 feature_importances_")
    array = np.asarray(values, dtype=float)
    if len(array) != len(columns):
        raise RuntimeError("特征重要性长度和特征列不一致")
    return array


def mean_rank_ic(oof: pd.DataFrame, score_col: str, label_col: str) -> float:
    """
    每个交易日计算预测分数和标签的 Spearman 相关，再对交易日取平均。
    这是样本外评估。标签在这里只用来打分，不会写回特征。
    """
    usable = oof.dropna(subset=[score_col, label_col])
    daily: list[float] = []
    for _, group in usable.groupby("date", sort=False):
        if len(group) < 5 or group[score_col].nunique() < 2 or group[label_col].nunique() < 2:
            continue
        ic = group[score_col].corr(group[label_col], method="spearman")
        if pd.notna(ic):
            daily.append(float(ic))
    if not daily:
        return float("nan")
    return float(np.mean(daily))


def train_and_score(bars: pd.DataFrame, factors: pd.DataFrame, cfg: Config, output_dir) -> ModelResult:
    feature_cols = list(cfg.feature_cols())
    label_col = cfg.label_col()
    if label_col in feature_cols or any(name.startswith("label_") for name in feature_cols):
        raise RuntimeError("特征列表里出现了标签列，已中止。")
    missing = [col for col in feature_cols if col not in factors.columns]
    if missing:
        raise RuntimeError(f"因子表缺少列: {missing}")

    labels = make_label_frame(bars, cfg)
    data = factors.merge(labels, on=["date", "code"], how="left", validate="one_to_one")
    data = data[data["tradable"].astype(bool) & data["in_universe"].astype(bool)].copy()
    data = data.sort_values(["date", "code"]).reset_index(drop=True)
    # 先限制在可交易股票池里，再按当天截面填补。停牌股不会被填出一个分数。
    data = cross_section_median_fill(data, feature_cols)
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=feature_cols).reset_index(drop=True)
    if data.empty:
        raise RuntimeError("填补之后没有完整特征行，请检查窗口是否比样本更长。")

    calendar = list(pd.DatetimeIndex(sorted(bars["date"].unique())))
    calendar_pos = {day: i for i, day in enumerate(calendar)}
    model_dates = list(pd.DatetimeIndex(sorted(data["date"].unique())))
    positions = [calendar_pos[day] for day in model_dates]
    expected = list(range(positions[0], positions[0] + len(positions)))
    if positions != expected:
        raise RuntimeError("建模日期中间有空洞。时间序列切分会把空洞两侧当成相邻交易日。")

    unique_dates = np.array(model_dates, dtype="datetime64[ns]")
    date_pos = {pd.Timestamp(day): i for i, day in enumerate(model_dates)}
    splitter = TimeSeriesSplit(n_splits=cfg.N_SPLITS)
    oof = np.full(len(data), np.nan)
    importances: list[np.ndarray] = []
    folds: list[FoldInfo] = []

    logger.info(
        "开始时间序列交叉验证：日期 %s ~ %s，特征 %s，标签 %s，模型 %s",
        model_dates[0].date(),
        model_dates[-1].date(),
        feature_cols,
        label_col,
        cfg.MODEL_TYPE,
    )

    for fold_id, (train_pos, test_pos) in enumerate(splitter.split(unique_dates), start=1):
        test_start_pos = int(test_pos[0])
        purged = purge_train_positions(train_pos, test_start_pos, cfg.LABEL_HORIZON)
        removed = len(train_pos) - len(purged)
        if len(purged) == 0:
            logger.warning("第 %s 折净化后没有训练日期，已跳过", fold_id)
            continue
        train_dates = set(pd.Timestamp(day) for day in unique_dates[purged])
        test_dates = set(pd.Timestamp(day) for day in unique_dates[test_pos])
        overlap = train_dates & test_dates
        if overlap:
            raise RuntimeError("训练集和测试集出现了同一天，已中止。")

        train_end = max(train_dates)
        test_start = min(test_dates)
        if date_pos[train_end] + cfg.LABEL_HORIZON >= date_pos[test_start]:
            raise RuntimeError(
                f"第 {fold_id} 折的训练标签窗口碰到了测试段："
                f"训练结束于 {train_end.date()}，测试开始于 {test_start.date()}。"
            )

        train_mask = data["date"].isin(train_dates) & data[label_col].notna()
        test_mask = data["date"].isin(test_dates)
        train_rows = int(train_mask.sum())
        test_rows = int(test_mask.sum())
        if train_rows < cfg.MIN_TRAIN_ROWS or test_rows == 0:
            logger.warning(
                "第 %s 折样本不足，训练 %s 行，测试 %s 行，已跳过",
                fold_id,
                train_rows,
                test_rows,
            )
            continue

        chosen_params = None
        valid_ic = float("nan")
        if cfg.ENABLE_PARAM_SEARCH:
            # 放在函数内部导入，避免和 param_search 互相在模块加载时引用。
            from quant.param_search import search_params_for_fold

            chosen_params, valid_ic = search_params_for_fold(
                cfg,
                data[feature_cols].to_numpy(dtype=float),
                data[label_col].to_numpy(dtype=float),
                data["date"].to_numpy(),
                sorted(train_dates),
                date_pos,
                feature_cols,
                label_col,
                fold_id,
            )
        # 选中的参数在全部净化后的训练日上重训，再预测测试段。测试段没有参加挑选。
        model = make_model(cfg, overrides=chosen_params, n_jobs=cfg.N_JOBS)
        model.fit(data.loc[train_mask, feature_cols], data.loc[train_mask, label_col])
        pred = model.predict(data.loc[test_mask, feature_cols])
        oof[test_mask.to_numpy()] = pred
        importances.append(_importance(model, feature_cols))
        info = FoldInfo(
            fold=fold_id,
            train_start=min(train_dates),
            train_end=train_end,
            test_start=test_start,
            test_end=max(test_dates),
            train_rows=train_rows,
            test_rows=test_rows,
            best_params=chosen_params,
            valid_rank_ic=valid_ic,
        )
        folds.append(info)
        logger.info(
            "第 %s 折：训练 %s ~ %s（%s 行，净化去掉 %s 个交易日），测试 %s ~ %s（%s 行）",
            fold_id,
            info.train_start.date(),
            info.train_end.date(),
            train_rows,
            removed,
            info.test_start.date(),
            info.test_end.date(),
            test_rows,
        )

    if not folds:
        raise RuntimeError(
            "每一折都被跳过了。可以把 config.py 里的 N_SPLITS 调小，"
            "或把 MIN_TRAIN_ROWS 调低，或加长 START_DATE。"
        )

    data["score"] = oof
    oof_frame = data.loc[np.isfinite(oof), ["date", "code", "score", label_col]].copy()
    oof_frame = oof_frame.sort_values(["date", "code"]).reset_index(drop=True)
    if oof_frame.empty:
        raise RuntimeError("样本外预测为空")
    if oof_frame.duplicated(["date", "code"]).any():
        raise RuntimeError("同一次预测里出现了重复的日期和代码")

    scores = oof_frame.pivot(index="date", columns="code", values="score").sort_index()
    importance = _average_importance(importances, feature_cols, cfg.MODEL_TYPE)
    rank_ic = mean_rank_ic(oof_frame, "score", label_col)
    logger.info("样本外平均 Rank IC: %.4f，预测覆盖 %s 个交易日", rank_ic, scores.shape[0])
    best_frame = _params_frame(folds)

    output_dir.mkdir(parents=True, exist_ok=True)
    importance_path = output_dir / "feature_importance.csv"
    importance.to_csv(importance_path, index=False, encoding="utf-8-sig")
    save_table(oof_frame, output_dir / "oof_scores.parquet")
    if best_frame is not None:
        best_path = output_dir / "best_params.csv"
        best_frame.to_csv(best_path, index=False, encoding="utf-8-sig")
        logger.info("各折选中的超参数已写入 %s", best_path)
    logger.info("特征重要性已写入 %s", importance_path)
    return ModelResult(
        scores=scores,
        importance=importance,
        oof=oof_frame,
        folds=folds,
        rank_ic=rank_ic,
        best_params=best_frame,
    )


def _params_frame(folds: list[FoldInfo]) -> pd.DataFrame | None:
    rows = []
    for fold in folds:
        if not fold.best_params:
            continue
        row = {"折": fold.fold, "验证RankIC": fold.valid_rank_ic}
        row.update(fold.best_params)
        rows.append(row)
    if not rows:
        return None
    return pd.DataFrame(rows)


def describe_search(result: ModelResult) -> str:
    """给回测指标和日志用的一句话。没有搜索时说明用的是配置里的默认参数。"""
    if result.best_params is None or result.best_params.empty:
        return "默认参数"
    return "已搜索，详见 best_params.csv"


def _average_importance(importances: list[np.ndarray], columns: list[str], model_type: str) -> pd.DataFrame:
    matrix = np.vstack(importances)
    mean = matrix.mean(axis=0)
    share = mean / mean.sum() if mean.sum() > 0 else np.zeros_like(mean)
    frame = pd.DataFrame(
        {
            "特征": columns,
            "平均重要性": mean,
            "占比": share,
            "折间标准差": matrix.std(axis=0, ddof=0),
            "口径": "gain" if model_type == "lightgbm" else "impurity",
        }
    )
    for i in range(matrix.shape[0]):
        frame[f"第{i + 1}折"] = matrix[i]
    return frame.sort_values("平均重要性", ascending=False).reset_index(drop=True)
