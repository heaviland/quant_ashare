# -*- coding: utf-8 -*-
"""
LightGBM / 随机森林的超参数搜索。

搜索发生在每一折的训练段内部：
训练段再切成“更早的拟合段”和“尾部验证段”，两段之间再空出一个标签窗口。
验证段的标签只用到训练段里的价格，碰不到外层测试段。
测试段不参与打分，也不参与挑选参数。

网格和遗传算法的每一组参数用 joblib 并行。
并行后端用线程，n_jobs=-1 占满 CPU。LightGBM 训练会放开 GIL，线程可以真正吃到多核。
每一棵树模型自己的 n_jobs 设为 1，避免和线程池抢同一批核心。
"""

from __future__ import annotations

import logging
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import Config
from quant.ml_model import make_model, mean_rank_ic

logger = logging.getLogger("quant.search")


def split_search_dates(
    train_dates: list[pd.Timestamp],
    date_pos: dict[pd.Timestamp, int],
    horizon: int,
    valid_days: int,
) -> tuple[list[pd.Timestamp], list[pd.Timestamp]] | None:
    """
    返回 (拟合日期, 验证日期)。
    拟合日期的最后一天，离验证段第一天，至少隔 horizon+1 个交易日。
    这样拟合标签读不到验证段的收盘价。
    """
    ordered = sorted(pd.Timestamp(day) for day in train_dates)
    if len(ordered) <= valid_days + horizon + 5:
        return None
    valid = ordered[-valid_days:]
    valid_start = valid[0]
    cutoff = date_pos[pd.Timestamp(valid_start)] - horizon - 1
    fitting = [day for day in ordered if date_pos[pd.Timestamp(day)] <= cutoff]
    if len(fitting) < 5:
        return None
    return fitting, valid


def _space(cfg: Config) -> dict[str, tuple]:
    if cfg.MODEL_TYPE == "lightgbm":
        return {
            "num_leaves": tuple(int(v) for v in cfg.GRID_NUM_LEAVES),
            "learning_rate": tuple(float(v) for v in cfg.GRID_LEARNING_RATE),
            "min_child_samples": tuple(int(v) for v in cfg.GRID_MIN_CHILD_SAMPLES),
            "max_depth": tuple(int(v) for v in cfg.GRID_MAX_DEPTH),
        }
    return {
        "max_depth": tuple(int(v) for v in cfg.GRID_MAX_DEPTH),
        "min_child_samples": tuple(int(v) for v in cfg.GRID_MIN_CHILD_SAMPLES),
    }


def _score_one(
    params: dict,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    valid_dates: np.ndarray,
    feature_names: list[str],
    label_name: str,
    cfg: Config,
) -> float:
    """在拟合段训练，在验证段算 Rank IC。验证段越靠后，分数只反映这段已知的未来标签。"""
    model = make_model(cfg, overrides=params, n_jobs=1)
    frame_x = pd.DataFrame(x_fit, columns=feature_names)
    model.fit(frame_x, y_fit)
    pred = model.predict(pd.DataFrame(x_valid, columns=feature_names))
    scored = pd.DataFrame({"date": valid_dates, "score": pred, label_name: y_valid})
    ic = mean_rank_ic(scored, "score", label_name)
    if not np.isfinite(ic):
        return -1e9
    return float(ic)


def _grid_points(space: dict[str, tuple]) -> list[dict]:
    keys = list(space)
    points = []
    for values in product(*(space[key] for key in keys)):
        points.append(dict(zip(keys, values)))
    return points


def _evaluate_genes(genes_list, decode, payload, cfg: Config) -> dict[tuple, float]:
    unique = list(dict.fromkeys(genes_list))
    scores = Parallel(n_jobs=cfg.N_JOBS, backend="threading")(
        delayed(_score_one)(decode(genes), *payload) for genes in unique
    )
    return dict(zip(unique, scores))


def _run_ga(space: dict[str, tuple], payload: tuple, cfg: Config, fold_id: int) -> tuple[dict, float]:
    keys = list(space)
    sizes = [len(space[key]) for key in keys]
    rng = np.random.default_rng(cfg.RANDOM_STATE + fold_id)

    def decode(genes: tuple[int, ...]) -> dict:
        return {key: space[key][int(gene)] for key, gene in zip(keys, genes)}

    population = [
        tuple(int(rng.integers(0, size)) for size in sizes)
        for _ in range(cfg.GA_POPULATION)
    ]
    best_genes = population[0]
    best_score = -1e9
    for generation in range(cfg.GA_GENERATIONS):
        scored = _evaluate_genes(population, decode, payload, cfg)
        ranking = sorted(population, key=lambda genes: scored[genes], reverse=True)
        if scored[ranking[0]] > best_score:
            best_genes = ranking[0]
            best_score = scored[ranking[0]]
        logger.info(
            "遗传算法第 %s 代，当前最好验证 Rank IC %.4f，参数 %s",
            generation + 1,
            best_score,
            decode(best_genes),
        )
        next_population = [best_genes]
        while len(next_population) < cfg.GA_POPULATION:
            fighters_a = [population[int(rng.integers(0, len(population)))] for _ in range(3)]
            fighters_b = [population[int(rng.integers(0, len(population)))] for _ in range(3)]
            parent_a = max(fighters_a, key=lambda genes: scored[genes])
            parent_b = max(fighters_b, key=lambda genes: scored[genes])
            child = tuple(parent_a[i] if rng.random() < 0.5 else parent_b[i] for i in range(len(keys)))
            child = tuple(
                int(rng.integers(0, sizes[i])) if rng.random() < cfg.GA_MUTATION_RATE else child[i]
                for i in range(len(keys))
            )
            next_population.append(child)
        population = next_population
    return decode(best_genes), float(best_score)


def _run_grid(space: dict[str, tuple], payload: tuple, cfg: Config) -> tuple[dict, float]:
    points = _grid_points(space)
    logger.info(
        "网格搜索 %s 组参数，n_jobs=%s，线程并行。单组模型线程数为 1。",
        len(points),
        cfg.N_JOBS,
    )
    scores = Parallel(n_jobs=cfg.N_JOBS, backend="threading")(
        delayed(_score_one)(params, *payload) for params in points
    )
    best_index = int(np.argmax(scores))
    return points[best_index], float(scores[best_index])


def search_params_for_fold(
    cfg: Config,
    x: np.ndarray,
    y: np.ndarray,
    dates: np.ndarray,
    train_dates: list[pd.Timestamp],
    date_pos: dict[pd.Timestamp, int],
    feature_names: list[str],
    label_name: str,
    fold_id: int,
) -> tuple[dict | None, float]:
    """
    返回这一折选中的参数和验证段 Rank IC。
    样本不够时返回 (None, nan)，调用方继续用 config.py 里的默认参数。
    """
    split = split_search_dates(train_dates, date_pos, cfg.LABEL_HORIZON, cfg.INNER_VALID_DAYS)
    if split is None:
        logger.info("第 %s 折训练段太短，跳过超参数搜索，使用默认参数", fold_id)
        return None, float("nan")
    fitting, valid = split
    fit_set = set(fitting)
    valid_set = set(valid)
    row_dates = pd.to_datetime(dates)
    fit_mask = np.array([pd.Timestamp(day) in fit_set for day in row_dates]) & np.isfinite(y)
    valid_mask = np.array([pd.Timestamp(day) in valid_set for day in row_dates]) & np.isfinite(y)
    if fit_mask.sum() < cfg.MIN_TRAIN_ROWS or valid_mask.sum() < 20:
        logger.info(
            "第 %s 折内部样本不足（拟合 %s 行，验证 %s 行），使用默认参数",
            fold_id,
            int(fit_mask.sum()),
            int(valid_mask.sum()),
        )
        return None, float("nan")
    payload = (
        np.asarray(x[fit_mask], dtype=float),
        np.asarray(y[fit_mask], dtype=float),
        np.asarray(x[valid_mask], dtype=float),
        np.asarray(y[valid_mask], dtype=float),
        row_dates[valid_mask].to_numpy(),
        feature_names,
        label_name,
        cfg,
    )
    space = _space(cfg)
    if cfg.SEARCH_METHOD == "ga":
        params, score = _run_ga(space, payload, cfg, fold_id)
    else:
        params, score = _run_grid(space, payload, cfg)
    logger.info("第 %s 折选中参数 %s，验证 Rank IC %.4f", fold_id, params, score)
    return params, score
