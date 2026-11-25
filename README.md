# A 股多因子选股与回测

纯 CPU 管线：拉取行情、计算量价因子、用 LightGBM 或随机森林预测未来 5 个交易日收益，再按分数每天买入前 10 名并重叠持有 5 天。不使用 PyTorch、TensorFlow 或 GPU。

## 环境

建议使用 Python 3.10、3.11、3.12 或 3.13。当前这台机器上的 Python 3.13 已经能安装 LightGBM。

在本目录执行：

```bat
py -3.13 -m pip install -r requirements.txt
```

如果 `py -3.13` 不可用，把命令里的解释器换成你本机已安装 LightGBM 的 Python。

## 启动

`run_pipeline.py` 把下载、因子、训练、回测、画图一次串起来。`main.py` 调用的是同一个函数。

先用合成数据跑通，这个命令不访问网络：

```bat
py -3.13 run_pipeline.py --demo
```

确认 `output/demo/` 里出现净值图、指标和调仓表之后，再跑真实数据。第一次建议先在 `config.py` 里把 `MAX_STOCKS` 设为 `30`，确认接口可用后再改回 `None` 拉取全部成分股。

```bat
py -3.13 run_pipeline.py
```

只改因子或模型、不重新下载时：

```bat
py -3.13 run_pipeline.py --skip-fetch
```

复权方式、日期区间或指数变了之后，强制重下：

```bat
py -3.13 run_pipeline.py --refresh
```

关闭 ATR 跟踪止损，只按持有天数卖出：

```bat
py -3.13 run_pipeline.py --no-atr
```

在每一折的训练段内部搜索超参数。网格搜索是默认方法，遗传算法加上 `--method ga`。搜索使用全部 CPU 核心，测试段不参与挑选参数。

```bat
py -3.13 run_pipeline.py --search
py -3.13 run_pipeline.py --search --method ga
```

网页里输入股票代码并点击回测：

```bat
py -3.13 -m streamlit run app.py
```

勾选“使用演示数据”时不访问网络。填写至少 8 只代码时，行情写到 `data/custom/` 和 `data/bars/`，不会覆盖 `data/daily_bars.parquet`。

每次命令行启动都会先跑一轮因果性自检。自检失败时不会继续下载或回测。网页上的按钮为了少等一轮，不再重复自检。

## 要改的参数

全部在 `config.py`。

| 项目 | 字段 |
| --- | --- |
| 数据源 | `DATA_SOURCE`：`akshare` 或 `tushare` |
| Tushare Token | `TUSHARE_TOKEN`，把 `YOUR_TUSHARE_TOKEN` 换成自己的 Token |
| 股票池 | `INDEX_CODE`：`000300` 沪深 300，`000905` 中证 500 |
| 区间 | `START_DATE`、`END_DATE`（留空表示运行当天） |
| 复权 | `ADJUST`：`hfq` / `qfq` / `none` |
| 持仓 | `TOP_N`、`HOLD_DAYS` |
| 成本 | `COMMISSION_RATE` 单边手续费，`SLIPPAGE_RATE` 单边滑点 |
| 模型 | `MODEL_TYPE`：`lightgbm` 或 `random_forest` |
| ATR 止损 | `ENABLE_ATR_STOP`、`ATR_WINDOW`、`ATR_STOP_MULT`、`ATR_TP_MULT` |
| 超参数搜索 | `ENABLE_PARAM_SEARCH`、`SEARCH_METHOD`（`grid` 或 `ga`）、`N_JOBS` |

使用 tushare 时再安装：

```bat
py -3.13 -m pip install tushare
```

`index_weight` 需要对应积分。拉不到时可以继续用 akshare，或自己放一份点-时成分文件。

## 输出

真实运行写到 `output/`，演示运行写到 `output/demo/`。

- `nav_curve.png`：策略净值、基准净值和回撤
- `daily_signals.csv`：每个信号日的前 10 名、分数、排名和分仓权重
- `metrics.csv`：年化收益、最大回撤、夏普、胜率
- `feature_importance.csv`：各折平均后的特征重要性
- `nav.csv`：每日净值
- `run.log`：运行日志

行情缓存写到 `data/daily_bars.parquet`，单只股票的原始文件在 `data/bars/`。因子写到 `data/factors.parquet`。

## 模块

| 文件 | 作用 |
| --- | --- |
| `quant/data_pipeline.py` | 下载、复权、停牌标记、向前填充、落地 |
| `quant/factor_engine.py` | 动量、反转、换手、布林带偏离、波动、成交额比，以及 MAD、行业中性、Z-Score |
| `quant/ml_model.py` | 未来 5 日收益标签、净化后的时间序列交叉验证、样本外打分 |
| `quant/backtest.py` | 重叠持有、ATR 跟踪止损和绩效 |
| `quant/param_search.py` | 训练段内部的网格搜索或遗传算法 |
| `quant/visualization.py` | 净值图和信号表 |
| `quant/checks.py` | 防未来函数自检 |
| `run_pipeline.py` | 五步一次跑完 |
| `app.py` | Streamlit 网页 |

单独调试时，在本目录下执行 Python，并先把本目录放进 `sys.path`（直接运行 `main.py` 时会自动处理）：

```python
from config import CFG
from quant.data_pipeline import load_market_data
from quant.factor_engine import build_factor_panel

market = load_market_data(CFG, demo=True, refresh=False, skip_fetch=False)
factors = build_factor_panel(market.bars, CFG)
```

## 数据怎么避免用到未来

- 因子只用 `shift(正数)` 和右端点在今天的滚动窗口。
- 价格和复权因子只向前填充。停牌日保留“不可交易”，填充出来的价格不能开新仓。
- 未来 5 日收益只在 `quant/ml_model.py` 里作为标签。特征列来自 `config.feature_cols()`，里面没有标签。
- 交叉验证按交易日切分。测试日之前还会再空出 5 个交易日，因为再近的训练标签会用到测试段里的收盘价。
- 回测只用各折测试集上的预测。信号在收盘形成，从下一个交易日的收益开始计盈亏。
- 截面去极值、行业回归和 Z-Score 都按当天分组。

行业中性化有接口，但默认不下载行业。把 `data/industry.csv` 放成两列 `code, industry`，或把 `FETCH_INDUSTRY` 设为 `True`。没有行业时，因子仍然会去极值并做 Z-Score。

点-时成分用 `data/index_members_pit.csv`，两列 `date, code`。没有这个文件时，股票池是运行当天的指数成分快照，历史回测含有幸存者偏差。tushare 的 `index_weight` 会自动展开成月度精度的成分。

## 回测口径

每个交易日用样本外分数选出最多 10 只可交易股票，分配总资金的 1/5，这 10 只内部等权。同时保留最近 5 笔，所以一只连续 5 天都入选的股票权重合计为 10%。

默认打开 ATR 跟踪止损。ATR 只用今天及更早的高低价和昨天的收盘价。止损价和止盈价在当天收盘之后才更新，下一根 K 线才用来判断是否卖出。同一根 K 线同时碰到止损和止盈时，按止损价成交。止损造成的卖出成本，记在下一交易日权重下降的时候。

单边成本是手续费 0.002 加滑点 0.001。权重变化的绝对值同时覆盖买入和卖出，两边都会收费。基准是指数本身的买入持有，不扣费。

年化按 252 个交易日。最大回撤是负数。夏普使用 `config.py` 里的无风险利率，默认是 0。日胜率是扣费后日收益为正的比例；调仓胜率是单笔持有满 5 天后毛收益为正的比例。

这是研究回测，不是投资建议。停牌期间无法成交的约束做了简化：新开仓会避开停牌股，持有期内停牌按价格不变计收益。
