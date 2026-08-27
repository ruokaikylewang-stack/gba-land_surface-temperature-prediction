# 大湾区地表温度预测（Greater Bay Area Land Surface Temperature Prediction）

预测/建模中国粤港澳大湾区的地表温度（LST），基于遥感栅格数据（LST、DEM、土地利用）与机器学习/深度学习模型。

## 目录结构

```
data/
  raw/          原始数据：逐月 LST（2000-2024）、DEM、土地利用/土地覆盖
  interim/      中间产物：裁剪后的 DEM/LST、坡度、坡向、地形起伏度、汇流累积、湿度指数、陆地掩膜等
  processed/    建模就绪数据：标准化特征、滑动窗口数据集、时间/经纬度序列等
notebooks/_archive/   仅供参考的原始 notebook（如在线训练用的 Colab 版全特征融合网络），非本项目 pipeline 的一部分
docs/           数据报告、土地利用统计报告、PRD、融合模型草案（.md 为可编辑版本，原始 .docx/.pdf 保留供留档）
outputs/
  figures/      可视化图表（含各模型的预测/误差图，见 outputs/figures/<run_name>/）
  tables/       统计表，包含跨模型对比表 outputs/tables/model_comparison.csv
configs/
  data.yaml         数据路径与 train/val/test 划分边界（唯一数据源）
  models/*.yaml     每个模型一份配置（超参数、训练设置）
src/gba_lst/
  features/         数据处理/特征工程流水线：原始栅格 -> feature_list.npy（见下方“数据处理流水线”）
  data/ models/ training/ evaluation/   可复用建模代码：数据管道、模型、训练循环、评估
scripts/
  features/*.py     数据处理流水线，按 01_.. 10_ 顺序运行（见下方）
  train.py          python scripts/train.py --config configs/models/xxx.yaml
  evaluate.py        python scripts/evaluate.py --run-dir models/xxx
  show_results.py    python scripts/show_results.py --run-dir models/xxx
  detect_anomalies.py  python scripts/detect_anomalies.py --run-dir models/xxx（热异常检测，见下方）
models/         训练产物：每个 run 一个子目录（best_model.pt/model.joblib + config_used.yaml + metrics.json）
tests/          针对数据管道/划分逻辑/评估指标的单元测试（合成数据，秒级运行）
```

`data/` 下的原始/中间/处理数据体积很大（未纳入版本控制，见 `.gitignore`），需要单独获取或重新生成。

## 数据处理流水线（src/gba_lst/features + scripts/features）

这部分原先是 `notebooks/数据处理&特征提取/` 下 16 个各自维护一份重复逻辑（4 份 `nn_fill` 拷贝、两套互相矛盾的特征通道定义等）、且相互依赖关系只靠文件名隐式约定的 notebook；现已重写为 `src/gba_lst/features/` 下的模块 + `scripts/features/` 下的薄封装脚本，依赖关系就是脚本编号顺序本身。原 notebook 已删除（git 历史中可找回）。

按顺序运行：

```bash
python scripts/features/01_crop_lst.py           # 裁剪 LST 到大湾区范围
python scripts/features/02_build_landmask.py      # 由裁剪后的 LST 生成陆地掩膜
python scripts/features/03_crop_lucc_dem.py       # 裁剪+重投影土地利用/DEM 到 LST 网格
python scripts/features/04_terrain.py             # 坡度/坡向/地形起伏度（需要 GDAL）
python scripts/features/05_twi.py                 # 地形湿度指数（需要 GDAL + whitebox）
python scripts/features/06_latlon.py              # 逐像元经纬度栅格
python scripts/features/07_lst_gapfill.py         # LST 缺失值处理（三档：邻近插值/时空插值/生长率外推）
python scripts/features/08_climatology.py         # 逐年/逐季节 LST 均值、标准差、变化率
python scripts/features/09_build_dataset.py       # 组装 feature_list.npy / lst_list.npy / time_list.npy（最耗时的一步）
python scripts/features/10_standardize.py         # 生成 normalized_feature_list.npy
python scripts/features/11_feature_analysis.py    # 可选：相关性/互信息探索性分析，不产出流水线所需文件
```

移植过程中修复的问题（原 notebook 中的真实 bug，而非单纯的代码搬迁）：

- **`更正后同月均值，变化率等.ipynb` 的“多年同月均值”存在标签泄漏**：其 `prev_files` 把目标年月自身也纳入了“历史同月均值”特征的平均——这个特征是要拿来预测该月 LST 的输入，却部分由该月自己的真实值构成（早期年份权重可达 1/4）。已修复为只使用目标年份之前的年份（`src/gba_lst/features/climatology.py`），逐年变化率/季节变化率本身在原 notebook 中已经是正确的“只用更早年份”写法，未受影响。
- **`LST缺失率报告&弱保留处理.ipynb` 的“回溯一年填补”只能回溯 1 年**：当连续两年同月都严重缺失时（2014-05、2015-05）只能靠手写的一次性特例（回溯 2013 年、生长率乘 2）绕过；已泛化为可回溯任意年数的通用逻辑（`src/gba_lst/features/lst_gapfill.py::fill_severe_missing`）。
- **`DEM特征提取：湿度指数.ipynb` 路径不一致**：TWI 计算结果写入 `data/processed/湿度指数.tif`，随后又从 `data/processed/DEM特征/湿度指数.tif`（不同路径）读回做邻近填补，实际未生效；现在统一写入同一路径。
- **`DEM特征提取：坡度&坡向&地形起伏度.ipynb` 存在执行顺序依赖**：`nn_fill` 在定义它的 cell 之前被调用，只有在 Jupyter 保留了此前某次乱序执行的状态时才能跑通；现在是普通的模块导入顺序。
- 4 份几乎相同的 `nn_fill()` 拷贝合并为 `src/gba_lst/features/nn_fill.py` 一份。
- `notebooks/数据处理&特征提取/特征分析.ipynb` 定义的特征通道（25 通道，无坡向 sin/cos 拆分、土地类型非 one-hot）与实际写入 `feature_list.npy` 的通道（30 通道，验证过与线上数组 shape 完全一致）是两套不同、互相矛盾的 schema——前者是特征选择改动前的探索版本，已过时。`scripts/features/11_feature_analysis.py` 现在采样的是真实的 30 通道 schema。

原 `滑动窗口.ipynb` / `构建数据集.ipynb` 里把窗口化样本预先切片存盘（`data/processed/window/*.pkl`）的做法已被 `src/gba_lst/data/windowing.py` 在训练时于内存中现算窗口取代，未移植；`data/processed/window/` 是遗留产物，可以删除。

## 建模流水线（src/gba_lst + configs + scripts）

所有模型 -- 经典机器学习（线性回归/随机森林/XGBoost）、逐像元序列模型（LSTM/GRU，LST-only 与全特征两版）、
全网格模型（ConvLSTM、融合网络 ST_AFN）-- 现在共用同一套数据管道、
同一个 train/val/test 划分、同一套评估指标，而不是每个 notebook 各自维护一份重复代码。

### 训练/验证/测试划分

12 个月滑动窗口，276 个月（2002-01 至 2024-12）共 264 个窗口样本，按时间顺序切分（见 `src/gba_lst/data/splits.py`）：

| 划分 | 窗口样本 | 目标月份 |
|---|---|---|
| train | [0, 192) | 2003-01 – 2018-12 |
| val（仅用于早停/学习率调度/checkpoint 选择） | [192, 216) | 2019-01 – 2020-12 |
| test（只在最终评估时使用一次） | [216, 264) | 2021-01 – 2024-12 |

所有模型 -- 无论是否需要窗口化 -- 都在同一组目标月份上评估，因此 `outputs/tables/model_comparison.csv` 里的横向对比是有效的。

### 运行

```bash
pip install -e .            # 或 pip install -r requirements.txt

# 训练单个模型
python scripts/train.py --config configs/models/random_forest.yaml
python scripts/train.py --config configs/models/fusion_st_afn.yaml

# 快速冒烟测试（1 个 epoch / 几棵树，只验证管道跑通，不用于报告结果）
python scripts/train.py --config configs/models/lstm.yaml --smoke

# 从已保存的 checkpoint 重新评估 + 出图
python scripts/evaluate.py --run-dir models/fusion_st_afn

# 查看某次训练的指标 + 图表路径
python scripts/show_results.py --run-dir models/fusion_st_afn

# 单元测试（不依赖真实数据，秒级）
pytest tests/
```

每次训练会在 `models/<config-stem>/` 下写入 `best_model.pt`（或 `model.joblib`）、`last_model.pt`（deep-learning 模型）、
`config_used.yaml`（实际使用的配置，便于复现）、`metrics.json`（test 集指标 + persistence/climatology 基线对比），
并把一行结果 upsert 进 `outputs/tables/model_comparison.csv`。

## 热异常检测（scripts/detect_anomalies.py）

实现 PRD `docs/算法需求文档(PRD).md` §4.4.1（检测算法）+ §4.4.2（时空分布特征分析）；§4.4.3（成因分析）/ §4.4.4（典型案例分析）尚未实现。

```bash
python scripts/detect_anomalies.py --run-dir models/linear_regression
python scripts/detect_anomalies.py --run-dir models/fusion_st_afn_full_v2_mitrimmed
python scripts/detect_anomalies.py --run-dir models/linear_regression --n-sigma 2   # 更宽松的阈值，探索性用
```

只接了 `sklearn` 和 `torch_grid` 两种模型（当前唯一用到的两个模型分别是这两种），`torch_pixel` 未实现，传入会直接报 `NotImplementedError`。

逻辑：在 test 集（2021-01–2024-12，48 个连续月）上重建预测网格，计算残差（实际 LST − 预测 LST，注意与 `metrics.json` 里 `bias` 字段符号相反——那里是 预测−实际），用一个**全局**阈值（`mean + n_sigma * std`，跨所有陆地像元、所有 test 月份合并计算，而不是逐像元各自的阈值；`n_sigma` 默认 3，对应 PRD 的"3σ 原则"）判定异常，再筛出连续 ≥3 个月都异常的像元作为"持续异常"（"tracked"，区别于逐月独立判定的"raw"）。产出：

```
outputs/anomaly/<run_name>/residual.tif                    （48 波段，float32，与阈值无关，只算一次并缓存复用）
outputs/anomaly/<run_name>/anomaly_raw_<n>sigma.tif         （48 波段，uint8 0/1）
outputs/anomaly/<run_name>/anomaly_tracked_<n>sigma.tif     （48 波段，uint8 0/1）
outputs/tables/anomaly_{monthly,by_year,by_season}_<run_name>_<n>sigma.csv   （含逐月/年/季节的 Moran's I 空间自相关指数）
outputs/figures/<run_name>/anomaly_trend_{raw,tracked}_<n>sigma.png          （raw 和 tracked 数量级差 2-3 个数量级，分开两张图，不共用 y 轴）
outputs/figures/<run_name>/anomaly_frequency_map_<n>sigma.png
```

已知的坑，用之前建议先看一遍：

- **torch_grid 模型的"持续异常"像元里，落在模型输入裁剪网格边缘的会被单独标红**（`anomaly_frequency_map` 图例："on model input crop edge -- likely CNN padding artifact"）——CNN 在网格边界外是零填充，预测常年在边缘失真，一个刚好卡在 `windowing.landmask_bbox` 边界上的"持续异常"更可能是这个人为效应而不是真实信号（`fusion_st_afn_full_v2_mitrimmed` 的实测：8 个持续异常像元里 3 个、且是频次最高的那个，正好卡在裁剪网格第 0 行）。这个标注只对 `torch_grid` 生效（`flag_crop_edge` 参数），sklearn/torch_pixel 没有裁剪网格、没有卷积，不存在这个机制，不会被误标。
- **全局阈值是刻意选择，不是唯一合理解读**：PRD 原文"阈值=残差均值+3×残差标准差"没写清楚是全局还是逐像元。用全局阈值的副作用是，某个地物类型如果存在系统性偏差（比如某模型对建成区常年预测偏低），会在异常统计里显得"异常率更高"，但那其实是偏差不是波动——这是留给后续成因分析（PRD §4.4.3）的一个真实混淆因素，不是本模块的 bug。
- **本机跑 `fusion_st_afn_full_v2_mitrimmed`（19 通道全特征网格模型）时观察到这个 Python 进程有一个约 9.6GB 的硬性内存上限**，明显低于系统报告的"可用内存"（本机 33GB，当时可用 17GB）——原因未知（该环境某种进程级限制），`full_feature_grid_predict` 因此改成一次只构建一小批（默认 8 个）test 样本的输入张量、算完立刻显式 `del` + `gc.collect()`，而不是像 `scripts/train.py` 的对应逻辑那样一次性把整个 test 集（约 5.3GB）搬进内存。如果在别的机器上跑遇到类似 `MemoryError`，先怀疑这个上限而不是真的没内存。

## 已知设计取舍 / 后续可做

- ConvLSTM/融合网络的输入网格裁剪到陆地掩膜外扩 5 像素的最小外接矩形（`landmask_bbox`），而不是整幅 334x445 网格。
- `ST_AFN`（融合网络）解码器末端是 Sigmoid，因此该模型的目标值使用 min-max 缩放到 [0,1]；其余模型输出无界，使用 z-score 标准化。缩放统计量都只在 train 集上拟合。
- 全特征逐像元模型（LSTM/GRU full-feature）训练集展平后约 27GB，放不进内存，因此按陆地像元分块（`pixel_chunk_size`）流式构建，而不是像旧 notebook 那样随机丢弃 90-95% 的像元来凑内存。
- `notebooks/机器学习/` 下原有 12 个 notebook 已删除：其中 10 个是完全相同的模板（train -> evaluate -> 展示结果，仅 config 路径不同），价值不超过 README「运行」一节里那三行命令 + `scripts/show_results.py`；另外 2 个（`Untitled.ipynb`、`融合网络全特征.ipynb`）是纯 Markdown 设计笔记，内容已合并到本节。
- **`fusion_st_afn_full`（`configs/models/fusion_st_afn_full.yaml`）**：多通道输入版融合网络，之前是未实现的 stretch goal，现已接入。复用同一个 `ST_AFN`（`in_channels=22`，无需新模型代码），输入是 22 个工程特征通道（时间/空间/地形/土地利用 + 逐年/季节气候学特征，见 `scripts/train.py::FUSION_FULL_FEATURE_CHANNELS`）加上每个时间步自身的原始 LST。数据构建见 `src/gba_lst/data/datasets.py::full_feature_grid_arrays`，`train_torch_grid` 现在按 `feature_mode` 分支处理单通道/多通道网格。**训练集数组约 26GB**（22 通道 × grid_arrays 单通道版本的 22 倍），本机内存放不下，需要在算力更大的环境上训练；`--smoke` 模式下会自动把 train/val/test 缩到几个样本，方便先在本机验证管道跑通再上云跑正式训练。
