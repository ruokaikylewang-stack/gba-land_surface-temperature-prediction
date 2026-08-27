# 大湾区地表温度预测（Greater Bay Area Land Surface Temperature Prediction）

预测/建模中国粤港澳大湾区的地表温度（LST），基于遥感栅格数据（LST、DEM、土地利用）与机器学习/深度学习模型。

## 目录结构

```
data/
  raw/          原始数据：逐月 LST（2000-2024）、DEM、土地利用/土地覆盖
  interim/      中间产物：裁剪后的 DEM/LST、坡度、坡向、地形起伏度、汇流累积、湿度指数、陆地掩膜等
  processed/    建模就绪数据：标准化特征、滑动窗口数据集、时间/经纬度序列等
notebooks/_archive/   仅供参考的原始 notebook，非本项目 pipeline 的一部分
docs/           数据报告、土地利用统计报告、PRD、融合模型草案、模型评估/训练报告
outputs/
  figures/      可视化图表，见 outputs/figures/<run_name>/
  tables/       统计表，包含跨模型对比表 outputs/tables/model_comparison.csv
  anomaly/      热异常检测的 GeoTIFF 结果，见 outputs/anomaly/<run_name>/
configs/
  data.yaml         数据路径与 train/val/test 划分边界
  models/*.yaml     每个模型一份配置（超参数、训练设置）
src/gba_lst/
  features/         数据处理/特征工程流水线
  data/ models/ training/ evaluation/   数据管道、模型、训练循环、评估
scripts/
  features/*.py       数据处理流水线，按 01_.. 11_ 顺序运行
  train.py             python scripts/train.py --config configs/models/xxx.yaml
  evaluate.py           python scripts/evaluate.py --run-dir models/xxx
  show_results.py       python scripts/show_results.py --run-dir models/xxx
  detect_anomalies.py   python scripts/detect_anomalies.py --run-dir models/xxx
models/         训练产物：每个 run 一个子目录（best_model.pt/model.joblib + config_used.yaml + metrics.json）
tests/          单元测试（合成数据，秒级运行）
```

`data/` 下的原始/中间/处理数据体积很大，未纳入版本控制，需要单独获取或重新生成。

## 数据处理流水线

按顺序运行：

```bash
python scripts/features/01_crop_lst.py           # 裁剪 LST 到大湾区范围
python scripts/features/02_build_landmask.py      # 由裁剪后的 LST 生成陆地掩膜
python scripts/features/03_crop_lucc_dem.py       # 裁剪+重投影土地利用/DEM 到 LST 网格
python scripts/features/04_terrain.py             # 坡度/坡向/地形起伏度（需要 GDAL）
python scripts/features/05_twi.py                 # 地形湿度指数（需要 GDAL + whitebox）
python scripts/features/06_latlon.py              # 逐像元经纬度栅格
python scripts/features/07_lst_gapfill.py         # LST 缺失值处理
python scripts/features/08_climatology.py         # 逐年/逐季节 LST 均值、标准差、变化率
python scripts/features/09_build_dataset.py       # 组装 feature_list.npy / lst_list.npy / time_list.npy
python scripts/features/10_standardize.py         # 生成 normalized_feature_list.npy
python scripts/features/11_feature_analysis.py    # 可选：相关性/互信息探索性分析
```

## 建模流水线

经典机器学习（线性回归/随机森林/XGBoost）、逐像元序列模型（LSTM/GRU）、全网格模型（ConvLSTM、融合网络 ST_AFN）共用同一套数据管道、同一个 train/val/test 划分、同一套评估指标。

### 训练/验证/测试划分

12 个月滑动窗口，2002-01 至 2024-12 共 264 个窗口样本，按时间顺序切分：

| 划分 | 窗口样本 | 目标月份 |
|---|---|---|
| train | [0, 192) | 2003-01 – 2018-12 |
| val | [192, 216) | 2019-01 – 2020-12 |
| test | [216, 264) | 2021-01 – 2024-12 |

### 运行

```bash
pip install -e .            # 或 pip install -r requirements.txt

# 训练单个模型
python scripts/train.py --config configs/models/random_forest.yaml
python scripts/train.py --config configs/models/fusion_st_afn.yaml

# 快速冒烟测试（只验证管道跑通，不用于报告结果）
python scripts/train.py --config configs/models/lstm.yaml --smoke

# 从已保存的 checkpoint 重新评估 + 出图
python scripts/evaluate.py --run-dir models/fusion_st_afn

# 查看某次训练的指标 + 图表路径
python scripts/show_results.py --run-dir models/fusion_st_afn

# 单元测试
pytest tests/
```

每次训练会在 `models/<config-stem>/` 下写入 `best_model.pt`（或 `model.joblib`）、`config_used.yaml`、`metrics.json`，并把一行结果 upsert 进 `outputs/tables/model_comparison.csv`。

## 热异常检测

实现 PRD `docs/算法需求文档(PRD).md` §4.4.1（检测算法）+ §4.4.2（时空分布特征分析）。

```bash
python scripts/detect_anomalies.py --run-dir models/linear_regression
python scripts/detect_anomalies.py --run-dir models/fusion_st_afn_full_v2_mitrimmed
python scripts/detect_anomalies.py --run-dir models/linear_regression --n-sigma 2
```

在 test 集（2021-01–2024-12）上重建预测网格，计算残差（实际 LST − 预测 LST），用全局阈值（`mean + n_sigma * std`，默认 3 倍标准差）判定异常，再筛出连续 ≥3 个月都异常的像元作为持续异常。产出：

```
outputs/anomaly/<run_name>/residual.tif                    （48 波段，逐月残差）
outputs/anomaly/<run_name>/anomaly_raw_<n>sigma.tif         （48 波段，逐月异常标记）
outputs/anomaly/<run_name>/anomaly_tracked_<n>sigma.tif     （48 波段，持续异常标记）
outputs/tables/anomaly_{monthly,by_year,by_season}_<run_name>_<n>sigma.csv
outputs/figures/<run_name>/anomaly_trend_{raw,tracked}_<n>sigma.png
outputs/figures/<run_name>/anomaly_frequency_map_<n>sigma.png
```
