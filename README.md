# 大湾区地表温度预测（Greater Bay Area Land Surface Temperature Prediction）

预测/建模中国粤港澳大湾区的地表温度（LST），基于遥感栅格数据（LST、DEM、土地利用）与机器学习/深度学习模型。

## 目录结构

```
data/
  raw/          原始数据：逐月 LST（2000-2024）、DEM、土地利用/土地覆盖
  interim/      中间产物：裁剪后的 DEM/LST、坡度、坡向、地形起伏度、汇流累积、湿度指数、陆地掩膜等
  processed/    建模就绪数据：标准化特征、滑动窗口数据集、时间/经纬度序列等
notebooks/
  数据处理&特征提取/   数据清洗与特征工程（见下方建议顺序）
  机器学习/            各类预测模型（线性回归/随机森林/XGBoost/LSTM/GRU/ConvLSTM/融合网络）
docs/           数据报告、土地利用统计报告、PRD、融合模型草案
outputs/
  figures/      可视化图表
  tables/       统计表（如 LST 缺失率、土地类型占比）
configs/        （预留）配置文件目录，当前为空
src/            （预留）可复用代码目录，当前为空——逻辑目前都在 notebooks 中
```

`data/` 下的原始/中间/处理数据体积很大（未纳入版本控制，见 `.gitignore`），需要单独获取或重新生成。

## 建议的 Notebook 执行顺序

`notebooks/数据处理&特征提取/` 下的顺序是根据文件名和数据依赖关系推断的，如有出入以实际运行依赖为准：

1. `陆地掩膜.ipynb` — 生成陆地掩膜
2. `LST裁剪大湾区.ipynb` — 裁剪 LST 到研究区
3. `土地利用&DEM裁剪大湾区&插值.ipynb` — 裁剪并插值土地利用/DEM
4. `DEM特征提取：坡度&坡向&地形起伏度.ipynb`
5. `DEM特征提取：湿度指数.ipynb`
6. `经纬度.ipynb` — 生成经纬度栅格
7. `LST数据分析&特征提取.ipynb`
8. `LST缺失率统计&插值.ipynb`
9. `LST缺失率报告&弱保留处理.ipynb`
10. `更正后同月均值，变化率等.ipynb`
11. `特征分析.ipynb`
12. `特征标准化.ipynb`
13. `滑动窗口.ipynb`
14. `构建数据集.ipynb`

`notebooks/机器学习/` 下各 notebook 相互独立，对应不同模型方案：`线性回归`、`随机森林`、`XGBoost`、`LSTM`（含全特征版）、`GRU`（含全特征版）、`ConvLSTM`、`融合网络`（含全特征版与改进版）。目前没有统一的结果对比记录，模型间的横向比较需要手动查看各 notebook 的输出。

## 环境依赖

```bash
pip install -r requirements.txt
```

`GDAL` 在部分平台上用 pip 安装容易失败，推荐用 conda：`conda install -c conda-forge gdal`。

## 已知待改进项

- `src/`、`configs/` 目录为空，特征工程与模型代码目前都写在 notebook 里，缺乏复用与统一配置。
- 模型对比缺少统一的实验记录（如结果表/MLflow），难以判断各模型的相对优劣。
