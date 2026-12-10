# 在 Colab 上训练 LSTM：Drive 目录和数据流程

本文说明怎么在 Colab 上训练模型，以及 Drive 上的文件怎么放。在 Colab 上只做训练，**不重跑 02–13 号脚本**：它们需要几 GB 的原始栅格和 rasterio，模型要用的表都已经在本地生成好了。

## Drive 目录

```
My Drive/
├── GEE_NDVI/            # GEE 导出的位置，不要移动
├── GEE_ERA5/            # GEE 导出的位置，不要移动
└── GP_LSTM/
    ├── data/            # 模型直接读取的表，从本地上传
    ├── notebooks/       # LSTM 笔记本
    ├── checkpoints/     # 训练过程中保存的模型
    └── results/         # LSTM 的预测结果，下载回本地评估
```

- **`GEE_NDVI`、`GEE_ERA5` 要留在 My Drive 根目录。** GEE 导出时是按文件夹名找目标位置的（比如 `ERA5_dekad_export.ipynb` 里写的是 `folder="GEE_ERA5"`）。如果把这两个文件夹挪走，下次导出时 GEE 会在根目录再新建一个同名文件夹。
- **LSTM 不直接读 GEE 的导出文件**，只读 `GP_LSTM/data/`。GEE 的导出要先在本地经过 09–13 号脚本处理（QA、0.5 阈值、积雪判定、因果填补、基线）。

## `data/` 里要上传的文件

| 本地文件（`code/ndvi_lombardy/outputs/` 下） | 大小 | 用途 |
|---|---:|---|
| `model_dataset/model_dataset_5km_dekad_2019_2025.csv` | 50 MB | 训练输入（12 生成） |
| `model_dataset/cells.csv` | 44 KB | 格网类型、冬季背景值 |
| `baselines_t1/predictions_t1.csv` | 36 MB | 固定的评估目标和三个基线的预测（13 生成） |
| `baselines_t1/seasonal_climatology_t1.csv` | 1 MB | 可选，季节特征（只用 train 年份算出） |

`outputs/` 在 `.gitignore` 里，所以这些文件只能通过 Drive 传，不能通过 GitHub。

## GEE 导出了新数据之后

比如在 `GEE_ERA5` 里新导出了积雪变量 `era5_snow_5km_dekad_2019_2025.csv`：

1. 从 Drive 下载到本地的 `outputs/era5/`；
2. 在本地依次重跑 `09_merge_era5.py`、`12_model_dataset.py`、`13_baselines_t1.py`；
3. 把上表中的文件重新上传到 `GP_LSTM/data/`，覆盖旧文件。

## Colab 设置

1. 菜单 **运行时 → 更改运行时类型 → T4 GPU**。
2. Colab 自带 torch、pandas、numpy，不需要另外安装。
3. 第一个单元格：

```python
from google.colab import drive
drive.mount('/content/drive')

import shutil, pandas as pd, torch
ROOT = '/content/drive/MyDrive/GP_LSTM'
for f in ['model_dataset_5km_dekad_2019_2025.csv', 'cells.csv', 'predictions_t1.csv']:
    shutil.copy(f'{ROOT}/data/{f}', '/content/')   # 先复制到 Colab 本地盘，读得更快

print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
d = pd.read_csv('/content/model_dataset_5km_dekad_2019_2025.csv', parse_dates=['date'])
targets = pd.read_csv('/content/predictions_t1.csv', parse_dates=['date', 'input_date'])
```

## 训练时要注意

- **Colab 会断线**（闲置约 90 分钟就会断开，免费版不保证能连续运行）：每个 epoch 把 checkpoint 存到 `GP_LSTM/checkpoints/`，并固定随机种子。
- **数据量很小**（1002 个 normal 格网 × 252 旬）：先把序列整理成张量，一次性放到 GPU 上。
- **项目约定**（见 `MODEL_DATASET.md`、`BASELINES_T1.md`）：
  - 输入用 `ndvi_input`，不要用 `NDVI`（`NDVI` 里有空值）；
  - 损失只在 `is_observed = 1` 的目标上计算（用 mask）；
  - 归一化参数只用 train 年份（2019–2023）计算；
  - split 按目标日期所在的年份划分；
  - 只在 `predictions_t1.csv` 中的目标上评估，一个都不能多、不能少。
- **代码**：笔记本的正本在仓库的 `notebooks/` 中。可以在 Colab 里从 GitHub 直接打开（文件 → 打开笔记本 → GitHub），或者拷一份到 `GP_LSTM/notebooks/` 运行，改完后同步回仓库。如果要复用 `13_baselines_t1.py` 里的 `group_metrics()`，注意文件名以数字开头，不能直接 `import`：可以把函数复制进笔记本，或者用 `importlib.util.spec_from_file_location` 加载。如果要在 Colab 里 clone 私有仓库，GitHub token 存在 Colab 的 Secrets 里，不要写进笔记本。

## 结果带回本地

1. 把 LSTM 的预测按 `grid_id` + `date`（目标日期）存成 csv，预测列命名为 `pred_lstm`，放到 `GP_LSTM/results/`。
2. 下载到本地的 `outputs/lstm_t1/`。
3. 和 `predictions_t1.csv` 合并，用 13 号脚本的分组方式计算 RMSE、MAE、R²，以及相对三个基线的提升。
