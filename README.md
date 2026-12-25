# SDSS DR18 天体类型识别

使用真实 SDSS DR18 表格观测，将天体分为 `GALAXY`（星系）、`STAR`（恒星）和 `QSO`（类星体）。项目包含数据探索、预处理、三个分类器、两个 MLP 消融实验、三次随机划分评估、真实 SDSS 图像示例及自动生成的中文 PDF 报告。

## 已完成的真实实验结果

| 实验            | 三次平均准确率 | 样本标准差（百分点） |
| ------------- | -------:| ----------:|
| 逻辑回归          | 98.930% | 0.066      |
| 梯度提升树         | 99.317% | 0.075      |
| 主 PyTorch MLP | 99.097% | 0.105      |
| MLP 无红移       | 98.223% | 0.110      |
| MLP 无派生特征     | 99.173% | 0.090      |

完整结果见 `results/summary.csv`，12 页报告见 `output/pdf/sdss_dr18_report.pdf`。全部 150,000 条验证预测已重新核算；从头复训种子 42 的主 MLP，预测概率与原模型完全一致（最大差值 0）。这是当前 CPU/依赖环境的复现检查，不保证不同平台逐位一致。

## 快速运行（Windows PowerShell，Python 3.10）

在本目录执行。无需激活虚拟环境，无需 Kaggle 账号或 API key。

```powershell
python -m venv .venv
New-Item -ItemType Directory -Force .cache/tmp | Out-Null
$env:TEMP = Join-Path (Get-Location) '.cache/tmp'
$env:TMP = $env:TEMP
.\.venv\Scripts\python.exe -m pip install --cache-dir .cache/pip setuptools==80.9.0 wheel==0.45.1
.\.venv\Scripts\python.exe -m pip install --cache-dir .cache/pip torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --cache-dir .cache/pip -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation --cache-dir .cache/pip -e .
.\.venv\Scripts\python.exe -m sdss_classifier run
```

`run` 顺序执行下载、探索、15 次训练（5 个实验 × 3 次划分）、SDSS 图像获取和报告生成。全部训练使用 CPU；耗时取决于设备，以 `results/metrics.csv` 的实测用时为准。默认完整使用原始 100,000 行，按坐标去掉一条重复观测后再划分；不会仅取小样本代替正式结果。

本地已配置好的环境可以直接使用 `.venv\Scripts\python.exe`。依赖的精确运行版本见 `requirements-lock.txt`；CPU 版 PyTorch 需要上面的官方索引。其他系统将 `.venv\Scripts\python.exe` 换为 `.venv/bin/python` 即可，代码路径使用 `pathlib`。

## 分步运行

```powershell
.\.venv\Scripts\python.exe -m sdss_classifier download
.\.venv\Scripts\python.exe -m sdss_classifier explore
.\.venv\Scripts\python.exe -m sdss_classifier train
.\.venv\Scripts\python.exe -m sdss_classifier external
.\.venv\Scripts\python.exe -m sdss_classifier report
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/verify_results.py --retrain-check
```

- `download`：下载并校验 CSV 的 SHA-256；若数据集上游发生变化会停止，防止悄悄换版。手动下载时将 `SDSS_DR18.csv` 放到 `data/raw/`。
- `explore`：生成类别分布、缺测统计、颜色图、特征分布及相关性热图。
- `train`：按照 `config.json` 训练并保存每轮指标、划分、预测及模型。重新运行会覆盖同名实验产物，训练未完成时不要用旧的汇总报告解读新结果。
- `external`：按固定随机规则取每类三张 SDSS 真实图像，并记录请求 URL、坐标和文件校验和。服务不可用时会记录失败，图像不影响表格训练。
- `report`：使用当前完整实验结果重建 Markdown 和 PDF；不重新训练。
- `scripts/verify_results.py`：独立重算指标、检查划分与逐条预测，读取保存模型复核无标签推理；`--retrain-check` 额外从头复训首轮主 MLP，生成 `results/verification.json`。

## 对新观测做预测

```powershell
.\.venv\Scripts\python.exe -m sdss_classifier predict --input data/raw/SDSS_DR18.csv --checkpoint artifacts/mlp_42.pt --output results/predictions/new_objects.csv
```

输入 CSV 不需要 `class` 标签，必须有模型使用的全部观测字段；默认模型需要 30 个测光/形态字段加 `redshift`。没有光谱红移时请改用 `artifacts/mlp_photometry_42.pt`。输出类别与三个类别的概率（加权训练后的概率未额外校准）。不要把对训练记录的预测当作独立测试成绩。

模型与相邻的 `_preprocessor.joblib` 必须成对保留。仅加载可信的本项目模型文件；Joblib/Pickle 反序列化可执行代码。

## 实验设计

| 实验                       | 输入                 | 目的                     |
| ------------------------ | ------------------ | ---------------------- |
| `logistic`               | 49 维（含红移、18 个派生特征） | 线性基线                   |
| `hist_gradient_boosting` | 同上                 | 非线性表格基线                |
| `mlp`                    | 同上                 | 主 PyTorch 模型，128/64 隐层 |
| `mlp_photometry`         | 48 维，不含红移          | 检验仅测光/形态条件下的能力         |
| `mlp_no_engineering`     | 31 维原始观测的固定变换      | 检验 18 个派生特征的增益         |

九个编号/观测批次字段及 `ra/dec` 均不用于训练。负光通量与小幅负红移保留；仅将 `-9999`、非有限数及违反固定物理范围的值设为缺测。中位数填补、0.1%/99.9% 截断和 IQR 缩放只在相应训练子集拟合。

MLP 用外层训练集内部的 9:1 划分选择训练轮数，再从头在全部外层训练集训练选定轮数；外层验证集只计算最终指标。使用逆频率加权交叉熵处理不平衡。构造色指数、PSF 与给定星等差、半径比；半径比不是标准 `R90/R50` 浓集度，CSV 中的普通星等类型也不擅自断言为某一种 SDSS 星等。

含红移的模型适用于已经取得光谱红移的观测。

## 文件导航

```text
config.json                    固定的正式实验设置
src/sdss_classifier/            数据、特征、PyTorch 模型、实验、图表、外部图像与报告代码
tests/test_integrity.py         泄漏隔离、缺测语义、重复坐标和可复现划分检查
data/provenance.json           CSV 下载地址、时间、SHA-256
data/raw/SDSS_DR18.csv          原始数据（Git 忽略）
data/external/                 SDSS 图像和逐图来源（图像被 Git 忽略）
artifacts/                     模型与预处理器（Git 忽略）
results/metrics.csv            每个模型、每个种子的独立成绩
results/summary.csv            三次均值、样本标准差
results/details.json           分类报告、混淆矩阵、内层训练曲线
results/run_manifest.json      配置、依赖版本、运行环境、数据校验和
results/splits/                按原始行号记录每次训练/验证成员（Git 忽略）
results/predictions/           每个验证样本的预测与概率（Git 忽略）
results/figures/               EDA、对照实验、混淆矩阵和图像拼图
docs/peer_version_comparison.md 同学版本对比与移植决策
reports/report.md              可编辑中文实验报告
output/pdf/sdss_dr18_report.pdf 最终 PDF 作业报告
```

## 数据与参考资料

- [作业指定 Kaggle 数据](https://www.kaggle.com/datasets/diraf0/sloan-digital-sky-survey-dr18)
- [SDSS 星等与 Petrosian 定义](https://www.sdss4.org/dr17/algorithms/magnitudes/)
- [SDSS 光通量单位及定标](https://www.sdss4.org/dr17/algorithms/fluxcal/)
- [SDSS SkyServer API](https://skyserver.sdss.org/dr18/en/help/docs/api.aspx)
- [SDSS 数据使用及致谢](https://www.sdss4.org/collaboration/citing-sdss/)
