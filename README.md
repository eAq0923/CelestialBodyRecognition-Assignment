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

## 作业要求与解释

- 第三张中“学生的学业状态”与前两张不一致，视为沿用其他任务的文字；本项目统一预测天体类别。
- 使用 `train_test_split(test_size=0.1, stratify=class)`，随机种子为 `42, 2026, 3407`，分别重新训练并报告三次平均准确率。
- 交付可复现的 **PyTorch** 代码、运行说明和实验报告（PDF）。截止时间按图片为 **2026-12-31**。
- 图片/外部数据属于鼓励项。本项目确实下载了 SDSS 图像作定性展示；已报告的分类实验使用表格数据，不声称完成图像深度学习或多模态融合。
- 所有修改留给用户审核；不自动 commit 或 push。

## 快速运行：先确认终端

- **WSL / Ubuntu 的 zsh、bash**（路径形如 `/mnt/d/...`）：使用下面的 WSL 步骤。
- **Windows PowerShell**（路径形如 `D:\...`）：使用后面的 PowerShell 步骤。
- 两套命令的变量、路径与虚拟环境语法不同，不能只替换 Python 路径后混用。Windows 的 `.venv` 与 Linux 的 `.venv-wsl` 分开保存。

### WSL / Ubuntu（zsh 或 bash）

在当前项目目录执行：

```bash
cd '/mnt/d/Drug/HUST/科目/Python大数据/WORKSPACE'
bash scripts/setup_wsl.sh
```

安装脚本会下载固定版本 uv，为项目安装 Python 3.10.19，并在 `.venv-wsl` 中安装依赖。无需系统中提供 `python` 命令，也不依赖系统 `python3` 的版本。下载文件、缓存与解释器均保存在项目内；无需 sudo，不修改 shell 配置。脚本只安装环境，不开始训练。实现依据 [uv 安装选项](https://docs.astral.sh/uv/reference/installer/) 与 [Python 版本管理](https://docs.astral.sh/uv/guides/install-python/)。

脚本成功结束后运行：

```bash
.venv-wsl/bin/python -m sdss_classifier run
```

以后重新打开终端，进入项目后直接使用 `.venv-wsl/bin/python`，不必重复安装或激活。安装脚本也可以再次运行以补全中断的依赖安装。项目现有固定依赖以 Python 3.10 配置；不要直接用系统 Python 3.14 安装这套版本。

### Windows PowerShell（Python 3.10）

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

Windows 已有环境使用 `.venv\Scripts\python.exe`；WSL 使用 `.venv-wsl/bin/python`。依赖的精确 Windows 运行版本见 `requirements-lock.txt`；CPU 版 PyTorch 使用官方 CPU 索引。Windows 与 Linux 的模型结果允许有平台数值差异。

## 分步运行

WSL / zsh / bash：

```bash
.venv-wsl/bin/python -m sdss_classifier download
.venv-wsl/bin/python -m sdss_classifier explore
.venv-wsl/bin/python -m sdss_classifier train
.venv-wsl/bin/python -m sdss_classifier external
.venv-wsl/bin/python -m sdss_classifier report
.venv-wsl/bin/python -m unittest discover -s tests -v
.venv-wsl/bin/python scripts/verify_results.py --retrain-check
```

Windows PowerShell：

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

WSL / zsh / bash：

```bash
.venv-wsl/bin/python -m sdss_classifier predict --input data/raw/SDSS_DR18.csv --checkpoint artifacts/mlp_42.pt --output results/predictions/new_objects.csv
```

Windows PowerShell：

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

含红移的模型适用于已经取得光谱红移的观测；不能将其成绩外推到纯成像巡天。三次验证样本可能重叠，标准差描述重复划分的波动，不是独立测试集的置信区间。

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
reports/report.md              可编辑中文实验报告
output/pdf/sdss_dr18_report.pdf 最终 PDF 作业报告
```

数据、环境、模型等较大文件不进入 Git；运行脚本可重新获取和生成。PDF 报告与小型结果表可随代码一并审核。作者/学号未提供，报告不编造身份信息。

## 数据与参考资料

- [作业指定 Kaggle 数据](https://www.kaggle.com/datasets/diraf0/sloan-digital-sky-survey-dr18)
- [SDSS 星等与 Petrosian 定义](https://www.sdss4.org/dr17/algorithms/magnitudes/)
- [SDSS 光通量单位及定标](https://www.sdss4.org/dr17/algorithms/fluxcal/)
- [SDSS SkyServer API](https://skyserver.sdss.org/dr18/en/help/docs/api.aspx)
- [SDSS 数据使用及致谢](https://www.sdss4.org/collaboration/citing-sdss/)

图像来自 SDSS SkyServer，天体标签来自本地作业 CSV，没有将外部数据库的类别用作模型输入。原始数据不在本仓库重新分发；使用及发表时应遵守原站数据条款与 SDSS 致谢要求。
