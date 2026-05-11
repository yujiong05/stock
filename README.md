# 基于机器学习的 A 股下一交易日涨幅区间预测系统

## 项目背景
本项目旨在利用 A 股历史日线数据，通过构建技术指标特征，并结合主流的机器学习与深度学习模型（LightGBM、LSTM、Transformer Encoder），预测下一交易日的涨幅区间。预测结果为三分类问题，用于辅助量化投资决策。

## 预测目标
根据下一交易日的涨幅预测为以下三类：
1. **下跌 (Down)**：下一交易日涨幅 < -0.5%
2. **震荡 (Flat)**：-0.5% <= 下一交易日涨幅 <= 0.5%
3. **上涨 (Up)**：下一交易日涨幅 > 0.5%

## 模型方案
1. **树模型**：LightGBM (作为基线模型并提供特征重要性分析)
2. **序列模型**：LSTM (擅长捕捉时间序列上的长期依赖)
3. **注意力机制模型**：Transformer Encoder (拥有全局视野的时间序列特征提取能力)

## 目录结构
\`\`\`text
stock/
├── app/                  # Streamlit 展示系统代码
├── config/               # 配置文件
│   └── config.yaml       # 全局参数配置 (阈值, 起止日期, 股票代码等)
├── data/                 # 数据存放目录 (已被 .gitignore 忽略)
│   ├── processed/        # 处理后的特征数据
│   └── raw/              # 原始获取的日线数据
├── figures/              # 图表输出目录 (已被 .gitignore 忽略)
├── logs/                 # 运行日志目录 (已被 .gitignore 忽略)
├── models/               # 训练好的模型权重存放目录 (已被 .gitignore 忽略)
├── src/                  # 核心源代码
│   ├── data/             # 数据获取模块 (如使用 akshare 下载)
│   ├── evaluate/         # 模型评估模块 (回测、分类指标报告等)
│   ├── features/         # 特征工程模块 (技术指标计算与转换等)
│   ├── models/           # 模型定义与训练逻辑
│   └── utils/            # 通用工具函数 (日志、跨平台路径管理等)
├── .gitignore            # Git 忽略配置
├── environment.yml       # Conda 环境依赖配置
├── main.py               # 项目初始化与环境验证入口
├── README.md             # 项目说明文档
└── requirements.txt      # pip 依赖配置备用方案
\`\`\`

## 环境安装步骤

开发环境：Windows / Python 3.12 / NVIDIA RTX 4050 桌面版。
为避免依赖冲突，推荐使用全新的 Conda 环境。

### 第一步：创建基础依赖环境

执行以下命令使用 \`environment.yml\` 创建并激活环境（这里先不包含 PyTorch，以防不同硬件环境的 CUDA 冲突）：
\`\`\`bash
conda env create -f environment.yml
conda activate stock_pred
\`\`\`
*(如果不想用 conda，也可以直接用 pip 备用方案：`pip install -r requirements.txt`)*

### 第二步：安装 PyTorch (3.12 兼容版本)

请根据你当前的硬件环境选择对应的 PyTorch 安装方式。

**👉 1. CUDA 版（推荐，本地开发或云端使用 GPU 时使用）**
由于你拥有 RTX 4050 GPU 且使用 Python 3.12，推荐安装基于 CUDA 12.1 或 CUDA 12.4 编译的 PyTorch 2.x 稳定版：
\`\`\`bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
\`\`\`
*(注：请确保系统已安装较新的 NVIDIA 显卡驱动)*

**👉 2. CPU 版（当本地或云端无法使用 GPU 时的降级方案）**
\`\`\`bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
\`\`\`

## 数据获取

项目已内置基于 AKShare 的数据获取与校验脚本。

**运行方式**：
在项目根目录（`stock/`）执行以下命令进行全量下载：
```bash
python scripts/fetch_data.py
```
若需要单独测试或下载单只股票，可以使用 `--code` 参数，例如：
```bash
python scripts/fetch_data.py --code 600519
```

**说明**：
- **数据源**：脚本调用 AKShare 接口，自动拉取历史日线数据。
- **存储位置**：数据会经过基础校验（字段检查、去重、按日期排序），并以 `utf-8-sig` 编码保存至 `data/raw/{stock_code}.csv` 目录中。
- **参数配置**：你可以在 `config/config.yaml` 中修改 `stock_codes` 列表、`start_date` 和 `end_date`（支持留空自动取当前日期）。
- **下载模式与跳过机制**：支持在配置中修改 `data.adjust` 为 `qfq`、`hfq` 或 `none` 以控制复权；支持开启 `data.skip_existing: true` 以跳过本地已存在的非空数据文件。
- **网络与重试机制**：脚本内置了失败重试逻辑（默认3次），当遇到 SSL 等网络错误时会自动随机等待并重试。你也可以多运行几次脚本补齐之前失败的股票。每次失败的具体情况将记录在 `logs/fetch_failed_日期.csv` 中。
- **常见问题**：若连续出现 SSL 错误（`DECRYPTION_FAILED_OR_BAD_RECORD_MAC` 等），通常是网络波动、系统代理或接口被限制。建议关闭/更换代理 VPN，稍后重试，或执行 `pip install -U akshare requests certifi urllib3` 尝试修复本地环境证书问题。

## 特征工程

项目包含了完整的数据清洗与技术指标特征生成模块。它会将从 AKShare 获取的原始数据转化为可直接用于 LightGBM 或深度学习模型的三分类标记数据集。

**运行方式**：
在项目根目录（`stock/`）执行以下命令：
```bash
python scripts/build_features.py
```
如需只处理单只股票进行测试：
```bash
python scripts/build_features.py --code 601318
```

**说明**：
- **输入与逻辑**：脚本会自动扫描 `data/raw/` 目录下已存在的股票 CSV 文件。如果之前只有部分股票下载成功，依然可以无缝处理已成功的数据。
- **特征生成**：自动重命名为英文字段，清理空值，并基于纯 `pandas` 计算丰富的技术指标（如 MA5/10/20、各种周期的收益率与波动率、RSI、MACD 等）。
- **标签构造**：基于 `config/config.yaml` 自动计算 `next_return` 并赋予 `0（下跌）`、`1（震荡）`、`2（上涨）` 标签。
- **训练测试划分**：不破坏时间序列，按照 `train_ratio` (默认 0.8) 顺延划分 `train` 和 `test` 数据。
- **输出产物**：
  - 各股特征文件：`data/processed/{stock_code}_features.csv`
  - 汇总大宽表：`data/processed/all_features.csv` (适用于一次性读入训练 LightGBM)
  - 质量检查报告：`data/processed/feature_summary.csv`
  - 检查可视化：`figures/{stock_code}_close_and_ma.png`

## LightGBM 模型训练

在完成数据获取与特征工程后，可以使用预先构建好的大宽表（`data/processed/all_features.csv`）训练传统的树模型 LightGBM 进行预测基线。

**前置条件**：
运行本脚本之前，必须确保已经成功运行了 `scripts/fetch_data.py` 与 `scripts/build_features.py`。

**运行方式**：
在项目根目录（`stock/`）执行以下命令：
```bash
python scripts/train_lightgbm.py
```

**说明**：
- **模型文件**：训练好的模型权重和类别编码器将通过 `joblib` 保存至 `models/` 目录下（如 `lightgbm_model.pkl`）。
- **指标文件**：包含准确率、F1 分数以及三分类详细报告的指标数据将保存为易于读取的 `models/lightgbm_metrics.json`。
- **预测结果**：测试集上的每一条预测结果（真实标签、预测标签及各类别概率）将导出至 `data/processed/lightgbm_predictions.csv`，方便后续执行回测或结果分析。
- **图表展示**：脚本会自动在 `figures/` 目录下生成模型效果的混淆矩阵图（`lightgbm_confusion_matrix.png`）以及 Top 20 特征重要性排序图（`lightgbm_feature_importance.png`）。

## LSTM 模型训练

在提取好特征后，除了传统的树模型外，你还可以训练基于 PyTorch 的 LSTM 深度时间序列模型。

**前置条件**：
运行本脚本之前，必须确保已经成功运行了特征工程脚本生成了 `all_features.csv`。若无 GPU，则自动回退至 CPU 计算。

**运行方式**：
在项目根目录（`stock/`）执行以下命令：
```bash
python scripts/train_lstm.py
```

**说明**：
- **特征标准化**：严格在训练集上 `fit` 并在验证/测试集上 `transform`，以防止未来信息泄漏。标准化器保存于 `models/lstm_scaler.pkl`。
- **序列切分**：按照配置中的 `sequence_length` (默认 30) 进行滑动窗口切分，构建各股票的时序序列。验证集根据时间自然按 `validation_ratio` 切分。
- **设备支持**：自动检查并使用 CUDA (NVIDIA GPU)。如果是在本地 RTX 4050 运行，通常能检测到显卡加速；若无则自动使用 CPU。
- **模型与结果输出**：
  - **模型权重**: `models/lstm_model.pt`
  - **评估指标**: `models/lstm_metrics.json`
  - **预测详单**: `data/processed/lstm_predictions.csv`
  - **图表输出**: 在 `figures/` 下保存了训练收敛曲线 (`lstm_training_curve.png`) 和混淆矩阵图 (`lstm_confusion_matrix.png`)。

## 模型诊断与调优版 LSTM

在金融时间序列预测中，约 35% ~ 40% 的三分类准确率属于**正常现象**（远超纯随机猜测由于信噪比极低）。通过执行模型诊断脚本，可以与基线对比，验证模型是否学到了有效信息。

**运行诊断脚本**：
```bash
python scripts/diagnose_models.py
```
这将在 `models/model_diagnosis.json` 和 `figures/` 中生成详细的置信度分析和对比基线，展示目前 Accuracy 低于 40% 主要是金融数据的极高噪声所致，但模型仍优于盲目猜测。

**运行轻量优化版 LSTM**：
我们提供了包含随机种子固定、梯度裁剪和自适应学习率调度的 Tuned 优化版：
```bash
python scripts/train_lstm_tuned.py
```

> **重要声明**：
> 本项目的全部模型结果仅用于大学课程机器学习实验与技术演示。由于股票市场具有高度不可预测性，且未引入宏观经济指标与新闻情绪，**预测结果绝不能作为任何真实的投资建议。**

## Transformer Encoder 模型训练

为了对比探索自注意力机制（Self-Attention）在序列数据上的表现，本项目也构建了轻量级的 Transformer Encoder 模型。

**运行方式**：
```bash
python scripts/train_transformer.py
```

**说明**：
- **模型结构**：包含了 `PositionalEncoding` 与若干层 `TransformerEncoderLayer`，并通过 Mean Pooling 捕获长程依赖。
- **配置与输出**：均独立于原 LSTM 配置，避免冲突。评估标准与其他模型完全一致，同样具备 EarlyStopping 和自动 GPU 检测机制。

执行完毕后，你可以再次运行 `python scripts/diagnose_models.py`，Transformer 结果会自动汇入 `model_comparison.csv` 与诊断柱状图中，供横向对比决策。

## Streamlit 展示系统

作为课程设计的最终产出，项目提供了一个基于 **Streamlit** 的可视化 Web 界面。它能交互式地展示数据行情、所有模型的基准指标对比、混淆矩阵、以及各个股票的回测预测概率。

**运行方式**：
在项目根目录（`stock/`）执行以下命令之一即可启动浏览器查看：
```bash
python scripts/run_app.py
```
或者
```bash
streamlit run app/streamlit_app.py
```

**说明与展示内容**：
- **行情分析模块**：通过边栏切换股票，直接浏览其均线走势图与标签跌涨分布。
- **回测预测面板**：自由切换使用 LightGBM / LSTM / Transformer 等进行结果预演，直观了解“下一交易日”概率情况和置信度警告。
- **评估详情大盘**：内置对比报表（读取自诊断模块），汇总全部实验结论。
- **运行前置条件**：请确保至少运行过一种模型的训练脚本与诊断脚本，否则页面会友好地提示缺少对应的回测或数据文件。
- **安全免责**：应用纯用于历史回测评估与学术演示，严禁直接作为实盘下单依据。

## 运行顺序

1. 完成环境安装后，首先获取数据：
\`\`\`bash
python main.py
\`\`\`
如果能够正常输出配置信息和 \`Environment is ready!\`，则说明当前的基础运行环境与项目骨架已搭建无误。

2. 后续迭代规划：
   - 在 `src/data` 中实现 akshare 数据获取逻辑；
   - 在 `src/features` 中完成滑动窗口与各类技术指标；
   - 在 `src/models` 中构建 LightGBM/LSTM/Transformer 的核心训练流程；
   - 最后使用 `app/` 下的 Streamlit 应用展示最终的预测大屏。
