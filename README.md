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

## 运行顺序

1. 完成环境安装后，在项目根目录（`stock/`）执行：
\`\`\`bash
python main.py
\`\`\`
如果能够正常输出配置信息和 \`Environment is ready!\`，则说明当前的基础运行环境与项目骨架已搭建无误。

2. 后续迭代规划：
   - 在 `src/data` 中实现 akshare 数据获取逻辑；
   - 在 `src/features` 中完成滑动窗口与各类技术指标；
   - 在 `src/models` 中构建 LightGBM/LSTM/Transformer 的核心训练流程；
   - 最后使用 `app/` 下的 Streamlit 应用展示最终的预测大屏。
