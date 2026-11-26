# ImageNet-1K 图像分类模型复现、受控改进与消融分析（ResNet-18）

本项目为深度学习课程小组课题仓库，围绕 **ImageNet-1K (ILSVRC 2012)** 图像分类基准，基于 PyTorch 生态与 `microsoft/resnet-18` 结构完成：
1. **标准评估管线校准**与 **Baseline 端到端从头复现**；
2. 每位成员独立提出一项**单因素受控改进**并完成对照/消融实验；
3. 基于 Git 分支、Issue、PR 交叉验收的规范化团队工程协作。

---

## 1. Baseline 选型与核心原则

- **选定模型**：`ResNet-18`（参考实现与配置来源：Hugging Face [`microsoft/resnet-18`](https://huggingface.co/microsoft/resnet-18)）
- **选型理由**：
  - **算力与时间匹配**：参数量约 11.7M，显存占用低、单轮训练快，适合在有限算力下完成多组受控对照与消融实验。
  - **结构清晰易改**：由标准残差块（BasicBlock）组成，方便针对数据增强、损失函数、正则化、注意力机制或知识蒸馏做清晰可解释的局部修改。
  - **实现规范**：基于 PyTorch / Hugging Face `transformers`，配置化程度高、评估口径公开透明。
- **评估协议**：
  - 全部对比实验均使用冻结的统一评估脚本 `eval.py`，在**完整 ImageNet-1K 验证集（50,000 张图像，1,000 类）**上统一报告 **Top-1 Accuracy** 与 **Top-5 Accuracy**。
  - 官方预训练权重仅用于**校准评估管线与作为参考值（Reference）**；本组所有改进均建立在**随机初始化并自行训练的 Baseline** 之上。

---

## 2. 团队分工

| 成员 | GitHub ID | 负责模块 / 改进方向 | 对应分支 |
| :--- | :--- | :--- | :--- |
| 成员 A | `@memberA` | 仓库基建、统一评估脚本、Baseline 复现 + 方向 A（数据增强/训练策略） | `exp/a-augmentation` |
| 成员 B | `@memberB` | 方向 B（损失函数/正则化：如 Label Smoothing / Dropout） | `exp/b-regularization` |
| 成员 C | `@memberC` | 方向 D（特征表达/注意力：如 SE 通道注意力或池化改进） | `exp/c-attention` |
| 成员 D | `@memberD` | 方向 C（知识蒸馏）或 组合消融实验与失败案例分析 | `exp/d-distill` |

> *（如为 3 人小组，删去成员 D 行并按实际分工修改即可。）*

---

## 3. 仓库目录结构

```text
imagenet-resnet18-course-project/
├── .github/
│   └── pull_request_template.md   # PR 提交与组员互测 Checklist
├── configs/                       # 各实验配置文件（baseline 及各改进组）
│   ├── baseline.yaml
│   └── ...
├── data/                          # 数据集加载、预处理与固定子集划分索引
│   └── subset_indices.json        # （若使用训练子集）固定采样索引，保证全组一致
├── models/                        # Baseline 构建与结构改进代码
├── train.py                       # 统一训练入口（通过 --config 切换实验）
├── eval.py                        # 全组冻结的统一评估入口（Top-1 & Top-5）
├── requirements.txt               # Python 依赖列表
└── docs/
    ├── experiment_log.md          # 完整实验记录表（含 Commit Hash）
    └── analysis.md                # 结果分析与消融报告
```

---

## 4. 环境依赖

- Python >= 3.9
- PyTorch >= 2.0（CUDA 版本请根据机器环境匹配）

```bash
git clone https://github.com/foruikun/imagenet-resnet18-course-project.git
cd imagenet-resnet18-course-project
pip install -r requirements.txt
```

核心依赖示例：
```bash
pip install torch torchvision transformers pillow pyyaml tqdm
```

> 若从 Hugging Face 下载配置或参考权重较慢，可提前设置镜像：
> - Linux/macOS: `export HF_ENDPOINT=https://hf-mirror.com`
> - PowerShell: `$env:HF_ENDPOINT="https://hf-mirror.com"`

---

## 5. 数据准备

请将 ImageNet-1K 数据集按标准 `ImageFolder` 格式放置于本地目录（**请勿将数据集提交到 Git**）：

```text
/path/to/imagenet/
├── train/
│   ├── n01440764/
│   └── ... (共 1000 个类别文件夹)
└── val/
    ├── n01440764/
    └── ... (共 1000 个类别文件夹，50,000 张图像)
```

- **训练数据规模说明**：（*请按实际情况二选一保留*）
  - 方案 1：使用完整 ImageNet-1K 训练集（约 128 万张图像）。
  - 方案 2：受限于算力，使用固定随机种子在全部 1,000 类中每类均匀采样 `XX%` 构成的训练子集（见 `data/subset_indices.json`），所有对照实验严格一致，并在**完整 50,000 张验证集**上报告最终指标。

---

## 6. 快速运行（复现与评估命令）

### 6.1 校准评估管线（使用官方预训练权重）
```bash
python eval.py --data_dir /path/to/imagenet --pretrained_ref microsoft/resnet-18
```

### 6.2 从头训练 Baseline
```bash
python train.py --config configs/baseline.yaml --data_dir /path/to/imagenet --seed 42
```

### 6.3 运行改进实验示例
```bash
python train.py --config configs/exp_b_ls.yaml --data_dir /path/to/imagenet --seed 42
```

### 6.4 统一评估任意 Checkpoint（用于组员交叉复现）
> 关键实验权重文件请从本仓库 **Releases** 页面下载。

```bash
python eval.py --config configs/baseline.yaml --data_dir /path/to/imagenet --ckpt checkpoints/baseline_best.pth
```

---

## 7. 核心实验结果与 Commit 汇总

完整记录（含多 seed、训练时长、消融与失败尝试）请查看 [`docs/experiment_log.md`](docs/experiment_log.md)，详细分析见 [`docs/analysis.md`](docs/analysis.md)。

| 实验编号 | 模型 / 配置 | 主要改动说明 | Seed | Top-1 (%) | Top-5 (%) | Commit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `REF-00` | `microsoft/resnet-18` (官方权重) | 仅用于校准评估脚本，不作自训基线 | - | `待填` | `待填` | `待填` |
| `BASE-01` | ResNet-18 (`baseline.yaml`) | 随机初始化从头训练基线 | 42 | `待填` | `待填` | `待填` |
| `EXP-01` | ResNet-18 + 改动 A | 仅改变因素 A（详见配置） | 42 | `待填` | `待填` | `待填` |
| `EXP-02` | ResNet-18 + 改动 B | 仅改变因素 B（详见配置） | 42 | `待填` | `待填` | `待填` |
| `EXP-03` | ResNet-18 + 改动 C | 仅改变因素 C（详见配置） | 42 | `待填` | `待填` | `待填` |

---

## 8. 代码来源、许可与修改说明（学术规范声明）

- **Baseline 来源**：本项目的 ResNet-18 网络定义、配置文件及校准用预训练权重来自 Hugging Face `transformers` 库中的 [`microsoft/resnet-18`](https://huggingface.co/microsoft/resnet-18)（Apache-2.0 License）。
- **本组自行编写与修改的部分**：
  - `data/`：ImageNet-1K 数据加载、固定训练子集采样与数据增强管线；
  - `train.py` & `eval.py`：端到端从头训练脚本、随机种子控制、Commit 自动记录与统一 Top-1/Top-5 评估脚本；
  - `models/`：在 `ResNetForImageClassification` 基础上实现的受控改进模块（*待列出具体改动文件与模块*）；
  - `configs/` & `docs/`：全部受控对照实验配置、实验日志与消融分析文档。
