# 基于 ResNet-18 的 ImageNet 图像分类复现与单因素对照

本仓库为图像分类课程最终提交材料。使用 Transformers 的 ResNet-18 实现，从随机初始化完成 B0，并分别比较颜色扰动、随机擦除、标签平滑及 Dropout。四项独立重评估均在完整50000张验证图片上复现原 Top-1、Top-5。

## 先看这些

- [总实验表](results/README.md) · [完整 CSV](results/experiments.csv)
- [结果分析文档与训练曲线](docs/RESULTS_ANALYSIS.md)
- [环境、数据、训练和评估命令](docs/RUNNING.md)
- [四项完整验证集核验记录](records/cross_reviews/2026-12-04/README.md)
- [分支与团队协作说明](docs/BRANCHES.md)

## 主要结果

| 实验 | 改动 | 负责人 | 复核人 | Top-1 | Top-5 | ΔTop-1（百分点） |
|---|---|---|---|---:|---:|---:|
| B0 | 无额外改动 | 蔡毓林牵头 | 全组确认 | 43.578% | 68.528% | — |
| E1 | 颜色扰动 | 蔡毓林 | 范博文 | 44.142% | 69.048% | +0.564 |
| E2 | 随机擦除 | 范博文 | 刘锦鹏 | 43.414% | 68.494% | −0.164 |
| E3 | 标签平滑0.1 | 刘锦鹏 | 余墨涵 | 43.746% | 68.462% | +0.168 |
| E4 | 分类头前 Dropout 0.2 | 余墨涵 | 蔡毓林 | 44.802% | 69.958% | +1.224 |

以上为单 seed、统一最后第90轮模型的原始训练记录。E2为负结果，E3的Top-5略低于B0；不宣称统计显著性或普遍有效。实际训练操作者、训练时间和完整提交号保留在总表中，不以负责人或复核分工替代原日志。

## 数据和受控设计

- 实际训练：固定100000张，1000类、每类100张；子集种子31415。数据目录虽有1,281,167张可用训练图片，但本组没有使用全部图片训练。
- 验证：完整50000张，1000类、每类50张。
- 共同设置：224输入、256验证缩放、bicubic、batch size 64、90轮、训练种子2026；SGD初始学习率0.025，momentum 0.9，weight decay 0.0001，每30轮学习率乘0.1；RTX 4070 Ti 12GB。
- 每组只增加表中一个主要因素，其余训练数据、预算和评估方式保持一致。

**本项目采用单因素对照设计，复用统一基线 B0 作为各改动的去除对照，未额外重复训练等价配置，也未开展改动强度或多因素组合消融。** 未运行的消融配置已移除，最终入口仅支持五组实际实验；人工短测、单元测试和权重重评估均不计为新增正式训练实验。

## 最终运行入口

环境安装与数据准备详见[运行说明](docs/RUNNING.md)。在根目录执行：

```powershell
python run_project.py list
python run_project.py verify
python -m unittest discover -s tests -v
python run_project.py smoke --experiment E4
```

评估已有权重，仅需完整验证集；官方文件名模式须在数据根目录提供已校验的官方 devkit：

```powershell
git lfs pull --include="data/experiment-worktrees/e4/resnet18_baseline_package/runs/E4/last.pt"
python run_project.py evaluate --experiment E4 --data "D:/imagenet-root" --validation-layout official --device cpu --out "outputs/E4_review.json"
```

训练命令（复现已有设置时使用，原数据布局和环境校验要求见运行说明）：

```powershell
python run_project.py train --experiment E4 --data "D:/imagenet-root" --operator "实际执行人" --run-dir "outputs/E4_reproduction"
python run_project.py resume --experiment E4 --data "D:/imagenet-root" --operator "实际执行人" --run-dir "outputs/E4_reproduction"
```

将 E4 换成 B0、E1、E2、E3 可使用相应配置。默认评估整份验证集，输出保护不允许覆盖原始证据。只读汇总命令 `python run_project.py summary --figures` 可重建总表与图表。

## 目录导航

```text
run_project.py                 最终统一入口
configs/                       B0、E1、E2、E3、E4 五份正式配置
submission/                    路由、溯源校验与汇总工具
results/                       总实验表、曲线统计、三张对照图
docs/                          运行说明、结果分析、分支说明
records/B0/                    原始 B0 训练结果
records/cross_reviews/          四项完整验证集核验记录
resnet18_baseline_package/      B0 历史训练来源与运行产物
data/experiment-worktrees/      E1–E4 历史来源、训练日志及权重
tests/                         最终入口与结果一致性测试
```

`data/experiment-worktrees/` 是普通 Git 目录，名称沿用历史布局，不需要创建额外 Git worktree。保留这些路径和训练源码字节是为了 checkpoint 来源摘要和 E1/E2 的相对路径校验；它们的旧菜单不作为最终受支持入口。提交及阅读优先从本 README 和 run_project.py 开始。

## 模型、来源与权重

实际调用 Transformers 4.46.3 的 `ResNetForImageClassification` 与 `ResNetConfig`，配置来自 [microsoft/resnet-18](https://huggingface.co/microsoft/resnet-18)；不加载预训练权重。torchvision 提供数据工具，不是本组实际模型构造器。

- [固定版本模型实现](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/resnet/modeling_resnet.py)
- [代码来源说明](resnet18_baseline_package/SOURCE.md)
- [Transformers 许可证](resnet18_baseline_package/LICENSES/transformers_LICENSE.txt)
- [torchvision 许可证](resnet18_baseline_package/LICENSES/torchvision_LICENSE.txt)

权重由 Git LFS 管理，SHA-256 见 [MODEL_SHA256SUMS.txt](MODEL_SHA256SUMS.txt)。ImageNet 数据、Python 环境和新运行输出不提交。原始训练记录与核验日志保留各自运行时的环境和绝对路径。

## 提交范围

课程提交推荐 main 分支的仓库链接；四个方向分支保留贡献历史，角色见分支说明。代码、运行说明、总实验表、结果分析和已有核验记录均在仓库内。10分钟课堂讲解与排练由小组按实际课程安排完成，仓库不将尚未进行的现场汇报记作已完成。
