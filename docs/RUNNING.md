# 环境、数据与运行说明

从仓库根目录执行下列命令。推荐 Python 3.12。`run_project.py` 是最终支持入口，仅接受 B0、E1、E2、E3、E4。

## 1. 克隆与依赖

```powershell
git lfs install
git clone https://github.com/foruikun/imagenet-resnet18-course-project.git
cd imagenet-resnet18-course-project
python -m venv .venv
.venv\Scripts\Activate.ps1
```

CPU 仅用于加载、测试与评估：

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

原正式训练环境使用 CUDA 12.1 的 PyTorch 构建与 RTX 4070 Ti 12GB：

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Linux 激活环境用 `source .venv/bin/activate`；其他命令相同。正式对照训练沿用原版本和设备校验，不能把换设备/换配方的训练混入已有实验表。

## 2. 不需要数据的检查

```powershell
python run_project.py list
python run_project.py verify
python -m unittest discover -s tests -v
python run_project.py smoke --experiment E4
```

`verify` 核查五组正式记录、固定条件和原源码文件摘要；`smoke` 是人工图像结构测试，不训练，也不产生正式 ImageNet 指标。

## 3. 权重

权重通过 Git LFS 保存。默认 `last.pt` 是第90轮模型；`final_model_state.pt` 是同轮模型参数，非另一组实验。

| 实验 | 默认 last.pt 路径 |
|---|---|
| B0 | `resnet18_baseline_package/runs/baseline/last.pt` |
| E1 | `data/experiment-worktrees/e1/resnet18_baseline_package/runs/E1/last.pt` |
| E2 | `data/experiment-worktrees/e2/resnet18_baseline_package/runs/E2/last.pt` |
| E3 | `data/experiment-worktrees/e3/resnet18_baseline_package/runs/E3/last.pt` |
| E4 | `data/experiment-worktrees/e4/resnet18_baseline_package/runs/E4/last.pt` |

获取全部 LFS 权重：`git lfs pull`。仅评估一组时可按上表路径缩小下载范围，例如：

```powershell
git lfs pull --include="data/experiment-worktrees/e4/resnet18_baseline_package/runs/E4/last.pt"
```

SHA-256 清单见根目录 `MODEL_SHA256SUMS.txt`。最终入口会识别未下载的 LFS 指针、核对历史权重摘要及来源文件、严格加载模型，实验编号不匹配时拒绝运行。只加载可信来源的 checkpoint。

## 4. 数据

ImageNet 数据不随 Git 仓库提交。按[官方渠道](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)及适用访问条件获取数据，整理为：

```text
imagenet-root/
  train/n01440764/图片...
  train/其他999类/图片...
  val/n01440764/50张图片...
  val/其他999类/每类50张...
```

只做评估不需要 train。类别目录必须是官方 WNID，不能直接猜测数字目录的类别含义。正式验证要求1000类、每类50张。

历史训练使用 Parquet 原始图像字节导出后的文件名；固定训练子集由每类100张、种子31415产生。原转换信息见 `records/B0/conversion_report.json`，选择清单见 B0 运行目录的 `train_manifest.json`。数据目录可用1,281,167张训练图片，但正式训练只用了100,000张。要复现已有的受控训练，须使用相同的原始导出布局及清单；换成官方训练文件名后，即使种子相同也未必选到同一批图片。

### 原验证清单模式

默认 `--validation-layout original`：要求验证文件相对路径、类别和文件大小清单与 checkpoint 元数据相符。保持原始导出目录可直接使用。

### 官方验证文件名模式

官方 `ILSVRC2012_img_val.tar` MD5 为 `29b22e2961454d5413ddabcf34fc5622`。解包后的官方文件名为 `ILSVRC2012_val_00000001.JPEG` 等。

将 `ILSVRC2012_devkit_t12.tar.gz` 放在数据根目录，其 MD5 必须为 `fa75699e90414af021442c21a62c3abf`。如需整理已有原始包，可调用 torchvision 官方解析器（需要 scipy 和足够磁盘空间）：

```powershell
python -c "from torchvision.datasets import ImageNet; d=ImageNet(r'D:/imagenet-root',split='val'); print(len(d))"
```

此模式的文件名与历史导出清单不同，须显式传 `--validation-layout official`。最终入口核对 devkit 校验值，并逐张检查官方编号、WNID标签和完整性；不会静默略过原清单差异。

## 5. 独立评估

原导出验证目录：

```powershell
python run_project.py evaluate --experiment E4 --data "D:/imagenet-root" --device cpu --out "outputs/E4_review.json"
```

官方文件名与 devkit：

```powershell
python run_project.py evaluate --experiment E4 --data "D:/imagenet-root" --validation-layout official --device cpu --out "outputs/E4_review.json"
```

将 E4 换为 B0、E1、E2、E3 即可逐组评估。GPU 可使用 `--device cuda`；默认 auto 自动选可用 CUDA，否则 CPU。`--checkpoint "其他位置/last.pt"` 可显式指定可信权重。一个命令评估一组，批量执行时按顺序运行。

输出包含 Top-1、Top-5、普通验证交叉熵、实际评估图片数、模型轮次、权重与来源摘要、运行环境、数据清单及布局模式。默认写入 `outputs/实验名/时间戳.json`；已有文件或归档证据路径会被拒绝覆盖。

迁移到新机器后，可先在同一完整验证数据上运行少量图片测试：

```powershell
python run_project.py evaluate --experiment E4 --data "D:/imagenet-root" --validation-layout official --device cpu --smoke-images 8 --out "outputs/E4_migration_smoke.json"
```

带 `--smoke-images` 的结果固定标为 `formal=false`、`scope=smoke_only`，不得计入正式结果表；最终指标仍须对完整50000张评估。

## 6. 训练与续训

本组已有 B0 和四项正式实验，无需为了生成提交材料重新训练。以下用于在原数据布局与设备条件下复现；须在干净且已提交的 Git 仓库中运行，并如实填写实际操作者。

```powershell
python run_project.py train --experiment B0 --data "D:/imagenet-root" --operator "实际执行人" --run-dir "outputs/B0_reproduction"
python run_project.py train --experiment E1 --data "D:/imagenet-root" --operator "实际执行人" --run-dir "outputs/E1_reproduction"
python run_project.py train --experiment E2 --data "D:/imagenet-root" --operator "实际执行人" --run-dir "outputs/E2_reproduction"
python run_project.py train --experiment E3 --data "D:/imagenet-root" --operator "实际执行人" --run-dir "outputs/E3_reproduction"
python run_project.py train --experiment E4 --data "D:/imagenet-root" --operator "实际执行人" --run-dir "outputs/E4_reproduction"
```

顺序执行，不要并行启动多次训练。各组独立随机初始化，未在已有 B0 权重上追加训练作为对照。正式配方取自 `configs/B0.json` 至 `configs/E4.json`，内容与既有训练配方一致。现有改进实现会核对冻结的原 B0 数据、配方和训练环境；如改变数据源/子集，需要另建并审核整套对照，不能沿用本组原结果声称是同一实验。

续训使用同一输出目录：

```powershell
python run_project.py resume --experiment E4 --data "D:/imagenet-root" --operator "实际执行人" --run-dir "outputs/E4_reproduction"
```

训练输出包括 last.pt、最终模型参数、逐轮 history.csv、result.json、metadata.json、配置和曲线。训练入口仍委托原实现，以保持断点状态和来源校验逻辑。

## 7. 总表与图表

```powershell
python run_project.py summary --figures
```

此命令只读取已归档记录，重建 `results/` 的 CSV、JSON、Markdown 总表、曲线统计和三张 PNG；不执行训练或模型评估。原始记录不被改写。

## 8. 历史包与最终入口的边界

旧包保留训练来源文件的字节、包名和相对路径，供 checkpoint 溯源使用。其内部仍可能出现历史兼容实验 ID、旧菜单或未使用的辅助模块；未运行的消融 JSON 已删除，不再作为最终受支持实验。以顶层 `run_project.py` 与本说明为准，避免直接进入旧菜单。

### 校验清单与自定义权重

包级交付清单基于 Git blob 中的规范字节生成；Windows检出的CRLF仅作CRLF→LF归一化后核验，原始权重仍按二进制SHA-256精确比较。`python run_project.py verify` 同时核查来源文件与交付清单。自定义重训权重必须与归档的完整来源文件集合及固定配方一致；未出现在权重清单中的文件会标记为 `custom_weight_not_archived_result`，不得冒充原始归档指标。评估输出使用独占创建，运行期间出现同名结果也不会覆盖。
