# ResNet-18 baseline 本地训练包

为课程项目的首个baseline实验准备，目标设备为RTX 4070 Ti 12GB。**先阅读 [先看这里.md](先看这里.md)**，按顺序检查环境、数据和少量批次，再启动正式训练。本包不包含改进组结果或课程汇报材料。

## 模型与训练原则

模型使用 [microsoft/resnet-18](https://huggingface.co/microsoft/resnet-18) 对应的 Transformers ResNetForImageClassification 实现。源配置已保存在 `model_config.json`，由构造函数随机初始化；没有`from_pretrained`调用，没有模型权重下载。依赖安装完后可离线构建模型。

残差层深度[2,2,2,2]，通道[64,128,256,512]，1000类输出，参数量11689512。源预处理配置另存于 `source_preprocessor_config.json`。基线训练只使用随机裁剪和水平翻转，不提前加入四位成员拟研究的颜色扰动、擦除、标签平滑或Dropout。

代码来源、配置摘要和许可证见 [SOURCE.md](SOURCE.md)。不能直接拿HF已训练权重的成绩代替本组baseline。

## 默认实验配方

| 项目 | 配置 |
|---|---|
| 训练规模 | 每类100张，固定subset_seed=31415，共100000张 |
| 验证规模 | 完整50000张，1000类、每类50张 |
| 输入与评估 | 训练224随机裁剪；验证短边256后中心裁剪224；bicubic插值 |
| 优化器 | SGD，lr0.025，momentum0.9，weight decay0.0001 |
| 批量与精度 | batch64，CUDA训练开启AMP，验证为FP32 |
| 训练预算 | 90轮，StepLR每30轮乘0.1，seed2026 |
| 主结果 | 最后一轮checkpoint，不挑验证集最高的一轮 |

配置在 `config_baseline.json`。`train_per_class=0`使用现有全部训练图片，并记录真实数量；仅当数量一致时标注full_by_count，这仍不是图像内容完整性的证明。每类样本不足默认值时需统一调整，不会自动更换训练规模。224/256可全组统一改为160/184。batch64是未实测的起步值，发生OOM后须新建实验并同步调整全组对照配置。

## 环境

建议Python3.12。固定主依赖PyTorch2.5.1、torchvision0.20.1、transformers4.46.3；其他依赖见requirements.txt。Windows可直接运行 `install_windows_gpu.bat`，会在本目录创建`.venv`并安装CUDA12.1 wheels，驱动须兼容；不会安装驱动或下载训练数据。

手动安装GPU环境（在新建/已激活的虚拟环境中执行）：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python run_baseline.py doctor
```

如果当前环境已是CPU版或其他版本，建议新建环境；Windows安装脚本会强制重装正确GPU配对。CPU测试可将index-url换为`https://download.pytorch.org/whl/cpu`。无需另外安装独立CUDA Toolkit来运行这些预编译wheel，但必须有兼容的NVIDIA驱动。

## 运行入口

VS Code选择正确解释器后，直接运行 `run_baseline.py`进入中文菜单。Windows也可双击`start_windows.bat`。Linux用户手动选择`.venv/bin/python`，本包VS Code默认解释器路径按Windows设置。

命令行等价操作：

```bash
# 本机目录与实际执行人（示例路径，需要替换；不写入Git）
python run_baseline.py configure --data "D:/datasets/imagenet" --operator "实际成员姓名"

# 环境、数据和图像检查（不训练）
python run_baseline.py doctor
python run_baseline.py check
python run_baseline.py check --full-audit

# 无数据的人工图像闭环测试，以及真实数据少量批次测试
python run_baseline.py smoke
python run_baseline.py real-smoke

# 源码需要已提交且工作区干净；先测2轮，再恢复原90轮计划
python run_baseline.py train --stop-after 2
python run_baseline.py resume

# 也可直接完整训练，默认不覆盖非空输出目录
python run_baseline.py train

# 独立加载最后一轮，评估完整验证集
python run_baseline.py eval
```

`--stop-after 2`仅暂停，不改变配置中的总轮数与学习率计划；不要改成`--epochs 2`。正式训练如果没有CUDA会停止；确实需要CPU正式训练可显式加`--allow-cpu`，但通常耗时很长。人工测试始终标记为非正式实验。

可使用`--config 路径`、`--data 路径`、`--operator 姓名`指定配置/数据/执行人；`train`与`resume`的`--out`为实验目录，`eval`的`--out`为JSON输出文件。默认独立评估加载`runs/baseline/last.pt`，自定义训练目录后请相应传入`--checkpoint`。

## 数据格式

```text
imagenet/
  train/n01440764/*.JPEG
  ...
  val/n01440764/*.JPEG
  ...
```

按类整理的WNID目录可直接读取；训练和验证类别必须一一对应。原始归档可通过`python run_baseline.py prepare --data 数据根目录 --split all`调用torchvision官方解析器整理。需已有官方训练tar、验证tar和devkit，不会联网下载。已整理数据无需运行prepare。

当前不自动转换HF Parquet、数字标签目录或缺少官方标签的验证散图。发现这类格式先核实来源和映射。数据清单SHA256覆盖相对路径、类别索引和文件大小，**不等于图片字节的哈希**。`check --full-audit`检查所选训练图和全部验证图能否解码，不能证明数据来自官方原始归档。

## 输出与可复现性

默认输出在`runs/baseline/`：

- `last.pt`：最后完整epoch的模型、优化器、调度器、AMP状态、历史和来源。
- `final_model_state.pt`：完成总轮数后导出的模型参数及来源，不用于续训。
- `metadata.json`、`effective_recipe.json`：实际配置、数据规模、执行人、硬件/版本、代码commit及源文件SHA256。
- `train_manifest.json`：固定训练子集的相对路径/标签/大小清单。
- `history.csv`、`experiment_record.csv`、`result.json`：真实日志与指标。
- `curves.png`、`console.log`：训练曲线与进度记录。
- `independent_eval.json`：单独执行eval后生成的完整验证结果。

`result.json`中的`status=complete`表示完成配置预算，`partial`表示中途暂停；还需检查`formal=true`和验证图数量50000。子集训练结果不能冒充完整训练复现。训练时长为每轮训练和验证之和，不含初始扫描及checkpoint写入；实际租卡/用机墙钟时间会更长。

程序按epoch播种，固定软件环境下可复现轮边界续训；跨GPU/系统不保证逐位相同。续训拒绝更换配方、数据清单、源代码或核心依赖版本。新commit若仅改了说明文档且源代码摘要相同，可以续训并记录新事件。checkpoint使用torch.load恢复优化器，仅加载本组可信文件。

## Git与团队后续

在本目录初始化Git或将源码整合进课程仓库，使用实际成员身份提交。正式运行要求干净commit，本包不自带`.git`、不会自动替成员提交或推送。`runs/`、数据、权重、虚拟环境和本机路径设置已加入`.gitignore`。

训练与独立复核完成后，将配置、指标JSON、CSV、曲线和复核记录等小文件复制到`records/B0/`再提交Git；不要只将结果留在被忽略的runs目录。模型权重与完整清单另存，保留位置和摘要。

基线由蔡毓林牵头，实际使用电脑的成员填写operator。后续颜色扰动、随机擦除、标签平滑和Dropout对照都必须沿用这次冻结的数据清单、初始化规则、预算和评估协议，分别重新初始化训练；不要额外续训这个baseline后与其直接比较。

## 验证范围

测试命令：`python -m unittest discover -s tests -v`；完整人工图像训练/续训/评估：`python run_baseline.py smoke`。本包测试证据见`VALIDATION.json`，它只证明相应环境中的工程检查，不是ImageNet精度。真实4070 Ti、CUDA/AMP和真实数据仍需在执行电脑上检查。
