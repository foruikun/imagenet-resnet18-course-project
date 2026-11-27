# 模型与训练代码来源

用户指定模型：https://huggingface.co/microsoft/resnet-18

模型页面注明其权重已经在ImageNet-1K上训练。本包只使用其架构配置，**不下载或加载该权重**。

## 上游配置快照

`model_config.json`来自该仓库公开config.json；`source_preprocessor_config.json`来自其preprocessor_config.json，捕获日期2026-11-26。具体SHA256见`SOURCE_SNAPSHOT.json`。快照按字节固定，不声称会随远程main更新。

- https://huggingface.co/microsoft/resnet-18/resolve/main/config.json
- https://huggingface.co/microsoft/resnet-18/resolve/main/preprocessor_config.json

## 实现依赖

- Hugging Face Transformers 4.46.3，Apache-2.0；调用其`ResNetForImageClassification`与`ResNetConfig`，没有复制其模型实现源文件。
- https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/resnet/modeling_resnet.py
- https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/resnet/configuration_resnet.py
- https://github.com/huggingface/transformers/blob/v4.46.3/LICENSE
- torchvision 0.20.1，BSD-3-Clause；使用ImageFolder、预处理、官方原始归档解析器。
- https://github.com/pytorch/vision/blob/v0.20.1/LICENSE

## 本包自行组织的部分

本地随机初始化入口；固定训练子集与类别检查；SGD/StepLR训练循环；断点续训；完整验证集独立评估；代码/配置/数据来源记录；CSV/JSON及曲线导出；Windows环境安装及VS Code入口；CPU功能和闭环检查。

配方参照成熟ResNet训练方法，但不是上游预训练权重训练过程的逐项复刻。HF与torchvision实现、初始化、单卡BatchNorm、子集规模及batch设置可能造成差异，必须报告本组实测结果和限制。
