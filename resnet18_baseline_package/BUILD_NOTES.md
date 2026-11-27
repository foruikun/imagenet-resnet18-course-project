# 交付范围与制作记录

本包只交付baseline工程与操作说明，不包含结果报告或汇报稿。执行人需使用自己的电脑/真实数据完成检查、正式训练和Git记录。

当前CPU测试包括：HF架构/参数量、无预训练加载、160/224输入前向反向、Top-k、固定子集、类别和验证数量检查、配置合法性；人工图像训练/保存/续训/独立评估、CSV/JSON/曲线、Windows双worker、拒绝更改配置/代码/验证清单，以及拒绝将人工测试当正式结果。实际机器证据见VALIDATION.json。

RTX 4070 Ti 12GB显存、CUDA/AMP、真实ImageNet数据和Windows双击安装过程未在制作机器上完成验证。GPU安装脚本不安装驱动；正式运行前在执行电脑上通过doctor和真实图片测试，再做2轮测速。

Skill：brainstorming用于在既有授权下确定基线方案；writing-plans用于实施步骤；agent-reach用于来源路由核对（CLI不可用，实际使用web及只下载公开配置的HTTP请求）；test-driven-development用于先写并运行缺失实现的失败测试后实现；verification-before-completion用于运行检查后才标记通过。没有使用报告、演示或图像生成技能，没有派出子代理。

制作时沿用本聊天已读取的课程要求：自行训练基线、完整验证集、指标和Git记录；不是HF预训练权重评估。正式数据、GPU和Git贡献不在本包内虚构。
