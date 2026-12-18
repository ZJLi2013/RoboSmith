# RoboSmith

**构建让机器人在交互中学习的仿真世界。** · [English](README.md)

RoboSmith 的长期方向是 **Agentic Simulation**：让 AI 智能体构建可交互的世界，检验仿真能否预测机器人换一种动作后的结果，再根据学习需求改进环境。每项研究都应留下可复测的交互模型、验证动作、参考结果和失效条件。

## 当前课题：根据失败生成练习

机器人抓空后仍在拉抽屉。让它针对这种失败练习，能否让它在陌生厨房里学会补救？我们计划在相同总算力预算下，与人工任务、随机扰动比较未见场景的首试成功率。

[研究设计](docs/design.md)从 Eden 的 RoboCasa365 厨房中选一个抽屉，计划接入 Fast-RUA。**当前开发版只检查场景描述、读出关节行程**，尚未验证机器人执行或训练收益。

## 运行第一个检查

需要 Python 3.10 或更新版本，无需 GPU。在仓库根目录运行：

```sh
python -m pip install -e ".[dev]"
python -m pytest tests -q
curl -fsSL https://huggingface.co/datasets/Kashu7100/eden_robocasa365/resolve/0d70097b8c86e00ed04666a4ec59e2b1d98cb935/layout001__style001/kitchen_scene.xml | python -m robotsmith.drawer --xml -
```

Windows PowerShell 请用 `curl.exe`。目标滑轨的声明范围为 `[-0.6, 0.0]` 米。已有文件可用 `--xml kitchen_scene.xml`。若已安装 [Eden](https://github.com/embodied-ai-nexus/Eden)，也可运行 `python -m robotsmith.drawer --eden`，直接从 `Robocasa365Layout001Empty` 预设取资产并核对关节名。预设下载的资产版本可能不同。

在命令后追加 `--qpos 0 -0.2 -0.01` 可试算一组**合成样本**。滑轨距上限最远 0.2 米，最后为 0.01 米。仅凭行程无法证明抓住把手或完成取物。

## 桌面原型

[旧版代码和演示](https://github.com/ZJLi2013/RoboSmith/tree/91083ab9372c11627dc685821f57abf602b664a9)保留 Genesis 桌面场景、YAML、资产下载、Inspect Robots 评测和 LeRobot 导出。复现时请使用旧版的独立环境和说明。研究分支不再附带这些接口和资产。

[贡献指南](CONTRIBUTING.md) · [变更记录](CHANGELOG.md) · [Apache-2.0](LICENSE)
