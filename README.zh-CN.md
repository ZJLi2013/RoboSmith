# RoboSmith

**构建让机器人在交互中学习的仿真世界。** · [English](README.md)

RoboSmith 的长期方向是 **Agentic Simulation**：让 AI 智能体构建可交互的世界，检验仿真能否预测机器人换一种动作后的结果，再根据学习需求改进环境。每项研究都应留下可复测的交互模型、验证动作、参考结果和失效条件。

## 产品路线

- **v0.2 · 基础框架**：在 Genesis + hipRT 上复用 Eden 的场景、控制和记录能力。用未参与建模的动作对照独立参考，找出仿真在哪些条件下会误判成败，支持离线复判。
- **v0.3 · Agentic Environment Generation**：智能体根据学习需求生成环境和任务，按用途检查候选，记录验证范围，再根据执行反馈改进练习。

**当前开发版支持经 hipRT 渲染 Eden 厨房、从显式初态构建与修改环境，以及从同一初态执行动作并记录带单位和来源的响应。** 任务复判与外部策略接入尚未实现，完整框架按[产品架构与版本验收](docs/architecture.md)交付。

## 每个版本交付什么

- **Framework**：可安装的 Python 包，用于构建、修改、运行和检验环境。
- **Agents**：供现有 Coding Agent 使用的工具、Skills 和工作流。
- **Environments**：可执行、带版本的环境与任务，附参考动作、判定依据和已知限制。
- **Research**：可复现的基线、评测协议与研究报告；有论文时链接对应版本和复现包。

[版本验收目标](docs/acceptance.md)

## 研究课题：根据失败生成练习

机器人抓空后仍在拉抽屉。针对这类失败生成练习，能否让它在陌生厨房里学会补救？如果仿真有时把抓偏也算成成功，额外筛选练习是否值得？

[研究设计](docs/design.md)以 RoboCasa365 厨房为首个应用场景，计划接入 Fast-RUA。已有实现、适配限制和研究对照见[社区工作与复用选择](docs/related-work.md)。

## 运行第一个检查

需要 Python 3.10 或更新版本，无需 GPU。在仓库根目录运行：

```sh
python -m pip install -e ".[dev]"
python -m pytest tests -q
curl -fsSL https://huggingface.co/datasets/Kashu7100/eden_robocasa365/resolve/0d70097b8c86e00ed04666a4ec59e2b1d98cb935/layout001__style001/kitchen_scene.xml | python -m robotsmith.drawer --xml -
```

Windows PowerShell 请用 `curl.exe`。目标滑轨的声明范围为 `[-0.6, 0.0]` 米。已有文件可用 `--xml kitchen_scene.xml`。若已安装 [Eden](https://github.com/embodied-ai-nexus/Eden)，也可运行 `python -m robotsmith.drawer --eden`，直接从 `Robocasa365Layout001Empty` 预设取资产并核对关节名。预设下载的资产版本可能不同。

在命令后追加 `--qpos 0 -0.2 -0.01` 可试算一组**合成样本**。滑轨距上限最远 0.2 米，最后为 0.01 米。仅凭行程无法证明抓住把手或完成取物。

## 用 hipRT 渲染 Eden 厨房

需要 ROCm GPU（已在 MI325X、ROCm 7.2.4、Python 3.12 上验证）和一份 hipRT_render checkout（尚未公开）。先装平台的 ROCm torch，再装本包的 `sim` extra：

```sh
python -m venv venv && source venv/bin/activate
R=https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.4
pip install --no-deps "$R/torch-2.11.0%2Brocm7.2.4.lw.git5fbd98f3-cp312-cp312-linux_x86_64.whl" \
  "$R/triton-3.7.0%2Brocm7.2.4.gitb4e20bbe-cp312-cp312-linux_x86_64.whl" \
  "$R/torchvision-0.26.0%2Brocm7.2.4.git3d50b215-cp312-cp312-linux_x86_64.whl"
pip freeze | grep -E '^(torch|torchvision|triton) @' > torch.txt
PIP_CONSTRAINT=torch.txt pip install "robotsmith[sim]"     # 源码目录中用 ".[sim]"
bash scripts/setup/hiprt.sh /path/to/hipRT_render           # 首次从源码构建 HIPRT
source /path/to/hipRT_render/robosmith-hiprt.env
```

约束文件防止依赖把 ROCm torch 换成 CUDA 版本。`hiprt.sh` 只写 checkout 内的 `third_party/`、`.torch_ext/` 和 env 文件；每个环境用自己的 checkout。

```python
from robotsmith import environments as envs

state = envs.drawer_initial_state()                  # 抽屉案例：方块在关闭的顶层抽屉里
variant, change = envs.vary(state, "objects.cube.pos", (0.52, 0.48, 0.762))
variant.save("variant.json")                         # 之后用 envs.InitialState.load(...) 重建

built = envs.build(variant)                          # 一个进程建一个环境
print(built.check().valid)                           # 静置 1 s，位置误差 ≤ 2 mm，资产摘要相符
rgb = built.env.get_camera("overview").render_rgb()  # (1, 400, 640, 3) uint8，由 hipRT 绘制
```

包负责在 GPU 上启动 Genesis，并把环境里的每个相机绑定到 hipRT，`render_rgb`、录像和相机观测都是相机当前位姿下的 hipRT 帧。不提供深度、分割和法线。首帧包含场景绑定，首次使用还会编译 bridge（约两分钟）。未 source env 文件时，`render_rgb` 抛出 `HiprtUnavailable`，不会改用其他渲染器。

从构建好的环境执行一组动作，只凭文件读回响应：

```python
from robotsmith import drawer, environments as envs, interactions

built = envs.build(envs.drawer_initial_state())
interactions.run(built, drawer.TAKE_OUT, "take_out-1")   # 先核对初态；drawer.OPEN_CLOSE 是对照动作
rec = interactions.load("take_out-1")                    # trajectory.npz + recording.json，每个字段带单位和来源
print(drawer.responses(rec))                             # 开度峰值与终值 [m]、方块位移 [m]、接触
```

`TAKE_OUT` 拉开顶层抽屉、把方块放到台面再关回；`OPEN_CLOSE` 以同样方式开关抽屉。两者都读取仿真里的把手与方块位姿，都不带成功标签。

## 桌面原型

[旧版代码和演示](https://github.com/ZJLi2013/RoboSmith/tree/91083ab9372c11627dc685821f57abf602b664a9)保留 Genesis 桌面场景、YAML、资产下载、Inspect Robots 评测和 LeRobot 导出。复现时请使用旧版的独立环境和说明。研究分支不再附带这些接口和资产。

[贡献指南](CONTRIBUTING.md) · [变更记录](CHANGELOG.md) · [Apache-2.0](LICENSE)
