# 机器人仿真：社区工作与复用选择

v0.2 优先沿用 Eden 的执行能力和现有评测工具。v0.3 优先借鉴已有的任务生成、失败诊断和反馈修订方法。能直接满足[版本验收](architecture.md)的实现可以原样使用；只有具体案例暴露出缺口时才补代码。

调研时间：2026-12-18。源码链接用于定位接口，仓库说明和论文用于了解方法与作者报告的结果。列入本文不代表已在 Genesis + hipRT 上运行，论文也不代表完整代码已发布。引入代码、数据或资产前分别核对版本、许可和依赖。

## v0.2：在 Eden 上先复用什么

以下按 [Eden 9681eb3](https://github.com/embodied-ai-nexus/Eden/tree/9681eb366d1acca816638ab38338dd5d8fa1ed2b) 核对。尤其注意 [Eden PR #89](https://github.com/embodied-ai-nexus/Eden/pull/89) 在 12 月 17 日才合入，`v0.1.2` 和 `v0.1.3` 标签下均未找到同路径的 `stage_replay.py`。选依赖版本时要检查实际接口，不能按主线文档推断已安装版本。

| 需求 | 已有实现 | 接入时要核对 |
|---|---|---|
| 环境构建与变化 | [RoboCasa365 厨房预设](https://github.com/embodied-ai-nexus/Eden/blob/9681eb3/eden/options/scenes/robocasa365/base.py)、[LIBERO 任务配置](https://github.com/embodied-ai-nexus/Eden/blob/9681eb3/eden/tasks/libero/config.py) | 资产版本、关节名称、坐标系、实际重置状态和可达性 |
| 任务判定 | [LIBERO 物体和关节谓词](https://github.com/embodied-ai-nexus/Eden/blob/9681eb3/eden/tasks/libero/custom_terms/metrics.py) | 是否涵盖释放、支撑、稳定时间窗；移植后的谓词与原任务是否一致 |
| 记录与诊断 | [RecorderManager](https://github.com/embodied-ai-nexus/Eden/blob/9681eb3/eden/managers/recorder_manager.py)、[StageDiagnosticRecorder](https://github.com/embodied-ai-nexus/Eden/blob/9681eb3/eden/utils/stage_replay.py) | 利用实体状态、接触对和失败窗口；离线改判需要原始观测，单个成功标签不够 |
| 动作对照 | [replay_visual 与 reexecute_stage](https://github.com/embodied-ai-nexus/Eden/blob/9681eb3/eden/utils/stage_replay.py) | 前者回放姿态，后者恢复起点并重新运行控制器与求解器。该版本物理覆盖参数支持摩擦，其他改动需核对 |
| 示范与外部接入 | [脚本示范](https://github.com/embodied-ai-nexus/Eden/blob/9681eb3/eden/extensions/scripted_demos/generate.py)、[OpenPI WebSocket](https://github.com/embodied-ai-nexus/Eden/blob/9681eb3/eden/extensions/policies/pi/policy.py) | 区分参考动作可用的仿真状态与策略能看到的观测；检查工具语义和动作频率 |

运行环境单独验收：确认 Genesis 相机实际经 hipRT 出图。能加载 Eden 预设、保存录像或导入渲染模块都不能证明这一点。若要更换机器人或末端，可先对照同样基于 Genesis 的 [DexSuite](https://dexsuiteorg.github.io/)，再决定适配范围。

## v0.3：从任务生成到失败驱动练习

| 工作 | 可借鉴的做法 | 适用范围 |
|---|---|---|
| [CoDA](https://arxiv.org/abs/2610.22362) | 诊断策略失败，生成环境与训练程序，用学习进度决定重访哪些困难 | 最接近失败驱动练习。论文有按接纳环境数匹配的对照；比较总成本时还要计入生成和审核。未核实完整官方实现 |
| [AgenticTask](https://arxiv.org/abs/2611.26046) | 在 RoboCasa 上复用物体、部件、初态与完成条件的绑定，按检查反馈修订 | 作者报告保存 16,450 个实例，执行智能体完成约 38% 的受测任务。构建量、物理检查和策略成功率要分开报告 |
| [SEPA-Eval](https://github.com/Alchedata/sia-physicalAI-eval) | 聚类失败轨迹，改变姿态、干扰物或指令，筛选并回放 LIBERO 变体 | 可借鉴困难样本生成；扩大评测集不能直接证明训练有效 |
| [GenSim](https://github.com/liruiw/GenSim)、[GenSim2](https://github.com/GenSim2/GenSim2) | 生成任务代码，配合脚本专家、求解器和示范检查可解性 | 验证至少有一种可行解；另用近似失败检查误判 |
| [Gym-Anything for Robotics](https://github.com/gym-anything/robotics) | 将仿真构建和独立审计分开，用合法动作寻找缺陷 | 借鉴逐场景报告和对抗检查；RoboWorld 的渲染依赖需单独评估 |
| [RoboUniverse-10K](https://github.com/Einsia/RoboUniverse-10K) | 从视频构建环境，评测时分离观测、执行和判定 | 公开入口可参考独立判分与基础设施异常处理；评测入口不等于完整生成管线 |
| [MetaGenSim](https://arxiv.org/abs/2610.19479)、[SimScale](https://github.com/ARISE-Initiative/simscale) | 分别优化生成参数分布、跨几何扩增示范 | 有少量示范时可比较参数选择与几何变化的贡献 |

可先沿用上游生成器和检查规则，再用同一批候选比较是否值得追加交互检验。生成数量、可解率、判定可信度和未见场景学习收益分别回答不同问题。

## Real2Sim：按输入选择来源

| 已有输入 | 候选来源 | 适合复用的产物与限制 |
|---|---|---|
| 单张 RGB 图 | [RoboSnap](https://github.com/robosnap/robosnap) | 分割、几何资产和场景组装；调研时 README 仍将评测代码与 DROID-Sim 标为待发布 |
| 机器人操作录像 | [Agentic Real2Sim](https://github.com/agentic-real2sim/agentic_real2sim) | 场景重建、姿态对齐、MuJoCo 交互优化。可先保留原后端输出作为对照 |
| 人类示范视频 | [Video to Data](https://github.com/nvidia-isaac/video_to_data) | 手部重定向和示范生成；需考虑标定、手部模型与 Isaac Lab 依赖 |
| 照片和环绕视频 | [Real2Worlds2Real](https://github.com/real2worlds2real/real2worlds2real) | 从一次采集构建孪生，再生成任务相关变体；变化后的物理响应需重新核对 |
| 3D / 4D 采集 | [SceneAgent](https://arxiv.org/abs/2610.34745)、[Genie Sim](https://github.com/AgibotTech/genie_sim) | 参考编码智能体在仿真中自查修复、场景与评测配置生成；不假设能直接导入 Genesis |

只需要参考时，可以读取原后端的动作和观测记录。确需在 Genesis 执行时，再转换几何、关节和碰撞配置；核对坐标、质量、接触材质、控制周期和末端轨迹。视觉相似无法替代这些检查。

## 怎样判断交互是否可信

1. **场景能否运行？** [Real2SimLab / Video2World](https://real2simhub.github.io/Real2SimLab/benchmarks/video2world/) 已有构建、功能、几何和动力学评分。优先复用原评分器及参考包，保留版本和分项结果。
2. **机器人是否执行了可比的动作？** [SIMPLER SysID](https://github.com/simpler-env/SimplerEnv/blob/main/tools/sysid/sysid.py) 回放示范并用末端位姿误差校准刚度与阻尼。换机械臂时需核对控制模式，不能仅比较指令数值。
3. **动作稍有变化，成败边界还一致吗？** [LIBERO-SelfTest](https://github.com/ershiyidian/libero-selftest) 提供接触扰动和恢复轨迹，可借用动作设计。[TwinWM](https://arxiv.org/abs/2612.08422) 用孪生提供反事实动作监督；检验孪生本身时仍需独立参考。
4. **仿真能预测策略排序吗？** [PolaRiS](https://polaris-evals.github.io/) 和 [Yubi](https://github.com/airoa-org/yubi-real2sim) 对照真实与仿真评测。即使总体排序一致，特定抓取偏移仍可能被误判。
5. **这些反例值得用于学习吗？** [The Right Kind of Wrong](https://rightkindofwrong.github.io/paper.pdf) 比较不同来源的失败数据对奖励学习的价值。可借鉴固定成功示范、评测集与采集预算的设计。

例如，重建抽屉可以在中心抓取时预测正确，却在抓取位置稍高时仍预测成功。此时保留两侧动作、接触和位移，说明哪些条件可比较、哪里开始分歧。是否修订碰撞几何、补采观测或继续使用已有练习，取决于[研究问题](design.md)和证据。
