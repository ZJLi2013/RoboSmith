# RoboSmith

**Building worlds for robots to learn from.** · [中文](README.zh-CN.md)

RoboSmith studies **agentic simulation**: how AI agents can build interactive worlds, check whether they predict the consequences of new actions, and adapt them for robot learning. Each study should leave a model, test actions, reference outcomes and evidence of where the model fails.

## Current study: learning from failure

If a robot misses a drawer handle and keeps pulling, can targeted practice help it recover in an unfamiliar kitchen? We plan to compare first-attempt success on unseen scenes against hand-written tasks and random variations at equal total compute cost.

The [study design](docs/design.md) starts with one drawer in Eden’s RoboCasa365 kitchen. Eden supplies the scene; Fast-RUA is the intended agent. **This development version checks the scene description and measures joint travel only.** No robot rollout or training result is claimed.

## Run the first check

Python 3.10+, no GPU required. From the repository root:

```sh
python -m pip install -e ".[dev]"
python -m pytest tests -q
curl -fsSL https://huggingface.co/datasets/Kashu7100/eden_robocasa365/resolve/0d70097b8c86e00ed04666a4ec59e2b1d98cb935/layout001__style001/kitchen_scene.xml | python -m robotsmith.drawer --xml -
```

In Windows PowerShell use `curl.exe`. The expected slide range is `[-0.6, 0.0]` metres. For a local copy, pass `--xml kitchen_scene.xml`. With [Eden](https://github.com/embodied-ai-nexus/Eden) installed, `python -m robotsmith.drawer --eden` instead resolves its `Robocasa365Layout001Empty` preset and checks the joint name against its DOFs. The preset may fetch a different asset revision.

Append `--qpos 0 -0.2 -0.01` to try **synthetic** samples. The peak distance from the upper stop is 0.2 m and the final distance is 0.01 m. These numbers alone cannot establish a grasp or a successful retrieval.

## Tabletop prototype

The [previous implementation](https://github.com/ZJLi2013/RoboSmith/tree/91083ab9372c11627dc685821f57abf602b664a9) contains the Genesis tabletop demos, YAML scenarios, asset downloader, Inspect Robots evaluation and LeRobot export. Use that checkout and its instructions in a separate environment. The research branch does not ship those APIs or assets.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Apache-2.0](LICENSE)
