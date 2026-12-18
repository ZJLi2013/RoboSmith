# RoboSmith

**Building worlds for robots to learn from.** · [中文](README.zh-CN.md)

RoboSmith studies **agentic simulation**: how AI agents can build interactive worlds, check whether they predict the consequences of new actions, and adapt them for robot learning. Each study should leave a model, test actions, reference outcomes and evidence of where the model fails.

## Roadmap

- **v0.2 · Foundation framework**: Reuse Eden scenes, controllers and recording on Genesis + hipRT. Compare held-out actions against an independent reference, identify conditions where simulation mispredicts success or failure, and rescore trajectories offline.
- **v0.3 · Agentic Environment Generation**: Agents will generate environments and tasks for a learning need, check candidates for their intended use, document what was verified and refine practice from execution feedback.

**This development version checks scene descriptions and measures joint travel only.** The runtime comes first. See the [architecture and release criteria](docs/architecture.md) for the full sequence.

## What each release delivers

- **Framework**: An installable Python package to build, modify, run and check environments.
- **Agents**: Tools, skills and workflows for existing coding agents.
- **Environments**: Versioned, runnable environments and tasks with reference actions, scoring evidence and known limitations.
- **Research**: Reproducible baselines, evaluation protocols and reports. When a paper is available, link it to the corresponding release and reproduction package.

The [release criteria](docs/acceptance.md) require matching online and offline verdicts across 12 runs of two interactions for v0.2. For v0.3, at least 16 of 20 fixed slots must yield physically valid candidates and at least 12 must yield accepted, solvable variants. Each of the [four deliverables](docs/architecture.md#四类交付物) has its own checks.

## Research question: learning from failure

If a robot misses a drawer handle and keeps pulling, can targeted practice help it recover in an unfamiliar kitchen? When simulation sometimes predicts success for a missed grasp, is extra screening worth the cost?

The [study design](docs/design.md) uses a RoboCasa365 kitchen as the first application, with Fast-RUA as the intended agent. See [related work and reuse options](docs/related-work.md) for existing implementations and research baselines.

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
