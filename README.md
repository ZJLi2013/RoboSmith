# RoboSmith

**Building worlds for robots to learn from.** · [中文](README.zh-CN.md)

RoboSmith studies **agentic simulation**: how AI agents can build interactive worlds, check whether they predict the consequences of new actions, and adapt them for robot learning. Each study should leave a model, test actions, reference outcomes and evidence of where the model fails.

## Roadmap

- **v0.2 · Foundation framework**: Reuse Eden scenes, controllers and recording on Genesis + hipRT. Compare held-out actions against an independent reference, identify conditions where simulation mispredicts success or failure, and rescore trajectories offline.
- **v0.3 · Agentic Environment Generation**: Agents will generate environments and tasks for a learning need, check candidates for their intended use, document what was verified and refine practice from execution feedback.

**This development version renders the Eden kitchen through hipRT, builds and modifies environments from explicit initial states, and records actions from one initial state with units and sources.** Task rescoring and external policies are not implemented yet. See the [architecture and release criteria](docs/architecture.md) for the full sequence.

## What each release delivers

- **Framework**: An installable Python package to build, modify, run and check environments.
- **Agents**: Tools, skills and workflows for existing coding agents.
- **Environments**: Versioned, runnable environments and tasks with reference actions, scoring evidence and known limitations.
- **Research**: Reproducible baselines, evaluation protocols and reports. When a paper is available, link it to the corresponding release and reproduction package.

[Release criteria](docs/acceptance.md)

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

## Render the Eden kitchen through hipRT

Needs a ROCm GPU (verified on MI325X, ROCm 7.2.4, Python 3.12) and a hipRT_render checkout (not yet public). Install the platform's ROCm torch first, then this package's `sim` extra:

```sh
python -m venv venv && source venv/bin/activate
R=https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.4
pip install --no-deps "$R/torch-2.11.0%2Brocm7.2.4.lw.git5fbd98f3-cp312-cp312-linux_x86_64.whl" \
  "$R/triton-3.7.0%2Brocm7.2.4.gitb4e20bbe-cp312-cp312-linux_x86_64.whl" \
  "$R/torchvision-0.26.0%2Brocm7.2.4.git3d50b215-cp312-cp312-linux_x86_64.whl"
pip freeze | grep -E '^(torch|torchvision|triton) @' > torch.txt
PIP_CONSTRAINT=torch.txt pip install "robotsmith[sim]"     # ".[sim]" from a source checkout
bash scripts/setup/hiprt.sh /path/to/hipRT_render           # builds HIPRT from source the first time
source /path/to/hipRT_render/robosmith-hiprt.env
```

The constraint file keeps a dependency from replacing the ROCm torch with a CUDA build. `hiprt.sh` writes only the checkout's `third_party/`, `.torch_ext/` and env file; give each environment its own checkout.

```python
from robotsmith import environments as envs

state = envs.drawer_initial_state()                  # the drawer case: block in the closed top drawer
variant, change = envs.vary(state, "objects.cube.pos", (0.52, 0.48, 0.762))
variant.save("variant.json")                         # rebuild later with envs.InitialState.load(...)

built = envs.build(variant)                          # one environment per process
print(built.check().valid)                           # settled 1 s, positions within 2 mm, asset digest matches
rgb = built.env.get_camera("overview").render_rgb()  # (1, 400, 640, 3) uint8, drawn by hipRT
```

The package starts Genesis on the GPU and binds every camera of the environment to hipRT, so `render_rgb`, recordings and camera observations are hipRT frames at the camera's current pose. Depth, segmentation and normals are not available. The first frame includes binding the scene, and the first use also compiles the bridge (about two minutes). Without the env file sourced, `render_rgb` raises `HiprtUnavailable` instead of switching to another renderer.

Run an action from a built environment and read its responses back from the files alone:

```python
from robotsmith import drawer, environments as envs, interactions

built = envs.build(envs.drawer_initial_state())
interactions.run(built, drawer.TAKE_OUT, "take_out-1")   # checks the initial state first; drawer.OPEN_CLOSE is the control
rec = interactions.load("take_out-1")                    # trajectory.npz + recording.json, every field with unit and source
print(drawer.responses(rec))                             # opening peak / final [m], block displacement [m], contacts
```

`TAKE_OUT` opens the top drawer, puts the block on the counter and closes the drawer; `OPEN_CLOSE` opens and closes it the same way. Both read the simulator's handle and block poses, and neither carries a success label.

## Tabletop prototype

The [previous implementation](https://github.com/ZJLi2013/RoboSmith/tree/91083ab9372c11627dc685821f57abf602b664a9) contains the Genesis tabletop demos, YAML scenarios, asset downloader, Inspect Robots evaluation and LeRobot export. Use that checkout and its instructions in a separate environment. The research branch does not ship those APIs or assets.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Apache-2.0](LICENSE)
