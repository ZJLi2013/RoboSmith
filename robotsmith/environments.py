"""Initial states as explicit, saved parameters: build one, change one condition, rebuild both and check them.

    from robotsmith import environments as envs

    state = envs.drawer_initial_state()
    variant, change = envs.vary(state, "objects.cube.pos", (0.52, 0.48, 0.762))
    variant.save("variant.json")

    built = envs.build(envs.InitialState.load("variant.json"))   # one environment per process
    report = built.check()                                       # settle, read back, compare with the state

An environment is built in the Eden RoboCasa365 kitchen on the Genesis + hipRT runtime (``robotsmith.runtime``).
A state is invalid when the kitchen asset Eden loads differs from the one the state names, when a declared position
reads back more than ``POSITION_TOL_M`` away after settling, or when it still drifts in the last ``tail_s``.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from pathlib import Path

from robotsmith import runtime

POSITION_TOL_M = 0.002
DRIFT_TOL_M = 0.002
#: Eden resets an environment when its episode runs out; the drawer's take-out routine takes about 70 s.
EPISODE_S = 120.0
KITCHEN = "kitchen"
OVERVIEW = {"cam_pos": (1.45, 0.05, 1.45), "cam_lookat": (0.66, 0.62, 0.82), "cam_resolution": (640, 400),
            "cam_fov": 55.0}


@dataclasses.dataclass(frozen=True)
class ObjectState:
    """A box: edge length [m], mass [kg], friction, and its centre in the world [m]."""

    size: float
    mass: float
    pos: tuple[float, float, float]
    friction: float = 1.0


@dataclasses.dataclass(frozen=True)
class InitialState:
    """Everything that decides an environment's initial state. Positions are world coordinates in metres."""

    scene: str
    asset_revision: str
    asset_sha256: str
    seed: int
    robot_base_pos: tuple[float, float, float]
    robot_base_yaw: float
    objects: dict[str, ObjectState]
    joints: dict[str, float]

    def to_dict(self) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(self)))

    @classmethod
    def from_dict(cls, data: dict) -> InitialState:
        data = copy.deepcopy(data)
        data["robot_base_pos"] = tuple(data["robot_base_pos"])
        data["objects"] = {name: ObjectState(**{**o, "pos": tuple(o["pos"])}) for name, o in data["objects"].items()}
        return cls(**data)

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True))

    @classmethod
    def load(cls, path) -> InitialState:
        return cls.from_dict(json.loads(Path(path).read_text()))


def drawer_initial_state() -> InitialState:
    """The drawer case's initial state: a 40 mm block in the front of the closed top drawer ``f30``, the Panda beside
    the drawer stack, RoboCasa365 ``layout001__style001`` at the pinned asset revision."""
    return InitialState(
        scene="robocasa365_layout001_style001",
        asset_revision="0d70097b8c86e00ed04666a4ec59e2b1d98cb935",
        asset_sha256="84d0ece74f861224dc5fb5d98b4f129b8c522b06a5f072c2bfe26f6d3b4a9ab2",
        seed=0,
        robot_base_pos=(0.95, 1.05, 0.912),
        robot_base_yaw=math.atan2(0.5 - 1.05, 0.72 - 0.95),
        objects={"cube": ObjectState(size=0.04, mass=0.05, pos=(0.52, 0.5, 0.762))},
        joints={"f30_stack_1_main_group_4_slidejoint": 0.0},
    )


def vary(state: InitialState, path: str, value) -> tuple[InitialState, dict]:
    """``state`` with the one parameter at ``path`` (``"objects.cube.pos"``, ``"joints.<name>"``, ``"seed"``, ...)
    set to ``value``, and the change as ``{"path", "from", "to"}``."""
    data = state.to_dict()
    *parents, leaf = path.split(".")
    node = data
    for key in parents:
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"no parameter {path!r} in the initial state")
        node = node[key]
    if not isinstance(node, dict) or leaf not in node or isinstance(node[leaf], dict):
        raise KeyError(f"no parameter {path!r} in the initial state")
    before = node[leaf]
    node[leaf] = list(value) if isinstance(value, (tuple, list)) else value
    return InitialState.from_dict(data), {"path": path, "from": before, "to": node[leaf]}


@dataclasses.dataclass
class Check:
    valid: bool
    reasons: list[str]
    state_sha256: str
    asset: dict
    readback: dict
    deviation_m: dict
    tail_drift_m: dict

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def judge(state: InitialState, asset_sha256: str, readback: dict, tail_drift_m: dict) -> Check:
    """Whether the settled readings match ``state``: the loaded asset, every declared position within
    ``POSITION_TOL_M`` and no reading drifting more than ``DRIFT_TOL_M`` at the end of settling."""
    declared = {"robot.base_pos": state.robot_base_pos,
                **{f"objects.{name}.pos": o.pos for name, o in state.objects.items()},
                **{f"joints.{name}": q for name, q in state.joints.items()}}
    deviation = {key: _distance(readback[key], value) for key, value in declared.items()}
    reasons = []
    if asset_sha256 != state.asset_sha256:
        reasons.append(f"asset {asset_sha256[:8]} is not the state's {state.asset_sha256[:8]}")
    reasons += [f"{key} reads back {d * 1000:.1f} mm away" for key, d in deviation.items() if d > POSITION_TOL_M]
    reasons += [f"{key} still drifts {d * 1000:.1f} mm" for key, d in tail_drift_m.items() if d > DRIFT_TOL_M]
    return Check(valid=not reasons, reasons=reasons, state_sha256=state.sha256(),
                 asset={"sha256": asset_sha256, "expected": state.asset_sha256}, readback=readback,
                 deviation_m=deviation, tail_drift_m=tail_drift_m)


def _distance(a, b) -> float:
    a, b = (list(v) if isinstance(v, (tuple, list)) else [v] for v in (a, b))
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


class Built:
    """An environment built from ``state``; ``env`` is the Eden environment, cameras rendering through hipRT."""

    def __init__(self, env, state: InitialState, asset_path: str):
        self.env = env
        self.state = state
        self.asset_path = asset_path

    def check(self, settle_s: float = 1.0, tail_s: float = 0.5) -> Check:
        """Hold the arm still for ``settle_s`` after the reset, then judge the readings against the state."""
        import torch

        env = self.env
        hold = {"robot_arm": torch.zeros(env.num_envs, 6, device=env.device),
                "robot_gripper": torch.zeros(env.num_envs, 1, device=env.device)}
        steps = max(1, round(settle_s / env.dt))
        tail = max(1, round(tail_s / env.dt))
        history = []
        for _ in range(steps):
            env.step(hold)
            history.append(self._read())
        readback = history[-1]
        drift = {key: max(_distance(frame[key], readback[key]) for frame in history[-tail:])
                 for key in readback if key != "robot.base_pos"}
        asset = hashlib.sha256(Path(self.asset_path).read_bytes()).hexdigest()
        return judge(self.state, asset, readback, drift)

    def _read(self) -> dict:
        env = self.env
        reading = {"robot.base_pos": _floats(env.entities["robot"].get_pos(relative=True))}
        for name in self.state.objects:
            reading[f"objects.{name}.pos"] = _floats(env.entities[name].get_pos(relative=True))
        kitchen = env.entities[KITCHEN]
        for name in self.state.joints:
            dof = kitchen.find_named_dofs([name]).dofs_idx_local
            reading[f"joints.{name}"] = _floats(kitchen.get_dofs_pos(dofs_idx_local=dof))[0]
        return reading


def _floats(tensor) -> list[float]:
    return [float(x) for x in tensor.reshape(-1).tolist()]


def build(state: InitialState) -> Built:
    """Build the Eden kitchen for ``state`` on the Genesis + hipRT runtime and reset it with ``state.seed``.
    One environment per process."""
    runtime.init()
    from eden import EventMode, events, terminations
    from eden.envs.base import env_class_for_config
    from eden.options.camera import CameraOptions, CamerasOptions
    from eden.options.entities import BoxOptions, PlaneOptions
    from eden.options.materials import RigidMaterialOptions
    from eden.options.objects.robocasa365 import ROBOCASA365_KITCHEN_REGISTRY
    from eden.tasks.robosuite.common import (
        arm_actions,
        policy_and_critic,
        ppo_runner_options,
        proprio_observations,
        rethink_mount,
        robosuite_env_options,
        RobosuiteTaskConfig,
        yaw_quat,
    )
    from eden.tasks.robosuite.rigs import panda_rig
    from eden.terms import DoneTerm, EventTerm
    from eden.utils.configs import (
        ActionManagerOptions,
        EventManagerOptions,
        MetricManagerOptions,
        RewardManagerOptions,
        SceneOptions,
        TerminationManagerOptions,
    )

    from robotsmith.drawer import inspect_drawer

    room = ROBOCASA365_KITCHEN_REGISTRY.get(state.scene)(is_support_enabled=False)
    asset_path = room.fetch_asset()
    xml = Path(asset_path).read_bytes()
    room.is_articulated = True
    room.default_dofs_pos = {**dict.fromkeys(room.dofs_name, 0.0), **state.joints}
    # Eden's default soft limits sit 5 % inside the XML range, which would clamp a closed drawer open at reset.
    room.soft_dofs_pos_limits = {name: tuple(inspect_drawer(xml, joint_name=name)["range_m"]) for name in state.joints}

    base_quat = yaw_quat(state.robot_base_yaw)
    rig = panda_rig("robot", state.robot_base_pos, base_quat)
    objects = {name: BoxOptions(size=(o.size,) * 3, default_root_pos=o.pos,
                                material=RigidMaterialOptions(rho=o.mass / o.size ** 3, friction=o.friction),
                                color=(0.8, 0.1, 0.1, 1.0))
               for name, o in state.objects.items()}
    config = RobosuiteTaskConfig(
        env_options=robosuite_env_options(1, episode_length_s=EPISODE_S, max_collision_pairs=200,
                                          multiplier_collision_broad_phase=24),
        scene_options=SceneOptions(robot=rig, plane=PlaneOptions(),
                                   mount=rethink_mount(state.robot_base_pos, base_quat), **{KITCHEN: room}, **objects),
        observation_options=policy_and_critic(proprio_observations(rig)),
        action_options=ActionManagerOptions(**arm_actions(rig)),
        metric_options=MetricManagerOptions(),
        reward_options=RewardManagerOptions(),
        termination_options=TerminationManagerOptions(
            timeout=DoneTerm.configure(func=terminations.time_out, time_out=True)
        ),
        event_options=EventManagerOptions(
            joints=EventTerm.configure(func=events.reset_dofs_by_offset, mode=EventMode.RESET,
                                       params={"entity_name": KITCHEN, "dofs_pos_range": (0.0, 0.0)}),
        ),
        cameras_options=CamerasOptions(overview=CameraOptions(**OVERVIEW)),
        runner_options=ppo_runner_options("robosmith"),
    )
    env = env_class_for_config(config).from_config(config, show_viewer=False, eval_mode=True)
    env.build()
    for name, camera in env.cameras.items():
        if camera._cam is None:
            raise NotImplementedError(f"camera {name!r} uses Genesis' sensor backend, which hipRT does not render")
        runtime.use_hiprt(camera._cam)
    env.reset(seed=state.seed)
    return Built(env, state, asset_path)
