"""Genesis + hipRT runtime: Genesis on the GPU, the Eden RoboCasa365 kitchen, its cameras rendered through hipRT.

    from robotsmith import runtime

    env = runtime.kitchen(seed=0)
    rgb = env.get_camera("overview").render_rgb()     # hipRT frame, (1, 400, 640, 3) uint8

The cameras of an environment built here render RGB through hipRT_render only. Without an importable checkout
``render_rgb`` raises ``HiprtUnavailable``; it never falls back to Genesis' rasterizer. Genesis cameras that
RoboSmith did not build keep Genesis' own rendering.
"""

from __future__ import annotations

import math
import types

ROBOT_BASE_POS = (0.95, 1.05, 0.912)
ROBOT_BASE_YAW = math.atan2(0.5 - 1.05, 0.72 - 0.95)
OVERVIEW = {"cam_pos": (1.45, 0.05, 1.45), "cam_lookat": (0.66, 0.62, 0.82), "cam_resolution": (640, 400),
            "cam_fov": 55.0}


class HiprtUnavailable(ImportError):
    """hipRT_render cannot be imported, so no camera can render."""


def init() -> None:
    """Start Genesis on the GPU through Eden, once per process, and adapt Genesis 1.5 to hipRT_render v15."""
    import eden
    import genesis as gs

    if not gs._initialized:
        # Eden starts Genesis on the CPU by default; HIPRT builds its geometry from GPU tensors.
        eden.init(backend=gs.gpu)
    from genesis.engine.solvers.rigid.rigid_solver import RigidSolver

    if not hasattr(RigidSolver, "update_vgeoms"):
        # hipRT_render v15 calls the Genesis 1.4 refresh; Genesis 1.5 refreshes inside get_vgeoms_pose itself.
        RigidSolver.update_vgeoms = lambda self: None


def kitchen(seed: int = 0):
    """The Eden ``Robocasa365Layout001Style001`` kitchen with a Panda in front of the drawer stack and an ``overview``
    camera, reset with ``seed``. Every camera of the environment renders through hipRT."""
    init()
    from eden import terminations
    from eden.envs.base import env_class_for_config
    from eden.options.camera import CameraOptions, CamerasOptions
    from eden.options.entities import PlaneOptions
    from eden.options.objects.robocasa365 import Robocasa365Layout001Style001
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
    from eden.terms import DoneTerm
    from eden.utils.configs import (
        ActionManagerOptions,
        EventManagerOptions,
        MetricManagerOptions,
        RewardManagerOptions,
        SceneOptions,
        TerminationManagerOptions,
    )

    base_quat = yaw_quat(ROBOT_BASE_YAW)
    rig = panda_rig("robot", ROBOT_BASE_POS, base_quat)
    room = Robocasa365Layout001Style001(is_support_enabled=False)
    room.is_articulated = True
    room.default_dofs_pos = dict.fromkeys(room.dofs_name, 0.0)
    config = RobosuiteTaskConfig(
        env_options=robosuite_env_options(1, episode_length_s=60.0, max_collision_pairs=200,
                                          multiplier_collision_broad_phase=24),
        scene_options=SceneOptions(robot=rig, plane=PlaneOptions(), mount=rethink_mount(ROBOT_BASE_POS, base_quat),
                                   kitchen=room),
        observation_options=policy_and_critic(proprio_observations(rig)),
        action_options=ActionManagerOptions(**arm_actions(rig)),
        metric_options=MetricManagerOptions(),
        reward_options=RewardManagerOptions(),
        termination_options=TerminationManagerOptions(
            timeout=DoneTerm.configure(func=terminations.time_out, time_out=True)
        ),
        event_options=EventManagerOptions(),
        cameras_options=CamerasOptions(overview=CameraOptions(**OVERVIEW)),
        runner_options=ppo_runner_options("robosmith_kitchen"),
    )
    env = env_class_for_config(config).from_config(config, show_viewer=False, eval_mode=True)
    env.build()
    for name, camera in env.cameras.items():
        if camera._cam is None:
            raise NotImplementedError(f"camera {name!r} uses Genesis' sensor backend, which hipRT does not render")
        use_hiprt(camera._cam)
    env.reset(seed=seed)
    return env


def use_hiprt(camera) -> None:
    """Render this Genesis camera's RGB through hipRT from now on, at its pose of each call. Other cameras keep
    Genesis' rendering; binding the same camera again changes nothing."""
    if "render" in vars(camera):
        return
    camera._robosmith_hiprt = None
    camera.render = types.MethodType(_render_through_hiprt, camera)


def _render_through_hiprt(camera, rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False,
                          antialiasing=False, force_render=False):
    if depth or segmentation or normal:
        raise NotImplementedError("hipRT renders RGB only; depth, segmentation and normals are not available")
    if not rgb:
        return None, None, None, None
    pos, lookat, up = (_rows(v) for v in (camera.pos, camera.lookat, camera.up))
    if len(pos) > 1:
        raise NotImplementedError("hipRT renders one environment; this camera sees several")
    view = (pos[0], lookat[0], up[0])
    if camera._robosmith_hiprt is None:
        HiprtRenderer = _hiprt_renderer_class()
        camera._robosmith_hiprt = HiprtRenderer(*view, fovy_deg=camera.fov, resolution=camera.res,
                                                path_samples=1).bind(camera._visualizer.scene)
    frame = to_rgb8(camera._robosmith_hiprt.render_views([view])[0])
    batched = getattr(camera.pos, "ndim", 1) == 2
    return (frame[None] if batched else frame), None, None, None


def to_rgb8(image):
    """hipRT display values in [0, 1] as an RGB ``uint8`` array."""
    import numpy as np

    if hasattr(image, "detach"):
        image = image.detach().float().cpu().numpy()
    return (np.asarray(image) * 255.0).round().clip(0, 255).astype(np.uint8)


def _rows(value) -> list[tuple[float, ...]]:
    flat = [float(x) for x in (value.reshape(-1) if hasattr(value, "reshape") else value)]
    return [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]


def _hiprt_renderer_class():
    try:
        from instinct_render.genesis import HiprtRenderer
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("instinct_render"):
            raise
        raise HiprtUnavailable(
            "hipRT_render is not importable: set up a checkout with scripts/setup/hiprt.sh and source its "
            "robosmith-hiprt.env before rendering",
            name="instinct_render",
        ) from exc
    return HiprtRenderer
