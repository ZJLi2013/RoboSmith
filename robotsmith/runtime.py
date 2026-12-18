"""Genesis + hipRT runtime: Genesis on the GPU, the Eden RoboCasa365 kitchen, cameras rendered through hipRT.

    from robotsmith import runtime

    env = runtime.kitchen(seed=0)
    camera = runtime.Camera(env.scene, eye=(1.45, 0.05, 1.45), lookat=(0.66, 0.62, 0.82))
    rgb = camera.render()          # (400, 640, 3) uint8
    camera.reading()               # backend, Genesis device, bridge, frames and time per frame

Rendering goes through hipRT_render only. Without an importable checkout ``Camera.render`` raises
``HiprtUnavailable``; it never falls back to Genesis' own camera.
"""

from __future__ import annotations

import math
import time

ROBOT_BASE_POS = (0.95, 1.05, 0.912)
ROBOT_BASE_YAW = math.atan2(0.5 - 1.05, 0.72 - 0.95)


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
    """The Eden ``Robocasa365Layout001Style001`` kitchen with a Panda in front of the drawer stack, reset with ``seed``."""
    init()
    from eden import terminations
    from eden.envs.base import env_class_for_config
    from eden.options.camera import CamerasOptions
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
        cameras_options=CamerasOptions(),
        runner_options=ppo_runner_options("robosmith_kitchen"),
    )
    env = env_class_for_config(config).from_config(config, show_viewer=False, eval_mode=True)
    env.build()
    env.reset(seed=seed)
    return env


class Camera:
    """A pinhole camera on a built Genesis scene, rendered by hipRT_render's ``HiprtRenderer``.

    The renderer binds to the scene on the first ``render`` and is kept, so the first frame carries the bind.
    """

    def __init__(self, scene, eye, lookat, up=(0.0, 0.0, 1.0), fov_deg: float = 55.0,
                 resolution: tuple[int, int] = (640, 400)):
        self.scene = scene
        self.view = (tuple(eye), tuple(lookat), tuple(up))
        self.fov_deg = float(fov_deg)
        self.resolution = (int(resolution[0]), int(resolution[1]))
        self._renderer = None
        self._frames = 0
        self._seconds = 0.0

    def render(self) -> np.ndarray:
        """RGB ``uint8`` of shape (height, width, 3) at the scene's current state."""
        started = time.perf_counter()
        if self._renderer is None:
            HiprtRenderer = _hiprt_renderer_class()
            self._renderer = HiprtRenderer(*self.view, fovy_deg=self.fov_deg, resolution=self.resolution,
                                           path_samples=1).bind(self.scene)
        image = self._renderer.render_views([self.view])[0]
        import numpy as np

        rgb = (image.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        self._frames += 1
        self._seconds += time.perf_counter() - started
        return rgb

    def reading(self) -> dict:
        """The backend that drew the frames, where Genesis runs, the hipRT bridge loaded, and frame timing."""
        import genesis as gs

        reading = {"backend": "hiprt", "genesis_device": str(gs.device), "frames": self._frames,
                   "ms_per_frame": round(self._seconds * 1000.0 / self._frames, 2) if self._frames else None}
        if self._renderer is not None:
            from instinct_render.core import _ext

            reading["bridge_file"] = getattr(_ext(), "__file__", None)
        return reading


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
