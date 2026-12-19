"""Genesis + hipRT runtime: Genesis on the GPU and cameras rendered through hipRT.

    from robotsmith import runtime

    runtime.init()                      # Genesis on the GPU, Genesis 1.5 adapted to hipRT_render v15
    runtime.use_hiprt(genesis_camera)   # this camera's RGB now comes from hipRT

``robotsmith.environments.build`` does both for every camera of the environments it builds. A bound camera renders
RGB through hipRT_render only: without an importable checkout it raises ``HiprtUnavailable`` and never falls back to
Genesis' rasterizer. Genesis cameras that were not bound keep Genesis' own rendering.
"""

from __future__ import annotations

import types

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
