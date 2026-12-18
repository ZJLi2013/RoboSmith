"""Cameras bound with use_hiprt render RGB through hipRT at their current pose, cameras left alone keep their own
rendering, and a missing hipRT_render raises HiprtUnavailable instead of rendering another way."""

import sys
import types

import pytest

from robotsmith import runtime
from robotsmith.runtime import HiprtUnavailable, use_hiprt


class FakeRenderer:
    made = []

    def __init__(self, eye, lookat, up, fovy_deg, resolution, path_samples):
        self.views = []
        self.scene = None
        self.resolution = resolution
        FakeRenderer.made.append(self)

    def bind(self, scene):
        self.scene = scene
        return self

    def render_views(self, views):
        self.views.extend(views)
        width, height = self.resolution
        return [[[[0.5, 0.25, 1.0]] * width] * height]


class GenesisCamera:
    def __init__(self, pos, lookat=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)):
        self.pos, self.lookat, self.up = pos, lookat, up
        self.fov, self.res = 55.0, (4, 2)
        self._visualizer = types.SimpleNamespace(scene="scene")
        self.genesis_renders = 0

    def render(self, rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False,
               antialiasing=False, force_render=False):
        self.genesis_renders += 1
        return "genesis", None, None, None


@pytest.fixture
def fake_hiprt(monkeypatch):
    FakeRenderer.made = []
    monkeypatch.setattr(runtime, "_hiprt_renderer_class", lambda: FakeRenderer)


def test_only_the_bound_camera_renders_through_hiprt_at_its_current_pose(fake_hiprt):
    pytest.importorskip("numpy")
    owned, other = GenesisCamera((1.0, 0.0, 1.0)), GenesisCamera((2.0, 0.0, 1.0))
    use_hiprt(owned)

    first, *_ = owned.render(rgb=True)
    owned.pos = (1.5, 0.5, 1.2)
    owned.render(rgb=True)

    assert first.shape == (2, 4, 3) and first.dtype.name == "uint8" and first[0, 0].tolist() == [128, 64, 255]
    assert owned.genesis_renders == 0
    assert [view[0] for view in FakeRenderer.made[0].views] == [(1.0, 0.0, 1.0), (1.5, 0.5, 1.2)]
    assert FakeRenderer.made[0].scene == "scene"
    assert other.render(rgb=True)[0] == "genesis" and len(FakeRenderer.made) == 1


def test_binding_twice_keeps_one_renderer_and_a_new_camera_gets_its_own(fake_hiprt):
    pytest.importorskip("numpy")
    camera = GenesisCamera((1.0, 0.0, 1.0))
    use_hiprt(camera)
    bound = camera.render
    use_hiprt(camera)
    camera.render()
    camera.render()

    assert camera.render == bound and len(FakeRenderer.made) == 1

    del camera
    rebuilt = GenesisCamera((1.0, 0.0, 1.0))
    use_hiprt(rebuilt)
    rebuilt.render()
    assert len(FakeRenderer.made) == 2


def test_depth_and_several_environments_are_refused(fake_hiprt):
    camera = GenesisCamera((1.0, 0.0, 1.0))
    use_hiprt(camera)
    with pytest.raises(NotImplementedError):
        camera.render(rgb=True, depth=True)

    several = GenesisCamera((1.0, 0.0, 1.0, 2.0, 0.0, 1.0), (0.0,) * 6, (0.0, 0.0, 1.0) * 2)
    use_hiprt(several)
    with pytest.raises(NotImplementedError):
        several.render(rgb=True)
    assert camera.genesis_renders == several.genesis_renders == 0


def test_missing_hiprt_render_raises_without_falling_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "instinct_render", None)
    camera = GenesisCamera((1.0, 0.0, 1.0))
    use_hiprt(camera)

    with pytest.raises(HiprtUnavailable) as raised:
        camera.render(rgb=True)

    assert raised.value.name == "instinct_render"
    assert isinstance(raised.value.__cause__, ModuleNotFoundError)
    assert camera.genesis_renders == 0


def test_a_missing_dependency_of_hiprt_render_is_not_reported_as_a_missing_backend(monkeypatch):
    package = types.ModuleType("instinct_render")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "instinct_render", package)
    genesis_pkg = types.ModuleType("instinct_render.genesis")

    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name="hiprt_dependency")

    genesis_pkg.__getattr__ = missing
    monkeypatch.setitem(sys.modules, "instinct_render.genesis", genesis_pkg)
    camera = GenesisCamera((1.0, 0.0, 1.0))
    use_hiprt(camera)

    with pytest.raises(ImportError) as raised:
        camera.render(rgb=True)

    assert not isinstance(raised.value, HiprtUnavailable)
