"""A camera without hipRT_render raises HiprtUnavailable naming the backend, and never renders another way."""

import sys
import types

import pytest

from robotsmith.runtime import Camera, HiprtUnavailable


def test_missing_hiprt_render_raises_before_touching_the_scene(monkeypatch):
    monkeypatch.setitem(sys.modules, "instinct_render", None)
    camera = Camera(scene=object(), eye=(1.0, 0.0, 1.0), lookat=(0.0, 0.0, 0.0))

    with pytest.raises(HiprtUnavailable) as raised:
        camera.render()

    assert raised.value.name == "instinct_render"
    assert isinstance(raised.value.__cause__, ModuleNotFoundError)


def test_a_missing_dependency_of_hiprt_render_is_not_reported_as_a_missing_backend(monkeypatch):
    package = types.ModuleType("instinct_render")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "instinct_render", package)
    genesis_pkg = types.ModuleType("instinct_render.genesis")

    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name="hiprt_dependency")

    genesis_pkg.__getattr__ = missing
    monkeypatch.setitem(sys.modules, "instinct_render.genesis", genesis_pkg)

    with pytest.raises(ImportError) as raised:
        Camera(scene=object(), eye=(1.0, 0.0, 1.0), lookat=(0.0, 0.0, 0.0)).render()

    assert not isinstance(raised.value, HiprtUnavailable)
