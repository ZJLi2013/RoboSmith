"""Joint identification, travel direction and invalid traces."""

import pytest

from robotsmith.drawer import inspect_drawer


SLIDE = b'<joint name="f27_stack_1_main_group_1_slidejoint" type="slide" limited="true" range="-0.6 0"/>'


def scene(joints):
    return b"<mujoco><worldbody><body>" + joints + b"</body></worldbody></mujoco>"


def test_no_observed_motion_inferred_from_limits():
    assert inspect_drawer(scene(SLIDE)) == {
        "joint": "f27_stack_1_main_group_1_slidejoint", "range_m": [-0.6, 0.0],
    }


def test_travel_measured_from_upper_stop():
    report = inspect_drawer(scene(SLIDE), [-0.05, -0.6, -0.01])
    assert (report["initial_m"], report["peak_m"], report["final_m"]) == (0.05, 0.6, 0.01)


@pytest.mark.parametrize("joints", [
    b"", SLIDE * 2, SLIDE.replace(b'"slide"', b'"hinge"'),
    SLIDE.replace(b"-0.6 0", b"0 0.6"), SLIDE.replace(b"true", b"false"),
])
def test_reject_incompatible_scene(joints):
    with pytest.raises(ValueError):
        inspect_drawer(scene(joints))


@pytest.mark.parametrize("bad", [0.01, -0.61, float("nan"), float("inf")])
def test_reject_invalid_positions(bad):
    with pytest.raises(ValueError, match="positions"):
        inspect_drawer(scene(SLIDE), [0, bad, 0])
