"""Joint identification, travel direction and invalid traces; the two drawer actions and their responses."""

import sys
import types

import numpy as np
import pytest

from robotsmith.drawer import OPEN_CLOSE, TAKE_OUT, inspect_drawer, openings, responses
from robotsmith.interactions import Recording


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


def test_other_joint_by_name():
    other = SLIDE.replace(b"f27_stack_1_main_group_1", b"f30_stack_1_main_group_4")
    assert inspect_drawer(scene(SLIDE + other), joint_name="f30_stack_1_main_group_4_slidejoint")["range_m"] == [-0.6, 0.0]


def test_opening_from_calibrated_closed_position():
    opened = openings([-0.004, -0.152], closed=-0.004, range_m=(-0.6, 0.0))
    assert opened[0] == 0.0
    assert opened[1] == pytest.approx(0.148)
    assert opened[1] < 0.15


@pytest.mark.parametrize("positions, closed", [([0.001], 0.0), ([0.0], float("nan")), ([-0.2], -0.61)])
def test_opening_rejects_readings_outside_range(positions, closed):
    with pytest.raises(ValueError):
        openings(positions, closed=closed, range_m=(-0.6, 0.0))


class FakeTools:
    tip_reach = 0.03

    def __init__(self):
        self.notes, self.motions = [], []

    def note(self, text):
        self.notes.append(text)

    def link_pose(self, name, link):
        return np.array([0.5, 0.5, 0.8]), np.array([1.0, 0.0, 0.0, 0.0])

    def aim(self, approach, closing):
        return (1.0, 0.0, 0.0, 0.0)

    def tool_pos(self):
        return np.array([0.7, 0.5, 0.8])

    def gripper_closure(self):
        return 0.5

    def holding(self):
        return True

    def __getattr__(self, motion):
        return lambda *args, **kwargs: motion


def motions(action, monkeypatch):
    geom = types.SimpleNamespace(transform_by_quat=lambda v, q: v)
    monkeypatch.setitem(sys.modules, "genesis", types.ModuleType("genesis"))
    monkeypatch.setitem(sys.modules, "genesis.utils", types.ModuleType("genesis.utils"))
    monkeypatch.setitem(sys.modules, "genesis.utils.geom", geom)
    tools = FakeTools()
    routine = action.routine(tools)
    outcome = types.SimpleNamespace(status="reached", error_m=0.0)
    names = [next(routine)]
    try:
        while True:
            names.append(routine.send(outcome))
    except StopIteration:
        pass
    return tools.notes, names


def test_only_take_out_grasps_and_places_the_block(monkeypatch):
    take_notes, take = motions(TAKE_OUT, monkeypatch)
    control_notes, control = motions(OPEN_CLOSE, monkeypatch)

    assert take_notes[0] == "take_out" and "place: released" in take_notes
    assert control_notes[0] == "open_close" and not any(n.startswith(("grasp", "place")) for n in control_notes)
    assert take.count("close_gripper") == control.count("close_gripper") + 1
    assert TAKE_OUT.signals is OPEN_CLOSE.signals


def recording(q, cube, contacts=None):
    t = np.arange(len(q)) * 0.05
    fields = {"t": t, "joint.f30": np.asarray(q, float), "cube.pos": np.asarray(cube, float)}
    fields.update({f"contact.{k}": np.asarray(v, bool) for k, v in (contacts or {}).items()})
    return Recording({}, fields)


def stroke(n=40, peak=0.24):
    """Slide readings that open to ``peak`` and shut, starting from a settled reading 1e-9 below zero."""
    up = np.linspace(0, peak, n // 2)
    return -1e-9 - np.concatenate([up, up[::-1]])


def test_responses_separate_the_actions_by_the_block_on_the_same_stroke():
    q = stroke()
    start = np.array([0.52, 0.5, 0.761])
    taken = np.vstack([np.tile(start, (30, 1)), np.linspace(start, [0.556, 0.622, 0.94], 10)])
    left = np.tile(start, (40, 1))

    take, control = responses(recording(q, taken)), responses(recording(q, left))

    assert take["opening_peak"] == control["opening_peak"] == (pytest.approx(0.24), "m")
    assert take["opening_final"][0] == pytest.approx(0.0, abs=1e-9)
    assert take["cube_displacement"][0] == pytest.approx(np.linalg.norm([0.036, 0.122, 0.179]))
    assert control["cube_displacement"] == (0.0, "m")


def test_the_opening_is_measured_from_frame_zero():
    q = stroke() - 0.003
    rec = recording(q, np.tile([0.52, 0.5, 0.761], (40, 1)))

    assert responses(rec)["opening_peak"][0] == pytest.approx(0.24)


def test_a_jump_at_the_first_step_is_reported():
    cube = np.tile([0.52, 0.5, 0.761], (40, 1))
    cube[1:] += [0.0, 0.0, 0.10]

    assert responses(recording(stroke(), cube))["max_step"][0] == pytest.approx(0.10)


def test_contacts_are_reported_as_the_fraction_of_the_last_half_second():
    contact = [False] * 30 + [True] * 10
    rec = recording(stroke(), np.tile([0.52, 0.5, 0.761], (40, 1)), {"cube_counter": contact})

    assert responses(rec)["cube_counter_tail"] == (1.0, "fraction")
