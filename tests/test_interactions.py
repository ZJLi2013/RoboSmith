"""run checks the initial state before acting, records frame 0 before the first action and every field with a unit,
writes how the routine ended, and load refuses a trajectory it did not record or a field without a unit."""

import json

import numpy as np
import pytest

from robotsmith import interactions
from robotsmith.environments import Check, drawer_initial_state
from robotsmith.interactions import Action, Signal


class FakeEnv:
    dt = 0.05

    def __init__(self, max_episode_length=100):
        self.max_episode_length = max_episode_length
        self.episode_length_buf = np.array([20])
        self.reset_buf = np.array([False])
        self.x = 0.0
        self.stepped = 0

    def step(self, command):
        self.stepped += 1
        self.x += float(command["robot_arm"][0])


class FakeDemo:
    def __init__(self, env, steps):
        self.env, self.steps = env, steps
        self.done = np.array([False])

    def reset(self):
        self.calls = 0

    def act(self):
        self.calls += 1
        self.done[0] = self.calls >= self.steps
        return {"robot_arm": np.array([0.01, 0.0]), "robot_gripper": np.array([1.0])}

    def trace(self, env_id):
        return ["fake"]


class FakeBuilt:
    def __init__(self, env, valid=True):
        self.env, self.state, self.valid = env, drawer_initial_state(), valid

    def check(self):
        self.env.x = 0.5
        return Check(valid=self.valid, reasons=[] if self.valid else ["moved"], state_sha256=self.state.sha256(),
                     asset={}, readback={}, deviation_m={}, tail_drift_m={})


ACTION = Action("push", routine=None, signals={"x": Signal("m", "fake env.x", lambda env: env.x)},
                workspace=((0, 0, 0), (1, 1, 1)))


@pytest.fixture
def demo_steps(monkeypatch):
    steps = {"n": 5}
    monkeypatch.setattr(interactions, "_demonstrator", lambda env, action: FakeDemo(env, steps["n"]))
    return steps


def test_a_finished_action_records_frame_zero_and_every_step_with_units(tmp_path, demo_steps):
    env = FakeEnv()
    interactions.run(FakeBuilt(env), ACTION, tmp_path / "rec")

    rec = interactions.load(tmp_path / "rec")

    assert rec.meta["status"] == interactions.FINISHED and rec.meta["check"]["valid"]
    assert rec.meta["state_sha256"] == drawer_initial_state().sha256() and rec.meta["trace"] == ["fake"]
    assert rec.fields["x"].tolist() == pytest.approx([0.5, 0.51, 0.52, 0.53, 0.54, 0.55])
    assert rec.fields["t"].tolist() == pytest.approx([0.0, 0.05, 0.1, 0.15, 0.2, 0.25])
    assert rec.fields["action.robot_arm"].shape == (5, 2)
    assert rec.unit("x") == "m" and rec.unit("t") == "s" and rec.unit("action.robot_gripper") == "eden action"


def test_an_invalid_initial_state_is_recorded_and_not_acted_on(tmp_path, demo_steps):
    env = FakeEnv()
    interactions.run(FakeBuilt(env, valid=False), ACTION, tmp_path / "rec")

    rec = interactions.load(tmp_path / "rec")

    assert rec.meta["status"] == "invalid_initial_state" and rec.meta["check"]["reasons"] == ["moved"]
    assert env.stepped == 0 and not (tmp_path / "rec" / interactions.TRAJECTORY).exists()


def test_running_out_of_episode_steps_is_a_timeout(tmp_path, demo_steps):
    demo_steps["n"] = 1000
    env = FakeEnv(max_episode_length=30)
    interactions.run(FakeBuilt(env), ACTION, tmp_path / "rec")

    rec = interactions.load(tmp_path / "rec")

    assert rec.meta["status"] == "timeout" and env.stepped == 30 - 20 - 1


def test_load_refuses_a_changed_trajectory(tmp_path, demo_steps):
    interactions.run(FakeBuilt(FakeEnv()), ACTION, tmp_path / "rec")
    with open(tmp_path / "rec" / interactions.TRAJECTORY, "ab") as f:
        f.write(b"x")

    with pytest.raises(ValueError, match="is not the trajectory"):
        interactions.load(tmp_path / "rec")


def test_load_refuses_a_field_without_a_unit(tmp_path, demo_steps):
    interactions.run(FakeBuilt(FakeEnv()), ACTION, tmp_path / "rec")
    path = tmp_path / "rec" / interactions.RECORDING
    meta = json.loads(path.read_text())
    meta["fields"]["x"]["unit"] = ""
    path.write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="without a unit"):
        interactions.load(tmp_path / "rec")
