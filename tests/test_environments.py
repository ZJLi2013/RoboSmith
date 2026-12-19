"""Initial states survive a JSON round trip with the same digest, vary changes exactly one parameter, and judge
rejects a wrong asset, a misplaced position and a drifting reading."""

import pytest

from robotsmith.environments import DRIFT_TOL_M, POSITION_TOL_M, InitialState, drawer_initial_state, judge, vary

CUBE = "objects.cube.pos"
DRAWER = "joints.f30_stack_1_main_group_4_slidejoint"


def settled(state, **changes):
    readback = {"robot.base_pos": list(state.robot_base_pos), CUBE: list(state.objects["cube"].pos), DRAWER: 0.0}
    readback.update(changes)
    return readback


def test_saved_state_loads_back_with_the_same_digest(tmp_path):
    state = drawer_initial_state()
    state.save(tmp_path / "state.json")

    loaded = InitialState.load(tmp_path / "state.json")

    assert loaded == state and loaded.sha256() == state.sha256()


def test_the_drawer_block_starts_in_the_front_of_the_closed_top_drawer():
    state = drawer_initial_state()

    assert state.objects["cube"].pos == (0.52, 0.5, 0.762)
    assert state.joints == {"f30_stack_1_main_group_4_slidejoint": 0.0}
    assert state.asset_sha256.startswith("84d0ece7")


def test_vary_changes_one_parameter_and_records_it():
    state = drawer_initial_state()

    variant, change = vary(state, CUBE, (0.52, 0.48, 0.762))

    assert variant.objects["cube"].pos == (0.52, 0.48, 0.762)
    assert change == {"path": CUBE, "from": [0.52, 0.5, 0.762], "to": [0.52, 0.48, 0.762]}
    before, after = state.to_dict(), variant.to_dict()
    assert {k for k in before if before[k] != after[k]} == {"objects"}
    assert variant.sha256() != state.sha256() and state.objects["cube"].pos == (0.52, 0.5, 0.762)


@pytest.mark.parametrize("path", ["objects.mug.pos", "objects.cube", "joints.f99", "colour"])
def test_vary_refuses_a_parameter_the_state_does_not_have(path):
    with pytest.raises(KeyError):
        vary(drawer_initial_state(), path, 1.0)


def test_judge_accepts_readings_within_tolerance():
    state = drawer_initial_state()
    x, y, z = state.objects["cube"].pos
    check = judge(state, state.asset_sha256, settled(state, **{CUBE: [x, y + POSITION_TOL_M * 0.9, z]}),
                  {CUBE: DRIFT_TOL_M * 0.9, DRAWER: 0.0})

    assert check.valid and check.reasons == [] and check.state_sha256 == state.sha256()


def test_judge_names_a_misplaced_block_a_drifting_drawer_and_a_wrong_asset():
    state = drawer_initial_state()
    x, y, z = state.objects["cube"].pos
    check = judge(state, "0" * 64, settled(state, **{CUBE: [x, y, z - 0.1]}),
                  {CUBE: 0.0, DRAWER: DRIFT_TOL_M * 1.5})

    assert not check.valid
    assert len(check.reasons) == 3
    assert any(CUBE in r for r in check.reasons) and any(DRAWER in r for r in check.reasons)
    assert any("asset" in r for r in check.reasons)
