"""The drawer case in Eden's RoboCasa365 layout001/style001: inspect a drawer's slide, and the two actions on the
top drawer ``f30`` with the responses they are compared on.

``TAKE_OUT`` pulls the drawer open, puts the block on the counter and pushes the drawer shut; ``OPEN_CLOSE`` opens
and shuts it the same way without touching the block. Both read the simulator's handle and block poses.
"""

import argparse
import functools
import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree

from robotsmith.interactions import Action, Signal

JOINT = "f27_stack_1_main_group_1_slidejoint"
#: How far [m] a simulated slide may read past its declared range: the solver lets it sink into its stops.
LIMIT_SLACK = 1e-4

KITCHEN = "kitchen"
F30 = "f30_stack_1_main_group_4_slidejoint"
F30_RANGE_M = (-0.6, 0.0)
DOOR_LINK = "f30_stack_1_main_group_4_door_main"
HANDLE_LINK = "f30_stack_1_main_group_4_door_handle_main"
INNER_BOX_PREFIX = "f30_stack_1_main_group_4_inner_box"
COUNTER_LINK = "f15_counter_main_main_group_main"
#: Grip point of the handle bar in the handle link frame (the bar geom's centre, kitchen_scene.xml).
BAR_IN_HANDLE = (0.0, -0.01527, 0.0)
#: Half the bar's depth out of the door (its box half-size, 7.7 mm).
BAR_HALF_DEPTH = 0.0077
CUBE_HALF = 0.02
OPEN_M = 0.24
#: World xy of the place spot on the counter over the drawer stack.
PLACE_XY = (0.55, 0.62)
COUNTER_TOP_Z = 0.92
#: Tool height that clears the open drawer's door panel (top at 0.888 m) whatever way the hand turns.
CLEAR_Z = 1.0
#: The drawer slides out along world +x; the hand pulls along -INTO.
INTO = (-1.0, 0.0, 0.0)
#: Tool targets stay above the drawer floor and in front of the base.
WORKSPACE = ((0.3, 0.15, 0.745), (1.05, 1.0, 1.2))
TAIL_S = 0.5


def inspect_drawer(xml: bytes, positions=(), joint_name: str = JOINT) -> dict:
    root = ElementTree.fromstring(xml)
    joints = root.findall(f"./worldbody//joint[@name='{joint_name}']")
    if len(joints) != 1 or joints[0].get("type") != "slide":
        raise ValueError(f"expected one slide joint named {joint_name}")
    joint = joints[0]
    lower, upper = map(float, joint.get("range", "").split())
    if not (math.isfinite(lower) and lower < 0 and upper == 0 and joint.get("limited") == "true"):
        raise ValueError("expected a limited slide with negative travel and upper stop at zero")
    result = {"joint": joint_name, "range_m": [lower, upper]}
    if positions:
        if not all(lower <= q <= upper for q in positions):
            raise ValueError("joint positions must be finite and within the declared range")
        result.update(initial_m=-positions[0], peak_m=-min(positions), final_m=-positions[-1])
    return result


def openings(positions, closed: float, range_m) -> list[float]:
    """Opening [m] of each simulated slide reading, measured from the closed position calibrated in the same run.

    The XML's upper stop is not where a simulated drawer comes to rest, so the opening is ``closed - q``, not ``-q``.
    """
    lower, upper = range_m
    within = lambda q: math.isfinite(q) and lower - LIMIT_SLACK <= q <= upper + LIMIT_SLACK  # noqa: E731
    if not within(closed):
        raise ValueError("the closed position must be finite and within the declared range")
    if not all(within(q) for q in positions):
        raise ValueError("joint positions must be finite and within the declared range")
    return [closed - q for q in positions]


def drawer_routine(take_out: bool):
    """The Eden routine of one drawer action: open, take the block to the counter when ``take_out``, shut."""
    import numpy as np

    into = np.asarray(INTO)

    def bar(tools) -> np.ndarray:
        from genesis.utils.geom import transform_by_quat

        pos, quat = tools.link_pose(KITCHEN, HANDLE_LINK)
        return np.asarray(pos) + transform_by_quat(np.asarray(BAR_IN_HANDLE), np.asarray(quat))

    def door_x(tools) -> float:
        return float(tools.link_pose(KITCHEN, DOOR_LINK)[0][0])

    def routine(tools):
        tools.note("take_out" if take_out else "open_close")
        yield tools.open_gripper()
        grip = tools.aim(into, (0.0, 0.0, 1.0))
        closed_bar = bar(tools)
        yield tools.move_to(closed_bar - 0.10 * into, rot=grip, timeout_s=4.0)
        yield tools.move_to(closed_bar + 0.004 * into, rot=grip, tolerance=0.005)
        yield tools.close_gripper()
        out = yield tools.move_to(closed_bar - OPEN_M * into, rot=grip, speed=0.05, tolerance=0.015, timeout_s=3.0)
        tools.note(f"pull {out.status} err {out.error_m:.3f} door x {door_x(tools):.3f}")
        yield tools.open_gripper()
        yield tools.move_by(-0.08 * into)
        if take_out:
            down = tools.aim((0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
            cube = np.asarray(tools.link_pose("cube", None)[0])
            # Over the drawer front, not through it: a straight line from the handle to the block sweeps the hand
            # through the door panel and shuts the drawer.
            yield tools.move_by((0.0, 0.0, CLEAR_Z - tools.tool_pos()[2]))
            yield tools.move_to((cube[0], cube[1], CLEAR_Z), rot=down, timeout_s=4.0)
            yield tools.move_to(cube + (0.0, 0.0, 0.10), rot=down)
            yield tools.move_to(cube, rot=down, tolerance=0.005)
            yield tools.wait(0.3)
            yield tools.close_gripper()
            tools.note(f"grasp: closed {tools.gripper_closure():.2f}")
            carry_z = COUNTER_TOP_Z + 2 * CUBE_HALF + 0.08
            yield tools.move_to((cube[0], cube[1], carry_z), rot=down)
            tools.note(f"holding {tools.holding()}")
            yield tools.move_to((PLACE_XY[0], PLACE_XY[1], carry_z), rot=down, tolerance=0.015)
            yield tools.move_to((PLACE_XY[0], PLACE_XY[1], COUNTER_TOP_Z + CUBE_HALF + 0.01), rot=down,
                                tolerance=0.015)
            yield tools.open_gripper()
            tools.note("place: released")
            yield tools.move_by((0.0, 0.0, 0.10), tolerance=0.015)
        # The closed fingers push on the bar, the hand turned as for the pull: turned a quarter about the approach the
        # level hand is out of the arm's reach there.
        yield tools.close_gripper()
        start = bar(tools) - 0.08 * into
        if tools.tool_pos()[2] > start[2] + 0.05:
            yield tools.move_to((start[0], start[1], CLEAR_Z), rot=grip, timeout_s=4.0)
        yield tools.move_to(start, rot=grip, timeout_s=4.0)
        # Stop where the fingertips meet the bar of the closed drawer, 2 mm in: pressed past the stop, the drawer
        # springs back out ~3 cm when the hand lets go.
        shut = closed_bar - (BAR_HALF_DEPTH + tools.tip_reach - 0.002) * into
        out = yield tools.move_to(shut, rot=grip, speed=0.05, tolerance=0.004, timeout_s=3.0)
        tools.note(f"push {out.status} err {out.error_m:.3f} door x {door_x(tools):.3f}")
        yield tools.wait(0.5)
        yield tools.move_by(-0.10 * into, speed=0.05, tolerance=0.015)
        yield tools.wait(TAIL_S + 0.5)

    routine.entity_names = (KITCHEN, "cube")
    return routine


@functools.cache
def _links(env) -> dict:
    kitchen = env.entities[KITCHEN]
    robot = [env.entities["robot"], env.entities["robot_gripper"]]
    door = kitchen.get_link(DOOR_LINK)
    return {
        "dof": kitchen.find_named_dofs([F30]).dofs_idx_local,
        "cube": {link.idx for link in env.entities["cube"].links},
        "counter": {kitchen.get_link(COUNTER_LINK).idx},
        "drawer": {link.idx for link in kitchen.links if link.name.startswith(INNER_BOX_PREFIX)} | {door.idx},
        "robot": {link.idx for entity in robot for link in entity.links},
        "handle": {kitchen.get_link(HANDLE_LINK).idx},
    }


def _touching(env, a: str, b: str, ids_a: str, ids_b: str) -> bool:
    import torch

    links = _links(env)
    hit = False
    for name_b in (["robot", "robot_gripper"] if b == "robot" else [b]):
        contacts = env.entities[a].get_contacts(with_entity=env.entities[name_b])
        link_a = torch.as_tensor(contacts["link_a"]).cpu().reshape(-1)
        link_b = torch.as_tensor(contacts["link_b"]).cpu().reshape(-1)
        valid = contacts.get("valid_mask")
        valid = torch.ones_like(link_a, dtype=torch.bool) if valid is None else torch.as_tensor(valid).cpu().reshape(-1)
        ia, ib = torch.tensor(sorted(links[ids_a])), torch.tensor(sorted(links[ids_b]))
        pair = (torch.isin(link_a, ia) & torch.isin(link_b, ib)) | (torch.isin(link_a, ib) & torch.isin(link_b, ia))
        hit = hit or bool((pair & valid).any())
    return hit


def _vector(tensor) -> list[float]:
    return [float(x) for x in tensor.reshape(-1).tolist()]


SIGNALS = {
    "joint.f30": Signal("m", f"genesis kitchen.get_dofs_pos({F30})",
                        lambda env: _vector(env.entities[KITCHEN].get_dofs_pos(dofs_idx_local=_links(env)["dof"]))[0]),
    "cube.pos": Signal("m", "genesis cube.get_pos(relative=True), world frame",
                       lambda env: _vector(env.entities["cube"].get_pos(relative=True))),
    "cube.quat": Signal("wxyz", "genesis cube.get_quat(relative=True), world frame",
                        lambda env: _vector(env.entities["cube"].get_quat(relative=True))),
    "robot.arm_q": Signal("rad", "genesis robot.get_dofs_pos()",
                          lambda env: _vector(env.entities["robot"].get_dofs_pos())),
    "robot.gripper_q": Signal("m", "genesis robot_gripper.get_dofs_pos()",
                              lambda env: _vector(env.entities["robot_gripper"].get_dofs_pos())),
    "contact.cube_counter": Signal("bool", f"genesis cube.get_contacts(kitchen) on link {COUNTER_LINK}",
                                   lambda env: _touching(env, "cube", KITCHEN, "cube", "counter")),
    "contact.cube_drawer": Signal("bool", f"genesis cube.get_contacts(kitchen) on links {INNER_BOX_PREFIX}* and "
                                  f"{DOOR_LINK}", lambda env: _touching(env, "cube", KITCHEN, "cube", "drawer")),
    "contact.cube_robot": Signal("bool", "genesis cube.get_contacts(robot, robot_gripper)",
                                 lambda env: _touching(env, "cube", "robot", "cube", "robot")),
    "contact.robot_handle": Signal("bool", f"genesis kitchen.get_contacts(robot, robot_gripper) on link {HANDLE_LINK}",
                                   lambda env: _touching(env, KITCHEN, "robot", "handle", "robot")),
}
TAKE_OUT = Action("take_out", drawer_routine(take_out=True), SIGNALS, WORKSPACE)
OPEN_CLOSE = Action("open_close", drawer_routine(take_out=False), SIGNALS, WORKSPACE)


def responses(rec) -> dict:
    """The drawer and block responses of a recording as ``{name: (value, unit)}``, from its frames alone.

    The opening is measured from frame 0, the settled reading before the first action.
    """
    import numpy as np

    q = rec.fields["joint.f30"]
    opening = np.asarray(openings(q.tolist(), float(q[0]), F30_RANGE_M))
    cube = rec.fields["cube.pos"]
    t = rec.fields["t"]
    tail = t > t[-1] - TAIL_S + 1e-9
    steps = np.concatenate([np.linalg.norm(np.diff(cube, axis=0), axis=1), np.abs(np.diff(opening))])
    return {
        "opening_peak": (float(opening.max()), "m"),
        "opening_final": (float(opening[-1]), "m"),
        "cube_displacement": (float(np.linalg.norm(cube[-1] - cube[0])), "m"),
        "cube_final_pos": (tuple(float(x) for x in cube[-1]), "m"),
        **{f"{name[8:]}_tail": (float(rec.fields[name][tail].mean()), "fraction")
           for name in rec.fields if name.startswith("contact.")},
        "max_step": (float(steps.max()) if len(steps) else 0.0, "m"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--xml", help="kitchen_scene.xml path or - for stdin")
    source.add_argument("--eden", action="store_true", help="use the installed Eden scene preset")
    parser.add_argument("--qpos", type=float, nargs="+", help="ordered slide positions in metres")
    args = parser.parse_args()
    if args.eden:
        from eden.options.scenes.robocasa365.base import Robocasa365Layout001Empty

        kitchen = Robocasa365Layout001Empty(style="style001").kitchen
        if JOINT not in kitchen.dofs_name:
            parser.error(f"Eden preset does not expose {JOINT}")
        xml = Path(kitchen.fetch_asset()).read_bytes()
    else:
        xml = sys.stdin.buffer.read() if args.xml == "-" else Path(args.xml).read_bytes()
    try:
        print(json.dumps(inspect_drawer(xml, args.qpos)))
    except (ElementTree.ParseError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
