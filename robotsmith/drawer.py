"""Inspect the first drawer in Eden's RoboCasa365 layout001/style001."""

import argparse
import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree

JOINT = "f27_stack_1_main_group_1_slidejoint"
#: How far [m] a simulated slide may read past its declared range: the solver lets it sink into its stops.
LIMIT_SLACK = 1e-4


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
