"""Actions applied to a built environment, recorded step by step with units and sources, and read back offline.

    from robotsmith import drawer, environments as envs, interactions

    built = envs.build(envs.drawer_initial_state())
    interactions.run(built, drawer.TAKE_OUT, "runs/take_out-1")   # checks the initial state, then acts
    rec = interactions.load("runs/take_out-1")                    # files only
    drawer.responses(rec)

An action is an Eden scripted routine plus the signals a case reads at every control step. A recording holds frame 0
(after the settle of ``Built.check``, before the first action) and one frame per step, each field with its unit and
where it was read. Actions carry no success label: judging a recording is the task's job.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

import numpy as np

TRAJECTORY = "trajectory.npz"
RECORDING = "recording.json"
PEAK_SPEED = 0.12
#: Status of a recording whose routine returned; anything else did not run to its end.
FINISHED = "finished"


@dataclasses.dataclass(frozen=True)
class Signal:
    """One quantity read from the environment at every step: its unit, where it comes from, and how to read it."""

    unit: str
    source: str
    read: Callable


@dataclasses.dataclass(frozen=True)
class Action:
    """A repeatable action: an Eden routine (a generator over ``Tools``) and the signals its case records."""

    name: str
    routine: Callable
    signals: dict[str, Signal]
    workspace: tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclasses.dataclass
class Recording:
    meta: dict
    fields: dict[str, np.ndarray]

    def unit(self, name: str) -> str:
        return self.meta["fields"][name]["unit"]


def run(built, action: Action, out) -> Path:
    """Check ``built``'s initial state, then run ``action`` from it and write the recording to ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    env = built.env
    check = built.check()
    meta = {"action": action.name, "state_sha256": built.state.sha256(), "check": check.to_dict(), "dt": env.dt,
            "versions": _versions(), "fields": {"t": {"unit": "s", "source": "control steps since frame 0"}}}
    meta["fields"].update({name: {"unit": s.unit, "source": s.source} for name, s in action.signals.items()})
    if not check.valid:
        meta["status"] = "invalid_initial_state"
        _write_json(out / RECORDING, meta)
        return out

    frames = [_read(env, action, 0.0)]
    actions: dict[str, list] = {}
    demo = _demonstrator(env, action)
    demo.reset()
    steps_left = int(env.max_episode_length) - int(env.episode_length_buf[0]) - 1
    meta["status"] = "timeout"
    for step in range(1, steps_left + 1):
        command = demo.act()
        env.step(command)
        if bool(env.reset_buf.any()):
            meta["status"] = "reset"
            break
        for key, value in command.items():
            actions.setdefault(f"action.{key}", []).append(_floats(value))
        frames.append(_read(env, action, step * env.dt))
        if bool(demo.done[0]):
            meta["status"] = FINISHED
            break
    meta["trace"] = demo.trace(0)
    meta["fields"].update({key: {"unit": "eden action", "source": f"RoutineDemonstrator.act()[{key[7:]!r}], applied "
                                 "after the frame before it"} for key in actions})

    fields = {name: np.asarray([frame[name] for frame in frames]) for name in frames[0]}
    fields.update({key: np.asarray(values) for key, values in actions.items()})
    tmp = out / f"{TRAJECTORY}.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **fields)
    os.replace(tmp, out / TRAJECTORY)
    meta["trajectory_sha256"] = _sha256(out / TRAJECTORY)
    _write_json(out / RECORDING, meta)
    return out


def load(out) -> Recording:
    """The recording in ``out``, refused when the trajectory is not the one recorded or a field lacks a unit."""
    out = Path(out)
    meta = json.loads((out / RECORDING).read_text())
    if meta["status"] == "invalid_initial_state":
        return Recording(meta, {})
    if _sha256(out / TRAJECTORY) != meta["trajectory_sha256"]:
        raise ValueError(f"{out / TRAJECTORY} is not the trajectory {out / RECORDING} recorded")
    with np.load(out / TRAJECTORY) as data:
        fields = {name: data[name] for name in data.files}
    described = meta["fields"]
    missing = sorted(set(fields) ^ set(described))
    unlabelled = sorted(n for n, d in described.items() if not d.get("unit") or not d.get("source"))
    if missing or unlabelled:
        raise ValueError(f"fields without a unit and source: {missing + unlabelled}")
    return Recording(meta, fields)


def _demonstrator(env, action: Action):
    from eden.extensions.scripted_demos.routines import RoutineDemonstrator

    return RoutineDemonstrator(env, action.routine, workspace=action.workspace, peak_speed=PEAK_SPEED,
                               speed_range=(1.0, 1.0))


def _read(env, action: Action, t: float) -> dict:
    frame = {"t": t}
    for name, signal in action.signals.items():
        frame[name] = signal.read(env)
    return frame


def _floats(value) -> list[float]:
    return [float(x) for x in value.reshape(-1).tolist()]


def _versions() -> dict[str, str | None]:
    found = {}
    for name in ("robotsmith", "eden-world", "genesis-world", "torch"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)
