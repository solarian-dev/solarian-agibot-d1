"""Stand the dog up, lay it down or lock it standing."""

from __future__ import annotations

import time

import numpy as np
from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode
from solarian.core.skill import Skill
from solarian_agibot.skills.walk import wrap_angle

from solarian_agibot_d1.actions import D1Action

POSTURES = {"stand_up": D1Action.STAND_UP, "lie_down": D1Action.LIE_DOWN, "lock": D1Action.LOCK}
#: The odometry must move less than this (m, rad) over SETTLE_S to count as still:
#: the robot refuses a posture change while it walks.
STILL_M, STILL_RAD = 0.005, 0.01
SETTLE_S = 0.5
#: Fails if the base is not still by then.
GIVE_UP_S = 3.0


class D1PostureSkill(Skill):
    """Stop ``params["base"]``, wait until its odometry is still, then send one posture change and finish.

    The robot changes posture only while Solarian has it (after a
    person resumed control) and it stands still, and locks only standing; otherwise
    the base refuses, logs it on the robot and emits
    :attr:`D1Event.POSTURE_REFUSED`. Ending here means the change was sent,
    not that the dog did it. ``lock`` keeps the dog standing and the base
    does not walk it until ``stand_up`` (or ``lie_down``) is sent.
    """

    execution_mode = ExecutionMode.INLINE

    description = (
        "Stand up from lying (stand_up), lie down (lie_down), or lock: stay standing still and refuse to walk "
        "(lock, only while standing; stand_up ends it). Stops the robot and waits until it is still first. "
        "Ending means the request was sent, not that the robot did it: it obeys only while Solarian has it "
        "from its remote. It must be standing, and not locked, to walk."
    )
    parameters = {
        "type": "object",
        "properties": {"posture": {"type": "string", "enum": list(POSTURES)}},
        "required": ["posture"],
    }
    examples = (
        {"params": {"posture": "lie_down"}, "when": "someone says lie down, rest, or échate"},
        {"params": {"posture": "stand_up"}, "when": "someone says stand up or levantate"},
        {"params": {"posture": "lock"}, "when": "someone asks it to stay standing where it is until told otherwise (stay, quedate ahí parado)"},
    )
    max_duration_s = GIVE_UP_S + 1.0

    def setup(self):
        posture = self.params.get("posture")
        if posture not in POSTURES:
            self.fail(f"unknown posture {posture!r}; one of {', '.join(POSTURES)}")
        self._action_type = POSTURES[posture]
        self.frequency = 20.0
        self._give_up_at = time.monotonic() + GIVE_UP_S
        #: The pose the base has held, and since when.
        self._held: np.ndarray | None = None
        self._held_since = 0.0

    def _pose(self) -> np.ndarray | None:
        buffer = self.observations.get(self.params["base"])
        obs = None if buffer is None else buffer.latest()
        if obs is None:
            return None
        try:
            return np.array([float(obs[axis].value) for axis in ("x", "y", "yaw")])
        except (KeyError, AttributeError, TypeError, ValueError):
            return None

    def _send(self, action_type, params) -> Action:
        return Action(
            action_type=ActionType.MODULE_ACTION,
            data={self.params["base"]: {"action_type": action_type, "data": {}, "params": params}},
        )

    def control_step(self, dt):
        now = time.monotonic()
        pose = self._pose()
        if pose is not None and self._held is not None and (
            np.hypot(*(pose[:2] - self._held[:2])) <= STILL_M and abs(wrap_angle(pose[2] - self._held[2])) <= STILL_RAD
        ):
            if now - self._held_since >= SETTLE_S:
                self.finish()
                token = self.params.get("request_id")
                return self._send(self._action_type, {"request_id": token} if token else {})
        elif pose is not None:
            self._held, self._held_since = pose, now
        if now >= self._give_up_at:
            self.fail("the robot did not stand still, so the posture was not sent")
        return self._send(ActionType.SET_VELOCITY, {"vx": 0.0, "vy": 0.0, "wz": 0.0})
