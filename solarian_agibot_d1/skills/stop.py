"""Stop the dog where it is, whatever was moving it."""

from __future__ import annotations

import time

from solarian.core.action import Action, ActionType
from solarian.core.execution import ExecutionMode
from solarian.core.skill import Skill

#: s of zero twist streamed: longer than the base's command timeout, so the
#: base sees the stop even when a tick or two is late, and longer than a held
#: palm's repeat (0.5 s) plus its trip to the controller, so driving does not
#: come back between two stops.
HOLD_S = 1.0


class D1StopSkill(Skill):
    """Stream a zero twist to ``params["base"]`` for :data:`HOLD_S`, then finish.

    Bound with ``{"base": "base"}``, starting it preempts every skill that
    moves the base, whoever started it: the controller stops the skills whose
    modules overlap. That is how the agent, a key and a hand sign stop a
    walk none of them started. It does not change the posture.
    """

    execution_mode = ExecutionMode.INLINE

    description = (
        "Stop now: the dog stops walking or turning, whatever was moving it, and stays in its posture. "
        "Use it whenever someone says stop, quieto, para, basta or wait."
    )
    parameters = {"type": "object", "properties": {}}
    examples = ({"params": {}, "when": "someone says stop, quieto or para while the dog walks"},)
    max_duration_s = HOLD_S + 1.0

    def setup(self):
        self.frequency = 20.0
        self._until = time.monotonic() + HOLD_S

    def control_step(self, dt):
        if time.monotonic() >= self._until:
            self.finish()
        return Action(
            action_type=ActionType.MODULE_ACTION,
            data={self.params["base"]: {
                "action_type": ActionType.SET_VELOCITY, "data": {}, "params": {"vx": 0.0, "vy": 0.0, "wz": 0.0},
            }},
        )
