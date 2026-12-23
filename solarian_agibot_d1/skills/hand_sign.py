"""The D1's hand signs: solarian-hand-signs' skill with the dog's mapping, caps and palm.

Left and right are the image's, which is the dog's own: its camera is not
mirrored, so a person pointing to their right points to image-left, the dog's
left, and the dog goes where they point. A webcam standing in for it must give
unmirrored frames too.
"""

from __future__ import annotations

import math

# Not under its own name: an older controller would find the generic skill at
# this module's old path, and start it without hearing its palm.
from solarian_hand_signs import HandSignSkill as _HandSignSkill
from solarian_hand_signs.tracker import check_commands

STOP_SIGN = "Open_Palm"
#: The longest walk (m, as the crow flies) and turn (deg) a sign may make.
MAX_WALK_M = 0.3
MAX_TURN_DEG = 45.0
POSTURES = frozenset({"stand_up", "lie_down", "lock"})
#: WalkSkill's parameters.
WALK_KEYS = frozenset({"forward_m", "lateral_m", "turn_deg"})


def check_d1_commands(commands: dict[str, dict]) -> None:
    """Raise ValueError unless every sign maps to a posture or a short walk, never a trick.

    ``commands`` maps each sign to its ``skill``, a controller tool name, and
    ``params``. The caps hold whatever the tool is called, and come first, so
    the error for a long walk under another name says it is too long.
    """
    for sign, command in check_commands(commands, STOP_SIGN).items():
        skill, params = command["skill"], command["params"]
        for key in sorted(WALK_KEYS & params.keys()):
            value = params[key]
            # bool is an int: `forward_m: true` would walk 1 m. The bound also
            # refuses nan, inf and an int too large for a float.
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not abs(value) < 1e6:
                raise ValueError(f"hand_sign: {sign}'s {key} must be a finite number; got {value!r}")
        # The distance walked, not each axis: a diagonal is longer than its sides.
        if math.hypot(params.get("forward_m", 0.0), params.get("lateral_m", 0.0)) > MAX_WALK_M:
            raise ValueError(f"hand_sign: {sign} may walk at most {MAX_WALK_M} m in all; got {dict(params)}")
        if abs(params.get("turn_deg", 0.0)) > MAX_TURN_DEG:
            raise ValueError(f"hand_sign: {sign} may turn at most {MAX_TURN_DEG:g} deg; got {dict(params)}")
        if skill == "posture":
            if params not in [{"posture": posture} for posture in POSTURES]:
                raise ValueError(f"hand_sign: {sign}'s posture takes only posture, one of {sorted(POSTURES)}; "
                                 f"got {dict(params)}")
        elif skill == "walk":
            if not params or not params.keys() <= WALK_KEYS:
                raise ValueError(f"hand_sign: {sign}'s walk takes one or more of {sorted(WALK_KEYS)} and nothing else; "
                                 f"got {dict(params)}")
        else:
            raise ValueError(f"hand_sign: on the D1 {sign} may only start 'posture' or 'walk'; got {skill!r}")


class D1HandSignSkill(_HandSignSkill):
    """Watch the dog's camera for hand signs: postures, short walks, and an open palm that always stops it.

    Bind it with ``{"camera": "head_camera", "signs": "signs"}``, never with a
    ``base`` key, or driving preempts it. See ``HandSignSkill`` for the rest.
    """

    @classmethod
    def check_commands(cls, commands: dict[str, dict]) -> None:
        check_d1_commands(commands)

    def setup(self):
        cfg = self.load_config()
        # Ignored, a project's shorter walks from before 0.2.0 would be the full default again.
        for old, new in (("walks", "commands: {<sign>: {skill: walk, params: {...}}}"),
                         ("direction_band_deg", "mediapipe: {direction_band_deg: ...}")):
            if old in cfg:
                raise ValueError(f"hand_sign: {old} moved in hand_sign.yaml; write it as {new}")
        stop_sign = cfg["stop_sign"]
        if stop_sign != STOP_SIGN:
            raise ValueError(f"hand_sign: the D1's stop_sign is always {STOP_SIGN}; got {stop_sign!r}")
        super().setup()
