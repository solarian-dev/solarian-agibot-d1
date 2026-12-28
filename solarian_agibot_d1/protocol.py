"""The D1's L1 protocol: JSON over UDP to ``dog_task`` on port 8081.

This module is the allow-list. It can build exactly three messages,
``heartbeat``, ``cmd`` (normal list or an explicit operator command) and ``remote``
(the virtual joystick, its buttons always zero), and :func:`encode` refuses
anything else, so no other type ``dog_task`` accepts (``recovery``,
``process_control``, the calibrations, ``speed_set_*``, which rewrite the
robot's speed file, ``wifi_hotspot_rename``, ...) can reach the socket.

What travels, as read from the robot's ``dog_task``:

- ``{"type": "heartbeat", "role": "sdk"}`` every 50 ms keeps the client in
  the robot's list of addresses it sends state to. It does not change who
  controls the robot.
- ``{"type": "cmd", "role": "sdk", "cmd": N}``: ``0xB3`` takes control for
  the SDK, accepted only while the robot stands still; ``0xAA`` hands it
  back to the remote, at once. The last writer wins, and the robot's own
  remote cannot take it back by itself, so a client that took control must
  give it back when it stops.
- ``{"type": "remote", "role": "sdk", "joystick": [4], "button": [14]}``:
  the joystick is ``[lateral, forward, yaw, pitch]``, each in [-1, 1], and a
  positive axis moves the robot the negative way. ``dog_task`` scales an
  axis by its speed limit with no dead zone, and sends a command only when a
  message arrives: it never sends a stop of its own when messages stop.
- Every state message is its own JSON object with a ``type``; ``feedback``
  carries ``function`` and the modes as text.
"""

from __future__ import annotations

import json
import math
from enum import Enum, IntEnum
from typing import Any

#: The robot's ``dog_task`` port; the robot sends state to the client's :data:`LOCAL_PORT`.
ROBOT_PORT = 8081
LOCAL_PORT = 8080
#: Other UDP ports on the robot: the factory channel (serial number,
#: calibration, updates), the calibration ports and the internal command
#: ports. Nothing is ever sent to them.
FORBIDDEN_PORTS = frozenset({9080, 9081, *range(9090, 9096), 43900, 43988, 43996, 43997, 43999})
ROLE = "sdk"
HEARTBEAT_PERIOD_S = 0.05
JOYSTICK_AXES = 4
BUTTON_COUNT = 14

#: Joystick array positions.
LATERAL, FORWARD, YAW, PITCH = 0, 1, 2, 3
#: A positive axis moves the robot the negative way.
#: ASSUMPTION for the yaw and pitch axes and for which way is left: read from
#: the binary for the scaling, to be confirmed on the robot one axis at a time.
AXIS_SIGN = -1.0


class OperatorCommand(Enum):
    """L1 CmdCode names, separate from generic integer commands and app_cmd.

    https://github.com/zsibot/genisom_L1_sdk/blob/main/include/zsibot_sdk/zsibot_define.h
    GREET does not document a second, independent paw action. CRAWL_FORWARD
    can move immediately. Never treat it as a stationary height adjustment:
    CRAWL lowers the standing dog in place and RISE stands it up from there.
    BIPED sent again on two legs comes down (the vendor's example,
    example/sdk_control.cpp). None of these three uses of a code, nor
    TURBO_ON and TURBO_OFF, has been tried from the SDK on a D1 Ultra.
    """

    STAY = 0x9A
    MOVE = 0x8A
    SLOW = 0xAE
    MODERATE = 0xAF
    FAST = 0xB0
    JUMP = 0x01
    FORWARD_JUMP = 0x02
    BACKFLIP = 0x03
    GREET = 0x04
    BIPED = 0x05
    CRAWL_FORWARD = 0x09
    CRAWL = 0x6A
    RISE = 0x7A
    #: LAB mode, which the tricks need. The robot does not check who has control.
    TURBO_ON = 0xC1
    TURBO_OFF = 0xC2


LEVELS = {OperatorCommand.SLOW: "low", OperatorCommand.MODERATE: "mid", OperatorCommand.FAST: "high"}
MODES = {OperatorCommand.STAY: "stay", OperatorCommand.MOVE: "rl", OperatorCommand.CRAWL: "stand_down",
         OperatorCommand.RISE: "rl"}
TURBO = {OperatorCommand.TURBO_ON: True, OperatorCommand.TURBO_OFF: False}


class Cmd(IntEnum):
    """Ordinary commands. Additional named operations require OperatorCommand.

    Left out on purpose: the emergency stop (``0x5A``; it can leave the legs
    damping, so the robot may fold), tricks and the LAB mode they need, the
    speed levels (no control check on the robot), and the undocumented codes.
    """

    SIT_DOWN = 0x6A
    STAND_UP = 0x7A
    MOVE_MODE = 0x8A
    BALANCE_STAND = 0x9A
    LOCK = 0x9B
    #: Control to the robot's remote; accepted in any state.
    REMOTE_CONTROL = 0xAA
    #: Control to the SDK; accepted only while the robot stands still.
    SDK_CONTROL = 0xB3


#: The vendor's emergency stop, which leaves the legs limp. Not one of :class:`Cmd` nor an :class:`OperatorCommand`:
#: only ``send_damping`` sends it, to lie the dog down from its crouch (:attr:`D1Bridge.crouch_first`). Never a stop.
#: ASSUMPTION, not yet seen on the robot: that from the SDK it does what the remote's damping does there.
DAMPING = 0x5A
ALLOWED_CMDS = frozenset(int(code) for code in Cmd)
OUTBOUND_TYPES = frozenset({"heartbeat", "cmd", "remote"})
_KEYS = {
    "heartbeat": {"type", "role"},
    "cmd": {"type", "role", "cmd"},
    "remote": {"type", "role", "joystick", "button"},
}


class ProtocolError(ValueError):
    """A message the client may not send."""


def heartbeat() -> dict[str, Any]:
    return {"type": "heartbeat", "role": ROLE}


def cmd(code: int) -> dict[str, Any]:
    """An action code from :class:`Cmd`."""
    if isinstance(code, bool) or not isinstance(code, int) or int(code) not in ALLOWED_CMDS:
        raise ProtocolError(f"D1: action code {code!r} is not on the allow-list")
    return {"type": "cmd", "role": ROLE, "cmd": int(code)}


def remote(forward: float, lateral: float, yaw: float) -> dict[str, Any]:
    """The virtual joystick for a normalized body twist, each axis in [-1, 1].

    Pitch stays 0 and every button 0: some button combinations stand the
    robot up, lay it down or stop it.
    """
    axes = [0.0] * JOYSTICK_AXES
    for index, value in ((FORWARD, forward), (LATERAL, lateral), (YAW, yaw)):
        value = float(value)
        if not math.isfinite(value) or abs(value) > 1.0:
            raise ProtocolError(f"D1: joystick axes are finite and within [-1, 1], got {value!r}")
        # 0.0 rather than -0.0 for a still axis.
        axes[index] = AXIS_SIGN * value if value else 0.0
    return {"type": "remote", "role": ROLE, "joystick": axes, "button": [0.0] * BUTTON_COUNT}


def lean(yaw: float, pitch: float) -> dict[str, Any]:
    """The joystick that turns the body over still feet in ``stay``. Positive: to its left, and nose down.

    The joystick inverts this axis as it does the others, as seen on the robot.
    """
    message = remote(0.0, 0.0, yaw)
    pitch = float(pitch)
    if not math.isfinite(pitch) or abs(pitch) > 1.0:
        raise ProtocolError(f"D1: joystick axes are finite and within [-1, 1], got {pitch!r}")
    message["joystick"][PITCH] = AXIS_SIGN * pitch if pitch else 0.0
    return message


def check_outbound(message: Any, *, operator: OperatorCommand | None = None, lean: bool = False,
                   damping: bool = False) -> None:
    """Require a normal packet or an exact match to the supplied operator command.

    ``lean``: the caller has just seen the dog in ``stay``, so the joystick may pitch it, and not walk it.
    ``damping``: it has just seen it crouched and still, so this one packet may be :data:`DAMPING`, and nothing else.
    """
    if not isinstance(message, dict):
        raise ProtocolError(f"D1: a message is a JSON object, got {type(message).__name__}")
    kind = message.get("type")
    if kind not in OUTBOUND_TYPES:
        raise ProtocolError(f"D1: the client never sends {kind!r} messages")
    if set(message) != _KEYS[kind]:
        raise ProtocolError(f"D1: a {kind} message has exactly {sorted(_KEYS[kind])}, got {sorted(message)}")
    if message["role"] != ROLE:
        raise ProtocolError(f"D1: the client's role is {ROLE!r}, got {message['role']!r}")
    if damping:
        if kind != "cmd" or type(message["cmd"]) is not int or message["cmd"] != DAMPING:
            raise ProtocolError("D1: only the damping code goes out as damping")
        return
    if operator is not None:
        if (not isinstance(operator, OperatorCommand) or kind != "cmd"
                or type(message["cmd"]) is not int or message["cmd"] != operator.value):
            raise ProtocolError("D1: unexpected operator command")
        return
    if kind == "cmd":
        code = message["cmd"]
        if isinstance(code, bool) or not isinstance(code, int) or code not in ALLOWED_CMDS:
            raise ProtocolError(f"D1: action code {code!r} is not on the allow-list")
    elif kind == "remote":
        axes, buttons = message["joystick"], message["button"]
        if not isinstance(axes, list) or len(axes) != JOYSTICK_AXES:
            raise ProtocolError(f"D1: the joystick has {JOYSTICK_AXES} axes")
        for value in axes:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ProtocolError(f"D1: joystick axes are numbers, got {value!r}")
            if not math.isfinite(value) or abs(value) > 1.0:
                raise ProtocolError(f"D1: joystick axes are finite and within [-1, 1], got {value!r}")
        if axes[PITCH] != 0 and not lean:
            raise ProtocolError("D1: the client never pitches the body outside stay")
        if lean and (axes[FORWARD] or axes[LATERAL]):
            raise ProtocolError("D1: a lean never asks for a walk")
        if buttons != [0.0] * BUTTON_COUNT:
            raise ProtocolError(f"D1: the client sends {BUTTON_COUNT} buttons, all zero")


def encode(message: dict[str, Any], *, operator: OperatorCommand | None = None, lean: bool = False,
           damping: bool = False) -> bytes:
    """The datagram for ``message``, after :func:`check_outbound`."""
    check_outbound(message, operator=operator, lean=lean, damping=damping)
    return json.dumps(message, separators=(",", ":"), allow_nan=False).encode()


def decode(datagram: bytes) -> dict[str, Any] | None:
    """A state message from the robot, or None for anything that is not a JSON object with a text ``type``."""
    try:
        message = json.loads(datagram)
    except (ValueError, RecursionError):  # not UTF-8, not JSON, or nested too deep
        return None
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        return None
    return message


# ---- state from the robot ----------------------------------------------------

#: ``feedback.function`` while the SDK has control. ``dog_task`` sends it as
#: text; L1's documentation gives the SDK's function as the number 3.
#: ASSUMPTION: the exact text, to be read from the robot's first feedback.
SDK_FUNCTIONS = frozenset({"sdk", "fm_sdk", "3"})


def text(value: Any) -> str:
    """A state field as lower-case text, whether the robot sent text or a number."""
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip().lower()


def sdk_has_control(feedback: dict[str, Any]) -> bool:
    return text(feedback.get("function")) in SDK_FUNCTIONS


def number(value: Any) -> float | None:
    """A finite number from a state field, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:  # JSON integers have no limit
        return None
    return value if math.isfinite(value) else None


def vector(value: Any, length: int) -> list[float] | None:
    """A list of ``length`` finite numbers from a state field, else None."""
    if not isinstance(value, list) or len(value) < length:
        return None
    numbers = [number(v) for v in value[:length]]
    return None if any(v is None for v in numbers) else numbers
