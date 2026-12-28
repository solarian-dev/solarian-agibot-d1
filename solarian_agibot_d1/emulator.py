"""A D1 in memory: how ``dog_task`` answers the client's messages.

:class:`DogModel` is written from what the robot's ``dog_task`` was read to
do, not from anyone's emulator. The fake transport
drives it directly; :class:`UdpDog` puts it behind a UDP socket bound to
loopback (127.0.0.1) only, for the tests and for a rehearsal:

    python -m solarian_agibot_d1.emulator --log emulator.log

serves it on port 8081, and a robot process run with
``SOLARIAN_D1_HOST=127.0.0.1`` and the ``udp`` transport talks to it as to
the dog. Lines on its stdin stand in for the remote: ``takeover`` (L2+R2+A),
``level F`` (the speed level, F times the low one's speed) and ``quit``.
Every change it goes through is logged as an ``emulator:`` line.

It keeps what a client can get wrong: control goes to the SDK only while the
dog stands still, the last writer wins, motion is taken only with control,
and a stream that stops leaves the dog walking until the motion controller
below ``dog_task`` times it out (:attr:`DogModel.motion_timeout_s`, an
ASSUMPTION until measured on the robot). Every message the client may not
send lands in :attr:`DogModel.violations`.
"""

from __future__ import annotations

import argparse
import collections
import ipaddress
import json
import logging
import math
import signal
import socket
import sys
import threading
import time
from typing import Any

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.protocol import LEVELS, Cmd, OperatorCommand

# By its name, not __name__: run with -m, this module is __main__.
logger = logging.getLogger("solarian_agibot_d1.emulator")

#: ``control right`` values inside ``dog_task``.
RIGHT_REMOTE, RIGHT_SDK = 1, 3
#: m/s forward and lateral, rad/s yaw, for a full joystick axis at the speed
#: level ``low`` the robot is set to.
FULL_SCALE = {"forward": 1.0, "lateral": 0.5, "yaw": 1.0}
#: A made-up serial number: the repository never holds a real one.
FAKE_SN = "FAKE-D1-0000"
#: What the emulated robot reports in its ``version`` message.
#: ASSUMPTION: the message's shape; one key per module.
# As the real dog sends it: one text per module, under "version"; "mc" is motion control.
FAKE_VERSION = {"type": "version", "version": {"mc": "0.5.1-xg", "dog_task": "emulated"}}

#: The feedback's ``control_mode`` for each emulated posture, as the real dog reports it
#: (seen under the remote): ``init`` lying and damped, ``rl`` standing and ready to walk,
#: ``stay`` locked. Postures not listed
#: are reported by their own name.
CONTROL_MODE = {"stand_down": "init", "stand_up": "rl", "lock": "stay", "balance": "stay", "biped": "rl",
                "crawl": "stand_down"}
#: Speed at each level over the one at ``low``, and how each trick is named while it lasts.
LEVEL_FACTOR = {"low": 1.0, "mid": 2.0, "high": 3.0}
#: ASSUMPTION: the names, from the vendor's SDK; the robot's own were not recorded.
TRICK_TYPES = {OperatorCommand.JUMP: "jump", OperatorCommand.FORWARD_JUMP: "forward_jump",
               OperatorCommand.BACKFLIP: "back_flip", OperatorCommand.GREET: "greet",
               OperatorCommand.BIPED: "two_leg_stand"}
TRICK_S = 2.0
#: s the dog says ``emergency`` once limp, before ``init``, as recorded under the remote.
DAMPED_S = 10.0
#: rad the body leans at a full axis, as recorded: yaw and pitch.
FULL_LEAN = {"yaw": 0.42, "pitch": 0.26}
#: The only address the emulator binds.
LOOPBACK = "127.0.0.1"
#: s between state messages of each type, as the robot sends them; the rest go every period_s.
# The real dog: version about 1 Hz; feedback comes with every cycle (~93 Hz).
SLOW_TYPES = {"version": 1.0}


class DogModel:
    """One D1 as ``dog_task`` and its motion controller behave, without time of its own: call :meth:`step`."""

    #: s a client stays connected after its last heartbeat.
    app_timeout_s = 2.0
    #: s the motion controller keeps walking at the last joystick.
    motion_timeout_s = 0.5
    #: m/s or rad/s under which the dog counts as standing still.
    still = 0.05

    def __init__(self, posture: str = "stand_down", battery: float = 80.0, *, operator: bool = False):
        #: Take the operator's commands too, and say its level and what trick is under way.
        self.operator = operator
        self.level, self.turbo = "low", False
        self._trick: tuple[str, float] | None = None
        #: rad the body is turned over still feet in ``balance``: yaw, and pitch with the nose down.
        self.lean = [0.0, 0.0]
        self.right = RIGHT_REMOTE
        #: The speed level, as a multiple of the speed at level ``low`` (1).
        self.speed_factor = 1.0
        #: ``stand_down`` (lying), ``stand_up``, ``lock`` (standing, not walking).
        self.posture = posture
        self.battery = battery
        #: Body twist: forward, lateral (m/s), yaw (rad/s).
        self.velocity = [0.0, 0.0, 0.0]
        self.pose = [0.0, 0.0, 0.0]
        #: The real dog's odom_info carries its estimated position; off to test without it.
        self.reports_position = True
        self.now = 0.0
        self.heartbeat_at = -math.inf
        self.motion_at = -math.inf
        #: Every message the client sent, in order.
        self.received: list[dict[str, Any]] = []
        #: What the client sent that it never may, with why.
        self.violations: list[str] = []
        #: Action codes accepted, in order.
        self.accepted: list[int] = []
        #: Every action code received with a valid message, and whether it was taken, in order.
        self.cmds: list[tuple[int, bool]] = []
        self.heartbeats = 0
        #: Action codes the dog does as if it never got: a datagram lost on the Wi-Fi.
        self.ignored_cmds: set[int] = set()
        self._damped_at = 0.0

    # ---- what the client sends ---------------------------------------------
    def handle(self, message: dict[str, Any]) -> None:
        self.received.append(message)
        try:
            order = None
            if self.operator and message.get("type") == "cmd" and message.get("cmd") not in protocol.ALLOWED_CMDS:
                order = next((c for c in OperatorCommand if c.value == message["cmd"]), None)
            joystick = message.get("joystick") or [0.0] * 4
            lean = self.operator and self.posture == "balance" and not (
                joystick[protocol.FORWARD] or joystick[protocol.LATERAL])
            damping = self.operator and self.posture == "crawl" and message.get("cmd") == protocol.DAMPING
            protocol.check_outbound(message, operator=order, lean=lean, damping=damping)
        except protocol.ProtocolError as error:
            self.violations.append(str(error))
            return
        kind, role = message["type"], message["role"]
        if kind == "heartbeat":
            self.heartbeat_at = self.now
            self.heartbeats += 1
        elif kind == "cmd":
            code = message["cmd"]
            taken = self._cmd(code, role)
            self.cmds.append((int(code), taken))
            if taken:
                self.accepted.append(code)
        elif kind == "remote":
            self._remote(message["joystick"], role)

    def remote_app_takes_control(self) -> None:
        """A person presses L2+R2+A on the remote's app.

        ASSUMPTION: that it sends ``0xAA`` over the app's channel, as the
        robot's code allows; to be checked on the robot.
        """
        self.right = RIGHT_REMOTE

    def _may_drive(self, role: str) -> bool:
        return (self.right == RIGHT_REMOTE and role == "remote") or (self.right == RIGHT_SDK and role == "sdk")

    def _cmd(self, code: int, role: str) -> bool:
        """Whether the dog takes the action code."""
        if code in self.ignored_cmds:
            return False
        if self.operator and code in (OperatorCommand.TURBO_ON.value, OperatorCommand.TURBO_OFF.value):
            self.turbo = code == OperatorCommand.TURBO_ON.value  # Whoever has control.
        elif code == Cmd.REMOTE_CONTROL:
            self.right = RIGHT_REMOTE
        elif code == Cmd.SDK_CONTROL:
            if not self.stationary:
                return False
            self.right = RIGHT_SDK
        elif not self._may_drive(role):
            return False
        elif code == protocol.DAMPING:
            self.posture, self.velocity, self._damped_at = "emergency", [0.0, 0.0, 0.0], self.now
        elif (self.operator and code not in (Cmd.SIT_DOWN, Cmd.STAND_UP)
              and code in {c.value for c in OperatorCommand}):
            return self._order(OperatorCommand(code))
        elif code == Cmd.STAND_UP:
            # ASSUMPTION, not yet seen on the robot: that 0x7A also takes the dog out of lock.
            self.posture = "stand_up"
        elif code == Cmd.LOCK:
            # ASSUMPTION: that the dog locks only standing; lying it ignores it.
            if self.posture != "stand_up":
                return False
            self.posture = "lock"
            self.velocity = [0.0, 0.0, 0.0]
        elif code == Cmd.SIT_DOWN:
            # From standing the real dog crouches in place.
            self.posture = "crawl" if self.operator and self.posture in ("stand_up", "crawl") else "stand_down"
            self.velocity = [0.0, 0.0, 0.0]
        return True

    def _order(self, order: OperatorCommand) -> bool:
        """An operator command. ASSUMPTION: that tricks are ignored without Turbo and off its feet."""
        if order in LEVELS:
            self.level = LEVELS[order]
            self.speed_factor = LEVEL_FACTOR[self.level]
        elif order is OperatorCommand.STAY and self.posture == "stand_up":
            self.posture, self.velocity = "balance", [0.0, 0.0, 0.0]
        elif order is OperatorCommand.MOVE and self.posture == "balance":
            self.posture, self.lean = "stand_up", [0.0, 0.0]
        elif order is OperatorCommand.BIPED and self.posture == "biped":
            self.posture, self._trick, self.velocity = "stand_up", None, [0.0, 0.0, 0.0]
        elif order in TRICK_TYPES and self.turbo and self.posture == "stand_up":
            self._trick = TRICK_TYPES[order], self.now
            if order is OperatorCommand.BIPED:
                self.posture = "biped"
        else:
            return False
        return True

    def _remote(self, axes: list[float], role: str) -> None:
        if not self._may_drive(role):
            return
        if self.operator and self.posture == "balance":
            self.lean = [protocol.AXIS_SIGN * axes[protocol.YAW] * FULL_LEAN["yaw"],
                         protocol.AXIS_SIGN * axes[protocol.PITCH] * FULL_LEAN["pitch"]]
            self.motion_at = self.now
            return
        if self.posture not in ("stand_up", "biped", "crawl"):
            return
        scale = protocol.AXIS_SIGN * self.speed_factor
        self.velocity = [
            scale * axes[protocol.FORWARD] * FULL_SCALE["forward"],
            scale * axes[protocol.LATERAL] * FULL_SCALE["lateral"],
            scale * axes[protocol.YAW] * FULL_SCALE["yaw"],
        ]
        self.motion_at = self.now

    # ---- time ----------------------------------------------------------------
    @property
    def function(self) -> str:
        """Who has control, as ``feedback.function`` says it."""
        return "sdk" if self.right == RIGHT_SDK else "remote"

    @property
    def stationary(self) -> bool:
        return all(abs(v) < self.still for v in self.velocity)

    @property
    def connected(self) -> bool:
        return self.now - self.heartbeat_at < self.app_timeout_s

    def step(self, dt: float) -> None:
        self.now += dt
        if self.now - self.motion_at > self.motion_timeout_s:
            self.velocity, self.lean = [0.0, 0.0, 0.0], [0.0, 0.0]
        if self._trick and self.posture != "biped" and self.now - self._trick[1] > TRICK_S:
            self._trick = None
        if self.posture == "emergency" and self.now - self._damped_at > DAMPED_S:
            self.posture = "stand_down"
        forward, lateral, yaw_rate = self.velocity
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        self.pose = [x + (c * forward - s * lateral) * dt, y + (s * forward + c * lateral) * dt, yaw + yaw_rate * dt]

    # ---- what the dog sends ---------------------------------------------------
    def feedback(self) -> dict[str, Any]:
        return {
            "type": "feedback",
            "function": self.function,
            "control_mode": CONTROL_MODE.get(self.posture, self.posture),
            **self._motion(),
            "motor_temp": [30] * 16,
            "temp_flag": 0,
            "target_id": 0,
        }

    def _motion(self) -> dict[str, str]:
        if not self.operator:
            return {"motion_mode": "none", "motion_type": "none"}
        if not self.turbo:
            return {"motion_mode": "forbid", "motion_type": "forbid"}
        if self._trick:
            return {"motion_mode": "running", "motion_type": self._trick[0]}
        # Under the SDK the robot says "running" with no trick under way.
        return {"motion_mode": "running" if self.right == RIGHT_SDK else "rest", "motion_type": "unknown"}

    def dog_state(self) -> dict[str, Any]:
        forward, lateral, yaw_rate = self.velocity
        return {
            "type": "dog_state",
            "power": self.battery,
            "speed": math.hypot(forward, lateral),
            "angle": self.pose[2],
            "shift_speed": lateral,
            "angle_speed": yaw_rate,
            "temp": 30.0,
            "sn": FAKE_SN,
            "model": "D1",
        }

    @property
    def body_height(self) -> float:
        """m, as the real dog reports it standing and lying."""
        return {"stand_down": 0.09, "emergency": 0.09, "crawl": 0.20}.get(self.posture, 0.325)

    def odom_info(self) -> dict[str, Any]:
        forward, lateral, yaw_rate = self.velocity
        return {
            "type": "odom_info",
            "time_stamp": self.now,
            "v_body": [forward, lateral, 0.0],
            "omega_body": [0.0, 0.0, yaw_rate],
            **({"position": [self.pose[0], self.pose[1], self.body_height]} if self.reports_position else {}),
        }

    def imu_info(self) -> dict[str, Any]:
        yaw = self.pose[2] + self.lean[0]
        # Nose down is positive. On two legs the robot reads about -86 degrees.
        pitch = -1.5 if self.posture == "biped" else self.lean[1]
        return {
            "type": "imu_info",
            "quat": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
            "rpy": [0.0, pitch, yaw],
            "gyro": [0.0, 0.0, self.velocity[2]],
            "acc": [0.0, 0.0, 9.81],
        }

    def state_messages(self) -> list[dict[str, Any]]:
        """One of each state message; a connected client gets them."""
        level = [{"type": "speed_set", "level": self.level}]
        return [self.feedback(), self.dog_state(), self.odom_info(), self.imu_info(), dict(FAKE_VERSION), *level]


class UdpDog:
    """A :class:`DogModel` behind a UDP socket on loopback, with ``dog_task``'s networking.

    It answers the address that last sent it a heartbeat, while that client
    is connected, with every state message every :attr:`period_s`. ``port``
    0 takes a free one. Hold :attr:`lock` to touch :attr:`dog` while it runs.
    """

    period_s = 0.02

    def __init__(self, dog: DogModel | None = None, port: int = 0):
        self.dog = dog or DogModel()
        self.lock = threading.Lock()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind((LOOPBACK, port))
        except OSError:
            self.sock.close()
            raise
        assert ipaddress.ip_address(self.sock.getsockname()[0]).is_loopback
        self.sock.settimeout(0.01)
        self.client: tuple[str, int] | None = None
        #: Every datagram that was not a JSON object, raw.
        self.garbage: list[bytes] = []
        self.silent = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="d1-emulator", daemon=True)

    @property
    def port(self) -> int:
        return self.sock.getsockname()[1]

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.sock.close()

    def _run(self) -> None:
        last = time.monotonic()
        next_send = last
        slow_sent: dict[str, float] = {}
        while not self._stop.is_set():
            try:
                datagram, address = self.sock.recvfrom(65507)
            except socket.timeout:
                datagram = None
            now = time.monotonic()
            with self.lock:
                self.dog.step(now - last)
                last = now
                if datagram is not None:
                    message = protocol.decode(datagram)
                    if message is None:
                        self.garbage.append(datagram)
                    else:
                        self.dog.handle(message)
                        if message.get("type") == "heartbeat":
                            self.client = address
                if now >= next_send:
                    next_send = now + self.period_s
                    if self.client is not None and self.dog.connected and not self.silent:
                        for state in self.dog.state_messages():
                            every = SLOW_TYPES.get(state["type"])
                            if every is not None:
                                if now - slow_sent.get(state["type"], -1e9) < every:
                                    continue
                                slow_sent[state["type"]] = now
                            self.sock.sendto(json.dumps(state).encode(), self.client)

    def received_types(self) -> list[str]:
        with self.lock:
            return [message.get("type") for message in self.dog.received]


# ---- python -m solarian_agibot_d1.emulator ---------------------------------

#: The record format of the log.
LOG_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-4.4s [pid %(process)d] %(name)s: %(message)s"
#: s between looks at the dog for changes to log.
WATCH_PERIOD_S = 0.05
#: s between two velocity lines at least, and how much (m/s or rad/s) one
#: component must change for a new line.
VELOCITY_LOG_S, VELOCITY_LOG_CHANGE = 0.2, 0.01
#: Messages a long run keeps of what the client sent: they arrive at about 70 Hz.
KEEP_RECEIVED = 1000


def _log_changes(dog: UdpDog, stop: threading.Event) -> None:
    """Logs every change of the emulated dog as an ``emulator:`` line until ``stop``."""
    model = dog.dog
    with dog.lock:
        function, posture = model.function, model.posture
        velocity = list(model.velocity)
        cmds_seen, violations_seen = len(model.cmds), len(model.violations)
    velocity_at = -math.inf
    while not stop.wait(WATCH_PERIOD_S):
        lines: list[tuple[int, str]] = []
        with dog.lock:
            for code, taken in model.cmds[cmds_seen:]:
                lines.append((logging.INFO, f"emulator: cmd 0x{code:02X} {'accepted' if taken else 'ignored'}"))
            cmds_seen = len(model.cmds)
            if model.function != function:
                lines.append((logging.INFO, f"emulator: function {function} -> {model.function}"))
                function = model.function
            if model.posture != posture:
                lines.append((logging.INFO, f"emulator: posture {posture} -> {model.posture}"))
                posture = model.posture
            now = time.monotonic()
            changed = any(abs(a - b) > VELOCITY_LOG_CHANGE for a, b in zip(model.velocity, velocity))
            if changed and now - velocity_at >= VELOCITY_LOG_S:
                velocity, velocity_at = list(model.velocity), now
                # + 0.0 turns a -0.0 into 0.0.
                lines.append((logging.INFO, "emulator: velocity " + ",".join(f"{round(v, 3) + 0.0:.3f}" for v in velocity)))
            for violation in model.violations[violations_seen:]:
                lines.append((logging.WARNING, f"emulator: violation {violation}"))
            violations_seen = len(model.violations)
        for level, line in lines:
            logger.log(level, "%s", line)


def _interrupted(signum, frame):
    raise KeyboardInterrupt


def _serve_commands(dog: UdpDog, lines) -> None:
    """Runs the commands of ``lines`` until ``quit``; at their end, serves until interrupted."""
    for line in lines:
        words = line.split()
        if words == ["quit"]:
            return
        if words == ["takeover"]:
            with dog.lock:
                dog.dog.remote_app_takes_control()
            logger.info("emulator: takeover (L2+R2+A)")
        elif len(words) == 2 and words[0] == "level":
            try:
                factor = float(words[1])
            except ValueError:
                factor = math.nan
            if not 0.0 < factor <= 3.0:
                logger.warning("emulator: the level is a factor from 0 to 3, not %r", words[1])
                continue
            with dog.lock:
                dog.dog.speed_factor = factor
            logger.info("emulator: level %s", factor)
        elif words:
            logger.warning("emulator: unknown command %r; use takeover, level F or quit", line.strip())
    # stdin closed (run in the background): serve until a signal.
    while True:
        time.sleep(1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m solarian_agibot_d1.emulator",
        description="An emulated D1 on 127.0.0.1, for a rehearsal with SOLARIAN_D1_HOST=127.0.0.1. "
        "Commands on stdin: takeover, level F, quit.",
    )
    parser.add_argument("--port", type=int, default=protocol.ROBOT_PORT, help="UDP port on 127.0.0.1; 0 takes a free one")
    parser.add_argument("--posture", choices=["stand_down", "stand_up"], default="stand_down")
    parser.add_argument("--battery", type=float, default=80.0, help="percent")
    parser.add_argument("--speed-factor", type=float, default=1.0, help="the speed level, times level low's speed")
    parser.add_argument("--motion-timeout-s", type=float, default=DogModel.motion_timeout_s,
                        help="s the dog keeps walking at the last joystick")
    parser.add_argument("--log", metavar="FILE", help="also write the log to FILE")
    args = parser.parse_args(argv)
    if not 0.0 <= args.battery <= 100.0:
        parser.error("--battery is a percent, 0 to 100")
    if not 0.0 < args.speed_factor <= 3.0:
        parser.error("--speed-factor is from 0 to 3")
    if not args.motion_timeout_s > 0.0:
        parser.error("--motion-timeout-s must be positive")

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log:
        handlers.append(logging.FileHandler(args.log, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        model = DogModel(posture=args.posture, battery=args.battery)
        model.speed_factor = args.speed_factor
        model.motion_timeout_s = args.motion_timeout_s
        model.received = collections.deque(maxlen=KEEP_RECEIVED)
        try:
            dog = UdpDog(model, args.port)
        except OSError as error:
            logger.error("emulator: cannot bind %s:%d (%s)", LOOPBACK, args.port, error)
            return 1
        signal.signal(signal.SIGTERM, _interrupted)
        stop = threading.Event()
        watcher = threading.Thread(target=_log_changes, args=(dog, stop), name="d1-emulator-log", daemon=True)
        with dog:
            logger.info(
                "emulator: up on %s:%d posture=%s battery=%g speed_factor=%s motion_timeout_s=%s",
                LOOPBACK, dog.port, model.posture, model.battery, model.speed_factor, model.motion_timeout_s,
            )
            watcher.start()
            try:
                _serve_commands(dog, sys.stdin)
            except KeyboardInterrupt:
                pass
            finally:
                stop.set()
                watcher.join()
        logger.info("emulator: stopping heartbeats=%d violations=%d", model.heartbeats, len(model.violations))
        return 0
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    sys.exit(main())
