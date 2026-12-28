"""The robot process's one link to the D1's ``dog_task``.

Every D1 bus in the robot process attaches to one bridge (:data:`REGISTRY`),
which:

- starts with the robot under its remote, and takes it only when asked
  (:meth:`D1Bridge.resume`): it sends ``0xB3`` while the dog
  stands still, and commands once the robot's ``feedback`` says the SDK has
  control. Solarian never takes the robot by itself;
- stops commanding while the robot's state is late (:data:`STATE_MAX_AGE_S`),
  and yields when the robot says someone else has control, when its state
  stops arriving (:attr:`D1Bridge.state_lost_s`), when its battery is low or when the
  dog walks faster than its speed level allows (:data:`OVERSPEED`);
- after a yield, a refused take and on close, gives control back to the
  remote: a zero joystick and ``0xAA``, again every :data:`GIVE_BACK_EVERY_S`
  until fresh ``feedback`` explicitly says ``remote``. One lost
  datagram must not leave it with the SDK: the robot's remote cannot take it
  back by itself;
- streams the walking twist as the joystick while there is one, and zeros
  for a second after, also when it stops commanding mid-walk, clamped to
  the dog's own speed level (:data:`LEVEL_TWIST`) and with a dead zone;
- stands the dog up, lays it down or locks it standing when asked, only
  with control and the dog still (and standing, to lock);
- commands only a robot whose ``version`` message gives a motion control
  (``version.mc``) in :data:`ALLOWED_FIRMWARE`.

Over the read-only transport it observes only: no ``cmd``, no ``remote``.

Two locks: ``_lock`` guards the state the cycle and the callers share, and
``_cmd_lock`` orders every action code, so a ``0xB3`` from :meth:`resume`
never lands after the ``0xAA`` of a close.
"""

from __future__ import annotations

import atexit
import logging
import math
import signal
import threading
import time
from typing import Any

import numpy as np

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.common.bridge import BridgeRegistry, PeriodicBridge, TwistStream, integrate_odometry
from solarian_agibot_d1.common.operator import OperatorWatch
from solarian_agibot_d1.protocol import Cmd
from solarian_agibot_d1.turbo import MAX_GAP_S, TurboMonitor, on_two_legs
from solarian_agibot_d1.transport import MOTION_WATCHDOG_S, D1Transport, make_transport

logger = logging.getLogger(__name__)

#: Actuator ids of the base's x, y and yaw.
BASE_IDS = range(0, 3)
#: The base's height axis: how far the dog stands, 0 lying to 100 standing.
HEIGHT_ID = 3
#: m, ``odom_info.position`` z of the real dog standing and lying (seen under the remote).
STANDING_HEIGHT_M, LYING_HEIGHT_M = 0.325, 0.09
#: Highest body (m) that may go limp: crouched it was measured at 0.18 to 0.22.
CROUCHED_HEIGHT_M = 0.25
#: ``feedback.control_mode`` values in which a twist reaches the robot: the
#: dog stands on its gait (seen under the remote). Lying (``init``),
#: rising or crawling, it streams zeros.
#: ASSUMPTION, not yet seen on the robot: that the dog reports ``rl`` standing under the SDK too.
#: Both ``stay`` (balance) and ``lock`` (fixed) inhibit walking.
WALKING_MODES = frozenset({"rl"})

#: s a twist lasts without a new one, and zeros keep streaming after it.
TWIST_TIMEOUT_S = 0.3
STOP_STREAM_S = 1.0
#: s without valid telemetry before stopping and requiring another resume.
STATE_MAX_AGE_S = 0.5
#: s it may age before the link counts as lost and control goes back to the
#: remote, unless :attr:`D1Bridge.state_lost_s` says otherwise. A brief gap still disarms motion.
STATE_LOST_S = 3.0
#: s ``feedback`` (~93 Hz on the real dog) may age before control is unknown.
FEEDBACK_MAX_AGE_S = STATE_MAX_AGE_S
#: s to wait for ``feedback`` to confirm control after ``0xB3``.
TAKE_TIMEOUT_S = 3.0
#: s between attempts to give control back, until the robot confirms it.
GIVE_BACK_EVERY_S = 0.25
#: s of zero joysticks before the first ``0xAA`` of a dog that walked: once it
#: is taken the SDK's joystick is ignored, so one lost zero would leave the
#: last walking command standing.
BRAKE_BEFORE_GIVE_BACK_S = 0.1
#: On close: s to wait for the robot to confirm, with an ``0xAA`` every
#: :data:`GIVE_BACK_EVERY_S`: a short Wi-Fi drop must not lose them all.
CLOSE_CONFIRM_S = 2.5
#: s after which a posture the robot has not confirmed is warned about.
POSTURE_CONFIRM_S = 7.0
#: s ``odom_info`` and ``imu_info`` may age before the pose is held.
ODOMETRY_MAX_AGE_S = 0.5
#: Percent of battery under which Solarian hands the robot back, unless :attr:`D1Bridge.battery_floor` says otherwise.
#: ASSUMPTION: that ``dog_state.power`` is the battery in percent.
BATTERY_FLOOR = 20.0
#: m/s and rad/s under which the dog counts as still.
STILL = 0.05
#: m/s and rad/s under which a component is sent as 0: ``dog_task`` has no
#: dead zone, so a stray 0.001 would creep.
DEAD_ZONE = np.array([0.02, 0.02, 0.03])
#: What a full joystick axis means at each speed level: forward and lateral m/s, yaw rad/s, as the
#: robot reports them in ``speed_set``. They are the only speed limit of the bridge.
LEVEL_TWIST = {"low": (1.0, 0.5, 1.0), "mid": (2.0, 0.8, 2.0), "high": (3.0, 1.0, 3.0)}
#: s a level the robot reported holds. It reports it about once a second.
LEVEL_MAX_AGE_S = 3.5
#: s after asking for another level in which the robot may still be walking at the old one.
LEVEL_CHANGE_S = 3.0
#: How much faster than its level the robot may be measured before the bridge stops: under the remote it
#: reached 1.27 m/s at ``low``. Then it is at another level than it reported, or walks on its own.
OVER_LEVEL, OVERSPEED = 1.3, np.array([0.25, 0.2, 0.4])
#: The m/s forward and rad/s that lean the body in ``stay`` as far as the remote's stick does: about
#: 24 degrees to each side, 14 up and 17 down.
FULL_LEAN = np.array([0.25, 0.4])
#: Firmware versions the bridge commands. A robot that reports none of
#: these in its ``version`` messages is observed only.
#: ASSUMPTION: that the motion controller's version is in those messages.
ALLOWED_FIRMWARE = frozenset({"0.5.1-xg"})
#: How a person gets a dog back from an SDK's control the bridge cannot give back.
HAND_BACK_HOWTO = (
    "press L2+R2+A on the remote's app; with the dog lying still, "
    "`SOLARIAN_D1_HOST=<dog IP> python -m solarian_agibot_d1.control_probe --give-back --out <new file>` "
    "also hands it back"
)


def motion_control_version(message: dict[str, Any]) -> str | None:
    """The motion control's version in a ``version`` message (``{"version": {"mc": ...}}``), or None."""
    modules = message.get("version")
    value = modules.get("mc") if isinstance(modules, dict) else None
    return value.strip() if isinstance(value, str) else None


def battery_percent(state: dict[str, Any] | None) -> float | None:
    value = protocol.number(state.get("power")) if state is not None else None
    return value if value is not None and 0.0 <= value <= 100.0 else None


class D1Bridge(PeriodicBridge):
    period_s = 0.02
    thread_name = "d1-bridge"
    report_every_s = 10.0
    #: Half the transport's watchdog: a stall this long is warned about
    #: before the watchdog stops the dog.
    gap_warn_s = MOTION_WATCHDOG_S / 2
    #: Percent of battery to take and keep control. 0: whoever operates the dog watches its battery.
    battery_floor: float = BATTERY_FLOOR
    #: Whether walking past :data:`OVERSPEED` hands the robot back. False: it is only braked while it lasts.
    overspeed_hands_back: bool = True
    #: s without valid telemetry before control goes back to the remote. Until then zeros are sent.
    state_lost_s: float = STATE_LOST_S
    #: Drive inside the operator's modes too: in ``stay`` a twist leans the body, forward puts
    #: its nose down.
    operator_drive: bool = False
    #: Lie down in two steps: the first :attr:`Cmd.SIT_DOWN` only crouches the standing dog, as its firmware does,
    #: and one more, crouched and still, sends :data:`protocol.DAMPING`. False: that code never goes out.
    crouch_first: bool = False
    #: Whether the last posture sent was the damping.
    damped: bool = False
    #: ``feedback.control_mode`` in the last cycle.
    mode: str | None = None

    def __init__(self, transport: D1Transport):
        super().__init__()
        self.transport = transport
        self._turbo = TurboMonitor()
        #: Since when no joystick goes out, or None.
        self._unsent_since: float | None = None
        self._lock = threading.Lock()
        self._cmd_lock = threading.Lock()
        self.watch = OperatorWatch("D1", None)
        # The robot starts under its remote; resume() takes it.
        self.watch.operator = "remote"
        self.twist = TwistStream(TWIST_TIMEOUT_S, STOP_STREAM_S)
        #: When ``0xB3`` went out, while waiting for ``feedback`` to confirm it.
        self.taking_since: float | None = None
        #: Whether this bridge sent ``0xB3`` since the robot last confirmed the remote has control.
        self.took_control = False
        #: Whether control is being given back, until the robot confirms it, and since when.
        self.giving_back = False
        self.giving_back_since = -math.inf
        #: Whether a feedback since open said the remote has the dog: an SDK
        #: holder found after that is another client, not a dead process.
        self.seen_remote = False
        #: When the last ``0xAA`` of this give-back went out, ``-inf`` before the first.
        self._gave_back_at = -math.inf
        #: Whether a nonzero joystick went out since the robot last confirmed the remote has control.
        self._walked = False
        #: Until when a give-back sends only zeros, before its first ``0xAA``.
        self._brake_until = -math.inf
        #: The SIGHUP handler installed by :meth:`open`, or None.
        self._on_hangup: Any = None
        #: Set once close or exit began: nothing is commanded or asked for after.
        self.closing = False
        #: Whether the last cycle could command the robot.
        self.can_command = False
        #: What the robot reports, as of the last cycle.
        self.sdk_has_control = False
        self.link_ok = False
        self.remote_confirmed = False
        self._last_good_at = -math.inf
        self.battery: float | None = None
        self.firmware_ok = False
        self.stationary = False
        #: The base's x, y (m) and yaw (rad), integrated from the robot's body velocity.
        self.odometry = np.zeros(3)
        #: m, the body's height as the robot reports it, or None when its odometry is stale.
        self.body_height: float | None = None
        self._measured_pose: tuple[float, bool, str, float | None] | None = None
        #: Whether fresh ``feedback`` says the dog stands in a mode it walks in.
        self.standing = False
        # Start of the current continuously walkable interval, on the module clock.
        self.walk_since: float | None = None
        #: The posture :attr:`walk_since` counts from: a twist for one is never sent in the other.
        self._drive_mode: str | None = None
        self._posture_pending: tuple[bool, float] | None = None
        self._stepped_at: float | None = None
        #: Until when zeros stream after commanding stopped mid-walk.
        self._zeros_until = -math.inf
        #: The (function, control_mode) of the last feedback logged, to log each change once.
        self._feedback_seen: tuple[str, str] | None = None
        self.clock = time.monotonic
        #: The last level change sent: the level asked for, the one before and when.
        self._level_change: tuple[str, str | None, float] | None = None

    # ---- lifecycle -----------------------------------------------------------
    def open(self) -> None:
        self.transport.open()
        atexit.register(self._hand_back)
        self._catch_hangup()
        self.start()

    def close(self) -> None:
        self._hand_back()
        atexit.unregister(self._hand_back)
        if self._on_hangup is not None and threading.current_thread() is threading.main_thread():
            if signal.getsignal(signal.SIGHUP) is self._on_hangup:
                signal.signal(signal.SIGHUP, signal.SIG_DFL)
            self._on_hangup = None
        self.transport.close()

    def _catch_hangup(self) -> None:
        """End as on SIGTERM when the terminal or the SSH session goes: Python's default is to die without
        running atexit, with the dog walking and under the SDK. A SIGHUP someone handles or ignores (nohup) stays so."""
        if (self.transport.read_only or threading.current_thread() is not threading.main_thread()
                or signal.getsignal(signal.SIGHUP) is not signal.SIG_DFL):
            return

        def on_hangup(signum, frame):
            on_sigterm = signal.getsignal(signal.SIGTERM)
            if callable(on_sigterm):
                on_sigterm(signal.SIGTERM, frame)
            elif not self.closing:
                raise KeyboardInterrupt

        signal.signal(signal.SIGHUP, on_hangup)
        self._on_hangup = on_hangup

    def _hand_back(self) -> None:
        """Stop the cycle, then give control back to the remote if this bridge ever asked for it, and wait for the robot to confirm."""
        with self._cmd_lock, self._lock:
            self.closing = True
            self.can_command = False
            self.taking_since = None
        self.stop()
        if self.transport.read_only or not self.took_control:
            return
        # Bounded whatever the link does: a close must never hang.
        started = self.clock()
        deadline = started + CLOSE_CONFIRM_S
        first_sent = None
        next_try = started + BRAKE_BEFORE_GIVE_BACK_S if self._walked else -math.inf
        while (now := self.clock()) <= deadline:
            if now >= next_try:
                next_try = now + GIVE_BACK_EVERY_S
                if self._give_back_once() and first_sent is None:
                    first_sent = now
            elif self._walked:
                try:
                    self.transport.send_motion(0.0, 0.0, 0.0)
                except OSError as error:
                    self.warn("give back zero", f"D1: could not send a zero joystick ({error})")
            report = self.transport.latest("feedback")
            if (
                first_sent is not None and report is not None and report[1] > first_sent
                and protocol.text(report[0].get("function")) == "remote"
            ):
                self.took_control = self._walked = False
                logger.info("D1: control handed back to the remote")
                return
            time.sleep(0.02)
        logger.error(
            "D1: the robot did not confirm it gave control back to the remote; "
            "press L2+R2+A on the remote's app before driving it"
        )

    def _start_give_back(self) -> None:
        """Give control back from the next cycle on, until a feedback newer than an ``0xAA`` confirms it. Call under ``_lock``."""
        self.giving_back = True
        self.giving_back_since = self.clock()
        self._gave_back_at = -math.inf
        self._brake_until = self.giving_back_since + BRAKE_BEFORE_GIVE_BACK_S if self._walked else -math.inf

    def _give_back_once(self, from_cycle: bool = False) -> bool:
        """A zero joystick and ``0xAA``, each tried on its own; whether ``0xAA`` went out.

        ``from_cycle``: the zero counts in the cycle's timing, as sent by the loop.
        """
        try:
            self.transport.send_motion(0.0, 0.0, 0.0)
        except OSError as error:
            self.warn("give back zero", f"D1: could not send a zero joystick ({error})")
        else:
            if from_cycle:
                self.timing.sent(time.monotonic(), moving=False)
        try:
            with self._cmd_lock:
                self.transport.send_cmd(Cmd.REMOTE_CONTROL)
        except OSError as error:
            self.warn("give back", f"D1: could not give control back ({error}); retrying")
            return False
        return True

    # ---- what the buses and the module call ----------------------------------
    def hold(self, group: str) -> None:
        """No joint groups: the D1's legs are its motion controller's."""

    def release(self, group: str) -> None:
        """No joint groups: the D1's legs are its motion controller's."""

    def set_twist(self, forward: float, lateral: float, angular: float) -> None:
        """A body twist in m/s and rad/s."""
        if not all(math.isfinite(value) for value in (forward, lateral, angular)):
            raise ValueError(f"D1: the twist must be finite, got {(forward, lateral, angular)}")
        with self._lock:
            if self.can_command:
                if self.walk_since is None and (forward or lateral or angular):
                    self.warn("not standing", "D1: the dog is not standing for walking; discarded the command")
                    self._zeros_until = self.clock() + STOP_STREAM_S
                    self.twist.cancel()
                    return
                if forward or lateral or angular:
                    self._turbo.reset()
                self.twist.set(forward, lateral, angular, at=self.clock())

    def _level(self, now: float) -> str | None:
        report = _fresh(self.transport.latest("speed_set"), now, LEVEL_MAX_AGE_S)
        return report.get("level") if report else None

    def _changing(self, now: float) -> tuple[str | None, ...]:
        """The levels of a change just sent, the one asked for and the one before."""
        change = self._level_change
        return change[:2] if change is not None and now - change[2] < LEVEL_CHANGE_S else ()

    def _full_scale(self, now: float) -> np.ndarray:
        """What a full axis means now. Without a recent level, or until the robot reports the one just asked
        for, the fastest it may be at: slower than asked, never faster."""
        level = self._level(now)
        return _fastest(level, *(name for name in self._changing(now)[:1] if name != level))

    def _speed_limit(self, now: float) -> np.ndarray:
        return OVER_LEVEL * _fastest(self._level(now), *self._changing(now)) + OVERSPEED

    def turbo_status(self) -> str:
        """Diagnostic only. Discrete commands recheck live feedback under both locks."""
        with self._lock:
            if self.closing or self.giving_back or not self.link_ok:
                return "unknown"
            return self._turbo.status(self.clock())

    def authority(self) -> tuple[str, float | None]:
        """Effective control and start of the current walking interval, sampled atomically."""
        with self._lock:
            if not self.link_ok or self.clock() - self._last_good_at > STATE_MAX_AGE_S:
                return "unknown", None
            if self.giving_back:
                return "returning", None
            if self.taking_since is not None:
                return "taking", None
            if self.remote_confirmed:
                return "remote", None
            if self.can_command and self.sdk_has_control:
                return "solarian", self.walk_since
            return ("disarmed" if self.sdk_has_control else "unknown"), None

    def hand_over(self) -> None:
        """Withdraw only our own request or session. The cycle retries the return."""
        with self._cmd_lock, self._lock:
            if (self.closing or self.transport.read_only or not self.took_control or self.giving_back):
                return
            self.can_command = False
            self.walk_since = self.taking_since = None
            self.twist.cancel()
            self.watch.operator = "hand_over"
            self._start_give_back()
            logger.info("D1: operator requested return, awaiting remote confirmation")

    def link_lost(self, reason: str) -> None:
        """Disarm on a controller timeout."""
        with self._cmd_lock, self._lock:
            self.can_command = False
            self.twist.cancel()
            if self.took_control and not self.giving_back and not self.closing:
                self.taking_since = None
                self.watch.yield_to("link", reason)
                self._zeros_until = self.clock() + STOP_STREAM_S
                self._start_give_back()

    def _send_failed(self) -> None:
        """Nothing goes out, as with the Wi-Fi down: a gap. A 0xAA would not arrive either."""
        with self._cmd_lock, self._lock:
            now = self.clock()
            if self._unsent_since is None:
                self._unsent_since = now
            self.can_command = False
            self.twist.cancel()
            self._zeros_until = now + STOP_STREAM_S
            if self.took_control and self.taking_since is None and not self.giving_back and not self.closing:
                self.watch.yield_to("gap", "the joystick could not be sent, waiting for the link and a new resume")

    @property
    def operator(self) -> str | None:
        return self.watch.operator

    def resume(self) -> bool:
        """Ask the robot for control (``0xB3``); the bridge commands once the robot confirms it.

        False when it cannot be asked now: closing, read-only, the dog
        moving, the link down, a firmware not allowed, a low battery, control
        being given back, or control already held or asked for. An unknown
        battery level counts as low, unless :attr:`battery_floor` is 0.
        """
        with self._cmd_lock:
            with self._lock:
                why = None
                if self.closing:
                    why = "the bridge is closing"
                elif self.transport.read_only:
                    why = "the transport is read-only"
                elif self.watch.operator is None or self.taking_since is not None:
                    return False
                elif self.giving_back:
                    why = "control is still being given back to the remote"
                elif not self.link_ok or self.clock() - self._last_good_at > STATE_MAX_AGE_S:
                    why = "no fresh state, odometry or feedback from the robot"
                elif not self.remote_confirmed and not (self.watch.operator == "gap" and self.sdk_has_control):
                    why = "the robot did not confirm remote control"
                elif not self.firmware_ok:
                    why = f"its firmware is not one of {sorted(ALLOWED_FIRMWARE)}"
                elif not self.stationary:
                    why = "the robot takes control only standing still"
                elif self.battery is None and self.battery_floor:
                    why = "its battery level is unknown"
                elif self.battery is not None and self.battery < self.battery_floor:
                    why = f"its battery is under {self.battery_floor:.0f} %"
                if why is not None:
                    logger.warning("D1: not taking control: %s", why)
                    return False
                self.twist.cancel()
                if self.watch.operator == "gap" and self.sdk_has_control:
                    # Short gap, still our SDK session. Only a fresh resume re-arms it.
                    self.watch.take_back("operator resumed after a telemetry gap")
                    return True
                self.took_control = True
                self.taking_since = self.clock()
                self._turbo.taking(self.taking_since)
            try:
                self.transport.send_cmd(Cmd.SDK_CONTROL)
            except OSError as error:
                with self._lock:
                    self.taking_since = None
                    # The datagram may have left anyway: give back what it may have taken.
                    self._start_give_back()
                logger.warning("D1: could not ask the robot for control (%s); handing it back to be sure", error)
                return False
        logger.info("D1: asked the robot for control; waiting for it to confirm")
        return True

    def operator_command(self, command: protocol.OperatorCommand, deadline: float) -> str | None:
        """One send, no retry. Speed codes in particular lack a firmware authority check.

        The robot takes a speed level in any posture and while it walks. The rest need it still and in its mode.
        """
        leveling = command in protocol.LEVELS
        with self._cmd_lock:
            with self._lock:
                now = self.clock()
                if not isinstance(command, protocol.OperatorCommand):
                    return "unknown command"
                if self.closing or self.transport.read_only or not hasattr(self.transport, "send_operator"):
                    return "transport"
                if (self.giving_back or self.taking_since is not None or self.watch.operator is not None
                        or not self.can_command or not self.sdk_has_control or not self.link_ok
                        or not 0 <= now - self._last_good_at < STATE_MAX_AGE_S):
                    return "no control"
                if not leveling and (not self.stationary or self._posture_pending is not None):
                    return "moving"
                report = self.transport.latest("feedback")
                if not report or not 0 <= self.clock() - report[1] < STATE_MAX_AGE_S or not protocol.sdk_has_control(report[0]):
                    return "feedback"
                expected = {protocol.OperatorCommand.MOVE: "stay", protocol.OperatorCommand.RISE: "stand_down"}.get(
                    command, "rl")
                if not leveling and protocol.text(report[0].get("control_mode")) != expected:
                    return "requires " + expected
                checked_at = self.clock()
                if not 0 <= checked_at - self._last_good_at < MAX_GAP_S:
                    self._turbo.reset()
                    return "feedback"
                turbo = self._turbo.check(report, checked_at)
                if (leveling or command is protocol.OperatorCommand.BIPED and on_two_legs(report[0])
                        or command is protocol.OperatorCommand.RISE):
                    pass  # A level, or coming down or up again. The monitor does not follow the dog crouched.
                elif turbo == "off":
                    if command is not protocol.OperatorCommand.TURBO_ON and command not in protocol.MODES:
                        return "LAB not ready"
                elif turbo == "sdk_idle" and not self._turbo.idle_verified:
                    # Do not generalize the handoff observation to locomotion or stunts.
                    if command not in (
                            protocol.OperatorCommand.STAY, protocol.OperatorCommand.GREET, protocol.OperatorCommand.CRAWL,
                            protocol.OperatorCommand.TURBO_OFF):
                        return "requires LAB rest"
                elif turbo not in ("sdk_rest", "sdk_idle"):
                    return "busy or unknown"
                if command is protocol.OperatorCommand.CRAWL_FORWARD:
                    speed = self.transport.latest("speed_set")
                    if (not speed or not 0 <= self.clock() - speed[1] < 2.
                            or speed[0].get("level") not in ("low", "mid", "high")):
                        return "speed unknown"
                    if speed[0]["level"] != "mid":
                        return "requires Moderate"
                if leveling:
                    self._level_change = protocol.LEVELS[command], self._level(now), now
                else:
                    self.twist.cancel()
                    self.walk_since = None
                    self._turbo.reset()
            if not 0 < deadline - self.clock() <= .30:
                return "expired"
            try:
                self.transport.send_operator(command)
            except OSError:
                return "send failed"
        return None

    @property
    def crouched(self) -> bool:
        """Whether it lies down in two steps and the last cycle saw it at the first one."""
        height = self.body_height
        return bool(self.crouch_first and self.mode == "stand_down" and height is not None
                    and 0 < height <= CROUCHED_HEIGHT_M)

    def posture(self, code: int) -> str | None:
        """Stand up (``0x7A``), lie down (``0x6A``) or lock (``0x9B``); only with control and the dog still.

        Lock also needs the dog standing (``feedback.control_mode`` in
        :data:`WALKING_MODES`). None once sent, else why not, decided with the
        state it was refused on: ``closing``, ``read only``, ``taking`` (a
        resume the robot has not confirmed yet), who has the dog (``remote``,
        ``gap``, ``link``, ``unknown``, ``battery``, ``overspeed``, ``hand_over``), ``no control`` (a late state, a
        firmware not allowed), ``moving``, ``not standing`` or ``not sent``.
        Lie down sent to the dog already :attr:`crouched` leaves it limp.
        """
        if code not in (Cmd.STAND_UP, Cmd.SIT_DOWN, Cmd.LOCK):
            raise ValueError(f"D1: {code!r} is not a posture")
        with self._cmd_lock:
            with self._lock:
                why = None
                if self.closing:
                    why = "closing"
                elif self.transport.read_only:
                    why = "read only"
                elif self.taking_since is not None:
                    why = "taking"
                elif self.watch.operator is not None:
                    why = self.watch.operator
                elif not self.can_command or self.clock() - self._last_good_at > STATE_MAX_AGE_S:
                    why = "no control"
                elif not self.stationary:
                    why = "moving"
                elif code == Cmd.LOCK and not self.standing:
                    why = "not standing"
                if why is not None:
                    self.warn("posture", f"D1: a posture needs Solarian's control and the robot still, a lock the robot standing ({why})")
                    return why
                if self.twist.streamed:
                    self._zeros_until = self.clock() + STOP_STREAM_S
                self.twist.cancel()
                self.walk_since = None
                self._turbo.reset()
                damping = self.damped = code == Cmd.SIT_DOWN and self.crouched
                self._posture_pending = code == Cmd.STAND_UP, self.clock()
            try:
                if damping:
                    self.transport.send_damping()
                else:
                    self.transport.send_cmd(code)
            except OSError as error:
                logger.warning("D1: could not send the posture (%s)", error)
                return "not sent"
        return None

    # ---- the cycle -----------------------------------------------------------
    def measured_pose(self) -> tuple[float, bool, str, float | None] | None:
        """Coherent oldest sample time, stillness, mode and raw height under SDK control."""
        with self._lock:
            if not self.can_command or self.clock() - self._last_good_at > STATE_MAX_AGE_S:
                return None
            return self._measured_pose

    def step(self, now: float) -> None:
        stepped_at = self._stepped_at
        try:
            self._cycle(now)
        except Exception:
            # A cycle that saw nothing does not count: the next good one has to
            # find the whole gap, and disarm or yield over it.
            with self._lock:
                self.can_command = False
            self._stepped_at = stepped_at
            raise

    def _cycle(self, now: float) -> None:
        interval = 0.0 if self._stepped_at is None else now - self._stepped_at
        dt = min(interval, 2 * self.period_s)
        self._stepped_at = now
        transport = self.transport
        state_report = transport.latest("dog_state")
        feedback_report = transport.latest("feedback")
        state = _fresh(state_report, now, STATE_MAX_AGE_S)
        feedback = _fresh(feedback_report, now, FEEDBACK_MAX_AGE_S)
        odom_report = transport.latest("odom_info")
        odom = _fresh(odom_report, now, ODOMETRY_MAX_AGE_S)
        imu = _fresh(transport.latest("imu_info"), now, ODOMETRY_MAX_AGE_S)
        version = transport.latest("version")
        body = _body_twist(odom)
        point = protocol.vector(odom.get("position"), 3) if odom is not None else None
        with self._lock:
            if self.closing:
                return
            if feedback is not None:
                seen = (
                    protocol.text(feedback.get("function")) or "none",
                    protocol.text(feedback.get("control_mode")) or "none",
                )
                if seen != self._feedback_seen:
                    self._feedback_seen = seen
                    logger.info("D1: feedback function=%r control_mode=%r", *seen)
            self.remote_confirmed = feedback is not None and protocol.text(feedback.get("function")) == "remote"
            self.link_ok = state is not None and feedback is not None and body is not None
            if self.link_ok:
                self._last_good_at = min(state_report[1], feedback_report[1], odom_report[1])
            self.sdk_has_control = feedback is not None and protocol.sdk_has_control(feedback)
            self.battery = battery_percent(state)
            if version is not None and motion_control_version(version[0]) in ALLOWED_FIRMWARE:
                self.firmware_ok = True
            self.stationary = body is not None and bool(np.all(np.abs(body) < STILL))
            mode = protocol.text(feedback.get("control_mode")) if feedback is not None else None
            self.standing = mode in WALKING_MODES
            self.mode = mode
            drive_mode = mode if self.standing or (self.operator_drive and mode in ("stay", "stand_down")) else None
            watch = self.watch
            if self.taking_since is not None:
                if (now - self.taking_since > TAKE_TIMEOUT_S or not self.link_ok or interval > STATE_MAX_AGE_S
                        or not (self.sdk_has_control or self.remote_confirmed)
                        or (self.battery is not None and self.battery < self.battery_floor)):
                    self.taking_since = None
                    self._start_give_back()
                    logger.warning("D1: the robot did not confirm the SDK's control; handing it back to the remote")
                elif self.sdk_has_control and feedback_report[1] > self.taking_since:
                    self.taking_since = None
                    self.twist.cancel()
                    watch.take_back("the robot confirmed the SDK's control")
            if watch.operator in (None, "gap") and self.taking_since is None and not self.giving_back:
                why = None
                if max(interval, now - self._last_good_at, now - (self._unsent_since or now)) > self.state_lost_s:
                    why, by = f"no valid control cycle for {self.state_lost_s:.0f} s", "link"
                elif feedback is not None and not self.sdk_has_control:
                    why = f"the robot reports control {protocol.text(feedback.get('function'))!r}"
                    by = "remote" if self.remote_confirmed else "unknown"
                elif self.battery is not None and self.battery < self.battery_floor:
                    why, by = f"the battery is at {self.battery:.0f} %", "battery"
                elif body is not None and drive_mode != "stay" and np.any(np.abs(body) > self._speed_limit(now)):
                    why, by = f"the robot walks at {np.round(body, 2).tolist()}, faster than Solarian sends", "overspeed"
                    if not self.overspeed_hands_back:
                        self.warn("overspeed", f"D1: {why}; braking it while that lasts")
                        self.twist.cancel()
                        self._zeros_until = now + STOP_STREAM_S
                        why = None
                if why is not None:
                    if watch.operator == "gap":
                        logger.warning("D1: %s, handing control back", why)
                        watch.operator = by
                    else:
                        watch.yield_to(by, why)
                    self._start_give_back()
                elif not self.link_ok or interval > STATE_MAX_AGE_S:
                    watch.yield_to("gap", "control cycle or telemetry late, waiting for fresh data and a new resume")
                    self._zeros_until = now + STOP_STREAM_S
            elif self.sdk_has_control and not self.took_control and not self.giving_back:
                if self.seen_remote:
                    # The remote had it since this bridge opened: another
                    # client took it (a second computer). Last writer wins,
                    # so fighting it would only make a tug-of-war.
                    self.warn("other sdk", "D1: another SDK client has taken the robot; Solarian does not "
                                           "command it, and leaves it to that client")
                elif transport.read_only or not self.firmware_ok:
                    self.warn("found sdk", f"D1: the robot is under an SDK's control that this bridge did not "
                                           f"take; {HAND_BACK_HOWTO}")
                else:
                    # Found so, at start: a process died holding it. dog_task
                    # never gives it back by itself and the remote cannot take
                    # it, so nobody could drive the dog.
                    logger.warning("D1: the robot is under an SDK's control that this bridge did not take "
                                   "(a process that died holding it?); handing it back to the remote")
                    self.took_control = True
                    self._start_give_back()
            if self.remote_confirmed:
                self.seen_remote = True
            if self.giving_back and now - self.giving_back_since > CLOSE_CONFIRM_S:
                self.warn("give back unconfirmed", f"D1: the robot has not confirmed it gave control back to the "
                                                   f"remote; {HAND_BACK_HOWTO}")
            # Only a feedback that left the robot after the last 0xAA tells:
            # an older one may predate a 0xB3 the robot took late.
            if (
                self.giving_back and self.remote_confirmed
                and self._gave_back_at > -math.inf and feedback_report[1] > self._gave_back_at
            ):
                self.giving_back = False
                self.took_control = self._walked = False
                logger.info("D1: the robot confirmed the remote has control")
            give_back = (
                self.giving_back and not transport.read_only and now - self._gave_back_at >= GIVE_BACK_EVERY_S
                and (now >= self._brake_until or self.remote_confirmed)
            )
            if self.giving_back and self._walked and not self.remote_confirmed:
                # Between two 0xAA too: after an outage the first may be the one that arrives.
                self._zeros_until = max(self._zeros_until, now)
            can_command = (
                not transport.read_only and not self.giving_back and watch.operator is None and self.sdk_has_control
                and self.link_ok and self.firmware_ok
            )
            self.can_command = can_command
            if can_command and self.battery is None and self.battery_floor:
                self.warn("battery", "D1: the robot reports no usable battery level; a low battery will not stop it")
            if self.remote_confirmed and not self.giving_back:
                self._posture_pending = None
            if self._posture_pending is not None and feedback is not None:
                expected, issued = self._posture_pending
                if self.standing == expected and feedback_report[1] > issued:
                    self._posture_pending = None
                elif now - issued > POSTURE_CONFIRM_S:
                    self.warn("posture unconfirmed", "D1: the dog did not confirm the posture; it does not walk until "
                                                     "a stand up or lie down is sent again")
            if can_command and drive_mode is not None and self._posture_pending is None:
                if self.walk_since is None or drive_mode != self._drive_mode:
                    if self.walk_since is not None:
                        self.twist.cancel()
                    self.walk_since = now
                self._drive_mode = drive_mode
            else:
                if self.walk_since is not None and self.twist.streamed:
                    self._zeros_until = now + STOP_STREAM_S
                self.walk_since = None
            walk_since = self.walk_since
            checked_at = self.clock()
            if (self.link_ok and (self.remote_confirmed or can_command) and not self.giving_back
                    and 0 <= checked_at - self._last_good_at < MAX_GAP_S
                    and max(feedback_report[1], odom_report[1], state_report[1]) <= checked_at):
                self._turbo.observe(feedback, feedback_report[1], self.stationary and self._posture_pending is None)
            else:
                self._turbo.reset()
            self.body_height = None if point is None else point[2]
            self._measured_pose = (
                self._last_good_at, self.stationary, protocol.text(feedback.get("control_mode")), self.body_height
            ) if can_command else None
        if can_command:
            twist, publish = self.twist.step(now)
            if publish and walk_since is None and np.any(twist):
                self.twist.cancel()
                self._zeros_until = now + STOP_STREAM_S
                twist = np.zeros(3)
        else:
            if self.twist.streamed and not transport.read_only:
                # Stopped mid-walk: the robot's dog_task never stops by itself.
                self._zeros_until = now + STOP_STREAM_S
            self.twist.cancel()
            twist, publish = np.zeros(3), False
        if publish:
            full = self._full_scale(now)
            twist = np.clip(twist, -full, full)
            twist[np.abs(twist) < DEAD_ZONE] = 0.0
        # The robot's own position estimate when it gives one (the real dog
        # does), else the body velocity integrated.
        position = protocol.vector(odom.get("position"), 2) if odom is not None else None
        if position is not None:
            self.odometry[:2] = position
        elif body is not None:
            self.odometry = integrate_odometry(self.odometry, body, dt)
        if imu is not None and (rpy := protocol.vector(imu.get("rpy"), 3)) is not None:
            self.odometry[2] = rpy[2]
        if give_back:
            if self._give_back_once(from_cycle=True):
                with self._lock:
                    self._gave_back_at = self.clock()
            return
        if publish:
            normalized = [float(v) for v in twist / full]
        elif now <= self._zeros_until:
            normalized = [0.0, 0.0, 0.0]
        else:
            return
        leaning = publish and drive_mode == "stay"
        if leaning:
            pitch, yaw = (float(v) for v in np.clip(twist[[0, 2]] / FULL_LEAN, -1, 1))
            normalized = [pitch, 0.0, yaw]
        # Serialize with HOLD_SAFE and close, including a twist computed before either.
        try:
            with self._cmd_lock:
                if any(normalized) and (not self.can_command or self.walk_since != walk_since):
                    return
                if any(normalized):
                    self._walked = True
                if leaning:
                    transport.send_lean(yaw, pitch)
                else:
                    transport.send_motion(*normalized)
        except OSError as error:
            self.warn("send", f"D1: could not send the joystick ({error}); the Wi-Fi may be down")
            self._send_failed()
        else:
            self._unsent_since = None
            self.timing.sent(time.monotonic(), moving=any(v != 0 for v in normalized))


def _fresh(report: tuple[dict[str, Any], float] | None, now: float, max_age: float) -> dict[str, Any] | None:
    return report[0] if report is not None and now - report[1] <= max_age else None


def _fastest(*levels: str | None) -> np.ndarray:
    return np.max([LEVEL_TWIST.get(level, LEVEL_TWIST["high"]) for level in levels], axis=0)


def _body_twist(odom: dict[str, Any] | None) -> np.ndarray | None:
    """Forward, lateral (m/s) and yaw rate (rad/s) from an ``odom_info``, or None."""
    if odom is None:
        return None
    linear = protocol.vector(odom.get("v_body"), 2)
    angular = protocol.vector(odom.get("omega_body"), 3)
    if linear is None or angular is None:
        return None
    return np.array([linear[0], linear[1], angular[2]])


REGISTRY = BridgeRegistry(
    "D1",
    lambda transport_name: D1Bridge(make_transport(transport_name)),
    "/tmp/solarian-d1-bridge.lock",
    locked_transports=frozenset({"udp", "udp_read_only"}),
    # Both bind local UDP port 8080, so one process opens one: a module with
    # another actuator_port is told so, not that another client holds the port.
    exclusive_transports=frozenset({"udp", "udp_read_only"}),
)
