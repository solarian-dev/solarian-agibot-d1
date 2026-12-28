"""The D1's walking base.

It runs as a thread of the robot process: every D1 bus shares one bridge to
the robot (:mod:`solarian_agibot_d1.bridge`), and a bridge lives in one
process.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
from pydantic import Field, field_validator
from solarian.core.action import ActionType, ModuleAction, action_handler
from solarian.core.data import PosData
from solarian.core.execution import ExecutionMode
from solarian_agibot.action import AgibotAction
from solarian_agibot.event import AgibotEvent
from solarian_agibot.base import AgibotBaseConfig, AgibotBaseModule

from solarian_agibot_d1.actions import D1Action
from solarian_agibot_d1.actuator import D1BaseAxis
from solarian_agibot_d1.bridge import BATTERY_FLOOR, STATE_LOST_S
from solarian_agibot_d1.bus import D1Bus, height_percent
from solarian_agibot_d1.events import D1Event
from solarian_agibot_d1.common.operator import OperatorEvents
from solarian_agibot_d1.turbo import activity, on_two_legs, switched_on
from solarian_agibot_d1.protocol import Cmd, LEVELS, MODES, TURBO, OperatorCommand, sdk_has_control

logger = logging.getLogger("module")

#: s for the crouched dog to be up before the lock it was asked is dropped; from lying it takes 4.
RISE_S = 7.0

#: The height axis: 0 lying, 100 standing.
LYING, STANDING = 0.0, 100.0
#: s a posture change takes in sim; the real dog took about 4 s to stand.
SIM_POSTURE_S = 2.0
#: s between two logs that a walk is refused because the dog is not standing or is locked.
NOT_STANDING_LOG_S = 5.0
#: The posture each code is, as D1Event.POSTURE_REFUSED names it.
POSTURE_NAMES = {Cmd.STAND_UP: "stand_up", Cmd.SIT_DOWN: "lie_down", Cmd.LOCK: "lock"}


class D1BaseConfig(AgibotBaseConfig):
    #: s between the bridge's cycle-timing lines; 0 logs none.
    bridge_report_every_s: float = 10.0
    #: Percent of battery to take and keep control; 0 leaves the battery to whoever operates the dog.
    battery_floor_pct: float = Field(default=BATTERY_FLOOR, ge=0.0, le=100.0)
    #: Whether walking faster than Solarian sends hands the dog back; false only brakes it while that lasts.
    overspeed_hands_back: bool = True
    #: s without valid telemetry before the dog goes back to its remote. It is braked from the first 0.5 s.
    state_lost_s: float = Field(default=STATE_LOST_S, ge=1.0, le=60.0)
    #: A zero twist goes out at once, as when the remote's stick is let go, not down the acceleration limits.
    #: So does the end of the walk when the dog is asked only to turn.
    #: For fast walks: at 0.5 m/s^2 a dog at 2 m/s would go on for 4 m.
    stop_at_once: bool = False

    @field_validator("bridge_report_every_s")
    @classmethod
    def _report_every(cls, value: float) -> float:
        if value != 0 and not 1.0 <= value <= 60.0:
            raise ValueError(f"bridge_report_every_s must be 0 (no lines) or 1 to 60 s, not {value}")
        return value


class D1BaseModule(OperatorEvents, AgibotBaseModule):
    """The D1's walking base: its planar pose in the odometry frame, commanded by twist.

    It also speaks for the whole robot about who has it. The robot starts
    under its remote, reported as :attr:`AgibotEvent.OPERATOR_TOOK_OVER`;
    :attr:`AgibotAction.RESUME_CONTROL` asks the robot for control, and
    :attr:`AgibotEvent.CONTROL_RESUMED` follows once the robot confirms it.
    A person taking the robot with its remote's app, a lost link or a low
    battery is reported as a takeover again. :attr:`D1Action.STAND_UP` and
    :attr:`D1Action.LIE_DOWN` change its posture; ``height`` reports it, 0
    lying to 100 standing. :attr:`D1Action.LOCK` locks the standing dog
    (``0x9B``): it stays up and the base does not walk it (zeros stream, and
    it logs why) until a stand up or lie down is sent.

    In sim nobody takes over, the dog starts standing, and a posture lowers
    or raises the body over :data:`SIM_POSTURE_S`; as on the robot, it does
    not walk unless it stands, nor while locked.
    """

    execution_mode = ExecutionMode.THREAD
    config_class = D1BaseConfig
    bridge_bus_class = D1Bus

    x = D1BaseAxis()
    y = D1BaseAxis()
    yaw = D1BaseAxis()
    height = D1BaseAxis()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: In sim: the height the posture asks for, and the one driven now.
        self.sim_height_target = STANDING
        self.sim_height = STANDING
        self._sim_height_at: float | None = None
        self._not_standing_logged_at = -NOT_STANDING_LOG_S
        #: Whether a lock was sent and no stand up or lie down since. Kept
        #: through a takeover: the base walks again only after one is sent.
        #: ASSUMPTION, not yet seen on the robot: that 0x7A takes the real dog out of lock.
        self.locked = False
        self._sim_disarmed = False
        self.operator_actions: frozenset[str] = frozenset()
        #: Drive in the operator's modes too (:attr:`D1Bridge.operator_drive`), and whether a person
        #: checked on this robot how Turbo reads (:attr:`TurboMonitor.idle_verified`).
        self.operator_drive = self.turbo_verified = False
        #: Lie down in two steps, and lock from the crouch by standing up first (:attr:`D1Bridge.crouch_first`).
        self.crouch_first = False
        #: The lock to send once the dog is up: its request id, and until when.
        self._then_lock: tuple[str | None, float] | None = None
        self._operator_pending = None
        self._coming_down = False
        self._operator_sim_mode = "rl"
        self._operator_sim_level = "low"
        self._brake_token: str | None = None
        self._brake_until = 0.0
        self._pending: tuple[str, str, float] | None = None
        self._still_since: float | None = None
        self._sim_pose: np.ndarray | None = None

    def connect(self, calibration: dict | None = None):
        super().connect(calibration)
        # The bridge exists once the bus has attached to it.
        if (bridge := self.bridge()) is not None:
            bridge.report_every_s = self.cfg.bridge_report_every_s
            bridge.battery_floor = self.cfg.battery_floor_pct
            bridge.overspeed_hands_back = self.cfg.overspeed_hands_back
            bridge.state_lost_s = self.cfg.state_lost_s
            bridge.operator_drive = self.operator_drive
            bridge.crouch_first = self.crouch_first
            bridge._turbo.idle_verified = self.turbo_verified

    def _stop_ramp(self) -> None:
        """Stop at once, not at the acceleration limits: the robot is not walking on Solarian's twist."""
        self._halt()
        self.twist = np.zeros(3)

    def _ramp(self, current: np.ndarray, target: np.ndarray, dt: float) -> np.ndarray:
        if self.cfg.stop_at_once and not np.any(target[:2]):
            # Also while it goes on turning: only the turn keeps its ramp then.
            if not np.any(target):
                return np.zeros(3)
            current = np.array([0.0, 0.0, current[2]])
        return super()._ramp(current, target, dt)

    def _track(self, command: str, token: str | None) -> None:
        self._result(False, "superseded")
        if token:
            self._pending = (command, token, time.monotonic())
            self._still_since = None
            self._sim_pose = None

    def _result(self, ok: bool, why: str) -> None:
        if self._pending:
            command, token, _ = self._pending
            self._pending = None
            self.emit(D1Event.BASE_RESULT, request_id=token, command=command, ok=ok, why=why)

    def _check_result(self, bridge) -> None:
        if not self._pending:
            return
        command, _, issued = self._pending
        now = time.monotonic()
        if now - issued > 7.0:
            self._result(False, "timeout")
            return
        if bridge is not None:
            sample = bridge.measured_pose()
            if sample is None:
                self._result(False, "no control or stale feedback")
                return
            stamp, still, mode, raw = sample
            if stamp <= issued:
                return
            height = height_percent(raw) if raw is not None and math.isfinite(raw) and raw > 0 else None
        else:
            if self._sim_disarmed:
                self._result(False, "link")
                return
            axes = ("x", "y", "yaw", "height")
            values = self.read_sensors(PosData, list(axes))
            pose = np.array([values[axis]["value"] for axis in axes])
            still = self._sim_pose is not None and np.all(np.abs(pose - self._sim_pose) < [0.003, 0.003, 0.01, 0.5])
            if not still:
                self._sim_pose = pose
            stamp, height = now, pose[3]
            mode = "stay" if self.locked else ("init" if height <= 5 else "rl")
        matches, why = command == "stop", "measured"
        if height is not None:
            matches |= command == "lie_down" and mode in ("init", "emergency") and height <= 5
            if command == "lie_down" and bridge is not None and bridge.crouched and not bridge.damped:
                matches, why = True, "crouched"
            matches |= command == "stand_up" and mode == "rl" and height >= 95
            # "stay" is the emulator's lock and the RC tour's suspected
            # equivalent. Report only the observed still stance to the user.
            matches |= command == "lock" and mode in ("stay", "lock") and height >= 95
        if not (still and matches):
            self._still_since = None
        elif self._still_since is None:
            # All three streams must advance past this observation. A faster
            # feedback stream cannot turn one frozen odometry sample into two.
            self._still_since = max(now, stamp)
        elif stamp - self._still_since >= 0.16:
            self._result(True, why)

    def _braking(self) -> bool:
        return self._brake_token is not None or time.monotonic() < self._brake_until

    @action_handler(D1Action.VOICE_BRAKE)
    def _voice_brake(self, action: ModuleAction, t_now: float) -> bool:
        if "ack" in action.params:
            if action.params["ack"] == self._brake_token:
                self._brake_token = None
            return True
        self._stop_ramp()
        self._drop_lock("braking")
        self._brake_until = time.monotonic() + 1.0
        token = action.params.get("request_id")
        # A stop originating at the controller already preempted its skill.
        # It cannot acknowledge or replace a pending local brake, nor can one without an id.
        if token and not action.params.get("controller_stop"):
            self._brake_token = token
        self._track("stop", token)
        return True

    @action_handler(ActionType.RELAX)
    def _handle_relax(self, action: ModuleAction, t_now: float) -> bool:
        """Stop walking. The base has no motors to relax, and a relaxed module
        takes no step: it would neither walk again nor report a takeover."""
        self._stop_ramp()
        return True

    @action_handler(ActionType.HOLD_SAFE)
    def _handle_hold_safe(self, action: ModuleAction, t_now: float) -> bool:
        self._stop_ramp()
        self._drop_lock("link")
        self._result(False, "link")
        if (bridge := self.bridge()) is not None:
            bridge.link_lost("controller link lost")
        elif not self._sim_disarmed:
            self._sim_disarmed = True
            self.emit(AgibotEvent.OPERATOR_TOOK_OVER, by="link")
        return True

    @action_handler(ActionType.SET_VELOCITY)
    def _handle_set_velocity(self, action: ModuleAction, t_now: float) -> bool:
        if "_walk_since" in action.params and (bridge := self.bridge()) is not None:
            if action.params["_walk_since"] != bridge.walk_since:
                self._stop_ramp()
                return True
        return super()._handle_set_velocity(action, t_now)

    @action_handler(AgibotAction.HAND_OVER)
    def _handle_hand_over(self, action: ModuleAction, t_now: float) -> bool:
        self._stop_ramp()
        self._drop_lock("hand_over")
        self._result(False, "hand_over")
        if (bridge := self.bridge()) is not None:
            bridge.hand_over()
        elif not self._sim_disarmed:
            self._sim_disarmed = True
            self.emit(AgibotEvent.OPERATOR_TOOK_OVER, by="hand_over")
        return True

    @action_handler(AgibotAction.RESUME_CONTROL)
    def _handle_resume_control(self, action: ModuleAction, t_now: float) -> bool:
        self._stop_ramp()
        self._brake_token = None
        if self._sim_disarmed:
            self._sim_disarmed = False
            self.emit(AgibotEvent.CONTROL_RESUMED)
            return True
        return super()._handle_resume_control(action, t_now)

    def control_step(self):
        bridge = self.bridge()
        # While the bridge cannot command, a twist ramped meanwhile must not
        # walk the robot the moment it can.
        if self._braking() or self._sim_disarmed or (bridge is not None and not bridge.can_command):
            self._stop_ramp()
        if bridge is None:
            self._sim_posture_step()
        elif not self.locked:
            # A posture transition can happen entirely between two module ticks.
            since = bridge.walk_since
            if since is None or self.t_last_command < since:
                self._refuse_walk("discarding a walk outside the current standing interval")
        if self.locked:
            self._refuse_walk("the dog is locked; it does not walk until it is sent a stand up")
        super().control_step()
        if self._then_lock:
            self._lock_when_up(bridge)
        self._check_result(bridge)
        if self._operator_pending:
            self._check_operator(bridge)

    def _refuse_walk(self, why: str) -> None:
        """Stream zeros, and say why at most every NOT_STANDING_LOG_S while a walk is asked."""
        now = time.monotonic()
        if np.any(self.target_twist) and now - self._not_standing_logged_at >= NOT_STANDING_LOG_S:
            self._not_standing_logged_at = now
            logger.info("Module '%s': %s", self.name, why)
        self._stop_ramp()

    def _sim_posture_step(self) -> None:
        now = time.monotonic()
        dt = 0.0 if self._sim_height_at is None else min(now - self._sim_height_at, 2.0 / self.frequency)
        self._sim_height_at = now
        reach = (STANDING - LYING) / SIM_POSTURE_S * dt
        self.sim_height += max(-reach, min(reach, self.sim_height_target - self.sim_height))
        if not self._sim_standing():
            self._refuse_walk("the dog is not standing; it does not walk until it is")
        self.write_actuators({"height": PosData(value=float(self.sim_height))})

    def _sim_standing(self) -> bool:
        return self.sim_height >= STANDING and self.sim_height_target >= STANDING

    @action_handler(D1Action.OPERATOR)
    def _operator(self, action: ModuleAction, t_now: float) -> bool:
        name = action.params.get("command")
        token = action.params.get("request_id")
        deadline = action.params.get("_operator_until")
        now = time.monotonic()
        if not isinstance(name, str) or not isinstance(token, str) or not token:
            return True
        command = OperatorCommand.__members__.get(name)
        why = None
        if not command or name not in self.operator_actions:
            why = "disabled"
        elif type(deadline) is not float or not 0 < deadline - now <= .30:
            why = "expired"
        elif self._braking() or self._sim_disarmed or self._operator_pending or (
                command not in LEVELS and (self.locked or self._pending)):
            why = "inhibited"
        elif command not in LEVELS and (np.any(self.target_twist) or np.any(self.twist)):
            why = "moving"
        elif (bridge := self.bridge()) is not None:
            seen = bridge.transport.latest("feedback")
            self._coming_down = command is OperatorCommand.BIPED and bool(seen) and on_two_legs(seen[0])
            why = bridge.operator_command(command, deadline)
            if why is None:
                self._operator_pending = command, token, time.monotonic()
                return True
        elif command in LEVELS:
            self._operator_sim_level = LEVELS[command]
        elif not self._sim_standing() or (self._operator_sim_mode == "stay") != (command is OperatorCommand.MOVE):
            why = "wrong posture"
        elif command is OperatorCommand.CRAWL_FORWARD and self._operator_sim_level != "mid":
            why = "requires Moderate"
        else:
            self._operator_sim_mode = MODES.get(command, self._operator_sim_mode)
        self.emit(D1Event.BASE_RESULT, command=name, request_id=token, ok=why is None, why=why or "simulated")
        return True

    def _check_operator(self, bridge):
        command, token, issued = self._operator_pending
        now = time.monotonic()
        report = bridge.transport.latest("feedback")
        ok = False
        if not bridge.can_command or self._braking():
            why = "interrupted"
        elif now - issued > (5. if command is OperatorCommand.RISE else 3.):
            why = "unconfirmed"
        elif not report or report[1] <= issued or not 0 <= now - report[1] < .5:
            return
        elif not sdk_has_control(report[0]):
            why = "lost control"
        else:
            feedback = report[0]
            if command in LEVELS:
                level = bridge.transport.latest("speed_set")
                ok = bool(level and issued < level[1] <= now and level[0].get("level") == LEVELS[command])
            elif command in MODES:
                ok = feedback.get("control_mode") == MODES[command]
            elif command in TURBO:
                ok = switched_on(feedback) is TURBO[command]
            elif self._coming_down:
                ok = not on_two_legs(feedback) and feedback.get("control_mode") == "rl"
            elif command is OperatorCommand.CRAWL_FORWARD and feedback.get("control_mode") == "stand_down":
                ok = True  # Lowered stance only, not proof of travel.
            else:
                # The transition proves activity, not the identity or completion of a trick.
                if not activity(feedback):
                    return
                self._operator_pending = None
                self.emit(D1Event.BASE_RESULT, command=command.name, request_id=token, ok=False, why="activity only")
                return
            if not ok:
                return
            why = "observed"
        self._operator_pending = None
        self.emit(D1Event.BASE_RESULT, command=command.name, request_id=token, ok=ok, why=why)

    def _drop_lock(self, why: str) -> None:
        """Forget the lock that waits for the dog to be up."""
        if self._then_lock:
            self._then_lock = None
            self.locked = False
            self._result(False, why)
            self.emit(D1Event.POSTURE_REFUSED, posture="lock", why=why)

    def _lock_when_up(self, bridge) -> None:
        token, until = self._then_lock
        if not bridge.can_command:
            self._drop_lock("no control")
        elif time.monotonic() > until:
            self._drop_lock("not standing")
        elif bridge.standing and bridge.stationary and height_percent(bridge.body_height) >= 95:
            why = bridge.posture(Cmd.LOCK)
            if why is None:
                self._then_lock = None
                self._track("lock", token)
            elif why != "moving":
                self._drop_lock(why)

    def _posture(self, code: Cmd, request_id: str | None = None) -> bool:
        self._stop_ramp()
        rising, self._then_lock = False, None
        if self._braking():
            why = "braking"
        elif (bridge := self.bridge()) is not None:
            rising = code == Cmd.LOCK and bridge.crouched
            why = bridge.posture(Cmd.STAND_UP if rising else code)
        elif self._sim_disarmed:
            why = "link"
        elif code == Cmd.LOCK and not self._sim_standing():
            why = "not standing"
        else:
            why = None
            if code != Cmd.LOCK:
                self.sim_height_target = STANDING if code == Cmd.STAND_UP else LYING
            logger.info("Module '%s': %s in sim", self.name, code.name)
        if why is not None:
            self.emit(D1Event.POSTURE_REFUSED, posture=POSTURE_NAMES[code], why=why)
            if request_id:
                self.emit(D1Event.BASE_RESULT, command=POSTURE_NAMES[code], request_id=request_id, ok=False, why=why)
        else:
            self.locked = code == Cmd.LOCK
            if rising:
                self._then_lock = request_id, time.monotonic() + RISE_S
                self._result(False, "superseded")
                return True
            self._track(POSTURE_NAMES[code], request_id)
        # True whatever happened: False would stop the module.
        return True

    @action_handler(D1Action.STAND_UP)
    def _handle_stand_up(self, action: ModuleAction, t_now: float) -> bool:
        return self._posture(Cmd.STAND_UP, action.params.get("request_id"))

    @action_handler(D1Action.LIE_DOWN)
    def _handle_lie_down(self, action: ModuleAction, t_now: float) -> bool:
        return self._posture(Cmd.SIT_DOWN, action.params.get("request_id"))

    @action_handler(D1Action.LOCK)
    def _handle_lock(self, action: ModuleAction, t_now: float) -> bool:
        return self._posture(Cmd.LOCK, action.params.get("request_id"))
