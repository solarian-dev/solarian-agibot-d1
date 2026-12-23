"""What every Agibot robot's link to its motion controller shares.

A robot's modules are separate, but the motion controller takes some of
their commands together, so every bus of the robot in the robot process
attaches to one bridge (:class:`BridgeRegistry`), which publishes on a
thread of its own (:class:`PeriodicBridge`). The modules therefore run as
threads of the robot process; a second process attaching to the robot is
refused.

The rest is the bridge's math: the low-pass and rate limit on published
joint targets, the odometry integrated from the twist sent, and how long a
walking twist streams.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class CycleTiming:
    """How a periodic loop keeps its schedule, over a window each report closes.

    The loop feeds it: :meth:`woke` each cycle with when it was scheduled
    and when it woke, :meth:`stepped` with how long its work took,
    :meth:`skipped` with slots it dropped, and :meth:`sent` with each
    command it sent. :meth:`report` returns the window's line once it spans
    :attr:`report_every_s`, and starts the next. Times are
    ``time.monotonic()`` readings in s.

    The window's lateness values go into an array allocated once, so a loop
    that reports never allocates; past its size the oldest are overwritten.
    Not thread-safe: the loop's thread alone feeds it.
    """

    def __init__(self, period_s: float, report_every_s: float, name: str):
        self.period_s = period_s
        #: s between reports; 0 reports none. A change takes effect at the next :meth:`report`.
        self.report_every_s = report_every_s
        self.name = name
        self._late = np.empty(self._capacity())
        self._since: float | None = None
        self._last_woke: float | None = None
        self._last_send_at = -math.inf
        self._last_send_moving = False
        self._reset(None)

    def _capacity(self) -> int:
        """Lateness values a window holds: its cycles, and some for a late report."""
        return math.ceil(self.report_every_s / self.period_s) + 64

    def _reset(self, since: float | None) -> None:
        self._since = since
        self.cycles = self.skipped_slots = self.over_25ms = self.over_40ms = self.sends = 0
        self.late_max = self.gap_max = self.step_max = self.send_gap_max = 0.0

    @property
    def last_send_moving(self) -> bool:
        """Whether the last command sent was a nonzero one."""
        return self._last_send_moving

    def woke(self, scheduled: float, at: float) -> float:
        """A cycle scheduled at ``scheduled`` woke at ``at``; the s since the last wake, 0.0 for the first."""
        if self._since is None:
            self._since = at
        late = max(0.0, at - scheduled)
        self._late[self.cycles % self._late.size] = late
        self.cycles += 1
        self.late_max = max(self.late_max, late)
        self.over_25ms += late > 0.025
        self.over_40ms += late > 0.040
        gap = 0.0 if self._last_woke is None else at - self._last_woke
        self._last_woke = at
        self.gap_max = max(self.gap_max, gap)
        return gap

    def stepped(self, seconds: float) -> None:
        self.step_max = max(self.step_max, seconds)

    def skipped(self, n: int) -> None:
        self.skipped_slots += n

    def sent(self, at: float, moving: bool) -> None:
        """A command went out at ``at``; ``moving`` when it was nonzero.

        Only the gap after a nonzero one counts: after a zero, the robot is
        not walking on a stale command.
        """
        self.sends += 1
        if self._last_send_moving:
            self.send_gap_max = max(self.send_gap_max, at - self._last_send_at)
        self._last_send_at, self._last_send_moving = at, moving

    def report(self, now: float) -> str | None:
        """The window's line once it spans :attr:`report_every_s` at ``now``, else None."""
        if self._late.size != self._capacity():
            # report_every_s changed: a window of the new length starts now.
            self._late = np.empty(self._capacity())
            self._reset(now)
            return None
        if not self.report_every_s or self._since is None or now - self._since < self.report_every_s:
            return None
        late_ms = self._late[: min(self.cycles, self._late.size)] * 1e3
        p50, p99 = np.percentile(late_ms, [50, 99]) if late_ms.size else (0.0, 0.0)
        line = (
            f"{self.name} timing span_s={now - self._since:.2f} cycles={self.cycles}"
            f" skipped={self.skipped_slots} late_ms_p50={p50:.1f} late_ms_p99={p99:.1f}"
            f" late_ms_max={self.late_max * 1e3:.1f} over_25ms={self.over_25ms} over_40ms={self.over_40ms}"
            f" gap_ms_max={self.gap_max * 1e3:.1f} step_ms_max={self.step_max * 1e3:.1f}"
            f" sends={self.sends} send_gap_ms_max={self.send_gap_max * 1e3:.1f}"
        )
        self._reset(now)
        return line


class PeriodicBridge:
    """Runs :meth:`step` every :attr:`period_s` on a daemon thread.

    A subclass opens its transport and then calls :meth:`start`, and calls
    :meth:`stop` before it closes the transport. The loop's schedule is
    measured in :attr:`timing`: a line every :attr:`report_every_s`, and a
    warning for each wake :attr:`gap_warn_s` or more after the last.
    """

    #: s between cycles.
    period_s = 0.02
    thread_name = "agibot-bridge"
    #: s between the cycle-timing lines; 0 logs none. Set at any time.
    report_every_s: float = 0.0
    #: s between two wakes from which each is warned about, or None for no warning.
    gap_warn_s: float | None = None

    def __init__(self):
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._warned_at: dict[str, float] = {}
        self.timing = CycleTiming(self.period_s, self.report_every_s, self.thread_name)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=self.thread_name, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        timing = self.timing
        # Scheduled from the first cycle, not the last, so a slow cycle does
        # not shift every later one.
        next_at = time.monotonic()
        missed = 0
        while not self._stop.is_set():
            woke = time.monotonic()
            gap = timing.woke(next_at, woke)
            if self.gap_warn_s is not None and gap >= self.gap_warn_s:
                logger.warning(
                    "%s gap gap_ms=%.1f late_ms=%.1f skipped=%d moving=%d", self.thread_name,
                    gap * 1e3, max(0.0, woke - next_at) * 1e3, missed, timing.last_send_moving,
                )
            try:
                self.step(woke)
            except Exception:  # noqa: BLE001 - one bad cycle must not end the stream
                logger.exception("%s cycle failed", self.thread_name)
            timing.stepped(time.monotonic() - woke)
            timing.report_every_s = self.report_every_s
            if (line := timing.report(woke)) is not None:
                logger.info("%s", line)
            next_at += self.period_s
            # After a stall the slots it missed are dropped, not run in a
            # burst to catch up: the next slot keeps the schedule's phase.
            missed = 0
            behind = time.monotonic() - next_at
            if behind > self.period_s:
                missed = int(behind // self.period_s)
                next_at += missed * self.period_s
                timing.skipped(missed)
            self._stop.wait(max(0.0, next_at - time.monotonic()))

    def step(self, now: float) -> None:
        """One cycle at ``now``, a ``time.monotonic()`` reading."""
        raise NotImplementedError

    def warn(self, key: str, message: str) -> None:
        """Log ``message`` at most once every 10 s for each ``key``."""
        now = time.monotonic()
        if now - self._warned_at.get(key, -math.inf) > 10.0:
            self._warned_at[key] = now
            logger.warning(message)


class BridgeRegistry:
    """This process's bridges, one per transport, shared by every bus that attaches.

    ``make_bridge(transport_name)`` builds a bridge with ``open()`` and
    ``close()``. Over a transport in ``locked_transports`` (the real robot),
    the registry holds a file lock at ``lock_path`` while any of them is
    attached, so a second process is refused. Of the transports in
    ``exclusive_transports`` (those that command the robot), one process opens
    at most one: two bridges would each stream every joint to the robot.
    """

    def __init__(
        self,
        robot: str,
        make_bridge: Callable[[str], Any],
        lock_path: str,
        locked_transports: frozenset[str] = frozenset({"ros2"}),
        exclusive_transports: frozenset[str] = frozenset(),
    ):
        self.robot = robot
        self.make_bridge = make_bridge
        self.lock_path = lock_path
        self.locked_transports = locked_transports
        self.exclusive_transports = exclusive_transports
        self._lock = threading.Lock()
        self._bridges: dict[str, tuple[Any, int]] = {}
        self._lock_fd: int | None = None
        # A forked child (a video writer, a module process) inherits the fd,
        # and flock holds while any copy is open: without this, a child that
        # outlives the robot process keeps the robot locked.
        forget = weakref.WeakMethod(self._forget_lock_in_child)
        os.register_at_fork(after_in_child=lambda: (method := forget()) and method())

    def attach(self, transport_name: str) -> Any:
        """This process's bridge over ``transport_name``, opened on first use."""
        with self._lock:
            if transport_name in self._bridges:
                bridge, users = self._bridges[transport_name]
                self._bridges[transport_name] = (bridge, users + 1)
                return bridge
            if transport_name in self.exclusive_transports:
                other = self.exclusive_transports.intersection(self._bridges)
                if other:
                    raise RuntimeError(
                        f"{self.robot}: this process already commands the robot over "
                        f"'{min(other)}', so not also over '{transport_name}': give every module the same "
                        f"transport (the deployment's {self.robot.lower()}_transport; check for an overridden actuator_port)"
                    )
            # One lock for every locked transport: flock is per open file, so a
            # second fd on the same path would be refused by this very process.
            takes_lock = transport_name in self.locked_transports and self._lock_fd is None
            if takes_lock:
                self._lock_fd = self._lock_robot()
            try:
                bridge = self.make_bridge(transport_name)
                bridge.open()
            except Exception:
                if takes_lock:
                    self._unlock_robot()
                raise
            self._bridges[transport_name] = (bridge, 1)
            return bridge

    def detach(self, transport_name: str) -> None:
        with self._lock:
            bridge, users = self._bridges[transport_name]
            if users > 1:
                self._bridges[transport_name] = (bridge, users - 1)
                return
            del self._bridges[transport_name]
            bridge.close()
            if not self.locked_transports.intersection(self._bridges):
                self._unlock_robot()

    def _lock_robot(self) -> int:
        import fcntl

        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise RuntimeError(
                f"Another process already commands the {self.robot}. Its modules share one "
                f"link to the robot, so they run as threads of the robot process: remove "
                "any `execution: process` from their conf/modules/*.yaml, and stop any "
                "other Solarian robot running on this computer."
            ) from None
        return fd

    def _forget_lock_in_child(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None
        self._bridges.clear()
        self._lock = threading.Lock()

    def _unlock_robot(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None


def smooth_toward(
    sent: np.ndarray, target: np.ndarray, dt: float, smoothing_s: float, max_speed: float,
) -> np.ndarray:
    """The next target to publish after ``sent``, toward ``target``.

    A low-pass with time constant ``smoothing_s`` (s), then at most
    ``max_speed * dt`` (rad/s times s) per joint. ``dt == 0`` does not move.
    """
    step = (target - sent) * (dt / (smoothing_s + dt) if dt else 0.0)
    limit = max_speed * dt
    return sent + np.clip(step, -limit, limit)


def integrate_odometry(pose: np.ndarray, twist: np.ndarray, dt: float) -> np.ndarray:
    """``pose`` (x, y in m, yaw in rad) after ``dt`` s at the body ``twist``
    (forward, lateral in m/s, angular in rad/s)."""
    x, y, yaw = pose
    forward, lateral, angular = twist
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        x + (c * forward - s * lateral) * dt,
        y + (s * forward + c * lateral) * dt,
        yaw + angular * dt,
    ])


class TwistStream:
    """When a bridge publishes the walking twist, and which.

    A twist lasts ``timeout_s`` after it was last set, and zeros keep
    streaming ``stop_stream_s`` after it stops, so the controller hears the
    stop. Thread-safe.
    """

    def __init__(self, timeout_s: float, stop_stream_s: float):
        self.timeout_s = timeout_s
        self.stop_stream_s = stop_stream_s
        self._lock = threading.Lock()
        self._twist = np.zeros(3)
        #: A twist set since the last step; it is stamped on the cycle's clock.
        self._twist_now = False
        self._twist_at = -math.inf
        self._streaming_until = -math.inf

    def set(self, forward: float, lateral: float, angular: float, *, at: float | None = None) -> None:
        with self._lock:
            self._twist = np.array([forward, lateral, angular], dtype=float)
            self._twist_now = at is None
            if at is not None:
                self._twist_at = at

    def step(self, now: float) -> tuple[np.ndarray, bool]:
        """The twist to publish at ``now``, and whether to publish this cycle."""
        with self._lock:
            if self._twist_now:
                self._twist_at, self._twist_now = now, False
            twist = self._twist.copy() if now - self._twist_at <= self.timeout_s else np.zeros(3)
            if np.any(twist):
                self._streaming_until = now + self.stop_stream_s
            return twist, now <= self._streaming_until

    def cancel(self) -> None:
        """Drop the twist and stop streaming now, as when a person takes the robot.

        Call it instead of :meth:`step` while the bridge publishes nothing.
        """
        with self._lock:
            self._twist = np.zeros(3)
            self._twist_now = False
            self._twist_at = -math.inf
            self._streaming_until = -math.inf

    @property
    def streamed(self) -> bool:
        """Whether a twist ever streamed since the last cancel; close sends a last zero then."""
        with self._lock:
            return self._streaming_until > -math.inf
