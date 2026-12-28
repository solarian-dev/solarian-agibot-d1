"""How the bridge reaches the D1: over UDP, or a D1 in memory.

The transport name is the first part of a bus port (``udp_read_only:base``):

- ``udp_read_only``: the robot over L1, observed only. It sends heartbeats,
  which the robot needs before it sends state, and nothing else: no ``cmd``,
  no ``remote``; asking it to raises.
- ``udp``: the robot over L1, commanded.
- ``fake``: :class:`~solarian_agibot_d1.emulator.DogModel` in memory.

The robot's address is the environment variable :data:`HOST_ENV`, which has
no default: a deployment sets it, and nothing in the repository names it.

:class:`UdpTransport` has a watchdog of its own: when a nonzero joystick is
not refreshed for :data:`MOTION_WATCHDOG_S`, it sends a zero joystick,
whatever the bridge does. ``dog_task`` never stops the robot when messages
stop, so this is what stops it when the bridge's loop stalls.
"""

from __future__ import annotations

import errno
import ipaddress
import logging
import os
import socket
import threading
import time
import weakref
from abc import ABC, abstractmethod
from typing import Any

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.emulator import DogModel

logger = logging.getLogger(__name__)

TRACE_MOTION = os.environ.get("D1_MOTION_TRACE") == "1"


def _trace_motion(message, sent_ns):
    # Outside the command locks, after a successful send. Never log a peer,
    # control token or the raw datagram. Axes are in wire order, including sign.
    if TRACE_MOTION:
        logger.info("D1 trace sent ns=%d joystick=%s", sent_ns, message["joystick"])


HOST_ENV = "SOLARIAN_D1_HOST"
#: s a nonzero joystick holds before the transport sends zero ones, and s
#: it keeps sending them, one each heartbeat, unless a new joystick comes.
MOTION_WATCHDOG_S = 0.3
ZERO_STREAM_S = 1.0
#: Bytes; a state message is a few hundred.
MAX_DATAGRAM = 65507


class ReadOnlyError(PermissionError):
    """A command on a transport that only observes the robot."""


class D1Transport(ABC):
    #: True: observe only, never command the robot.
    read_only: bool

    def __init__(self):
        self._latest: dict[str, tuple[dict[str, Any], float]] = {}
        self._latest_lock = threading.Lock()

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    def latest(self, kind: str) -> tuple[dict[str, Any], float] | None:
        """The robot's latest ``kind`` message and its ``time.monotonic()`` arrival, or None before one."""
        with self._latest_lock:
            return self._latest.get(kind)

    def _received(self, message: dict[str, Any], at: float) -> None:
        with self._latest_lock:
            self._latest[message["type"]] = (message, at)

    @abstractmethod
    def send_cmd(self, code: int) -> None:
        """An action code from :class:`~solarian_agibot_d1.protocol.Cmd`."""

    @abstractmethod
    def send_motion(self, forward: float, lateral: float, yaw: float) -> None:
        """The joystick for a normalized body twist, each axis in [-1, 1]."""

    def send_lean(self, yaw: float, pitch: float) -> None:
        """The joystick that turns the body in ``stay`` (:func:`~solarian_agibot_d1.protocol.lean`)."""
        raise NotImplementedError


def bind_local(bind: tuple[str, int]) -> socket.socket:
    """A UDP socket bound to ``bind``, the port the dog sends its state to.

    No SO_REUSEADDR: one client per computer, so a second one is refused here.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(bind)
    except OSError as error:
        sock.close()
        if error.errno == errno.EADDRINUSE:
            raise OSError(
                error.errno,
                f"D1: UDP port {bind[1]} is in use, most likely by another D1 client (a robot "
                f"process or a probe); stop it first (`lsof -nP -iUDP:{bind[1]}` shows which program)",
            ) from error
        raise
    return sock


class UdpTransport(D1Transport):
    """``dog_task`` over one UDP socket, bound to :data:`~protocol.LOCAL_PORT`.

    The robot answers to the address list it keeps of its clients, on that
    fixed port, so the socket that sends is the one that listens. Datagrams
    from any other host are dropped.
    """

    def __init__(
        self,
        host: str,
        read_only: bool,
        port: int = protocol.ROBOT_PORT,
        bind: tuple[str, int] = ("0.0.0.0", protocol.LOCAL_PORT),
    ):
        super().__init__()
        if port != protocol.ROBOT_PORT and not _is_loopback(host):
            raise ValueError(f"D1: the robot is written to on port {protocol.ROBOT_PORT} only, not {port}")
        if port in protocol.FORBIDDEN_PORTS:
            raise ValueError(f"D1: port {port} is never written to")
        self.robot = (host, port)
        self.read_only = read_only
        self.bind = bind
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._send_lock = threading.Lock()
        #: When the last nonzero joystick went out, or None while still.
        self._moving_since_refresh: float | None = None
        #: Until when the watchdog keeps sending zero joysticks.
        self._zeros_until = -1.0
        self._warned_garbage = False
        # A forked child (a video writer) inherits the socket, and the port
        # stays taken while any copy is open: without this, a child that
        # outlives a killed robot process blocks the next one, and the probe
        # that hands the dog back.
        forget = weakref.WeakMethod(self._forget_socket_in_child)
        os.register_at_fork(after_in_child=lambda: (method := forget()) and method())

    def _forget_socket_in_child(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    # ---- lifecycle -----------------------------------------------------------
    def open(self) -> None:
        sock = bind_local(self.bind)
        sock.settimeout(0.1)
        self._sock = sock
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._receive, name="d1-udp-receive", daemon=True),
            threading.Thread(target=self._keepalive, name="d1-udp-heartbeat", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def close(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=1.0)
        self._threads = []
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    @property
    def local_address(self) -> tuple[str, int]:
        return self._sock.getsockname()

    # ---- sending ---------------------------------------------------------------
    def _send(self, message: dict[str, Any], *, operator=None, lean=False, damping=False) -> None:
        """The only way out to the robot: the allow-list, then one address."""
        if self.read_only and message.get("type") != "heartbeat":
            raise ReadOnlyError(f"D1: the read-only transport sends heartbeats only, not {message.get('type')!r}")
        datagram = protocol.encode(message, operator=operator, lean=lean, damping=damping)
        sock = self._sock
        if sock is None:
            raise ConnectionError("D1: the UDP transport is not open")
        sock.sendto(datagram, self.robot)

    def send_operator(self, command: protocol.OperatorCommand) -> None:
        if not isinstance(command, protocol.OperatorCommand):
            raise protocol.ProtocolError("expected a named operator command")
        with self._send_lock:
            self._send({"type": "cmd", "role": protocol.ROLE, "cmd": command.value}, operator=command)

    def send_damping(self) -> None:
        """Leave the legs limp. The bridge has just seen the dog crouched and still."""
        with self._send_lock:
            self._send({"type": "cmd", "role": protocol.ROLE, "cmd": protocol.DAMPING}, damping=True)

    def send_cmd(self, code: int) -> None:
        if self.read_only:
            raise ReadOnlyError("D1: the read-only transport sends no action code")
        with self._send_lock:
            self._send(protocol.cmd(code))

    def send_motion(self, forward: float, lateral: float, yaw: float) -> None:
        self._send_joystick(protocol.remote(forward, lateral, yaw))

    def send_lean(self, yaw: float, pitch: float) -> None:
        self._send_joystick(protocol.lean(yaw, pitch), lean=True)

    def _send_joystick(self, message: dict[str, Any], *, lean: bool = False) -> None:
        if self.read_only:
            raise ReadOnlyError("D1: the read-only transport sends no joystick")
        with self._send_lock:
            self._send(message, lean=lean)
            self._moving_since_refresh = time.monotonic() if any(message["joystick"]) else None
            self._zeros_until = -1.0
            sent_ns = time.monotonic_ns()
        _trace_motion(message, sent_ns)

    # ---- threads -----------------------------------------------------------------
    def _keepalive(self) -> None:
        next_at = time.monotonic()
        while not self._stop.is_set():
            try:
                zero = None
                with self._send_lock:
                    self._send(protocol.heartbeat())
                    now = time.monotonic()
                    since = self._moving_since_refresh
                    if since is not None and now - since > MOTION_WATCHDOG_S:
                        self._moving_since_refresh = None
                        self._zeros_until = now + ZERO_STREAM_S
                        logger.warning(
                            "D1: no new walking command for %.1f s; the transport stops the robot",
                            MOTION_WATCHDOG_S,
                        )
                    if now <= self._zeros_until:
                        # One datagram may be lost: a zero each heartbeat for a while.
                        zero = protocol.remote(0.0, 0.0, 0.0)
                        self._send(zero)
                        sent_ns = time.monotonic_ns()
                if zero is not None:
                    _trace_motion(zero, sent_ns)
            except OSError as error:
                # If the Wi-Fi is down, even the zeros may be lost. Braking is unverified.
                logger.debug("D1: heartbeat not sent (%s)", error)
            next_at += protocol.HEARTBEAT_PERIOD_S
            self._stop.wait(max(0.0, next_at - time.monotonic()))

    def _receive(self) -> None:
        sock = self._sock
        while not self._stop.is_set():
            try:
                datagram, (source, _) = sock.recvfrom(MAX_DATAGRAM)
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    return
                continue
            if source != self.robot[0]:
                continue
            try:
                message = protocol.decode(datagram)
            except Exception:  # noqa: BLE001 - without this thread no hand-back is ever confirmed
                message = None
            if message is None:
                if not self._warned_garbage:
                    self._warned_garbage = True
                    logger.warning("D1: dropped a datagram that is not a JSON state message")
                continue
            self._received(message, time.monotonic())


class FakeTransport(D1Transport):
    """A :class:`DogModel` in memory, advanced to the present on every read and send.

    ``read_only`` makes it refuse commands like the UDP one, to test the bridge
    over a read-only link.
    """

    def __init__(self, dog: DogModel | None = None, read_only: bool = False):
        super().__init__()
        self.dog = dog or DogModel()
        self.read_only = read_only
        self._lock = threading.Lock()
        self._at: float | None = None
        #: Every normalized joystick sent, in order.
        self.motions: list[tuple[float, float, float]] = []
        #: Every lean sent, in order: yaw and pitch.
        self.leans: list[tuple[float, float]] = []
        #: Every action code sent, in order.
        self.cmds: list[int] = []
        self.is_open = False

    def open(self) -> None:
        self.is_open = True

    def close(self) -> None:
        self.is_open = False

    def _advance(self) -> None:
        now = time.monotonic()
        with self._lock:
            if self._at is not None:
                self.dog.step(now - self._at)
            self._at = now
            self.dog.handle(protocol.heartbeat())
            messages = self.dog.state_messages()
        for message in messages:
            self._received(message, now)

    def latest(self, kind: str) -> tuple[dict[str, Any], float] | None:
        self._advance()
        return super().latest(kind)

    def send_cmd(self, code: int) -> None:
        if self.read_only:
            raise ReadOnlyError("D1: the read-only transport sends no action code")
        message = protocol.cmd(code)
        self._advance()
        with self._lock:
            self.cmds.append(int(code))
            self.dog.handle(message)

    def send_motion(self, forward: float, lateral: float, yaw: float) -> None:
        if self.read_only:
            raise ReadOnlyError("D1: the read-only transport sends no joystick")
        message = protocol.remote(forward, lateral, yaw)
        self._advance()
        with self._lock:
            self.motions.append((float(forward), float(lateral), float(yaw)))
            self.dog.handle(message)
        _trace_motion(message, time.monotonic_ns())

    def send_lean(self, yaw: float, pitch: float) -> None:
        if self.read_only:
            raise ReadOnlyError("D1: the read-only transport sends no joystick")
        message = protocol.lean(yaw, pitch)
        self._advance()
        with self._lock:
            self.leans.append((float(yaw), float(pitch)))
            self.dog.handle(message)
        _trace_motion(message, time.monotonic_ns())

    def send_operator(self, command: protocol.OperatorCommand) -> None:
        if self.read_only:
            raise ReadOnlyError("D1: the read-only transport sends no action code")
        self._advance()
        with self._lock:
            self.dog.handle({"type": "cmd", "role": protocol.ROLE, "cmd": command.value})

    def send_damping(self) -> None:
        if self.read_only:
            raise ReadOnlyError("D1: the read-only transport sends no action code")
        self._advance()
        with self._lock:
            self.dog.handle({"type": "cmd", "role": protocol.ROLE, "cmd": protocol.DAMPING})


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def robot_host() -> str:
    host = os.environ.get(HOST_ENV, "").strip()
    if not host:
        raise RuntimeError(
            f"D1: set {HOST_ENV} to the robot's address (its Wi-Fi access point) to use the UDP transport; "
            "a deployment profile sets it, never the repository"
        )
    return host


def make_transport(name: str) -> D1Transport:
    if name == "fake":
        return FakeTransport()
    if name == "udp_read_only":
        return UdpTransport(robot_host(), read_only=True)
    if name == "udp":
        return UdpTransport(robot_host(), read_only=False)
    raise ValueError(f"D1: unknown transport {name!r}; use udp_read_only, udp or fake")
