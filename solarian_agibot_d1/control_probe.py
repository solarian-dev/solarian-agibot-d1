"""Who controls the D1, handed over and back, with the dog lying still.

    SOLARIAN_D1_HOST=<dog IP> python -m solarian_agibot_d1.control_probe --out ~/d1-captures/control.json
    SOLARIAN_D1_HOST=<dog IP> python -m solarian_agibot_d1.control_probe --give-back --out ~/d1-captures/give-back.json

It answers three questions, in order, each by what the dog's feedback says:

1. ``take``: does ``0xB3`` give the SDK control, and what text does
   ``feedback.function`` show then?
2. ``operator``: a person presses L2+R2+A on the remote's app. Does the
   remote get control back while the SDK holds it?
3. ``retake`` and ``give_back``: ``0xB3`` once more, then ``0xAA``. Does
   ``0xAA`` hand control to the remote?

A function counts only from feedback that arrived after the step began, and
only once distinct reports span the hold interval (:data:`HOLD_S`). A lost datagram
is resent: ``0xB3`` and ``0xAA`` are idempotent.

The only messages it can send are the heartbeat and the action codes
``0xB3`` and ``0xAA``: :class:`HandoffTransport` refuses every other one,
so it never sends a joystick, a posture or any other command.

It refuses to start unless the dog lies still (``control_mode`` in
:data:`LYING_MODES`, every speed under :data:`STILL`), the remote has
control, the battery is at least :data:`~bridge.BATTERY_FLOOR` and the
motion control's firmware is allowed. While it runs, a dog that stops lying
still, or goes quiet for :data:`STALE_S`, aborts it. However it ends (done,
a step that failed, an abort, an error, Ctrl-C, SIGTERM, SIGHUP), once it
has sent ``0xB3`` it resends ``0xAA`` with the heartbeat on until fresh
feedback reads ``remote`` for :data:`HAND_BACK_HOLD_S`, for up to
:data:`HAND_BACK_DEADLINE_S`; signals wait until that is over. If that never
comes it says so loudly and exits nonzero: ``--give-back`` then sends only
``0xAA``, with no checks, until the remote has control.

The capture holds the robot's serial number; keep it out of the repository
(what is printed masks it).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import signal
import sys
import threading
import time
from typing import Any, Callable

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.bridge import ALLOWED_FIRMWARE, BATTERY_FLOOR, battery_percent, motion_control_version
from solarian_agibot_d1.protocol import Cmd
from solarian_agibot_d1.transport import robot_host
from solarian_agibot_d1.udp_probe import Recorder, RecordingTransport, masked

#: The only action codes this probe sends.
HANDOFF_CMDS = frozenset({int(Cmd.SDK_CONTROL), int(Cmd.REMOTE_CONTROL)})
#: ``feedback.control_mode`` of a dog lying down: damped, as it starts.
LYING_MODES = frozenset({"init"})
#: m/s and rad/s: every body speed under this is a dog lying still.
STILL = 0.1
#: ``feedback.function`` while the remote has control, as the real dog says it.
REMOTE_FUNCTION = "remote"
#: s of heartbeats before the checks, for the dog to start talking; ``version`` comes about 1 Hz.
WARM_UP_S = 3.0
#: s old a message may be before the first ``0xB3``; the dog sends feedback ~93 Hz.
PREFLIGHT_STALE_S = 0.5
#: s without fresh feedback that aborts a run: longer than a Wi-Fi hiccup.
STALE_S = 2.0
#: s to wait for the dog to take an action code, resending it every RESEND_S.
CMD_WAIT_S = 4.0
RESEND_S = 0.5
#: s a function must read the same to count: a value that flickers is not an answer.
HOLD_S = 1.0
#: s to wait for a person on the remote's app; faster than FAST_OPERATOR_S aborts the retake.
OPERATOR_WAIT_S = 120.0
FAST_OPERATOR_S = 0.5
HAND_BACK_RESEND_S = 0.25
HAND_BACK_DEADLINE_S = 60.0
HAND_BACK_HOLD_S = 0.5
#: s the heartbeat stays on after the hand-back, so the capture shows what followed.
HAND_BACK_LINGER_S = 1.0
POLL_S = 0.02
#: Signals that end a run, after the hand-back.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class Abort(RuntimeError):
    """The dog is not lying still, or not talking, or a step got no answer: hand control back."""


class Interrupts:
    """Ctrl-C, SIGTERM and SIGHUP raise :class:`KeyboardInterrupt` only while armed; otherwise they wait.

    Installed only from the main thread, where Python delivers signals.
    """

    def __init__(self):
        self.armed = False
        self.pending = False
        self._previous: dict[int, Any] = {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for signum in STOP_SIGNALS:
                self._previous[signum] = signal.signal(signum, self._handle)
        return self

    def __exit__(self, *exc):
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)

    def _handle(self, signum, frame):
        self.pending = True
        if self.armed:
            self.armed = False
            raise KeyboardInterrupt

    def arm(self) -> None:
        self.armed = True
        if self.pending:
            self.armed = False
            raise KeyboardInterrupt


class HandoffTransport(RecordingTransport):
    """The heartbeat, ``0xB3`` and ``0xAA``, and nothing else, ever."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, read_only=False, **kwargs)
        #: Every action code sent, with ``time.monotonic()``.
        self.sent_cmds: list[tuple[float, int]] = []

    def _send(self, message):
        kind = message.get("type")
        if kind == "cmd" and message.get("cmd") in HANDOFF_CMDS:
            sock = self._sock
            if sock is None:
                raise ConnectionError("D1: the UDP transport is not open")
            sock.sendto(protocol.encode(message), self.robot)
            self.sent_cmds.append((time.monotonic(), message["cmd"]))
            return
        if kind != "heartbeat":
            raise PermissionError(f"D1: the control probe sends only heartbeats, 0xB3 and 0xAA, not {message!r}")
        super()._send(message)

    def send_motion(self, forward, lateral, yaw):
        raise PermissionError("D1: the control probe never sends a joystick")


def fresh_function(link: HandoffTransport, after: float = -math.inf, max_age: float = STALE_S) -> str | None:
    """``feedback.function`` as text, from feedback that arrived after ``after`` and is at most ``max_age`` old; else None."""
    feedback = link.latest("feedback")
    if feedback is None or feedback[1] <= after or time.monotonic() - feedback[1] > max_age:
        return None
    return protocol.text(feedback[0].get("function"))


def still_problem(link: HandoffTransport, max_age: float = STALE_S) -> str | None:
    """Why the dog does not count as lying still right now, or None."""
    now = time.monotonic()
    feedback = link.latest("feedback")
    if feedback is None or now - feedback[1] > max_age:
        return f"no fresh feedback from the dog for {max_age} s"
    mode = protocol.text(feedback[0].get("control_mode"))
    if mode not in LYING_MODES:
        function = protocol.text(feedback[0].get("function"))
        return f"control_mode is {mode!r} (function {function!r}), not lying ({sorted(LYING_MODES)})"
    odom = link.latest("odom_info")
    if odom is None or now - odom[1] > max_age:
        return f"no fresh odom_info from the dog for {max_age} s"
    speeds = []
    for key in ("v_body", "omega_body"):
        values = protocol.vector(odom[0].get(key), 3)
        if values is None:
            return f"odom_info.{key} is missing"
        speeds += values
    if any(abs(v) >= STILL for v in speeds):
        return f"the body moves: v_body/omega_body {[round(v, 3) for v in speeds]}"
    return None


def preflight(link: HandoffTransport) -> dict[str, Any]:
    """The checks before the first ``0xB3``; raises :class:`Abort` on any that fails."""
    problem = still_problem(link, PREFLIGHT_STALE_S)
    if problem:
        raise Abort(f"before taking control: {problem}")
    function = fresh_function(link, max_age=PREFLIGHT_STALE_S)
    if function != REMOTE_FUNCTION:
        raise Abort(f"before taking control: feedback.function is {function!r}, not {REMOTE_FUNCTION!r}")
    state = link.latest("dog_state")
    battery = battery_percent(state[0]) if state and time.monotonic() - state[1] <= PREFLIGHT_STALE_S else None
    if battery is None or battery < BATTERY_FLOOR:
        raise Abort(f"before taking control: the battery is {battery!r} %, under {BATTERY_FLOOR:.0f} % or unknown")
    version = link.latest("version")
    firmware = motion_control_version(version[0]) if version else None
    if firmware not in ALLOWED_FIRMWARE:
        raise Abort(f"before taking control: the motion control's firmware is {firmware!r}, not in {sorted(ALLOWED_FIRMWARE)}")
    return {"battery": battery, "firmware": firmware, "function": function}


def wait_held(link: HandoffTransport, wanted: Callable[[str | None], bool], seconds: float, hold_s: float,
              resend: Callable[[], None] | None = None, watch_still: bool = True,
              resend_s: float = RESEND_S) -> dict[str, Any]:
    """Until fresh ``feedback.function`` satisfies ``wanted`` for ``hold_s``, or ``seconds`` pass.

    Calls ``resend`` at once and every ``resend_s``, and counts only
    feedback that arrived after the step began. Aborts when ``watch_still``
    and the dog stops lying still.
    """
    started = time.monotonic()
    next_send = started
    held_from = None
    last_at = -math.inf
    seen: list[str | None] = []
    function = None
    while True:
        now = time.monotonic()
        if resend is not None and now >= next_send:
            next_send = now + resend_s
            resend()
        if watch_still:
            problem = still_problem(link)
            if problem:
                raise Abort(problem)
        report = link.latest("feedback")
        function = None
        if report is not None and report[1] > started and now - report[1] <= STALE_S:
            function = protocol.text(report[0].get("function"))
        if not seen or seen[-1] != function:
            seen.append(function)
            held_from = None
        if report is not None and report[1] > last_at and wanted(function):
            # A cached datagram cannot confirm itself. Measure the span on
            # receive timestamps, and start over after a gap in reports.
            at = report[1]
            if held_from is None or at - last_at > PREFLIGHT_STALE_S:
                held_from = at
            elif at - held_from >= hold_s and now - started <= seconds:
                return {"function": function, "after_s": round(held_from - started, 3), "seen": seen}
            last_at = at
        if now - started >= seconds:
            return {"function": function, "after_s": None, "seen": seen}
        time.sleep(POLL_S)


def is_sdk(function: str | None) -> bool:
    return function in protocol.SDK_FUNCTIONS


def is_remote(function: str | None) -> bool:
    return function == REMOTE_FUNCTION


def hand_back(link: HandoffTransport) -> dict[str, Any]:
    """``0xAA`` with the heartbeat on until fresh feedback reads ``remote``, or :data:`HAND_BACK_DEADLINE_S`. Never raises for a send."""
    failed = 0

    def send():
        nonlocal failed
        try:
            link.send_cmd(Cmd.REMOTE_CONTROL)
        except OSError:
            failed += 1

    started = time.monotonic()
    result = wait_held(link, is_remote, HAND_BACK_DEADLINE_S, HAND_BACK_HOLD_S, resend=send, watch_still=False,
                       resend_s=HAND_BACK_RESEND_S)
    result["confirmed_after_s"] = result.pop("after_s")
    time.sleep(HAND_BACK_LINGER_S)
    sent = sum(1 for at, code in link.sent_cmds if code == Cmd.REMOTE_CONTROL and at >= started)
    result.update(sent=sent, failed=failed, function_at_end=fresh_function(link, after=started))
    return result


def tell(say: Callable[[str], None], line: str) -> None:
    """``say``, which must never stop a hand-back."""
    try:
        say(line)
    except Exception:
        pass


def record(name: str, say: Callable[[str], None], steps: list[dict[str, Any]], result: dict[str, Any]) -> None:
    steps.append({"step": name, "at": time.monotonic(), **result})
    tell(say, f"{name}: {json.dumps(result, ensure_ascii=False)}")


def hand_back_step(link, say, steps, outcome) -> None:
    back = hand_back(link)
    record("hand_back", say, steps, back)
    outcome["remote_at_end"] = back["confirmed_after_s"] is not None and back["function_at_end"] == REMOTE_FUNCTION
    if not outcome["remote_at_end"]:
        tell(say, "!!! THE SDK MAY STILL HOLD CONTROL: the dog never confirmed 'remote'. "
                  "Run this probe again with --give-back, keep away from the dog, and use the remote's app (L2+R2+A).")


def run(link: HandoffTransport, say: Callable[[str], None], interrupts: Interrupts,
        operator_wait_s: float = OPERATOR_WAIT_S, warm_up_s: float = WARM_UP_S) -> dict[str, Any]:
    """The 3b sequence on an open link; once ``0xB3`` may have gone out, always hands control back."""
    steps: list[dict[str, Any]] = []
    outcome: dict[str, Any] = {"steps": steps, "completed": False, "aborted": None, "remote_at_end": None}
    took_control = False

    def take():
        link.send_cmd(Cmd.SDK_CONTROL)

    try:
        interrupts.arm()
        time.sleep(warm_up_s)
        record("preflight", say, steps, preflight(link))

        took_control = True
        result = wait_held(link, is_sdk, CMD_WAIT_S, HOLD_S, resend=take)
        record("take", say, steps, result)
        if result["after_s"] is None:
            raise Abort("0xB3 did not confirm a known SDK function")

        say(f"OPERATOR: press L2+R2+A on the remote's app now (waiting up to {operator_wait_s:.0f} s)")
        result = wait_held(link, is_remote, operator_wait_s, HOLD_S)
        result["suspiciously_fast"] = result["after_s"] is not None and result["after_s"] < FAST_OPERATOR_S
        record("operator", say, steps, result)
        if result["after_s"] is None:
            raise Abort("the remote's L2+R2+A did not give the remote control")

        if result["suspiciously_fast"]:
            raise Abort("remote returned too fast to attribute to the operator; refusing to retake")
        preflight(link)
        result = wait_held(link, is_sdk, CMD_WAIT_S, HOLD_S, resend=take)
        record("retake", say, steps, result)
        if result["after_s"] is None:
            raise Abort("0xB3 did not confirm a known SDK function the second time")

        result = wait_held(link, is_remote, CMD_WAIT_S, HOLD_S,
                           resend=lambda: link.send_cmd(Cmd.REMOTE_CONTROL))
        record("give_back", say, steps, result)
        if result["after_s"] is None:
            raise Abort("0xAA did not give the remote control")
        outcome["completed"] = True
    except Abort as why:
        outcome["aborted"] = str(why)
    except KeyboardInterrupt:
        outcome["aborted"] = "interrupted"
    except Exception as error:
        outcome["aborted"] = f"error: {error!r}"
    finally:
        interrupts.armed = False
        if outcome["aborted"]:
            tell(say, f"ABORT: {outcome['aborted']}")
        if took_control:
            hand_back_step(link, say, steps, outcome)
    return outcome


def give_back(link: HandoffTransport, say: Callable[[str], None], warm_up_s: float = 1.0) -> dict[str, Any]:
    """Only ``0xAA``, with no checks: to recover from a run that could not confirm the hand-back."""
    steps: list[dict[str, Any]] = []
    outcome: dict[str, Any] = {"steps": steps, "completed": False, "aborted": None, "remote_at_end": None}
    time.sleep(warm_up_s)
    record("before", say, steps, {"function": fresh_function(link)})
    hand_back_step(link, say, steps, outcome)
    outcome["completed"] = outcome["remote_at_end"]
    return outcome


def probe(host: str, say: Callable[[str], None], operator_wait_s: float = OPERATOR_WAIT_S,
          warm_up_s: float = WARM_UP_S, give_back_only: bool = False, port: int = protocol.ROBOT_PORT,
          bind: tuple[str, int] = ("0.0.0.0", protocol.LOCAL_PORT)) -> dict[str, Any]:
    started = time.monotonic()
    recorder = Recorder()
    with Interrupts() as interrupts:
        link = HandoffTransport(host, port=port, bind=bind, recorder=recorder)
        link.open()
        try:
            if give_back_only:
                outcome = give_back(link, say, min(warm_up_s, 1.0))
            else:
                outcome = run(link, say, interrupts, operator_wait_s, warm_up_s)
        finally:
            link.close()
    for entry in outcome["steps"]:
        entry["at"] = round(entry["at"] - started, 3)
    outcome["mode"] = "give_back" if give_back_only else "handoff"
    outcome["sent_cmds"] = [(round(t - started, 3), hex(code)) for t, code in link.sent_cmds]
    outcome["state"] = recorder.summary(started)
    return outcome


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--operator-wait", type=float, default=OPERATOR_WAIT_S, help="s to wait for L2+R2+A")
    parser.add_argument("--give-back", action="store_true", help="only send 0xAA until the remote has control")
    parser.add_argument("--out", required=True, help="where to write the full capture (JSON); not the repository")
    args = parser.parse_args(argv)
    host = robot_host()
    ipaddress.ip_address(host)  # an address, not a name: replies are matched by source address
    if not (math.isfinite(args.operator_wait) and 0 < args.operator_wait <= 600):
        parser.error("--operator-wait is in (0, 600] s")
    out = os.path.expanduser(args.out)
    if os.path.exists(out):
        parser.error(f"{out} exists; the probe does not overwrite a capture")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    def say(line: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)

    outcome = probe(host, say, args.operator_wait, give_back_only=args.give_back)
    with open(out, "x") as f:
        json.dump(outcome, f, indent=2, ensure_ascii=False)
    for t, mode in outcome["state"]["modes"]:
        say(f"{t:8.2f} s  mode {mode}")
    say(f"action codes sent: {outcome['sent_cmds']}")
    say(f"completed: {outcome['completed']}; aborted: {outcome['aborted']}; "
        f"remote at the end: {outcome['remote_at_end']}")
    say(f"one feedback, masked: {json.dumps(masked(outcome['state']['types'].get('feedback', {}).get('last')))}")
    say(f"full capture: {out}")
    return 0 if outcome["completed"] and outcome["remote_at_end"] is not False else 1


if __name__ == "__main__":
    sys.exit(main())
