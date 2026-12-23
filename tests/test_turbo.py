"""D1 Ultra Turbo gating with synthetic L1 pairs. No network or real dog."""

import time

import pytest

from solarian_agibot_d1.protocol import OperatorCommand as Op
from solarian_agibot_d1.turbo import TurboMonitor
from test_bridge import make, take
from test_operator_commands import make_module, send


def sample(owner="sdk", motion="running", kind="unknown", mode="rl"):
    return dict(function=owner, control_mode=mode, motion_mode=motion, motion_type=kind)


def feed(monitor, start, feedback):
    for n in range(14):
        monitor.observe(feedback, start + n * .05, True)
    return monitor.status(start + .66)


def handoff():
    monitor = TurboMonitor()
    assert feed(monitor, 0., sample("remote", "rest")) == "remote_rest"
    monitor.taking(.67)
    monitor.observe(sample(motion="rest"), .69, True)
    assert monitor.status(.69) == "checking"
    assert feed(monitor, .72, sample()) == "sdk_idle"
    return monitor


@pytest.mark.parametrize("kind", ["greet", "jump", "back_flip", "4", "two_leg_stand", "forward_jump"])
def test_stationary_tricks_are_never_sdk_idle(kind):
    monitor = handoff()
    assert feed(monitor, 1.40, sample(kind=kind)) == "activity"
    assert feed(monitor, 2.10, sample()) == "unknown"


@pytest.mark.parametrize("fault", ["missing", "null", "unrecognized", "motion", "gap", "regression",
                                   "owner", "posture", "forbid", "stale", "contradiction"])
def test_running_needs_a_new_stationary_transfer_after_interruption(fault):
    monitor = handoff()
    row = sample()
    if fault == "missing":
        del row["motion_type"]
    if fault in ("null", "unrecognized"):
        row["motion_type"] = fault
    if fault == "owner":
        row["function"] = "remote"
    if fault == "posture":
        row["control_mode"] = "lock"
    if fault == "forbid":
        row = sample(motion="forbid", kind="forbid")
    if fault == "contradiction":
        row = sample(motion="rest", kind="jump")
    if fault == "stale":
        assert monitor.status(1.7) == "unknown"
    else:
        stamp = {"gap": 1.7, "regression": 1.34}.get(fault, 1.40)
        monitor.observe(row, stamp, fault != "motion")
    assert feed(monitor, 1.72 if fault in ("stale", "gap") else 1.43, sample()) == "unknown"


def test_repeated_packets_no_take_or_late_activity_cannot_release():
    monitor = TurboMonitor()
    for _ in range(50):
        monitor.observe(sample("remote", "rest"), .01, True)
    monitor.taking(.02)
    assert feed(monitor, .05, sample()) == "unknown"
    assert feed(monitor, .75, sample("remote", "rest")) == "remote_rest"
    assert feed(monitor, 1.45, sample()) == "unknown"
    assert feed(monitor, 2.15, sample("remote", "rest")) == "remote_rest"
    monitor.taking(2.83)
    assert feed(monitor, 2.86, sample(motion="rest")) == "sdk_rest"
    assert feed(monitor, 3.56, sample()) == "unknown"


def test_turbo_off_on_off_under_remote():
    monitor = TurboMonitor()
    for i, motion in enumerate(("forbid", "rest", "forbid")):
        row = sample("remote", motion, "forbid" if motion == "forbid" else "unknown", "init")
        assert feed(monitor, i*.7, row) == ("off" if motion == "forbid" else "remote_rest")


def test_bridge_to_base_handoff_and_no_false_greet_ack(monkeypatch):
    clock = [10.]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    bridge, transport = make()
    sent = []
    transport.send_operator = sent.append
    base = make_module()
    base.bridge = lambda: bridge
    state = sample("remote", "rest")
    transport.dog.feedback = lambda: dict(state, type="feedback")

    def cycle(n=1):
        for _ in range(n):
            clock[0] += .02
            bridge.step(clock[0])

    cycle(31)
    assert bridge.turbo_status() == "remote_rest"
    assert bridge.resume()
    state.update(function="sdk")
    cycle(2)
    state.update(motion_mode="running")
    cycle(6)
    transport._received({"type": "speed_set", "level": "low"}, clock[0])
    send(base, Op.MODERATE)
    assert not sent
    cycle(25)
    assert bridge.turbo_status() == "sdk_idle"
    send(base, Op.MODERATE)
    assert sent == [Op.MODERATE]
    clock[0] += .01
    transport.dog.state_messages = lambda: []  # Feed the acknowledgement separately.
    transport._received({"type": "speed_set", "level": "mid"}, clock[0])
    transport._received(dict(state, type="feedback"), clock[0])
    base._check_operator(bridge)
    assert base.events[-1]["ok"]
    send(base, Op.JUMP)
    assert sent == [Op.MODERATE]
    send(base, Op.GREET)
    assert sent == [Op.MODERATE, Op.GREET]
    clock[0] += .02
    transport._received(dict(state, type="feedback"), clock[0])
    base._check_operator(bridge)
    assert base._operator_pending
    clock[0] += .02
    transport._received(dict(state, type="feedback", motion_type="greet"), clock[0])
    base._check_operator(bridge)
    assert base.events[-1]["why"] == "activity only" and not base.events[-1]["ok"]
    send(base, Op.GREET)
    assert sent == [Op.MODERATE, Op.GREET]


@pytest.mark.parametrize("kind", ["greet", "unknown", None, "other"])
def test_live_report_can_veto_even_after_a_valid_baseline(kind):
    monitor = handoff()
    row = sample(kind=kind)
    stamp = 1.38 if kind != "unknown" else 1.35  # older than the last qualified sample
    assert monitor.check((row, stamp), 1.39) == "unknown"
    assert monitor.status(1.39) == "unknown"


def test_forbid_only_allows_level_and_mode_with_verified_pair():
    bridge, transport = make()
    take(bridge)
    state = sample(motion="forbid", kind="forbid")
    sent = []
    transport.send_operator = sent.append
    transport.latest = lambda kind: (state if kind == "feedback" else {"level": "low"}, time.monotonic() - .001)
    bridge._turbo.observe(state, time.monotonic() - .01, True)
    assert bridge.operator_command(Op.GREET, time.monotonic()+.2) == "LAB not ready"
    assert bridge.operator_command(Op.MODERATE, time.monotonic()+.2) is None
    del state["motion_type"]
    assert bridge.operator_command(Op.FAST, time.monotonic()+.2) == "busy or unknown"
    assert sent == [Op.MODERATE]


def test_quiet_window_starts_with_the_first_quiet_sample():
    monitor = TurboMonitor()
    row = sample("remote", "rest")
    monitor.observe(row, 0., False)
    for stamp in (.15, .30, .45, .60):
        monitor.observe(row, stamp, True)
    assert monitor.status(.60) == "checking"
    monitor.observe(row, .70, True)
    assert monitor.status(.70) == "remote_rest"
