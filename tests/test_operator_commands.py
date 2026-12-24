"""No network. Exercise serialization, actual bridge checks and module dispatch."""

import json
import time
from types import SimpleNamespace

import pytest
from solarian.core.action import ModuleAction

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.actions import D1Action
from solarian_agibot_d1.module import D1BaseModule
from solarian_agibot_d1.protocol import OperatorCommand as Op
from solarian_agibot_d1.transport import UdpTransport, ReadOnlyError
from test_bridge import make, take


@pytest.mark.parametrize("command", list(Op))
def test_only_typed_operator_packets(command):
    sent = []
    link = UdpTransport("127.0.0.1", read_only=True)
    link._sock = SimpleNamespace(sendto=lambda packet, address: sent.append(json.loads(packet)))
    with pytest.raises(ReadOnlyError):
        link.send_operator(command)
    link.read_only = False
    with pytest.raises(protocol.ProtocolError):
        link.send_operator(command.value)
    link.send_operator(command)
    assert sent == [{"type": "cmd", "role": "sdk", "cmd": command.value}]
    for code in {True, 0x5A, 0xC1, 0xC2, 0xB5} - {command.value}:
        with pytest.raises(protocol.ProtocolError):
            protocol.encode(dict(sent[0], cmd=code), operator=command)


def settle(bridge, feedback):
    now = time.monotonic()
    for i in range(7):
        bridge._turbo.observe(feedback, now - .61 + i * .1, True)


def make_module():
    cfg = D1BaseModule.config_class(frequency=50., actuators={
        axis: {"id": i, "port": "fake:base"} for i, axis in enumerate(("x", "y", "yaw"))})
    base = D1BaseModule(cfg, "base")
    base.events = []
    base.emit = lambda kind, **data: base.events.append(data)
    base.operator_actions = frozenset(Op.__members__)
    return base


def send(base, command, seconds=.20):
    action = ModuleAction(action_type=D1Action.OPERATOR, params={
        "command": command.name, "request_id": "operator", "_operator_until": time.monotonic() + seconds})
    base._dispatch_action(action, time.monotonic())


@pytest.mark.parametrize("command", [c for c in Op if c not in protocol.TURBO])
def test_operator_feedback_is_later_than_send_and_activity_never_claims_success(command):
    bridge, transport = make()
    take(bridge)
    sent = []
    feedback = dict(function="sdk", control_mode={Op.MOVE: "stay", Op.RISE: "stand_down"}.get(command, "rl"), motion_mode="rest", motion_type="unknown")
    data = {"feedback": feedback, "speed_set": {"level": "mid"}}
    transport.send_operator = sent.append
    transport.latest = lambda kind: (data[kind], time.monotonic() - .001)
    base = make_module()
    base.bridge = lambda: bridge
    settle(bridge, feedback)
    send(base, command)
    assert sent == [command] and not base.events
    base._check_operator(bridge)
    assert not base.events
    feedback.update(control_mode=protocol.MODES.get(command, "rl"), motion_mode="running", motion_type="greet")
    data["speed_set"]["level"] = protocol.LEVELS.get(command, "mid")
    time.sleep(.003)
    base._check_operator(bridge)
    event, = base.events
    assert event["ok"] == (command in protocol.LEVELS or command in protocol.MODES)
    assert event["why"] == ("observed" if event["ok"] else "activity only")
    assert sent == [command]


@pytest.mark.parametrize("fault", ["expired", "disabled", "brake", "moving", "read_only", "sdk", "remote",
                                    "stale", "lab", "busy", "level", "mode", "missing", "late"])
def test_refuses_uncertain_commands(fault):
    bridge, transport = make()
    take(bridge)
    base = make_module()
    base.bridge = lambda: bridge
    feedback = dict(function="sdk", control_mode="rl", motion_mode="rest", motion_type="unknown")
    reports = {"feedback": feedback, "speed_set": {"level": "mid"}}
    sent = []
    transport.send_operator = sent.append
    transport.latest = lambda k: (reports[k], time.monotonic() - (.9 if fault == "stale" else .001))
    settle(bridge, feedback)
    if fault == "disabled":
        base.operator_actions = frozenset()
    elif fault == "brake":
        base._brake_until = time.monotonic() + 1.
    elif fault == "moving":
        bridge.stationary = False
    elif fault == "read_only":
        transport.read_only = True
    elif fault == "sdk":
        bridge.can_command = False
    elif fault == "remote":
        feedback["function"] = "remote"
    elif fault == "lab":
        feedback["motion_mode"] = "forbid"
    elif fault == "busy":
        feedback["motion_mode"] = "running"
    elif fault == "level":
        reports["speed_set"]["level"] = "high"
    elif fault == "mode":
        feedback["control_mode"] = "stay"
    elif fault == "missing":
        transport.latest = lambda k: None
    elif fault == "late":
        bridge._last_good_at -= .6
    send(base, Op.CRAWL_FORWARD, -.1 if fault == "expired" else .1)
    assert base.events[-1]["ok"] is False and not sent


def test_sim_only_reports_logical_transitions():
    base = make_module()
    base.bridge = lambda: None
    for command, ok in [(Op.STAY, True), (Op.JUMP, False), (Op.MOVE, True),
                        (Op.CRAWL_FORWARD, False), (Op.MODERATE, True), (Op.CRAWL_FORWARD, True)]:
        send(base, command)
        assert base.events[-1]["ok"] == ok
        if ok:
            assert base.events[-1]["why"] == "simulated"


def test_lost_confirmation_does_not_retry_or_claim_success():
    bridge, transport = make()
    take(bridge)
    base = make_module()
    base.bridge = lambda: bridge
    sent = []
    feedback = dict(function="sdk", control_mode="rl", motion_mode="rest", motion_type="unknown")
    transport.latest = lambda k: (feedback, time.monotonic() - .001)
    transport.send_operator = sent.append
    settle(bridge, feedback)
    send(base, Op.GREET)
    send(base, Op.BACKFLIP)
    assert base.events[-1]["why"] == "inhibited"
    base._operator_pending = Op.GREET, "operator", time.monotonic() - 4
    base._check_operator(bridge)
    assert base.events[-1]["why"] == "unconfirmed" and not base.events[-1]["ok"]
    assert base._operator_pending is None and sent == [Op.GREET]


@pytest.mark.parametrize("command,before,after", [
    (Op.TURBO_ON, ("forbid", "forbid"), ("running", "unknown")), (Op.TURBO_OFF, ("rest", "unknown"), ("forbid", "forbid")),
    (Op.BIPED, ("running", "two_leg_stand"), ("running", "unknown"))])
def test_turbo_and_coming_down_are_confirmed_by_what_the_dog_reports(command, before, after):
    bridge, transport = make()
    take(bridge)
    sent = []
    feedback = dict(function="sdk", control_mode="rl", motion_mode=before[0], motion_type=before[1])
    transport.send_operator = sent.append
    transport.latest = lambda kind: (feedback, time.monotonic() - .001)
    base = make_module()
    base.bridge = lambda: bridge
    settle(bridge, feedback)
    send(base, command)
    time.sleep(.003)
    base._check_operator(bridge)
    assert sent == [command] and not base.events, "nothing has changed yet"
    feedback.update(motion_mode=after[0], motion_type=after[1])
    base._check_operator(bridge)
    assert base.events[-1]["ok"] and base.events[-1]["why"] == "observed"
