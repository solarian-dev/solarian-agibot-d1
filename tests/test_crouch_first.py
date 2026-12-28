"""Lying down in two steps from standing: crouch, then limp. A lock asked crouched stands up first."""

import time

import pytest

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.actions import D1Action
from solarian_agibot_d1.bridge import D1Bridge
from solarian_agibot_d1.emulator import DogModel
from solarian_agibot_d1.events import D1Event
from solarian_agibot_d1.module import D1BaseModule
from solarian_agibot_d1.protocol import DAMPING, Cmd
from solarian_agibot_d1.transport import FakeTransport
from solarian.core.action import ModuleAction


class Dog:
    def __init__(self, crouch_first=True, posture="stand_up"):
        self.transport = FakeTransport(DogModel(posture=posture, operator=True))
        self.dog = self.transport.dog
        self.bridge = D1Bridge(self.transport)
        self.bridge.operator_drive, self.bridge.crouch_first = True, crouch_first
        cfg = D1BaseModule.config_class(frequency=50., actuators={
            axis: {"id": i, "port": "fake:base"} for i, axis in enumerate(("x", "y", "yaw"))})
        self.base = D1BaseModule(cfg, "base")
        self.base.bridge = lambda: self.bridge
        self.events = []
        self.base.emit = lambda kind, **data: self.events.append((kind, data))
        self.bridge.step(time.monotonic())
        assert self.bridge.resume()
        self.run(.1)
        assert self.bridge.can_command

    def run(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.bridge.step(time.monotonic())
            if self.base._then_lock:
                self.base._lock_when_up(self.bridge)
            self.base._check_result(self.bridge)
            time.sleep(.01)

    def ask(self, action, seconds=.4):
        self.base._dispatch_action(ModuleAction(action_type=action, params={"request_id": str(int(action))}), time.monotonic())
        self.run(seconds)

    @property
    def codes(self):
        return [m["cmd"] for m in self.dog.received if m["type"] == "cmd" and m["cmd"] != Cmd.SDK_CONTROL]

    @property
    def results(self):
        return [(d["command"], d["ok"], d["why"]) for k, d in self.events if k == D1Event.BASE_RESULT]


def test_the_first_lie_down_crouches_and_the_second_goes_limp():
    dog = Dog()
    dog.ask(D1Action.LIE_DOWN)
    assert (dog.dog.posture, dog.codes, dog.results) == ("crawl", [0x6A], [("lie_down", True, "crouched")])
    dog.ask(D1Action.LIE_DOWN)
    assert dog.codes == [0x6A, 0x5A] and dog.dog.posture == "emergency"
    assert dog.results[-1] == ("lie_down", True, "measured") and not dog.dog.violations
    dog.ask(D1Action.STAND_UP)
    assert dog.dog.posture == "stand_up" and dog.results[-1] == ("stand_up", True, "measured")


def test_only_a_project_that_asks_for_it_ever_goes_limp():
    assert D1Bridge.crouch_first is False
    dog = Dog(crouch_first=False)
    for _ in range(3):
        dog.ask(D1Action.LIE_DOWN, .1)
    assert dog.codes == [0x6A] * 3


@pytest.mark.parametrize("change", ["standing", "locked", "high", "no height", "moving", "changing"])
def test_it_never_goes_limp_unless_seen_crouched_and_still(change):
    dog = Dog()
    dog.ask(D1Action.LIE_DOWN)
    if change in ("standing", "locked"):
        dog.dog.posture = {"standing": "stand_up", "locked": "lock"}[change]
    elif change == "changing":
        dog.dog.posture = "somewhere"
    elif change == "high":
        type(dog.dog).body_height, kept = property(lambda self: .30), type(dog.dog).body_height
    elif change == "no height":
        dog.dog.reports_position = False
    else:
        dog.dog.velocity, dog.dog.motion_at = [.3, 0., 0.], dog.dog.now + 9
    try:
        dog.run(.05)
        dog.ask(D1Action.LIE_DOWN, .02)
    finally:
        if change == "high":
            type(dog.dog).body_height = kept
    assert DAMPING not in dog.codes


def test_a_lock_asked_crouched_stands_up_and_then_locks():
    dog = Dog()
    dog.ask(D1Action.LIE_DOWN)
    dog.ask(D1Action.LOCK)
    assert dog.codes == [0x6A, 0x7A, 0x9B] and dog.dog.posture == "lock"
    assert dog.results[-1] == ("lock", True, "measured") and dog.base.locked


@pytest.mark.parametrize("action", [D1Action.VOICE_BRAKE, D1Action.LIE_DOWN, D1Action.STAND_UP])
def test_what_is_asked_while_it_rises_drops_the_lock(action):
    dog = Dog()
    dog.ask(D1Action.LIE_DOWN)
    dog.dog.ignored_cmds.add(Cmd.STAND_UP)  # Still on its way up.
    dog.ask(D1Action.LOCK, .05)
    assert dog.base._then_lock and dog.base.locked
    dog.ask(action, .05)
    dog.dog.posture = "stand_up"
    dog.run(.3)
    assert Cmd.LOCK not in dog.codes and not dog.base.locked and ("lock", True, "measured") not in dog.results


def test_a_dog_that_does_not_get_up_is_not_locked(monkeypatch):
    monkeypatch.setattr("solarian_agibot_d1.module.RISE_S", .1)
    dog = Dog()
    dog.ask(D1Action.LIE_DOWN)
    dog.dog.ignored_cmds.add(Cmd.STAND_UP)
    dog.ask(D1Action.LOCK, .3)
    assert Cmd.LOCK not in dog.codes and not dog.base.locked
    assert (D1Event.POSTURE_REFUSED, {"posture": "lock", "why": "not standing"}) in dog.events


def test_a_lying_dog_is_not_stood_up_by_a_lock():
    dog = Dog(posture="stand_down")
    dog.ask(D1Action.LOCK, .1)
    assert dog.codes == []


def test_only_the_exact_damping_packet_passes_and_only_when_asked_by_name():
    packet = {"type": "cmd", "role": "sdk", "cmd": DAMPING}
    protocol.check_outbound(packet, damping=True)
    for bad in (packet | {"cmd": 0x01}, packet | {"cmd": True}, packet | {"extra": 1}, protocol.heartbeat()):
        with pytest.raises(protocol.ProtocolError):
            protocol.check_outbound(bad, damping=True)
    with pytest.raises(protocol.ProtocolError):
        protocol.check_outbound(packet)
