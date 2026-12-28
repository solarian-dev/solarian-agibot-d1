"""Driving inside the operator's modes: the body leans in Stay, and each speed level has its own limit."""

import time

import numpy as np
import pytest

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.bridge import LEVEL_CHANGE_S, D1Bridge
from solarian_agibot_d1.emulator import DogModel
from solarian_agibot_d1.protocol import OperatorCommand
from solarian_agibot_d1.transport import FakeTransport


def step(bridge, seconds=.0, twist=None):
    end = time.monotonic() + seconds
    while True:
        if twist is not None:
            bridge.set_twist(*twist)
        bridge.step(time.monotonic())
        if time.monotonic() >= end:
            return
        time.sleep(.01)


@pytest.fixture
def driving():
    transport = FakeTransport(DogModel(posture="stand_up", operator=True))
    bridge = D1Bridge(transport)
    bridge.operator_drive = True
    step(bridge)
    assert bridge.resume()
    step(bridge, .1)
    assert bridge.can_command
    return bridge, transport


def order(bridge, name):
    assert bridge.operator_command(OperatorCommand[name], time.monotonic() + .2) is None
    step(bridge, .05)


def test_a_lean_is_yaw_and_pitch_only_and_never_a_walk():
    message = protocol.lean(yaw=.2, pitch=-.3)
    assert message["joystick"] == [0., 0., -.2, .3] and message["button"] == [0.] * 14
    protocol.check_outbound(message, lean=True)
    with pytest.raises(protocol.ProtocolError, match="pitches"):
        protocol.check_outbound(message)
    for axis in (protocol.FORWARD, protocol.LATERAL):
        moving = protocol.lean(yaw=.2, pitch=.1)
        moving["joystick"][axis] = .1
        with pytest.raises(protocol.ProtocolError, match="walk"):
            protocol.check_outbound(moving, lean=True)


def test_in_stay_the_keys_lean_the_body_and_the_feet_stay(driving):
    bridge, transport = driving
    order(bridge, "STAY")
    assert transport.dog.feedback()["control_mode"] == "stay" and bridge.walk_since is not None
    step(bridge, .8, (.25, 0., .4))
    yaw, pitch = transport.leans[-1]
    assert yaw == pitch == pytest.approx(1.), "as far as the remote's stick"
    assert transport.dog.lean[1] > 0, "forward puts the nose down"
    assert transport.dog.pose[:2] == [0., 0.] and not transport.dog.violations
    step(bridge, .8, (0., 0., 0.))
    assert transport.leans[-1] == (0., 0.) and np.allclose(transport.dog.lean, 0.)
    order(bridge, "MOVE")
    step(bridge, .3, (.25, 0., 0.))
    assert transport.motions[-1][0] > 0 and transport.dog.pose[0] > 0


def test_a_walk_never_becomes_a_lean_nor_a_lean_a_walk(driving):
    bridge, transport = driving
    standing = bridge.walk_since
    order(bridge, "STAY")
    leaning = bridge.walk_since
    assert leaning != standing
    transport.dog.posture = "stand_up"  # A person changes it with the remote's app.
    transport.motions.clear()
    bridge.set_twist(.25, 0., 0.)
    bridge.step(time.monotonic())
    assert not any(any(m) for m in transport.motions)
    assert bridge.walk_since not in (None, leaning)


def test_without_the_option_stay_takes_no_joystick(driving):
    bridge, transport = driving
    bridge.operator_drive = False
    order(bridge, "STAY")
    step(bridge, .2, (.25, 0., .4))
    assert bridge.walk_since is None and not any(any(v) for v in transport.leans)


def test_a_faster_level_raises_the_speed_limit_with_it(driving):
    bridge, transport = driving
    bridge.overspeed_hands_back = False
    order(bridge, "FAST")
    assert transport.latest("speed_set")[0]["level"] == "high"
    step(bridge, 1., (2.5, 0., .4))
    assert transport.dog.velocity == pytest.approx([2.5, 0., .4], abs=.05), "the speeds asked for, at any level"


def test_a_trick_needs_turbo_and_two_legs_still_walk(driving):
    bridge, transport = driving
    assert bridge.operator_command(OperatorCommand.BIPED, time.monotonic() + .2) == "LAB not ready"
    transport.dog.turbo = True
    step(bridge, 1.)
    refused = bridge.operator_command(OperatorCommand.BIPED, time.monotonic() + .2)
    assert refused == "busy or unknown", "until a person checks how this robot reports Turbo"
    bridge._turbo.idle_verified = True
    step(bridge, 1.)
    order(bridge, "BIPED")
    assert transport.dog.imu_info()["rpy"][1] < -1.4 and transport.dog.feedback()["control_mode"] == "rl"
    step(bridge, .5, (.25, 0., 0.))
    assert transport.dog.pose[0] > 0


def test_a_zero_twist_can_go_out_at_once():
    import numpy as np
    from types import SimpleNamespace

    from solarian_agibot_d1.module import D1BaseModule

    base = object.__new__(D1BaseModule)
    for at_once, left in ((False, 1.99), (True, 0.)):
        base.cfg = SimpleNamespace(stop_at_once=at_once, max_linear_accel=.5, max_angular_accel=1.5)
        assert base._ramp(np.array([2., 0., 0.]), np.zeros(3), .02)[0] == pytest.approx(left)
        assert base._ramp(np.zeros(3), np.array([2., 0., 0.]), .02)[0] == pytest.approx(.01), "it still speeds up slowly"


def test_walking_stops_at_once_also_while_it_goes_on_turning():
    from types import SimpleNamespace

    from solarian_agibot_d1.module import D1BaseModule

    base = object.__new__(D1BaseModule)
    walking, turning = np.array([1.4, .3, 0.]), np.array([0., 0., .5])
    for at_once, left in ((False, 1.39), (True, 0.)):
        base.cfg = SimpleNamespace(stop_at_once=at_once, max_linear_accel=.5, max_angular_accel=1.5)
        twist = base._ramp(walking, turning, .02)
        assert twist[0] == pytest.approx(left, abs=.001) and (twist[1] == 0.) == at_once
        assert twist[2] == pytest.approx(.03), "the turn keeps its own ramp"
    slower = base._ramp(walking, np.array([.7, 0., .5]), .02)
    assert slower[0] > 1.38, "walking slower is still a ramp"
    assert walking.tolist() == [1.4, .3, 0.]


def turbo(bridge, transport):
    bridge._turbo.idle_verified = True
    step(bridge, .6)
    order(bridge, "TURBO_ON")
    assert transport.dog.turbo
    step(bridge, .6)


def test_turbo_goes_on_only_from_off_and_off_only_at_rest(driving):
    bridge, transport = driving
    turbo(bridge, transport)
    order(bridge, "GREET")
    assert bridge.operator_command(OperatorCommand.TURBO_OFF, time.monotonic() + .2) == "busy or unknown"
    step(bridge, 3.)
    order(bridge, "TURBO_OFF")
    assert not transport.dog.turbo


def test_the_second_biped_comes_down(driving):
    bridge, transport = driving
    turbo(bridge, transport)
    order(bridge, "BIPED")
    step(bridge, .3)
    assert transport.dog.posture == "biped"
    for other in ("JUMP", "BACKFLIP", "STAY", "CRAWL"):
        assert bridge.operator_command(OperatorCommand[other], time.monotonic() + .2) == "busy or unknown"
    order(bridge, "BIPED")
    assert transport.dog.posture == "stand_up"


def test_crawl_lowers_the_dog_in_place_it_walks_there_and_rises(driving):
    bridge, transport = driving
    step(bridge, .6)
    assert bridge.operator_command(OperatorCommand.RISE, time.monotonic() + .2) == "requires stand_down"
    order(bridge, "CRAWL")
    assert transport.dog.feedback()["control_mode"] == "stand_down" and transport.dog.pose[0] == 0.
    step(bridge, .5, (.3, 0., 0.))
    assert transport.dog.pose[0] > .05
    step(bridge, 1.)
    assert bridge.operator_command(OperatorCommand.GREET, time.monotonic() + .2) == "requires rl"
    order(bridge, "RISE")
    assert transport.dog.posture == "stand_up"


@pytest.mark.parametrize("posture", ["stand_up", "crawl", "balance", "lock", "biped"])
def test_the_level_changes_in_any_posture(driving, posture):
    bridge, transport = driving
    transport.dog.posture = posture
    step(bridge, .05)
    for name, level in (("MODERATE", "mid"), ("FAST", "high"), ("SLOW", "low")):
        order(bridge, name)
        assert transport.dog.level == level and bridge.can_command


@pytest.mark.parametrize("hands_back", [False, True])
def test_the_level_changes_while_it_walks_and_it_walks_on(driving, hands_back):
    """The dog takes a moment to report the new level, and another to slow down to it."""
    bridge, transport = driving
    bridge.overspeed_hands_back = hands_back
    latest, late = transport.latest, {}

    def reported(kind):
        report = latest(kind)
        if kind == "speed_set" and time.monotonic() < late.get("until", 0.):
            return {"type": "speed_set", "level": late["level"]}, report[1]
        if kind == "odom_info" and time.monotonic() < late.get("until", 0.) and late["level"] == "high":
            return {**report[0], "v_body": [2.9, 0., 0.]}, report[1]
        return report
    transport.latest = reported
    walking = bridge.walk_since
    step(bridge, .3, (3., 0., 0.))
    for name, before, speed in (("FAST", "low", 3.), ("SLOW", "high", 1.)):
        late.update(level=before, until=time.monotonic() + .6)
        assert bridge.operator_command(OperatorCommand[name], time.monotonic() + .2) is None
        step(bridge, .5, (3., 0., 0.))
        assert bridge.can_command and bridge.walk_since == walking and transport.motions[-1][0] > 0, name
        step(bridge, .4, (3., 0., 0.))
        assert transport.dog.velocity[0] == pytest.approx(speed, abs=.05)
    assert not transport.dog.violations


def test_the_wider_limit_of_a_level_change_ends(driving):
    bridge, transport = driving
    order(bridge, "FAST")
    order(bridge, "SLOW")
    now = time.monotonic()
    assert bridge._speed_limit(now)[0] > 3. and bridge._full_scale(now)[0] == 1.
    bridge._level_change = (*bridge._level_change[:2], now - LEVEL_CHANGE_S)
    assert bridge._speed_limit(now)[0] < 2.
