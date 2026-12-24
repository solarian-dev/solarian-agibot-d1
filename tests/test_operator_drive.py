"""Driving inside the operator's modes: the body leans in Stay, and each speed level has its own limit."""

import time

import numpy as np
import pytest

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.bridge import MAX_AXIS, D1Bridge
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
    assert yaw == pitch == pytest.approx(MAX_AXIS)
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
    step(bridge, 1., (0., 0., .4))
    assert transport.dog.velocity[2] == pytest.approx(1.2, abs=.05)
    assert transport.motions[-1][2] > 0, "turning at the level that was asked for is no fault"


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
