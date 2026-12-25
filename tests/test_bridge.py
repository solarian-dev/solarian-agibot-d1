"""The bridge over the fake transport, stepped by hand."""

import logging
import math
import re
import signal
import time

import numpy as np
import pytest

from solarian_agibot_d1 import bridge as bridge_module
from solarian_agibot_d1.bridge import D1Bridge
from solarian_agibot_d1.common.bridge import TwistStream
from solarian_agibot_d1.emulator import DogModel
from solarian_agibot_d1.protocol import Cmd
from solarian_agibot_d1.transport import FakeTransport

from helpers import wait_for


class LossyTransport(FakeTransport):
    """A fake whose link can stop: ``frozen`` keeps every report's arrival
    time, and ``drop`` loses every datagram to the robot (still recorded)."""

    frozen = False
    drop = False

    def latest(self, kind):
        if self.frozen:
            return super(FakeTransport, self).latest(kind)
        return super().latest(kind)

    def send_cmd(self, code):
        if self.drop:
            self.cmds.append(("lost", int(code)))
            return
        super().send_cmd(code)

    def send_motion(self, forward, lateral, yaw):
        if self.drop:
            self.motions.append(("lost", forward, lateral, yaw))
            return
        super().send_motion(forward, lateral, yaw)


def make(posture="stand_up", read_only=False, **dog):
    transport = LossyTransport(DogModel(posture=posture, **dog), read_only=read_only)
    return D1Bridge(transport), transport


def step(bridge, times=1):
    for _ in range(times):
        bridge.step(time.monotonic())


def run(bridge, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        step(bridge)
        time.sleep(0.01)


def take(bridge):
    step(bridge)
    assert bridge.resume() is True
    step(bridge)
    assert bridge.operator is None and bridge.can_command


def given_back(transport):
    return [c for c in transport.cmds if c == Cmd.REMOTE_CONTROL]


# ---- taking control ----------------------------------------------------------

def test_it_starts_under_the_remote_and_commands_nothing():
    bridge, transport = make()
    bridge.set_twist(0.3, 0.0, 0.0)
    step(bridge, 5)
    assert bridge.operator == "remote" and not bridge.can_command
    assert transport.cmds == [] and transport.motions == []


def test_resume_takes_control_and_the_twist_streams_as_the_joystick():
    bridge, transport = make()
    take(bridge)
    assert transport.cmds == [Cmd.SDK_CONTROL]
    bridge.set_twist(0.25, 0.0, 0.0)
    step(bridge)
    forward = 0.25 / bridge_module.LEVEL_TWIST["low"][0]
    assert transport.motions[-1] == pytest.approx((forward, 0.0, 0.0))
    # The joystick axis goes out negative, and the robot walks forward.
    assert transport.dog.received[-1]["joystick"][1] == pytest.approx(-forward)
    assert transport.dog.velocity[0] == pytest.approx(0.25)


def test_resume_refused_while_moving_read_only_on_low_battery_or_closing():
    bridge, transport = make()
    step(bridge)
    transport.dog.velocity = [0.3, 0.0, 0.0]
    transport.dog.motion_at = transport.dog.now + 100.0
    step(bridge)
    assert bridge.resume() is False

    for kwargs in ({"read_only": True}, {"battery": 15.0}):
        bridge, transport = make(**kwargs)
        step(bridge)
        assert bridge.resume() is False
        assert transport.cmds == []

    bridge, transport = make()
    step(bridge)
    bridge.close()
    assert bridge.resume() is False
    assert transport.cmds == []


def test_a_resume_that_cannot_be_sent_does_not_crash_the_caller():
    bridge, transport = make()
    step(bridge)

    def broken(code):
        raise OSError("network is down")

    transport.send_cmd = broken
    assert bridge.resume() is False
    assert bridge.taking_since is None


def test_a_take_the_robot_does_not_confirm_is_handed_back():
    bridge, transport = make()
    transport.dog._cmd = lambda code, role: None  # a robot that ignores the code
    step(bridge)
    assert bridge.resume() is True
    bridge.step(time.monotonic() + bridge_module.TAKE_TIMEOUT_S + 0.1)
    assert bridge.operator == "remote" and bridge.taking_since is None
    assert transport.cmds == [Cmd.SDK_CONTROL, Cmd.REMOTE_CONTROL]


def test_a_firmware_not_allowed_is_never_commanded(monkeypatch):
    monkeypatch.setattr(bridge_module, "ALLOWED_FIRMWARE", frozenset({"9.9.9"}))
    bridge, transport = make()
    step(bridge)
    assert bridge.firmware_ok is False
    assert bridge.resume() is False
    assert transport.cmds == []


def test_the_firmware_is_the_motion_controls_version_and_nothing_else():
    read = bridge_module.motion_control_version
    assert read({"type": "version", "version": {"mc": "0.5.1-xg", "nav": "0.6.5-r2"}}) == "0.5.1-xg"
    # Another module at an allowed number does not make the motion control allowed.
    assert read({"type": "version", "version": {"nav": "0.5.1-xg"}}) is None
    assert read({"type": "version", "mc": "0.5.1-xg"}) is None
    assert read({"type": "version", "version": {"mc": 51}}) is None


# ---- walking ---------------------------------------------------------------------

@pytest.mark.parametrize("level", ["low", "mid", "high"])
def test_the_dogs_level_is_the_limit_and_small_components_are_zero(level):
    bridge, transport = make()
    take(bridge)
    transport.dog.level = level
    step(bridge)
    bridge.set_twist(9.0, -9.0, 0.01)
    step(bridge)
    forward, lateral, yaw = transport.motions[-1]
    assert (forward, lateral, yaw) == pytest.approx((1., -1., 0.))


@pytest.mark.parametrize("level,axis", [("low", .6), ("mid", .3), ("high", .2), (None, .2), ("other", .2)])
def test_a_speed_means_the_same_at_every_level_and_is_never_exceeded_without_one(level, axis):
    bridge, transport = make()
    take(bridge)
    latest = transport.latest
    transport.latest = lambda kind: (({"level": level}, bridge.clock()) if level else None) if kind == "speed_set" else latest(kind)
    bridge.set_twist(.6, 0., 0.)
    step(bridge)
    assert transport.motions[-1] == pytest.approx((axis, 0., 0.))


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_twist_is_refused(bad):
    bridge, _ = make()
    with pytest.raises(ValueError):
        bridge.set_twist(bad, 0.0, 0.0)


def test_the_twist_stops_streaming_after_it_times_out():
    bridge, transport = make()
    bridge.twist = TwistStream(0.05, 0.1)
    take(bridge)
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge)
    time.sleep(0.07)
    step(bridge)
    assert transport.motions[-1] == (0.0, 0.0, 0.0)
    count = len(transport.motions)
    time.sleep(0.12)
    step(bridge, 3)
    assert len(transport.motions) == count


def test_postures_need_control_and_the_dog_still():
    bridge, transport = make(posture="stand_down")
    step(bridge)
    assert bridge.posture(Cmd.STAND_UP) == "remote"
    take(bridge)
    assert bridge.posture(Cmd.STAND_UP) is None
    assert transport.dog.posture == "stand_up"
    with pytest.raises(ValueError):
        bridge.posture(Cmd.SDK_CONTROL)
    bridge.close()
    assert bridge.posture(Cmd.SIT_DOWN) == "closing"
    assert transport.dog.posture == "stand_up"


def test_the_dog_walks_only_standing(caplog):
    bridge, transport = make(posture="stand_down")
    take(bridge)
    bridge.set_twist(0.3, 0.0, 0.2)
    with caplog.at_level(logging.WARNING):
        step(bridge, 3)
    assert not bridge.standing
    assert transport.motions and all(m == (0.0, 0.0, 0.0) for m in transport.motions)
    assert transport.dog.velocity[0] == pytest.approx(0.0)
    assert "not standing" in caplog.text
    assert bridge.posture(Cmd.STAND_UP) is None
    step(bridge)
    assert bridge.standing
    bridge.set_twist(0.3, 0.0, 0.0)
    step(bridge)
    assert transport.motions[-1][0] > 0


def test_lock_needs_the_dog_standing_and_the_locked_dog_does_not_walk(caplog):
    bridge, transport = make(posture="stand_down")
    take(bridge)
    assert bridge.posture(Cmd.LOCK) == "not standing"
    assert Cmd.LOCK not in transport.cmds
    assert bridge.posture(Cmd.STAND_UP) is None
    step(bridge)
    assert bridge.posture(Cmd.LOCK) is None
    assert transport.dog.posture == "lock"
    step(bridge)
    # Locked, the dog reports stay, not a mode it walks in.
    assert not bridge.standing
    bridge.set_twist(0.3, 0.0, 0.0)
    with caplog.at_level(logging.WARNING):
        step(bridge, 3)
    assert all(m == (0.0, 0.0, 0.0) for m in transport.motions[-3:])
    assert "not standing" in caplog.text
    # ASSUMPTION, not yet seen on the robot: 0x7A takes it out of lock.
    assert bridge.posture(Cmd.STAND_UP) is None
    step(bridge)
    bridge.set_twist(0.3, 0.0, 0.0)
    step(bridge)
    assert transport.motions[-1][0] > 0


def test_the_height_is_unknown_once_the_odometry_is_stale():
    bridge, transport = make()
    step(bridge)
    assert bridge.body_height == pytest.approx(bridge_module.STANDING_HEIGHT_M)
    transport.frozen = True
    bridge.step(time.monotonic() + bridge_module.ODOMETRY_MAX_AGE_S + 0.1)
    assert bridge.body_height is None


def test_odometry_is_the_robots_own_position_when_it_reports_one():
    bridge, transport = make()
    take(bridge)
    transport.dog.pose = [1.5, -0.5, 0.25]
    step(bridge)
    assert bridge.odometry == pytest.approx([1.5, -0.5, 0.25], abs=1e-6)


def test_odometry_integrates_the_robots_body_velocity_and_holds_without_it():
    bridge, transport = make()
    transport.dog.reports_position = False
    take(bridge)
    transport.dog.velocity = [0.5, 0.0, 0.0]
    transport.dog.motion_at = transport.dog.now + 100.0
    run(bridge, 0.3)
    assert 0.05 < bridge.odometry[0] < 0.25
    assert bridge.odometry[1] == pytest.approx(0.0, abs=1e-6)
    held = bridge.odometry.copy()
    transport.frozen = True
    bridge.set_twist(0.3, 0.0, 0.0)
    bridge.step(time.monotonic() + bridge_module.ODOMETRY_MAX_AGE_S + 0.1)
    assert np.array_equal(bridge.odometry, held)


# ---- yielding and giving control back ----------------------------------------

def test_a_person_taking_control_is_a_takeover_and_streams_zeros(caplog):
    bridge, transport = make()
    take(bridge)
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge)
    transport.dog.remote_app_takes_control()
    with caplog.at_level(logging.WARNING):
        step(bridge)
    assert bridge.operator == "remote" and not bridge.can_command
    assert "control 'remote'" in caplog.text
    assert transport.cmds[-1] == Cmd.REMOTE_CONTROL  # harmless: the remote has it already
    step(bridge, 3)
    assert not bridge.giving_back and not bridge.took_control
    assert transport.motions[-1] == (0.0, 0.0, 0.0)
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge, 3)
    assert all(m == (0.0, 0.0, 0.0) for m in transport.motions[-3:])


def test_a_low_battery_while_commanding_hands_the_robot_back():
    bridge, transport = make()
    take(bridge)
    transport.dog.battery = 10.0
    step(bridge)
    assert bridge.operator == "battery"
    assert given_back(transport)
    step(bridge)
    assert transport.dog.right == 1


@pytest.mark.parametrize("power", [3.0, None])
def test_without_a_battery_floor_the_operator_decides(power, caplog):
    bridge, transport = make()
    bridge.battery_floor = 0.0
    reported = transport.dog.state_messages
    transport.dog.state_messages = lambda: [
        {**m, "power": power} if m["type"] == "dog_state" else m for m in reported()]
    take(bridge)
    step(bridge, 3)
    assert bridge.can_command and bridge.operator is None
    assert not given_back(transport) and "battery" not in caplog.text


def test_an_implausible_battery_reading_is_ignored():
    assert bridge_module.battery_percent({"power": 56}) == 56.0
    assert bridge_module.battery_percent({"power": 3700}) is None
    assert bridge_module.battery_percent({"power": -1}) is None
    assert bridge_module.battery_percent(None) is None


def test_walking_faster_than_its_level_is_a_takeover():
    bridge, transport = make()
    take(bridge)
    transport.dog.velocity = [2.0, 0.0, 0.0]  # a faster speed level than assumed
    transport.dog.motion_at = transport.dog.now + 100.0
    step(bridge)
    assert bridge.operator == "overspeed"
    assert transport.motions[-1] == (0.0, 0.0, 0.0) and given_back(transport)


def test_a_project_can_brake_on_overspeed_and_keep_control():
    bridge, transport = make()
    bridge.overspeed_hands_back = False
    take(bridge)

    def walk():
        for _ in range(20):
            bridge.set_twist(0.2, 0.0, 0.0)
            step(bridge)
            time.sleep(0.005)

    walk()
    assert any(transport.motions[-1])
    transport.dog.velocity = [2.0, 0.0, 0.0]
    transport.dog.motion_at = transport.dog.now + 100.0
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge)
    assert transport.motions[-1] == (0.0, 0.0, 0.0)
    assert bridge.operator is None and transport.cmds == [Cmd.SDK_CONTROL]
    transport.dog.velocity = [0.2, 0.0, 0.0]
    walk()
    assert any(transport.motions[-1]), "it goes on by itself"


def test_a_gap_in_the_state_streams_zeros_but_keeps_control():
    bridge, transport = make()
    take(bridge)
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge)
    transport.frozen = True
    later = time.monotonic() + bridge_module.STATE_MAX_AGE_S + 0.1
    bridge.step(later)
    bridge.step(later + 0.02)
    assert bridge.operator == "gap" and not bridge.can_command
    assert transport.motions[-2:] == [(0.0, 0.0, 0.0)] * 2
    assert transport.cmds == [Cmd.SDK_CONTROL]
    transport.frozen = False
    for _ in range(3):
        bridge.set_twist(0.2, 0.0, 0.0)
        step(bridge)
    assert not bridge.can_command and bridge.posture(Cmd.SIT_DOWN) == "gap"
    assert bridge.resume()
    step(bridge)
    assert bridge.can_command and transport.cmds == [Cmd.SDK_CONTROL]
    assert transport.motions[-1] == (0.0, 0.0, 0.0)


def test_control_is_given_back_again_until_the_robot_confirms():
    bridge, transport = make()
    take(bridge)
    transport.frozen = transport.drop = True
    start = time.monotonic()
    bridge.step(start + bridge_module.STATE_LOST_S + 0.1)
    assert bridge.operator == "link" and bridge.giving_back
    assert transport.cmds[-1] == ("lost", Cmd.REMOTE_CONTROL)
    assert transport.dog.right == 3
    # The link comes back; the robot still gives the SDK control.
    transport.frozen = transport.drop = False
    run(bridge, 3 * bridge_module.GIVE_BACK_EVERY_S)
    assert transport.dog.right == 1
    run(bridge, 0.1)
    assert not bridge.giving_back and not bridge.took_control
    sent = len(given_back(transport))
    run(bridge, 2 * bridge_module.GIVE_BACK_EVERY_S)
    assert len(given_back(transport)) == sent


def test_a_project_can_wait_longer_for_a_lost_link_and_zeros_go_out_meanwhile():
    bridge, transport = make()
    bridge.state_lost_s = 30.0
    take(bridge)
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge)
    assert any(transport.motions[-1])
    transport.frozen = True
    start = time.monotonic()
    for after in (0.6, 3.1, 10.0, 29.0):
        bridge._stepped_at = start + after - 0.02
        sent = len(transport.motions)
        bridge.step(start + after)
        assert bridge.operator == "gap" and not bridge.giving_back and not bridge.can_command
        assert transport.motions[sent:] == [(0.0, 0.0, 0.0)]
    bridge.step(start + 30.1)
    assert bridge.operator == "link" and bridge.giving_back and given_back(transport)


def test_a_joystick_that_cannot_be_sent_is_a_gap_and_hands_back_only_if_it_lasts():
    bridge, transport = make()
    take(bridge)
    send = transport.send_motion

    def fails(*args):
        raise OSError("network is unreachable")

    transport.send_motion = fails
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge)
    assert bridge.operator == "gap" and not bridge.can_command and not bridge.giving_back
    transport.send_motion = send
    step(bridge)
    assert transport.motions[-1] == (0.0, 0.0, 0.0) and bridge._unsent_since is None
    assert bridge.resume()
    step(bridge)
    assert bridge.can_command
    # Telemetry goes on arriving, and still nothing goes out.
    transport.send_motion = fails
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge)
    bridge._unsent_since -= bridge_module.STATE_LOST_S + 0.1
    step(bridge)
    assert bridge.operator == "link" and bridge.giving_back


def test_an_old_feedback_does_not_end_the_give_back():
    bridge, transport = make()
    transport.dog._cmd = lambda code, role: None
    step(bridge)
    bridge.resume()
    transport.frozen = True
    bridge.step(time.monotonic() + bridge_module.TAKE_TIMEOUT_S + 0.1)
    assert bridge.giving_back
    # The last feedback, from before the 0xAA, still says remote: not enough.
    bridge.step(time.monotonic() + bridge_module.TAKE_TIMEOUT_S + 0.2)
    assert bridge.giving_back
    # The robot had taken the 0xB3 late; it answers again and obeys now.
    del transport.dog._cmd
    transport.dog.right = 3
    transport.frozen = False
    run(bridge, 3 * bridge_module.GIVE_BACK_EVERY_S)
    assert transport.dog.right == 1 and not bridge.giving_back


# ---- closing ---------------------------------------------------------------------

def found_under_sdk(read_only=False):
    from solarian_agibot_d1.emulator import RIGHT_SDK

    bridge, transport = make(read_only=read_only)
    transport.dog.right = RIGHT_SDK
    return bridge, transport


def test_a_dog_found_under_an_sdk_this_bridge_did_not_take_is_handed_back(caplog):
    bridge, transport = found_under_sdk()
    bridge.set_twist(0.3, 0.0, 0.0)
    with caplog.at_level(logging.WARNING):
        run(bridge, 0.6)
    assert "did not take" in caplog.text
    assert transport.dog.right != 3 and not bridge.sdk_has_control
    assert given_back(transport) and Cmd.SDK_CONTROL not in transport.cmds
    # Only zeros went out with the hand-back, never the twist.
    assert transport.motions and all(m == (0.0, 0.0, 0.0) for m in transport.motions)
    # Then t works as from the remote: the dog must stand still.
    step(bridge, 3)
    assert not bridge.giving_back and bridge.operator == "remote"
    take(bridge)


def test_read_only_only_says_how_to_hand_back_a_dog_found_under_an_sdk(caplog):
    bridge, transport = found_under_sdk(read_only=True)
    with caplog.at_level(logging.WARNING):
        step(bridge, 5)
    assert "--give-back" in caplog.text
    assert transport.cmds == [] and transport.motions == []
    assert transport.dog.right == 3


def test_close_retries_handing_back_a_dog_found_under_an_sdk():
    bridge, transport = found_under_sdk()
    transport.drop = True
    step(bridge)
    transport.drop = False
    bridge.close()
    assert transport.dog.right != 3


def test_a_dog_found_under_an_sdk_waits_for_an_allowed_firmware(monkeypatch, caplog):
    monkeypatch.setattr(bridge_module, "ALLOWED_FIRMWARE", frozenset({"9.9.9"}))
    bridge, transport = found_under_sdk()
    with caplog.at_level(logging.WARNING):
        step(bridge, 3)
    assert transport.cmds == [] and transport.motions == []
    assert "L2+R2+A" in caplog.text
    monkeypatch.setattr(bridge_module, "ALLOWED_FIRMWARE", frozenset({"0.5.1-xg"}))
    run(bridge, 0.3)
    assert given_back(transport) and transport.dog.right != 3


def test_another_sdk_client_taking_the_dog_later_is_not_fought(caplog):
    from solarian_agibot_d1.emulator import RIGHT_SDK

    bridge, transport = make()
    step(bridge, 3)
    transport.dog.right = RIGHT_SDK
    with caplog.at_level(logging.WARNING):
        run(bridge, 0.3)
    assert transport.cmds == [] and transport.dog.right == RIGHT_SDK
    assert "another SDK client" in caplog.text


def test_a_take_whose_send_fails_is_handed_back_in_case_it_arrived():
    bridge, transport = make()
    step(bridge)
    sent = transport.send_cmd

    def deliver_then_fail(code):
        sent(code)
        raise OSError("sendto failed after queueing")

    transport.send_cmd = deliver_then_fail
    assert bridge.resume() is False
    transport.send_cmd = sent
    run(bridge, 0.3)
    assert given_back(transport) and transport.dog.right != 3


def test_a_hand_back_the_robot_never_confirms_is_reported(monkeypatch, caplog):
    monkeypatch.setattr(bridge_module, "CLOSE_CONFIRM_S", 0.1)
    bridge, transport = found_under_sdk()
    sent = transport.send_cmd
    transport.send_cmd = lambda code: None if code == Cmd.REMOTE_CONTROL else sent(code)
    with caplog.at_level(logging.WARNING):
        run(bridge, 0.4)
    assert bridge.giving_back and "has not confirmed" in caplog.text


def test_close_hands_control_back_only_if_it_was_taken():
    bridge, transport = make()
    step(bridge)
    bridge.close()
    assert transport.cmds == [] and transport.motions == []

    bridge, transport = make()
    take(bridge)
    bridge.close()
    assert transport.motions[-1] == (0.0, 0.0, 0.0)
    assert 1 <= len(given_back(transport)) <= bridge_module.CLOSE_CONFIRM_S / bridge_module.GIVE_BACK_EVERY_S + 1
    assert transport.dog.right == 1
    assert not bridge.took_control


def test_close_says_so_when_the_robot_does_not_confirm(monkeypatch, caplog):
    monkeypatch.setattr(bridge_module, "CLOSE_CONFIRM_S", 0.2)
    bridge, transport = make()
    take(bridge)
    transport.drop = True
    with caplog.at_level(logging.ERROR):
        bridge.close()
    assert "L2+R2+A" in caplog.text
    assert bridge.took_control


def test_a_failed_zero_joystick_does_not_stop_the_hand_back():
    bridge, transport = make()
    take(bridge)

    def broken(*args):
        raise OSError("no buffer space")

    transport.send_motion = broken
    bridge.close()
    assert transport.dog.right == 1


def test_the_read_only_bridge_never_sends():
    bridge, transport = make(read_only=True)
    step(bridge)
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge, 3)
    assert bridge.resume() is False
    bridge.close()
    assert transport.cmds == [] and transport.motions == []
    assert np.all(np.isfinite(bridge.odometry))


def test_close_returns_even_when_every_send_fails(monkeypatch, caplog):
    monkeypatch.setattr(bridge_module, "CLOSE_CONFIRM_S", 0.3)
    bridge, transport = make()
    take(bridge)

    def unreachable(*args):
        raise OSError(65, "No route to host")

    transport.send_cmd = transport.send_motion = unreachable
    started = time.monotonic()
    with caplog.at_level(logging.ERROR):
        bridge.close()
    assert time.monotonic() - started < 1.0
    assert "L2+R2+A" in caplog.text


# ---- what the session's analysis reads in the log ---------------------------
FEEDBACK_LINE = re.compile(r"^D1: feedback function='(?P<function>[^']*)' control_mode='(?P<mode>[^']*)'$")


def test_the_feedback_is_logged_once_per_change(caplog):
    bridge, transport = make(posture="stand_down")
    with caplog.at_level(logging.INFO, logger="solarian_agibot_d1.bridge"):
        step(bridge, 5)
        take(bridge)
        step(bridge, 5)
        assert bridge.posture(Cmd.STAND_UP) is None
        step(bridge, 5)
    seen = [m.groupdict() for r in caplog.records if (m := FEEDBACK_LINE.match(r.getMessage()))]
    assert seen == [
        {"function": "remote", "mode": "init"},
        {"function": "sdk", "mode": "init"},
        {"function": "sdk", "mode": "rl"},
    ]


def test_a_missing_feedback_field_is_logged_as_none(caplog):
    bridge, transport = make()
    transport.dog.feedback = lambda: {"type": "feedback", "function": "remote"}
    with caplog.at_level(logging.INFO, logger="solarian_agibot_d1.bridge"):
        step(bridge, 2)
    assert "D1: feedback function='remote' control_mode='none'" in caplog.messages


def walking(bridge, seconds):
    """Re-sends the twist for ``seconds``, as a skill does, while the bridge's own thread runs."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        bridge.set_twist(0.2, 0.0, 0.0)
        time.sleep(0.05)


def open_and_take(bridge):
    bridge.open()
    wait_for(lambda: bridge.link_ok and bridge.stationary and bridge.firmware_ok)
    assert bridge.resume()
    wait_for(lambda: bridge.can_command)


def test_a_joystick_that_cannot_be_sent_is_warned_about_and_the_cycle_goes_on(caplog):
    bridge, transport = make()
    open_and_take(bridge)
    sent = transport.send_motion

    def unreachable(*args):
        raise OSError(65, "No route to host")

    with caplog.at_level(logging.WARNING):
        walking(bridge, 0.2)
        transport.send_motion = unreachable
        stepped = bridge._stepped_at
        walking(bridge, 0.3)
        assert bridge._stepped_at > stepped + 0.2
        transport.send_motion = sent
        walking(bridge, 0.1)
        bridge.close()
    failed = [m for m in caplog.messages if m.startswith("D1: could not send the joystick (")]
    assert len(failed) == 1 and "the Wi-Fi may be down" in failed[0]
    assert "cycle failed" not in caplog.text
    assert not [r for r in caplog.records if r.exc_info]
    assert transport.motions[-1] == (0.0, 0.0, 0.0) and transport.dog.right == 1


def test_the_timing_line_counts_the_joysticks_sent_while_walking(caplog):
    bridge, transport = make()
    assert bridge.report_every_s == 10.0 and bridge.gap_warn_s == pytest.approx(0.15)
    bridge.report_every_s = 1.0
    with caplog.at_level(logging.INFO, logger="solarian_agibot_d1.common.bridge"):
        open_and_take(bridge)
        end = time.monotonic() + 2.5
        while time.monotonic() < end and not any(" timing " in m for m in caplog.messages):
            walking(bridge, 0.1)
        bridge.close()
    line = next(m for m in caplog.messages if " timing " in m)
    match = re.match(r"^d1-bridge timing .* sends=(?P<sends>\d+) send_gap_ms_max=(?P<gap>[\d.]+)$", line)
    assert match, line
    assert int(match["sends"]) > 20
    assert 0.0 < float(match["gap"]) < 150.0


def test_one_process_opens_one_of_the_dogs_transports(tmp_path):
    # udp and udp_read_only both bind local port 8080: a second one in the same
    # process is named for what it is, not for another D1 client holding the port.
    from solarian_agibot_d1.bridge import REGISTRY
    from solarian_agibot_d1.common.bridge import BridgeRegistry

    assert REGISTRY.exclusive_transports == {"udp", "udp_read_only"} == REGISTRY.locked_transports

    class Bridge:
        def __init__(self, name):
            pass

        def open(self):
            pass

        def close(self):
            pass

    registry = BridgeRegistry(
        "D1", Bridge, str(tmp_path / "lock"),
        locked_transports=REGISTRY.locked_transports, exclusive_transports=REGISTRY.exclusive_transports,
    )
    registry.attach("udp_read_only")
    registry.attach("fake")
    with pytest.raises(RuntimeError, match="over 'udp_read_only', so not also over 'udp'.*d1_transport"):
        registry.attach("udp")
    registry.detach("fake")
    registry.detach("udp_read_only")

@pytest.mark.parametrize("kind", ["dog_state", "feedback", "odom_info"])
def test_one_missing_stream_disarms_even_if_others_keep_arriving(kind):
    bridge, transport = make()
    take(bridge)
    latest = transport.latest
    transport.latest = lambda name: None if name == kind else latest(name)
    step(bridge)
    assert not bridge.can_command and not bridge.resume()
    bridge.step(time.monotonic() + bridge_module.STATE_LOST_S + 0.1)
    assert bridge.giving_back and given_back(transport)
    transport.latest = latest
    step(bridge)
    assert not bridge.giving_back and not bridge.can_command
    assert bridge.resume()
    step(bridge)
    assert bridge.can_command


def test_unknown_function_neither_grants_control_nor_confirms_a_return():
    bridge, transport = make()
    feedback = transport.dog.feedback
    transport.dog.feedback = lambda: dict(feedback(), function="unrecognized")
    step(bridge)
    assert not bridge.resume() and not bridge.seen_remote
    transport.dog.feedback = feedback
    take(bridge)
    transport.dog.feedback = lambda: dict(feedback(), function="unrecognized")
    step(bridge, 3)
    assert not bridge.can_command and bridge.giving_back and bridge.took_control
    assert not bridge.resume()
    transport.dog.feedback = feedback
    step(bridge)
    assert not bridge.giving_back and not bridge.took_control


def test_a_stalled_cycle_does_not_renew_an_expired_twist():
    bridge, transport = make()
    take(bridge)
    bridge.set_twist(0.3, 0.0, 0.0)
    bridge.step(time.monotonic() + bridge_module.TWIST_TIMEOUT_S + 0.01)
    assert not any(any(v) for v in transport.motions)


def test_controller_loss_during_take_cancels_the_request():
    bridge, transport = make()
    step(bridge)
    assert bridge.resume()
    bridge.link_lost("controller link lost")
    step(bridge, 3)
    assert transport.cmds == [Cmd.SDK_CONTROL, Cmd.REMOTE_CONTROL]
    assert not bridge.can_command and not bridge.took_control


def test_first_fresh_packets_after_a_stall_do_not_restart_walking():
    bridge, transport = make()
    take(bridge)
    bridge._stepped_at -= bridge_module.STATE_MAX_AGE_S + 0.1
    bridge.set_twist(0.2, 0.0, 0.0)
    step(bridge)
    assert bridge.link_ok and bridge.operator == "gap" and not bridge.can_command
    assert transport.motions[-1] == (0.0, 0.0, 0.0)
    bridge._stepped_at -= bridge_module.STATE_LOST_S + 0.1
    step(bridge)
    assert bridge.giving_back and given_back(transport)


def test_a_twist_sent_lying_never_resumes_on_external_stand():
    bridge, transport = make(posture="stand_down")
    take(bridge)
    bridge.set_twist(.25, 0., 0.)
    step(bridge)
    transport.dog.posture = "stand_up"
    step(bridge, 3)
    assert bridge.standing and transport.motions and not np.any(transport.motions)
    bridge.set_twist(.25, 0., 0.)
    step(bridge)
    assert transport.motions[-1][0] > 0
    transport.dog.posture = "stand_down"
    step(bridge)
    transport.dog.posture = "stand_up"
    step(bridge)
    assert not np.any(transport.motions[-2:])


def test_disarmed_is_not_confirmation_even_after_a_dropped_return():
    bridge, transport = make()
    take(bridge)
    assert bridge.authority()[0] == "solarian"
    transport.drop = True
    transport.dog.battery = 10.
    step(bridge, 2)
    assert bridge.operator == "battery" and bridge.sdk_has_control
    assert bridge.authority()[0] == "returning"
    transport.drop = False
    run(bridge, .32)
    assert bridge.authority()[0] == "remote" and not bridge.giving_back
    bridge.clock = lambda: time.monotonic() + 1.
    assert bridge.authority()[0] == "unknown"


@pytest.mark.parametrize("pending", [True, False])
def test_manual_return_is_idempotent_and_keeps_feedback_running(pending):
    bridge, transport = make()
    step(bridge)
    assert bridge.resume()
    if not pending:
        step(bridge)
        bridge.set_twist(.25, 0., 0.)
        step(bridge)
    else:
        assert bridge.authority()[0] == "taking"
    transport.drop = True
    bridge.hand_over()
    step(bridge)
    assert bridge.giving_back and not bridge.can_command
    started = bridge.giving_back_since
    bridge.hand_over()
    assert bridge.giving_back_since == started
    assert not bridge.resume()
    transport.drop = False
    run(bridge, .35)
    assert bridge.authority()[0] == "remote" and bridge.link_ok
    assert not bridge.can_command and transport.dog.right == 1
    assert transport.motions[-1] == (0., 0., 0.)
    assert bridge.resume()
    step(bridge)
    assert bridge.can_command and transport.dog.velocity == [0., 0., 0.]


def test_hand_over_never_sends_on_read_only_or_unowned_bridge():
    for passive in (True, False):
        bridge, transport = make(read_only=passive)
        step(bridge)
        bridge.hand_over()
        step(bridge)
        assert not transport.cmds and not transport.motions


# ---- what a real link and a real dog can do wrong ----------------------------

def walking_on(first_zeros_lost=1):
    """A dog walking at 0.3 m/s that never stops by itself, and loses its next zero joysticks."""
    bridge, transport = make()
    transport.dog.motion_timeout_s = math.inf
    take(bridge)
    bridge.set_twist(0.3, 0.0, 0.0)
    step(bridge)
    assert transport.dog.velocity[0] == pytest.approx(0.3)
    send, lost = transport.send_motion, [first_zeros_lost]

    def lossy(*axes):
        if not any(axes) and lost[0]:
            lost[0] -= 1
            return
        send(*axes)

    transport.send_motion = lossy
    return bridge, transport


@pytest.mark.parametrize("end", ["hand_over", "link_lost", "close"])
def test_a_lost_zero_joystick_does_not_leave_the_dog_walking_after_the_hand_back(end):
    bridge, transport = walking_on()
    if end == "close":
        bridge.close()
    else:
        bridge.hand_over() if end == "hand_over" else bridge.link_lost("test")
        run(bridge, 0.4)
    assert transport.dog.right == 1 and transport.dog.velocity == [0.0, 0.0, 0.0]


def test_a_dog_that_never_walked_is_handed_back_at_once():
    bridge, transport = make()
    take(bridge)
    bridge.hand_over()
    step(bridge)
    assert len(given_back(transport)) == 1


def test_a_person_who_took_a_walking_dog_gets_no_stream_of_zeros():
    bridge, transport = walking_on(first_zeros_lost=0)
    transport.dog.right = 1
    step(bridge)
    assert bridge.operator == "remote" and len(given_back(transport)) == 1


def test_a_cycle_that_fails_does_not_hide_the_time_it_was_blind():
    bridge, transport = make()
    take(bridge)
    now, latest = time.monotonic(), transport.latest
    bridge.step(now)

    def broken(kind):
        raise RuntimeError("broken report")

    transport.latest = broken
    for cycle in range(1, 40):
        with pytest.raises(RuntimeError):
            bridge.step(now + 0.02 * cycle)
    assert not bridge.can_command
    transport.latest = latest
    bridge.clock = lambda: now + 0.8
    bridge.step(now + 0.8)
    assert bridge.operator is not None and not bridge.can_command


@pytest.mark.parametrize("power", [None, "15", -1, 150, 10**400])
def test_an_unknown_battery_refuses_control_and_warns_once_armed(power, caplog):
    bridge, transport = make()
    reported = transport.dog.state_messages

    def messages():
        found = reported()
        for message in found:
            if message["type"] == "dog_state":
                message["power"] = power
        return found

    transport.dog.state_messages = messages
    step(bridge)
    assert bridge.resume() is False and "battery level is unknown" in caplog.text
    transport.dog.state_messages = reported
    take(bridge)
    transport.dog.state_messages = messages
    step(bridge)
    assert bridge.can_command and "no usable battery level" in caplog.text


def test_a_posture_the_dog_never_took_is_warned_about(monkeypatch, caplog):
    monkeypatch.setattr(bridge_module, "POSTURE_CONFIRM_S", 0.05)
    bridge, transport = make()
    take(bridge)
    transport.drop = True
    assert bridge.posture(Cmd.SIT_DOWN) is None
    run(bridge, 0.15)
    assert "did not confirm the posture" in caplog.text and bridge.walk_since is None


def test_a_hangup_ends_as_sigterm_does_and_is_restored():
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
    bridge, transport = make()
    bridge.open()
    try:
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGHUP)
        got, previous = [], signal.signal(signal.SIGTERM, lambda number, frame: got.append(number))
        try:
            signal.raise_signal(signal.SIGHUP)
        finally:
            signal.signal(signal.SIGTERM, previous)
        assert got == [signal.SIGTERM]
    finally:
        bridge.close()
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL


@pytest.mark.parametrize("read_only", [False, True])
def test_a_hangup_someone_ignores_or_a_read_only_bridge_is_left_alone(read_only):
    kept = signal.SIG_DFL if read_only else signal.SIG_IGN
    previous = signal.signal(signal.SIGHUP, kept)
    bridge, _ = make(read_only=read_only)
    try:
        bridge.open()
        assert signal.getsignal(signal.SIGHUP) is kept
    finally:
        bridge.close()
        signal.signal(signal.SIGHUP, previous)
