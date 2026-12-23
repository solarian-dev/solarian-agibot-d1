import json
import math

import pytest

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.protocol import Cmd, ProtocolError


def test_the_three_messages_the_client_builds():
    assert protocol.heartbeat() == {"type": "heartbeat", "role": "sdk"}
    assert protocol.cmd(Cmd.SDK_CONTROL) == {"type": "cmd", "role": "sdk", "cmd": 0xB3}
    message = protocol.remote(0.5, 0.25, -0.1)
    assert message["type"] == "remote" and message["role"] == "sdk"
    assert message["button"] == [0.0] * 14


def test_the_joystick_is_lateral_forward_yaw_pitch_with_the_sign_inverted():
    axes = protocol.remote(forward=0.5, lateral=0.25, yaw=-0.1)["joystick"]
    assert axes == [-0.25, -0.5, 0.1, 0.0]
    assert protocol.remote(0.0, 0.0, 0.0)["joystick"] == [0.0, 0.0, 0.0, 0.0]
    assert all(math.copysign(1.0, v) > 0 for v in protocol.remote(0.0, 0.0, 0.0)["joystick"])


@pytest.mark.parametrize("code", [0x5A, 0x01, 0x04, 0x0C, 0xAB, 0xAE, 0xAF, 0xB0, 0xB4, 0xB5, 0xC1, 0xC2, 0xC5, 0xC6, 0x06, 0])
def test_codes_off_the_allow_list_are_refused(code):
    with pytest.raises(ProtocolError):
        protocol.cmd(code)
    with pytest.raises(ProtocolError):
        protocol.encode({"type": "cmd", "role": "sdk", "cmd": code})


def test_the_allow_list_is_exactly_postures_modes_and_control():
    assert protocol.ALLOWED_CMDS == {0x6A, 0x7A, 0x8A, 0x9A, 0x9B, 0xAA, 0xB3}


@pytest.mark.parametrize("bad", [True, 0xB3 + 0.0, "179", None])
def test_a_code_is_an_int(bad):
    with pytest.raises(ProtocolError):
        protocol.cmd(bad)


DANGEROUS = [
    "recovery", "process_control", "zero_calibration", "pose_calibration", "speed_set_level",
    "speed_set_value", "debug_speed", "uwb_start", "save_motor_log", "wifi_hotspot_rename",
    "dev_rename", "target_id",
]


@pytest.mark.parametrize("kind", DANGEROUS)
def test_no_other_message_type_can_be_encoded(kind):
    with pytest.raises(ProtocolError):
        protocol.encode({"type": kind, "role": "sdk"})


def test_extra_or_missing_keys_wrong_role_and_non_objects_are_refused():
    for message in (
        {"type": "heartbeat", "role": "sdk", "name": "x"},
        {"type": "heartbeat"},
        {"type": "heartbeat", "role": "remote"},
        {"type": "cmd", "role": "sdk", "cmd": 0xB3, "value": 1},
        ["heartbeat"],
        "heartbeat",
    ):
        with pytest.raises(ProtocolError):
            protocol.encode(message)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 1.01, -2.0])
def test_joystick_axes_are_finite_and_within_one(value):
    with pytest.raises(ProtocolError):
        protocol.remote(value, 0.0, 0.0)
    with pytest.raises(ProtocolError):
        protocol.encode({"type": "remote", "role": "sdk", "joystick": [value, 0.0, 0.0, 0.0], "button": [0.0] * 14})


def test_buttons_are_fourteen_zeros_and_pitch_stays_zero():
    axes = [0.0] * 4
    for buttons in ([0.0] * 12, [0.0] * 15, [0.0] * 8 + [1.0] + [0.0] * 5, [0.0] * 13 + [1.0]):
        with pytest.raises(ProtocolError):
            protocol.encode({"type": "remote", "role": "sdk", "joystick": axes, "button": buttons})
    with pytest.raises(ProtocolError):
        protocol.encode({"type": "remote", "role": "sdk", "joystick": [0.0, 0.0, 0.0, 0.5], "button": [0.0] * 14})


def test_encode_is_compact_json():
    datagram = protocol.encode(protocol.cmd(Cmd.REMOTE_CONTROL))
    assert json.loads(datagram) == {"type": "cmd", "role": "sdk", "cmd": 170}


def test_decode_keeps_objects_with_a_text_type():
    assert protocol.decode(b'{"type":"feedback","function":"sdk","extra":1}')["extra"] == 1
    for datagram in (b"", b"not json", b"[1,2]", b'{"function":"sdk"}', b'{"type":3}', b"\xff\xfe"):
        assert protocol.decode(datagram) is None


@pytest.mark.parametrize(("function", "sdk"), [("sdk", True), ("SDK", True), (3, True), (3.0, True), ("3", True),
                                               ("remote", False), (1, False), (None, False), (True, False), ("", False)])
def test_feedback_function_as_text_or_number(function, sdk):
    assert protocol.sdk_has_control({"type": "feedback", "function": function}) is sdk


def test_state_numbers_reject_what_is_not_finite():
    assert protocol.number(56) == 56.0
    assert protocol.number(math.nan) is None
    assert protocol.number("56") is None
    assert protocol.number(True) is None
    assert protocol.vector([1, 2, 3], 3) == [1.0, 2.0, 3.0]
    assert protocol.vector([1, math.inf, 3], 3) is None
    assert protocol.vector([1, 2], 3) is None
    assert protocol.vector("abc", 3) is None


def test_forbidden_ports_exclude_the_robot_port():
    assert protocol.ROBOT_PORT not in protocol.FORBIDDEN_PORTS
    assert {9081, 9090, 43999} <= protocol.FORBIDDEN_PORTS


def test_what_json_allows_and_python_does_not_is_no_message_and_no_number():
    assert protocol.decode(b"[" * 200_000) is None
    assert protocol.number(10**400) is None and protocol.vector([1, 10**400], 2) is None
