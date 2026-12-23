"""The bridge reads the state the real D1 sent (serial, MACs, SSID and name replaced)."""

import json
import time
from pathlib import Path

import pytest

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.bridge import ALLOWED_FIRMWARE, D1Bridge, battery_percent, motion_control_version
from solarian_agibot_d1.transport import D1Transport

STATE = json.loads((Path(__file__).parent / "fixtures" / "d1_state_3a.json").read_text())


class Replay(D1Transport):
    """The captured messages, always fresh; commands nothing."""

    read_only = True

    def __init__(self):
        super().__init__()
        self.sent = []

    def open(self):
        pass

    def close(self):
        pass

    def latest(self, kind):
        return (STATE[kind], time.monotonic()) if kind in STATE else None

    def send_cmd(self, code):
        self.sent.append(code)

    def send_motion(self, forward, lateral, yaw):
        self.sent.append((forward, lateral, yaw))


def test_every_captured_message_is_a_state_message_the_client_decodes():
    for kind, message in STATE.items():
        assert protocol.decode(json.dumps(message).encode()) == message, kind


def test_the_real_dog_runs_an_allowed_motion_control_and_its_remote_has_it():
    assert motion_control_version(STATE["version"]) in ALLOWED_FIRMWARE
    assert STATE["feedback"]["function"] == "remote"
    assert protocol.sdk_has_control(STATE["feedback"]) is False
    assert battery_percent(STATE["dog_state"]) == STATE["dog_state"]["power"] == STATE["dev_info"]["battery"]["power"]


def test_the_bridge_over_the_real_state_sees_the_firmware_battery_pose_and_the_remote():
    bridge = D1Bridge(Replay())
    for _ in range(3):
        bridge.step(time.monotonic())

    assert bridge.firmware_ok is True
    assert bridge.link_ok is True
    assert bridge.sdk_has_control is False and bridge.can_command is False
    assert bridge.battery == STATE["dog_state"]["power"]
    assert bridge.stationary is True
    assert bridge.odometry[:2] == pytest.approx(STATE["odom_info"]["position"][:2])
    assert bridge.odometry[2] == pytest.approx(STATE["imu_info"]["rpy"][2])
    assert bridge.transport.sent == []


def test_the_capture_holds_nothing_that_identifies_the_dog():
    state = STATE["dog_state"]
    assert state["sn"].startswith("FAKE") and state["ssid"] == "FAKE-SSID" and state["dev_name"] == "D1-FAKE"
    assert set(state["mac"]) <= {"0", ":"} and set(state["bluetooth_mac"]) <= {"0", ":"}
