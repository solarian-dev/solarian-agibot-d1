"""The control probe hands control over and back, sends nothing else, and always gives it back."""

import json
import os
import signal
import socket
import threading
import time
from itertools import groupby

import pytest

from solarian_agibot_d1 import control_probe
from solarian_agibot_d1.emulator import FAKE_SN, DogModel, RIGHT_SDK, UdpDog
from solarian_agibot_d1.protocol import Cmd
from solarian_agibot_d1.udp_probe import Recorder

B3, AA = int(Cmd.SDK_CONTROL), int(Cmd.REMOTE_CONTROL)
REMOTE = DogModel().right


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    for name, value in {
        "HOLD_S": 0.2, "CMD_WAIT_S": 1.5, "RESEND_S": 0.3, "STALE_S": 0.6,
        "HAND_BACK_DEADLINE_S": 2.0, "HAND_BACK_HOLD_S": 0.1, "HAND_BACK_LINGER_S": 0.2,
    }.items():
        monkeypatch.setattr(control_probe, name, value)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_probe(dog, operator_wait_s=3.0, during=None, say=None, give_back_only=False):
    lines = []
    if during is not None:
        threading.Thread(target=during, args=(dog, lines), daemon=True).start()
    outcome = control_probe.probe(
        "127.0.0.1", say or lines.append, operator_wait_s=operator_wait_s, warm_up_s=0.5,
        give_back_only=give_back_only, port=dog.port, bind=("127.0.0.1", free_port()),
    )
    time.sleep(0.05)
    with dog.lock:
        received = list(dog.dog.received)
    return outcome, received, lines


def cmds(received):
    return [m["cmd"] for m in received if m["type"] == "cmd"]


def runs(codes):
    """The codes with repeats merged: a resend of an idempotent code is the same request."""
    return [code for code, _ in groupby(codes)]


def when_said(lines, prefix, seconds=8.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if any(line.startswith(prefix) for line in lines):
            return True
        time.sleep(0.01)
    return False


def press_l2_r2_a_when_asked(dog, lines):
    if when_said(lines, "OPERATOR"):
        time.sleep(0.6)  # a person takes a moment
        with dog.lock:
            dog.dog.remote_app_takes_control()


def test_the_whole_handoff_and_nothing_but_heartbeats_and_the_two_codes():
    with UdpDog() as dog:
        outcome, received, lines = run_probe(dog, during=press_l2_r2_a_when_asked)
        right_at_end = dog.dog.right

    assert outcome["completed"] and outcome["aborted"] is None
    assert [s["step"] for s in outcome["steps"]] == ["preflight", "take", "operator", "retake", "give_back", "hand_back"]
    take, operator = outcome["steps"][1], outcome["steps"][2]
    assert take["function"] == "sdk" and take["after_s"] is not None
    assert operator["after_s"] >= 0.5 and not operator["suspiciously_fast"]
    assert {m["type"] for m in received} == {"heartbeat", "cmd"}
    # take, retake (one run of 0xB3: nothing is sent between), give back, hand back.
    assert runs(cmds(received)) == [B3, AA]
    assert cmds(received).count(B3) >= 2
    assert dog.dog.violations == []
    assert outcome["remote_at_end"] is True and right_at_end == REMOTE
    assert any("L2+R2+A" in line for line in lines)


def test_nobody_on_the_remote_aborts_and_hands_back():
    with UdpDog() as dog:
        outcome, received, _ = run_probe(dog, operator_wait_s=0.5)
        right_at_end = dog.dog.right

    assert not outcome["completed"]
    assert "L2+R2+A" in outcome["aborted"]
    assert runs(cmds(received)) == [B3, AA]
    assert outcome["remote_at_end"] is True and right_at_end == REMOTE


def sdk_from_the_start():
    dog = DogModel()
    dog.right = RIGHT_SDK
    return dog


@pytest.mark.parametrize("make_dog, why", [
    (lambda: DogModel(posture="stand_up"), "control_mode"),
    (lambda: DogModel(battery=15.0), "battery"),
    (sdk_from_the_start, "feedback.function"),
])
def test_it_never_takes_control_unless_the_dog_lies_still_under_the_remote_with_battery(make_dog, why):
    with UdpDog(make_dog()) as dog:
        outcome, received, _ = run_probe(dog)

    assert why in outcome["aborted"]
    assert cmds(received) == []
    assert outcome["remote_at_end"] is None
    assert outcome["steps"] == []


def test_a_firmware_not_allowed_never_takes_control(monkeypatch):
    monkeypatch.setattr(control_probe, "ALLOWED_FIRMWARE", frozenset({"9.9.9"}))
    with UdpDog() as dog:
        outcome, received, _ = run_probe(dog)

    assert "firmware" in outcome["aborted"]
    assert cmds(received) == []


def test_a_silent_dog_aborts_before_anything_is_sent():
    with UdpDog() as dog:
        dog.silent = True
        outcome, received, _ = run_probe(dog)

    assert "no fresh feedback" in outcome["aborted"]
    assert cmds(received) == []


def test_a_dog_that_stops_lying_mid_run_aborts_and_hands_back():
    def stands_up_when_asked(dog, lines):
        if when_said(lines, "OPERATOR"):
            with dog.lock:
                dog.dog.posture = "stand_up"

    with UdpDog() as dog:
        outcome, received, _ = run_probe(dog, operator_wait_s=5.0, during=stands_up_when_asked)

    assert "control_mode" in outcome["aborted"]
    assert runs(cmds(received)) == [B3, AA]
    assert outcome["remote_at_end"] is True


def test_lost_hand_backs_are_resent_until_the_dog_confirms():
    def loses_the_first_ones(dog, lines):
        if when_said(lines, "OPERATOR"):
            with dog.lock:
                dog.dog.ignored_cmds = {AA}
        if when_said(lines, "ABORT"):
            time.sleep(0.8)
            with dog.lock:
                dog.dog.ignored_cmds = set()

    with UdpDog() as dog:
        outcome, received, _ = run_probe(dog, operator_wait_s=0.5, during=loses_the_first_ones)
        right_at_end = dog.dog.right

    back = outcome["steps"][-1]
    assert back["step"] == "hand_back" and back["sent"] >= 3
    assert outcome["remote_at_end"] is True and right_at_end == REMOTE


def test_a_dog_that_never_takes_the_hand_back_is_reported_loudly_and_give_back_recovers():
    def ignores_every_hand_back(dog, lines):
        if when_said(lines, "OPERATOR"):
            with dog.lock:
                dog.dog.ignored_cmds = {AA}

    with UdpDog() as dog:
        outcome, _, lines = run_probe(dog, operator_wait_s=0.5, during=ignores_every_hand_back)
        assert outcome["remote_at_end"] is False and dog.dog.right == RIGHT_SDK
        assert any("SDK MAY STILL HOLD CONTROL" in line for line in lines)
        assert outcome["steps"][-1]["sent"] >= 5

        with dog.lock:
            dog.dog.ignored_cmds = set()
            before = len(dog.dog.received)
        recovered, received, _ = run_probe(dog, give_back_only=True)
        right_at_end = dog.dog.right

    assert recovered["completed"] and recovered["remote_at_end"] is True and right_at_end == REMOTE
    assert set(cmds(received[before:])) == {AA}


class StubLink:
    def __init__(self, function, at):
        self.message = ({"type": "feedback", "function": function}, at)

    def latest(self, kind):
        return self.message if kind == "feedback" else None


def test_a_function_counts_only_from_feedback_newer_than_the_step_and_fresh():
    now = time.monotonic()
    assert control_probe.fresh_function(StubLink("remote", now - 0.01), after=now - 0.1) == "remote"
    # It arrived before the 0xAA went out: it says nothing about what the 0xAA did.
    assert control_probe.fresh_function(StubLink("remote", now - 0.2), after=now - 0.1) is None
    assert control_probe.fresh_function(StubLink("remote", now - 5.0), max_age=1.0) is None


def test_a_missing_function_is_not_the_sdk_taking_control():
    assert not control_probe.is_sdk(None) and not control_probe.is_sdk("")
    assert not control_probe.is_sdk("remote") and control_probe.is_sdk("sdk")


def test_ctrl_c_while_waiting_for_the_operator_hands_back():
    with UdpDog() as dog:
        lines = []

        def say(line):
            lines.append(line)
            if line.startswith("OPERATOR"):
                raise KeyboardInterrupt

        outcome, received, _ = run_probe(dog, say=say)
        right_at_end = dog.dog.right

    assert outcome["aborted"] == "interrupted"
    assert runs(cmds(received)) == [B3, AA]
    assert outcome["remote_at_end"] is True and right_at_end == REMOTE


def test_sigterm_ends_the_run_and_a_second_one_waits_for_the_hand_back():
    def terminates_twice(dog, lines):
        if when_said(lines, "OPERATOR"):
            os.kill(os.getpid(), signal.SIGTERM)
        if when_said(lines, "ABORT"):
            os.kill(os.getpid(), signal.SIGTERM)

    previous = signal.getsignal(signal.SIGTERM)
    with UdpDog() as dog:
        outcome, received, _ = run_probe(dog, operator_wait_s=5.0, during=terminates_twice)
        right_at_end = dog.dog.right

    assert outcome["aborted"] == "interrupted"
    assert outcome["steps"][-1]["step"] == "hand_back"
    assert outcome["remote_at_end"] is True and right_at_end == REMOTE
    assert signal.getsignal(signal.SIGTERM) is previous


def test_an_error_sending_0xb3_still_hands_back(monkeypatch):
    real = control_probe.HandoffTransport.send_cmd

    def send_cmd(self, code):
        if code == Cmd.SDK_CONTROL:
            raise OSError("network is down")
        real(self, code)

    monkeypatch.setattr(control_probe.HandoffTransport, "send_cmd", send_cmd)
    with UdpDog() as dog:
        outcome, received, _ = run_probe(dog)

    assert outcome["aborted"].startswith("error:") and "network is down" in outcome["aborted"]
    assert set(cmds(received)) == {AA}
    assert outcome["remote_at_end"] is True


def test_the_transport_refuses_a_joystick_and_every_other_code():
    link = control_probe.HandoffTransport("127.0.0.1", port=free_port(), bind=("127.0.0.1", free_port()),
                                          recorder=Recorder())
    link.open()
    try:
        with pytest.raises(PermissionError):
            link.send_motion(0.0, 0.0, 0.0)
        for code in (Cmd.STAND_UP, Cmd.SIT_DOWN, Cmd.LOCK, Cmd.MOVE_MODE, Cmd.BALANCE_STAND):
            with pytest.raises(PermissionError):
                link.send_cmd(code)
        link.send_cmd(Cmd.SDK_CONTROL)
        link.send_cmd(Cmd.REMOTE_CONTROL)
    finally:
        link.close()
    assert [code for _, code in link.sent_cmds] == [B3, AA]


def patch_probe_to(dog, monkeypatch):
    port, bind = dog.port, ("127.0.0.1", free_port())
    real_probe = control_probe.probe
    monkeypatch.setenv("SOLARIAN_D1_HOST", "127.0.0.1")
    monkeypatch.setattr(control_probe, "probe", lambda host, say, wait, give_back_only=False: real_probe(
        host, say, wait, warm_up_s=0.5, give_back_only=give_back_only, port=port, bind=bind))


def test_main_masks_the_serial_number_writes_the_capture_and_fails_an_aborted_run(tmp_path, monkeypatch, capsys):
    out = tmp_path / "capture.json"
    with UdpDog() as dog:
        patch_probe_to(dog, monkeypatch)
        assert control_probe.main(["--operator-wait", "0.5", "--out", str(out)]) == 1

    printed = capsys.readouterr().out
    assert FAKE_SN not in printed
    capture = json.loads(out.read_text())
    assert FAKE_SN in out.read_text()
    assert capture["remote_at_end"] is True and "L2+R2+A" in capture["aborted"]


def test_main_give_back_succeeds_when_the_remote_has_control(tmp_path, monkeypatch):
    with UdpDog(sdk_from_the_start()) as dog:
        patch_probe_to(dog, monkeypatch)
        assert control_probe.main(["--give-back", "--out", str(tmp_path / "back.json")]) == 0
        assert dog.dog.right == REMOTE


def test_main_refuses_to_overwrite_a_capture_take_a_hostname_or_a_wild_wait(tmp_path, monkeypatch, capsys):
    out = tmp_path / "capture.json"
    out.write_text("{}")
    monkeypatch.setenv("SOLARIAN_D1_HOST", "127.0.0.1")
    with pytest.raises(SystemExit):
        control_probe.main(["--out", str(out)])
    assert "does not overwrite" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        control_probe.main(["--out", str(tmp_path / "other.json"), "--operator-wait", "0"])
    assert "(0, 600]" in capsys.readouterr().err
    monkeypatch.setenv("SOLARIAN_D1_HOST", "dog.local")
    with pytest.raises(ValueError):
        control_probe.main(["--out", str(tmp_path / "other.json")])


def test_a_cached_packet_cannot_confirm_a_handoff():
    link = StubLink("remote", time.monotonic())
    def receive_once():
        link.message = (link.message[0], time.monotonic())

    result = control_probe.wait_held(link, control_probe.is_remote, 0.12, 0.04,
                                     resend=receive_once, watch_still=False)
    assert result["seen"] == ["remote"]
    assert result["after_s"] is None


def test_an_unknown_function_is_not_control():
    assert not control_probe.is_sdk("unknown")
    assert not control_probe.is_sdk("4")


def test_a_spontaneous_return_to_the_remote_prevents_a_retake():
    def immediate(dog, lines):
        if when_said(lines, "OPERATOR"):
            with dog.lock:
                dog.dog.remote_app_takes_control()

    with UdpDog() as dog:
        outcome, received, _ = run_probe(dog, during=immediate)
    assert not outcome["completed"] and outcome["remote_at_end"]
    assert "too fast" in outcome["aborted"]
    assert [s["step"] for s in outcome["steps"]] == ["preflight", "take", "operator", "hand_back"]
    assert cmds(received).count(B3) == 1
