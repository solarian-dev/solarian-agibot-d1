"""The state probe sends heartbeats only, and reports what came back in each stage."""

import json
import socket

from solarian_agibot_d1 import udp_probe
from solarian_agibot_d1.emulator import FAKE_SN, UdpDog


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_heartbeats_only_and_each_stage_reported():
    with UdpDog() as dog:
        stages = udp_probe.probe("127.0.0.1", 0.3, 1.5, 0.5, port=dog.port, bind=("127.0.0.1", free_port()))
        received = list(dog.dog.received)

    assert received and {m["type"] for m in received} == {"heartbeat"}
    assert dog.dog.violations == []
    # The emulator, like dog_task, talks only to a client it has heard from.
    assert stages["listen"]["types"] == {}
    heard = stages["heartbeat"]["types"]
    assert {"feedback", "dog_state", "odom_info", "imu_info"} <= set(heard)
    assert heard["dog_state"]["rate_hz"] > 20
    assert [f for _, f in stages["heartbeat"]["feedback_function"]] == ["remote"]
    assert stages["after"]["heartbeat_stopped_s"] > 1.5
    assert stages["heartbeat"]["heartbeats_sent"] == len(received)
    assert stages["heartbeat"]["heartbeats_failed"] == 0
    modes = stages["heartbeat"]["modes"]
    assert modes and modes[0][1]["function"] == "remote"
    motion = stages["heartbeat"]["motion"]
    # About TIMELINE_HZ samples a second, each with the pose and velocity.
    assert 8 <= len(motion) <= 20
    assert all(m["v_body"] is not None and m["position"] is not None for m in motion)


def test_the_printed_report_masks_the_serial_number_but_the_capture_keeps_it(tmp_path, monkeypatch, capsys):
    with UdpDog() as dog:
        port, bind = dog.port, ("127.0.0.1", free_port())
        monkeypatch.setenv("SOLARIAN_D1_HOST", "127.0.0.1")
        real_probe = udp_probe.probe
        monkeypatch.setattr(udp_probe, "probe", lambda host, a, b, c: real_probe(host, a, b, c, port=port, bind=bind))
        out = tmp_path / "capture.json"
        assert udp_probe.main(["--listen", "0.1", "--heartbeat", "1.2", "--after", "0.2", "--out", str(out)]) == 0

    printed = capsys.readouterr().out
    assert FAKE_SN not in printed and "<masked>" in printed
    assert FAKE_SN in out.read_text()
    assert "dog_state" in json.loads(out.read_text())["heartbeat"]["types"]


def test_it_refuses_to_overwrite_a_capture_or_take_a_hostname(tmp_path, monkeypatch):
    import pytest

    out = tmp_path / "capture.json"
    out.write_text("{}")
    monkeypatch.setenv("SOLARIAN_D1_HOST", "127.0.0.1")
    with pytest.raises(SystemExit):
        udp_probe.main(["--out", str(out)])
    monkeypatch.setenv("SOLARIAN_D1_HOST", "localhost")
    with pytest.raises(ValueError):
        udp_probe.main(["--out", str(tmp_path / "new.json")])
    assert out.read_text() == "{}"


def test_a_mode_change_by_the_remote_is_on_the_timeline():
    with UdpDog() as dog:
        bind = ("127.0.0.1", free_port())
        import threading, time

        def remote_stands_it_up():
            time.sleep(0.8)
            with dog.lock:
                dog.dog.posture = "stand_up"

        threading.Thread(target=remote_stands_it_up, daemon=True).start()
        stages = udp_probe.probe("127.0.0.1", 0.1, 1.6, 0.1, port=dog.port, bind=bind)

    modes = [m for _, m in stages["heartbeat"]["modes"]]
    assert [m["control_mode"] for m in modes] == ["init", "rl"]
    times = [t for t, _ in stages["heartbeat"]["modes"]]
    assert times[1] - times[0] > 0.5
