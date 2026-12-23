"""The UDP transport against an emulated dog on loopback."""

import os
import signal
import socket
import time

import pytest

from solarian_agibot_d1 import transport as transport_module
from solarian_agibot_d1.emulator import DogModel, UdpDog
from solarian_agibot_d1.protocol import Cmd
from solarian_agibot_d1.transport import ReadOnlyError, UdpTransport, make_transport

from helpers import wait_for


@pytest.fixture
def dog():
    with UdpDog(DogModel(posture="stand_up")) as dog:
        yield dog


def open_transport(dog, read_only):
    link = UdpTransport("127.0.0.1", read_only=read_only, port=dog.port, bind=("127.0.0.1", 0))
    link.open()
    return link


def test_heartbeats_bring_the_robots_state(dog):
    link = open_transport(dog, read_only=True)
    try:
        wait_for(lambda: link.latest("feedback") is not None and link.latest("dog_state") is not None)
        assert link.latest("feedback")[0]["function"] == "remote"
        assert set(dog.received_types()) == {"heartbeat"}
        # 20 Hz.
        count = len(dog.received_types())
        time.sleep(0.5)
        assert 6 <= len(dog.received_types()) - count <= 14
    finally:
        link.close()


def test_the_read_only_transport_sends_heartbeats_only(dog):
    link = open_transport(dog, read_only=True)
    try:
        with pytest.raises(ReadOnlyError):
            link.send_cmd(Cmd.SDK_CONTROL)
        with pytest.raises(ReadOnlyError):
            link.send_motion(0.1, 0.0, 0.0)
        with pytest.raises(ReadOnlyError):
            link._send({"type": "cmd", "role": "sdk", "cmd": int(Cmd.SDK_CONTROL)})
        time.sleep(0.2)
    finally:
        link.close()
    assert set(dog.received_types()) == {"heartbeat"}
    assert dog.dog.violations == [] and dog.garbage == []
    assert dog.dog.right == 1


def test_take_walk_and_give_back(dog):
    link = open_transport(dog, read_only=False)
    try:
        link.send_cmd(Cmd.SDK_CONTROL)
        wait_for(lambda: (link.latest("feedback") or ({},))[0].get("function") == "sdk")
        link.send_motion(0.2, 0.0, 0.0)
        wait_for(lambda: dog.dog.velocity[0] != 0.0)
        assert dog.dog.velocity[0] == pytest.approx(0.2 * 1.0)
        link.send_motion(0.0, 0.0, 0.0)
        link.send_cmd(Cmd.REMOTE_CONTROL)
        wait_for(lambda: dog.dog.right == 1)
    finally:
        link.close()
    assert dog.dog.violations == []


def test_the_watchdog_zeroes_a_joystick_not_refreshed(dog):
    dog.dog.motion_timeout_s = 60.0  # a motion controller that never stops by itself
    link = open_transport(dog, read_only=False)
    try:
        link.send_cmd(Cmd.SDK_CONTROL)
        wait_for(lambda: dog.dog.right == 3)
        link.send_motion(0.3, 0.0, 0.0)
        wait_for(lambda: dog.dog.velocity[0] != 0.0)
        started = time.monotonic()
        wait_for(lambda: dog.dog.velocity == [0.0, 0.0, 0.0], timeout=1.0)
        assert time.monotonic() - started >= transport_module.MOTION_WATCHDOG_S - 0.06
    finally:
        link.close()


def test_a_refreshed_joystick_is_not_zeroed(dog):
    dog.dog.motion_timeout_s = 60.0
    link = open_transport(dog, read_only=False)
    try:
        link.send_cmd(Cmd.SDK_CONTROL)
        wait_for(lambda: dog.dog.right == 3)
        for _ in range(40):
            link.send_motion(0.3, 0.0, 0.0)
            time.sleep(0.02)
        assert dog.dog.velocity[0] != 0.0
    finally:
        link.close()


@pytest.mark.parametrize("port", [9081, 9090, 43999])
def test_forbidden_ports_are_refused(port):
    with pytest.raises(ValueError):
        UdpTransport("127.0.0.1", read_only=True, port=port)


def test_datagrams_from_another_host_are_dropped(dog):
    link = UdpTransport("127.0.0.2", read_only=True, port=dog.port, bind=("127.0.0.1", 0))
    link.open()
    try:
        other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        other.sendto(b'{"type":"feedback","function":"sdk"}', link.local_address)
        other.close()
        time.sleep(0.2)
        assert link.latest("feedback") is None
    finally:
        link.close()


def test_the_udp_transports_need_the_robots_address(monkeypatch):
    monkeypatch.delenv(transport_module.HOST_ENV, raising=False)
    for name in ("udp", "udp_read_only"):
        with pytest.raises(RuntimeError, match=transport_module.HOST_ENV):
            make_transport(name)
    with pytest.raises(ValueError):
        make_transport("ros2")
    assert make_transport("fake").read_only is False


def test_the_watchdog_keeps_sending_zeros_for_a_while(dog):
    dog.dog.motion_timeout_s = 60.0
    link = open_transport(dog, read_only=False)
    try:
        link.send_cmd(Cmd.SDK_CONTROL)
        wait_for(lambda: dog.dog.right == 3)
        link.send_motion(0.3, 0.0, 0.0)
        time.sleep(transport_module.MOTION_WATCHDOG_S + transport_module.ZERO_STREAM_S + 0.3)
    finally:
        link.close()
    with dog.lock:
        zeros = [m for m in dog.dog.received if m["type"] == "remote" and m["joystick"] == [0.0] * 4]
    # One each heartbeat for ZERO_STREAM_S, then none.
    assert 10 <= len(zeros) <= 25


def test_only_port_8081_is_written_to_off_loopback():
    with pytest.raises(ValueError, match="8081"):
        UdpTransport("192.0.2.1", read_only=True, port=8082)
    UdpTransport("192.0.2.1", read_only=True)  # built, never opened: nothing is sent


def test_the_bridge_over_udp_at_the_robots_real_rates(dog):
    from solarian_agibot_d1.bridge import D1Bridge

    link = UdpTransport("127.0.0.1", read_only=False, port=dog.port, bind=("127.0.0.1", 0))
    bridge = D1Bridge(link)
    bridge.open()
    try:
        wait_for(lambda: bridge.link_ok and bridge.firmware_ok and bridge.stationary, timeout=3.0)
        assert bridge.resume() is True
        # Wait for feedback received after the request.
        wait_for(lambda: bridge.can_command, timeout=2.5)
        for _ in range(25):
            bridge.set_twist(0.2, 0.0, 0.0)
            time.sleep(0.02)
        assert dog.dog.velocity[0] == pytest.approx(0.2)
    finally:
        bridge.close()
    assert dog.dog.right == 1
    assert dog.dog.violations == [] and dog.garbage == []


def test_close_over_udp_confirms_the_hand_back_without_flooding(dog, caplog):
    import logging

    from solarian_agibot_d1 import bridge as bridge_module
    from solarian_agibot_d1.bridge import D1Bridge

    bridge = D1Bridge(UdpTransport("127.0.0.1", read_only=False, port=dog.port, bind=("127.0.0.1", 0)))
    bridge.open()
    wait_for(lambda: bridge.link_ok and bridge.firmware_ok and bridge.stationary, timeout=3.0)
    bridge.resume()
    wait_for(lambda: bridge.can_command, timeout=2.5)
    started = time.monotonic()
    with caplog.at_level(logging.INFO):
        bridge.close()
    assert time.monotonic() - started <= bridge_module.CLOSE_CONFIRM_S + 0.2
    assert "handed back to the remote" in caplog.text and "did not confirm" not in caplog.text
    assert dog.dog.right == 1 and not bridge.took_control
    with dog.lock:
        handed = [m for m in dog.dog.received if m["type"] == "cmd" and m["cmd"] == int(Cmd.REMOTE_CONTROL)]
    assert 1 <= len(handed) <= bridge_module.CLOSE_CONFIRM_S / bridge_module.GIVE_BACK_EVERY_S + 1


def test_a_second_client_on_this_computer_is_refused_with_a_clear_message(dog):
    first = open_transport(dog, read_only=True)
    try:
        port = first._sock.getsockname()[1]
        second = UdpTransport("127.0.0.1", read_only=True, port=dog.port, bind=("127.0.0.1", port))
        with pytest.raises(OSError, match="another D1 client"):
            second.open()
        from solarian_agibot_d1.control_probe import HandoffTransport

        probe = HandoffTransport("127.0.0.1", port=dog.port, bind=("127.0.0.1", port), recorder=None)
        with pytest.raises(OSError, match="another D1 client"):
            probe.open()
        from solarian_agibot_d1.udp_probe import Recorder, listen

        with pytest.raises(OSError, match="another D1 client"):
            listen("127.0.0.1", ("127.0.0.1", port), 0.1, Recorder())
    finally:
        first.close()


def test_a_second_without_wifi_at_close_does_not_leave_the_dog_with_the_sdk(dog):
    from solarian_agibot_d1.bridge import D1Bridge

    bridge = D1Bridge(UdpTransport("127.0.0.1", read_only=False, port=dog.port, bind=("127.0.0.1", 0)))
    bridge.open()
    wait_for(lambda: bridge.link_ok and bridge.firmware_ok and bridge.stationary, timeout=3.0)
    bridge.resume()
    wait_for(lambda: bridge.can_command, timeout=2.5)
    handle, back_at = dog.dog.handle, time.monotonic() + 1.0
    with dog.lock:
        dog.dog.handle = lambda message: handle(message) if time.monotonic() >= back_at else None
    bridge.close()
    assert dog.dog.right == 1 and not bridge.took_control


def test_a_datagram_that_breaks_the_decoder_does_not_end_the_reception(dog, monkeypatch):
    decode = transport_module.protocol.decode

    def fragile(datagram):
        if datagram == b"[[":
            raise RecursionError
        return decode(datagram)

    monkeypatch.setattr(transport_module.protocol, "decode", fragile)
    link = open_transport(dog, read_only=True)
    try:
        wait_for(lambda: link.latest("feedback") is not None)
        with dog.lock:
            dog.sock.sendto(b"[[", link.local_address)
        wait_for(lambda: link._warned_garbage)
        at = link.latest("feedback")[1]
        wait_for(lambda: link.latest("feedback")[1] > at)
    finally:
        link.close()


def test_a_forked_child_that_outlives_the_robot_process_does_not_keep_the_port():
    link = UdpTransport("127.0.0.1", read_only=True, port=18081, bind=("127.0.0.1", 0))
    link._sock = transport_module.bind_local(link.bind)  # open() without its threads: forking them is not under test
    address = link.local_address
    ready, tell = os.pipe()
    child = os.fork()
    if child == 0:
        os.write(tell, b"1")
        time.sleep(30)
        os._exit(0)
    try:
        os.read(ready, 1)
        link._sock.close()
        transport_module.bind_local(address).close()
    finally:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
        os.close(ready)
        os.close(tell)
